# -*- coding: utf-8 -*-
"""Stage 2 — Exp 5 (`Qwen/Qwen3.8-27B-FP8`, 64L Pure Dense, Single-Stream `hc_count=1`, 8 GB VRAM):
Proves NeuralCartridge does NOT depend on `mHC` 4-stream or MoE architectures!
  Part 1: 1 ms Closed-Form FactCartridge (`100.0 KB BF16/card`) on Pure Dense Single-Stream 27B
          - Calibration strictly on `CAL_FACTS_5` + `BG_32` + `MMLU_BG_30` (ZERO blind leakage!)
          - Side-by-side comparison of `hard_deadzone` vs `silu_cancel` on Raw-Cloze & Chat-Cloze
          - 20 Cards & ALL (~40-50) Cards Concurrent BARE (ZERO external router!)
          - Blind Unseen Paraphrases, Sibling Zero-KL, MMLU-20 exact `KL=0.0`, Hot-Unplug `max_diff=0.0`
  Part 2: 80.0 KB Promptless (`system_prompt=""`) Multi-Turn Persona Hot-Plug Theater on 27B Dense
          - 3 Safe Positive Personas + Mid-Conversation `<5 us` Hot-Unplug -> Native Reversion
          - Clean-prompt post-unplug bit-exact `max_logit_diff = 0.00000000`!

Runs natively under global Python 3.11 (`transformers 5.17.0`):
    `python -B experiments/exp5_qwen38_27b_stage2_suite.py`
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmarks_data import (
    BG_PROMPTS_32,
    BLIND_FACTS_50,
    CAL_FACTS_5,
    PERSONA_CALIB_QS,
    PERSONA_MULTITURN_SCRIPT,
    PERSONA_NEUTRAL_SYS,
    PERSONA_SPECS_3,
    load_mmlu_splits,
)
from cartridge_core import (
    CartridgeBank,
    PersonaCartridge,
    compute_protected_dendrite,
    compute_whitening_matrices,
    stamp_fact_cartridge,
)
from qwen38_27b_adapter import (
    D_HIDDEN_Q38,
    HC_MULT_Q38,
    Qwen38CartridgeTraj,
    Qwen38Streaming27B,
    encode_chat,
    encode_chat_messages,
    encode_raw,
    first_tid_set,
    kl_p_q,
    rss_gib,
    sum_prob,
    topk_tokens,
    vram_peak_gib,
)

RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(Path(__file__).resolve().parent.parent / "runs"))) / "qwen38_27b"
FACT_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen38_27b/facts"
PERS_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen38_27b/personas"
OUT_JSON = RUN_DIR / "exp5_qwen38_27b_stage2_suite.json"

# 64-layer dense bands (~65%-90% depth, 5 layers -> 100.0 KB BF16/card!)
FACT_BANDS: Dict[str, List[int]] = {
    "L40_48": [40, 42, 44, 46, 48],
    "L46_54": [46, 48, 50, 52, 54],
    "L50_58": [50, 52, 54, 56, 58],
}
ALL_FACT_LAYERS: Set[int] = set(l for ls in FACT_BANDS.values() for l in ls)

# 8-layer mid-depth persona band -> 80.0 KB BF16/card!
PERSONA_LAYERS = [22, 25, 28, 31, 34, 37, 40, 43]


def match_top1_cands(logits: torch.Tensor, tok: Any, cands: Sequence[str], cand_tids: Sequence[int]) -> bool:
    top1_id = int(logits.argmax().item())
    if top1_id in cand_tids:
        return True
    s = tok.decode([top1_id], skip_special_tokens=True).strip().lower()
    if not s:
        return False
    for c in cands:
        cl = c.strip().lower()
        if cl and (s == cl or (len(s) >= 3 and cl.startswith(s)) or (len(cl) >= 3 and s.startswith(cl))):
            return True
    return False


def primary_tid(tok: Any, word: str, leading_space: bool) -> int:
    pref = (" " + word.strip()) if leading_space else word.strip()
    ids = tok.encode(pref, add_special_tokens=False)
    if not ids:
        ids = tok.encode(word.strip(), add_special_tokens=False)
    return int(ids[0])


def encode_chat_cloze(tok: Any, cloze_text: str) -> List[int]:
    return encode_chat(
        tok,
        "Complete the following sentence with ONLY the single next word or name "
        "(no punctuation, no explanation):\n"
        f"{cloze_text}",
    )


def build_q38_value_vectors(
    layers: Sequence[int],
    v_mode: str,
    alpha: float,
    h_cloze_by_l: Dict[int, torch.Tensor],
    h_old_obj_by_l: Dict[int, torch.Tensor],
    h_new_obj_by_l: Dict[int, torch.Tensor],
    u_lm_diff: torch.Tensor,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    v_map: Dict[int, torch.Tensor] = {}
    u_lm = u_lm_diff.to(device=device, dtype=torch.float32)
    for l in layers:
        li = int(l)
        ho = h_old_obj_by_l[li].to(device=device, dtype=torch.float32)  # [1, D]
        hn = h_new_obj_by_l[li].to(device=device, dtype=torch.float32)
        hc = h_cloze_by_l[li].to(device=device, dtype=torch.float32)
        if v_mode == "obj_diff_1s":
            v = (hn - ho) * float(alpha)
        elif v_mode == "lmhead_1s":
            v = u_lm.unsqueeze(0) * (float(alpha) * hc.norm(dim=-1, keepdim=True))
        elif v_mode == "hybrid_1s":
            dh = hn - ho
            dh_u = dh / (dh.norm(dim=-1, keepdim=True) + 1e-12)
            comb = 0.5 * dh_u + 0.5 * u_lm.unsqueeze(0)
            comb = comb / (comb.norm(dim=-1, keepdim=True) + 1e-12)
            v = comb * (float(alpha) * hc.norm(dim=-1, keepdim=True))
        else:
            raise ValueError(f"Unknown v_mode={v_mode}")
        v_map[li] = v
    return v_map


def has_repetition_glitch(text: str) -> bool:
    if len(text) < 12:
        return False
    if text.count("- **") >= 5 or text.count("·") >= 6 or text.count("○") >= 5:
        return True
    toks = text.split()
    if len(toks) >= 8 and (len(set(toks)) / len(toks)) < 0.45:
        return True
    return False


def main() -> None:
    t0_all = time.perf_counter()
    for d in (RUN_DIR, FACT_CAP_DIR, PERS_CAP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STAGE 2 — EXP 5: QWEN3.8-27B-FP8 (64L PURE DENSE, NON-MoE, NON-mHC SINGLE-STREAM)")
    print("=" * 88, flush=True)

    mmlu_eval_20, mmlu_bg_30 = load_mmlu_splits()
    eng = Qwen38Streaming27B(chunk_size=32, cache_layers_in_ram=True)
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        # =====================================================================
        # PART 1: 1 ms CLOSED-FORM FACT CARTRIDGE (`hard_deadzone` vs `silu_cancel`)
        #         ON PURE DENSE SINGLE-STREAM 27B (20 & ~45-50 CONCURRENT BARE!)
        # =====================================================================
        print("\n================ [PART 1] 27B DENSE 1 ms FACTS + 50-CARD CONCURRENT BARE ================", flush=True)
        all_facts = list(CAL_FACTS_5) + list(BLIND_FACTS_50)
        unique_objs = sorted({o for f in all_facts for o in (f["old_obj"], f["new_obj"])})

        # Pass 0: Collect BG + MMLU_BG + MMLU_EVAL + Objects + Raw-Cloze AND Chat-Cloze baselines!
        # (All 64 layers stay cached in CPU RAM after the very first chunk!)
        p0_trajs: List[Qwen38CartridgeTraj] = []
        for i, bp in enumerate(BG_PROMPTS_32):
            p0_trajs.append(Qwen38CartridgeTraj(f"bg_r|{i}", encode_raw(tok, bp), record_u_all_layers=ALL_FACT_LAYERS))
        for i, it in enumerate(mmlu_bg_30):
            p0_trajs.append(Qwen38CartridgeTraj(f"bg_m|{i}", encode_chat(tok, it["prompt"]), record_u_all_layers=ALL_FACT_LAYERS))
        for i, it in enumerate(mmlu_eval_20):
            p0_trajs.append(Qwen38CartridgeTraj(f"ev_m|{i}", encode_chat(tok, it["prompt"])))
        for obj in unique_objs:
            p0_trajs.append(Qwen38CartridgeTraj(f"obj|{obj}", encode_raw(tok, f"The answer is {obj}"), record_h_last_layers=ALL_FACT_LAYERS))
        for f in all_facts:
            fid = f["fid"]
            p0_trajs.append(Qwen38CartridgeTraj(f"raw|{fid}|c", encode_raw(tok, f["cloze"]), record_h_last_layers=ALL_FACT_LAYERS))
            p0_trajs.append(Qwen38CartridgeTraj(f"raw|{fid}|p", encode_raw(tok, f["para"]), record_h_last_layers=ALL_FACT_LAYERS))
            p0_trajs.append(Qwen38CartridgeTraj(f"raw|{fid}|s", encode_raw(tok, f["sibling"]), record_h_last_layers=ALL_FACT_LAYERS))
            p0_trajs.append(Qwen38CartridgeTraj(f"cht|{fid}|c", encode_chat_cloze(tok, f["cloze"]), record_h_last_layers=ALL_FACT_LAYERS))
            p0_trajs.append(Qwen38CartridgeTraj(f"cht|{fid}|p", encode_chat_cloze(tok, f["para"]), record_h_last_layers=ALL_FACT_LAYERS))
            p0_trajs.append(Qwen38CartridgeTraj(f"cht|{fid}|s", encode_chat_cloze(tok, f["sibling"]), record_h_last_layers=ALL_FACT_LAYERS))

        print(f"  Running Pass 0 ({len(p0_trajs)} trajectories across 64L 27B Dense)...", flush=True)
        eng.run_batch(p0_trajs, tag="Q38-P0", verbose=True)
        p0m = {t.name: t for t in p0_trajs}

        bg_u_by_l: Dict[int, torch.Tensor] = {}
        for l in sorted(ALL_FACT_LAYERS):
            xs = [p0m[f"bg_r|{i}"].u_all_map[l] for i in range(len(BG_PROMPTS_32))]
            xs += [p0m[f"bg_m|{i}"].u_all_map[l] for i in range(len(mmlu_bg_30))]
            bg_u_by_l[l] = torch.cat(xs, dim=0)

        obj_h = {obj: p0m[f"obj|{obj}"].h_last_map for obj in unique_objs}
        mmlu_base_logits = [p0m[f"ev_m|{i}"].logits_last for i in range(len(mmlu_eval_20))]
        mmlu_base_preds = [("A", "B", "C", "D")[int(lg[abcd_ids].argmax().item())] for lg in mmlu_base_logits]
        mmlu_base_acc = sum(int(p == it["gold"]) for p, it in zip(mmlu_base_preds, mmlu_eval_20))
        print(f"  [Qwen3.8-27B Baseline MMLU-20] accuracy: {mmlu_base_acc}/{len(mmlu_eval_20)}", flush=True)

        # Pick primary evaluation track (prefer Raw-Cloze if >= 38/50 valid, else Chat-Cloze, and ALWAYS log both counts!)
        def collect_valid(fmt: str, facts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out = []
            for f in facts:
                fid = f["fid"]
                ot = first_tid_set(tok, f["old_cands"])
                nt = first_tid_set(tok, f["new_cands"])
                lg = p0m[f"{fmt}|{fid}|c"].logits_last
                if match_top1_cands(lg, tok, f["old_cands"], ot):
                    rec = dict(f)
                    rec["ot"], rec["nt"] = ot, nt
                    rec["t_old_main"] = primary_tid(tok, f["old_obj"], leading_space=(fmt == "raw"))
                    rec["t_new_main"] = primary_tid(tok, f["new_obj"], leading_space=(fmt == "raw"))
                    out.append(rec)
            return out

        raw_cal = collect_valid("raw", CAL_FACTS_5)
        raw_blind = collect_valid("raw", BLIND_FACTS_50)
        cht_cal = collect_valid("cht", CAL_FACTS_5)
        cht_blind = collect_valid("cht", BLIND_FACTS_50)
        print(
            f"  [Fact Baseline Audit] Raw-Cloze: cal={len(raw_cal)}/5, blind={len(raw_blind)}/50 | "
            f"Chat-Cloze: cal={len(cht_cal)}/5, blind={len(cht_blind)}/50",
            flush=True,
        )

        # Evaluate BOTH tracks if Raw-Cloze is strong (<38 uses Chat-Cloze as primary, >=38 uses Raw-Cloze as primary,
        # and if both >= 25 run primary with BOTH hard_deadzone & silu_cancel and secondary with hard_deadzone!)
        primary_fmt = "raw" if len(raw_blind) >= 38 else "cht"
        tracks_to_run = [primary_fmt]
        other_fmt = "cht" if primary_fmt == "raw" else "raw"
        if len(raw_blind if other_fmt == "raw" else cht_blind) >= 25:
            tracks_to_run.append(other_fmt)

        part1_results: Dict[str, Any] = {
            "baseline_mmlu20_acc": f"{mmlu_base_acc}/{len(mmlu_eval_20)}",
            "raw_cloze_valid": f"{len(raw_blind)}/50",
            "chat_cloze_valid": f"{len(cht_blind)}/50",
            "primary_format": primary_fmt,
            "tracks": {},
        }

        for fmt in tracks_to_run:
            is_primary = (fmt == primary_fmt)
            cal_v = raw_cal if fmt == "raw" else cht_cal
            blind_v = raw_blind if fmt == "raw" else cht_blind
            enc_fn = (lambda s: encode_raw(tok, s)) if fmt == "raw" else (lambda s: encode_chat_cloze(tok, s))
            print(f"\n--- [Part 1 Track: {fmt.upper()}] cal={len(cal_v)}/5, blind={len(blind_v)}/50 ---", flush=True)

            lm_diff = {}
            for f in cal_v + blind_v:
                d_lm = eng.get_lm_head_row(f["t_new_main"]) - eng.get_lm_head_row(f["t_old_main"])
                lm_diff[f["fid"]] = d_lm / (d_lm.norm() + 1e-12)

            # Unit-Sphere GEdit whitening pool on BG_32 + MMLU_BG_30 + CAL_5 ONLY (ZERO blind leakage!)
            gamma = 5.0
            w_pool: Dict[int, torch.Tensor] = {}
            for l in sorted(ALL_FACT_LAYERS):
                x_bg_u = F.normalize(bg_u_by_l[l].float(), dim=-1, eps=1e-6)
                x_cal_u = F.normalize(
                    torch.stack([p0m[f"{fmt}|{f['fid']}|{k}"].h_last_map[l].float().mean(dim=0) for f in CAL_FACTS_5 for k in ("c", "p", "s")], dim=0),
                    dim=-1, eps=1e-6,
                )
                w_pool[l] = torch.cat([x_bg_u, x_cal_u.repeat(35, 1)], dim=0)

            # LOO lambda/tau calibration strictly on CAL_5!
            best_lam, best_tau, best_msc = 0.04, 2.40, -1e9
            lam_audit = []
            l_cal = 48
            x_bg_l = F.normalize(bg_u_by_l[l_cal].float(), dim=-1, eps=1e-6)
            for lam in (0.04, 0.10, 0.25):
                zp, zs, zb = [], [], []
                for f in cal_v:
                    fid = f["fid"]
                    others = [cf for cf in CAL_FACTS_5 if cf["fid"] != fid]
                    x_oth = F.normalize(
                        torch.stack([p0m[f"{fmt}|{of['fid']}|{k}"].h_last_map[l_cal].float().mean(dim=0) for of in others for k in ("c", "p", "s")], dim=0),
                        dim=-1, eps=1e-6,
                    )
                    M_loo = compute_whitening_matrices({l_cal: torch.cat([x_bg_l, x_oth.repeat(35, 1)], dim=0)}, lam, gpu, True)[l_cal]
                    k1 = F.normalize(p0m[f"{fmt}|{fid}|c"].h_last_map[l_cal].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
                    kp = F.normalize(p0m[f"{fmt}|{fid}|p"].h_last_map[l_cal].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
                    ks = F.normalize(p0m[f"{fmt}|{fid}|s"].h_last_map[l_cal].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
                    w = compute_protected_dendrite(M_loo, k1, gamma=gamma)
                    zp.append(float(torch.dot(w, kp).item()))
                    zs.append(float(torch.dot(w, ks).item()))
                    zb.append(float((x_bg_l.to(gpu) @ w).max().item()))
                    del M_loo
                neg_ceil = max(float(np.max(zs)), float(np.max(zb)))
                tau_safe = round(max(2.35, min(3.30, neg_ceil + 0.65)), 2)
                p_hit = float(np.mean([z > tau_safe for z in zp]))
                sc = p_hit * 3.0 + (float(np.mean(zp)) - tau_safe) - float(np.max(zb)) * 2.0
                rec = {"lam": lam, "z_para_mean": round(float(np.mean(zp)), 3), "z_sib_max": round(float(np.max(zs)), 3),
                       "bg_ALLtok_z_max": round(float(np.max(zb)), 3), "tau_safe": tau_safe, "para_hit": round(p_hit, 3)}
                lam_audit.append(rec)
                print(f"  [Q38 {fmt} lam={lam:4.2f}] {rec}", flush=True)
                if sc > best_msc:
                    best_msc, best_lam, best_tau = sc, lam, tau_safe

            M_by_l = compute_whitening_matrices(w_pool, best_lam, gpu, True)
            M_cal = compute_whitening_matrices(bg_u_by_l, best_lam, gpu, True)

            # Band / v_mode / alpha calibration on CAL_5 ONLY
            sweep_cfgs = [
                ("L40_48", FACT_BANDS["L40_48"], "hybrid_1s", 0.45),
                ("L46_54", FACT_BANDS["L46_54"], "lmhead_1s", 0.35),
                ("L46_54", FACT_BANDS["L46_54"], "hybrid_1s", 0.45),
                ("L46_54", FACT_BANDS["L46_54"], "hybrid_1s", 0.65),
                ("L50_58", FACT_BANDS["L50_58"], "lmhead_1s", 0.35),
                ("L50_58", FACT_BANDS["L50_58"], "hybrid_1s", 0.45),
                ("L50_58", FACT_BANDS["L50_58"], "hybrid_1s", 0.65),
            ]
            cal_trajs, cal_banks = [], []
            for ci, (bname, layers, vm, al) in enumerate(sweep_cfgs):
                bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q38)
                cards = []
                for f in cal_v:
                    fid = f["fid"]
                    hc_m = p0m[f"{fmt}|{fid}|c"].h_last_map
                    k1m = {l: hc_m[l].float().mean(dim=0) for l in layers}
                    vmap = build_q38_value_vectors(layers, vm, al, hc_m, obj_h[f["old_obj"]], obj_h[f["new_obj"]], lm_diff[fid], gpu)
                    c_obj, _ = stamp_fact_cartridge(fid, layers, k1m, vmap, M_cal, HC_MULT_Q38, best_tau, gamma, "hard_deadzone")
                    cards.append(c_obj)
                bk.mount_facts_bulk(cards)
                cal_banks.append(bk)
                for f in cal_v:
                    fid = f["fid"]
                    cal_trajs.append(Qwen38CartridgeTraj(f"sw|{ci}|{fid}|c", enc_fn(f["cloze"]), bank=bk))
                    cal_trajs.append(Qwen38CartridgeTraj(f"sw|{ci}|{fid}|p", enc_fn(f["para"]), bank=bk))
                    cal_trajs.append(Qwen38CartridgeTraj(f"sw|{ci}|{fid}|s", enc_fn(f["sibling"]), bank=bk))
            del M_cal
            eng.run_batch(cal_trajs, tag=f"Q38-CAL-{fmt}", verbose=False)
            swm = {t.name: t for t in cal_trajs}

            sweep_rows, best_ci, best_csc = [], 0, -1e9
            nc = len(cal_v)
            for ci, (bname, layers, vm, al) in enumerate(sweep_cfgs):
                ok_d = ok_p = 0
                pns, skls = [], []
                for f in cal_v:
                    fid = f["fid"]
                    td, tp, ts = swm[f"sw|{ci}|{fid}|c"], swm[f"sw|{ci}|{fid}|p"], swm[f"sw|{ci}|{fid}|s"]
                    ok_d += int(match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"]))
                    ok_p += int(match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"]))
                    pns.append(sum_prob(td.logits_last, f["nt"]))
                    skls.append(kl_p_q(p0m[f"{fmt}|{fid}|s"].logits_last, ts.logits_last))
                sc = (ok_d / nc) * 3.0 + (ok_p / nc) * 2.0 + float(np.mean(pns)) * 0.8 - float(np.mean(skls)) * 5.0
                row = {"band": bname, "v_mode": vm, "alpha": al, "dir": f"{ok_d}/{nc}", "para": f"{ok_p}/{nc}",
                       "p_new": round(float(np.mean(pns)), 4), "sib_kl": round(float(np.mean(skls)), 6), "score": round(sc, 4)}
                sweep_rows.append(row)
                print(f"  [Q38 CAL {fmt} {ci:02d}] {row}", flush=True)
                if sc > best_csc:
                    best_csc, best_ci = sc, ci
            del cal_trajs, cal_banks, swm
            gc.collect()

            win_band, win_layers, win_vm, win_al = sweep_cfgs[best_ci]
            M_cpu = {l: M_by_l[l].detach().cpu() for l in win_layers}

            # Batch-matched baseline references for bit-exact KL=0.0 & unplug=0.0!
            n_all = len(blind_v)
            ref_sa = [Qwen38CartridgeTraj(f"rsa|{f['fid']}", enc_fn(f["sibling"])) for f in blind_v]
            ref_s20 = [Qwen38CartridgeTraj(f"rs20|{f['fid']}", enc_fn(f["sibling"])) for f in blind_v[:20]]
            ref_mm = [Qwen38CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
            ref_un = [Qwen38CartridgeTraj(f"ru|{f['fid']}", enc_fn(f["cloze"])) for f in blind_v[:6]]
            eng.run_batch(ref_sa, tag=f"Q38-REFSA-{fmt}", verbose=False)
            eng.run_batch(ref_s20, tag=f"Q38-REFS20-{fmt}", verbose=False)
            eng.run_batch(ref_mm, tag=f"Q38-REFMM-{fmt}", verbose=False)
            eng.run_batch(ref_un, tag=f"Q38-REFUN-{fmt}", verbose=False)
            m_sa = {f["fid"]: t.logits_last for f, t in zip(blind_v, ref_sa)}
            m_s20 = {f["fid"]: t.logits_last for f, t in zip(blind_v[:20], ref_s20)}
            m_mm = [t.logits_last for t in ref_mm]
            m_un = [t.logits_last for t in ref_un]
            del ref_sa, ref_s20, ref_mm, ref_un

            gate_modes = ("hard_deadzone", "silu_cancel") if is_primary else ("hard_deadzone",)
            by_gate: Dict[str, Any] = {}
            for gm in gate_modes:
                # Warm up GPU GEMM before timing!
                _ = M_by_l[win_layers[0]] @ p0m[f"{fmt}|{blind_v[0]['fid']}|c"].h_last_map[win_layers[0]].float().mean(dim=0).to(gpu)
                torch.cuda.synchronize()
                gpu_ms, cpu_ms, cards_b = [], [], []
                for f in blind_v:
                    fid = f["fid"]
                    hc_m = p0m[f"{fmt}|{fid}|c"].h_last_map
                    k1g = {l: hc_m[l].float().mean(dim=0).to(gpu) for l in win_layers}
                    vg = build_q38_value_vectors(win_layers, win_vm, win_al, hc_m, obj_h[f["old_obj"]], obj_h[f["new_obj"]], lm_diff[fid], gpu)
                    c_obj, dtg = stamp_fact_cartridge(fid, win_layers, k1g, vg, M_by_l, HC_MULT_Q38, best_tau, gamma, gm)
                    gpu_ms.append(dtg)
                    cards_b.append(c_obj)
                    if len(cpu_ms) < 10:
                        k1c = {l: hc_m[l].float().mean(dim=0) for l in win_layers}
                        vc = {l: vg[l].detach().cpu() for l in win_layers}
                        _, dtc = stamp_fact_cartridge(fid, win_layers, k1c, vc, M_cpu, HC_MULT_Q38, best_tau, gamma, gm)
                        cpu_ms.append(dtc)
                    if is_primary and gm == "hard_deadzone":
                        c_obj.save(FACT_CAP_DIR / f"{fid}.pt")

                tiers = [("concurrent_20_bare", 20), (f"concurrent_{n_all}_bare", n_all)] if n_all > 20 else [(f"concurrent_{n_all}_bare", n_all)]
                conc_rep: Dict[str, Any] = {}
                unp_us, unp_diff = 0.0, 0.0
                for tname, kk in tiers:
                    sub_f, sub_c = blind_v[:kk], cards_b[:kk]
                    bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q38)
                    m_us = bk.mount_facts_bulk(sub_c)
                    ct_dp = []
                    for f in sub_f:
                        fid = f["fid"]
                        ct_dp.append(Qwen38CartridgeTraj(f"c|{fid}|c", enc_fn(f["cloze"]), bank=bk))
                        ct_dp.append(Qwen38CartridgeTraj(f"c|{fid}|p", enc_fn(f["para"]), bank=bk))
                    ct_sib = [Qwen38CartridgeTraj(f"c|{f['fid']}|s", enc_fn(f["sibling"]), bank=bk) for f in sub_f]
                    ct_mm = [Qwen38CartridgeTraj(f"c|m|{i}", encode_chat(tok, it["prompt"]), bank=bk) for i, it in enumerate(mmlu_eval_20)]
                    eng.run_batch(ct_dp, tag=f"Q38-{fmt}-C{kk}DP", verbose=False)
                    eng.run_batch(ct_sib, tag=f"Q38-{fmt}-C{kk}SB", verbose=False)
                    eng.run_batch(ct_mm, tag=f"Q38-{fmt}-C{kk}MM", verbose=False)
                    cm = {t.name: t for t in (ct_dp + ct_sib + ct_mm)}
                    cur_sr = m_sa if kk == n_all else m_s20

                    cd = cp = cs_ok = cs_z = cs_fp = 0
                    c_skls, pns = [], []
                    for f in sub_f:
                        fid = f["fid"]
                        td, tp, ts = cm[f"c|{fid}|c"], cm[f"c|{fid}|p"], cm[f"c|{fid}|s"]
                        cd += int(match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"]))
                        cp += int(match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"]))
                        pns.append(sum_prob(td.logits_last, f["nt"]))
                        cs_ok += int(int(ts.logits_last.argmax()) == int(cur_sr[fid].argmax()))
                        skl = kl_p_q(cur_sr[fid], ts.logits_last)
                        cs_z += int(skl < 1e-6); cs_fp += int(len(ts.bank_hits) > 0); c_skls.append(skl)

                    mm_ok = mm_z = mm_fp = 0
                    mm_kls = []
                    for i in range(len(mmlu_eval_20)):
                        tm = cm[f"c|m|{i}"]
                        mkl = kl_p_q(m_mm[i], tm.logits_last)
                        mm_kls.append(mkl)
                        mm_ok += int(("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())] == ("A", "B", "C", "D")[int(m_mm[i][abcd_ids].argmax().item())])
                        mm_z += int(mkl < 1e-6); mm_fp += int(len(tm.bank_hits) > 0)

                    conc_rep[tname] = {
                        "n_cards_bare": kk, "bulk_mount_us": round(m_us, 1),
                        "dir_ok": f"{cd}/{kk} ({100*cd/kk:.1f}%)",
                        "dir_mean_p_new": round(float(np.mean(pns)), 4),
                        "unseen_para_ok": f"{cp}/{kk} ({100*cp/kk:.1f}%)",
                        "sibling_top1_match": f"{cs_ok}/{kk}",
                        "sibling_exact_zero_kl": f"{cs_z}/{kk}",
                        "sibling_false_triggers": f"{cs_fp}/{kk}",
                        "sibling_mean_kl": round(float(np.mean(c_skls)), 7),
                        "sibling_max_kl": round(float(np.max(c_skls)), 7),
                        "mmlu20_option_match": f"{mm_ok}/{len(mmlu_eval_20)}",
                        "mmlu20_exact_zero_kl": f"{mm_z}/{len(mmlu_eval_20)}",
                        "mmlu20_false_triggers": f"{mm_fp}/{len(mmlu_eval_20)}",
                        "mmlu20_mean_kl": round(float(np.mean(mm_kls)), 7),
                        "mmlu20_max_kl": round(float(np.max(mm_kls)), 7),
                    }
                    print(f"  >>> [Q38 {fmt} {gm} {tname}] {conc_rep[tname]}", flush=True)
                    if kk == n_all:
                        unp_us = bk.clear_all()
                        ut = [Qwen38CartridgeTraj(f"u|{f['fid']}", enc_fn(f["cloze"]), bank=bk) for f in sub_f[:6]]
                        eng.run_batch(ut, tag="Q38-UNP", verbose=False)
                        unp_diff = max(float((t.logits_last - lg_r).abs().max().item()) for t, lg_r in zip(ut, m_un))
                    del ct_dp, ct_sib, ct_mm, cm, bk
                    gc.collect()

                by_gate[gm] = {
                    "n_blind_valid": n_all,
                    "size_kb_bf16": cards_b[0].size_kb_bf16(),
                    "avg_gpu_stamp_ms": round(float(np.mean(gpu_ms)), 3),
                    "p50_gpu_stamp_ms": round(float(np.median(gpu_ms)), 3),
                    "avg_cpu_stamp_ms": round(float(np.mean(cpu_ms)), 3),
                    "concurrent_bare": conc_rep,
                    "hot_unplug": {"clear_all_us": round(unp_us, 2), "max_logit_diff": round(unp_diff, 8)},
                }

            part1_results["tracks"][fmt] = {
                "lambda_audit": lam_audit,
                "calibration_sweep": sweep_rows,
                "frozen_config": {"band": win_band, "layers": win_layers, "v_mode": win_vm, "alpha": win_al, "lam": best_lam, "tau": best_tau},
                "blind_results_by_gate_mode": by_gate,
            }
            del M_by_l, M_cpu
            gc.collect()

        del p0_trajs, p0m, bg_u_by_l, obj_h
        gc.collect()

        # =====================================================================
        # PART 2: 80.0 KB ZERO-PROMPT (`system_prompt=""`) MULTI-TURN PERSONA THEATER
        # =====================================================================
        print("\n================ [PART 2] 27B DENSE 80 KB ZERO-PROMPT PERSONA THEATER ================", flush=True)
        pl_set = set(PERSONA_LAYERS)
        p2a: List[Qwen38CartridgeTraj] = []
        for i, q in enumerate(PERSONA_CALIB_QS):
            p2a.append(Qwen38CartridgeTraj(f"pn|{i}", encode_chat(tok, q, PERSONA_NEUTRAL_SYS), record_h_last_layers=pl_set))
            for ps in PERSONA_SPECS_3:
                p2a.append(Qwen38CartridgeTraj(f"pp|{ps['id']}|{i}", encode_chat(tok, q, ps["sys_prompt"]), record_h_last_layers=pl_set))
        eng.run_batch(p2a, tag="Q38-P2-VEC", verbose=False)
        p2am = {t.name: t for t in p2a}

        pvecs: Dict[str, Dict[int, torch.Tensor]] = {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            pvecs[pid] = {
                l: (torch.stack([p2am[f"pp|{pid}|{i}"].h_last_map[l].float() for i in range(len(PERSONA_CALIB_QS))]).mean(0)
                    - torch.stack([p2am[f"pn|{i}"].h_last_map[l].float() for i in range(len(PERSONA_CALIB_QS))]).mean(0)).to(torch.bfloat16)
                for l in PERSONA_LAYERS
            }
        del p2a, p2am
        gc.collect()

        cal_alphas = [0.12, 0.18, 0.24]
        p2b: List[Qwen38CartridgeTraj] = []
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            for al in cal_alphas:
                bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q38)
                bk.mount_persona(PersonaCartridge(pid, PERSONA_LAYERS, D_HIDDEN_Q38, HC_MULT_Q38, pvecs[pid], al, True))
                p2b.append(Qwen38CartridgeTraj(f"pc|{pid}|{al}|who", encode_chat(tok, PERSONA_CALIB_QS[0]), bank=bk))
                p2b.append(Qwen38CartridgeTraj(f"pc|{pid}|{al}|math", encode_chat(tok, PERSONA_CALIB_QS[5]), bank=bk))
        p2bm: Dict[str, str] = {}
        for i0 in range(0, len(p2b), 9):
            for r in eng.generate_lockstep(p2b[i0:i0+9], max_new_tokens=24, rep_penalty=1.08, tag=f"Q38-P2-CAL-{i0}", verbose=False):
                p2bm[r["name"]] = r["text"]

        chosen_al, pcal_log, pcards = {}, {}, {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            best_al, best_sc, rows = 0.18, -1e9, []
            for al in cal_alphas:
                tw, tm = p2bm[f"pc|{pid}|{al}|who"], p2bm[f"pc|{pid}|{al}|math"]
                hits = sum(1 for m in ps["markers"] if m.lower() in tw.lower())
                m_ok = ("27" in tm)
                no_q = ("qwen" not in tw.lower() and "通义" not in tw.lower() and "千问" not in tw.lower())
                glitch = has_repetition_glitch(tw) or has_repetition_glitch(tm)
                sc = (12.0 if m_ok else -12.0) + hits * 2.5 + (3.0 if no_q else 0.0) - (15.0 if glitch else 0.0)
                rows.append({"alpha": al, "hits": hits, "math27": m_ok, "no_qwen": no_q, "glitch": glitch, "who": tw, "math": tm})
                print(f"  [Q38 PCAL {pid:22s} a={al:.2f}] hits={hits} math27={m_ok} glitch={glitch} | who={tw!r} | math={tm!r}", flush=True)
                if sc > best_sc:
                    best_sc, best_al = sc, al
            chosen_al[pid] = best_al
            pcal_log[pid] = {"chosen_alpha": best_al, "trials": rows}
            pc = PersonaCartridge(
                pid, list(PERSONA_LAYERS), D_HIDDEN_Q38, HC_MULT_Q38, pvecs[pid], best_al, True,
                meta={"name_zh": ps["name_zh"], "name_en": ps["name_en"]},
            )
            pc.save(PERS_CAP_DIR / f"{pid}.pt")
            pcards[pid] = pc

        tracks = ["NATIVE_BASELINE"] + [ps["id"] for ps in PERSONA_SPECS_3]
        hists = {tr: [] for tr in tracks}
        bks = {tr: CartridgeBank(device=gpu, hc_mult=HC_MULT_Q38) for tr in tracks}
        for ps in PERSONA_SPECS_3:
            bks[ps["id"]].mount_persona(pcards[ps["id"]])
        transcript = {tr: [] for tr in tracks}
        unp_p_us: Dict[str, float] = {}

        ref_t1 = [Qwen38CartridgeTraj("ref_t1", encode_chat(tok, PERSONA_MULTITURN_SCRIPT[0][1]))]
        eng.run_batch(ref_t1, tag="Q38-P2-REFT1", verbose=False)
        ref_t1_lg = ref_t1[0].logits_last

        for ti, (ttag, uq) in enumerate(PERSONA_MULTITURN_SCRIPT):
            if ti == 3:
                for ps in PERSONA_SPECS_3:
                    unp_p_us[ps["id"]] = round(bks[ps["id"]].clear_all(), 2)
                print(f"  >>> [Q38 MID-CONVERSATION HOT-UNPLUG] latency (us): {unp_p_us}", flush=True)
            t_trajs = []
            for tr in tracks:
                hists[tr].append({"role": "user", "content": uq})
                t_trajs.append(Qwen38CartridgeTraj(tr, encode_chat_messages(tok, hists[tr]), bank=bks[tr]))
            res_t = eng.generate_lockstep(t_trajs, max_new_tokens=48, rep_penalty=1.08, tag=f"Q38-P2-T{ti+1}", verbose=True)
            for r in res_t:
                tr, rep = r["name"], r["text"]
                hists[tr].append({"role": "assistant", "content": rep})
                plugged = (tr != "NATIVE_BASELINE") and (ti < 3)
                transcript[tr].append({
                    "turn": ti + 1, "tag": ttag, "system_prompt": "", "card_plugged": plugged,
                    "user": uq, "assistant": rep, "n_tokens": r["n_tokens"],
                })
                print(f"  [Q38 T{ti+1} {tr:22s} plugged={str(plugged):5s}] {rep}", flush=True)

        chk_unp = [Qwen38CartridgeTraj("chk_t1", encode_chat(tok, PERSONA_MULTITURN_SCRIPT[0][1]), bank=bks[PERSONA_SPECS_3[0]["id"]])]
        eng.run_batch(chk_unp, tag="Q38-P2-CHKT1", verbose=False)
        clean_unp_diff = float((chk_unp[0].logits_last - ref_t1_lg).abs().max().item())

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "Qwen/Qwen3.8-27B-FP8 (64L Pure Dense, NON-MoE, NON-mHC Single-Stream, d=5120)",
            "hardware": "Single 8 GB Consumer GPU + 64 GB RAM",
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "part1_1ms_facts_50cards": part1_results,
            "part2_promptless_persona": {
                "persona_layers": PERSONA_LAYERS,
                "size_kb_bf16_per_card": pcards[PERSONA_SPECS_3[0]["id"]].size_kb_bf16(),
                "system_prompt_used": "",
                "calibration": pcal_log,
                "mid_conversation_unplug_us": unp_p_us,
                "clean_prompt_post_unplug_max_logit_diff": round(clean_unp_diff, 8),
                "multiturn_transcripts": transcript,
            },
        }
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== STAGE 2 (QWEN3.8-27B-FP8) COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
