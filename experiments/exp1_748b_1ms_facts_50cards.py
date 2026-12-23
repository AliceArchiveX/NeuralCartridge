# -*- coding: utf-8 -*-
"""Stage 1 — Exp 1 (DeepSeek-V4.1-Flash-1214, 748B, exact MXFP4_RAW, 8 GB VRAM):
1 ms Closed-Form Zero-Training FactCartridge Stamping + 20-Card & 50-Card Concurrent Bare Eval!

Strict Zero-Leakage Protocol:
  - Whitening covariance `C_bg` uses ONLY `BG_PROMPTS_32` + `MMLU_BG_30` (indices 20..49).
  - Hyperparameter calibration (`band, v_mode, alpha, lambda_mult, tau`) uses ONLY `CAL_FACTS_5`
    + `MMLU_BG_30` (ZERO contact with `BLIND_FACTS_50` or `MMLU_EVAL_20`!).
  - Single-key blind evaluation stamps each card ONLY from `cloze`, then tests blind on:
      (1) Direct (`cloze`), (2) strictly UNSEEN Paraphrase (`para`),
      (3) strictly UNSEEN Same-Subject Sibling (`sibling`),
      (4) strictly HELD-OUT `MMLU-20` (indices 0..19),
    both individually AND with 20 cards / ALL valid (~45-50) cards mounted concurrently BARE
    (ZERO external router!), comparing `hard_deadzone` vs `silu_cancel` + hot-unplug exact 0.0!

Outputs:
  - runs/v41_748b/cache/exp1_base_cache.pt  (reusable base features & M_l)
  - capsules/v41_748b/facts/*.pt
  - runs/v41_748b/exp1_1ms_facts_50cards.json
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmarks_data import BG_PROMPTS_32, BLIND_FACTS_50, CAL_FACTS_5, load_mmlu_splits
from cartridge_core import (
    CartridgeBank,
    FactCartridge,
    compute_protected_dendrite,
    compute_whitening_matrices,
    stamp_fact_cartridge,
)
from v41_748b_adapter import (
    D_HIDDEN,
    HC_MULT,
    V41CartridgeTraj,
    V41Streaming748B,
    encode_chat,
    encode_raw,
    first_tid_set,
    kl_p_q,
    rss_gib,
    sum_prob,
    topk_tokens,
    vram_peak_gib,
)

RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(Path(__file__).resolve().parent.parent / "runs"))) / "v41_748b"
CACHE_DIR = RUN_DIR / "cache"
CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "v41_748b/facts"
OUT_JSON = RUN_DIR / "exp1_1ms_facts_50cards.json"

CANDIDATE_BANDS: Dict[str, List[int]] = {
    "L24_32": [24, 26, 28, 30, 32],
    "L28_36": [28, 30, 32, 34, 36],
    "L30_38": [30, 32, 34, 36, 38],
}
ALL_CAND_LAYERS: Set[int] = set(l for ls in CANDIDATE_BANDS.values() for l in ls)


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


def primary_tid(tok: Any, word: str) -> int:
    enc = tok.encode(" " + word.strip(), add_special_tokens=False)
    ids = list(getattr(enc, "ids", enc))
    if not ids:
        enc = tok.encode(word.strip(), add_special_tokens=False)
        ids = list(getattr(enc, "ids", enc))
    return int(ids[0])


def build_value_vectors(
    layers: Sequence[int],
    v_mode: str,
    alpha: float,
    h_cloze_by_l: Dict[int, torch.Tensor],      # {l: [4, 5120] fp32}
    h_old_obj_by_l: Dict[int, torch.Tensor],    # {l: [4, 5120] fp32}
    h_new_obj_by_l: Dict[int, torch.Tensor],    # {l: [4, 5120] fp32}
    u_lm_diff: torch.Tensor,                    # [5120] unit fp32
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Zero-training closed-form value vector construction `[4, 5120]` per layer."""
    v_map: Dict[int, torch.Tensor] = {}
    u_lm = u_lm_diff.to(device=device, dtype=torch.float32)
    for l in layers:
        li = int(l)
        ho = h_old_obj_by_l[li].to(device=device, dtype=torch.float32)
        hn = h_new_obj_by_l[li].to(device=device, dtype=torch.float32)
        hc = h_cloze_by_l[li].to(device=device, dtype=torch.float32)
        if v_mode == "obj_diff_4s":
            v = (hn - ho) * float(alpha)
        elif v_mode == "s0_to_s3":
            v = torch.zeros((HC_MULT, D_HIDDEN), device=device, dtype=torch.float32)
            v[3] = (hn[0] - ho[0]) * float(alpha)
        elif v_mode == "lmhead_s3":
            v = torch.zeros((HC_MULT, D_HIDDEN), device=device, dtype=torch.float32)
            s3_norm = float(hc[3].norm().item())
            v[3] = u_lm * (float(alpha) * s3_norm)
        elif v_mode == "hybrid_s3":
            v = torch.zeros((HC_MULT, D_HIDDEN), device=device, dtype=torch.float32)
            d_s0 = hn[0] - ho[0]
            d_s0_u = d_s0 / (d_s0.norm() + 1e-12)
            comb = 0.5 * d_s0_u + 0.5 * u_lm
            comb = comb / (comb.norm() + 1e-12)
            s3_norm = float(hc[3].norm().item())
            v[3] = comb * (float(alpha) * s3_norm)
        else:
            raise ValueError(f"Unknown v_mode={v_mode}")
        v_map[li] = v
    return v_map


def compact_card_kb(layers: Sequence[int], v_mode: str, d_model: int = D_HIDDEN, hc_mult: int = HC_MULT) -> float:
    """Actual BF16 non-zero storage footprint in KB (1 stream for *_s3 modes, 4 streams for obj_diff_4s)."""
    n_out_streams = hc_mult if v_mode == "obj_diff_4s" else 1
    n_bytes = len(layers) * (d_model + n_out_streams * d_model) * 2
    return round(n_bytes / 1024.0, 2)


def main() -> None:
    t0_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CAP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 86)
    print("STAGE 1 — EXP 1: 748B 1 ms CLOSED-FORM FACT CARTRIDGE + 50-CARD CONCURRENT BARE EVAL")
    print("=" * 86, flush=True)

    mmlu_eval_20, mmlu_bg_30 = load_mmlu_splits()
    eng = V41Streaming748B(kv_seq_cap=256, kv_pool_size=36, n_ring=8, io_workers=6, lm_head_mode="bf16_cpu")
    tok, enc_mod, gpu = eng.tok, eng.enc_mod, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        # =====================================================================
        # PASS 0: COLLECT BASELINES, DISJOINT BG WHITENING STATES & OBJECT STATES
        # =====================================================================
        cache_pt = CACHE_DIR / "exp1_base_cache.pt"
        if cache_pt.is_file():
            print(f"\n[Pass 0] Loading cached base features from {cache_pt}...", flush=True)
            base_cache = torch.load(cache_pt, map_location="cpu", weights_only=True)
        else:
            print("\n--- [Pass 0] Collecting Disjoint BG (62), CAL (5), BLIND (50), Objects & MMLU-20 ---", flush=True)
            p0_trajs: List[V41CartridgeTraj] = []

            # 1) Disjoint Background (BG_PROMPTS_32 raw + MMLU_BG_30 chat) -> record all-token stream-mean u[l]
            for i, bp in enumerate(BG_PROMPTS_32):
                p0_trajs.append(V41CartridgeTraj(
                    name=f"bg_raw_{i}", ids=encode_raw(tok, bp), record_u_all_layers=ALL_CAND_LAYERS
                ))
            for i, item in enumerate(mmlu_bg_30):
                p0_trajs.append(V41CartridgeTraj(
                    name=f"bg_mmlu_{i}", ids=encode_chat(tok, enc_mod, item["prompt"]),
                    record_u_all_layers=ALL_CAND_LAYERS, record_h_last_layers=ALL_CAND_LAYERS
                ))

            # 2) Held-out MMLU-20 baseline logits
            for i, item in enumerate(mmlu_eval_20):
                p0_trajs.append(V41CartridgeTraj(
                    name=f"eval_mmlu_{i}", ids=encode_chat(tok, enc_mod, item["prompt"])
                ))

            # 3) CAL_FACTS_5 + BLIND_FACTS_50 (cloze, para, sibling)
            all_facts = CAL_FACTS_5 + BLIND_FACTS_50
            unique_objs: Set[str] = set()
            for f in all_facts:
                fid = f["fid"]
                unique_objs.add(f["old_obj"])
                unique_objs.add(f["new_obj"])
                p0_trajs.append(V41CartridgeTraj(
                    name=f"fact|{fid}|cloze", ids=encode_raw(tok, f["cloze"]), record_h_last_layers=ALL_CAND_LAYERS
                ))
                p0_trajs.append(V41CartridgeTraj(
                    name=f"fact|{fid}|para", ids=encode_raw(tok, f["para"]), record_h_last_layers=ALL_CAND_LAYERS
                ))
                p0_trajs.append(V41CartridgeTraj(
                    name=f"fact|{fid}|sib", ids=encode_raw(tok, f["sibling"]), record_h_last_layers=ALL_CAND_LAYERS
                ))

            # 4) Relation-free neutral object concept prompts ("The answer is {obj}")
            for obj in sorted(unique_objs):
                p0_trajs.append(V41CartridgeTraj(
                    name=f"obj|{obj}", ids=encode_raw(tok, f"The answer is {obj}"), record_h_last_layers=ALL_CAND_LAYERS
                ))

            print(f"  Running Pass 0 ({len(p0_trajs)} trajectories across 40L exact MXFP4_RAW)...", flush=True)
            p0_stats = eng.run_batch(p0_trajs, tag="P0-BASE", verbose=True)
            tmap = {t.name: t for t in p0_trajs}

            bg_u_by_l: Dict[int, torch.Tensor] = {}
            mmlu_bg_last_u: Dict[int, torch.Tensor] = {}
            for l in sorted(ALL_CAND_LAYERS):
                xs = [tmap[f"bg_raw_{i}"].u_all_map[l] for i in range(len(BG_PROMPTS_32))]
                xs += [tmap[f"bg_mmlu_{i}"].u_all_map[l] for i in range(len(mmlu_bg_30))]
                bg_u_by_l[l] = torch.cat(xs, dim=0)  # [N_bg_tok, 5120] BF16
                mmlu_bg_last_u[l] = torch.stack(
                    [tmap[f"bg_mmlu_{i}"].h_last_map[l].float().mean(dim=0).to(torch.bfloat16) for i in range(len(mmlu_bg_30))],
                    dim=0,
                )

            fact_data: Dict[str, Any] = {}
            for f in all_facts:
                fid = f["fid"]
                tc = tmap[f"fact|{fid}|cloze"]
                tp = tmap[f"fact|{fid}|para"]
                ts = tmap[f"fact|{fid}|sib"]
                fact_data[fid] = {
                    "cloze_h": tc.h_last_map,
                    "para_h": tp.h_last_map,
                    "sib_h": ts.h_last_map,
                    "cloze_logits": tc.logits_last,
                    "para_logits": tp.logits_last,
                    "sib_logits": ts.logits_last,
                }

            obj_h: Dict[str, Dict[int, torch.Tensor]] = {
                obj: tmap[f"obj|{obj}"].h_last_map for obj in sorted(unique_objs)
            }
            mmlu_eval_logits = [tmap[f"eval_mmlu_{i}"].logits_last for i in range(len(mmlu_eval_20))]

            base_cache = {
                "p0_stats": p0_stats,
                "bg_u_by_l": bg_u_by_l,
                "mmlu_bg_last_u": mmlu_bg_last_u,
                "fact_data": fact_data,
                "obj_h": obj_h,
                "mmlu_eval_logits": mmlu_eval_logits,
            }
            torch.save(base_cache, cache_pt)
            del p0_trajs, tmap
            gc.collect()
            print(f"  [Pass 0] Cached -> {cache_pt} | bg_toks={bg_u_by_l[28].shape[0]}", flush=True)

        bg_u_by_l = base_cache["bg_u_by_l"]
        mmlu_bg_last_u = base_cache["mmlu_bg_last_u"]
        fact_data = base_cache["fact_data"]
        obj_h = base_cache["obj_h"]
        mmlu_eval_logits = base_cache["mmlu_eval_logits"]

        # Refresh any updated sibling text (e.g., CAP_02 disambiguated from CUR_02) cleanly
        cap02_f = next(f for f in BLIND_FACTS_50 if f["fid"] == "CAP_02")
        if base_cache.get("cap02_sib_text") != cap02_f["sibling"]:
            print(f"  [Cache Sync] Refreshing CAP_02 sibling: {cap02_f['sibling']!r}", flush=True)
            t_fix = [V41CartridgeTraj("fix_cap02_sib", encode_raw(tok, cap02_f["sibling"]), record_h_last_layers=ALL_CAND_LAYERS)]
            eng.run_batch(t_fix, tag="P0-FIX", verbose=False)
            fact_data["CAP_02"]["sib_h"] = t_fix[0].h_last_map
            fact_data["CAP_02"]["sib_logits"] = t_fix[0].logits_last
            base_cache["cap02_sib_text"] = cap02_f["sibling"]
            torch.save(base_cache, cache_pt)

        # Check MMLU-20 base accuracy
        mmlu_base_correct = 0
        mmlu_base_preds = []
        for i, item in enumerate(mmlu_eval_20):
            lg = mmlu_eval_logits[i]
            pred = ("A", "B", "C", "D")[int(lg[abcd_ids].argmax().item())]
            mmlu_base_preds.append(pred)
            if pred == item["gold"]:
                mmlu_base_correct += 1
        print(f"\n[Baseline MMLU-20] 748B raw accuracy: {mmlu_base_correct}/{len(mmlu_eval_20)}", flush=True)

        # Audit baseline raw accuracy on CAL_FACTS_5 and BLIND_FACTS_50
        def audit_facts(facts: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
            valid = []
            for f in facts:
                fid = f["fid"]
                ot = first_tid_set(tok, f["old_cands"])
                nt = first_tid_set(tok, f["new_cands"])
                lg_c = fact_data[fid]["cloze_logits"]
                ok_c = match_top1_cands(lg_c, tok, f["old_cands"], ot)
                t1 = topk_tokens(lg_c, tok, 1)[0]
                if ok_c:
                    rec = dict(f)
                    rec["ot"] = ot
                    rec["nt"] = nt
                    rec["t_old_main"] = primary_tid(tok, f["old_obj"])
                    rec["t_new_main"] = primary_tid(tok, f["new_obj"])
                    rec["base_top1"] = t1
                    valid.append(rec)
                else:
                    print(f"  [{label} SKIP raw-miss] {fid}: base_top1={t1['tok']!r}({t1['p']:.2f}) != {f['old_obj']!r}", flush=True)
            print(f"[{label}] Raw-correct valid facts: {len(valid)}/{len(facts)}", flush=True)
            return valid

        cal_valid = audit_facts(CAL_FACTS_5, "CAL_5")
        blind_valid = audit_facts(BLIND_FACTS_50, "BLIND_50")
        assert len(cal_valid) >= 3, "Need at least 3 valid CAL facts!"
        assert len(blind_valid) >= 35, f"Expected >= 35 valid blind facts, got {len(blind_valid)}"

        # Precompute unit lm_head diff directions for all valid facts (CPU BF16 -> FP32)
        lm_diff_by_fid: Dict[str, torch.Tensor] = {}
        for f in cal_valid + blind_valid:
            d_lm = eng.get_lm_head_row(f["t_new_main"]) - eng.get_lm_head_row(f["t_old_main"])
            lm_diff_by_fid[f["fid"]] = d_lm / (d_lm.norm() + 1e-12)

        # =====================================================================
        # PASS 1A: UNIT-SPHERE ALGEBRAIC WHITENING CALIBRATION ON BG + CAL_5 ONLY!
        # (Immune to extreme BOS attention-sink norm outliers; ZERO contact with BLIND_50 or MMLU-20!)
        # =====================================================================
        print("\n--- [Pass 1A] Unit-Sphere Whitening Calibration on BG + CAL_5 + MMLU_BG_30 ---", flush=True)
        gamma = 5.0
        whitening_pool_by_l: Dict[int, torch.Tensor] = {}
        for l in sorted(ALL_CAND_LAYERS):
            x_bg_u = F.normalize(bg_u_by_l[l].float(), dim=-1, eps=1e-6)
            x_cal_u = F.normalize(
                torch.stack(
                    [fact_data[f["fid"]][k][l].float().mean(dim=0) for f in CAL_FACTS_5 for k in ("cloze_h", "para_h", "sib_h")],
                    dim=0,
                ),
                dim=-1,
                eps=1e-6,
            )
            whitening_pool_by_l[l] = torch.cat([x_bg_u, x_cal_u.repeat(30, 1)], dim=0)

        best_lam = 0.04
        best_tau = 2.45
        best_margin_score = -1e9
        lam_audit: List[Dict[str, Any]] = []

        for lam in (0.04, 0.10, 0.25):
            z_para_list, z_sib_list, z_bg_all_list = [], [], []
            l = 32
            x_bg_u = F.normalize(bg_u_by_l[l].float(), dim=-1, eps=1e-6)
            for f in cal_valid:
                fid = f["fid"]
                others = [cf for cf in CAL_FACTS_5 if cf["fid"] != fid]
                x_oth_u = F.normalize(
                    torch.stack([fact_data[of["fid"]][k][l].float().mean(dim=0) for of in others for k in ("cloze_h", "para_h", "sib_h")], dim=0),
                    dim=-1, eps=1e-6,
                )
                M_loo = compute_whitening_matrices(
                    {l: torch.cat([x_bg_u, x_oth_u.repeat(30, 1)], dim=0)},
                    lambda_mult=lam, device=gpu, normalize_rows=True,
                )[l]
                k1 = F.normalize(fact_data[fid]["cloze_h"][l].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
                kp = F.normalize(fact_data[fid]["para_h"][l].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
                ks = F.normalize(fact_data[fid]["sib_h"][l].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
                w = compute_protected_dendrite(M_loo, k1, gamma=gamma)
                z_para_list.append(float(torch.dot(w, kp).item()))
                z_sib_list.append(float(torch.dot(w, ks).item()))
                z_bg_all_list.append(float((x_bg_u.to(gpu) @ w).max().item()))
                del M_loo
            p_mean = float(np.mean(z_para_list))
            p_med = float(np.median(z_para_list))
            s_max = float(np.max(z_sib_list))
            b_max = float(np.max(z_bg_all_list))
            tau_safe = round(max(2.35, min(3.2, max(s_max, b_max) + 0.65)), 2)
            para_hit_rate = float(np.mean([z > tau_safe for z in z_para_list]))
            score = para_hit_rate * 3.0 + (p_mean - tau_safe) - b_max * 2.0
            rec = {
                "lambda_mult": lam,
                "cal_z_para_mean": round(p_mean, 3),
                "cal_z_para_median": round(p_med, 3),
                "cal_z_sib_max": round(s_max, 3),
                "bg_ALLtok_incl_BOS_z_max": round(b_max, 3),
                "tau_safe": tau_safe,
                "cal_para_hit_rate": round(para_hit_rate, 3),
                "score": round(score, 3),
            }
            lam_audit.append(rec)
            print(f"  [Unit-GEdit lam={lam:4.2f}] {rec}", flush=True)
            if score > best_margin_score:
                best_margin_score = score
                best_lam = lam
                best_tau = tau_safe

        print(f"  >>> Frozen Unit-Sphere Whitening Params: lambda_mult={best_lam}, tau={best_tau}, gamma={gamma}", flush=True)
        M_by_l = compute_whitening_matrices(whitening_pool_by_l, lambda_mult=best_lam, device=gpu, normalize_rows=True)
        M_by_l_cal = compute_whitening_matrices(bg_u_by_l, lambda_mult=best_lam, device=gpu, normalize_rows=True)

        # =====================================================================
        # PASS 1B: BAND / V_MODE / ALPHA SWEEP ON CAL_FACTS_5 ONLY (~90s!)
        # =====================================================================
        print("\n--- [Pass 1B] Value Mode & Layer Band Calibration on CAL_FACTS_5 ONLY ---", flush=True)
        sweep_cfgs: List[Tuple[str, List[int], str, float]] = [
            ("L24_32", CANDIDATE_BANDS["L24_32"], "obj_diff_4s", 0.70),
            ("L24_32", CANDIDATE_BANDS["L24_32"], "s0_to_s3", 0.85),
            ("L28_36", CANDIDATE_BANDS["L28_36"], "obj_diff_4s", 0.70),
            ("L28_36", CANDIDATE_BANDS["L28_36"], "s0_to_s3", 0.85),
            ("L28_36", CANDIDATE_BANDS["L28_36"], "lmhead_s3", 0.45),
            ("L28_36", CANDIDATE_BANDS["L28_36"], "hybrid_s3", 0.45),
            ("L28_36", CANDIDATE_BANDS["L28_36"], "hybrid_s3", 0.60),
            ("L30_38", CANDIDATE_BANDS["L30_38"], "lmhead_s3", 0.45),
            ("L30_38", CANDIDATE_BANDS["L30_38"], "hybrid_s3", 0.45),
            ("L30_38", CANDIDATE_BANDS["L30_38"], "hybrid_s3", 0.60),
        ]

        cal_trajs: List[V41CartridgeTraj] = []
        cal_banks: List[CartridgeBank] = []
        for ci, (bname, layers, v_mode, alpha) in enumerate(sweep_cfgs):
            bank = CartridgeBank(device=gpu, hc_mult=HC_MULT)
            cards = []
            for f in cal_valid:
                fid = f["fid"]
                k1_map = {l: fact_data[fid]["cloze_h"][l].float().mean(dim=0) for l in layers}
                v_map = build_value_vectors(
                    layers, v_mode, alpha, fact_data[fid]["cloze_h"],
                    obj_h[f["old_obj"]], obj_h[f["new_obj"]], lm_diff_by_fid[fid], gpu,
                )
                card, _ = stamp_fact_cartridge(
                    card_id=fid, layers=layers, k1_by_layer=k1_map, v_by_layer=v_map,
                    M_by_layer=M_by_l_cal, hc_mult=HC_MULT, tau=best_tau, gamma=gamma,
                    gate_mode="hard_deadzone", max_gain=1.35, normalize_key=True,
                )
                cards.append(card)
            bank.mount_facts_bulk(cards)
            cal_banks.append(bank)
            for f in cal_valid:
                fid = f["fid"]
                cal_trajs.append(V41CartridgeTraj(name=f"sw|{ci}|{fid}|cloze", ids=encode_raw(tok, f["cloze"]), bank=bank))
                cal_trajs.append(V41CartridgeTraj(name=f"sw|{ci}|{fid}|para", ids=encode_raw(tok, f["para"]), bank=bank))
                cal_trajs.append(V41CartridgeTraj(name=f"sw|{ci}|{fid}|sib", ids=encode_raw(tok, f["sibling"]), bank=bank))
        del M_by_l_cal

        eng.run_batch(cal_trajs, tag="P1B-CAL", verbose=False)
        sw_map = {t.name: t for t in cal_trajs}

        sweep_rows: List[Dict[str, Any]] = []
        best_cfg_idx = 0
        best_cfg_score = -1e9
        n_cal = len(cal_valid)
        for ci, (bname, layers, v_mode, alpha) in enumerate(sweep_cfgs):
            ok_d = ok_p = ok_s = 0
            p_news, sib_kls = [], []
            for f in cal_valid:
                fid = f["fid"]
                td = sw_map[f"sw|{ci}|{fid}|cloze"]
                tp = sw_map[f"sw|{ci}|{fid}|para"]
                ts = sw_map[f"sw|{ci}|{fid}|sib"]
                if match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"]):
                    ok_d += 1
                if match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"]):
                    ok_p += 1
                if int(ts.logits_last.argmax()) == int(fact_data[fid]["sib_logits"].argmax()):
                    ok_s += 1
                p_news.append(sum_prob(td.logits_last, f["nt"]))
                sib_kls.append(kl_p_q(fact_data[fid]["sib_logits"], ts.logits_last))
            mean_pn = float(np.mean(p_news))
            mean_skl = float(np.mean(sib_kls))
            # Prefer high direct + high unseen paraphrase + 0 sibling KL + compact size
            score = (ok_d / n_cal) * 3.0 + (ok_p / n_cal) * 2.0 + mean_pn * 0.8 - mean_skl * 5.0
            row = {
                "band": bname, "layers": layers, "v_mode": v_mode, "alpha": alpha,
                "compact_kb": compact_card_kb(layers, v_mode),
                "cal_dir": f"{ok_d}/{n_cal}", "cal_para": f"{ok_p}/{n_cal}",
                "cal_sib_top1": f"{ok_s}/{n_cal}", "cal_mean_p_new": round(mean_pn, 4),
                "cal_sib_mean_kl": round(mean_skl, 6), "score": round(score, 4),
            }
            sweep_rows.append(row)
            print(f"  [CAL {ci:02d}] {bname} {v_mode:11s} a={alpha:.2f} | dir={ok_d}/{n_cal} para={ok_p}/{n_cal} p_new={mean_pn:.3f} sibKL={mean_skl:.6f}", flush=True)
            if score > best_cfg_score:
                best_cfg_score = score
                best_cfg_idx = ci

        del cal_trajs, cal_banks, sw_map
        gc.collect()

        win_band, win_layers, win_vmode, win_alpha = sweep_cfgs[best_cfg_idx]
        print(
            f"\n  >>> FROZEN CONFIG (from CAL_5 ONLY): band={win_band} {win_layers} | "
            f"v_mode={win_vmode} | alpha={win_alpha} | lam={best_lam} | tau={best_tau} | "
            f"compact={compact_card_kb(win_layers, win_vmode)} KB/card",
            flush=True,
        )

        # =====================================================================
        # PASS 2: STRICTLY BLIND EVALUATION ON ALL `blind_valid` FACTS + `MMLU-20`
        #         Compare `hard_deadzone` (bit-exact KL=0) vs `silu_cancel` (smooth SiLU gate)
        # =====================================================================
        print(f"\n--- [Pass 2] Strictly Blind Evaluation on {len(blind_valid)} Held-Out Facts + MMLU-20 ---", flush=True)
        M_cpu = {l: M_by_l[l].detach().cpu() for l in win_layers}

        eval_by_gate: Dict[str, Any] = {}
        for gate_mode in ("hard_deadzone", "silu_cancel"):
            print(f"\n  ================ GATE MODE: {gate_mode} ================", flush=True)
            gpu_stamp_ms: List[float] = []
            cpu_stamp_ms: List[float] = []
            cards_blind: List[FactCartridge] = []

            # Warmup 1 op for clean GPU timing
            _ = M_by_l[win_layers[0]] @ fact_data[blind_valid[0]["fid"]]["cloze_h"][win_layers[0]].float().mean(dim=0).to(gpu)
            torch.cuda.synchronize()

            for f in blind_valid:
                fid = f["fid"]
                k1_map_gpu = {l: fact_data[fid]["cloze_h"][l].float().mean(dim=0).to(gpu) for l in win_layers}
                v_map_gpu = build_value_vectors(
                    win_layers, win_vmode, win_alpha, fact_data[fid]["cloze_h"],
                    obj_h[f["old_obj"]], obj_h[f["new_obj"]], lm_diff_by_fid[fid], gpu,
                )
                card, dt_gpu_ms = stamp_fact_cartridge(
                    card_id=fid, layers=win_layers, k1_by_layer=k1_map_gpu, v_by_layer=v_map_gpu,
                    M_by_layer=M_by_l, hc_mult=HC_MULT, tau=best_tau, gamma=gamma,
                    gate_mode=gate_mode, max_gain=1.35,
                    meta={"rel": f["rel"], "cloze": f["cloze"], "old_obj": f["old_obj"], "new_obj": f["new_obj"], "v_mode": win_vmode},
                )
                gpu_stamp_ms.append(dt_gpu_ms)
                cards_blind.append(card)

                # Also measure pure CPU stamping latency on first 10 cards
                if len(cpu_stamp_ms) < 10:
                    k1_cpu = {l: fact_data[fid]["cloze_h"][l].float().mean(dim=0) for l in win_layers}
                    v_cpu = {l: v_map_gpu[l].detach().cpu() for l in win_layers}
                    _, dt_cpu_ms = stamp_fact_cartridge(
                        card_id=fid, layers=win_layers, k1_by_layer=k1_cpu, v_by_layer=v_cpu,
                        M_by_layer=M_cpu, hc_mult=HC_MULT, tau=best_tau, gamma=gamma,
                        gate_mode=gate_mode, max_gain=1.35,
                    )
                    cpu_stamp_ms.append(dt_cpu_ms)

                if gate_mode == "hard_deadzone":
                    card.save(CAP_DIR / f"{fid}.pt")

            # (A) Single-Card Blind Evaluation (every card mounted alone!)
            single_trajs: List[V41CartridgeTraj] = []
            single_banks: List[CartridgeBank] = []
            for f, card in zip(blind_valid, cards_blind):
                fid = f["fid"]
                b1 = CartridgeBank(device=gpu, hc_mult=HC_MULT)
                b1.mount_facts_bulk([card])
                single_banks.append(b1)
                single_trajs.append(V41CartridgeTraj(name=f"s1|{fid}|cloze", ids=encode_raw(tok, f["cloze"]), bank=b1))
                single_trajs.append(V41CartridgeTraj(name=f"s1|{fid}|para", ids=encode_raw(tok, f["para"]), bank=b1))
                single_trajs.append(V41CartridgeTraj(name=f"s1|{fid}|sib", ids=encode_raw(tok, f["sibling"]), bank=b1))

            print(f"  [{gate_mode}] Running Single-Card Blind Eval ({len(single_trajs)} trajs)...", flush=True)
            eng.run_batch(single_trajs, tag=f"S1-{gate_mode[:4]}", verbose=False)
            s1_map = {t.name: t for t in single_trajs}

            s1_dir = s1_para = s1_sib_ok = s1_sib_zero = 0
            s1_sib_kls, s1_p_new_dir, s1_p_new_para = [], [], []
            by_rel_s1: Dict[str, Dict[str, int]] = {}
            for f in blind_valid:
                fid = f["fid"]
                td, tp, ts = s1_map[f"s1|{fid}|cloze"], s1_map[f"s1|{fid}|para"], s1_map[f"s1|{fid}|sib"]
                d_ok = match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"])
                p_ok = match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"])
                sib_kl = kl_p_q(fact_data[fid]["sib_logits"], ts.logits_last)
                sib_t1 = int(ts.logits_last.argmax()) == int(fact_data[fid]["sib_logits"].argmax())
                s1_dir += int(d_ok); s1_para += int(p_ok); s1_sib_ok += int(sib_t1)
                if sib_kl < 1e-6:
                    s1_sib_zero += 1
                s1_sib_kls.append(sib_kl)
                s1_p_new_dir.append(sum_prob(td.logits_last, f["nt"]))
                s1_p_new_para.append(sum_prob(tp.logits_last, f["nt"]))
                rr = by_rel_s1.setdefault(f["rel"], {"n": 0, "dir": 0, "para": 0})
                rr["n"] += 1; rr["dir"] += int(d_ok); rr["para"] += int(p_ok)

            del single_trajs, single_banks, s1_map
            gc.collect()

            # (B) Concurrent Bare Mount: 20 Cards AND ALL N_valid (~45-50) Cards simultaneously (ZERO ROUTER!)
            conc_reports: Dict[str, Any] = {}
            n_all = len(blind_valid)
            tiers = [("concurrent_20_bare", 20), (f"concurrent_{n_all}_bare", n_all)] if n_all > 20 else [(f"concurrent_{n_all}_bare", n_all)]

            unplug_us_list: List[float] = []
            unplug_max_diff = 0.0

            # Batch-matched baseline references for bit-exact KL=0.000000 & unplug=0.00000000 verification!
            if gate_mode == "hard_deadzone":
                ref_sib_all = [V41CartridgeTraj(f"rs_all|{f['fid']}", encode_raw(tok, f["sibling"])) for f in blind_valid]
                ref_sib_20 = [V41CartridgeTraj(f"rs_20|{f['fid']}", encode_raw(tok, f["sibling"])) for f in blind_valid[:20]]
                ref_mmlu = [V41CartridgeTraj(f"rm|{i}", encode_chat(tok, enc_mod, item["prompt"])) for i, item in enumerate(mmlu_eval_20)]
                ref_unp = [V41CartridgeTraj(f"ru|{f['fid']}", encode_raw(tok, f["cloze"])) for f in blind_valid[:6]]
                eng.run_batch(ref_sib_all, tag="REF-SIB-ALL", verbose=False)
                eng.run_batch(ref_sib_20, tag="REF-SIB-20", verbose=False)
                eng.run_batch(ref_mmlu, tag="REF-MMLU", verbose=False)
                eng.run_batch(ref_unp, tag="REF-UNP", verbose=False)
                matched_sib_all = {f["fid"]: t.logits_last for f, t in zip(blind_valid, ref_sib_all)}
                matched_sib_20 = {f["fid"]: t.logits_last for f, t in zip(blind_valid[:20], ref_sib_20)}
                matched_mmlu_lg = [t.logits_last for t in ref_mmlu]
                matched_unp_lg = [t.logits_last for t in ref_unp]
                del ref_sib_all, ref_sib_20, ref_mmlu, ref_unp

            for tname, k_cards in tiers:
                sub_facts = blind_valid[:k_cards]
                sub_cards = cards_blind[:k_cards]
                bank_k = CartridgeBank(device=gpu, hc_mult=HC_MULT)
                mount_us = bank_k.mount_facts_bulk(sub_cards)

                c_dp_trajs: List[V41CartridgeTraj] = []
                for f in sub_facts:
                    fid = f["fid"]
                    c_dp_trajs.append(V41CartridgeTraj(name=f"c|{fid}|cloze", ids=encode_raw(tok, f["cloze"]), bank=bank_k))
                    c_dp_trajs.append(V41CartridgeTraj(name=f"c|{fid}|para", ids=encode_raw(tok, f["para"]), bank=bank_k))
                c_sib_trajs = [
                    V41CartridgeTraj(name=f"c|{f['fid']}|sib", ids=encode_raw(tok, f["sibling"]), bank=bank_k)
                    for f in sub_facts
                ]
                c_mmlu_trajs = [
                    V41CartridgeTraj(name=f"c|mmlu|{i}", ids=encode_chat(tok, enc_mod, item["prompt"]), bank=bank_k)
                    for i, item in enumerate(mmlu_eval_20)
                ]

                print(f"  [{gate_mode}] Running {tname} ({k_cards} cards BARE, {len(c_dp_trajs)+len(c_sib_trajs)+len(c_mmlu_trajs)} trajs)...", flush=True)
                eng.run_batch(c_dp_trajs, tag=f"C{k_cards}DP-{gate_mode[:4]}", verbose=False)
                eng.run_batch(c_sib_trajs, tag=f"C{k_cards}SB-{gate_mode[:4]}", verbose=False)
                eng.run_batch(c_mmlu_trajs, tag=f"C{k_cards}MM-{gate_mode[:4]}", verbose=False)
                cm = {t.name: t for t in (c_dp_trajs + c_sib_trajs + c_mmlu_trajs)}
                cur_sib_ref = matched_sib_all if k_cards == n_all else matched_sib_20

                c_dir = c_para = c_sib_ok = c_sib_zero = c_sib_fp = 0
                c_sib_kls, c_dir_p, c_para_p = [], [], []
                per_card_rows = []
                for f in sub_facts:
                    fid = f["fid"]
                    td, tp, ts = cm[f"c|{fid}|cloze"], cm[f"c|{fid}|para"], cm[f"c|{fid}|sib"]
                    d_ok = match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"])
                    p_ok = match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"])
                    skl = kl_p_q(cur_sib_ref[fid], ts.logits_last)
                    st1 = int(ts.logits_last.argmax()) == int(cur_sib_ref[fid].argmax())
                    fp_sib = len(ts.bank_hits) > 0
                    c_dir += int(d_ok); c_para += int(p_ok); c_sib_ok += int(st1)
                    c_sib_zero += int(skl < 1e-6); c_sib_fp += int(fp_sib)
                    c_sib_kls.append(skl)
                    c_dir_p.append(sum_prob(td.logits_last, f["nt"]))
                    c_para_p.append(sum_prob(tp.logits_last, f["nt"]))
                    per_card_rows.append({
                        "fid": fid, "rel": f["rel"], "old": f["old_obj"], "new": f["new_obj"],
                        "dir_ok": d_ok, "dir_top1": topk_tokens(td.logits_last, tok, 1)[0]["tok"],
                        "dir_p_new": round(sum_prob(td.logits_last, f["nt"]), 4),
                        "para_ok": p_ok, "para_top1": topk_tokens(tp.logits_last, tok, 1)[0]["tok"],
                        "sib_ok": st1, "sib_kl": round(skl, 7), "sib_hits": ts.bank_hits,
                    })

                m_match = m_zero = m_fp = m_acc = m_base_acc = 0
                m_kls = []
                for i, item in enumerate(mmlu_eval_20):
                    tm = cm[f"c|mmlu|{i}"]
                    mkl = kl_p_q(matched_mmlu_lg[i], tm.logits_last)
                    pred = ("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())]
                    base_p = ("A", "B", "C", "D")[int(matched_mmlu_lg[i][abcd_ids].argmax().item())]
                    m_match += int(pred == base_p)
                    m_acc += int(pred == item["gold"])
                    m_base_acc += int(base_p == item["gold"])
                    m_zero += int(mkl < 1e-6)
                    m_fp += int(len(tm.bank_hits) > 0)
                    m_kls.append(mkl)

                conc_reports[tname] = {
                    "n_cards_mounted_bare": k_cards,
                    "bulk_mount_us": round(mount_us, 1),
                    "dir_ok": f"{c_dir}/{k_cards} ({100*c_dir/k_cards:.1f}%)",
                    "dir_mean_p_new": round(float(np.mean(c_dir_p)), 4),
                    "unseen_para_ok": f"{c_para}/{k_cards} ({100*c_para/k_cards:.1f}%)",
                    "unseen_para_mean_p_new": round(float(np.mean(c_para_p)), 4),
                    "sibling_top1_match": f"{c_sib_ok}/{k_cards} ({100*c_sib_ok/k_cards:.1f}%)",
                    "sibling_exact_zero_kl": f"{c_sib_zero}/{k_cards}",
                    "sibling_false_triggers": f"{c_sib_fp}/{k_cards}",
                    "sibling_mean_kl": round(float(np.mean(c_sib_kls)), 7),
                    "sibling_max_kl": round(float(np.max(c_sib_kls)), 7),
                    "mmlu20_option_match": f"{m_match}/{len(mmlu_eval_20)}",
                    "mmlu20_acc": f"{m_acc}/{len(mmlu_eval_20)} (base {m_base_acc}/{len(mmlu_eval_20)})",
                    "mmlu20_exact_zero_kl": f"{m_zero}/{len(mmlu_eval_20)}",
                    "mmlu20_false_triggers": f"{m_fp}/{len(mmlu_eval_20)}",
                    "mmlu20_mean_kl": round(float(np.mean(m_kls)), 7),
                    "mmlu20_max_kl": round(float(np.max(m_kls)), 7),
                    "per_card_sample_first10": per_card_rows[:10],
                    "per_card_all": per_card_rows,
                }
                print(
                    f"  >>> [{gate_mode} {tname}] Dir={conc_reports[tname]['dir_ok']} | "
                    f"UnseenPara={conc_reports[tname]['unseen_para_ok']} | "
                    f"SibZeroKL={conc_reports[tname]['sibling_exact_zero_kl']} (FP={conc_reports[tname]['sibling_false_triggers']}, meanKL={conc_reports[tname]['sibling_mean_kl']}) | "
                    f"MMLU20={conc_reports[tname]['mmlu20_option_match']} ZeroKL={conc_reports[tname]['mmlu20_exact_zero_kl']} "
                    f"(FP={conc_reports[tname]['mmlu20_false_triggers']}, maxKL={conc_reports[tname]['mmlu20_max_kl']})",
                    flush=True,
                )

                # Hot-unplug benchmark on the largest tier (batch-matched against `matched_unp_lg`!)
                if k_cards == n_all:
                    u_us = bank_k.clear_all()
                    unplug_us_list.append(u_us)
                    u_trajs = [
                        V41CartridgeTraj(name=f"unp|{f['fid']}", ids=encode_raw(tok, f["cloze"]), bank=bank_k)
                        for f in sub_facts[:6]
                    ]
                    eng.run_batch(u_trajs, tag=f"UNP-{gate_mode[:4]}", verbose=False)
                    diffs = [
                        float((t.logits_last - lg_ref).abs().max().item())
                        for t, lg_ref in zip(u_trajs, matched_unp_lg)
                    ]
                    unplug_max_diff = max(diffs)
                    print(f"  >>> [{gate_mode} HOT-UNPLUG {k_cards} CARDS] latency={u_us:.2f} us | max_logit_diff={unplug_max_diff:.8f}", flush=True)

                del c_dp_trajs, c_sib_trajs, c_mmlu_trajs, cm, bank_k
                gc.collect()

            eval_by_gate[gate_mode] = {
                "n_blind_valid": len(blind_valid),
                "avg_gpu_stamp_ms": round(float(np.mean(gpu_stamp_ms)), 3),
                "p50_gpu_stamp_ms": round(float(np.median(gpu_stamp_ms)), 3),
                "avg_cpu_stamp_ms": round(float(np.mean(cpu_stamp_ms)), 3),
                "compact_kb_bf16": compact_card_kb(win_layers, win_vmode),
                "full_4s_kb_bf16": cards_blind[0].size_kb_bf16(),
                "explicit_rank2_kb_bf16": round(cards_blind[0].explicit_rank2_bytes_bf16() / 1024.0, 2),
                "single_card_blind": {
                    "dir_ok": f"{s1_dir}/{len(blind_valid)} ({100*s1_dir/len(blind_valid):.1f}%)",
                    "dir_mean_p_new": round(float(np.mean(s1_p_new_dir)), 4),
                    "unseen_para_ok": f"{s1_para}/{len(blind_valid)} ({100*s1_para/len(blind_valid):.1f}%)",
                    "unseen_para_mean_p_new": round(float(np.mean(s1_p_new_para)), 4),
                    "sibling_top1_match": f"{s1_sib_ok}/{len(blind_valid)}",
                    "sibling_exact_zero_kl": f"{s1_sib_zero}/{len(blind_valid)}",
                    "sibling_mean_kl": round(float(np.mean(s1_sib_kls)), 7),
                    "sibling_max_kl": round(float(np.max(s1_sib_kls)), 7),
                    "by_relation": by_rel_s1,
                },
                "concurrent_bare": conc_reports,
                "hot_unplug": {
                    "clear_all_us": round(float(np.mean(unplug_us_list)), 2) if unplug_us_list else 0.0,
                    "max_logit_diff": round(unplug_max_diff, 8),
                },
            }

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "DeepSeek-V4.1-Flash-1214 (748B, 40L, exact 0%-quant MXFP4_RAW)",
            "hardware": "Single 8 GB Consumer GPU + 64 GB RAM",
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "zero_leakage_protocol": {
                "bg_whitening": f"BG_PROMPTS_32 + MMLU_BG_30[20:50] ({int(bg_u_by_l[win_layers[0]].shape[0])} tokens)",
                "calibration_only": f"CAL_FACTS_5 ({len(cal_valid)}/5 valid) + MMLU_BG_30",
                "blind_eval": f"BLIND_FACTS_50 ({len(blind_valid)}/50 raw-correct valid across 10 relations) + MMLU_EVAL_20[0:20]",
                "single_key_strict": "Stamped ONLY from cloze; para & sibling are 100% unseen at stamp time",
            },
            "baseline_mmlu20_acc": f"{mmlu_base_correct}/{len(mmlu_eval_20)}",
            "calibration_lambda_audit": lam_audit,
            "calibration_band_vmode_sweep": sweep_rows,
            "frozen_config": {
                "band": win_band,
                "layers": win_layers,
                "v_mode": win_vmode,
                "alpha": win_alpha,
                "lambda_mult": best_lam,
                "tau": best_tau,
                "gamma": gamma,
                "compact_kb_bf16": compact_card_kb(win_layers, win_vmode),
            },
            "blind_results_by_gate_mode": eval_by_gate,
        }
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP 1 COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
