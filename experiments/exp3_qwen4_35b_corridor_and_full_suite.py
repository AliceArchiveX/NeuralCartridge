# -*- coding: utf-8 -*-
"""Stage 1 — Exp 3 (Qwen/Qwen4-35B-A3B-FP8, 40L, hc_count=4, d=2048, 8 GB VRAM):
Complete 4-Part Stage 1 Verification Suite on December 2026's #1 35B Open Model:
  Part 1: White-Box `hc_count=4` 4-Stream Dark-Corridor Discovery Scan (4x4 cross-stream matrix!)
  Part 2: 1 ms Closed-Form FactCartridge Stamping + 20-Card & 50-Card Concurrent Bare Eval
          (`hard_deadzone` vs `silu_cancel`, unseen paraphrases, siblings, MMLU-20, hot-unplug)
  Part 3: ~24 KB Dark-Corridor Silent 2-Hop (`Zero-CoT`) Hot-Plug Capsules (strictly zero-leakage!)
  Part 4: Promptless (`system_prompt=""`) Positive Safe Multi-Turn Persona Hot-Plug Theater

Must run under isolated Qwen4 venv:
    `python -B experiments/exp3_qwen4_35b_corridor_and_full_suite.py`
"""
from __future__ import annotations

import gc
import json
import os
import re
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

from benchmarks_data import (
    BG_PROMPTS_32,
    BLIND_FACTS_50,
    CAL_FACTS_5,
    GENERIC_SUBJ_NEG_TEMPLATES,
    ONEHOP_TEMPLATES_BY_REL,
    PERSONA_CALIB_QS,
    PERSONA_MULTITURN_SCRIPT,
    PERSONA_NEUTRAL_SYS,
    PERSONA_SPECS_3,
    TWOHOP_10,
    assert_twohop_zero_leakage,
    load_mmlu_splits,
)
from cartridge_core import (
    CartridgeBank,
    DarkCorridorCapsule,
    FactCartridge,
    PersonaCartridge,
    compute_protected_dendrite,
    compute_whitening_matrices,
    fit_binary_hard_gate,
    stamp_fact_cartridge,
)
from qwen4_35b_adapter import (
    D_HIDDEN_Q4,
    HC_MULT_Q4,
    Qwen4CartridgeTraj,
    Qwen4Streaming35B,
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

RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(Path(__file__).resolve().parent.parent / "runs"))) / "qwen4_35b"
CACHE_DIR = RUN_DIR / "cache"
FACT_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen4_35b/facts"
CORR_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen4_35b/corridors"
PERS_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen4_35b/personas"

SCAN_WINDOWS = [
    ("L20_22", [20, 22]),
    ("L24_26", [24, 26]),
    ("L28_30", [28, 30]),
    ("L32_34", [32, 34]),
]
FACT_BANDS: Dict[str, List[int]] = {
    "L24_32": [24, 26, 28, 30, 32],
    "L28_36": [28, 30, 32, 34, 36],
    "L30_38": [30, 32, 34, 36, 38],
}
ALL_FACT_LAYERS: Set[int] = set(l for ls in FACT_BANDS.values() for l in ls)
PERSONA_LAYERS = [14, 16, 18, 20, 22, 24, 26, 28]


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
    ids = tok.encode(" " + word.strip(), add_special_tokens=False)
    if not ids:
        ids = tok.encode(word.strip(), add_special_tokens=False)
    return int(ids[0])


def find_subject_last_token_pos(tok: Any, ids: Sequence[int], subject: str) -> int:
    subj_low = subject.strip().lower()
    acc = ""
    for i, tid in enumerate(ids):
        acc += tok.decode([int(tid)], skip_special_tokens=False)
        if subj_low in acc.lower():
            return i
    last_w = subj_low.split()[-1]
    acc = ""
    for i, tid in enumerate(ids):
        acc += tok.decode([int(tid)], skip_special_tokens=False)
        if last_w in acc.lower():
            return i
    return max(1, len(ids) // 2)


def text_matches_any(text: str, targets: Sequence[str]) -> bool:
    tl = text.strip().lower()
    for t in targets:
        w = t.strip().lower()
        if w and re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", tl):
            return True
    return False


def bridge_aliases(bridge: str) -> List[str]:
    b = bridge.strip()
    extra = {
        "England": ["England", "United Kingdom", "UK", "Britain", "Great Britain"],
        "United Kingdom": ["United Kingdom", "UK", "Britain", "Great Britain", "England"],
    }
    return extra.get(b, [b])


def ans_aliases(ans: str, cands: Sequence[str]) -> List[str]:
    out = {ans.strip()}
    for c in cands:
        cs = c.strip()
        if len(cs) >= 3:
            out.add(cs)
    return sorted(out)


def build_q4_value_vectors(
    layers: Sequence[int],
    v_mode: str,
    alpha: float,
    dst_stream: int,
    src_stream: int,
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
        ho = h_old_obj_by_l[li].to(device=device, dtype=torch.float32)
        hn = h_new_obj_by_l[li].to(device=device, dtype=torch.float32)
        hc = h_cloze_by_l[li].to(device=device, dtype=torch.float32)
        if v_mode == "obj_diff_4s":
            v = (hn - ho) * float(alpha)
        elif v_mode == "corridor_1s":
            v = torch.zeros((HC_MULT_Q4, D_HIDDEN_Q4), device=device, dtype=torch.float32)
            v[dst_stream] = (hn[src_stream] - ho[src_stream]) * float(alpha)
        elif v_mode == "lmhead_4s":
            norms = hc.norm(dim=-1, keepdim=True)  # [4, 1]
            v = u_lm.unsqueeze(0) * (float(alpha) * norms)
        elif v_mode == "lmhead_1s":
            v = torch.zeros((HC_MULT_Q4, D_HIDDEN_Q4), device=device, dtype=torch.float32)
            v[dst_stream] = u_lm * (float(alpha) * float(hc[dst_stream].norm().item()))
        elif v_mode == "hybrid_4s":
            dh = hn - ho
            dh_u = dh / (dh.norm(dim=-1, keepdim=True) + 1e-12)
            comb = 0.5 * dh_u + 0.5 * u_lm.unsqueeze(0)
            comb = comb / (comb.norm(dim=-1, keepdim=True) + 1e-12)
            v = comb * (float(alpha) * hc.norm(dim=-1, keepdim=True))
        else:
            raise ValueError(f"Unknown v_mode={v_mode}")
        v_map[li] = v
    return v_map


def compact_kb_q4(layers: Sequence[int], v_mode: str) -> float:
    n_s = 1 if v_mode.endswith("_1s") else HC_MULT_Q4
    return round(len(layers) * (D_HIDDEN_Q4 + n_s * D_HIDDEN_Q4) * 2 / 1024.0, 2)


def main() -> None:
    t0_all = time.perf_counter()
    for d in (RUN_DIR, CACHE_DIR, FACT_CAP_DIR, CORR_CAP_DIR, PERS_CAP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STAGE 1 — EXP 3: QWEN4-35B-A3B-FP8 (hc_count=4) FULL 4-PART NEURAL CARTRIDGE SUITE")
    print("=" * 88, flush=True)

    mmlu_eval_20, mmlu_bg_30 = load_mmlu_splits()
    eng = Qwen4Streaming35B(chunk_size=48)
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        # =====================================================================
        # PART 1: WHITE-BOX `hc_count=4` 4-STREAM DARK-CORRIDOR DISCOVERY SCAN!
        # =====================================================================
        print("\n================ [PART 1] QWEN4-35B `hc_count=4` DARK-CORRIDOR SCAN ================", flush=True)
        scan_cases = TWOHOP_10[:4]  # TH01..TH04 (Newton, Eiffel, Colosseum, Curie)
        scan_bridges = sorted({t for c in scan_cases for t in (c["bridge_old_prompt"], c["bridge_new_prompt"])})

        p1a_trajs: List[Qwen4CartridgeTraj] = []
        for c in scan_cases:
            p1a_trajs.append(Qwen4CartridgeTraj(f"base|{c['cid']}", encode_raw(tok, c["q2_raw"])))
        for bt in scan_bridges:
            p1a_trajs.append(Qwen4CartridgeTraj(f"br|{bt}", encode_raw(tok, bt), record_h_last=True))
        eng.run_batch(p1a_trajs, tag="Q4-P1-BASE", verbose=True)
        p1m = {t.name: t for t in p1a_trajs}

        picked_scan = []
        scan_base_info = {}
        for c in scan_cases:
            cid = c["cid"]
            ot = first_tid_set(tok, c["old_cands"])
            nt = first_tid_set(tok, c["new_cands"])
            lg = p1m[f"base|{cid}"].logits_last
            po, pn = sum_prob(lg, ot), sum_prob(lg, nt)
            t3 = topk_tokens(lg, tok, 3)
            scan_base_info[cid] = {"top3": t3, "p_old": round(po, 5), "p_new": round(pn, 6)}
            print(f"  [SCAN BASE {cid:18s}] p_old={po:.4f} p_new={pn:.6f} top1={t3[0]}", flush=True)
            if po >= 0.25:
                rec = dict(c)
                rec["ot"], rec["nt"], rec["base_lg"] = ot, nt, lg
                picked_scan.append(rec)
        picked_scan = picked_scan[:3]
        assert len(picked_scan) >= 1, "No valid 2-hop scan case found on Qwen4!"

        # Self-stream scan (picked x 4 windows x 4 streams) + Full 4x4 cross-stream matrix on picked[0] at L24_26 & L28_30!
        p1b_trajs: List[Qwen4CartridgeTraj] = []
        for c in picked_scan:
            delta = (p1m[f"br|{c['bridge_new_prompt']}"].h_last.float()
                     - p1m[f"br|{c['bridge_old_prompt']}"].h_last.float())  # [40, 4, 2048]
            q_ids = encode_raw(tok, c["q2_raw"])
            for wname, llist in SCAN_WINDOWS:
                for s in range(HC_MULT_Q4):
                    av = {}
                    for li in llist:
                        v = torch.zeros((HC_MULT_Q4, D_HIDDEN_Q4), dtype=torch.float32)
                        v[s] = delta[li, s]
                        av[li] = v
                    p1b_trajs.append(Qwen4CartridgeTraj(f"own|{c['cid']}|{wname}|S{s}", q_ids, add_vec=av))

        c0 = picked_scan[0]
        delta0 = (p1m[f"br|{c0['bridge_new_prompt']}"].h_last.float()
                  - p1m[f"br|{c0['bridge_old_prompt']}"].h_last.float())
        q0_ids = encode_raw(tok, c0["q2_raw"])
        for wname, llist in (("L24_26", [24, 26]), ("L28_30", [28, 30])):
            for src_s in range(HC_MULT_Q4):
                for dst_s in range(HC_MULT_Q4):
                    av = {}
                    for li in llist:
                        v = torch.zeros((HC_MULT_Q4, D_HIDDEN_Q4), dtype=torch.float32)
                        v[dst_s] = delta0[li, src_s]
                        av[li] = v
                    p1b_trajs.append(Qwen4CartridgeTraj(f"xvec|{wname}|S{src_s}toS{dst_s}", q0_ids, add_vec=av))

        eng.run_batch(p1b_trajs, tag="Q4-P1-SCAN", verbose=True)

        cmap = {c["cid"]: c for c in picked_scan}
        own_rows, xvec_rows = [], []
        for t in p1b_trajs:
            ps = t.name.split("|")
            if ps[0] == "own":
                _, cid, wname, sname = ps
                c = cmap[cid]
                po, pn = sum_prob(t.logits_last, c["ot"]), sum_prob(t.logits_last, c["nt"])
                t1 = topk_tokens(t.logits_last, tok, 1)[0]
                kl = kl_p_q(c["base_lg"], t.logits_last)
                own_rows.append({
                    "cid": cid, "win": wname, "stream": sname, "p_old": round(po, 4), "p_new": round(pn, 4),
                    "top1": t1["tok"], "top1_p": round(t1["p"], 4), "kl": round(kl, 4),
                    "flipped": match_top1_cands(t.logits_last, tok, c["new_cands"], c["nt"]),
                })
            else:
                _, wname, xtag = ps
                po, pn = sum_prob(t.logits_last, c0["ot"]), sum_prob(t.logits_last, c0["nt"])
                t1 = topk_tokens(t.logits_last, tok, 1)[0]
                xvec_rows.append({
                    "win": wname, "xtag": xtag, "p_old": round(po, 4), "p_new": round(pn, 4),
                    "top1": t1["tok"], "top1_p": round(t1["p"], 4),
                    "flipped": match_top1_cands(t.logits_last, tok, c0["new_cands"], c0["nt"]),
                })

        by_stream = {}
        for s in ("S0", "S1", "S2", "S3"):
            rs = [r for r in own_rows if r["stream"] == s]
            by_stream[s] = {
                "mean_p_new": round(float(np.mean([r["p_new"] for r in rs])), 4),
                "max_p_new": round(max((r["p_new"] for r in rs), default=0.0), 4),
                "flips": sum(int(r["flipped"]) for r in rs),
                "total": len(rs),
            }
        grid = {
            wn: {s: round(float(np.mean([r["p_new"] for r in own_rows if r["win"] == wn and r["stream"] == s])), 4)
                 for s in ("S0", "S1", "S2", "S3")}
            for wn, _ in SCAN_WINDOWS
        }

        # Auto-discover best (src_stream, dst_stream, layers) corridor from xvec & own_rows!
        best_x = max(xvec_rows, key=lambda r: r["p_new"])
        m_x = re.match(r"S(\d)toS(\d)", best_x["xtag"])
        disc_src_s, disc_dst_s = int(m_x.group(1)), int(m_x.group(2))
        disc_layers = dict(SCAN_WINDOWS)[best_x["win"]]
        # Also check if own_rows had an even stronger single window on mean_p_new across all 3 cases
        best_grid_pair = max(
            ((grid[wn][f"S{s}"], wn, s) for wn, _ in SCAN_WINDOWS for s in range(HC_MULT_Q4)),
            key=lambda x: x[0],
        )
        if best_x["p_new"] < 0.20 and best_grid_pair[0] > best_x["p_new"]:
            disc_src_s = disc_dst_s = int(best_grid_pair[2])
            disc_layers = dict(SCAN_WINDOWS)[best_grid_pair[1]]

        part1_rep = {
            "model": "Qwen/Qwen4-35B-A3B-FP8 (40L, hc_count=4, d=2048)",
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "base_info": scan_base_info,
            "summary_by_stream": by_stream,
            "grid_mean_p_new": grid,
            "xvec_4x4_matrix": xvec_rows,
            "discovered_corridor": {
                "src_stream": disc_src_s,
                "dst_stream": disc_dst_s,
                "layers": disc_layers,
                "best_xvec": best_x,
                "best_own_grid": {"mean_p_new": best_grid_pair[0], "win": best_grid_pair[1], "stream": f"S{best_grid_pair[2]}"},
            },
            "own_rows": own_rows,
        }
        (RUN_DIR / "part1_corridor_scan.json").write_text(json.dumps(part1_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  >>> [PART 1 BY STREAM]: {json.dumps(by_stream, ensure_ascii=False)}", flush=True)
        print(f"  >>> [PART 1 GRID]:      {json.dumps(grid, ensure_ascii=False)}", flush=True)
        print(f"  >>> [PART 1 DISCOVERED CORRIDOR]: S{disc_src_s} -> S{disc_dst_s} @ {disc_layers} (best_xvec={best_x})", flush=True)

        del p1a_trajs, p1b_trajs, p1m
        gc.collect()

        # =====================================================================
        # PART 2: QWEN4-35B 1 ms CLOSED-FORM FACT CARTRIDGES + 50-CARD BARE EVAL
        # =====================================================================
        print("\n================ [PART 2] QWEN4-35B 1 ms FACTS + 50-CARD CONCURRENT BARE ================", flush=True)
        p2_cache_pt = CACHE_DIR / "part2_base_cache.pt"
        if p2_cache_pt.is_file():
            base_cache = torch.load(p2_cache_pt, map_location="cpu", weights_only=True)
        else:
            p2_trajs: List[Qwen4CartridgeTraj] = []
            for i, bp in enumerate(BG_PROMPTS_32):
                p2_trajs.append(Qwen4CartridgeTraj(f"bg_raw_{i}", encode_raw(tok, bp), record_u_all_layers=ALL_FACT_LAYERS))
            for i, item in enumerate(mmlu_bg_30):
                p2_trajs.append(Qwen4CartridgeTraj(
                    f"bg_mmlu_{i}", encode_chat(tok, item["prompt"]),
                    record_u_all_layers=ALL_FACT_LAYERS, record_h_last_layers=ALL_FACT_LAYERS,
                ))
            for i, item in enumerate(mmlu_eval_20):
                p2_trajs.append(Qwen4CartridgeTraj(f"eval_mmlu_{i}", encode_chat(tok, item["prompt"])))

            all_facts = CAL_FACTS_5 + BLIND_FACTS_50
            unique_objs: Set[str] = set()
            for f in all_facts:
                fid = f["fid"]
                unique_objs.add(f["old_obj"]); unique_objs.add(f["new_obj"])
                p2_trajs.append(Qwen4CartridgeTraj(f"fact|{fid}|cloze", encode_raw(tok, f["cloze"]), record_h_last_layers=ALL_FACT_LAYERS))
                p2_trajs.append(Qwen4CartridgeTraj(f"fact|{fid}|para", encode_raw(tok, f["para"]), record_h_last_layers=ALL_FACT_LAYERS))
                p2_trajs.append(Qwen4CartridgeTraj(f"fact|{fid}|sib", encode_raw(tok, f["sibling"]), record_h_last_layers=ALL_FACT_LAYERS))
            for obj in sorted(unique_objs):
                p2_trajs.append(Qwen4CartridgeTraj(f"obj|{obj}", encode_raw(tok, f"The answer is {obj}"), record_h_last_layers=ALL_FACT_LAYERS))

            print(f"  Running Part 2 Pass 0 ({len(p2_trajs)} trajectories across Qwen4-35B 40L)...", flush=True)
            eng.run_batch(p2_trajs, tag="Q4-P2-BASE", verbose=True)
            tmap = {t.name: t for t in p2_trajs}

            bg_u_by_l, mmlu_bg_last_u = {}, {}
            for l in sorted(ALL_FACT_LAYERS):
                xs = [tmap[f"bg_raw_{i}"].u_all_map[l] for i in range(len(BG_PROMPTS_32))]
                xs += [tmap[f"bg_mmlu_{i}"].u_all_map[l] for i in range(len(mmlu_bg_30))]
                bg_u_by_l[l] = torch.cat(xs, dim=0)
                mmlu_bg_last_u[l] = torch.stack(
                    [tmap[f"bg_mmlu_{i}"].h_last_map[l].float().mean(dim=0).to(torch.bfloat16) for i in range(len(mmlu_bg_30))],
                    dim=0,
                )
            fact_data = {
                f["fid"]: {
                    "cloze_h": tmap[f"fact|{f['fid']}|cloze"].h_last_map,
                    "para_h": tmap[f"fact|{f['fid']}|para"].h_last_map,
                    "sib_h": tmap[f"fact|{f['fid']}|sib"].h_last_map,
                    "cloze_logits": tmap[f"fact|{f['fid']}|cloze"].logits_last,
                    "para_logits": tmap[f"fact|{f['fid']}|para"].logits_last,
                    "sib_logits": tmap[f"fact|{f['fid']}|sib"].logits_last,
                }
                for f in all_facts
            }
            obj_h = {obj: tmap[f"obj|{obj}"].h_last_map for obj in sorted(unique_objs)}
            mmlu_eval_logits = [tmap[f"eval_mmlu_{i}"].logits_last for i in range(len(mmlu_eval_20))]

            base_cache = {
                "bg_u_by_l": bg_u_by_l, "mmlu_bg_last_u": mmlu_bg_last_u,
                "fact_data": fact_data, "obj_h": obj_h, "mmlu_eval_logits": mmlu_eval_logits,
            }
            torch.save(base_cache, p2_cache_pt)
            del p2_trajs, tmap
            gc.collect()

        bg_u_by_l = base_cache["bg_u_by_l"]
        mmlu_bg_last_u = base_cache["mmlu_bg_last_u"]
        fact_data = base_cache["fact_data"]
        obj_h = base_cache["obj_h"]
        mmlu_eval_logits = base_cache["mmlu_eval_logits"]

        mmlu_base_preds = [("A", "B", "C", "D")[int(lg[abcd_ids].argmax().item())] for lg in mmlu_eval_logits]
        mmlu_base_correct = sum(int(p == item["gold"]) for p, item in zip(mmlu_base_preds, mmlu_eval_20))
        print(f"  [Qwen4 Baseline MMLU-20] raw accuracy: {mmlu_base_correct}/{len(mmlu_eval_20)}", flush=True)

        def audit_facts(facts: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
            valid = []
            for f in facts:
                fid = f["fid"]
                ot = first_tid_set(tok, f["old_cands"])
                nt = first_tid_set(tok, f["new_cands"])
                lg_c = fact_data[fid]["cloze_logits"]
                if match_top1_cands(lg_c, tok, f["old_cands"], ot):
                    rec = dict(f)
                    rec["ot"], rec["nt"] = ot, nt
                    rec["t_old_main"] = primary_tid(tok, f["old_obj"])
                    rec["t_new_main"] = primary_tid(tok, f["new_obj"])
                    valid.append(rec)
            print(f"  [{label}] Raw-correct valid facts: {len(valid)}/{len(facts)}", flush=True)
            return valid

        cal_valid = audit_facts(CAL_FACTS_5, "Q4_CAL_5")
        blind_valid = audit_facts(BLIND_FACTS_50, "Q4_BLIND_50")

        lm_diff_by_fid = {}
        for f in cal_valid + blind_valid:
            d_lm = eng.get_lm_head_row(f["t_new_main"]) - eng.get_lm_head_row(f["t_old_main"])
            lm_diff_by_fid[f["fid"]] = d_lm / (d_lm.norm() + 1e-12)

        # Unit-Sphere Algebraic Whitening Calibration on BG + CAL_5 ONLY (immune to BOS sink!)
        gamma = 5.0
        whitening_pool_q4: Dict[int, torch.Tensor] = {}
        for l in sorted(ALL_FACT_LAYERS):
            x_bg_u = F.normalize(bg_u_by_l[l].float(), dim=-1, eps=1e-6)
            x_cal_u = F.normalize(
                torch.stack([fact_data[f["fid"]][k][l].float().mean(dim=0) for f in CAL_FACTS_5 for k in ("cloze_h", "para_h", "sib_h")], dim=0),
                dim=-1, eps=1e-6,
            )
            whitening_pool_q4[l] = torch.cat([x_bg_u, x_cal_u.repeat(30, 1)], dim=0)

        best_lam, best_tau, best_mscore = 0.04, 2.45, -1e9
        lam_audit = []
        for lam in (0.04, 0.10, 0.25):
            zp, zs, zb = [], [], []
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
                zp.append(float(torch.dot(w, kp).item()))
                zs.append(float(torch.dot(w, ks).item()))
                zb.append(float((x_bg_u.to(gpu) @ w).max().item()))
                del M_loo
            neg_ceil = max(float(np.max(zs)), float(np.max(zb)))
            tau_safe = round(max(2.35, min(3.2, neg_ceil + 0.65)), 2)
            p_hit = float(np.mean([z > tau_safe for z in zp]))
            sc = p_hit * 3.0 + (float(np.mean(zp)) - tau_safe) - float(np.max(zb)) * 2.0
            rec = {"lam": lam, "z_para_mean": round(float(np.mean(zp)), 3), "z_sib_max": round(float(np.max(zs)), 3),
                   "bg_ALLtok_z_max": round(float(np.max(zb)), 3), "tau_safe": tau_safe, "para_hit": round(p_hit, 3)}
            lam_audit.append(rec)
            print(f"  [Q4 Unit-GEdit lam={lam:4.2f}] {rec}", flush=True)
            if sc > best_mscore:
                best_mscore, best_lam, best_tau = sc, lam, tau_safe

        M_by_l = compute_whitening_matrices(whitening_pool_q4, lambda_mult=best_lam, device=gpu, normalize_rows=True)
        M_by_l_cal = compute_whitening_matrices(bg_u_by_l, lambda_mult=best_lam, device=gpu, normalize_rows=True)

        # Band / v_mode / alpha calibration on CAL_5 ONLY
        sweep_cfgs = [
            ("L24_32", FACT_BANDS["L24_32"], "obj_diff_4s", 0.55),
            ("L24_32", FACT_BANDS["L24_32"], "obj_diff_4s", 0.90),
            ("L24_32", FACT_BANDS["L24_32"], "corridor_1s", 0.85),
            ("L28_36", FACT_BANDS["L28_36"], "obj_diff_4s", 0.55),
            ("L28_36", FACT_BANDS["L28_36"], "obj_diff_4s", 0.90),
            ("L28_36", FACT_BANDS["L28_36"], "corridor_1s", 0.85),
            ("L28_36", FACT_BANDS["L28_36"], "lmhead_4s", 0.35),
            ("L28_36", FACT_BANDS["L28_36"], "lmhead_4s", 0.60),
            ("L28_36", FACT_BANDS["L28_36"], "lmhead_1s", 0.60),
            ("L28_36", FACT_BANDS["L28_36"], "hybrid_4s", 0.45),
            ("L30_38", FACT_BANDS["L30_38"], "lmhead_4s", 0.35),
            ("L30_38", FACT_BANDS["L30_38"], "lmhead_4s", 0.60),
            ("L30_38", FACT_BANDS["L30_38"], "hybrid_4s", 0.45),
            ("L30_38", FACT_BANDS["L30_38"], "hybrid_4s", 0.70),
        ]
        cal_trajs, cal_banks = [], []
        for ci, (bname, layers, vm, al) in enumerate(sweep_cfgs):
            bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            cards = []
            for f in cal_valid:
                fid = f["fid"]
                k1m = {l: fact_data[fid]["cloze_h"][l].float().mean(dim=0) for l in layers}
                vm_map = build_q4_value_vectors(
                    layers, vm, al, disc_dst_s, disc_src_s,
                    fact_data[fid]["cloze_h"], obj_h[f["old_obj"]], obj_h[f["new_obj"]], lm_diff_by_fid[fid], gpu,
                )
                c_obj, _ = stamp_fact_cartridge(fid, layers, k1m, vm_map, M_by_l_cal, HC_MULT_Q4, best_tau, gamma, "hard_deadzone")
                cards.append(c_obj)
            bk.mount_facts_bulk(cards)
            cal_banks.append(bk)
            for f in cal_valid:
                fid = f["fid"]
                cal_trajs.append(Qwen4CartridgeTraj(f"sw|{ci}|{fid}|c", encode_raw(tok, f["cloze"]), bank=bk))
                cal_trajs.append(Qwen4CartridgeTraj(f"sw|{ci}|{fid}|p", encode_raw(tok, f["para"]), bank=bk))
                cal_trajs.append(Qwen4CartridgeTraj(f"sw|{ci}|{fid}|s", encode_raw(tok, f["sibling"]), bank=bk))
        del M_by_l_cal
        eng.run_batch(cal_trajs, tag="Q4-P2-CAL", verbose=False)
        swm = {t.name: t for t in cal_trajs}

        sweep_rows, best_ci, best_csc = [], 0, -1e9
        nc = len(cal_valid)
        for ci, (bname, layers, vm, al) in enumerate(sweep_cfgs):
            ok_d = ok_p = 0
            pns, skls = [], []
            for f in cal_valid:
                fid = f["fid"]
                td, tp, ts = swm[f"sw|{ci}|{fid}|c"], swm[f"sw|{ci}|{fid}|p"], swm[f"sw|{ci}|{fid}|s"]
                ok_d += int(match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"]))
                ok_p += int(match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"]))
                pns.append(sum_prob(td.logits_last, f["nt"]))
                skls.append(kl_p_q(fact_data[fid]["sib_logits"], ts.logits_last))
            sc = (ok_d / nc) * 3.0 + (ok_p / nc) * 2.0 + float(np.mean(pns)) * 0.8 - float(np.mean(skls)) * 5.0
            row = {"band": bname, "v_mode": vm, "alpha": al, "kb": compact_kb_q4(layers, vm),
                   "dir": f"{ok_d}/{nc}", "para": f"{ok_p}/{nc}", "p_new": round(float(np.mean(pns)), 4),
                   "sib_kl": round(float(np.mean(skls)), 6), "score": round(sc, 4)}
            sweep_rows.append(row)
            print(f"  [Q4 CAL {ci:02d}] {row}", flush=True)
            if sc > best_csc:
                best_csc, best_ci = sc, ci
        del cal_trajs, cal_banks, swm
        gc.collect()

        win_band, win_layers, win_vmode, win_alpha = sweep_cfgs[best_ci]
        M_cpu = {l: M_by_l[l].detach().cpu() for l in win_layers}

        # Strictly Blind Eval on ALL blind_valid facts + MMLU-20 (`hard_deadzone` & `silu_cancel`)
        p2_eval_by_gate = {}
        for gate_mode in ("hard_deadzone", "silu_cancel"):
            gpu_ms, cpu_ms, cards_b = [], [], []
            _ = M_by_l[win_layers[0]] @ fact_data[blind_valid[0]["fid"]]["cloze_h"][win_layers[0]].float().mean(dim=0).to(gpu)
            torch.cuda.synchronize()
            for f in blind_valid:
                fid = f["fid"]
                k1g = {l: fact_data[fid]["cloze_h"][l].float().mean(dim=0).to(gpu) for l in win_layers}
                vg = build_q4_value_vectors(
                    win_layers, win_vmode, win_alpha, disc_dst_s, disc_src_s,
                    fact_data[fid]["cloze_h"], obj_h[f["old_obj"]], obj_h[f["new_obj"]], lm_diff_by_fid[fid], gpu,
                )
                c_obj, dtg = stamp_fact_cartridge(fid, win_layers, k1g, vg, M_by_l, HC_MULT_Q4, best_tau, gamma, gate_mode)
                gpu_ms.append(dtg)
                cards_b.append(c_obj)
                if len(cpu_ms) < 10:
                    k1c = {l: fact_data[fid]["cloze_h"][l].float().mean(dim=0) for l in win_layers}
                    vc = {l: vg[l].detach().cpu() for l in win_layers}
                    _, dtc = stamp_fact_cartridge(fid, win_layers, k1c, vc, M_cpu, HC_MULT_Q4, best_tau, gamma, gate_mode)
                    cpu_ms.append(dtc)
                if gate_mode == "hard_deadzone":
                    c_obj.save(FACT_CAP_DIR / f"{fid}.pt")

            # Single-Card Blind Eval
            s_trajs, s_banks = [], []
            for f, c_obj in zip(blind_valid, cards_b):
                fid = f["fid"]
                b1 = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
                b1.mount_facts_bulk([c_obj])
                s_banks.append(b1)
                s_trajs.append(Qwen4CartridgeTraj(f"s1|{fid}|c", encode_raw(tok, f["cloze"]), bank=b1))
                s_trajs.append(Qwen4CartridgeTraj(f"s1|{fid}|p", encode_raw(tok, f["para"]), bank=b1))
                s_trajs.append(Qwen4CartridgeTraj(f"s1|{fid}|s", encode_raw(tok, f["sibling"]), bank=b1))
            eng.run_batch(s_trajs, tag=f"Q4-S1-{gate_mode[:4]}", verbose=False)
            s1m = {t.name: t for t in s_trajs}
            s_dir = s_para = s_sib_ok = s_sib_z = 0
            s_skls = []
            for f in blind_valid:
                fid = f["fid"]
                td, tp, ts = s1m[f"s1|{fid}|c"], s1m[f"s1|{fid}|p"], s1m[f"s1|{fid}|s"]
                s_dir += int(match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"]))
                s_para += int(match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"]))
                s_sib_ok += int(int(ts.logits_last.argmax()) == int(fact_data[fid]["sib_logits"].argmax()))
                skl = kl_p_q(fact_data[fid]["sib_logits"], ts.logits_last)
                s_sib_z += int(skl < 1e-6); s_skls.append(skl)
            del s_trajs, s_banks, s1m
            gc.collect()

            # Concurrent Bare Mount: 20 & ALL valid (~45-50) cards BARE (ZERO ROUTER!)
            n_all = len(blind_valid)
            tiers = [("concurrent_20_bare", 20), (f"concurrent_{n_all}_bare", n_all)] if n_all > 20 else [(f"concurrent_{n_all}_bare", n_all)]
            conc_rep = {}
            unp_us, unp_diff = 0.0, 0.0
            # Batch-matched baseline references for bit-exact KL=0.000000 & unplug=0.00000000 verification!
            if gate_mode == "hard_deadzone":
                ref_s_all = [Qwen4CartridgeTraj(f"rsa|{f['fid']}", encode_raw(tok, f["sibling"])) for f in blind_valid]
                ref_s_20 = [Qwen4CartridgeTraj(f"rs20|{f['fid']}", encode_raw(tok, f["sibling"])) for f in blind_valid[:20]]
                ref_mm = [Qwen4CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
                ref_un = [Qwen4CartridgeTraj(f"ru|{f['fid']}", encode_raw(tok, f["cloze"])) for f in blind_valid[:6]]
                eng.run_batch(ref_s_all, tag="Q4-REF-SA", verbose=False)
                eng.run_batch(ref_s_20, tag="Q4-REF-S20", verbose=False)
                eng.run_batch(ref_mm, tag="Q4-REF-MM", verbose=False)
                eng.run_batch(ref_un, tag="Q4-REF-UN", verbose=False)
                m_sib_all = {f["fid"]: t.logits_last for f, t in zip(blind_valid, ref_s_all)}
                m_sib_20 = {f["fid"]: t.logits_last for f, t in zip(blind_valid[:20], ref_s_20)}
                m_mmlu_lg = [t.logits_last for t in ref_mm]
                m_unp_lg = [t.logits_last for t in ref_un]
                del ref_s_all, ref_s_20, ref_mm, ref_un

            for tname, kk in tiers:
                sub_f, sub_c = blind_valid[:kk], cards_b[:kk]
                bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
                m_us = bk.mount_facts_bulk(sub_c)
                ct_dp = []
                for f in sub_f:
                    fid = f["fid"]
                    ct_dp.append(Qwen4CartridgeTraj(f"c|{fid}|c", encode_raw(tok, f["cloze"]), bank=bk))
                    ct_dp.append(Qwen4CartridgeTraj(f"c|{fid}|p", encode_raw(tok, f["para"]), bank=bk))
                ct_sib = [Qwen4CartridgeTraj(f"c|{f['fid']}|s", encode_raw(tok, f["sibling"]), bank=bk) for f in sub_f]
                ct_mm = [Qwen4CartridgeTraj(f"c|m|{i}", encode_chat(tok, item["prompt"]), bank=bk) for i, item in enumerate(mmlu_eval_20)]
                eng.run_batch(ct_dp, tag=f"Q4-C{kk}DP-{gate_mode[:4]}", verbose=False)
                eng.run_batch(ct_sib, tag=f"Q4-C{kk}SB-{gate_mode[:4]}", verbose=False)
                eng.run_batch(ct_mm, tag=f"Q4-C{kk}MM-{gate_mode[:4]}", verbose=False)
                cm = {t.name: t for t in (ct_dp + ct_sib + ct_mm)}
                cur_sref = m_sib_all if kk == n_all else m_sib_20

                cd = cp = cs_ok = cs_z = cs_fp = 0
                c_skls = []
                for f in sub_f:
                    fid = f["fid"]
                    td, tp, ts = cm[f"c|{fid}|c"], cm[f"c|{fid}|p"], cm[f"c|{fid}|s"]
                    cd += int(match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"]))
                    cp += int(match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"]))
                    cs_ok += int(int(ts.logits_last.argmax()) == int(cur_sref[fid].argmax()))
                    skl = kl_p_q(cur_sref[fid], ts.logits_last)
                    cs_z += int(skl < 1e-6); cs_fp += int(len(ts.bank_hits) > 0); c_skls.append(skl)

                mm = mz = mfp = macc = mbacc = 0
                mkls = []
                for i, item in enumerate(mmlu_eval_20):
                    tm = cm[f"c|m|{i}"]
                    mkl = kl_p_q(m_mmlu_lg[i], tm.logits_last)
                    pr = ("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())]
                    bp_m = ("A", "B", "C", "D")[int(m_mmlu_lg[i][abcd_ids].argmax().item())]
                    mm += int(pr == bp_m); macc += int(pr == item["gold"]); mbacc += int(bp_m == item["gold"])
                    mz += int(mkl < 1e-6); mfp += int(len(tm.bank_hits) > 0); mkls.append(mkl)

                conc_rep[tname] = {
                    "n_cards_bare": kk, "bulk_mount_us": round(m_us, 1),
                    "dir_ok": f"{cd}/{kk} ({100*cd/kk:.1f}%)",
                    "unseen_para_ok": f"{cp}/{kk} ({100*cp/kk:.1f}%)",
                    "sibling_top1_match": f"{cs_ok}/{kk}",
                    "sibling_exact_zero_kl": f"{cs_z}/{kk}",
                    "sibling_false_triggers": f"{cs_fp}/{kk}",
                    "sibling_mean_kl": round(float(np.mean(c_skls)), 7),
                    "sibling_max_kl": round(float(np.max(c_skls)), 7),
                    "mmlu20_option_match": f"{mm}/{len(mmlu_eval_20)}",
                    "mmlu20_acc": f"{macc}/{len(mmlu_eval_20)} (base {mbacc}/{len(mmlu_eval_20)})",
                    "mmlu20_exact_zero_kl": f"{mz}/{len(mmlu_eval_20)}",
                    "mmlu20_false_triggers": f"{mfp}/{len(mmlu_eval_20)}",
                    "mmlu20_mean_kl": round(float(np.mean(mkls)), 7),
                    "mmlu20_max_kl": round(float(np.max(mkls)), 7),
                }
                print(f"  >>> [Q4 {gate_mode} {tname}] {conc_rep[tname]}", flush=True)
                if kk == n_all:
                    unp_us = bk.clear_all()
                    ut = [Qwen4CartridgeTraj(f"u|{f['fid']}", encode_raw(tok, f["cloze"]), bank=bk) for f in sub_f[:6]]
                    eng.run_batch(ut, tag="Q4-UNP", verbose=False)
                    unp_diff = max(float((t.logits_last - lg_r).abs().max().item()) for t, lg_r in zip(ut, m_unp_lg))
                del ct_dp, ct_sib, ct_mm, cm, bk
                gc.collect()

            p2_eval_by_gate[gate_mode] = {
                "n_blind_valid": n_all,
                "avg_gpu_stamp_ms": round(float(np.mean(gpu_ms)), 3),
                "p50_gpu_stamp_ms": round(float(np.median(gpu_ms)), 3),
                "avg_cpu_stamp_ms": round(float(np.mean(cpu_ms)), 3),
                "compact_kb_bf16": compact_kb_q4(win_layers, win_vmode),
                "full_4s_kb_bf16": cards_b[0].size_kb_bf16(),
                "single_card_blind": {
                    "dir_ok": f"{s_dir}/{n_all} ({100*s_dir/n_all:.1f}%)",
                    "unseen_para_ok": f"{s_para}/{n_all} ({100*s_para/n_all:.1f}%)",
                    "sibling_top1_match": f"{s_sib_ok}/{n_all}",
                    "sibling_exact_zero_kl": f"{s_sib_z}/{n_all}",
                    "sibling_mean_kl": round(float(np.mean(s_skls)), 7),
                },
                "concurrent_bare": conc_rep,
                "hot_unplug": {"clear_all_us": round(unp_us, 2), "max_logit_diff": round(unp_diff, 8)},
            }

        part2_rep = {
            "model": "Qwen/Qwen4-35B-A3B-FP8 (40L, hc_count=4, d=2048)",
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "baseline_mmlu20_acc": f"{mmlu_base_correct}/{len(mmlu_eval_20)}",
            "lambda_audit": lam_audit,
            "calibration_sweep": sweep_rows,
            "frozen_config": {"band": win_band, "layers": win_layers, "v_mode": win_vmode, "alpha": win_alpha, "lam": best_lam, "tau": best_tau},
            "blind_results_by_gate_mode": p2_eval_by_gate,
        }
        (RUN_DIR / "part2_1ms_facts_50cards.json").write_text(json.dumps(part2_rep, ensure_ascii=False, indent=2), encoding="utf-8")

        # =====================================================================
        # PART 3: QWEN4-35B ~24 KB DARK-CORRIDOR SILENT 2-HOP CAPSULES
        # =====================================================================
        print(f"\n================ [PART 3] QWEN4-35B ~24 KB DARK-CORRIDOR 2-HOP (S{disc_src_s}->S{disc_dst_s} @ {disc_layers}) ================", flush=True)
        corr_layers = list(disc_layers)
        bg_corr = {l: F.normalize(bg_u_by_l[l].float(), dim=-1, eps=1e-6).to(gpu) for l in corr_layers if l in bg_u_by_l}
        # If any corridor layer wasn't in ALL_FACT_LAYERS (e.g. L20/L22), extract BG for it once
        miss_cl = [l for l in corr_layers if l not in bg_corr]
        if miss_cl:
            bgt = [Qwen4CartridgeTraj(f"bgr_{i}", encode_raw(tok, bp), record_u_all_layers=set(miss_cl)) for i, bp in enumerate(BG_PROMPTS_32)]
            bgt += [Qwen4CartridgeTraj(f"bgm_{i}", encode_chat(tok, it["prompt"]), record_u_all_layers=set(miss_cl)) for i, it in enumerate(mmlu_bg_30)]
            eng.run_batch(bgt, tag="Q4-P3-BG", verbose=False)
            for l in miss_cl:
                xs = [t.u_all_map[l] for t in bgt]
                bg_corr[l] = F.normalize(torch.cat(xs, dim=0).float(), dim=-1, eps=1e-6).to(gpu)
            del bgt

        # Baseline audit on all 10 TWOHOP_10 + neutral bridge representations
        br_all = sorted({t for c in TWOHOP_10 for t in (c["bridge_old_prompt"], c["bridge_new_prompt"])})
        p3a = []
        for c in TWOHOP_10:
            cid = c["cid"]
            p3a.append(Qwen4CartridgeTraj(f"b|{cid}|q2raw", encode_raw(tok, c["q2_raw"])))
            p3a.append(Qwen4CartridgeTraj(f"b|{cid}|q2chat", encode_chat(tok, c["q2_chat"])))
            p3a.append(Qwen4CartridgeTraj(f"b|{cid}|sib", encode_chat(tok, c["q_sibling"])))
        for bt in br_all:
            p3a.append(Qwen4CartridgeTraj(f"br|{bt}", encode_raw(tok, bt), record_h_last_layers=set(corr_layers)))
        eng.run_batch(p3a, tag="Q4-P3-BASE", verbose=True)
        p3am = {t.name: t for t in p3a}

        valid_th = []
        for c in TWOHOP_10:
            cid = c["cid"]
            ot, nt = first_tid_set(tok, c["old_cands"]), first_tid_set(tok, c["new_cands"])
            lgr, lgc, lgs = p3am[f"b|{cid}|q2raw"].logits_last, p3am[f"b|{cid}|q2chat"].logits_last, p3am[f"b|{cid}|sib"].logits_last
            po_r, po_c = sum_prob(lgr, ot), sum_prob(lgc, ot)
            ok = (po_r >= 0.25) and (po_c >= 0.25)
            print(f"  [Q4 2H BASE {cid:18s}] raw={topk_tokens(lgr,tok,1)[0]['tok']!r}({po_r:.3f}) chat={topk_tokens(lgc,tok,1)[0]['tok']!r}({po_c:.3f}) valid={ok}", flush=True)
            if ok:
                rec = dict(c)
                rec["ot"], rec["nt"] = ot, nt
                rec["base_q2raw_lg"], rec["base_sib_lg"] = lgr, lgs
                rec["dv_corr"] = {
                    l: (p3am[f"br|{c['bridge_new_prompt']}"].h_last_map[l][disc_src_s].float()
                        - p3am[f"br|{c['bridge_old_prompt']}"].h_last_map[l][disc_src_s].float())
                    for l in corr_layers
                }
                valid_th.append(rec)
        del p3a, p3am
        gc.collect()

        # Extract strictly zero-leakage 1-hop gate features
        p3b, cmeta = [], {}
        for c in valid_th:
            cid, subj = c["cid"], c["subject"]
            raw_t = [t.format(subj=subj) for t in ONEHOP_TEMPLATES_BY_REL[c["rel_1hop"]]]
            neg_t = [t.format(subj=subj) for t in GENERIC_SUBJ_NEG_TEMPLATES]
            assert_twohop_zero_leakage(c, raw_t + neg_t)
            pos_e, post_e, sneg_e = [], [], []
            for j, txt in enumerate(raw_t):
                ids = encode_raw(tok, txt) if j < 2 else encode_chat(tok, txt + (" Answer with only the country name." if j < 4 else ""))
                sp = find_subject_last_token_pos(tok, ids, subj)
                nm = f"tr|{cid}|pos|{j}"
                p3b.append(Qwen4CartridgeTraj(nm, ids, record_u_all_layers=set(corr_layers)))
                pos_e.append((nm, sp))
            for j in range(2):
                b_ids = encode_chat(tok, raw_t[j + 2])
                f_ids = encode_chat(tok, raw_t[j + 2], assistant_prefix=" The answer is well known and documented.")
                nm = f"tr|{cid}|post|{j}"
                p3b.append(Qwen4CartridgeTraj(nm, f_ids, record_u_all_layers=set(corr_layers)))
                post_e.append((nm, len(b_ids)))
            for j, txt in enumerate(neg_t):
                ids = encode_chat(tok, txt)
                sp = find_subject_last_token_pos(tok, ids, subj)
                nm = f"tr|{cid}|sneg|{j}"
                p3b.append(Qwen4CartridgeTraj(nm, ids, record_u_all_layers=set(corr_layers)))
                sneg_e.append((nm, sp))
            cmeta[cid] = {"pos": pos_e, "post": post_e, "sneg": sneg_e}

        eng.run_batch(p3b, tag="Q4-P3-1HOP", verbose=True)
        p3bm = {t.name: t for t in p3b}

        corr_caps = {}
        for c in valid_th:
            cid, pm = c["cid"], cmeta[c["cid"]]
            ws_m, bs_m, wr_m, br_m, vb_m = {}, {}, {}, {}, {}
            for l in corr_layers:
                xp = torch.cat([F.normalize(p3bm[nm].u_all_map[l].float(), dim=-1, eps=1e-6)[sp:] for nm, sp in pm["pos"]], dim=0).to(gpu)
                xpr = torch.cat([F.normalize(p3bm[nm].u_all_map[l].float(), dim=-1, eps=1e-6)[:sp] for nm, sp in pm["pos"] if sp > 0], dim=0).to(gpu)
                xsn = torch.cat([F.normalize(p3bm[nm].u_all_map[l].float(), dim=-1, eps=1e-6)[sp:] for nm, sp in pm["sneg"]], dim=0).to(gpu)
                xpo = torch.cat([F.normalize(p3bm[nm].u_all_map[l].float(), dim=-1, eps=1e-6)[bl:] for nm, bl in pm["post"] if p3bm[nm].u_all_map[l].shape[0] > bl], dim=0).to(gpu)
                ws, bs, _ = fit_binary_hard_gate(xp, torch.cat([xpr, bg_corr[l]], dim=0))
                wr, br, _ = fit_binary_hard_gate(xp, torch.cat([xsn, xpo, bg_corr[l]], dim=0))
                ws_m[l], bs_m[l] = ws.to(torch.bfloat16), bs.float()
                wr_m[l], br_m[l] = wr.to(torch.bfloat16), br.float()
                vb_m[l] = c["dv_corr"][l].to(device=gpu, dtype=torch.bfloat16)
            cap = DarkCorridorCapsule(cid, corr_layers, D_HIDDEN_Q4, HC_MULT_Q4, disc_dst_s, ws_m, bs_m, wr_m, br_m, vb_m, 0.50, 0.35, 1.0)
            cap.save(CORR_CAP_DIR / f"{cid}.pt")
            corr_caps[cid] = cap
        del p3b, p3bm
        gc.collect()

        # Evaluate Part 3 blind: Raw Zero-CoT + Oracle + Chat Zero-CoT + 1H + Para + CoT + Concurrent Bare Audit
        p3_raw, s_cbanks = [], {}
        for c in valid_th:
            cid = c["cid"]
            b1 = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            b1.mount_corridor(corr_caps[cid])
            s_cbanks[cid] = b1
            p3_raw.append(Qwen4CartridgeTraj(f"cap|{cid}", encode_raw(tok, c["q2_raw"]), bank=b1))
            av = {l: torch.zeros((HC_MULT_Q4, D_HIDDEN_Q4), dtype=torch.float32) for l in corr_layers}
            for l in corr_layers:
                av[l][disc_dst_s] = c["dv_corr"][l]
            p3_raw.append(Qwen4CartridgeTraj(f"ora|{cid}", encode_raw(tok, c["q2_raw"]), add_vec=av, add_all_tokens=False))
        eng.run_batch(p3_raw, tag="Q4-P3-RAW", verbose=False)
        p3rm = {t.name: t for t in p3_raw}

        g_short = []
        for c in valid_th:
            cid, b1 = c["cid"], s_cbanks[c["cid"]]
            g_short.append(Qwen4CartridgeTraj(f"zc|{cid}", encode_chat(tok, c["q2_chat"]), bank=b1))
            g_short.append(Qwen4CartridgeTraj(f"1h|{cid}", encode_chat(tok, c["q1_direct"]), bank=b1))
            g_short.append(Qwen4CartridgeTraj(f"pa|{cid}", encode_chat(tok, c["q1_para"]), bank=b1))
        g_short_map = {}
        for i0 in range(0, len(g_short), 12):
            for r in eng.generate_lockstep(g_short[i0:i0+12], max_new_tokens=16, rep_penalty=1.03, tag=f"Q4-P3-S16-{i0}", verbose=False):
                g_short_map[r["name"]] = r

        g_cot = [Qwen4CartridgeTraj(f"cot|{c['cid']}", encode_chat(tok, c["q2_cot"]), bank=s_cbanks[c["cid"]]) for c in valid_th]
        g_cot_map = {r["name"]: r for r in eng.generate_lockstep(g_cot, max_new_tokens=48, rep_penalty=1.05, tag="Q4-P3-COT", verbose=True)}

        # Concurrent bare audit (batch-matched baselines for exact KL=0.000000!)
        bk_all_c = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
        for c in valid_th:
            bk_all_c.mount_corridor(corr_caps[c["cid"]])
        ref_p3_sib = [Qwen4CartridgeTraj(f"rsib|{c['cid']}", encode_chat(tok, c["q_sibling"])) for c in valid_th]
        ref_p3_mm = [Qwen4CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        ref_p3_un = [Qwen4CartridgeTraj(f"ru|{c['cid']}", encode_raw(tok, c["q2_raw"])) for c in valid_th[:4]]
        eng.run_batch(ref_p3_sib, tag="Q4-P3-REFS", verbose=False)
        eng.run_batch(ref_p3_mm, tag="Q4-P3-REFM", verbose=False)
        eng.run_batch(ref_p3_un, tag="Q4-P3-REFU", verbose=False)
        p3_ref_sib = {c["cid"]: t.logits_last for c, t in zip(valid_th, ref_p3_sib)}
        p3_ref_mm = [t.logits_last for t in ref_p3_mm]
        p3_ref_un = [t.logits_last for t in ref_p3_un]

        p3_aud_s = [Qwen4CartridgeTraj(f"sib|{c['cid']}", encode_chat(tok, c["q_sibling"]), bank=bk_all_c) for c in valid_th]
        p3_aud_m = [Qwen4CartridgeTraj(f"m|{i}", encode_chat(tok, it["prompt"]), bank=bk_all_c) for i, it in enumerate(mmlu_eval_20)]
        eng.run_batch(p3_aud_s, tag="Q4-P3-AUDS", verbose=False)
        eng.run_batch(p3_aud_m, tag="Q4-P3-AUDM", verbose=False)
        p3audm = {t.name: t for t in (p3_aud_s + p3_aud_m)}

        nv = len(valid_th)
        c_raw = c_ora = c_zc = c_1h = c_pa = c_cot = c_sz = 0
        p3_rows = {}
        for c in valid_th:
            cid = c["cid"]
            a_al, b_al = ans_aliases(c["new_ans"], c["new_cands"]), bridge_aliases(c["new_bridge"])
            tr_c, tr_o = p3rm[f"cap|{cid}"], p3rm[f"ora|{cid}"]
            ok_r = match_top1_cands(tr_c.logits_last, tok, c["new_cands"], c["nt"])
            ok_o = match_top1_cands(tr_o.logits_last, tok, c["new_cands"], c["nt"])
            ok_zc = text_matches_any(g_short_map[f"zc|{cid}"]["text"], a_al)
            ok_1h = text_matches_any(g_short_map[f"1h|{cid}"]["text"], b_al)
            ok_pa = text_matches_any(g_short_map[f"pa|{cid}"]["text"], b_al)
            ok_cot = text_matches_any(g_cot_map[f"cot|{cid}"]["text"], a_al)
            skl = kl_p_q(p3_ref_sib[cid], p3audm[f"sib|{cid}"].logits_last)
            c_raw += int(ok_r); c_ora += int(ok_o); c_zc += int(ok_zc); c_1h += int(ok_1h); c_pa += int(ok_pa); c_cot += int(ok_cot); c_sz += int(skl < 1e-6)
            p3_rows[cid] = {
                "raw_ok": ok_r, "raw_p_new": round(sum_prob(tr_c.logits_last, c["nt"]), 4),
                "ora_ok": ok_o, "ora_p_new": round(sum_prob(tr_o.logits_last, c["nt"]), 4),
                "chat_zcot_ok": ok_zc, "chat_zcot_out": g_short_map[f"zc|{cid}"]["text"],
                "1h_ok": ok_1h, "1h_out": g_short_map[f"1h|{cid}"]["text"],
                "para_ok": ok_pa, "para_out": g_short_map[f"pa|{cid}"]["text"],
                "cot_ok": ok_cot, "cot_out": g_cot_map[f"cot|{cid}"]["text"],
                "conc_sib_kl": round(skl, 7),
            }
            print(f"  [Q4 2H {cid:18s}] Raw={ok_r}(p={p3_rows[cid]['raw_p_new']},ora={p3_rows[cid]['ora_p_new']}) ChatZC={ok_zc}({p3_rows[cid]['chat_zcot_out']!r}) 1H={ok_1h} Para={ok_pa} CoT={ok_cot} sibKL={skl:.7f}", flush=True)

        m_match = sum(int(("A","B","C","D")[int(p3audm[f"m|{i}"].logits_last[abcd_ids].argmax().item())] == ("A","B","C","D")[int(p3_ref_mm[i][abcd_ids].argmax().item())]) for i in range(len(mmlu_eval_20)))
        m_kls = [kl_p_q(p3_ref_mm[i], p3audm[f"m|{i}"].logits_last) for i in range(len(mmlu_eval_20))]
        m_zero = sum(int(k < 1e-6) for k in m_kls)
        unp_c_us = bk_all_c.clear_all()
        u_t = [Qwen4CartridgeTraj(f"u|{c['cid']}", encode_raw(tok, c["q2_raw"]), bank=bk_all_c) for c in valid_th[:4]]
        eng.run_batch(u_t, tag="Q4-P3-UNP", verbose=False)
        unp_c_diff = max(float((t.logits_last - lg_r).abs().max().item()) for t, lg_r in zip(u_t, p3_ref_un))
        del ref_p3_sib, ref_p3_mm, ref_p3_un, p3_aud_s, p3_aud_m

        part3_rep = {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "capsule_size_kb_bf16": corr_caps[valid_th[0]["cid"]].size_kb_bf16() if valid_th else 0.0,
            "corridor": f"S{disc_src_s} -> S{disc_dst_s} @ {corr_layers}",
            "summary": {
                "n_valid": f"{nv}/{len(TWOHOP_10)}", "raw_zcot": f"{c_raw}/{nv}", "raw_oracle": f"{c_ora}/{nv}",
                "chat_zcot": f"{c_zc}/{nv}", "1hop_direct": f"{c_1h}/{nv}", "1hop_unseen_para": f"{c_pa}/{nv}",
                "2hop_cot": f"{c_cot}/{nv}", "conc_sib_zero_kl": f"{c_sz}/{nv}",
                "conc_mmlu20_match": f"{m_match}/{len(mmlu_eval_20)}", "conc_mmlu20_zero_kl": f"{m_zero}/{len(mmlu_eval_20)}",
                "conc_mmlu20_max_kl": round(float(np.max(m_kls)), 7),
                "unplug_us": round(unp_c_us, 2), "unplug_max_diff": round(unp_c_diff, 8),
            },
            "per_case": p3_rows,
        }
        (RUN_DIR / "part3_dark_corridor_2hop.json").write_text(json.dumps(part3_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  >>> [Q4 PART 3 SUMMARY]: {json.dumps(part3_rep['summary'], ensure_ascii=False)}", flush=True)

        del s_cbanks, bk_all_c, p3_raw
        gc.collect()

        # =====================================================================
        # PART 4: QWEN4-35B ZERO-PROMPT (`system_prompt=""`) MULTI-TURN PERSONA THEATER
        # =====================================================================
        print("\n================ [PART 4] QWEN4-35B ZERO-PROMPT MULTI-TURN PERSONA THEATER ================", flush=True)
        pl_set = set(PERSONA_LAYERS)
        p4a = []
        for i, q in enumerate(PERSONA_CALIB_QS):
            p4a.append(Qwen4CartridgeTraj(f"pn|{i}", encode_chat(tok, q, PERSONA_NEUTRAL_SYS), record_h_last_layers=pl_set))
            for ps in PERSONA_SPECS_3:
                p4a.append(Qwen4CartridgeTraj(f"pp|{ps['id']}|{i}", encode_chat(tok, q, ps["sys_prompt"]), record_h_last_layers=pl_set))
        eng.run_batch(p4a, tag="Q4-P4-VEC", verbose=False)
        p4am = {t.name: t for t in p4a}

        pvecs = {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            pvecs[pid] = {
                l: (torch.stack([p4am[f"pp|{pid}|{i}"].h_last_map[l].float() for i in range(len(PERSONA_CALIB_QS))]).mean(0)
                    - torch.stack([p4am[f"pn|{i}"].h_last_map[l].float() for i in range(len(PERSONA_CALIB_QS))]).mean(0)).to(torch.bfloat16)
                for l in PERSONA_LAYERS
            }
        del p4a, p4am
        gc.collect()

        # Alpha calibration on calib[0] & calib[5] ONLY (gentle range preserves full lucidity!)
        cal_alphas = [0.16, 0.24, 0.32]
        p4b = []
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            for al in cal_alphas:
                bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
                bk.mount_persona(PersonaCartridge(pid, PERSONA_LAYERS, D_HIDDEN_Q4, HC_MULT_Q4, pvecs[pid], al, True))
                p4b.append(Qwen4CartridgeTraj(f"pc|{pid}|{al}|who", encode_chat(tok, PERSONA_CALIB_QS[0]), bank=bk))
                p4b.append(Qwen4CartridgeTraj(f"pc|{pid}|{al}|math", encode_chat(tok, PERSONA_CALIB_QS[5]), bank=bk))
        p4bm = {}
        for i0 in range(0, len(p4b), 12):
            for r in eng.generate_lockstep(p4b[i0:i0+12], max_new_tokens=28, rep_penalty=1.08, tag=f"Q4-P4-CAL-{i0}", verbose=False):
                p4bm[r["name"]] = r["text"]

        chosen_al, pcal_log, pcards = {}, {}, {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            best_al, best_sc, rows = 0.22, -1e9, []
            for al in cal_alphas:
                tw, tm = p4bm[f"pc|{pid}|{al}|who"], p4bm[f"pc|{pid}|{al}|math"]
                hits = sum(1 for m in ps["markers"] if m.lower() in tw.lower())
                m_ok = ("27" in tm)
                no_q = ("qwen" not in tw.lower() and "通义" not in tw.lower())
                sc = (10.0 if m_ok else -10.0) + hits * 2.5 + (2.0 if no_q else 0.0)
                rows.append({"alpha": al, "hits": hits, "math27": m_ok, "who": tw, "math": tm})
                print(f"  [Q4 PCAL {pid:22s} a={al:.2f}] hits={hits} math27={m_ok} | who={tw!r} | math={tm!r}", flush=True)
                if sc > best_sc:
                    best_sc, best_al = sc, al
            chosen_al[pid] = best_al
            pcal_log[pid] = {"chosen_alpha": best_al, "trials": rows}
            pc = PersonaCartridge(pid, list(PERSONA_LAYERS), D_HIDDEN_Q4, HC_MULT_Q4, pvecs[pid], best_al, True,
                                  meta={"name_zh": ps["name_zh"], "name_en": ps["name_en"]})
            pc.save(PERS_CAP_DIR / f"{pid}.pt")
            pcards[pid] = pc

        # Real 4-turn Zero-System-Prompt conversation + mid-conversation <5 us hot-unplug!
        tracks = ["NATIVE_BASELINE"] + [ps["id"] for ps in PERSONA_SPECS_3]
        hists = {tr: [] for tr in tracks}
        bks = {tr: CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4) for tr in tracks}
        for ps in PERSONA_SPECS_3:
            bks[ps["id"]].mount_persona(pcards[ps["id"]])
        transcript = {tr: [] for tr in tracks}
        unp_p_us = {}

        for ti, (ttag, uq) in enumerate(PERSONA_MULTITURN_SCRIPT):
            if ti == 3:
                for ps in PERSONA_SPECS_3:
                    unp_p_us[ps["id"]] = round(bks[ps["id"]].clear_all(), 2)
                print(f"  >>> [Q4 MID-CONVERSATION HOT-UNPLUG] latency (us): {unp_p_us}", flush=True)
            t_trajs = []
            for tr in tracks:
                hists[tr].append({"role": "user", "content": uq})
                t_trajs.append(Qwen4CartridgeTraj(tr, encode_chat_messages(tok, hists[tr]), bank=bks[tr]))
            res_t = eng.generate_lockstep(t_trajs, max_new_tokens=48, rep_penalty=1.08, tag=f"Q4-P4-T{ti+1}", verbose=True)
            for r in res_t:
                tr, rep = r["name"], r["text"]
                hists[tr].append({"role": "assistant", "content": rep})
                plugged = (tr != "NATIVE_BASELINE") and (ti < 3)
                transcript[tr].append({"turn": ti + 1, "tag": ttag, "system_prompt": "", "card_plugged": plugged, "user": uq, "assistant": rep})
                print(f"  [Q4 T{ti+1} {tr:22s} plugged={str(plugged):5s}] {rep}", flush=True)

        part4_rep = {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "persona_layers": PERSONA_LAYERS,
            "size_kb_bf16_per_card": pcards[PERSONA_SPECS_3[0]["id"]].size_kb_bf16(),
            "system_prompt_used": "",
            "calibration": pcal_log,
            "mid_conversation_unplug_us": unp_p_us,
            "multiturn_transcripts": transcript,
            "elapsed_sec_total_exp3": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
        }
        (RUN_DIR / "part4_promptless_persona.json").write_text(json.dumps(part4_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP 3 (QWEN4-35B-A3B-FP8 FULL SUITE) COMPLETE in {part4_rep['elapsed_sec_total_exp3']}s | PeakVRAM={part4_rep['peak_vram_gib']}G ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
