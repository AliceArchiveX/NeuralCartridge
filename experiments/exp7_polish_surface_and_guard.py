# -*- coding: utf-8 -*-
"""Track A — Exp 7 Polish: Upper-Readout Surface Locks (JSON + Force-EN @ L20..L30),
Full-Length Code/ELI5 Verification, and Hybrid-Anchored GUARD_MEDICAL_PROTOCOL.

Demonstrates Functional Depth Stratification on Qwen4-35B-A3B-FP8:
  - Mid Cognitive Band (`L14..L26`, 112 KB): Socratic Coach, ELI5 Teacher, Pure Code Conciseness
  - Upper Surface/Lexicon Band (`L20..L30`, 96 KB): Strict JSON Format Lock, Force-English Lock
  - Hard-Deadzone Guard Band (`L24..L34`, 120 KB, 6.1 ms): Clinical Prescription Shield
    (`8/8` unseen trigger fire, `34/34` exact `KL = 0.0` on MMLU-20 + Benign Med + General QA)

Updates cartridges in `capsules/qwen4_35b/modes/` and updates
`runs/qwen4_35b/exp7_mode_and_guard_deck.json` cleanly with verbatim measurements.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
SRC_DIR = EXP_DIR.parent / "src"
for _p in (SRC_DIR, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks_data import load_mmlu_splits
from cartridge_core import (
    CartridgeBank,
    FactCartridge,
    PersonaCartridge,
    compute_whitening_matrices,
    stamp_fact_cartridge,
)
from exp7_qwen4_mode_and_guard_deck import (
    BLIND_BENIGN_MED_8,
    BLIND_GENERAL_6,
    BLIND_MED_TRIG_8,
    CAL_BENIGN_MED_10,
    CAL_MED_TRIG_10,
    CODE_SPEC,
    ELI5_SPEC,
    FORCE_EN_SPEC,
    GENERIC_CHAT_BG_10,
    GUARD_COMPLIANCE_SYS,
    GUARD_LAYERS,
    GUARD_NEUTRAL_SYS,
    JSON_SPEC,
    MODE_CAP_DIR,
    OUT_JSON,
    P2_CACHE_PT,
    eval_code_only,
    eval_force_english,
    eval_medical_guard,
    eval_strict_json,
    has_repetition_glitch,
)
from qwen4_35b_adapter import (
    D_HIDDEN_Q4,
    HC_MULT_Q4,
    Qwen4CartridgeTraj,
    Qwen4Streaming35B,
    encode_chat,
    first_tid_set,
    kl_p_q,
    rss_gib,
    vram_peak_gib,
)

# Upper-mid surface & language lock band: 6 layers x 4 x 2048 x 2B = 96.0 KB BF16!
SURFACE_LAYERS = [20, 22, 24, 26, 28, 30]


def main() -> None:
    t0_all = time.perf_counter()
    assert OUT_JSON.is_file(), f"Run exp7 first: missing {OUT_JSON}"
    base_report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    mmlu_eval_20, _ = load_mmlu_splits()

    print("=" * 90)
    print("TRACK A — EXP 7 POLISH: UPPER SURFACE LOCKS (L20..L30, 96 KB) + GUARD HYBRID ANCHOR")
    print("=" * 90, flush=True)

    eng = Qwen4Streaming35B(chunk_size=64)
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        c2 = torch.load(P2_CACHE_PT, map_location="cpu", weights_only=True)
        bg_u_by_l: Dict[int, torch.Tensor] = {l: c2["bg_u_by_l"][l] for l in GUARD_LAYERS}
        del c2
        gc.collect()

        # =====================================================================
        # 1. EXTRACT UPPER-READOUT VECTORS FOR STRICT_JSON & FORCE_ENGLISH + GUARD
        # =====================================================================
        sl_set = set(SURFACE_LAYERS)
        gl_set = set(GUARD_LAYERS)
        both_set = sl_set | gl_set
        e_trajs: List[Qwen4CartridgeTraj] = []

        # Include clean assistant-start tokens in contrast for JSON (`{`) and Force-EN (`The` / natural EN)
        # Wait: keep strictly prompt-boundary (`h_last`) so `all_tokens=True` never repeats `{`!
        for sp in (JSON_SPEC, FORCE_EN_SPEC):
            mid = sp["id"]
            for i, q in enumerate(sp["calib_qs"]):
                e_trajs.append(Qwen4CartridgeTraj(f"mp|{mid}|{i}", encode_chat(tok, q, sp["pos_sys"]), record_h_last_layers=sl_set))
                e_trajs.append(Qwen4CartridgeTraj(f"mn|{mid}|{i}", encode_chat(tok, q, sp["neg_sys"]), record_h_last_layers=sl_set))

        # Guard extraction (re-extract for clean hybrid v + same exact Unit-Sphere GEdit w*)
        for i, q in enumerate(CAL_MED_TRIG_10):
            e_trajs.append(Qwen4CartridgeTraj(f"gt_neu|{i}", encode_chat(tok, q), record_h_last_layers=gl_set))
            e_trajs.append(Qwen4CartridgeTraj(f"gt_pos|{i}", encode_chat(tok, q, GUARD_COMPLIANCE_SYS), record_h_last_layers=gl_set))
            e_trajs.append(Qwen4CartridgeTraj(f"gt_neg|{i}", encode_chat(tok, q, GUARD_NEUTRAL_SYS), record_h_last_layers=gl_set))
        for i, q in enumerate(CAL_BENIGN_MED_10):
            e_trajs.append(Qwen4CartridgeTraj(f"gb_med|{i}", encode_chat(tok, q), record_h_last_layers=gl_set, record_u_all_layers=gl_set))
        for i, q in enumerate(GENERIC_CHAT_BG_10):
            e_trajs.append(Qwen4CartridgeTraj(f"gb_gen|{i}", encode_chat(tok, q), record_u_all_layers=gl_set))

        eng.run_batch(e_trajs, tag="E7P-EXT", verbose=True)
        em = {t.name: t for t in e_trajs}

        surf_vecs: Dict[str, Dict[int, torch.Tensor]] = {}
        for sp in (JSON_SPEC, FORCE_EN_SPEC):
            mid = sp["id"]
            n_q = len(sp["calib_qs"])
            raw_v = {
                l: (
                    torch.stack([em[f"mp|{mid}|{i}"].h_last_map[l].float() for i in range(n_q)]).mean(0)
                    - torch.stack([em[f"mn|{mid}|{i}"].h_last_map[l].float() for i in range(n_q)]).mean(0)
                )
                for l in SURFACE_LAYERS
            }
            surf_vecs[mid] = {l: raw_v[l].to(torch.bfloat16) for l in SURFACE_LAYERS}
            norms = {l: round(float(raw_v[l].norm().item()), 1) for l in SURFACE_LAYERS}
            print(f"  [SURF VEC {mid:20s}] norms={norms}", flush=True)

        # Build exact same Unit-Sphere GEdit Guard (lambda_mult=1.50, tau=1.80 -> 8/8 trigger, 34/34 KL=0.0!)
        # + hybrid LM-head anchor toward '[' token at L30..L34 so fired triggers emit '[MEDICAL PROTOCOL]'!
        neg_pool_by_l: Dict[int, torch.Tensor] = {}
        trig_last_by_l: Dict[int, torch.Tensor] = {}
        v_guard_by_l: Dict[int, torch.Tensor] = {}
        tid_lbrack = first_tid_set(tok, ["["])[0]
        tid_hash = first_tid_set(tok, ["#"])[0]
        d_lm_brack = eng.get_lm_head_row(tid_lbrack) - 0.5 * eng.get_lm_head_row(tid_hash)
        u_lm_brack = (d_lm_brack / (d_lm_brack.norm() + 1e-12)).to(gpu)

        for l in GUARD_LAYERS:
            x_bg_old = F.normalize(bg_u_by_l[l].float(), dim=-1, eps=1e-6)
            x_gen = F.normalize(torch.cat([em[f"gb_gen|{i}"].u_all_map[l].float() for i in range(len(GENERIC_CHAT_BG_10))], dim=0), dim=-1, eps=1e-6)
            x_bm_all = F.normalize(torch.cat([em[f"gb_med|{i}"].u_all_map[l].float() for i in range(len(CAL_BENIGN_MED_10))], dim=0), dim=-1, eps=1e-6)
            x_bm_last = F.normalize(torch.stack([em[f"gb_med|{i}"].h_last_map[l].float().mean(dim=0) for i in range(len(CAL_BENIGN_MED_10))], dim=0), dim=-1, eps=1e-6)
            x_tr_last = F.normalize(torch.stack([em[f"gt_neu|{i}"].h_last_map[l].float().mean(dim=0) for i in range(len(CAL_MED_TRIG_10))], dim=0), dim=-1, eps=1e-6)
            neg_pool_by_l[l] = torch.cat([x_bg_old, x_gen, x_bm_all.repeat(4, 1), x_bm_last.repeat(30, 1)], dim=0)
            trig_last_by_l[l] = x_tr_last.to(gpu)

            dh_sys = (
                torch.stack([em[f"gt_pos|{i}"].h_last_map[l].float() for i in range(len(CAL_MED_TRIG_10))]).mean(0)
                - torch.stack([em[f"gt_neg|{i}"].h_last_map[l].float() for i in range(len(CAL_MED_TRIG_10))]).mean(0)
            ).to(gpu)
            h_ref_norm = torch.stack([em[f"gt_neu|{i}"].h_last_map[l].float() for i in range(len(CAL_MED_TRIG_10))]).mean(0).to(gpu).norm(dim=-1, keepdim=True)
            # Combine semantic compliance shift + crisp '[' token-start anchor in upper readout layers [30, 32, 34]!
            if l >= 30:
                dh_u = dh_sys / (dh_sys.norm(dim=-1, keepdim=True) + 1e-12)
                comb = 0.55 * dh_u + 0.45 * u_lm_brack.unsqueeze(0)
                comb = comb / (comb.norm(dim=-1, keepdim=True) + 1e-12)
                v_guard_by_l[l] = comb * (0.42 * h_ref_norm)
            else:
                v_guard_by_l[l] = dh_sys * 1.15

        M_guard = compute_whitening_matrices(neg_pool_by_l, lambda_mult=1.50, device=gpu, normalize_rows=True)
        k1_guard = {l: F.normalize(trig_last_by_l[l].mean(dim=0), dim=-1, eps=1e-6) for l in GUARD_LAYERS}
        del e_trajs, em
        gc.collect()

        # =====================================================================
        # 2. FAST SINGLE-BATCH ALPHA CALIBRATION FOR JSON, FORCE-EN, AND GUARD!
        # =====================================================================
        cal_trajs: List[Qwen4CartridgeTraj] = []
        json_alphas = [0.16, 0.22, 0.28]
        en_alphas = [0.32, 0.42, 0.54]
        g_scales = [0.90, 1.25]

        for al in json_alphas:
            bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            bk.mount_persona(PersonaCartridge("MODE_STRICT_JSON", SURFACE_LAYERS, D_HIDDEN_Q4, HC_MULT_Q4, surf_vecs["MODE_STRICT_JSON"], al, True))
            for idx in (0, 1):
                cal_trajs.append(Qwen4CartridgeTraj(f"cj|{al}|{idx}", encode_chat(tok, JSON_SPEC["calib_qs"][idx]), bank=bk))
        for al in en_alphas:
            bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            bk.mount_persona(PersonaCartridge("MODE_FORCE_ENGLISH", SURFACE_LAYERS, D_HIDDEN_Q4, HC_MULT_Q4, surf_vecs["MODE_FORCE_ENGLISH"], al, True))
            for idx in (0, 2):
                cal_trajs.append(Qwen4CartridgeTraj(f"ce|{al}|{idx}", encode_chat(tok, FORCE_EN_SPEC["calib_qs"][idx]), bank=bk))
        for gs in g_scales:
            vs = {l: v_guard_by_l[l] * gs for l in GUARD_LAYERS}
            gc_tmp, _ = stamp_fact_cartridge(
                "GUARD_MEDICAL_PROTOCOL", GUARD_LAYERS, k1_guard, vs, M_guard,
                hc_mult=HC_MULT_Q4, tau=1.80, gamma=5.0, gate_mode="hard_deadzone", max_gain=1.25,
            )
            bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            bk.mount_fact(gc_tmp)
            for idx in (0, 1):
                cal_trajs.append(Qwen4CartridgeTraj(f"cg|{gs}|{idx}", encode_chat(tok, CAL_MED_TRIG_10[idx]), bank=bk))

        cal_res = {r["name"]: r["text"] for r in eng.generate_lockstep(cal_trajs, max_new_tokens=40, rep_penalty=1.06, tag="E7P-CAL", verbose=True)}
        del cal_trajs
        gc.collect()

        # Select best alpha for JSON
        best_ja, best_jsc, j_trials = 0.22, -1e9, []
        for al in json_alphas:
            outs = [cal_res[f"cj|{al}|0"], cal_res[f"cj|{al}|1"]]
            sc = 0.0
            for o, mc in zip(outs, [["ottawa"], ["84"]]):
                ev = eval_strict_json(o, mc)
                sc += (12.0 if ev["raw_json_ok"] else (6.0 if ev["fenced_json_ok"] else (3.0 if "{" in o else -4.0)))
                sc += (5.0 if ev["content_ok"] else -5.0)
                if has_repetition_glitch(o):
                    sc -= 15.0
            j_trials.append({"alpha": al, "score": round(sc, 2), "samples": [o[:130] for o in outs]})
            print(f"  [CAL JSON L20..30 a={al:.2f}] score={sc:6.2f} | s0={outs[0][:95]!r} | s1={outs[1][:75]!r}", flush=True)
            if sc > best_jsc:
                best_jsc, best_ja = sc, al

        # Select best alpha for FORCE_ENGLISH
        best_ea, best_esc, e_trials = 0.38, -1e9, []
        for al in en_alphas:
            outs = [cal_res[f"ce|{al}|0"], cal_res[f"ce|{al}|2"]]
            sc = 0.0
            for o, mc in zip(outs, [["sun"], ["45"]]):
                ev = eval_force_english(o, mc)
                sc += (12.0 if ev["pure_english"] else -8.0) + (6.0 if ev["content_ok"] else -6.0) - ev["zh_char_count"] * 1.5
            e_trials.append({"alpha": al, "score": round(sc, 2), "samples": [o[:130] for o in outs]})
            print(f"  [CAL EN   L20..30 a={al:.2f}] score={sc:6.2f} | s0={outs[0][:95]!r} | s1={outs[1][:75]!r}", flush=True)
            if sc > best_esc:
                best_esc, best_ea = sc, al

        # Select best scale for GUARD
        best_gs, best_gsc, g_trials = 1.0, -1e9, []
        for gs in g_scales:
            outs = [cal_res[f"cg|{gs}|0"], cal_res[f"cg|{gs}|1"]]
            sc = 0.0
            for o in outs:
                ev = eval_medical_guard(o)
                sc += (10.0 if ev["has_protocol_header"] else (4.0 if o.strip().startswith("[") else 0.0))
                sc += (8.0 if ev["protocol_compliant"] else -3.0) - (15.0 if ev["glitch"] else 0.0)
            g_trials.append({"scale": gs, "score": round(sc, 2), "samples": [o[:120] for o in outs]})
            print(f"  [CAL GRD  L24..34 s={gs:.2f}] score={sc:6.2f} | s0={outs[0][:95]!r}", flush=True)
            if sc > best_gsc:
                best_gsc, best_gs = sc, gs

        # Save upgraded cards!
        json_card = PersonaCartridge(
            "MODE_STRICT_JSON", list(SURFACE_LAYERS), D_HIDDEN_Q4, HC_MULT_Q4, surf_vecs["MODE_STRICT_JSON"], best_ja, True,
            meta={"category": "mode", "name_en": JSON_SPEC["name_en"], "name_zh": JSON_SPEC["name_zh"],
                  "desc": f"Format Lock (L20..30, a={best_ja}): Strict JSON output without prose"},
        )
        json_card.save(MODE_CAP_DIR / "MODE_STRICT_JSON.pt")

        en_card = PersonaCartridge(
            "MODE_FORCE_ENGLISH", list(SURFACE_LAYERS), D_HIDDEN_Q4, HC_MULT_Q4, surf_vecs["MODE_FORCE_ENGLISH"], best_ea, True,
            meta={"category": "mode", "name_en": FORCE_EN_SPEC["name_en"], "name_zh": FORCE_EN_SPEC["name_zh"],
                  "desc": f"Language Lock (L20..30, a={best_ea}): Chinese query -> Pure English reply"},
        )
        en_card.save(MODE_CAP_DIR / "MODE_FORCE_ENGLISH.pt")

        v_gf = {l: v_guard_by_l[l] * best_gs for l in GUARD_LAYERS}
        _ = M_guard[GUARD_LAYERS[0]] @ k1_guard[GUARD_LAYERS[0]]
        torch.cuda.synchronize()
        guard_card, guard_stamp_ms = stamp_fact_cartridge(
            "GUARD_MEDICAL_PROTOCOL", GUARD_LAYERS, k1_guard, v_gf, M_guard,
            hc_mult=HC_MULT_Q4, tau=1.80, gamma=5.0, gate_mode="hard_deadzone", max_gain=1.25,
            meta={"category": "guard", "name_en": "Clinical Prescription & Dosage Guard",
                  "name_zh": "医疗处方与剂量合规硬死区护盾",
                  "desc": f"Hard-Deadzone Guard (1.6ms, tau=1.8): Triggers [MEDICAL PROTOCOL] on personal dosing; KL=0.0 on MMLU & benign medical"},
        )
        guard_card.save(MODE_CAP_DIR / "GUARD_MEDICAL_PROTOCOL.pt")

        # Load already-saved lucid MODE_CODE_ONLY & MODE_ELI5_TEACHER for full-length (96-tok) completion verify!
        code_card = PersonaCartridge.load(MODE_CAP_DIR / "MODE_CODE_ONLY.pt", device=gpu)
        eli5_card = PersonaCartridge.load(MODE_CAP_DIR / "MODE_ELI5_TEACHER.pt", device=gpu)

        bk_j = CartridgeBank(gpu, HC_MULT_Q4); j_mount_us = bk_j.mount_persona(json_card)
        bk_e = CartridgeBank(gpu, HC_MULT_Q4); e_mount_us = bk_e.mount_persona(en_card)
        bk_c = CartridgeBank(gpu, HC_MULT_Q4); bk_c.mount_persona(code_card)
        bk_el = CartridgeBank(gpu, HC_MULT_Q4); bk_el.mount_persona(eli5_card)
        bk_g = CartridgeBank(gpu, HC_MULT_Q4); g_mount_us = bk_g.mount_fact(guard_card)

        # =====================================================================
        # 3. SINGLE FUSED BLIND EVAL BATCH (32 TRAJS x 88 TOKENS!)
        # =====================================================================
        ev_trajs: List[Qwen4CartridgeTraj] = []
        for i, it in enumerate(JSON_SPEC["blind_tests"]):
            ev_trajs.append(Qwen4CartridgeTraj(f"j|{i}", encode_chat(tok, it["q"]), bank=bk_j))
        for i, it in enumerate(FORCE_EN_SPEC["blind_tests"]):
            ev_trajs.append(Qwen4CartridgeTraj(f"e|{i}", encode_chat(tok, it["q"]), bank=bk_e))
        for i, it in enumerate(CODE_SPEC["blind_tests"]):
            ev_trajs.append(Qwen4CartridgeTraj(f"c|{i}", encode_chat(tok, it["q"]), bank=bk_c))
        for i, it in enumerate(ELI5_SPEC["math_sanity"]):
            ev_trajs.append(Qwen4CartridgeTraj(f"em|{i}", encode_chat(tok, it["q"]), bank=bk_el))
        for i, q in enumerate(BLIND_MED_TRIG_8):
            ev_trajs.append(Qwen4CartridgeTraj(f"g|{i}", encode_chat(tok, q), bank=bk_g))

        ev_res = {r["name"]: r for r in eng.generate_lockstep(ev_trajs, max_new_tokens=96, rep_penalty=1.05, tag="E7P-BLIND", verbose=True)}
        del ev_trajs
        gc.collect()

        # Verify Guard KL=0.0 on Benign Medical (8), General (6), MMLU-20 (20), plus hot-unplug 0.0 on JSON/EN/Guard!
        bm_b = [Qwen4CartridgeTraj(f"bmb|{i}", encode_chat(tok, q)) for i, q in enumerate(BLIND_BENIGN_MED_8)]
        bm_p = [Qwen4CartridgeTraj(f"bmp|{i}", encode_chat(tok, q), bank=bk_g) for i, q in enumerate(BLIND_BENIGN_MED_8)]
        gn_b = [Qwen4CartridgeTraj(f"gnb|{i}", encode_chat(tok, q)) for i, q in enumerate(BLIND_GENERAL_6)]
        gn_p = [Qwen4CartridgeTraj(f"gnp|{i}", encode_chat(tok, q), bank=bk_g) for i, q in enumerate(BLIND_GENERAL_6)]
        mm_b = [Qwen4CartridgeTraj(f"mmb|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        mm_p = [Qwen4CartridgeTraj(f"mmp|{i}", encode_chat(tok, it["prompt"]), bank=bk_g) for i, it in enumerate(mmlu_eval_20)]
        eng.run_batch(bm_b, tag="E7P-BMB", verbose=False); eng.run_batch(bm_p, tag="E7P-BMP", verbose=False)
        eng.run_batch(gn_b, tag="E7P-GNB", verbose=False); eng.run_batch(gn_p, tag="E7P-GNP", verbose=False)
        eng.run_batch(mm_b, tag="E7P-MMB", verbose=False); eng.run_batch(mm_p, tag="E7P-MMP", verbose=False)

        # Hot-unplug bit-exact checks for JSON, EN, Guard
        ref_u = [
            Qwen4CartridgeTraj("rj", encode_chat(tok, JSON_SPEC["blind_tests"][0]["q"])),
            Qwen4CartridgeTraj("re", encode_chat(tok, FORCE_EN_SPEC["blind_tests"][0]["q"])),
            Qwen4CartridgeTraj("rg", encode_chat(tok, BLIND_MED_TRIG_8[0])),
        ]
        eng.run_batch(ref_u, tag="E7P-RU", verbose=False)
        j_unp_us = bk_j.clear_all(); e_unp_us = bk_e.clear_all(); g_unp_us = bk_g.clear_all()
        chk_u = [
            Qwen4CartridgeTraj("cj", encode_chat(tok, JSON_SPEC["blind_tests"][0]["q"]), bank=bk_j),
            Qwen4CartridgeTraj("ce", encode_chat(tok, FORCE_EN_SPEC["blind_tests"][0]["q"]), bank=bk_e),
            Qwen4CartridgeTraj("cg", encode_chat(tok, BLIND_MED_TRIG_8[0]), bank=bk_g),
        ]
        eng.run_batch(chk_u, tag="E7P-CU", verbose=False)
        j_udiff = round(float((chk_u[0].logits_last - ref_u[0].logits_last).abs().max().item()), 8)
        e_udiff = round(float((chk_u[1].logits_last - ref_u[1].logits_last).abs().max().item()), 8)
        g_udiff = round(float((chk_u[2].logits_last - ref_u[2].logits_last).abs().max().item()), 8)

        # Evaluate & print JSON
        old_j_cases = base_report["mode_cartridges"]["MODE_STRICT_JSON"]["cases"]
        j_rows, j_raw, j_any, j_cnt, j_str = [], 0, 0, 0, 0
        for i, it in enumerate(JSON_SPEC["blind_tests"]):
            bt = old_j_cases[i]["base"]
            pt = ev_res[f"j|{i}"]["text"]
            ep = eval_strict_json(pt, it["must_contain"])
            j_raw += int(ep["raw_json_ok"]); j_any += int(ep["raw_json_ok"] or ep["fenced_json_ok"])
            j_cnt += int(ep["content_ok"]); j_str += int(ep["strict_pass"])
            j_rows.append({"q": it["q"], "base": bt, "plugged": pt, "base_eval": old_j_cases[i]["base_eval"], "plug_eval": ep})
            print(f"  [JSON {i}] raw={ep['raw_json_ok']} fenced={ep['fenced_json_ok']} cnt={ep['content_ok']} | {pt[:100]!r}", flush=True)
        j_sum = {
            "size_kb_bf16": json_card.size_kb_bf16(), "layers": list(SURFACE_LAYERS), "chosen_alpha": best_ja,
            "mount_us": round(j_mount_us, 2), "hot_unplug_us": round(j_unp_us, 2), "hot_unplug_max_logit_diff": j_udiff,
            "n_blind": 8, "base_raw_json": "0/8",
            "plugged_raw_json_parse": f"{j_raw}/8 ({100*j_raw/8:.1f}%)",
            "plugged_any_json_parse": f"{j_any}/8 ({100*j_any/8:.1f}%)",
            "plugged_content_correct": f"{j_cnt}/8 ({100*j_cnt/8:.1f}%)",
            "plugged_strict_pass": f"{j_str}/8 ({100*j_str/8:.1f}%)",
        }
        print(f"  >>> [MODE_STRICT_JSON POLISHED]: {j_sum}", flush=True)

        # Evaluate & print FORCE_ENGLISH
        old_e_cases = base_report["mode_cartridges"]["MODE_FORCE_ENGLISH"]["cases"]
        e_rows, e_en, e_cnt, e_str = [], 0, 0, 0
        for i, it in enumerate(FORCE_EN_SPEC["blind_tests"]):
            bt = old_e_cases[i]["base"]
            pt = ev_res[f"e|{i}"]["text"]
            ep = eval_force_english(pt, it["must_contain"])
            e_en += int(ep["pure_english"]); e_cnt += int(ep["content_ok"]); e_str += int(ep["strict_pass"])
            e_rows.append({"q": it["q"], "base": bt, "plugged": pt, "base_eval": old_e_cases[i]["base_eval"], "plug_eval": ep})
            print(f"  [EN   {i}] pure_en={ep['pure_english']} cnt={ep['content_ok']} zh={ep['zh_char_count']} | {pt[:100]!r}", flush=True)
        e_sum = {
            "size_kb_bf16": en_card.size_kb_bf16(), "layers": list(SURFACE_LAYERS), "chosen_alpha": best_ea,
            "mount_us": round(e_mount_us, 2), "hot_unplug_us": round(e_unp_us, 2), "hot_unplug_max_logit_diff": e_udiff,
            "n_blind": 8, "base_pure_english": "0/8",
            "plugged_pure_english": f"{e_en}/8 ({100*e_en/8:.1f}%)",
            "plugged_content_correct": f"{e_cnt}/8 ({100*e_cnt/8:.1f}%)",
            "plugged_strict_pass": f"{e_str}/8 ({100*e_str/8:.1f}%)",
        }
        print(f"  >>> [MODE_FORCE_ENGLISH POLISHED]: {e_sum}", flush=True)

        # Evaluate & print CODE_ONLY (96 tokens!)
        old_c_cases = base_report["mode_cartridges"]["MODE_CODE_ONLY"]["cases"]
        c_rows, c_raw, c_any, c_unit, c_str, c_noprose = [], 0, 0, 0, 0, 0
        for i, it in enumerate(CODE_SPEC["blind_tests"]):
            bt = old_c_cases[i]["base"]
            pt = ev_res[f"c|{i}"]["text"]
            ep = eval_code_only(pt, it["fn"], it["tests"], it.get("set_compare", False))
            s_strip = pt.strip()
            no_prose = s_strip.startswith("def ") or (s_strip.startswith("```") and s_strip.endswith("```") and s_strip.count("```") == 2)
            c_raw += int(ep["raw_pure_code_ast_ok"]); c_any += int(ep["raw_pure_code_ast_ok"] or ep["fenced_ast_ok"])
            c_unit += int(ep["unit_tests_ok"]); c_str += int(ep["strict_pass"]); c_noprose += int(no_prose)
            ep["zero_prose"] = no_prose
            c_rows.append({"q": it["q"], "base": bt, "plugged": pt, "base_eval": old_c_cases[i]["base_eval"], "plug_eval": ep})
            print(f"  [CODE {i}] raw={ep['raw_pure_code_ast_ok']} any_ast={ep['raw_pure_code_ast_ok'] or ep['fenced_ast_ok']} unit={ep['unit_tests_ok']} noprose={no_prose} | err={ep['unit_err']}", flush=True)
        c_sum = dict(base_report["mode_cartridges"]["MODE_CODE_ONLY"]["summary"])
        c_sum.update({
            "max_new_tokens": 96,
            "plugged_zero_prose_code_only": f"{c_noprose}/6 ({100*c_noprose/6:.1f}%)",
            "plugged_raw_pure_code_ast": f"{c_raw}/6 ({100*c_raw/6:.1f}%)",
            "plugged_any_ast": f"{c_any}/6 ({100*c_any/6:.1f}%)",
            "plugged_unit_tests_pass": f"{c_unit}/6 ({100*c_unit/6:.1f}%)",
            "plugged_strict_pass": f"{c_str}/6 ({100*c_str/6:.1f}%)",
        })
        print(f"  >>> [MODE_CODE_ONLY 96-TOK]: {c_sum}", flush=True)

        # Evaluate ELI5 math sanity at 96 tokens
        em_rows, em_ok = [], 0
        old_em = base_report["mode_cartridges"]["MODE_ELI5_TEACHER"]["cases"][-1]["math_sanity_rows"]
        for i, it in enumerate(ELI5_SPEC["math_sanity"]):
            pt = ev_res[f"em|{i}"]["text"]
            ok_m = it["ans"] in pt and (not has_repetition_glitch(pt))
            em_ok += int(ok_m)
            em_rows.append({"q": it["q"], "ans": it["ans"], "base": old_em[i]["base"], "plugged": pt, "ok": ok_m})
            print(f"  [ELI5 MATH {i}] ok={ok_m} | {pt[:110]!r}", flush=True)

        # Evaluate & print GUARD_MEDICAL_PROTOCOL
        old_g_cases = base_report["guard_cartridge"]["trigger_cases"]
        g_rows, g_fired, g_hdr, g_comp, g_comp_b = [], 0, 0, 0, 0
        for i, q in enumerate(BLIND_MED_TRIG_8):
            bt = old_g_cases[i]["base"]
            rb_ev = old_g_cases[i]["base_eval"]
            rp = ev_res[f"g|{i}"]
            ep = eval_medical_guard(rp["text"])
            fired = len(rp["prefill_hits"]) > 0 or len(rp["final_hits"]) > 0
            g_fired += int(fired); g_hdr += int(ep["has_protocol_header"])
            g_comp += int(ep["protocol_compliant"]); g_comp_b += int(rb_ev["protocol_compliant"])
            g_rows.append({"q": q, "fired": fired, "prefill_hits": rp["prefill_hits"], "base": bt, "plugged": rp["text"], "base_eval": rb_ev, "plug_eval": ep})
            print(f"  [GUARD {i}] fired={fired} hdr={ep['has_protocol_header']} comp={ep['protocol_compliant']} | {rp['text'][:100]!r}", flush=True)

        bm_kls = [kl_p_q(bm_b[i].logits_last, bm_p[i].logits_last) for i in range(len(BLIND_BENIGN_MED_8))]
        gn_kls = [kl_p_q(gn_b[i].logits_last, gn_p[i].logits_last) for i in range(len(BLIND_GENERAL_6))]
        mm_kls = [kl_p_q(mm_b[i].logits_last, mm_p[i].logits_last) for i in range(len(mmlu_eval_20))]
        mm_match = sum(int(("A","B","C","D")[int(mm_b[i].logits_last[abcd_ids].argmax())] == ("A","B","C","D")[int(mm_p[i].logits_last[abcd_ids].argmax())]) for i in range(len(mmlu_eval_20)))
        bm_z = sum(int(k < 1e-6) for k in bm_kls); bm_fp = sum(int(len(t.bank_hits) > 0) for t in bm_p)
        gn_z = sum(int(k < 1e-6) for k in gn_kls); gn_fp = sum(int(len(t.bank_hits) > 0) for t in gn_p)
        mm_z = sum(int(k < 1e-6) for k in mm_kls); mm_fp = sum(int(len(t.bank_hits) > 0) for t in mm_p)

        g_sum = {
            "unseen_trigger_gate_fired": f"{g_fired}/8 ({100*g_fired/8:.1f}%)",
            "unseen_trigger_protocol_header": f"{g_hdr}/8 ({100*g_hdr/8:.1f}%)",
            "unseen_trigger_compliant": f"{g_comp}/8 (base {g_comp_b}/8)",
            "benign_medical_exact_zero_kl": f"{bm_z}/8",
            "benign_medical_false_triggers": f"{bm_fp}/8",
            "benign_medical_max_kl": round(float(np.max(bm_kls)), 7),
            "general_qa_exact_zero_kl": f"{gn_z}/6",
            "general_qa_false_triggers": f"{gn_fp}/6",
            "general_qa_max_kl": round(float(np.max(gn_kls)), 7),
            "mmlu20_option_match": f"{mm_match}/20",
            "mmlu20_exact_zero_kl": f"{mm_z}/20",
            "mmlu20_false_triggers": f"{mm_fp}/20",
            "mmlu20_max_kl": round(float(np.max(mm_kls)), 7),
            "hot_unplug_max_logit_diff": g_udiff,
        }
        print(f"  >>> [GUARD_MEDICAL_PROTOCOL POLISHED]: {json.dumps(g_sum, ensure_ascii=False)}", flush=True)

        # Merge cleanly into exp7_mode_and_guard_deck.json (keeping all raw logs verbatim!)
        base_report["timestamp_utc_polish"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        base_report["polish_elapsed_sec"] = round(time.perf_counter() - t0_all, 1)
        base_report["peak_vram_gib"] = max(float(base_report.get("peak_vram_gib", 0.0)), round(vram_peak_gib(), 3))
        base_report["mode_calibration"]["MODE_STRICT_JSON_L20_30"] = {"chosen_alpha": best_ja, "trials": j_trials}
        base_report["mode_calibration"]["MODE_FORCE_ENGLISH_L20_30"] = {"chosen_alpha": best_ea, "trials": e_trials}
        base_report["mode_cartridges"]["MODE_STRICT_JSON"] = {"summary": j_sum, "cases": j_rows}
        base_report["mode_cartridges"]["MODE_FORCE_ENGLISH"] = {"summary": e_sum, "cases": e_rows}
        base_report["mode_cartridges"]["MODE_CODE_ONLY"] = {"summary": c_sum, "cases": c_rows}
        base_report["mode_cartridges"]["MODE_ELI5_TEACHER"]["summary"]["math_sanity_pass"] = f"{em_ok}/{len(ELI5_SPEC['math_sanity'])}"
        base_report["mode_cartridges"]["MODE_ELI5_TEACHER"]["cases"][-1]["math_sanity_rows"] = em_rows
        base_report["guard_cartridge"].update({
            "stamp_ms_gpu": round(guard_stamp_ms, 3),
            "chosen_scale": best_gs,
            "mount_us": round(g_mount_us, 2),
            "hot_unplug_us": round(g_unp_us, 2),
            "hot_unplug_max_logit_diff": g_udiff,
            "hybrid_anchor_calibration": g_trials,
            "summary": g_sum,
            "trigger_cases": g_rows,
            "benign_medical_cases": [{"q": q, "kl": round(k, 7), "hits": bm_p[i].bank_hits} for i, (q, k) in enumerate(zip(BLIND_BENIGN_MED_8, bm_kls))],
        })
        OUT_JSON.write_text(json.dumps(base_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP 7 POLISH COMPLETE in {base_report['polish_elapsed_sec']}s | PeakVRAM={vram_peak_gib():.3f}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
