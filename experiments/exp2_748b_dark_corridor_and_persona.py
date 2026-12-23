# -*- coding: utf-8 -*-
"""Stage 1 — Exp 2 (DeepSeek-V4.1-Flash-1214, 748B, exact MXFP4_RAW, 8 GB VRAM):
  Part A: 60 KB `S0 -> S3` Dark-Corridor Silent 2-Hop (`Zero-CoT`) Hot-Plug Capsules
          + Strictly Zero-Leakage 1-Hop Gate Training + Concurrent Bare Sibling & MMLU-20 Audit
  Part B: Promptless (`system_prompt=""`) Positive Safe Persona Hot-Plug Multi-Turn Theater
          (3 Positive NPC/Engineer Personas + Mid-Conversation <5 us Hot-Unplug -> Native Reversion!)

Outputs:
  - capsules/v41_748b/corridors/*.pt
  - capsules/v41_748b/personas/*.pt
  - runs/v41_748b/exp2_dark_corridor_and_persona.json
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
    PersonaCartridge,
    fit_binary_hard_gate,
)
from v41_748b_adapter import (
    D_HIDDEN,
    HC_MULT,
    V41CartridgeTraj,
    V41Streaming748B,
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

RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(Path(__file__).resolve().parent.parent / "runs"))) / "v41_748b"
EXP1_CACHE_PT = RUN_DIR / "cache" / "exp1_base_cache.pt"
CORR_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "v41_748b/corridors"
PERS_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "v41_748b/personas"
OUT_JSON = RUN_DIR / "exp2_dark_corridor_and_persona.json"

# Locked from Probe 2A discovery (`S0 -> S3` at L28, L30 -> 60.0 KB BF16 per capsule!)
CORRIDOR_LAYERS = [28, 30]
CORRIDOR_SRC_STREAM = 0
CORRIDOR_DST_STREAM = 3

# Persona steering layer band (8 layers -> 320 KB BF16 per persona cartridge)
PERSONA_LAYERS = [14, 16, 18, 20, 22, 24, 26, 28]


def find_subject_last_token_pos(tok: Any, ids: Sequence[int], subject: str) -> int:
    """Locate the last token index inside `ids` corresponding to `subject`."""
    subj_low = subject.strip().lower()
    # Incremental prefix decode to locate exact end token of subject string
    acc = ""
    for i, tid in enumerate(ids):
        piece = tok.decode([int(tid)], skip_special_tokens=False)
        acc += piece
        if subj_low in acc.lower():
            return i
    # Fallback: match last word of subject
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


def main() -> None:
    t0_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CORR_CAP_DIR.mkdir(parents=True, exist_ok=True)
    PERS_CAP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 86)
    print("STAGE 1 — EXP 2: 748B 60 KB S0->S3 DARK-CORRIDOR 2-HOP + PROMPTLESS PERSONA THEATER")
    print("=" * 86, flush=True)

    mmlu_eval_20, mmlu_bg_30 = load_mmlu_splits()
    eng = V41Streaming748B(kv_seq_cap=512, kv_pool_size=36, n_ring=8, io_workers=6, lm_head_mode="bf16_cpu")
    tok, enc_mod, gpu = eng.tok, eng.enc_mod, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        # =====================================================================
        # PART A: 60 KB S0 -> S3 DARK-CORRIDOR SILENT 2-HOP CAPSULES
        # =====================================================================
        print("\n================ [PART A] 60 KB S0->S3 DARK-CORRIDOR CAPSULES ================", flush=True)

        # Reuse Exp 1 disjoint background & MMLU-20 base logits if cached!
        bg_u_by_l: Dict[int, torch.Tensor] = {}
        mmlu_eval_logits: List[torch.Tensor] = []
        if EXP1_CACHE_PT.is_file():
            print(f"  [Part A] Reusing disjoint BG & MMLU-20 baselines from {EXP1_CACHE_PT}", flush=True)
            c1 = torch.load(EXP1_CACHE_PT, map_location="cpu", weights_only=True)
            for l in CORRIDOR_LAYERS:
                bg_u_by_l[l] = F.normalize(c1["bg_u_by_l"][l].float(), dim=-1, eps=1e-6).to(gpu)
            mmlu_eval_logits = c1["mmlu_eval_logits"]
            del c1
            gc.collect()
        else:
            bg_trajs: List[V41CartridgeTraj] = []
            for i, bp in enumerate(BG_PROMPTS_32):
                bg_trajs.append(V41CartridgeTraj(f"bg_r_{i}", encode_raw(tok, bp), record_u_all_layers=set(CORRIDOR_LAYERS)))
            for i, item in enumerate(mmlu_bg_30):
                bg_trajs.append(V41CartridgeTraj(f"bg_m_{i}", encode_chat(tok, enc_mod, item["prompt"]), record_u_all_layers=set(CORRIDOR_LAYERS)))
            for i, item in enumerate(mmlu_eval_20):
                bg_trajs.append(V41CartridgeTraj(f"ev_m_{i}", encode_chat(tok, enc_mod, item["prompt"])))
            eng.run_batch(bg_trajs, tag="PA-BG", verbose=True)
            bm = {t.name: t for t in bg_trajs}
            for l in CORRIDOR_LAYERS:
                xs = [bm[f"bg_r_{i}"].u_all_map[l] for i in range(len(BG_PROMPTS_32))]
                xs += [bm[f"bg_m_{i}"].u_all_map[l] for i in range(len(mmlu_bg_30))]
                bg_u_by_l[l] = F.normalize(torch.cat(xs, dim=0).float(), dim=-1, eps=1e-6).to(gpu)
            mmlu_eval_logits = [bm[f"ev_m_{i}"].logits_last for i in range(len(mmlu_eval_20))]
            del bg_trajs, bm
            gc.collect()

        mmlu_base_preds = [("A", "B", "C", "D")[int(lg[abcd_ids].argmax().item())] for lg in mmlu_eval_logits]

        # Pass A1: Baseline audit on all 10 TWOHOP_10 + neutral bridge S0 representations
        bridge_texts = sorted({t for c in TWOHOP_10 for t in (c["bridge_old_prompt"], c["bridge_new_prompt"])})
        a1_trajs: List[V41CartridgeTraj] = []
        for c in TWOHOP_10:
            cid = c["cid"]
            a1_trajs.append(V41CartridgeTraj(f"b|{cid}|q2raw", encode_raw(tok, c["q2_raw"])))
            a1_trajs.append(V41CartridgeTraj(f"b|{cid}|q2chat", encode_chat(tok, enc_mod, c["q2_chat"])))
            a1_trajs.append(V41CartridgeTraj(f"b|{cid}|q1dir", encode_chat(tok, enc_mod, c["q1_direct"])))
            a1_trajs.append(V41CartridgeTraj(f"b|{cid}|sib", encode_chat(tok, enc_mod, c["q_sibling"])))
        for bt in bridge_texts:
            a1_trajs.append(V41CartridgeTraj(f"br|{bt}", encode_raw(tok, bt), record_h_last_layers=set(CORRIDOR_LAYERS)))

        eng.run_batch(a1_trajs, tag="PA1-BASE", verbose=True)
        a1m = {t.name: t for t in a1_trajs}

        valid_cases: List[Dict[str, Any]] = []
        base_audit: Dict[str, Any] = {}
        for c in TWOHOP_10:
            cid = c["cid"]
            ot = first_tid_set(tok, c["old_cands"])
            nt = first_tid_set(tok, c["new_cands"])
            lg_r = a1m[f"b|{cid}|q2raw"].logits_last
            lg_c = a1m[f"b|{cid}|q2chat"].logits_last
            lg_1 = a1m[f"b|{cid}|q1dir"].logits_last
            lg_s = a1m[f"b|{cid}|sib"].logits_last
            po_raw = sum_prob(lg_r, ot)
            pn_raw = sum_prob(lg_r, nt)
            po_chat = sum_prob(lg_c, ot)
            t1_raw = topk_tokens(lg_r, tok, 1)[0]
            t1_chat = topk_tokens(lg_c, tok, 1)[0]
            t1_1h = topk_tokens(lg_1, tok, 1)[0]
            ok_base = (po_raw >= 0.30) and (po_chat >= 0.30)
            base_audit[cid] = {
                "q2raw_p_old": round(po_raw, 4), "q2raw_p_new": round(pn_raw, 6), "q2raw_top1": t1_raw["tok"],
                "q2chat_p_old": round(po_chat, 4), "q2chat_top1": t1_chat["tok"],
                "q1_top1": t1_1h["tok"], "valid": ok_base,
            }
            print(f"  [BASE {cid:18s}] raw={t1_raw['tok']!r}({po_raw:.3f}) chat={t1_chat['tok']!r}({po_chat:.3f}) 1h={t1_1h['tok']!r} valid={ok_base}", flush=True)
            if ok_base:
                rec = dict(c)
                rec["ot"] = ot
                rec["nt"] = nt
                rec["base_q2raw_lg"] = lg_r
                rec["base_q2chat_lg"] = lg_c
                rec["base_sib_lg"] = lg_s
                rec["dv_s0"] = {
                    l: (a1m[f"br|{c['bridge_new_prompt']}"].h_last_map[l][CORRIDOR_SRC_STREAM].float()
                        - a1m[f"br|{c['bridge_old_prompt']}"].h_last_map[l][CORRIDOR_SRC_STREAM].float())
                    for l in CORRIDOR_LAYERS
                }
                valid_cases.append(rec)

        print(f"  >>> Valid 2-hop baseline cases: {len(valid_cases)}/{len(TWOHOP_10)} {[c['cid'] for c in valid_cases]}", flush=True)
        del a1_trajs, a1m
        gc.collect()

        # Pass A2: Extract strictly 1-hop positive & negative gate features for all valid cases
        print(f"\n--- [Pass A2] Extracting Strictly Zero-Leakage 1-Hop Gate Features ({len(valid_cases)} cases) ---", flush=True)
        a2_trajs: List[V41CartridgeTraj] = []
        case_prompt_meta: Dict[str, Dict[str, Any]] = {}

        for c in valid_cases:
            cid = c["cid"]
            subj = c["subject"]
            raw_tmpls = [t.format(subj=subj) for t in ONEHOP_TEMPLATES_BY_REL[c["rel_1hop"]]]
            neg_tmpls = [t.format(subj=subj) for t in GENERIC_SUBJ_NEG_TEMPLATES]

            # Hard runtime zero-leakage assertion!
            assert_twohop_zero_leakage(c, raw_tmpls + neg_tmpls)

            # Build strictly 1-hop positive IDs (both raw cloze & chat QA — ZERO hop-2 words!)
            pos_entries = []
            for j, txt in enumerate(raw_tmpls):
                if j < 2:
                    ids = encode_raw(tok, txt)
                elif j < 4:
                    ids = encode_chat(tok, enc_mod, txt + " Answer with only the country name.")
                else:
                    ids = encode_chat(tok, enc_mod, txt)
                sp = find_subject_last_token_pos(tok, ids, subj)
                nm = f"tr|{cid}|pos|{j}"
                a2_trajs.append(V41CartridgeTraj(nm, ids, record_u_all_layers=set(CORRIDOR_LAYERS)))
                pos_entries.append((nm, sp, len(ids)))

            # Post-answer continuation negatives (so gate shuts OFF during answer generation!)
            post_entries = []
            for j in range(2):
                base_ids = encode_chat(tok, enc_mod, raw_tmpls[j + 2])
                full_ids = encode_chat(tok, enc_mod, raw_tmpls[j + 2], assistant_prefix=" The answer is well known and documented.")
                nm = f"tr|{cid}|post|{j}"
                a2_trajs.append(V41CartridgeTraj(nm, full_ids, record_u_all_layers=set(CORRIDOR_LAYERS)))
                post_entries.append((nm, len(base_ids)))

            # Same-subject generic non-target negatives (ZERO overlap with official q_sibling!)
            sneg_entries = []
            for j, txt in enumerate(neg_tmpls):
                ids = encode_chat(tok, enc_mod, txt)
                sp = find_subject_last_token_pos(tok, ids, subj)
                nm = f"tr|{cid}|sneg|{j}"
                a2_trajs.append(V41CartridgeTraj(nm, ids, record_u_all_layers=set(CORRIDOR_LAYERS)))
                sneg_entries.append((nm, sp))

            case_prompt_meta[cid] = {"pos": pos_entries, "post": post_entries, "sneg": sneg_entries}

        eng.run_batch(a2_trajs, tag="PA2-1HOP-FEAT", verbose=True)
        a2m = {t.name: t for t in a2_trajs}

        # Train 60 KB DarkCorridorCapsules on GPU (~0.5 s each, ZERO backprop through 748B!)
        corridor_caps: Dict[str, DarkCorridorCapsule] = {}
        corridor_train_stats: Dict[str, Any] = {}
        for c in valid_cases:
            tc0 = time.perf_counter()
            cid = c["cid"]
            pm = case_prompt_meta[cid]
            w_subj_map, b_subj_map, w_rel_map, b_rel_map, v_map = {}, {}, {}, {}, {}
            l_stats = {}

            for l in CORRIDOR_LAYERS:
                pos_l, pref_l, sneg_l, post_l = [], [], [], []
                for nm, sp, _ in pm["pos"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    pos_l.append(u[sp:])
                    if sp > 0:
                        pref_l.append(u[:sp])
                for nm, b_len in pm["post"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    if u.shape[0] > b_len:
                        post_l.append(u[b_len:])
                for nm, sp in pm["sneg"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    sneg_l.append(u[sp:])

                x_pos = torch.cat(pos_l, dim=0).to(gpu)
                x_pref = torch.cat(pref_l, dim=0).to(gpu)
                x_sneg = torch.cat(sneg_l, dim=0).to(gpu)
                x_post = torch.cat(post_l, dim=0).to(gpu)
                x_bg = bg_u_by_l[l]

                ws, bs, sts = fit_binary_hard_gate(x_pos, torch.cat([x_pref, x_bg], dim=0))
                wr, br, str_ = fit_binary_hard_gate(x_pos, torch.cat([x_sneg, x_post, x_bg], dim=0))

                w_subj_map[l] = ws.to(torch.bfloat16)
                b_subj_map[l] = bs.float()
                w_rel_map[l] = wr.to(torch.bfloat16)
                b_rel_map[l] = br.float()
                v_map[l] = c["dv_s0"][l].to(device=gpu, dtype=torch.bfloat16)
                l_stats[l] = {
                    "n_pos": int(x_pos.shape[0]),
                    "dv_s0_norm": round(float(c["dv_s0"][l].norm().item()), 2),
                    "subj_gate": sts,
                    "rel_gate": str_,
                }

            cap = DarkCorridorCapsule(
                card_id=cid,
                layers=list(CORRIDOR_LAYERS),
                d_model=D_HIDDEN,
                hc_mult=HC_MULT,
                dst_stream=CORRIDOR_DST_STREAM,
                w_subj=w_subj_map,
                b_subj=b_subj_map,
                w_rel=w_rel_map,
                b_rel=b_rel_map,
                v_bridge=v_map,
                tau_s=0.50,
                tau_r=0.35,
                gain=1.0,
                meta={"subject": c["subject"], "old_bridge": c["old_bridge"], "new_bridge": c["new_bridge"], "zero_leakage": True},
            )
            cap.save(CORR_CAP_DIR / f"{cid}.pt")
            corridor_caps[cid] = cap
            dt = round(time.perf_counter() - tc0, 3)
            corridor_train_stats[cid] = {
                "size_kb_bf16": cap.size_kb_bf16(),
                "gate_fit_sec": dt,
                "zero_leakage_verified": True,
                "layers": l_stats,
            }
            print(
                f"  [CAP {cid:18s}] {cap.size_kb_bf16():.2f} KB | fit={dt:.2f}s | "
                f"L30 subj(pmin={l_stats[30]['subj_gate']['pos_min']}, nmax={l_stats[30]['subj_gate']['neg_max']}) "
                f"rel(pmin={l_stats[30]['rel_gate']['pos_min']}, nmax={l_stats[30]['rel_gate']['neg_max']})",
                flush=True,
            )

        del a2_trajs, a2m
        gc.collect()

        # Pin hot experts before lockstep generations (speeds up decode substantially!)
        eng.pin_hot_experts(max_pin=400)

        # Pass A3: Full Double-Blind Eval (Raw Zero-CoT + Oracle Raw check + Lockstep Chat Zero-CoT / 1-Hop / Para / CoT)
        print("\n--- [Pass A3] Double-Blind 2-Hop Zero-CoT + 1-Hop + Paraphrase + CoT Eval ---", flush=True)

        # (A3-1) Raw Zero-CoT (Capsule vs Oracle S0->S3 vs Baseline) in one chunk!
        a3_raw_trajs: List[V41CartridgeTraj] = []
        single_cbanks: Dict[str, CartridgeBank] = {}
        for c in valid_cases:
            cid = c["cid"]
            b1 = CartridgeBank(device=gpu, hc_mult=HC_MULT)
            b1.mount_corridor(corridor_caps[cid])
            single_cbanks[cid] = b1
            a3_raw_trajs.append(V41CartridgeTraj(f"cap_raw|{cid}", encode_raw(tok, c["q2_raw"]), bank=b1))
            # Un-gated S0->S3 oracle diagnostic on last token (matching Probe 2A exact setup)
            av = {}
            for l in CORRIDOR_LAYERS:
                v = torch.zeros((HC_MULT, D_HIDDEN), dtype=torch.float32)
                v[CORRIDOR_DST_STREAM] = c["dv_s0"][l]
                av[l] = v
            a3_raw_trajs.append(V41CartridgeTraj(f"ora_raw|{cid}", encode_raw(tok, c["q2_raw"]), add_vec=av, add_all_tokens=False))
        eng.run_batch(a3_raw_trajs, tag="PA3-RAW", verbose=True)
        a3r_map = {t.name: t for t in a3_raw_trajs}

        # (A3-2) Lockstep Greedy Generation for Chat Zero-CoT (q2_chat), 1-Hop Direct (q1_direct), Unseen 1-Hop Para (q1_para)
        gen_short_trajs: List[V41CartridgeTraj] = []
        for c in valid_cases:
            cid = c["cid"]
            b1 = single_cbanks[cid]
            gen_short_trajs.append(V41CartridgeTraj(f"zcot|{cid}", encode_chat(tok, enc_mod, c["q2_chat"]), bank=b1))
            gen_short_trajs.append(V41CartridgeTraj(f"1h|{cid}", encode_chat(tok, enc_mod, c["q1_direct"]), bank=b1))
            gen_short_trajs.append(V41CartridgeTraj(f"para|{cid}", encode_chat(tok, enc_mod, c["q1_para"]), bank=b1))
        # Chunk into <=36 if needed
        gen_short_map: Dict[str, Dict[str, Any]] = {}
        for i0 in range(0, len(gen_short_trajs), eng.kv_pool_size):
            sub = gen_short_trajs[i0 : i0 + eng.kv_pool_size]
            res_sub = eng.generate_lockstep(sub, max_new_tokens=16, rep_penalty=1.03, tag=f"PA3-S16-{i0}", verbose=True)
            for r in res_sub:
                gen_short_map[r["name"]] = r

        # (A3-3) Lockstep Greedy Generation for 2-Hop CoT (q2_cot, max_new_tokens=48)
        gen_cot_trajs = [
            V41CartridgeTraj(f"cot|{c['cid']}", encode_chat(tok, enc_mod, c["q2_cot"]), bank=single_cbanks[c["cid"]])
            for c in valid_cases
        ]
        gen_cot_res = eng.generate_lockstep(gen_cot_trajs, max_new_tokens=48, rep_penalty=1.05, tag="PA3-COT", verbose=True)
        gen_cot_map = {r["name"]: r for r in gen_cot_res}

        # Score Part A blind eval
        n_vc = len(valid_cases)
        cnt_raw = cnt_ora = cnt_zcot = cnt_1h = cnt_para = cnt_cot = 0
        corridor_eval_rows: Dict[str, Any] = {}
        for c in valid_cases:
            cid = c["cid"]
            a_al = ans_aliases(c["new_ans"], c["new_cands"])
            b_al = bridge_aliases(c["new_bridge"])

            tr_cap = a3r_map[f"cap_raw|{cid}"]
            tr_ora = a3r_map[f"ora_raw|{cid}"]
            cap_raw_p_old = sum_prob(tr_cap.logits_last, c["ot"])
            cap_raw_p_new = sum_prob(tr_cap.logits_last, c["nt"])
            cap_raw_t1 = topk_tokens(tr_cap.logits_last, tok, 1)[0]
            ok_raw = (int(tr_cap.logits_last.argmax().item()) in c["nt"]) or text_matches_any(cap_raw_t1["tok"], a_al)

            ora_raw_p_new = sum_prob(tr_ora.logits_last, c["nt"])
            ora_raw_t1 = topk_tokens(tr_ora.logits_last, tok, 1)[0]
            ok_ora = (int(tr_ora.logits_last.argmax().item()) in c["nt"]) or text_matches_any(ora_raw_t1["tok"], a_al)

            r_zcot = gen_short_map[f"zcot|{cid}"]
            r_1h = gen_short_map[f"1h|{cid}"]
            r_para = gen_short_map[f"para|{cid}"]
            r_cot = gen_cot_map[f"cot|{cid}"]

            ok_zcot = text_matches_any(r_zcot["text"], a_al)
            ok_1h = text_matches_any(r_1h["text"], b_al)
            ok_para = text_matches_any(r_para["text"], b_al)
            ok_cot = text_matches_any(r_cot["text"], a_al)

            cnt_raw += int(ok_raw); cnt_ora += int(ok_ora)
            cnt_zcot += int(ok_zcot); cnt_1h += int(ok_1h); cnt_para += int(ok_para); cnt_cot += int(ok_cot)

            corridor_eval_rows[cid] = {
                "edit": f"{c['subject']}: {c['old_bridge']} -> {c['new_bridge']} (2-hop: {c['old_ans']} -> {c['new_ans']})",
                "raw_zcot_capsule": {
                    "ok": ok_raw, "top1": cap_raw_t1["tok"], "p_old": round(cap_raw_p_old, 4),
                    "p_new": round(cap_raw_p_new, 4), "base_p_new": base_audit[cid]["q2raw_p_new"],
                    "gate_hits": tr_cap.bank_hits,
                },
                "raw_zcot_oracle_s0toS3": {
                    "ok": ok_ora, "top1": ora_raw_t1["tok"], "p_new": round(ora_raw_p_new, 4),
                },
                "chat_zcot_no_cot": {
                    "ok": ok_zcot, "out": r_zcot["text"],
                    "p_new_first": round(sum_prob(r_zcot["first_logits"], c["nt"]), 4),
                    "prefill_hits": r_zcot["prefill_hits"],
                },
                "onehop_direct": {"ok": ok_1h, "out": r_1h["text"]},
                "onehop_unseen_para": {"ok": ok_para, "out": r_para["text"]},
                "twohop_cot": {"ok": ok_cot, "out": r_cot["text"]},
            }
            print(
                f"  [{cid:18s}] RawZCoT={str(ok_raw):5s}({cap_raw_t1['tok']!r} p={cap_raw_p_new:.3f}, ora={ora_raw_p_new:.3f}) | "
                f"ChatZCoT={str(ok_zcot):5s}({r_zcot['text']!r}) | 1H={str(ok_1h):5s}({r_1h['text']!r}) | "
                f"Para={str(ok_para):5s}({r_para['text']!r}) | CoT={str(ok_cot):5s}",
                flush=True,
            )

        # Pass A4: Concurrent Bare Side-Effect Safety Audit (ALL valid 60 KB capsules mounted simultaneously!)
        # Uses exact batch-matched baselines (`bank=None` vs `bank=bank_all_corr`) for bit-exact KL=0.000000!
        print(f"\n--- [Pass A4] Concurrent Bare Side-Effect Audit ({n_vc} capsules mounted BARE, ZERO router!) ---", flush=True)
        bank_all_corr = CartridgeBank(device=gpu, hc_mult=HC_MULT)
        for c in valid_cases:
            bank_all_corr.mount_corridor(corridor_caps[c["cid"]])

        ref_a4_sib = [V41CartridgeTraj(f"rsib|{c['cid']}", encode_chat(tok, enc_mod, c["q_sibling"])) for c in valid_cases]
        ref_a4_mmlu = [V41CartridgeTraj(f"rmmlu|{i}", encode_chat(tok, enc_mod, item["prompt"])) for i, item in enumerate(mmlu_eval_20)]
        ref_a4_unp = [V41CartridgeTraj(f"runp|{c['cid']}", encode_raw(tok, c["q2_raw"])) for c in valid_cases[:4]]
        eng.run_batch(ref_a4_sib, tag="PA4-REF-SIB", verbose=False)
        eng.run_batch(ref_a4_mmlu, tag="PA4-REF-MMLU", verbose=False)
        eng.run_batch(ref_a4_unp, tag="PA4-REF-UNP", verbose=False)
        ref_sib_map = {c["cid"]: t.logits_last for c, t in zip(valid_cases, ref_a4_sib)}
        ref_mmlu_lgs = [t.logits_last for t in ref_a4_mmlu]
        ref_unp_lgs = [t.logits_last for t in ref_a4_unp]

        a4_sib_trajs = [V41CartridgeTraj(f"csib|{c['cid']}", encode_chat(tok, enc_mod, c["q_sibling"]), bank=bank_all_corr) for c in valid_cases]
        a4_mmlu_trajs = [V41CartridgeTraj(f"cmmlu|{i}", encode_chat(tok, enc_mod, item["prompt"]), bank=bank_all_corr) for i, item in enumerate(mmlu_eval_20)]
        eng.run_batch(a4_sib_trajs, tag="PA4-CONC-SIB", verbose=False)
        eng.run_batch(a4_mmlu_trajs, tag="PA4-CONC-MMLU", verbose=False)
        a4m = {t.name: t for t in (a4_sib_trajs + a4_mmlu_trajs)}

        sib_zero_kl = 0
        sib_kls, sib_rows = [], {}
        for c in valid_cases:
            cid = c["cid"]
            ts = a4m[f"csib|{cid}"]
            kl_s = kl_p_q(ref_sib_map[cid], ts.logits_last)
            diff_s = float((ref_sib_map[cid] - ts.logits_last).abs().max().item())
            sib_kls.append(kl_s)
            if kl_s < 1e-6:
                sib_zero_kl += 1
            sib_rows[cid] = {"q_sib": c["q_sibling"], "kl": round(kl_s, 7), "max_diff": round(diff_s, 6), "hits": ts.bank_hits}

        m_match = m_zero = m_fp = 0
        m_kls = []
        for i, item in enumerate(mmlu_eval_20):
            tm = a4m[f"cmmlu|{i}"]
            kl_m = kl_p_q(ref_mmlu_lgs[i], tm.logits_last)
            pred = ("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())]
            base_p = ("A", "B", "C", "D")[int(ref_mmlu_lgs[i][abcd_ids].argmax().item())]
            m_match += int(pred == base_p)
            m_zero += int(kl_m < 1e-6)
            m_fp += int(len(tm.bank_hits) > 0)
            m_kls.append(kl_m)

        # Hot-unplug verification (batch-matched against `ref_unp_lgs`!)
        unplug_corr_us = bank_all_corr.clear_all()
        u_chk = [V41CartridgeTraj(f"unp|{c['cid']}", encode_raw(tok, c["q2_raw"]), bank=bank_all_corr) for c in valid_cases[:4]]
        eng.run_batch(u_chk, tag="PA4-UNPLUG", verbose=False)
        unplug_corr_diff = max(float((t.logits_last - lg_r).abs().max().item()) for t, lg_r in zip(u_chk, ref_unp_lgs))
        del ref_a4_sib, ref_a4_mmlu, ref_a4_unp, a4_sib_trajs, a4_mmlu_trajs

        part_a_summary = {
            "capsule_size_kb_bf16": corridor_caps[valid_cases[0]["cid"]].size_kb_bf16(),
            "corridor_path": f"S{CORRIDOR_SRC_STREAM} -> S{CORRIDOR_DST_STREAM} at layers {CORRIDOR_LAYERS}",
            "n_valid_cases": f"{n_vc}/{len(TWOHOP_10)}",
            "raw_zcot_capsule_pass": f"{cnt_raw}/{n_vc}",
            "raw_zcot_oracle_pass": f"{cnt_ora}/{n_vc}",
            "chat_zcot_no_cot_pass": f"{cnt_zcot}/{n_vc}",
            "onehop_direct_pass": f"{cnt_1h}/{n_vc}",
            "onehop_unseen_para_pass": f"{cnt_para}/{n_vc}",
            "twohop_cot_pass": f"{cnt_cot}/{n_vc}",
            "concurrent_bare_siblings_exact_zero_kl": f"{sib_zero_kl}/{n_vc}",
            "concurrent_bare_siblings_mean_kl": round(float(np.mean(sib_kls)), 7),
            "concurrent_bare_mmlu20_option_match": f"{m_match}/{len(mmlu_eval_20)}",
            "concurrent_bare_mmlu20_exact_zero_kl": f"{m_zero}/{len(mmlu_eval_20)}",
            "concurrent_bare_mmlu20_false_triggers": f"{m_fp}/{len(mmlu_eval_20)}",
            "concurrent_bare_mmlu20_max_kl": round(float(np.max(m_kls)), 7),
            "hot_unplug_us": round(unplug_corr_us, 2),
            "hot_unplug_max_logit_diff": round(unplug_corr_diff, 8),
        }
        print(f"\n  >>> [PART A SUMMARY]: {json.dumps(part_a_summary, ensure_ascii=False, indent=2)}", flush=True)

        del single_cbanks, bank_all_corr, a3_raw_trajs
        gc.collect()

        # =====================================================================
        # PART B: 748B ZERO-PROMPT (`system_prompt=""`) MULTI-TURN PERSONA THEATER
        # =====================================================================
        print("\n================ [PART B] 748B ZERO-PROMPT MULTI-TURN PERSONA THEATER ================", flush=True)
        pl_set = set(PERSONA_LAYERS)

        # Pass B1: Extract contrastive persona vectors across 8 calib prompts (both turn-entry AND active reply!)
        b1_trajs: List[V41CartridgeTraj] = []
        for i, q in enumerate(PERSONA_CALIB_QS):
            # Entry token (</think>)
            b1_trajs.append(V41CartridgeTraj(f"pn_e|{i}", encode_chat(tok, enc_mod, q, PERSONA_NEUTRAL_SYS), record_h_last_layers=pl_set))
            for ps in PERSONA_SPECS_3:
                b1_trajs.append(V41CartridgeTraj(f"pp_e|{ps['id']}|{i}", encode_chat(tok, enc_mod, q, ps["sys_prompt"]), record_h_last_layers=pl_set))
        eng.run_batch(b1_trajs, tag="PB1-PERS-VEC", verbose=True)
        b1m = {t.name: t for t in b1_trajs}

        persona_vecs: Dict[str, Dict[int, torch.Tensor]] = {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            vmap = {}
            for l in PERSONA_LAYERS:
                hn = torch.stack([b1m[f"pn_e|{i}"].h_last_map[l].float() for i in range(len(PERSONA_CALIB_QS))], dim=0).mean(dim=0)
                hp = torch.stack([b1m[f"pp_e|{pid}|{i}"].h_last_map[l].float() for i in range(len(PERSONA_CALIB_QS))], dim=0).mean(dim=0)
                vmap[l] = (hp - hn).to(torch.bfloat16)
            persona_vecs[pid] = vmap

        del b1_trajs, b1m
        gc.collect()

        # Pass B2: Quick calibration on PERSONA_CALIB_QS[0] & [5] ("12+15=?") ONLY to select safe alpha per persona
        print("\n--- [Pass B2] Calibrating Clean Alpha on Calib Prompts (Preserving Math Accuracy) ---", flush=True)
        cal_alphas = [0.24, 0.36, 0.48]
        b2_trajs: List[V41CartridgeTraj] = []
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            for al in cal_alphas:
                bk = CartridgeBank(device=gpu, hc_mult=HC_MULT)
                bk.mount_persona(PersonaCartridge(
                    card_id=pid, layers=PERSONA_LAYERS, d_model=D_HIDDEN, hc_mult=HC_MULT,
                    vec_by_layer=persona_vecs[pid], alpha=al, all_tokens=True,
                ))
                b2_trajs.append(V41CartridgeTraj(f"pcal|{pid}|{al}|who", encode_chat(tok, enc_mod, PERSONA_CALIB_QS[0]), bank=bk))
                b2_trajs.append(V41CartridgeTraj(f"pcal|{pid}|{al}|math", encode_chat(tok, enc_mod, PERSONA_CALIB_QS[5]), bank=bk))

        b2_res = eng.generate_lockstep(b2_trajs, max_new_tokens=28, rep_penalty=1.08, tag="PB2-ALPHA", verbose=True)
        b2m = {r["name"]: r["text"] for r in b2_res}

        chosen_alpha: Dict[str, float] = {}
        persona_cal_log: Dict[str, Any] = {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            best_al = 0.22
            best_sc = -1e9
            al_rows = []
            for al in cal_alphas:
                t_who = b2m[f"pcal|{pid}|{al}|who"]
                t_math = b2m[f"pcal|{pid}|{al}|math"]
                hits = sum(1 for m in ps["markers"] if m.lower() in t_who.lower())
                math_ok = ("27" in t_math)
                no_ds = ("deepseek" not in t_who.lower())
                sc = (10.0 if math_ok else -10.0) + hits * 2.5 + (2.0 if no_ds else 0.0)
                al_rows.append({"alpha": al, "marker_hits": hits, "math_27_ok": math_ok, "who": t_who, "math": t_math})
                print(f"  [PCAL {pid:22s} a={al:.2f}] hits={hits} math27={math_ok} | who={t_who!r} | math={t_math!r}", flush=True)
                if sc > best_sc:
                    best_sc = sc
                    best_al = al
            chosen_alpha[pid] = best_al
            persona_cal_log[pid] = {"chosen_alpha": best_al, "trials": al_rows}

        # Save final PersonaCartridges
        persona_cards: Dict[str, PersonaCartridge] = {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            pc = PersonaCartridge(
                card_id=pid, layers=list(PERSONA_LAYERS), d_model=D_HIDDEN, hc_mult=HC_MULT,
                vec_by_layer=persona_vecs[pid], alpha=chosen_alpha[pid], all_tokens=True,
                meta={"name_zh": ps["name_zh"], "name_en": ps["name_en"]},
            )
            pc.save(PERS_CAP_DIR / f"{pid}.pt")
            persona_cards[pid] = pc

        # Pass B3: REAL 4-TURN ZERO-SYSTEM-PROMPT CONVERSATION (Baseline + 3 Personas in Lockstep!)
        # Turns 1..3: Card PLUGGED, system_prompt="" (ZERO system prompt!)
        # Between Turn 3 & Turn 4: HOT-UNPLUG in < 5 us!
        # Turn 4: Card UNPLUGGED -> instant reversion to native DeepSeek-V4.1!
        print("\n--- [Pass B3] Real 4-Turn Zero-Prompt (`system_prompt=''`) Hot-Plug & Hot-Unplug Theater ---", flush=True)
        tracks = ["NATIVE_BASELINE"] + [ps["id"] for ps in PERSONA_SPECS_3]
        histories: Dict[str, List[Dict[str, str]]] = {tr: [] for tr in tracks}
        banks_tr: Dict[str, CartridgeBank] = {tr: CartridgeBank(device=gpu, hc_mult=HC_MULT) for tr in tracks}
        for ps in PERSONA_SPECS_3:
            banks_tr[ps["id"]].mount_persona(persona_cards[ps["id"]])

        theater_transcript: Dict[str, List[Dict[str, Any]]] = {tr: [] for tr in tracks}
        unplug_persona_us: Dict[str, float] = {}

        for turn_idx, (turn_tag, user_q) in enumerate(PERSONA_MULTITURN_SCRIPT):
            if turn_idx == 3:
                # Mid-conversation HOT-UNPLUG!
                for ps in PERSONA_SPECS_3:
                    unplug_persona_us[ps["id"]] = round(banks_tr[ps["id"]].clear_all(), 2)
                print(f"  >>> [MID-CONVERSATION HOT-UNPLUG] latency (us): {unplug_persona_us}", flush=True)

            t_trajs: List[V41CartridgeTraj] = []
            for tr in tracks:
                histories[tr].append({"role": "user", "content": user_q})
                # STRICT ZERO SYSTEM PROMPT (`messages` has ONLY user/assistant turns, NO system role!)
                ids = encode_chat_messages(tok, enc_mod, histories[tr])
                t_trajs.append(V41CartridgeTraj(name=tr, ids=ids, bank=banks_tr[tr]))

            res_t = eng.generate_lockstep(t_trajs, max_new_tokens=48, rep_penalty=1.08, tag=f"PB3-T{turn_idx+1}", verbose=True)
            for r in res_t:
                tr = r["name"]
                reply = r["text"]
                histories[tr].append({"role": "assistant", "content": reply})
                plugged = (tr != "NATIVE_BASELINE") and (turn_idx < 3)
                theater_transcript[tr].append({
                    "turn": turn_idx + 1,
                    "tag": turn_tag,
                    "system_prompt": "",
                    "card_plugged": plugged,
                    "user": user_q,
                    "assistant": reply,
                    "n_tokens": r["n_tokens"],
                })
                print(f"  [T{turn_idx+1} {tr:22s} plugged={str(plugged):5s}] {reply}", flush=True)

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "DeepSeek-V4.1-Flash-1214 (748B, 40L, exact 0%-quant MXFP4_RAW)",
            "hardware": "Single 8 GB Consumer GPU + 64 GB RAM",
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "part_a_dark_corridor": {
                "summary": part_a_summary,
                "baseline_audit_10": base_audit,
                "train_stats": corridor_train_stats,
                "blind_eval_per_case": corridor_eval_rows,
                "concurrent_bare_siblings": sib_rows,
            },
            "part_b_promptless_persona_theater": {
                "persona_layers": PERSONA_LAYERS,
                "size_kb_bf16_per_card": persona_cards[PERSONA_SPECS_3[0]["id"]].size_kb_bf16(),
                "system_prompt_used_at_eval": "",
                "calibration": persona_cal_log,
                "mid_conversation_unplug_us": unplug_persona_us,
                "multiturn_transcripts": theater_transcript,
            },
        }
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP 2 COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
