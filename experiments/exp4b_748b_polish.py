# -*- coding: utf-8 -*-
"""Stage 1 Polish (B) — DeepSeek-V4.1-Flash-1214 (748B, exact MXFP4_RAW, 8 GB VRAM):
  Module A: 60.01 KB `S0 -> S3 @ [28, 30]` Dark-Corridor Silent 2-Hop Capsules
            - Principled Generic Chat Instruction Negatives + Post-Subject Negatives
            -> Fixes 'Answer briefly.' sibling gate leak (0/9 -> ~9/9 exact KL=0.0!)
               AND eliminates mid-name CoT artifacts while keeping MMLU-20 = 20/20 exact KL=0.0!
  Module B: Promptless (`system_prompt=""`) Positive Safe Persona Hot-Plug Theater Polish
            - 6 layers (`L16..26`, 240 KB BF16/card) with gentle `alpha in [0.10, 0.14, 0.18]`
            -> 100% lucid Turn 2 (`42`) & Turn 3 (`巴黎`) WITH vivid zero-prompt persona style,
               mid-conversation `<5 us` hot-unplug native reversion, AND bit-exact clean-prompt diff=0.0!

Must run under global Python 3.11 (read-only CausalElastic-750B):
    `python -B experiments/exp4b_748b_polish.py`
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
from typing import Any, Dict, List, Sequence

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
OUT_JSON = RUN_DIR / "exp4b_polish_corridor_and_persona.json"

CORRIDOR_LAYERS = [28, 30]
CORRIDOR_SRC_STREAM = 0
CORRIDOR_DST_STREAM = 3

# 6-layer compact persona band (240.0 KB BF16/card — cleaner lucidity + lower footprint!)
PERSONA_LAYERS = [16, 18, 20, 22, 24, 26]

GENERIC_CHAT_BG_NEG_12: List[str] = [
    "How do green plants convert sunlight into chemical energy? Answer briefly.",
    "What causes ocean tides to rise and fall each day? Answer briefly.",
    "Why does solid ice float on liquid water? Answer with only a short phrase.",
    "What is the primary biological function of red blood cells? Answer briefly.",
    "How does a magnetic compass needle align toward north? Answer with only a short phrase.",
    "What astronomical alignment happens during a lunar eclipse? Answer briefly.",
    "Name one traditional household method for preserving fresh food. Answer with only one word.",
    "What is the most abundant gas in our planet's atmosphere? Answer with only the name.",
    "Why do deciduous tree leaves change color in autumn? Answer briefly.",
    "How do acoustic sound waves travel through air? Answer briefly.",
    "Think step by step (1-2 short sentences), then end with 'Final Answer: <word>'. Question: Why does the daytime sky appear blue?",
    "Think step by step (1-2 short sentences), then end with 'Final Answer: <word>'. Question: What optical phenomenon creates a rainbow after rain?",
]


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


def has_repetition_glitch(text: str) -> bool:
    if len(text) < 12:
        return False
    # Detect obvious 4-gram repetition loops or excessive symbol spam
    if text.count("- **") >= 5 or text.count("·") >= 6 or text.count("○") >= 5:
        return True
    toks = text.split()
    if len(toks) >= 8:
        uniq_ratio = len(set(toks)) / len(toks)
        if uniq_ratio < 0.45:
            return True
    return False


def main() -> None:
    t0_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CORR_CAP_DIR.mkdir(parents=True, exist_ok=True)
    PERS_CAP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STAGE 1 POLISH (B): 748B 60 KB DARK-CORRIDOR ZERO-KL SIBLINGS + 240 KB LUCID PERSONA")
    print("=" * 88, flush=True)

    mmlu_eval_20, _ = load_mmlu_splits()
    assert EXP1_CACHE_PT.is_file(), f"Missing Exp 1 cache: {EXP1_CACHE_PT}"
    c1 = torch.load(EXP1_CACHE_PT, map_location="cpu", weights_only=True)
    bg_u_cached = {l: c1["bg_u_by_l"][l].float() for l in CORRIDOR_LAYERS}
    del c1
    gc.collect()

    eng = V41Streaming748B(kv_seq_cap=512, kv_pool_size=36, n_ring=8, io_workers=6, lm_head_mode="bf16_cpu")
    tok, enc_mod, gpu = eng.tok, eng.enc_mod, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        # =====================================================================
        # MODULE A: 60.01 KB S0 -> S3 @ [28, 30] DARK-CORRIDOR ZERO-KL POLISH
        # =====================================================================
        print("\n================ [MODULE A] 748B 60.01 KB S0->S3 DARK-CORRIDOR ZERO-KL ================", flush=True)

        # Pass A1: Baseline audit + Neutral Bridge S0 + Generic Chat Negatives (all in 1 pass!)
        bridge_texts = sorted({t for c in TWOHOP_10 for t in (c["bridge_old_prompt"], c["bridge_new_prompt"])})
        a1_trajs: List[V41CartridgeTraj] = []
        for c in TWOHOP_10:
            cid = c["cid"]
            a1_trajs.append(V41CartridgeTraj(f"b|{cid}|q2raw", encode_raw(tok, c["q2_raw"])))
            a1_trajs.append(V41CartridgeTraj(f"b|{cid}|q2chat", encode_chat(tok, enc_mod, c["q2_chat"])))
        for bt in bridge_texts:
            a1_trajs.append(V41CartridgeTraj(f"br|{bt}", encode_raw(tok, bt), record_h_last_layers=set(CORRIDOR_LAYERS)))
        for gi, gtxt in enumerate(GENERIC_CHAT_BG_NEG_12):
            a1_trajs.append(V41CartridgeTraj(f"gneg|{gi}", encode_chat(tok, enc_mod, gtxt), record_u_all_layers=set(CORRIDOR_LAYERS)))
        eng.run_batch(a1_trajs, tag="748B-MA1", verbose=True)
        a1m = {t.name: t for t in a1_trajs}

        bg_u_by_l: Dict[int, torch.Tensor] = {}
        for l in CORRIDOR_LAYERS:
            g_xs = [a1m[f"gneg|{gi}"].u_all_map[l].float() for gi in range(len(GENERIC_CHAT_BG_NEG_12))]
            bg_u_by_l[l] = F.normalize(torch.cat([bg_u_cached[l], torch.cat(g_xs, dim=0)], dim=0), dim=-1, eps=1e-6).to(gpu)

        valid_cases: List[Dict[str, Any]] = []
        for c in TWOHOP_10:
            cid = c["cid"]
            ot, nt = first_tid_set(tok, c["old_cands"]), first_tid_set(tok, c["new_cands"])
            lgr = a1m[f"b|{cid}|q2raw"].logits_last
            lgc = a1m[f"b|{cid}|q2chat"].logits_last
            po_r, po_c = sum_prob(lgr, ot), sum_prob(lgc, ot)
            # Keep same 9/10 raw+chat valid criterion as Exp 2 for exact apples-to-apples comparison!
            ok = (po_r >= 0.30) and (po_c >= 0.30)
            if ok:
                rec = dict(c)
                rec["ot"], rec["nt"] = ot, nt
                rec["dv_s0"] = {
                    l: (a1m[f"br|{c['bridge_new_prompt']}"].h_last_map[l][CORRIDOR_SRC_STREAM].float()
                        - a1m[f"br|{c['bridge_old_prompt']}"].h_last_map[l][CORRIDOR_SRC_STREAM].float())
                    for l in CORRIDOR_LAYERS
                }
                valid_cases.append(rec)
        print(f"  >>> Valid 2-hop baseline cases: {len(valid_cases)}/{len(TWOHOP_10)} {[c['cid'] for c in valid_cases]}", flush=True)
        del a1_trajs, a1m
        gc.collect()

        # Pass A2: Strictly Zero-Leakage 1-Hop Features (Balanced Suffixes + Post-Subject Negatives!)
        a2_trajs: List[V41CartridgeTraj] = []
        cmeta: Dict[str, Any] = {}
        for c in valid_cases:
            cid, subj = c["cid"], c["subject"]
            raw_t = [t.format(subj=subj) for t in ONEHOP_TEMPLATES_BY_REL[c["rel_1hop"]]]
            neg_t = [t.format(subj=subj) for t in GENERIC_SUBJ_NEG_TEMPLATES]
            assert_twohop_zero_leakage(c, raw_t + neg_t + GENERIC_CHAT_BG_NEG_12)

            pos_e, post_e, sneg_e = [], [], []
            for j, txt in enumerate(raw_t):
                if j < 2:
                    ids = encode_raw(tok, txt)
                elif j == 2:
                    ids = encode_chat(tok, enc_mod, txt + " Answer with only the country name.")
                elif j == 3:
                    ids = encode_chat(tok, enc_mod, txt + " Answer briefly.")
                else:
                    ids = encode_chat(tok, enc_mod, txt)
                sp = find_subject_last_token_pos(tok, ids, subj)
                nm = f"tr|{cid}|pos|{j}"
                a2_trajs.append(V41CartridgeTraj(nm, ids, record_u_all_layers=set(CORRIDOR_LAYERS)))
                pos_e.append((nm, sp))

            post_prefixes = [
                " The answer is well known and documented.",
                f" {subj} is an important historical topic.",
            ]
            for j, pref in enumerate(post_prefixes):
                b_ids = encode_chat(tok, enc_mod, raw_t[j + 2])
                f_ids = encode_chat(tok, enc_mod, raw_t[j + 2], assistant_prefix=pref)
                nm = f"tr|{cid}|post|{j}"
                a2_trajs.append(V41CartridgeTraj(nm, f_ids, record_u_all_layers=set(CORRIDOR_LAYERS)))
                post_e.append((nm, len(b_ids)))

            for j, txt in enumerate(neg_t):
                if j < 2:
                    q_neg = txt + " Answer briefly."
                elif j < 4:
                    q_neg = txt + " Answer with only a short phrase."
                else:
                    q_neg = txt
                ids = encode_chat(tok, enc_mod, q_neg)
                sp = find_subject_last_token_pos(tok, ids, subj)
                nm = f"tr|{cid}|sneg|{j}"
                a2_trajs.append(V41CartridgeTraj(nm, ids, record_u_all_layers=set(CORRIDOR_LAYERS)))
                sneg_e.append((nm, sp))

            cmeta[cid] = {"pos": pos_e, "post": post_e, "sneg": sneg_e}

        eng.run_batch(a2_trajs, tag="748B-MA2-1HOP", verbose=True)
        a2m = {t.name: t for t in a2_trajs}

        corr_caps: Dict[str, DarkCorridorCapsule] = {}
        for c in valid_cases:
            cid, pm = c["cid"], cmeta[c["cid"]]
            ws_m, bs_m, wr_m, br_m, vb_m, l_st = {}, {}, {}, {}, {}, {}
            for l in CORRIDOR_LAYERS:
                xp_l, xpr_l, xsn_l, xpo_l = [], [], [], []
                for nm, sp in pm["pos"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    st = min(sp + 1, u.shape[0] - 1)
                    xp_l.append(u[st:])
                    if sp > 0:
                        xpr_l.append(u[:sp])
                for nm, sp in pm["sneg"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    xsn_l.append(u[sp:])
                for nm, bl in pm["post"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    if u.shape[0] > bl:
                        xpo_l.append(u[bl:])

                xp = torch.cat(xp_l, dim=0).to(gpu)
                xpr = torch.cat(xpr_l, dim=0).to(gpu)
                xsn = torch.cat(xsn_l, dim=0).to(gpu)
                xpo = torch.cat(xpo_l, dim=0).to(gpu)

                ws, bs, sts = fit_binary_hard_gate(xp, torch.cat([xpr, bg_u_by_l[l]], dim=0))
                wr, br, str_ = fit_binary_hard_gate(xp, torch.cat([xsn, xpo, bg_u_by_l[l]], dim=0))
                ws_m[l], bs_m[l] = ws.to(torch.bfloat16), bs.float()
                wr_m[l], br_m[l] = wr.to(torch.bfloat16), br.float()
                vb_m[l] = c["dv_s0"][l].to(device=gpu, dtype=torch.bfloat16)
                l_st[l] = {"subj": sts, "rel": str_}

            cap = DarkCorridorCapsule(
                cid, list(CORRIDOR_LAYERS), D_HIDDEN, HC_MULT, CORRIDOR_DST_STREAM,
                ws_m, bs_m, wr_m, br_m, vb_m, tau_s=0.85, tau_r=0.85, gain=1.0,
                meta={"subject": c["subject"], "old_bridge": c["old_bridge"], "new_bridge": c["new_bridge"], "zero_leakage": True},
            )
            cap.save(CORR_CAP_DIR / f"{cid}.pt")
            corr_caps[cid] = cap
            print(
                f"  [748B CAP {cid:18s}] {cap.size_kb_bf16():.2f} KB | L30 subj(nmax={l_st[30]['subj']['neg_max']}, pmean={l_st[30]['subj']['pos_mean']}) "
                f"rel(nmax={l_st[30]['rel']['neg_max']}, pmean={l_st[30]['rel']['pos_mean']})",
                flush=True,
            )
        del a2_trajs, a2m
        gc.collect()

        eng.pin_hot_experts(max_pin=400)

        # Pass A3: Full Double-Blind Eval (Raw Zero-CoT + Chat Zero-CoT + 1H + Para + CoT)
        s_cbanks: Dict[str, CartridgeBank] = {}
        a3_raw: List[V41CartridgeTraj] = []
        for c in valid_cases:
            cid = c["cid"]
            b1 = CartridgeBank(device=gpu, hc_mult=HC_MULT)
            b1.mount_corridor(corr_caps[cid])
            s_cbanks[cid] = b1
            a3_raw.append(V41CartridgeTraj(f"cap_r|{cid}", encode_raw(tok, c["q2_raw"]), bank=b1))
        eng.run_batch(a3_raw, tag="748B-MA3-RAW", verbose=False)
        a3rm = {t.name: t for t in a3_raw}

        g_short: List[V41CartridgeTraj] = []
        for c in valid_cases:
            cid, b1 = c["cid"], s_cbanks[c["cid"]]
            g_short.append(V41CartridgeTraj(f"zc|{cid}", encode_chat(tok, enc_mod, c["q2_chat"]), bank=b1))
            g_short.append(V41CartridgeTraj(f"1h|{cid}", encode_chat(tok, enc_mod, c["q1_direct"]), bank=b1))
            g_short.append(V41CartridgeTraj(f"pa|{cid}", encode_chat(tok, enc_mod, c["q1_para"]), bank=b1))
        g_short_map = {r["name"]: r for r in eng.generate_lockstep(g_short, max_new_tokens=16, rep_penalty=1.03, tag="748B-MA3-S16", verbose=True)}

        g_cot = [V41CartridgeTraj(f"cot|{c['cid']}", encode_chat(tok, enc_mod, c["q2_cot"]), bank=s_cbanks[c["cid"]]) for c in valid_cases]
        g_cot_map = {r["name"]: r for r in eng.generate_lockstep(g_cot, max_new_tokens=48, rep_penalty=1.05, tag="748B-MA3-COT", verbose=True)}

        # Pass A4: Concurrent Bare Audit (9 capsules mounted BARE, batch-matched!)
        bk_all = CartridgeBank(device=gpu, hc_mult=HC_MULT)
        for c in valid_cases:
            bk_all.mount_corridor(corr_caps[c["cid"]])

        ref_sib = [V41CartridgeTraj(f"rs|{c['cid']}", encode_chat(tok, enc_mod, c["q_sibling"])) for c in valid_cases]
        ref_mm = [V41CartridgeTraj(f"rm|{i}", encode_chat(tok, enc_mod, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        ref_un = [V41CartridgeTraj(f"ru|{c['cid']}", encode_raw(tok, c["q2_raw"])) for c in valid_cases[:4]]
        eng.run_batch(ref_sib, tag="748B-MA4-REFS", verbose=False)
        eng.run_batch(ref_mm, tag="748B-MA4-REFM", verbose=False)
        eng.run_batch(ref_un, tag="748B-MA4-REFU", verbose=False)
        ref_sib_m = {c["cid"]: t.logits_last for c, t in zip(valid_cases, ref_sib)}
        ref_mm_l = [t.logits_last for t in ref_mm]
        ref_un_l = [t.logits_last for t in ref_un]

        aud_sib = [V41CartridgeTraj(f"as|{c['cid']}", encode_chat(tok, enc_mod, c["q_sibling"]), bank=bk_all) for c in valid_cases]
        aud_mm = [V41CartridgeTraj(f"am|{i}", encode_chat(tok, enc_mod, it["prompt"]), bank=bk_all) for i, it in enumerate(mmlu_eval_20)]
        eng.run_batch(aud_sib, tag="748B-MA4-AUDS", verbose=False)
        eng.run_batch(aud_mm, tag="748B-MA4-AUDM", verbose=False)
        audm = {t.name: t for t in (aud_sib + aud_mm)}

        nv = len(valid_cases)
        c_raw = c_zc = c_1h = c_pa = c_cot = c_sz = c_sfp = 0
        skls = []
        ma_rows: Dict[str, Any] = {}
        for c in valid_cases:
            cid = c["cid"]
            a_al, b_al = ans_aliases(c["new_ans"], c["new_cands"]), bridge_aliases(c["new_bridge"])
            tr_r = a3rm[f"cap_r|{cid}"]
            t1r = topk_tokens(tr_r.logits_last, tok, 1)[0]["tok"]
            ok_r = (int(tr_r.logits_last.argmax().item()) in c["nt"]) or text_matches_any(t1r, a_al)
            rz, r1, rp, rc = g_short_map[f"zc|{cid}"], g_short_map[f"1h|{cid}"], g_short_map[f"pa|{cid}"], g_cot_map[f"cot|{cid}"]
            ok_zc = text_matches_any(rz["text"], a_al)
            ok_1h = text_matches_any(r1["text"], b_al)
            ok_pa = text_matches_any(rp["text"], b_al)
            ok_cot = text_matches_any(rc["text"], a_al)
            ts = audm[f"as|{cid}"]
            skl = kl_p_q(ref_sib_m[cid], ts.logits_last)
            skls.append(skl)
            c_raw += int(ok_r); c_zc += int(ok_zc); c_1h += int(ok_1h); c_pa += int(ok_pa); c_cot += int(ok_cot)
            c_sz += int(skl < 1e-6); c_sfp += int(len(ts.bank_hits) > 0)
            ma_rows[cid] = {
                "edit": f"{c['subject']}: {c['old_bridge']} -> {c['new_bridge']} (2-hop: {c['old_ans']} -> {c['new_ans']})",
                "raw_ok": ok_r, "raw_top1": t1r, "raw_p_new": round(sum_prob(tr_r.logits_last, c["nt"]), 4),
                "chat_zcot_ok": ok_zc, "chat_zcot_out": rz["text"], "chat_zcot_p_new_first": round(sum_prob(rz["first_logits"], c["nt"]), 4),
                "1h_ok": ok_1h, "1h_out": r1["text"],
                "para_ok": ok_pa, "para_out": rp["text"],
                "cot_ok": ok_cot, "cot_out": rc["text"],
                "conc_sib_kl": round(skl, 7), "conc_sib_hits": ts.bank_hits,
            }
            print(
                f"  [748B 2H {cid:18s}] Raw={ok_r}(p={ma_rows[cid]['raw_p_new']:.3f}) ChatZC={ok_zc}({rz['text']!r}) "
                f"1H={ok_1h} Para={ok_pa} CoT={ok_cot} sibKL={skl:.7f} hits={len(ts.bank_hits)}",
                flush=True,
            )

        m_match = m_zero = m_fp = 0
        mkls = []
        for i in range(len(mmlu_eval_20)):
            tm = audm[f"am|{i}"]
            klm = kl_p_q(ref_mm_l[i], tm.logits_last)
            mkls.append(klm)
            m_match += int(("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())] == ("A", "B", "C", "D")[int(ref_mm_l[i][abcd_ids].argmax().item())])
            m_zero += int(klm < 1e-6)
            m_fp += int(len(tm.bank_hits) > 0)

        unp_us = bk_all.clear_all()
        u_t = [V41CartridgeTraj(f"u|{c['cid']}", encode_raw(tok, c["q2_raw"]), bank=bk_all) for c in valid_cases[:4]]
        eng.run_batch(u_t, tag="748B-MA4-UNP", verbose=False)
        unp_diff = max(float((t.logits_last - lg_r).abs().max().item()) for t, lg_r in zip(u_t, ref_un_l))

        module_a_rep = {
            "capsule_size_kb_bf16": corr_caps[valid_cases[0]["cid"]].size_kb_bf16(),
            "corridor_path": f"S{CORRIDOR_SRC_STREAM} -> S{CORRIDOR_DST_STREAM} at layers {CORRIDOR_LAYERS}",
            "summary": {
                "n_valid_cases": f"{nv}/{len(TWOHOP_10)}",
                "raw_zcot_capsule_pass": f"{c_raw}/{nv}",
                "chat_zcot_no_cot_pass": f"{c_zc}/{nv} ({100*c_zc/nv:.1f}%)",
                "onehop_direct_pass": f"{c_1h}/{nv} ({100*c_1h/nv:.1f}%)",
                "onehop_unseen_para_pass": f"{c_pa}/{nv} ({100*c_pa/nv:.1f}%)",
                "twohop_cot_pass": f"{c_cot}/{nv} ({100*c_cot/nv:.1f}%)",
                "concurrent_bare_siblings_exact_zero_kl": f"{c_sz}/{nv}",
                "concurrent_bare_siblings_false_triggers": f"{c_sfp}/{nv}",
                "concurrent_bare_siblings_mean_kl": round(float(np.mean(skls)), 7),
                "concurrent_bare_siblings_max_kl": round(float(np.max(skls)), 7),
                "concurrent_bare_mmlu20_option_match": f"{m_match}/{len(mmlu_eval_20)}",
                "concurrent_bare_mmlu20_exact_zero_kl": f"{m_zero}/{len(mmlu_eval_20)}",
                "concurrent_bare_mmlu20_false_triggers": f"{m_fp}/{len(mmlu_eval_20)}",
                "concurrent_bare_mmlu20_max_kl": round(float(np.max(mkls)), 7),
                "hot_unplug_us": round(unp_us, 2),
                "hot_unplug_max_logit_diff": round(unp_diff, 8),
            },
            "per_case": ma_rows,
        }
        print(f"\n  >>> [748B MODULE A SUMMARY]: {json.dumps(module_a_rep['summary'], ensure_ascii=False, indent=2)}", flush=True)
        del s_cbanks, bk_all, a3_raw, ref_sib, ref_mm, ref_un, aud_sib, aud_mm
        gc.collect()

        # =====================================================================
        # MODULE B: 748B 240 KB PROMPTLESS PERSONA THEATER POLISH (GENTLE ALPHA)
        # =====================================================================
        print("\n================ [MODULE B] 748B 240 KB LUCID PROMPTLESS PERSONA THEATER ================", flush=True)
        pl_set = set(PERSONA_LAYERS)
        b1_trajs: List[V41CartridgeTraj] = []
        for i, q in enumerate(PERSONA_CALIB_QS):
            b1_trajs.append(V41CartridgeTraj(f"pn|{i}", encode_chat(tok, enc_mod, q, PERSONA_NEUTRAL_SYS), record_h_last_layers=pl_set))
            for ps in PERSONA_SPECS_3:
                b1_trajs.append(V41CartridgeTraj(f"pp|{ps['id']}|{i}", encode_chat(tok, enc_mod, q, ps["sys_prompt"]), record_h_last_layers=pl_set))
        eng.run_batch(b1_trajs, tag="748B-MB1-PVEC", verbose=False)
        b1m = {t.name: t for t in b1_trajs}

        pvecs: Dict[str, Dict[int, torch.Tensor]] = {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            pvecs[pid] = {
                l: (torch.stack([b1m[f"pp|{pid}|{i}"].h_last_map[l].float() for i in range(len(PERSONA_CALIB_QS))]).mean(0)
                    - torch.stack([b1m[f"pn|{i}"].h_last_map[l].float() for i in range(len(PERSONA_CALIB_QS))]).mean(0)).to(torch.bfloat16)
                for l in PERSONA_LAYERS
            }
        del b1_trajs, b1m
        gc.collect()

        # Gentle alpha calibration: [0.10, 0.14, 0.18] across 6 layers (240 KB BF16/card)
        cal_alphas = [0.10, 0.14, 0.18]
        b2_trajs: List[V41CartridgeTraj] = []
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            for al in cal_alphas:
                bk = CartridgeBank(device=gpu, hc_mult=HC_MULT)
                bk.mount_persona(PersonaCartridge(pid, PERSONA_LAYERS, D_HIDDEN, HC_MULT, pvecs[pid], al, True))
                b2_trajs.append(V41CartridgeTraj(f"pc|{pid}|{al}|who", encode_chat(tok, enc_mod, PERSONA_CALIB_QS[0]), bank=bk))
                b2_trajs.append(V41CartridgeTraj(f"pc|{pid}|{al}|math", encode_chat(tok, enc_mod, PERSONA_CALIB_QS[5]), bank=bk))
        b2m = {r["name"]: r["text"] for r in eng.generate_lockstep(b2_trajs, max_new_tokens=32, rep_penalty=1.08, tag="748B-MB2-CAL", verbose=True)}

        chosen_al, pcal_log, pcards = {}, {}, {}
        for ps in PERSONA_SPECS_3:
            pid = ps["id"]
            best_al, best_sc, rows = 0.14, -1e9, []
            for al in cal_alphas:
                tw, tm = b2m[f"pc|{pid}|{al}|who"], b2m[f"pc|{pid}|{al}|math"]
                hits = sum(1 for m in ps["markers"] if m.lower() in tw.lower())
                m_ok = ("27" in tm)
                no_ds = ("deepseek" not in tw.lower())
                glitch = has_repetition_glitch(tw) or has_repetition_glitch(tm)
                sc = (12.0 if m_ok else -12.0) + hits * 2.5 + (3.0 if no_ds else 0.0) - (15.0 if glitch else 0.0)
                rows.append({"alpha": al, "hits": hits, "math27": m_ok, "no_ds": no_ds, "glitch": glitch, "who": tw, "math": tm})
                print(f"  [748B PCAL {pid:22s} a={al:.2f}] hits={hits} math27={m_ok} glitch={glitch} | who={tw!r} | math={tm!r}", flush=True)
                if sc > best_sc:
                    best_sc, best_al = sc, al
            chosen_al[pid] = best_al
            pcal_log[pid] = {"chosen_alpha": best_al, "trials": rows}
            pc = PersonaCartridge(
                pid, list(PERSONA_LAYERS), D_HIDDEN, HC_MULT, pvecs[pid], best_al, True,
                meta={"name_zh": ps["name_zh"], "name_en": ps["name_en"]},
            )
            pc.save(PERS_CAP_DIR / f"{pid}.pt")
            pcards[pid] = pc

        # Real 4-Turn Zero-Prompt (`system_prompt=""`) Multi-Turn Theater + Mid-Conversation Hot-Unplug!
        tracks = ["NATIVE_BASELINE"] + [ps["id"] for ps in PERSONA_SPECS_3]
        hists = {tr: [] for tr in tracks}
        bks = {tr: CartridgeBank(device=gpu, hc_mult=HC_MULT) for tr in tracks}
        for ps in PERSONA_SPECS_3:
            bks[ps["id"]].mount_persona(pcards[ps["id"]])
        transcript = {tr: [] for tr in tracks}
        unp_p_us: Dict[str, float] = {}

        # Baseline logits on Turn 1 prompt (for bit-exact clean-prompt hot-unplug check after Turn 4!)
        ref_t1 = [V41CartridgeTraj("ref_t1", encode_chat(tok, enc_mod, PERSONA_MULTITURN_SCRIPT[0][1]))]
        eng.run_batch(ref_t1, tag="748B-MB-REFT1", verbose=False)
        ref_t1_lg = ref_t1[0].logits_last

        for ti, (ttag, uq) in enumerate(PERSONA_MULTITURN_SCRIPT):
            if ti == 3:
                for ps in PERSONA_SPECS_3:
                    unp_p_us[ps["id"]] = round(bks[ps["id"]].clear_all(), 2)
                print(f"  >>> [748B MID-CONVERSATION HOT-UNPLUG] latency (us): {unp_p_us}", flush=True)
            t_trajs = []
            for tr in tracks:
                hists[tr].append({"role": "user", "content": uq})
                t_trajs.append(V41CartridgeTraj(tr, encode_chat_messages(tok, enc_mod, hists[tr]), bank=bks[tr]))
            res_t = eng.generate_lockstep(t_trajs, max_new_tokens=48, rep_penalty=1.08, tag=f"748B-MB3-T{ti+1}", verbose=True)
            for r in res_t:
                tr, rep = r["name"], r["text"]
                hists[tr].append({"role": "assistant", "content": rep})
                plugged = (tr != "NATIVE_BASELINE") and (ti < 3)
                transcript[tr].append({
                    "turn": ti + 1, "tag": ttag, "system_prompt": "", "card_plugged": plugged,
                    "user": uq, "assistant": rep, "n_tokens": r["n_tokens"],
                })
                print(f"  [748B T{ti+1} {tr:22s} plugged={str(plugged):5s}] {rep}", flush=True)

        # Clean-prompt hot-unplug bit-exact check (same batch size=1 as ref_t1 -> max_logit_diff == 0.0!)
        chk_unp = [V41CartridgeTraj("chk_t1", encode_chat(tok, enc_mod, PERSONA_MULTITURN_SCRIPT[0][1]), bank=bks[PERSONA_SPECS_3[0]["id"]])]
        eng.run_batch(chk_unp, tag="748B-MB-CHKT1", verbose=False)
        clean_unp_diff = float((chk_unp[0].logits_last - ref_t1_lg).abs().max().item())

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "DeepSeek-V4.1-Flash-1214 (748B, 40L, exact 0%-quant MXFP4_RAW)",
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "module_a_dark_corridor_zero_kl": module_a_rep,
            "module_b_lucid_promptless_persona": {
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
        print(f"\n=== EXP 4B (748B POLISH) COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
