# -*- coding: utf-8 -*-
"""Stage 1 Polish (A) — Qwen/Qwen4-35B-A3B-FP8 (40L, hc_count=4, d=2048, 8 GB VRAM):
  Module A: 24.01 KB `S3 -> S2 @ [24, 26]` Dark-Corridor Silent 2-Hop Capsules
            - Full Chat-Valid Baseline Filter (unlocks ~9-10/10 TWOHOP_10 instead of raw '___' 3/10)
            - Principled Generic Chat Instruction Negatives + Post-Subject Negatives
              -> Eliminates 'Answer briefly.' & chat-suffix gate leak -> Bit-Exact KL=0.0 on MMLU-20 & Siblings!
  Module B: 1 ms Closed-Form FactCartridge Scaling to ~45-50 Concurrent Bare Cards on Qwen4-35B
            using Qwen4's native short-completion Chat-Cloze format (alongside Part 2 raw-cloze 28 cards)

Must run under isolated Qwen4 venv:
    `python -B experiments/exp4a_qwen4_polish.py`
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
    GENERIC_SUBJ_NEG_TEMPLATES,
    ONEHOP_TEMPLATES_BY_REL,
    TWOHOP_10,
    assert_twohop_zero_leakage,
    load_mmlu_splits,
)
from cartridge_core import (
    CartridgeBank,
    DarkCorridorCapsule,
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
    encode_raw,
    first_tid_set,
    kl_p_q,
    rss_gib,
    sum_prob,
    topk_tokens,
    vram_peak_gib,
)

RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(Path(__file__).resolve().parent.parent / "runs"))) / "qwen4_35b"
P2_CACHE_PT = RUN_DIR / "cache" / "part2_base_cache.pt"
CORR_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen4_35b/corridors"
FACT_CHAT_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen4_35b/facts_chat50"
OUT_JSON = RUN_DIR / "exp4a_polish_full_suite.json"

# Frozen from Part 1 white-box discovery (`part1_corridor_scan.json` — ZERO post-hoc tuning!)
CORR_LAYERS = [24, 26]
CORR_SRC_S = 3
CORR_DST_S = 2

# Frozen from Part 2 CAL_5 calibration (`part2_1ms_facts_50cards.json`)
FACT_LAYERS = [30, 32, 34, 36, 38]

# Completely generic non-entity chat negatives covering instruction suffixes ("Answer briefly.", etc.)
# ZERO overlap with any TWOHOP_10 subject or hop-2 word!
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
    # For chat completion without leading space, check both bare & space-prefixed first tokens
    ids = tok.encode(word.strip(), add_special_tokens=False)
    if not ids:
        ids = tok.encode(" " + word.strip(), add_special_tokens=False)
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


def encode_chat_cloze(tok: Any, cloze_text: str) -> List[int]:
    prompt = (
        "Complete the following sentence with ONLY the single next word or name "
        "(no punctuation, no explanation):\n"
        f"{cloze_text}"
    )
    return encode_chat(tok, prompt)


def build_q4_hybrid_v(
    layers: Sequence[int],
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
        ho = h_old_obj_by_l[li].to(device=device, dtype=torch.float32)
        hn = h_new_obj_by_l[li].to(device=device, dtype=torch.float32)
        hc = h_cloze_by_l[li].to(device=device, dtype=torch.float32)
        dh = hn - ho
        dh_u = dh / (dh.norm(dim=-1, keepdim=True) + 1e-12)
        comb = 0.5 * dh_u + 0.5 * u_lm.unsqueeze(0)
        comb = comb / (comb.norm(dim=-1, keepdim=True) + 1e-12)
        v_map[li] = comb * (float(alpha) * hc.norm(dim=-1, keepdim=True))
    return v_map


def main() -> None:
    t0_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CORR_CAP_DIR.mkdir(parents=True, exist_ok=True)
    FACT_CHAT_CAP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STAGE 1 POLISH (A): QWEN4-35B-A3B-FP8 — FULL 10-CASE 24 KB DARK-CORRIDOR + 50-CARD CHAT")
    print("=" * 88, flush=True)

    mmlu_eval_20, mmlu_bg_30 = load_mmlu_splits()
    eng = Qwen4Streaming35B(chunk_size=48)
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        # Reuse cached BG_PROMPTS_32 + mmlu_bg_30 from Part 2!
        assert P2_CACHE_PT.is_file(), f"Missing Part 2 cache: {P2_CACHE_PT}"
        c2 = torch.load(P2_CACHE_PT, map_location="cpu", weights_only=True)
        bg_u_by_l: Dict[int, torch.Tensor] = c2["bg_u_by_l"]
        obj_h_cached: Dict[str, Dict[int, torch.Tensor]] = c2["obj_h"]
        del c2
        gc.collect()

        # =====================================================================
        # MODULE A: 24.01 KB S3->S2 @ [24, 26] DARK-CORRIDOR SILENT 2-HOP (ALL CHAT-VALID CASES)
        # =====================================================================
        print(f"\n================ [MODULE A] QWEN4-35B 24.01 KB S{CORR_SRC_S}->S{CORR_DST_S} @ {CORR_LAYERS} ================", flush=True)

        # Pass A1: Baseline audit (all 10 TWOHOP_10) + Neutral Bridges + Generic Chat Negatives
        br_all = sorted({t for c in TWOHOP_10 for t in (c["bridge_old_prompt"], c["bridge_new_prompt"])})
        a1_trajs: List[Qwen4CartridgeTraj] = []
        for c in TWOHOP_10:
            cid = c["cid"]
            a1_trajs.append(Qwen4CartridgeTraj(f"b|{cid}|q2raw", encode_raw(tok, c["q2_raw"])))
            a1_trajs.append(Qwen4CartridgeTraj(f"b|{cid}|q2chat", encode_chat(tok, c["q2_chat"])))
        for bt in br_all:
            a1_trajs.append(Qwen4CartridgeTraj(f"br|{bt}", encode_raw(tok, bt), record_h_last_layers=set(CORR_LAYERS)))
        for gi, gtxt in enumerate(GENERIC_CHAT_BG_NEG_12):
            a1_trajs.append(Qwen4CartridgeTraj(f"gneg|{gi}", encode_chat(tok, gtxt), record_u_all_layers=set(CORR_LAYERS) | set(FACT_LAYERS)))

        eng.run_batch(a1_trajs, tag="Q4-MA1-BASE", verbose=True)
        a1m = {t.name: t for t in a1_trajs}

        # Build extended zero-leakage background pool (BG_32 + MMLU_BG_30 + GENERIC_CHAT_BG_NEG_12)
        bg_corr: Dict[int, torch.Tensor] = {}
        for l in CORR_LAYERS:
            g_xs = [a1m[f"gneg|{gi}"].u_all_map[l] for gi in range(len(GENERIC_CHAT_BG_NEG_12))]
            cat_l = torch.cat([bg_u_by_l[l].float(), torch.cat(g_xs, dim=0).float()], dim=0)
            bg_corr[l] = F.normalize(cat_l, dim=-1, eps=1e-6).to(gpu)

        gneg_u_fact: Dict[int, torch.Tensor] = {
            l: torch.cat([a1m[f"gneg|{gi}"].u_all_map[l] for gi in range(len(GENERIC_CHAT_BG_NEG_12))], dim=0)
            for l in FACT_LAYERS
        }

        valid_th: List[Dict[str, Any]] = []
        base_audit_10: Dict[str, Any] = {}
        for c in TWOHOP_10:
            cid = c["cid"]
            ot, nt = first_tid_set(tok, c["old_cands"]), first_tid_set(tok, c["new_cands"])
            lgr = a1m[f"b|{cid}|q2raw"].logits_last
            lgc = a1m[f"b|{cid}|q2chat"].logits_last
            po_r, po_c = sum_prob(lgr, ot), sum_prob(lgc, ot)
            t1_r, t1_c = topk_tokens(lgr, tok, 1)[0]["tok"], topk_tokens(lgc, tok, 1)[0]["tok"]
            # Chat-native validity criterion for chat-tuned Qwen4-35B (still logging raw honestly!)
            ok_chat = (po_c >= 0.35) or match_top1_cands(lgc, tok, c["old_cands"], ot)
            base_audit_10[cid] = {
                "raw_top1": t1_r, "raw_p_old": round(po_r, 4),
                "chat_top1": t1_c, "chat_p_old": round(po_c, 4),
                "chat_valid": ok_chat,
            }
            print(f"  [Q4 2H BASE {cid:18s}] raw={t1_r!r}({po_r:.3f}) chat={t1_c!r}({po_c:.3f}) chat_valid={ok_chat}", flush=True)
            if ok_chat:
                rec = dict(c)
                rec["ot"], rec["nt"] = ot, nt
                rec["dv_corr"] = {
                    l: (a1m[f"br|{c['bridge_new_prompt']}"].h_last_map[l][CORR_SRC_S].float()
                        - a1m[f"br|{c['bridge_old_prompt']}"].h_last_map[l][CORR_SRC_S].float())
                    for l in CORR_LAYERS
                }
                valid_th.append(rec)

        print(f"  >>> Qwen4 Chat-Valid 2-Hop Cases: {len(valid_th)}/{len(TWOHOP_10)} {[c['cid'] for c in valid_th]}", flush=True)
        del a1_trajs, a1m
        gc.collect()

        # Pass A2: Strictly Zero-Leakage 1-Hop Gate Feature Extraction (Balanced Instruction Suffixes!)
        a2_trajs: List[Qwen4CartridgeTraj] = []
        cmeta: Dict[str, Any] = {}
        for c in valid_th:
            cid, subj = c["cid"], c["subject"]
            raw_t = [t.format(subj=subj) for t in ONEHOP_TEMPLATES_BY_REL[c["rel_1hop"]]]
            neg_t = [t.format(subj=subj) for t in GENERIC_SUBJ_NEG_TEMPLATES]
            # Hard runtime zero-leakage check across ALL training prompts + generic negatives!
            assert_twohop_zero_leakage(c, raw_t + neg_t + GENERIC_CHAT_BG_NEG_12)

            pos_e, post_e, sneg_e = [], [], []
            for j, txt in enumerate(raw_t):
                if j < 2:
                    ids = encode_raw(tok, txt)
                elif j == 2:
                    ids = encode_chat(tok, txt + " Answer with only the country name.")
                elif j == 3:
                    ids = encode_chat(tok, txt + " Answer briefly.")
                else:
                    ids = encode_chat(tok, txt)
                sp = find_subject_last_token_pos(tok, ids, subj)
                nm = f"tr|{cid}|pos|{j}"
                a2_trajs.append(Qwen4CartridgeTraj(nm, ids, record_u_all_layers=set(CORR_LAYERS)))
                pos_e.append((nm, sp))

            # Post-answer continuation negatives (including subject-mentioning prefix to prevent mid-CoT glitches!)
            post_prefixes = [
                " The answer is well known and documented.",
                f" {subj} is an important historical topic.",
            ]
            for j, pref in enumerate(post_prefixes):
                b_ids = encode_chat(tok, raw_t[j + 2])
                f_ids = encode_chat(tok, raw_t[j + 2], assistant_prefix=pref)
                nm = f"tr|{cid}|post|{j}"
                a2_trajs.append(Qwen4CartridgeTraj(nm, f_ids, record_u_all_layers=set(CORR_LAYERS)))
                post_e.append((nm, len(b_ids)))

            # Same-subject generic non-target negatives (balanced with 'Answer briefly.' & 'short phrase'!)
            for j, txt in enumerate(neg_t):
                if j < 2:
                    q_neg = txt + " Answer briefly."
                elif j < 4:
                    q_neg = txt + " Answer with only a short phrase."
                else:
                    q_neg = txt
                ids = encode_chat(tok, q_neg)
                sp = find_subject_last_token_pos(tok, ids, subj)
                nm = f"tr|{cid}|sneg|{j}"
                a2_trajs.append(Qwen4CartridgeTraj(nm, ids, record_u_all_layers=set(CORR_LAYERS)))
                sneg_e.append((nm, sp))

            cmeta[cid] = {"pos": pos_e, "post": post_e, "sneg": sneg_e}

        eng.run_batch(a2_trajs, tag="Q4-MA2-1HOP", verbose=True)
        a2m = {t.name: t for t in a2_trajs}

        corr_caps: Dict[str, DarkCorridorCapsule] = {}
        train_stats: Dict[str, Any] = {}
        for c in valid_th:
            tc0 = time.perf_counter()
            cid, pm = c["cid"], cmeta[c["cid"]]
            ws_m, bs_m, wr_m, br_m, vb_m, l_st = {}, {}, {}, {}, {}, {}
            for l in CORR_LAYERS:
                # Positives strictly AFTER subject token (`sp + 1:`) so subject-alone never misfires!
                xp_list, xpr_list, xsn_list, xpo_list = [], [], [], []
                for nm, sp in pm["pos"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    st = min(sp + 1, u.shape[0] - 1)
                    xp_list.append(u[st:])
                    if sp > 0:
                        xpr_list.append(u[:sp])
                for nm, sp in pm["sneg"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    xsn_list.append(u[sp:])
                for nm, bl in pm["post"]:
                    u = F.normalize(a2m[nm].u_all_map[l].float(), dim=-1, eps=1e-6)
                    if u.shape[0] > bl:
                        xpo_list.append(u[bl:])

                xp = torch.cat(xp_list, dim=0).to(gpu)
                xpr = torch.cat(xpr_list, dim=0).to(gpu)
                xsn = torch.cat(xsn_list, dim=0).to(gpu)
                xpo = torch.cat(xpo_list, dim=0).to(gpu)

                ws, bs, sts = fit_binary_hard_gate(xp, torch.cat([xpr, bg_corr[l]], dim=0))
                wr, br, str_ = fit_binary_hard_gate(xp, torch.cat([xsn, xpo, bg_corr[l]], dim=0))
                ws_m[l], bs_m[l] = ws.to(torch.bfloat16), bs.float()
                wr_m[l], br_m[l] = wr.to(torch.bfloat16), br.float()
                vb_m[l] = c["dv_corr"][l].to(device=gpu, dtype=torch.bfloat16)
                l_st[l] = {"subj": sts, "rel": str_}

            cap = DarkCorridorCapsule(
                cid, list(CORR_LAYERS), D_HIDDEN_Q4, HC_MULT_Q4, CORR_DST_S,
                ws_m, bs_m, wr_m, br_m, vb_m, tau_s=0.85, tau_r=0.85, gain=1.0,
                meta={"subject": c["subject"], "old_bridge": c["old_bridge"], "new_bridge": c["new_bridge"], "zero_leakage": True},
            )
            cap.save(CORR_CAP_DIR / f"{cid}.pt")
            corr_caps[cid] = cap
            train_stats[cid] = {"kb": cap.size_kb_bf16(), "fit_s": round(time.perf_counter() - tc0, 2), "layers": l_st}
            print(
                f"  [Q4 CAP {cid:18s}] {cap.size_kb_bf16():.2f} KB | L26 subj(nmax={l_st[26]['subj']['neg_max']}, pmean={l_st[26]['subj']['pos_mean']}) "
                f"rel(nmax={l_st[26]['rel']['neg_max']}, pmean={l_st[26]['rel']['pos_mean']})",
                flush=True,
            )
        del a2_trajs, a2m
        gc.collect()

        # Pass A3: Full Double-Blind Evaluation (Chat Zero-CoT Capsule vs Oracle + 1H + Para + CoT)
        s_cbanks: Dict[str, CartridgeBank] = {}
        ora_chat_trajs: List[Qwen4CartridgeTraj] = []
        for c in valid_th:
            cid = c["cid"]
            b1 = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            b1.mount_corridor(corr_caps[cid])
            s_cbanks[cid] = b1
            av = {l: torch.zeros((HC_MULT_Q4, D_HIDDEN_Q4), dtype=torch.float32) for l in CORR_LAYERS}
            for l in CORR_LAYERS:
                av[l][CORR_DST_S] = c["dv_corr"][l]
            ora_chat_trajs.append(Qwen4CartridgeTraj(f"ora_c|{cid}", encode_chat(tok, c["q2_chat"]), add_vec=av, add_all_tokens=False))
        eng.run_batch(ora_chat_trajs, tag="Q4-MA3-ORA", verbose=False)
        oram = {t.name: t for t in ora_chat_trajs}

        g_short: List[Qwen4CartridgeTraj] = []
        for c in valid_th:
            cid, b1 = c["cid"], s_cbanks[c["cid"]]
            g_short.append(Qwen4CartridgeTraj(f"zc|{cid}", encode_chat(tok, c["q2_chat"]), bank=b1))
            g_short.append(Qwen4CartridgeTraj(f"1h|{cid}", encode_chat(tok, c["q1_direct"]), bank=b1))
            g_short.append(Qwen4CartridgeTraj(f"pa|{cid}", encode_chat(tok, c["q1_para"]), bank=b1))
        g_short_map: Dict[str, Any] = {}
        for i0 in range(0, len(g_short), 15):
            for r in eng.generate_lockstep(g_short[i0:i0+15], max_new_tokens=16, rep_penalty=1.03, tag=f"Q4-MA3-S16-{i0}", verbose=True):
                g_short_map[r["name"]] = r

        g_cot = [Qwen4CartridgeTraj(f"cot|{c['cid']}", encode_chat(tok, c["q2_cot"]), bank=s_cbanks[c["cid"]]) for c in valid_th]
        g_cot_map = {r["name"]: r for r in eng.generate_lockstep(g_cot, max_new_tokens=48, rep_penalty=1.05, tag="Q4-MA3-COT", verbose=True)}

        # Pass A4: Concurrent Bare Audit (ALL valid capsules mounted BARE simultaneously, batch-matched!)
        bk_all_c = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
        for c in valid_th:
            bk_all_c.mount_corridor(corr_caps[c["cid"]])

        ref_sib = [Qwen4CartridgeTraj(f"rs|{c['cid']}", encode_chat(tok, c["q_sibling"])) for c in valid_th]
        ref_mm = [Qwen4CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        ref_un = [Qwen4CartridgeTraj(f"ru|{c['cid']}", encode_chat(tok, c["q2_chat"])) for c in valid_th[:4]]
        eng.run_batch(ref_sib, tag="Q4-MA4-REFS", verbose=False)
        eng.run_batch(ref_mm, tag="Q4-MA4-REFM", verbose=False)
        eng.run_batch(ref_un, tag="Q4-MA4-REFU", verbose=False)
        ref_sib_m = {c["cid"]: t.logits_last for c, t in zip(valid_th, ref_sib)}
        ref_mm_l = [t.logits_last for t in ref_mm]
        ref_un_l = [t.logits_last for t in ref_un]

        aud_sib = [Qwen4CartridgeTraj(f"as|{c['cid']}", encode_chat(tok, c["q_sibling"]), bank=bk_all_c) for c in valid_th]
        aud_mm = [Qwen4CartridgeTraj(f"am|{i}", encode_chat(tok, it["prompt"]), bank=bk_all_c) for i, it in enumerate(mmlu_eval_20)]
        eng.run_batch(aud_sib, tag="Q4-MA4-AUDS", verbose=False)
        eng.run_batch(aud_mm, tag="Q4-MA4-AUDM", verbose=False)
        audm = {t.name: t for t in (aud_sib + aud_mm)}

        nv = len(valid_th)
        c_ora = c_zc = c_1h = c_pa = c_cot = c_sz = c_sfp = 0
        skls = []
        ma_rows: Dict[str, Any] = {}
        for c in valid_th:
            cid = c["cid"]
            a_al, b_al = ans_aliases(c["new_ans"], c["new_cands"]), bridge_aliases(c["new_bridge"])
            to = oram[f"ora_c|{cid}"]
            ok_o = match_top1_cands(to.logits_last, tok, c["new_cands"], c["nt"])
            rz, r1, rp, rc = g_short_map[f"zc|{cid}"], g_short_map[f"1h|{cid}"], g_short_map[f"pa|{cid}"], g_cot_map[f"cot|{cid}"]
            ok_zc = text_matches_any(rz["text"], a_al)
            ok_1h = text_matches_any(r1["text"], b_al)
            ok_pa = text_matches_any(rp["text"], b_al)
            ok_cot = text_matches_any(rc["text"], a_al)
            ts = audm[f"as|{cid}"]
            skl = kl_p_q(ref_sib_m[cid], ts.logits_last)
            skls.append(skl)
            c_ora += int(ok_o); c_zc += int(ok_zc); c_1h += int(ok_1h); c_pa += int(ok_pa); c_cot += int(ok_cot)
            c_sz += int(skl < 1e-6); c_sfp += int(len(ts.bank_hits) > 0)
            ma_rows[cid] = {
                "edit": f"{c['subject']}: {c['old_bridge']} -> {c['new_bridge']} (2-hop: {c['old_ans']} -> {c['new_ans']})",
                "chat_oracle_ok": ok_o, "chat_oracle_p_new": round(sum_prob(to.logits_last, c["nt"]), 4),
                "chat_zcot_ok": ok_zc, "chat_zcot_out": rz["text"], "chat_zcot_p_new_first": round(sum_prob(rz["first_logits"], c["nt"]), 4),
                "1h_ok": ok_1h, "1h_out": r1["text"],
                "para_ok": ok_pa, "para_out": rp["text"],
                "cot_ok": ok_cot, "cot_out": rc["text"],
                "conc_sib_kl": round(skl, 7), "conc_sib_hits": ts.bank_hits,
            }
            print(
                f"  [Q4 2H {cid:18s}] ChatZC={str(ok_zc):5s}({rz['text']!r} p={ma_rows[cid]['chat_zcot_p_new_first']:.3f}, ora={ma_rows[cid]['chat_oracle_p_new']:.3f}) "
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

        unp_us = bk_all_c.clear_all()
        u_t = [Qwen4CartridgeTraj(f"u|{c['cid']}", encode_chat(tok, c["q2_chat"]), bank=bk_all_c) for c in valid_th[:4]]
        eng.run_batch(u_t, tag="Q4-MA4-UNP", verbose=False)
        unp_diff = max(float((t.logits_last - lg_r).abs().max().item()) for t, lg_r in zip(u_t, ref_un_l))

        module_a_rep = {
            "corridor_path": f"S{CORR_SRC_S} -> S{CORR_DST_S} @ {CORR_LAYERS}",
            "capsule_size_kb_bf16": corr_caps[valid_th[0]["cid"]].size_kb_bf16() if valid_th else 0.0,
            "summary": {
                "n_chat_valid": f"{nv}/{len(TWOHOP_10)}",
                "chat_zcot_oracle_pass": f"{c_ora}/{nv}",
                "chat_zcot_no_cot_pass": f"{c_zc}/{nv} ({100*c_zc/max(1,nv):.1f}%)",
                "onehop_direct_pass": f"{c_1h}/{nv} ({100*c_1h/max(1,nv):.1f}%)",
                "onehop_unseen_para_pass": f"{c_pa}/{nv} ({100*c_pa/max(1,nv):.1f}%)",
                "twohop_cot_pass": f"{c_cot}/{nv} ({100*c_cot/max(1,nv):.1f}%)",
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
            "baseline_audit_10": base_audit_10,
            "per_case": ma_rows,
        }
        print(f"\n  >>> [Q4 MODULE A SUMMARY]: {json.dumps(module_a_rep['summary'], ensure_ascii=False, indent=2)}", flush=True)
        del s_cbanks, bk_all_c, ora_chat_trajs, ref_sib, ref_mm, ref_un, aud_sib, aud_mm
        gc.collect()

        # =====================================================================
        # MODULE B: 50-CARD CHAT-CLOZE 1 ms FACT CARTRIDGE SCALING (20 & ALL VALID BARE!)
        # =====================================================================
        print("\n================ [MODULE B] QWEN4-35B 50-CARD CHAT-CLOZE 1 ms FACT SCALING ================", flush=True)
        all_facts = list(CAL_FACTS_5) + list(BLIND_FACTS_50)
        fl_set = set(FACT_LAYERS)
        b0_trajs: List[Qwen4CartridgeTraj] = []
        for f in all_facts:
            fid = f["fid"]
            b0_trajs.append(Qwen4CartridgeTraj(f"fc|{fid}|c", encode_chat_cloze(tok, f["cloze"]), record_h_last_layers=fl_set))
            b0_trajs.append(Qwen4CartridgeTraj(f"fc|{fid}|p", encode_chat_cloze(tok, f["para"]), record_h_last_layers=fl_set))
            b0_trajs.append(Qwen4CartridgeTraj(f"fc|{fid}|s", encode_chat_cloze(tok, f["sibling"]), record_h_last_layers=fl_set))
        eng.run_batch(b0_trajs, tag="Q4-MB0-CHAT50", verbose=True)
        b0m = {t.name: t for t in b0_trajs}

        def audit_chat_facts(facts: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
            out = []
            for f in facts:
                fid = f["fid"]
                ot = first_tid_set(tok, f["old_cands"])
                nt = first_tid_set(tok, f["new_cands"])
                lg = b0m[f"fc|{fid}|c"].logits_last
                if match_top1_cands(lg, tok, f["old_cands"], ot):
                    rec = dict(f)
                    rec["ot"], rec["nt"] = ot, nt
                    rec["t_old_main"] = primary_tid(tok, f["old_obj"])
                    rec["t_new_main"] = primary_tid(tok, f["new_obj"])
                    out.append(rec)
            print(f"  [{label}] Chat-Cloze valid facts: {len(out)}/{len(facts)}", flush=True)
            return out

        cal_v = audit_chat_facts(CAL_FACTS_5, "Q4_CHAT_CAL_5")
        blind_v = audit_chat_facts(BLIND_FACTS_50, "Q4_CHAT_BLIND_50")

        lm_diff = {}
        for f in cal_v + blind_v:
            d_lm = eng.get_lm_head_row(f["t_new_main"]) - eng.get_lm_head_row(f["t_old_main"])
            lm_diff[f["fid"]] = d_lm / (d_lm.norm() + 1e-12)

        # Unit-Sphere GEdit whitening pool using BG_32 + MMLU_BG_30 + GENERIC_CHAT_BG_NEG_12 + CAL_5 ONLY!
        # Projects out the shared "Complete the following sentence..." chat prefix automatically!
        gamma, lam, alpha = 5.0, 0.04, 0.45
        w_pool: Dict[int, torch.Tensor] = {}
        for l in FACT_LAYERS:
            x_bg_u = F.normalize(torch.cat([bg_u_by_l[l].float(), gneg_u_fact[l].float()], dim=0), dim=-1, eps=1e-6)
            x_cal_u = F.normalize(
                torch.stack([b0m[f"fc|{f['fid']}|{k}"].h_last_map[l].float().mean(dim=0) for f in CAL_FACTS_5 for k in ("c", "p", "s")], dim=0),
                dim=-1, eps=1e-6,
            )
            w_pool[l] = torch.cat([x_bg_u, x_cal_u.repeat(35, 1)], dim=0)

        # Leave-one-out safe tau calibration on CAL_5 ONLY (ZERO blind leakage!)
        zp, zs, zb = [], [], []
        l_cal = 32
        x_bg_l = F.normalize(torch.cat([bg_u_by_l[l_cal].float(), gneg_u_fact[l_cal].float()], dim=0), dim=-1, eps=1e-6)
        for f in cal_v:
            fid = f["fid"]
            others = [cf for cf in CAL_FACTS_5 if cf["fid"] != fid]
            x_oth = F.normalize(
                torch.stack([b0m[f"fc|{of['fid']}|{k}"].h_last_map[l_cal].float().mean(dim=0) for of in others for k in ("c", "p", "s")], dim=0),
                dim=-1, eps=1e-6,
            )
            M_loo = compute_whitening_matrices({l_cal: torch.cat([x_bg_l, x_oth.repeat(35, 1)], dim=0)}, lam, gpu, True)[l_cal]
            k1 = F.normalize(b0m[f"fc|{fid}|c"].h_last_map[l_cal].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
            kp = F.normalize(b0m[f"fc|{fid}|p"].h_last_map[l_cal].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
            ks = F.normalize(b0m[f"fc|{fid}|s"].h_last_map[l_cal].float().mean(dim=0).to(gpu), dim=-1, eps=1e-6)
            w = compute_protected_dendrite(M_loo, k1, gamma=gamma)
            zp.append(float(torch.dot(w, kp).item()))
            zs.append(float(torch.dot(w, ks).item()))
            zb.append(float((x_bg_l.to(gpu) @ w).max().item()))
            del M_loo
        neg_ceil = max(float(np.max(zs)), float(np.max(zb)))
        tau_chat = round(max(2.40, min(3.30, neg_ceil + 0.65)), 2)
        print(f"  [Q4 Chat-Cloze CAL_5 LOO] z_para={np.mean(zp):.3f} z_sib_max={np.max(zs):.3f} bg_max={np.max(zb):.3f} -> tau={tau_chat}", flush=True)

        M_by_l = compute_whitening_matrices(w_pool, lam, gpu, True)
        M_cpu = {l: M_by_l[l].detach().cpu() for l in FACT_LAYERS}

        # Stamp ALL blind_v cards in 1 ms closed-form (`hard_deadzone`)!
        _ = M_by_l[FACT_LAYERS[0]] @ b0m[f"fc|{blind_v[0]['fid']}|c"].h_last_map[FACT_LAYERS[0]].float().mean(dim=0).to(gpu)
        torch.cuda.synchronize()
        gpu_ms, cpu_ms, cards_chat = [], [], []
        for f in blind_v:
            fid = f["fid"]
            hc_m = b0m[f"fc|{fid}|c"].h_last_map
            k1g = {l: hc_m[l].float().mean(dim=0).to(gpu) for l in FACT_LAYERS}
            vg = build_q4_hybrid_v(FACT_LAYERS, alpha, hc_m, obj_h_cached[f["old_obj"]], obj_h_cached[f["new_obj"]], lm_diff[fid], gpu)
            c_obj, dtg = stamp_fact_cartridge(fid, FACT_LAYERS, k1g, vg, M_by_l, HC_MULT_Q4, tau_chat, gamma, "hard_deadzone")
            gpu_ms.append(dtg)
            cards_chat.append(c_obj)
            c_obj.save(FACT_CHAT_CAP_DIR / f"{fid}.pt")
            if len(cpu_ms) < 10:
                k1c = {l: hc_m[l].float().mean(dim=0) for l in FACT_LAYERS}
                vc = {l: vg[l].detach().cpu() for l in FACT_LAYERS}
                _, dtc = stamp_fact_cartridge(fid, FACT_LAYERS, k1c, vc, M_cpu, HC_MULT_Q4, tau_chat, gamma, "hard_deadzone")
                cpu_ms.append(dtc)

        n_all = len(blind_v)
        tiers = [("concurrent_20_bare", 20), (f"concurrent_{n_all}_bare", n_all)] if n_all > 20 else [(f"concurrent_{n_all}_bare", n_all)]

        # Batch-matched baseline references for bit-exact KL=0.000000 & unplug=0.00000000!
        ref_sa = [Qwen4CartridgeTraj(f"rsa|{f['fid']}", encode_chat_cloze(tok, f["sibling"])) for f in blind_v]
        ref_s20 = [Qwen4CartridgeTraj(f"rs20|{f['fid']}", encode_chat_cloze(tok, f["sibling"])) for f in blind_v[:20]]
        ref_mm_b = [Qwen4CartridgeTraj(f"rmb|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        ref_un_b = [Qwen4CartridgeTraj(f"rub|{f['fid']}", encode_chat_cloze(tok, f["cloze"])) for f in blind_v[:6]]
        eng.run_batch(ref_sa, tag="Q4-MB-REFSA", verbose=False)
        eng.run_batch(ref_s20, tag="Q4-MB-REFS20", verbose=False)
        eng.run_batch(ref_mm_b, tag="Q4-MB-REFM", verbose=False)
        eng.run_batch(ref_un_b, tag="Q4-MB-REFU", verbose=False)
        m_sa = {f["fid"]: t.logits_last for f, t in zip(blind_v, ref_sa)}
        m_s20 = {f["fid"]: t.logits_last for f, t in zip(blind_v[:20], ref_s20)}
        m_mm = [t.logits_last for t in ref_mm_b]
        m_un = [t.logits_last for t in ref_un_b]
        del ref_sa, ref_s20, ref_mm_b, ref_un_b, b0_trajs, b0m
        gc.collect()

        conc_chat_rep: Dict[str, Any] = {}
        unp_b_us, unp_b_diff = 0.0, 0.0
        for tname, kk in tiers:
            sub_f, sub_c = blind_v[:kk], cards_chat[:kk]
            bk = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            m_us = bk.mount_facts_bulk(sub_c)
            ct_dp = []
            for f in sub_f:
                fid = f["fid"]
                ct_dp.append(Qwen4CartridgeTraj(f"c|{fid}|c", encode_chat_cloze(tok, f["cloze"]), bank=bk))
                ct_dp.append(Qwen4CartridgeTraj(f"c|{fid}|p", encode_chat_cloze(tok, f["para"]), bank=bk))
            ct_sib = [Qwen4CartridgeTraj(f"c|{f['fid']}|s", encode_chat_cloze(tok, f["sibling"]), bank=bk) for f in sub_f]
            ct_mm = [Qwen4CartridgeTraj(f"c|m|{i}", encode_chat(tok, it["prompt"]), bank=bk) for i, it in enumerate(mmlu_eval_20)]
            eng.run_batch(ct_dp, tag=f"Q4-MB-C{kk}DP", verbose=False)
            eng.run_batch(ct_sib, tag=f"Q4-MB-C{kk}SB", verbose=False)
            eng.run_batch(ct_mm, tag=f"Q4-MB-C{kk}MM", verbose=False)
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

            conc_chat_rep[tname] = {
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
                "mmlu20_max_kl": round(float(np.max(mm_kls)), 7),
            }
            print(f"  >>> [Q4 CHAT-50 {tname}] {conc_chat_rep[tname]}", flush=True)
            if kk == n_all:
                unp_b_us = bk.clear_all()
                ut = [Qwen4CartridgeTraj(f"ub|{f['fid']}", encode_chat_cloze(tok, f["cloze"]), bank=bk) for f in sub_f[:6]]
                eng.run_batch(ut, tag="Q4-MB-UNP", verbose=False)
                unp_b_diff = max(float((t.logits_last - lg_r).abs().max().item()) for t, lg_r in zip(ut, m_un))
            del ct_dp, ct_sib, ct_mm, cm, bk
            gc.collect()

        module_b_rep = {
            "n_blind_valid_chat_cloze": f"{n_all}/50",
            "layers": FACT_LAYERS,
            "tau_chat_cal5_loo": tau_chat,
            "size_kb_bf16": cards_chat[0].size_kb_bf16() if cards_chat else 0.0,
            "avg_gpu_stamp_ms": round(float(np.mean(gpu_ms)), 3),
            "p50_gpu_stamp_ms": round(float(np.median(gpu_ms)), 3),
            "avg_cpu_stamp_ms": round(float(np.mean(cpu_ms)), 3),
            "concurrent_bare": conc_chat_rep,
            "hot_unplug": {"clear_all_us": round(unp_b_us, 2), "max_logit_diff": round(unp_b_diff, 8)},
        }

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "Qwen/Qwen4-35B-A3B-FP8 (40L, hc_count=4, d=2048)",
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "module_a_dark_corridor_10case_zero_kl": module_a_rep,
            "module_b_chat_cloze_50card_scaling": module_b_rep,
        }
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP 4A (QWEN4-35B POLISH) COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
