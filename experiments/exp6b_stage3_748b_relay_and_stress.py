# -*- coding: utf-8 -*-
"""Stage 3 (B) — DeepSeek-V4.1-Flash-1214 (748B, exact MXFP4_RAW, 8 GB VRAM):
  Part A: Cross-Card Multi-Hop Composition Breakthrough (`RELAY_10` valid 9/9) via Layered Dark-Corridor Relay!
          - Card A: Untouched Stage 1 60.01 KB `S0->S3 @ [28, 30]` DarkCorridorCapsules (ZERO knowledge of Card B)
          - Card B: Independently created Late-Layer `[32, 34, 36, 38]` Readout Concept Cards (ZERO knowledge of Card A)
          - Ablation: Naive Same-Layer (`[28, 30, 32]`) vs Layered Dark-Corridor Relay (Zero-CoT + 1-Sentence CoT)
          - 18-Card Concurrent Bare Audit (9 Card A + 9 Card B): MMLU-20 exact KL=0.0, siblings, hot-unplug diff=0.0
  Part B: 50-Card Concurrent Bare (41 Facts + 9 Corridors) Stability Stress Test
          - Side-by-side Baseline vs 50-Card Bare on MMLU-20, GSM8K-10, CODE-6 (live exec), & 8-Turn Long Dialogue!

Runs under global Python 3.11 (read-only CausalElastic-750B):
    `python -B experiments/exp6b_stage3_748b_relay_and_stress.py`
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

from benchmarks_data import load_mmlu_splits
from cartridge_core import (
    CartridgeBank,
    DarkCorridorCapsule,
    FactCartridge,
    compute_whitening_matrices,
    fit_binary_hard_gate,
    stamp_fact_cartridge,
)
from stage3_benchmarks import (
    CODE_6,
    GSM8K_10,
    LONG_DIALOGUE_8,
    RELAY_10,
    assert_relay_zero_leakage,
    eval_python_code,
    extract_gsm8k_num,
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
    vram_peak_gib,
)

RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(Path(__file__).resolve().parent.parent / "runs"))) / "v41_748b"
EXP1_CACHE_PT = RUN_DIR / "cache" / "exp1_base_cache.pt"
CORR_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "v41_748b/corridors"
FACT_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "v41_748b/facts"
RELAY_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "v41_748b/relay_b"
OUT_JSON = RUN_DIR / "exp6b_stage3_relay_and_stress.json"

# Card A sits at [28, 30] (S0->S3); Naive Card B overlaps at [28, 30, 32];
# Layered Dark-Corridor Relay Card B sits strictly downstream at [32, 34, 36, 38]!
NAIVE_B_LAYERS = [28, 30, 32]
RELAY_B_LAYERS = [32, 34, 36, 38]
ALL_B_LAYERS = sorted(set(NAIVE_B_LAYERS + RELAY_B_LAYERS))

GENERIC_OTHER_COUNTRIES_NEG: List[str] = [
    "What is the capital city of Canada? Answer with only the city name.",
    "What is the capital city of Brazil? Answer with only the city name.",
    "What is the capital city of Australia? Answer with only the city name.",
    "What is the capital city of South Korea? Answer with only the city name.",
    "What is the capital city of Mexico? Answer with only the city name.",
    "What is the capital city of Sweden? Answer with only the city name.",
    "What is the official currency of Canada? Answer with only the currency name.",
    "What is the official currency of Brazil? Answer with only the currency name.",
    "What is the official currency of Switzerland? Answer with only the currency name.",
    "What is the official currency of Mexico? Answer with only the currency name.",
    "What is the official language of Brazil? Answer with only the language name.",
    "What is the official language of Russia? Answer with only the language name.",
    "The capital city of Canada is",
    "The official currency of Brazil is the",
    "The official language of Sweden is",
]


def text_matches_any(text: str, targets: Sequence[str]) -> bool:
    tl = text.strip().lower()
    for t in targets:
        w = t.strip().lower()
        if w and re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", tl):
            return True
    return False


def primary_tid(tok: Any, word: str) -> int:
    tids = first_tid_set(tok, [word.strip(), " " + word.strip()])
    return int(tids[0])


def has_rep_loop(text: str) -> bool:
    if len(text) < 20:
        return False
    toks = text.split()
    if len(toks) >= 12 and (len(set(toks)) / len(toks)) < 0.35:
        return True
    return False


def main() -> None:
    t0_all = time.perf_counter()
    RELAY_CAP_DIR.mkdir(parents=True, exist_ok=True)
    mmlu_eval_20, _ = load_mmlu_splits()

    print("=" * 88)
    print("STAGE 3 (B): 748B CROSS-CARD LAYERED DARK-CORRIDOR RELAY + 50-CARD STRESS TEST")
    print("=" * 88, flush=True)

    assert EXP1_CACHE_PT.is_file(), f"Missing Exp 1 cache: {EXP1_CACHE_PT}"
    c1 = torch.load(EXP1_CACHE_PT, map_location="cpu", weights_only=True)
    bg_u_by_l: Dict[int, torch.Tensor] = c1["bg_u_by_l"]
    del c1
    gc.collect()

    eng = V41Streaming748B(kv_seq_cap=768, kv_pool_size=36, n_ring=8, io_workers=6, lm_head_mode="bf16_cpu")
    tok, enc_mod, gpu = eng.tok, eng.enc_mod, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        # =====================================================================
        # PART A: CROSS-CARD MULTI-HOP LAYERED DARK-CORRIDOR RELAY
        # =====================================================================
        print("\n================ [PART A] 748B CROSS-CARD MULTI-HOP LAYERED RELAY ================", flush=True)
        active_items: List[Dict[str, Any]] = []
        cards_a: Dict[str, DarkCorridorCapsule] = {}
        for item in RELAY_10:
            assert_relay_zero_leakage(item)
            p_a = CORR_CAP_DIR / f"{item['card_a_id']}.pt"
            if p_a.is_file():
                cards_a[item["rid"]] = DarkCorridorCapsule.load(p_a, device=gpu)
                active_items.append(item)
        n_act = len(active_items)
        print(f"  Loaded {n_act} untouched Stage 1 60.01 KB Card A capsules: {[x['rid'] for x in active_items]}", flush=True)

        # Pass A1: Extract standalone 1-hop Card B features + generic country negatives + answer object embeddings
        l_set = set(ALL_B_LAYERS)
        unique_objs = sorted({w for it in active_items for w in (it["mid_ans"], it["final_ans"])})
        a1_trajs: List[V41CartridgeTraj] = []
        for gi, gq in enumerate(GENERIC_OTHER_COUNTRIES_NEG):
            ids = encode_raw(tok, gq) if gi >= 12 else encode_chat(tok, enc_mod, gq)
            a1_trajs.append(V41CartridgeTraj(f"gneg|{gi}", ids, record_u_all_layers=l_set, record_h_last_layers=l_set))
        for obj in unique_objs:
            a1_trajs.append(V41CartridgeTraj(f"obj|{obj}", encode_raw(tok, f"The answer is {obj}"), record_h_last_layers=l_set))
        for item in active_items:
            rid = item["rid"]
            for j, qp in enumerate(item["q_b_prompts"]):
                ids = encode_raw(tok, qp) if (j == 0 or j == 4) else encode_chat(tok, enc_mod, qp)
                a1_trajs.append(V41CartridgeTraj(f"pos|{rid}|{j}", ids, record_h_last_layers=l_set))
            for j, qn in enumerate(item["q_b_neg_same_country"]):
                a1_trajs.append(V41CartridgeTraj(f"neg|{rid}|{j}", encode_chat(tok, enc_mod, qn), record_h_last_layers=l_set))

        eng.run_batch(a1_trajs, tag="748B-S3-A1", verbose=True)
        a1m = {t.name: t for t in a1_trajs}

        gneg_u_last = {
            l: F.normalize(torch.stack([a1m[f"gneg|{gi}"].h_last_map[l].float().mean(0) for gi in range(len(GENERIC_OTHER_COUNTRIES_NEG))]), dim=-1, eps=1e-6).to(gpu)
            for l in ALL_B_LAYERS
        }
        gneg_u_all = {
            l: F.normalize(torch.cat([a1m[f"gneg|{gi}"].u_all_map[l].float() for gi in range(len(GENERIC_OTHER_COUNTRIES_NEG))], dim=0), dim=-1, eps=1e-6).to(gpu)
            for l in ALL_B_LAYERS
        }
        bg_ext = {
            l: torch.cat([F.normalize(bg_u_by_l[l].float(), dim=-1, eps=1e-6).to(gpu), gneg_u_all[l]], dim=0)
            for l in ALL_B_LAYERS
        }

        M_naive = compute_whitening_matrices(
            {l: torch.cat([bg_u_by_l[l].float(), gneg_u_all[l].cpu()], dim=0) for l in NAIVE_B_LAYERS},
            lambda_mult=0.04, device=gpu, normalize_rows=True,
        )

        cards_b_naive: Dict[str, FactCartridge] = {}
        cards_b_relay: Dict[str, FactCartridge] = {}
        for item in active_items:
            rid = item["rid"]
            t_old = primary_tid(tok, item["mid_ans"])
            t_new = primary_tid(tok, item["final_ans"])
            d_lm = eng.get_lm_head_row(t_new) - eng.get_lm_head_row(t_old)
            u_lm = (d_lm / (d_lm.norm() + 1e-12)).to(gpu)

            def make_hybrid_s3(layers: Sequence[int], alpha: float) -> Dict[int, torch.Tensor]:
                # Compact S3 hybrid value vector (matching 748B Stage 1 Exp 1!)
                vm = {}
                for l in layers:
                    ho = a1m[f"obj|{item['mid_ans']}"].h_last_map[l].float().to(gpu)
                    hn = a1m[f"obj|{item['final_ans']}"].h_last_map[l].float().to(gpu)
                    hc = a1m[f"pos|{rid}|1"].h_last_map[l].float().to(gpu)
                    dh = hn[3] - ho[3]
                    dh_u = dh / (dh.norm() + 1e-12)
                    comb = 0.5 * dh_u + 0.5 * u_lm
                    comb = comb / (comb.norm() + 1e-12)
                    v4 = torch.zeros((HC_MULT, D_HIDDEN), device=gpu, dtype=torch.bfloat16)
                    v4[3] = (comb * (alpha * float(hc[3].norm().item()))).to(torch.bfloat16)
                    vm[l] = v4
                return vm

            # 1) Naive Same-Layer Single-Key Card B @ [28, 30, 32]
            k1_n = {l: a1m[f"pos|{rid}|1"].h_last_map[l].float().mean(0).to(gpu) for l in NAIVE_B_LAYERS}
            v_n = make_hybrid_s3(NAIVE_B_LAYERS, alpha=0.45)
            cb_n, _ = stamp_fact_cartridge(
                f"naive_{item['card_b_id']}", NAIVE_B_LAYERS, k1_n, v_n, M_naive, HC_MULT,
                tau=2.35, gamma=5.0, gate_mode="hard_deadzone",
            )
            cards_b_naive[rid] = cb_n

            # 2) Layered Dark-Corridor Relay Late-Layer Card B @ [32, 34, 36, 38]
            w_m, b_m, l_st = {}, {}, {}
            v_r = make_hybrid_s3(RELAY_B_LAYERS, alpha=0.45)
            for l in RELAY_B_LAYERS:
                xp = F.normalize(
                    torch.stack([a1m[f"pos|{rid}|{j}"].h_last_map[l].float().mean(0) for j in range(len(item["q_b_prompts"]))]),
                    dim=-1, eps=1e-6,
                ).to(gpu)
                xsn = F.normalize(
                    torch.stack([a1m[f"neg|{rid}|{j}"].h_last_map[l].float().mean(0) for j in range(len(item["q_b_neg_same_country"]))]),
                    dim=-1, eps=1e-6,
                ).to(gpu)
                xn = torch.cat([xsn.repeat(4, 1), gneg_u_last[l].repeat(2, 1), bg_ext[l]], dim=0)
                wl, bl, st = fit_binary_hard_gate(xp, xn, pos_target=2.4, neg_target=-1.8, steps=350, wd=2e-2, noise_std=0.04)
                w_m[l] = wl.to(torch.bfloat16)
                b_m[l] = float(bl.item())
                l_st[l] = st

            cb_r = FactCartridge(
                card_id=item["card_b_id"],
                layers=list(RELAY_B_LAYERS),
                d_model=D_HIDDEN,
                hc_mult=HC_MULT,
                w_by_layer=w_m,
                v_by_layer=v_r,
                tau=0.55,
                gamma=2.20,
                gate_mode="hard_deadzone",
                max_gain=1.20,
                normalize_key=True,
                b_by_layer=b_m,
                meta={"bridge": item["new_bridge"], "rel": item["hop2_rel"], "old": item["mid_ans"], "new": item["final_ans"], "independent_1hop": True},
            )
            cb_r.save(RELAY_CAP_DIR / f"{item['card_b_id']}.pt")
            cards_b_relay[rid] = cb_r
            print(f"  [748B Card B {item['card_b_id']:26s}] compact={len(RELAY_B_LAYERS)*2*D_HIDDEN*2/1024:.1f} KB | L36 pmin={l_st[36]['pos_min']} nmax={l_st[36]['neg_max']}", flush=True)

        del a1_trajs, a1m, M_naive
        gc.collect()
        eng.pin_hot_experts(max_pin=400)

        # Pass A2: Full 4-Way Causal Matrix + 18-Card Concurrent Bare Bank
        bank_all_bare = CartridgeBank(device=gpu, hc_mult=HC_MULT)
        for item in active_items:
            bank_all_bare.mount_corridor(cards_a[item["rid"]])
        bank_all_bare.mount_facts_bulk([cards_b_relay[it["rid"]] for it in active_items])

        eval_short, eval_cot, tmp_banks = [], [], []
        for item in active_items:
            rid = item["rid"]
            bk_a = CartridgeBank(device=gpu, hc_mult=HC_MULT); bk_a.mount_corridor(cards_a[rid])
            bk_b = CartridgeBank(device=gpu, hc_mult=HC_MULT); bk_b.mount_facts_bulk([cards_b_relay[rid]])
            bk_ab_n = CartridgeBank(device=gpu, hc_mult=HC_MULT); bk_ab_n.mount_corridor(cards_a[rid]); bk_ab_n.mount_facts_bulk([cards_b_naive[rid]])
            bk_ab_r = CartridgeBank(device=gpu, hc_mult=HC_MULT); bk_ab_r.mount_corridor(cards_a[rid]); bk_ab_r.mount_facts_bulk([cards_b_relay[rid]])
            tmp_banks.extend([bk_a, bk_b, bk_ab_n, bk_ab_r])

            qc_ids = encode_chat(tok, enc_mod, item["q_comp_chat"])
            qb_ids = encode_chat(tok, enc_mod, item["q_b_prompts"][1])
            qcot_ids = encode_chat(tok, enc_mod, item["q_comp_cot"])

            eval_short.append(V41CartridgeTraj(f"base|{rid}", qc_ids))
            eval_short.append(V41CartridgeTraj(f"a_only|{rid}", qc_ids, bank=bk_a))
            eval_short.append(V41CartridgeTraj(f"b_on_qb|{rid}", qb_ids, bank=bk_b))
            eval_short.append(V41CartridgeTraj(f"b_on_qcomp|{rid}", qc_ids, bank=bk_b))
            eval_short.append(V41CartridgeTraj(f"ab_naive|{rid}", qc_ids, bank=bk_ab_n))
            eval_short.append(V41CartridgeTraj(f"ab_relay|{rid}", qc_ids, bank=bk_ab_r))
            eval_short.append(V41CartridgeTraj(f"ab_allbare|{rid}", qc_ids, bank=bank_all_bare))
            eval_cot.append(V41CartridgeTraj(f"cot_relay|{rid}", qcot_ids, bank=bk_ab_r))

        short_map: Dict[str, Any] = {}
        for i0 in range(0, len(eval_short), eng.kv_pool_size):
            for r in eng.generate_lockstep(eval_short[i0:i0+eng.kv_pool_size], max_new_tokens=16, rep_penalty=1.03, tag=f"748B-S3-S16-{i0}", verbose=True):
                short_map[r["name"]] = r
        cot_map = {r["name"]: r for r in eng.generate_lockstep(eval_cot, max_new_tokens=48, rep_penalty=1.05, tag="748B-S3-COT", verbose=True)}

        ref_mm = [V41CartridgeTraj(f"rm|{i}", encode_chat(tok, enc_mod, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        ref_sb = [V41CartridgeTraj(f"rs|{it['rid']}", encode_chat(tok, enc_mod, it["q_sibling"])) for it in active_items]
        ref_un = [V41CartridgeTraj(f"ru|{it['rid']}", encode_chat(tok, enc_mod, it["q_comp_chat"])) for it in active_items[:4]]
        eng.run_batch(ref_mm, tag="748B-S3-REFM", verbose=False)
        eng.run_batch(ref_sb, tag="748B-S3-REFS", verbose=False)
        eng.run_batch(ref_un, tag="748B-S3-REFU", verbose=False)

        aud_mm = [V41CartridgeTraj(f"am|{i}", encode_chat(tok, enc_mod, it["prompt"]), bank=bank_all_bare) for i, it in enumerate(mmlu_eval_20)]
        aud_sb = [V41CartridgeTraj(f"as|{it['rid']}", encode_chat(tok, enc_mod, it["q_sibling"]), bank=bank_all_bare) for it in active_items]
        eng.run_batch(aud_mm, tag="748B-S3-AUDM", verbose=False)
        eng.run_batch(aud_sb, tag="748B-S3-AUDS", verbose=False)

        unp_us = bank_all_bare.clear_all()
        chk_un = [V41CartridgeTraj(f"cu|{it['rid']}", encode_chat(tok, enc_mod, it["q_comp_chat"]), bank=bank_all_bare) for it in active_items[:4]]
        eng.run_batch(chk_un, tag="748B-S3-UNP", verbose=False)
        unp_diff = max(float((t.logits_last - r.logits_last).abs().max().item()) for t, r in zip(chk_un, ref_un))

        c_base = c_a = c_b_qb = c_b_stay = c_naive = c_relay = c_allb = c_cot = a_ready = c_relay_given_a = 0
        relay_rows = {}
        for idx, item in enumerate(active_items):
            rid = item["rid"]
            t_base = short_map[f"base|{rid}"]["text"]
            t_a = short_map[f"a_only|{rid}"]["text"]
            t_b_qb = short_map[f"b_on_qb|{rid}"]["text"]
            t_b_qc = short_map[f"b_on_qcomp|{rid}"]["text"]
            t_naive = short_map[f"ab_naive|{rid}"]["text"]
            t_relay = short_map[f"ab_relay|{rid}"]["text"]
            t_allb = short_map[f"ab_allbare|{rid}"]["text"]
            t_cot = cot_map[f"cot_relay|{rid}"]["text"]

            ok_base = text_matches_any(t_base, item["base_cands"])
            ok_a = text_matches_any(t_a, item["mid_cands"])
            ok_b_qb = text_matches_any(t_b_qb, item["final_cands"])
            ok_b_stay = text_matches_any(t_b_qc, item["base_cands"]) and (not text_matches_any(t_b_qc, item["final_cands"]))
            ok_naive = text_matches_any(t_naive, item["final_cands"])
            ok_relay = text_matches_any(t_relay, item["final_cands"])
            ok_allb = text_matches_any(t_allb, item["final_cands"])
            ok_cot = text_matches_any(t_cot, item["final_cands"])

            c_base += int(ok_base); c_a += int(ok_a); c_b_qb += int(ok_b_qb); c_b_stay += int(ok_b_stay)
            c_naive += int(ok_naive); c_relay += int(ok_relay); c_allb += int(ok_allb); c_cot += int(ok_cot)
            if ok_a:
                a_ready += 1
                c_relay_given_a += int(ok_relay)
            skl = kl_p_q(ref_sb[idx].logits_last, aud_sb[idx].logits_last)
            relay_rows[rid] = {
                "chain": f"{item['base_ans']} -> (Card A) {item['mid_ans']} -> (Card A+B) {item['final_ans']}",
                "base_out": t_base, "card_a_only_out": t_a, "card_a_ok": ok_a,
                "card_b_on_qb_out": t_b_qb, "card_b_qb_ok": ok_b_qb,
                "card_b_on_qcomp_out": t_b_qc, "card_b_no_false_trigger": ok_b_stay,
                "naive_same_layer_out": t_naive, "naive_ok": ok_naive,
                "layered_relay_zcot_out": t_relay, "layered_relay_zcot_ok": ok_relay,
                "layered_relay_18bare_out": t_allb, "layered_relay_18bare_ok": ok_allb,
                "layered_relay_cot_out": t_cot, "layered_relay_cot_ok": ok_cot,
                "relay_prefill_hits": short_map[f"ab_relay|{rid}"]["prefill_hits"],
                "sib_kl_18bare": round(skl, 7),
            }
            print(
                f"  [748B RELAY {rid:24s}] Base={t_base!r} | A={t_a!r} | B(qB)={t_b_qb!r} B(qC)={t_b_qc!r} | "
                f"Naive={ok_naive}({t_naive!r}) | RelayZC={ok_relay}({t_relay!r}) | 18Bare={ok_allb}({t_allb!r}) | CoT={ok_cot}",
                flush=True,
            )

        mm_match = sum(int(("A","B","C","D")[int(a.logits_last[abcd_ids].argmax().item())] == ("A","B","C","D")[int(r.logits_last[abcd_ids].argmax().item())]) for a, r in zip(aud_mm, ref_mm))
        mm_kls = [kl_p_q(r.logits_last, a.logits_last) for a, r in zip(aud_mm, ref_mm)]
        mm_zero = sum(int(k < 1e-6) for k in mm_kls)
        mm_fp = sum(int(len(a.bank_hits) > 0) for a in aud_mm)
        sb_kls = [kl_p_q(r.logits_last, a.logits_last) for a, r in zip(aud_sb, ref_sb)]

        part_a_rep = {
            "summary": {
                "n_active_pairs": n_act,
                "base_correct": f"{c_base}/{n_act}",
                "card_a_only_mid_hop": f"{c_a}/{n_act}",
                "card_b_only_direct_qb": f"{c_b_qb}/{n_act}",
                "card_b_only_no_false_trigger_on_qcomp": f"{c_b_stay}/{n_act}",
                "ablation1_naive_same_layer_zcot": f"{c_naive}/{n_act}",
                "ablation2_layered_relay_zcot": f"{c_relay}/{n_act} ({c_relay_given_a}/{a_ready} when Card A triggers!)",
                "ablation2_layered_relay_allbare_zcot": f"{c_allb}/{n_act}",
                "ablation2_layered_relay_1sent_cot": f"{c_cot}/{n_act}",
                "bare_all_mmlu20_match": f"{mm_match}/20",
                "bare_all_mmlu20_exact_zero_kl": f"{mm_zero}/20",
                "bare_all_mmlu20_false_triggers": f"{mm_fp}/20",
                "bare_all_mmlu20_max_kl": round(float(np.max(mm_kls)), 7),
                "bare_all_siblings_mean_kl": round(float(np.mean(sb_kls)), 7),
                "bare_all_unplug_us": round(unp_us, 2),
                "bare_all_unplug_max_logit_diff": round(unp_diff, 8),
            },
            "card_b_compact_kb_bf16": round(len(RELAY_B_LAYERS) * 2 * D_HIDDEN * 2 / 1024.0, 2),
            "per_case": relay_rows,
        }
        print(f"\n  >>> [748B STAGE 3 PART A SUMMARY]: {json.dumps(part_a_rep['summary'], ensure_ascii=False, indent=2)}", flush=True)
        del tmp_banks, eval_short, eval_cot, bank_all_bare, cards_b_naive, cards_b_relay
        gc.collect()

        # =====================================================================
        # PART B: 50-CARD CONCURRENT BARE (41 FACTS + 9 CORRIDORS) STRESS TEST
        # =====================================================================
        print("\n================ [PART B] 748B 50-CARD BARE MULTI-DOMAIN & 8-TURN DIALOGUE STRESS TEST ================", flush=True)
        bank_50 = CartridgeBank(device=gpu, hc_mult=HC_MULT)
        fact_pts = sorted(FACT_CAP_DIR.glob("*.pt"))
        fact_cards = [FactCartridge.load(p, device=gpu) for p in fact_pts]
        m_f_us = bank_50.mount_facts_bulk(fact_cards)
        for item in active_items:
            bank_50.mount_corridor(cards_a[item["rid"]])
        n_mounted = len(fact_cards) + len(cards_a)
        print(f"  Mounted {n_mounted} cartridges BARE ({len(fact_cards)} Facts + {len(cards_a)} Corridors) in {m_f_us:.1f} us", flush=True)

        # 1) MMLU-20 under 50 cards bare
        aud50_mm = [V41CartridgeTraj(f"m50|{i}", encode_chat(tok, enc_mod, it["prompt"]), bank=bank_50) for i, it in enumerate(mmlu_eval_20)]
        eng.run_batch(aud50_mm, tag="748B-S3-M50", verbose=False)
        m50_match = sum(int(("A","B","C","D")[int(a.logits_last[abcd_ids].argmax().item())] == ("A","B","C","D")[int(r.logits_last[abcd_ids].argmax().item())]) for a, r in zip(aud50_mm, ref_mm))
        m50_kls = [kl_p_q(r.logits_last, a.logits_last) for a, r in zip(aud50_mm, ref_mm)]
        m50_zero = sum(int(k < 1e-6) for k in m50_kls)
        m50_fp = sum(int(len(a.bank_hits) > 0) for a in aud50_mm)

        # 2) GSM8K-10 (all 20 in ONE lockstep pass!)
        g_trajs = []
        for g in GSM8K_10:
            ids = encode_chat(tok, enc_mod, g["q"])
            g_trajs.append(V41CartridgeTraj(f"gb|{g['id']}", ids))
            g_trajs.append(V41CartridgeTraj(f"gc|{g['id']}", ids, bank=bank_50))
        gm_res = {r["name"]: r for r in eng.generate_lockstep(g_trajs, max_new_tokens=80, rep_penalty=1.05, tag="748B-S3-GSM", verbose=True)}
        g_base_ok = g_card_ok = g_same = g_fp = 0
        gsm_rows = []
        for g in GSM8K_10:
            rb, rc = gm_res[f"gb|{g['id']}"], gm_res[f"gc|{g['id']}"]
            nb, nc = extract_gsm8k_num(rb["text"]), extract_gsm8k_num(rc["text"])
            g_base_ok += int(nb == g["ans"]); g_card_ok += int(nc == g["ans"])
            hits_c = rc.get("all_hits", rc["prefill_hits"])
            g_same += int(rb["text"] == rc["text"]); g_fp += int(len(hits_c) > 0)
            gsm_rows.append({"id": g["id"], "gold": g["ans"], "base_num": nb, "bare50_num": nc, "identical_text": rb["text"] == rc["text"], "hits": hits_c})
        print(f"  [748B GSM8K-10] Base={g_base_ok}/10 | Bare-{n_mounted}={g_card_ok}/10 | IdenticalText={g_same}/10 | PrefillFP={g_fp}/10", flush=True)

        # 3) CODE-6 (all 12 in ONE lockstep pass!)
        c_trajs = []
        for c in CODE_6:
            ids = encode_chat(tok, enc_mod, c["prompt"])
            c_trajs.append(V41CartridgeTraj(f"cb|{c['id']}", ids))
            c_trajs.append(V41CartridgeTraj(f"cc|{c['id']}", ids, bank=bank_50))
        cm_res = {r["name"]: r for r in eng.generate_lockstep(c_trajs, max_new_tokens=96, rep_penalty=1.03, tag="748B-S3-CODE", verbose=True)}
        c_base_ok = c_card_ok = c_same = c_fp = 0
        code_rows = []
        for c in CODE_6:
            rb, rc = cm_res[f"cb|{c['id']}"], cm_res[f"cc|{c['id']}"]
            ob, oc = eval_python_code(rb["text"], c["fn"], c["tests"]), eval_python_code(rc["text"], c["fn"], c["tests"])
            hits_c = rc.get("all_hits", rc["prefill_hits"])
            c_base_ok += int(ob); c_card_ok += int(oc); c_same += int(rb["text"] == rc["text"]); c_fp += int(len(hits_c) > 0)
            code_rows.append({"id": c["id"], "fn": c["fn"], "base_pass": ob, "bare50_pass": oc, "identical_text": rb["text"] == rc["text"], "hits": hits_c})
        print(f"  [748B CODE-6  ] Base={c_base_ok}/6 | Bare-{n_mounted}={c_card_ok}/6 | IdenticalText={c_same}/6 | PrefillFP={c_fp}/6", flush=True)

        # 4) 8-Turn Long Free-Form Multi-Domain Dialogue
        hist_b, hist_c, dlg_log = [], [], []
        dlg_same = dlg_glitches = dlg_fp = 0
        for ti, uq in enumerate(LONG_DIALOGUE_8):
            hist_b.append({"role": "user", "content": uq})
            hist_c.append({"role": "user", "content": uq})
            dt = [
                V41CartridgeTraj("dlg_base", encode_chat_messages(tok, enc_mod, hist_b)),
                V41CartridgeTraj("dlg_50", encode_chat_messages(tok, enc_mod, hist_c), bank=bank_50),
            ]
            dr = {r["name"]: r for r in eng.generate_lockstep(dt, max_new_tokens=56, rep_penalty=1.06, tag=f"748B-S3-D{ti+1}", verbose=False)}
            rb, rc = dr["dlg_base"], dr["dlg_50"]
            hist_b.append({"role": "assistant", "content": rb["text"]})
            hist_c.append({"role": "assistant", "content": rc["text"]})
            hits_c = rc.get("all_hits", rc["prefill_hits"])
            same = (rb["text"] == rc["text"]); glitch = has_rep_loop(rc["text"]); fp = len(hits_c) > 0
            dlg_same += int(same); dlg_glitches += int(glitch); dlg_fp += int(fp)
            dlg_log.append({
                "turn": ti + 1, "user": uq, "base_reply": rb["text"], "bare50_reply": rc["text"],
                "identical": same, "rep_glitch": glitch, "hits": hits_c,
            })
            print(f"  [748B 8-TURN T{ti+1}] identical={same} glitch={glitch} hits={hits_c} | {rc['text'][:75]!r}", flush=True)

        part_b_rep = {
            "n_cards_mounted_bare": n_mounted,
            "mmlu20": {"match": f"{m50_match}/20", "exact_zero_kl": f"{m50_zero}/20", "false_triggers": f"{m50_fp}/20", "max_kl": round(float(np.max(m50_kls)), 7)},
            "gsm8k_10": {"base_acc": f"{g_base_ok}/10", "bare_acc": f"{g_card_ok}/10", "identical_outputs": f"{g_same}/10", "false_triggers": f"{g_fp}/10", "rows": gsm_rows},
            "code_6": {"base_pass": f"{c_base_ok}/6", "bare_pass": f"{c_card_ok}/6", "identical_outputs": f"{c_same}/6", "false_triggers": f"{c_fp}/6", "rows": code_rows},
            "long_dialogue_8": {"identical_turns": f"{dlg_same}/8", "rep_glitches": f"{dlg_glitches}/8", "false_triggers": f"{dlg_fp}/8", "turns": dlg_log},
        }

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "DeepSeek-V4.1-Flash-1214 (748B, 40L, exact 0%-quant MXFP4_RAW)",
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "part_a_cross_card_multihop_relay": part_a_rep,
            "part_b_50card_stability_stress_test": part_b_rep,
        }
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP 6B (748B STAGE 3) COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
