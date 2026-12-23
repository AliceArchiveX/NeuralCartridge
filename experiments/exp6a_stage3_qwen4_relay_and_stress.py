# -*- coding: utf-8 -*-
"""Stage 3 (A) — Qwen/Qwen4-35B-A3B-FP8 (8 GB VRAM):
  Part A: Strictly Controlled Cross-Card Multi-Hop Composition Ablation (`RELAY_10`):
          - Card A: Untouched Stage 1 24.01 KB `S3->S2 @ [24, 26]` DarkCorridorCapsules (ZERO knowledge of Card B)
          - Card B (Same-Layer Controlled): 80.0 KB `[24, 26, 28, 30]` (overlapping Card A)
          - Card B (Layered Relay):         80.0 KB `[32, 34, 36, 38]` (strictly AFTER Card A)
          - STRICT CONTROLLED ABLATION: BOTH Same-Layer and Layered Card B use the EXACT SAME
            350-step AdamW linear-gate recipe, same 5 templates, same negatives, same tau/gamma/alpha,
            and same 4-layer budget — the ONLY variable is layer depth!
          - Full 4-Way Causal Control (`Base`, `Card A only`, `Card B only`, `Card A + Card B`)
          - 20-Card Concurrent Bare Audit (10 Card A + 10 Card B): MMLU-20 exact KL=0.0, siblings, hot-unplug diff=0.0
  Part B: 53-Card Concurrent Bare (43 Facts + 10 Corridors) Stability Stress Test
          - Side-by-side Baseline vs 53-Card Bare on MMLU-20, GSM8K-10, CODE-6 (live exec), & 8-Turn Long Dialogue!

Must run under isolated Qwen4 venv:
    `python -B experiments/exp6a_stage3_qwen4_relay_and_stress.py`
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
from stage3_benchmarks import (
    CODE_6,
    GSM8K_10,
    LONG_DIALOGUE_8,
    RELAY_10,
    assert_relay_zero_leakage,
    eval_python_code,
    extract_gsm8k_num,
)

RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(Path(__file__).resolve().parent.parent / "runs"))) / "qwen4_35b"
P2_CACHE_PT = RUN_DIR / "cache" / "part2_base_cache.pt"
CORR_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen4_35b/corridors"
FACT_CHAT_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen4_35b/facts_chat50"
RELAY_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "qwen4_35b/relay_b"
OUT_JSON = RUN_DIR / "exp6a_stage3_relay_and_stress.json"

# Strictly Controlled Layered Dark-Corridor Relay Ablation:
# Card A sits at Early-Mid Corridor [24, 26] (S3->S2)
# Same-Layer Controlled Card B sits at overlapping [24, 26, 28, 30] (4 layers, IDENTICAL training recipe)
# Layered Relay Card B sits at Late Readout Layers [32, 34, 36, 38] (4 layers, strictly AFTER Card A)
SAME_LAYER_B_LAYERS = [24, 26, 28, 30]
RELAY_B_LAYERS = [32, 34, 36, 38]
ALL_B_LAYERS = sorted(set(SAME_LAYER_B_LAYERS + RELAY_B_LAYERS))

# Generic other-country negatives (ZERO overlap with RELAY_10 countries or subjects!)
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


def is_garbled_output(text: str) -> bool:
    if re.search(r"(\*{4,}|/bin/sh|Permission denied|\ufffd)", text):
        return True
    return False


def text_matches_any(text: str, targets: Sequence[str], reject_garbled: bool = True) -> bool:
    if reject_garbled and is_garbled_output(text):
        return False
    tl = text.strip().lower()
    for t in targets:
        w = t.strip().lower()
        if w and re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", tl):
            return True
    return False


def primary_tid(tok: Any, word: str) -> int:
    ids = tok.encode(word.strip(), add_special_tokens=False)
    if not ids:
        ids = tok.encode(" " + word.strip(), add_special_tokens=False)
    return int(ids[0])


def has_rep_loop(text: str) -> bool:
    if len(text) < 20:
        return False
    toks = text.split()
    if len(toks) >= 12 and (len(set(toks)) / len(toks)) < 0.35:
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 (A): Qwen4-35B Strictly Controlled Relay Ablation & Stress")
    parser.add_argument(
        "--reuse-part-b",
        type=str,
        default="",
        help="Optional existing exp6a JSON path to preserve verified Part B 53-card bare stress test results.",
    )
    parser.add_argument("--out-json", type=str, default=str(OUT_JSON))
    args = parser.parse_args()
    out_json_path = Path(args.out_json)

    t0_all = time.perf_counter()
    RELAY_CAP_DIR.mkdir(parents=True, exist_ok=True)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    mmlu_eval_20, _ = load_mmlu_splits()

    print("=" * 88)
    print("STAGE 3 (A): QWEN4-35B CONTROLLED CROSS-CARD RELAY ABLATION + 53-CARD STRESS TEST")
    print("=" * 88, flush=True)

    assert P2_CACHE_PT.is_file(), f"Missing Part 2 cache: {P2_CACHE_PT}"
    c2 = torch.load(P2_CACHE_PT, map_location="cpu", weights_only=True)
    bg_u_by_l: Dict[int, torch.Tensor] = c2["bg_u_by_l"]
    del c2
    gc.collect()

    eng = Qwen4Streaming35B(chunk_size=48)
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    try:
        # =====================================================================
        # PART A: CROSS-CARD MULTI-HOP LAYERED DARK-CORRIDOR RELAY (`RELAY_10`)
        # =====================================================================
        print("\n================ [PART A] CROSS-CARD MULTI-HOP LAYERED RELAY (RELAY_10) ================", flush=True)

        # Load Stage 1's untouched 24.01 KB Card A dark-corridor capsules (ZERO modification!)
        cards_a: Dict[str, DarkCorridorCapsule] = {}
        for item in RELAY_10:
            assert_relay_zero_leakage(item)
            p_a = CORR_CAP_DIR / f"{item['card_a_id']}.pt"
            assert p_a.is_file(), f"Missing Stage 1 Card A capsule: {p_a}"
            cards_a[item["rid"]] = DarkCorridorCapsule.load(p_a, device=gpu)

        # Pass A1: Extract standalone 1-hop Card B features + generic country negatives + answer object embeddings
        # ZERO mention of any Card A subject anywhere in Pass A1!
        l_set = set(ALL_B_LAYERS)
        unique_objs = sorted({w for it in RELAY_10 for w in (it["mid_ans"], it["final_ans"])})
        a1_trajs: List[Qwen4CartridgeTraj] = []
        for gi, gq in enumerate(GENERIC_OTHER_COUNTRIES_NEG):
            ids = encode_raw(tok, gq) if gi >= 12 else encode_chat(tok, gq)
            a1_trajs.append(Qwen4CartridgeTraj(f"gneg|{gi}", ids, record_u_all_layers=l_set, record_h_last_layers=l_set))
        for obj in unique_objs:
            a1_trajs.append(Qwen4CartridgeTraj(f"obj|{obj}", encode_raw(tok, f"The answer is {obj}"), record_h_last_layers=l_set))
        for item in RELAY_10:
            rid = item["rid"]
            for j, qp in enumerate(item["q_b_prompts"]):
                ids = encode_raw(tok, qp) if (j == 0 or j == 4) else encode_chat(tok, qp)
                a1_trajs.append(Qwen4CartridgeTraj(f"pos|{rid}|{j}", ids, record_h_last_layers=l_set))
            for j, qn in enumerate(item["q_b_neg_same_country"]):
                a1_trajs.append(Qwen4CartridgeTraj(f"neg|{rid}|{j}", encode_chat(tok, qn), record_h_last_layers=l_set))
            # Baseline check on q_comp_chat (Card B NEVER trains on this!)
            a1_trajs.append(Qwen4CartridgeTraj(f"base_c|{rid}", encode_chat(tok, item["q_comp_chat"])))

        eng.run_batch(a1_trajs, tag="Q4-S3-A1", verbose=True)
        a1m = {t.name: t for t in a1_trajs}

        # Build background pools for Naive Same-Layer GEdit & Layered Relay Card B
        gneg_u_last: Dict[int, torch.Tensor] = {
            l: F.normalize(torch.stack([a1m[f"gneg|{gi}"].h_last_map[l].float().mean(0) for gi in range(len(GENERIC_OTHER_COUNTRIES_NEG))]), dim=-1, eps=1e-6).to(gpu)
            for l in ALL_B_LAYERS
        }
        gneg_u_all: Dict[int, torch.Tensor] = {
            l: F.normalize(torch.cat([a1m[f"gneg|{gi}"].u_all_map[l].float() for gi in range(len(GENERIC_OTHER_COUNTRIES_NEG))], dim=0), dim=-1, eps=1e-6).to(gpu)
            for l in ALL_B_LAYERS
        }
        bg_ext: Dict[int, torch.Tensor] = {
            l: torch.cat([F.normalize(bg_u_by_l[l].float(), dim=-1, eps=1e-6).to(gpu), gneg_u_all[l]], dim=0)
            for l in ALL_B_LAYERS
        }

        # Build BOTH Same-Layer Controlled Card B (`[24, 26, 28, 30]`) AND Layered Relay Card B (`[32, 34, 36, 38]`)
        # using the EXACT SAME 350-step AdamW multi-template recipe, negatives, tau/gamma/alpha, and 4-layer budget!
        cards_b_same_ctrl: Dict[str, FactCartridge] = {}
        cards_b_relay: Dict[str, FactCartridge] = {}
        card_b_stats: Dict[str, Any] = {}

        def _fit_controlled_card_b(
            item: Dict[str, Any],
            layers: Sequence[int],
            card_id: str,
            v_map: Dict[int, torch.Tensor],
        ) -> Tuple[FactCartridge, Dict[int, Any]]:
            rid = item["rid"]
            w_m, b_m, l_st = {}, {}, {}
            for l in layers:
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
            card = FactCartridge(
                card_id=card_id,
                layers=list(layers),
                d_model=D_HIDDEN_Q4,
                hc_mult=HC_MULT_Q4,
                w_by_layer=w_m,
                v_by_layer=v_map,
                tau=0.55,
                gamma=2.20,
                gate_mode="hard_deadzone",
                max_gain=1.20,
                normalize_key=True,
                b_by_layer=b_m,
                meta={"bridge": item["new_bridge"], "rel": item["hop2_rel"], "old": item["mid_ans"], "new": item["final_ans"], "independent_1hop": True},
            )
            return card, l_st

        for item in RELAY_10:
            rid = item["rid"]
            t_old = primary_tid(tok, item["mid_ans"])
            t_new = primary_tid(tok, item["final_ans"])
            d_lm = eng.get_lm_head_row(t_new) - eng.get_lm_head_row(t_old)
            u_lm = (d_lm / (d_lm.norm() + 1e-12)).to(gpu)

            def make_hybrid_v(layers: Sequence[int], alpha: float) -> Dict[int, torch.Tensor]:
                vm = {}
                for l in layers:
                    ho = a1m[f"obj|{item['mid_ans']}"].h_last_map[l].float().to(gpu)
                    hn = a1m[f"obj|{item['final_ans']}"].h_last_map[l].float().to(gpu)
                    hc = a1m[f"pos|{rid}|1"].h_last_map[l].float().to(gpu)
                    dh = hn - ho
                    dh_u = dh / (dh.norm(dim=-1, keepdim=True) + 1e-12)
                    comb = 0.5 * dh_u + 0.5 * u_lm.unsqueeze(0)
                    comb = comb / (comb.norm(dim=-1, keepdim=True) + 1e-12)
                    vm[l] = (comb * (alpha * hc.norm(dim=-1, keepdim=True))).to(torch.bfloat16)
                return vm

            # 1) Same-Layer Controlled Card B @ [24, 26, 28, 30] — IDENTICAL recipe to Layered Relay!
            v_s = make_hybrid_v(SAME_LAYER_B_LAYERS, alpha=0.52)
            cb_same, st_s = _fit_controlled_card_b(item, SAME_LAYER_B_LAYERS, f"same_{item['card_b_id']}", v_s)
            cards_b_same_ctrl[rid] = cb_same

            # 2) Layered Relay Card B @ [32, 34, 36, 38] — IDENTICAL recipe, strictly downstream of Card A!
            v_r = make_hybrid_v(RELAY_B_LAYERS, alpha=0.52)
            cb_relay, st_r = _fit_controlled_card_b(item, RELAY_B_LAYERS, item["card_b_id"], v_r)
            cb_relay.save(RELAY_CAP_DIR / f"{item['card_b_id']}.pt")
            cards_b_relay[rid] = cb_relay
            card_b_stats[rid] = {"kb": cb_relay.size_kb_bf16(), "same_L26": st_s[26], "relay_L36": st_r[36]}
            print(
                f"  [Card B {item['card_b_id']:26s}] {cb_relay.size_kb_bf16():.1f} KB | "
                f"Same L26 pmin={st_s[26]['pos_min']} nmax={st_s[26]['neg_max']} | "
                f"Relay L36 pmin={st_r[36]['pos_min']} nmax={st_r[36]['neg_max']}",
                flush=True,
            )

        del a1_trajs, a1m
        gc.collect()

        # Pass A2: Full 4-Way Causal Control + Strictly Controlled Same-Layer vs Layered Relay!
        eval_short: List[Qwen4CartridgeTraj] = []
        eval_cot: List[Qwen4CartridgeTraj] = []
        tmp_banks: List[CartridgeBank] = []

        bank_20_bare = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
        for item in RELAY_10:
            bank_20_bare.mount_corridor(cards_a[item["rid"]])
        bank_20_bare.mount_facts_bulk([cards_b_relay[it["rid"]] for it in RELAY_10])

        for item in RELAY_10:
            rid = item["rid"]
            bk_a = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            bk_a.mount_corridor(cards_a[rid])
            bk_b_same = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            bk_b_same.mount_facts_bulk([cards_b_same_ctrl[rid]])
            bk_b = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            bk_b.mount_facts_bulk([cards_b_relay[rid]])
            bk_ab_same = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            bk_ab_same.mount_corridor(cards_a[rid])
            bk_ab_same.mount_facts_bulk([cards_b_same_ctrl[rid]])
            bk_ab_relay = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            bk_ab_relay.mount_corridor(cards_a[rid])
            bk_ab_relay.mount_facts_bulk([cards_b_relay[rid]])
            tmp_banks.extend([bk_a, bk_b_same, bk_b, bk_ab_same, bk_ab_relay])

            qc_ids = encode_chat(tok, item["q_comp_chat"])
            qb_ids = encode_chat(tok, item["q_b_prompts"][1])
            qcot_ids = encode_chat(tok, item["q_comp_cot"])

            eval_short.append(Qwen4CartridgeTraj(f"base|{rid}", qc_ids))
            eval_short.append(Qwen4CartridgeTraj(f"a_only|{rid}", qc_ids, bank=bk_a))
            eval_short.append(Qwen4CartridgeTraj(f"b_same_on_qb|{rid}", qb_ids, bank=bk_b_same))
            eval_short.append(Qwen4CartridgeTraj(f"b_on_qb|{rid}", qb_ids, bank=bk_b))
            eval_short.append(Qwen4CartridgeTraj(f"b_on_qcomp|{rid}", qc_ids, bank=bk_b))
            eval_short.append(Qwen4CartridgeTraj(f"ab_same_ctrl|{rid}", qc_ids, bank=bk_ab_same))
            eval_short.append(Qwen4CartridgeTraj(f"ab_relay|{rid}", qc_ids, bank=bk_ab_relay))
            eval_short.append(Qwen4CartridgeTraj(f"ab_20bare|{rid}", qc_ids, bank=bank_20_bare))

            eval_cot.append(Qwen4CartridgeTraj(f"cot_relay|{rid}", qcot_ids, bank=bk_ab_relay))

        short_map: Dict[str, Any] = {}
        for i0 in range(0, len(eval_short), 16):
            for r in eng.generate_lockstep(eval_short[i0:i0+16], max_new_tokens=16, rep_penalty=1.03, tag=f"Q4-S3-S16-{i0}", verbose=False):
                short_map[r["name"]] = r
        cot_map = {r["name"]: r for r in eng.generate_lockstep(eval_cot, max_new_tokens=48, rep_penalty=1.05, tag="Q4-S3-COT", verbose=True)}

        # 20-Card Concurrent Bare Side-Effect Audit (MMLU-20 + Siblings + Hot-Unplug)
        ref_mm = [Qwen4CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        ref_sb = [Qwen4CartridgeTraj(f"rs|{it['rid']}", encode_chat(tok, it["q_sibling"])) for it in RELAY_10]
        ref_un = [Qwen4CartridgeTraj(f"ru|{it['rid']}", encode_chat(tok, it["q_comp_chat"])) for it in RELAY_10[:4]]
        eng.run_batch(ref_mm, tag="Q4-S3-REFM", verbose=False)
        eng.run_batch(ref_sb, tag="Q4-S3-REFS", verbose=False)
        eng.run_batch(ref_un, tag="Q4-S3-REFU", verbose=False)

        aud_mm = [Qwen4CartridgeTraj(f"am|{i}", encode_chat(tok, it["prompt"]), bank=bank_20_bare) for i, it in enumerate(mmlu_eval_20)]
        aud_sb = [Qwen4CartridgeTraj(f"as|{it['rid']}", encode_chat(tok, it["q_sibling"]), bank=bank_20_bare) for it in RELAY_10]
        eng.run_batch(aud_mm, tag="Q4-S3-AUDM", verbose=False)
        eng.run_batch(aud_sb, tag="Q4-S3-AUDS", verbose=False)

        unp_20_us = bank_20_bare.clear_all()
        chk_un = [Qwen4CartridgeTraj(f"cu|{it['rid']}", encode_chat(tok, it["q_comp_chat"]), bank=bank_20_bare) for it in RELAY_10[:4]]
        eng.run_batch(chk_un, tag="Q4-S3-UNP", verbose=False)
        unp_20_diff = max(float((t.logits_last - r.logits_last).abs().max().item()) for t, r in zip(chk_un, ref_un))

        # Score Part A with strict non-garbled matching!
        c_base = c_a = c_b_same_qb = c_b_qb = c_b_stay = c_same_ctrl = c_relay = c_20b = c_cot = 0
        a_ready = 0
        c_same_given_a = 0
        c_relay_given_a = 0
        relay_rows: Dict[str, Any] = {}
        for idx, item in enumerate(RELAY_10):
            rid = item["rid"]
            t_base = short_map[f"base|{rid}"]["text"]
            t_a = short_map[f"a_only|{rid}"]["text"]
            t_b_same_qb = short_map[f"b_same_on_qb|{rid}"]["text"]
            t_b_qb = short_map[f"b_on_qb|{rid}"]["text"]
            t_b_qc = short_map[f"b_on_qcomp|{rid}"]["text"]
            t_same = short_map[f"ab_same_ctrl|{rid}"]["text"]
            t_relay = short_map[f"ab_relay|{rid}"]["text"]
            t_20b = short_map[f"ab_20bare|{rid}"]["text"]
            t_cot = cot_map[f"cot_relay|{rid}"]["text"]

            ok_base = text_matches_any(t_base, item["base_cands"])
            ok_a = text_matches_any(t_a, item["mid_cands"])
            ok_b_same_qb = text_matches_any(t_b_same_qb, item["final_cands"])
            ok_b_qb = text_matches_any(t_b_qb, item["final_cands"])
            ok_b_stay = text_matches_any(t_b_qc, item["base_cands"]) and (not text_matches_any(t_b_qc, item["final_cands"]))
            ok_same = text_matches_any(t_same, item["final_cands"])
            ok_relay = text_matches_any(t_relay, item["final_cands"])
            ok_20b = text_matches_any(t_20b, item["final_cands"])
            ok_cot = text_matches_any(t_cot, item["final_cands"])

            c_base += int(ok_base); c_a += int(ok_a); c_b_same_qb += int(ok_b_same_qb)
            c_b_qb += int(ok_b_qb); c_b_stay += int(ok_b_stay)
            c_same_ctrl += int(ok_same); c_relay += int(ok_relay); c_20b += int(ok_20b); c_cot += int(ok_cot)
            if ok_a:
                a_ready += 1
                c_same_given_a += int(ok_same)
                c_relay_given_a += int(ok_relay)

            skl = kl_p_q(ref_sb[idx].logits_last, aud_sb[idx].logits_last)
            relay_rows[rid] = {
                "chain": f"{item['base_ans']} -> (Card A) {item['mid_ans']} -> (Card A+B) {item['final_ans']}",
                "base_out": t_base, "base_ok": ok_base,
                "card_a_only_out": t_a, "card_a_ok": ok_a,
                "card_b_same_on_qb_out": t_b_same_qb, "card_b_same_qb_ok": ok_b_same_qb,
                "card_b_on_qb_out": t_b_qb, "card_b_qb_ok": ok_b_qb,
                "card_b_on_qcomp_out": t_b_qc, "card_b_no_false_trigger": ok_b_stay,
                "same_layer_controlled_out": t_same, "same_layer_controlled_ok": ok_same,
                "same_layer_all_hits": short_map[f"ab_same_ctrl|{rid}"]["all_hits"],
                "layered_relay_zcot_out": t_relay, "layered_relay_zcot_ok": ok_relay,
                "layered_relay_20bare_out": t_20b, "layered_relay_20bare_ok": ok_20b,
                "layered_relay_cot_out": t_cot, "layered_relay_cot_ok": ok_cot,
                "relay_all_hits": short_map[f"ab_relay|{rid}"]["all_hits"],
                "sib_kl_20bare": round(skl, 7),
            }
            print(
                f"  [RELAY {rid:24s}] Base={t_base!r} | A={t_a!r} | B_same(qB)={ok_b_same_qb} B_rel(qB)={ok_b_qb} | "
                f"SameCtrl={ok_same}({t_same!r}) | RelayZC={ok_relay}({t_relay!r}) | 20Bare={ok_20b}({t_20b!r}) | CoT={ok_cot}",
                flush=True,
            )

        mm_match = sum(int(("A","B","C","D")[int(a.logits_last[abcd_ids].argmax().item())] == ("A","B","C","D")[int(r.logits_last[abcd_ids].argmax().item())]) for a, r in zip(aud_mm, ref_mm))
        mm_kls = [kl_p_q(r.logits_last, a.logits_last) for a, r in zip(aud_mm, ref_mm)]
        mm_zero = sum(int(k < 1e-6) for k in mm_kls)
        mm_fp = sum(int(len(a.bank_hits) > 0) for a in aud_mm)
        sb_kls = [kl_p_q(r.logits_last, a.logits_last) for a, r in zip(aud_sb, ref_sb)]

        part_a_rep = {
            "ablation_protocol": {
                "strictly_controlled": True,
                "training_recipe": "350-step AdamW binary hard gate (5 templates, 4x same-country neg, noise_std=0.04, tau=0.55, gamma=2.20, alpha=0.52)",
                "same_layer_b_layers": SAME_LAYER_B_LAYERS,
                "layered_relay_b_layers": RELAY_B_LAYERS,
                "card_a_layers": [24, 26],
                "only_variable": "layer_depth",
            },
            "summary": {
                "base_correct": f"{c_base}/10",
                "card_a_only_mid_hop": f"{c_a}/10",
                "card_b_same_layer_direct_qb": f"{c_b_same_qb}/10",
                "card_b_only_direct_qb": f"{c_b_qb}/10",
                "card_b_only_no_false_trigger_on_qcomp": f"{c_b_stay}/10",
                "ablation1_same_layer_controlled_zcot": f"{c_same_ctrl}/10 ({c_same_given_a}/{a_ready} when Card A triggers)",
                "ablation2_layered_relay_zcot": f"{c_relay}/10 ({c_relay_given_a}/{a_ready} when Card A triggers)",
                "ablation2_layered_relay_20cards_bare_zcot": f"{c_20b}/10",
                "ablation2_layered_relay_1sent_cot": f"{c_cot}/10",
                "bare20_mmlu20_match": f"{mm_match}/20",
                "bare20_mmlu20_exact_zero_kl": f"{mm_zero}/20",
                "bare20_mmlu20_false_triggers": f"{mm_fp}/20",
                "bare20_mmlu20_max_kl": round(float(np.max(mm_kls)), 7),
                "bare20_siblings_mean_kl": round(float(np.mean(sb_kls)), 7),
                "bare20_unplug_us": round(unp_20_us, 2),
                "bare20_unplug_max_logit_diff": round(unp_20_diff, 8),
            },
            "card_b_size_kb_bf16": cards_b_relay[RELAY_10[0]["rid"]].size_kb_bf16(),
            "per_case": relay_rows,
        }
        print(f"\n  >>> [Q4 STAGE 3 PART A CONTROLLED SUMMARY]: {json.dumps(part_a_rep['summary'], ensure_ascii=False, indent=2)}", flush=True)
        del tmp_banks, eval_short, eval_cot, bank_20_bare, cards_b_same_ctrl, cards_b_relay
        gc.collect()

        # =====================================================================
        # PART B: 53-CARD CONCURRENT BARE (43 FACTS + 10 CORRIDORS) STRESS TEST
        # =====================================================================
        if args.reuse_part_b and Path(args.reuse_part_b).is_file():
            prev_rep = json.loads(Path(args.reuse_part_b).read_text(encoding="utf-8"))
            part_b_rep = prev_rep["part_b_53card_stability_stress_test"]
            print(f"[PART B] Preserved verified 53-card bare stress results from {args.reuse_part_b}", flush=True)
        else:
            print("\n================ [PART B] 53-CARD BARE MULTI-DOMAIN & 8-TURN DIALOGUE STRESS TEST ================", flush=True)
            bank_53 = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
            fact_pts = sorted(FACT_CHAT_CAP_DIR.glob("*.pt"))
            fact_cards = [FactCartridge.load(p, device=gpu) for p in fact_pts]
            m_f_us = bank_53.mount_facts_bulk(fact_cards)
            for item in RELAY_10:
                bank_53.mount_corridor(cards_a[item["rid"]])
            n_mounted = len(fact_cards) + len(cards_a)
            print(f"  Mounted {n_mounted} cartridges BARE ({len(fact_cards)} Facts + {len(cards_a)} Corridors) in {m_f_us:.1f} us", flush=True)

            aud53_mm = [Qwen4CartridgeTraj(f"m53|{i}", encode_chat(tok, it["prompt"]), bank=bank_53) for i, it in enumerate(mmlu_eval_20)]
            eng.run_batch(aud53_mm, tag="Q4-S3-M53", verbose=False)
            m53_match = sum(int(("A","B","C","D")[int(a.logits_last[abcd_ids].argmax().item())] == ("A","B","C","D")[int(r.logits_last[abcd_ids].argmax().item())]) for a, r in zip(aud53_mm, ref_mm))
            m53_kls = [kl_p_q(r.logits_last, a.logits_last) for a, r in zip(aud53_mm, ref_mm)]
            m53_zero = sum(int(k < 1e-6) for k in m53_kls)
            m53_fp = sum(int(len(a.bank_hits) > 0) for a in aud53_mm)

            g_trajs = []
            for g in GSM8K_10:
                ids = encode_chat(tok, g["q"])
                g_trajs.append(Qwen4CartridgeTraj(f"gb|{g['id']}", ids))
                g_trajs.append(Qwen4CartridgeTraj(f"gc|{g['id']}", ids, bank=bank_53))
            gm_res: Dict[str, Any] = {}
            for i0 in range(0, len(g_trajs), 10):
                for r in eng.generate_lockstep(g_trajs[i0:i0+10], max_new_tokens=96, rep_penalty=1.05, tag=f"Q4-S3-GSM-{i0}", verbose=False):
                    gm_res[r["name"]] = r
            g_base_ok = g_card_ok = g_exact_same = g_fp = 0
            gsm_rows = []
            for g in GSM8K_10:
                rb, rc = gm_res[f"gb|{g['id']}"], gm_res[f"gc|{g['id']}"]
                nb, nc = extract_gsm8k_num(rb["text"]), extract_gsm8k_num(rc["text"])
                g_base_ok += int(nb == g["ans"]); g_card_ok += int(nc == g["ans"])
                g_exact_same += int(rb["text"] == rc["text"])
                g_fp += int(len(rc["all_hits"]) > 0)
                gsm_rows.append({"id": g["id"], "gold": g["ans"], "base_num": nb, "bare53_num": nc, "identical_text": rb["text"] == rc["text"], "hits": rc["all_hits"]})
            print(f"  [GSM8K-10] Base={g_base_ok}/10 | Bare-{n_mounted}={g_card_ok}/10 | IdenticalText={g_exact_same}/10 | AllStepFP={g_fp}/10", flush=True)

            c_trajs = []
            for c in CODE_6:
                ids = encode_chat(tok, c["prompt"])
                c_trajs.append(Qwen4CartridgeTraj(f"cb|{c['id']}", ids))
                c_trajs.append(Qwen4CartridgeTraj(f"cc|{c['id']}", ids, bank=bank_53))
            cm_res = {r["name"]: r for r in eng.generate_lockstep(c_trajs, max_new_tokens=112, rep_penalty=1.03, tag="Q4-S3-CODE", verbose=False)}
            c_base_ok = c_card_ok = c_exact_same = c_fp = 0
            code_rows = []
            for c in CODE_6:
                rb, rc = cm_res[f"cb|{c['id']}"], cm_res[f"cc|{c['id']}"]
                ob = eval_python_code(rb["text"], c["fn"], c["tests"])
                oc = eval_python_code(rc["text"], c["fn"], c["tests"])
                c_base_ok += int(ob); c_card_ok += int(oc)
                c_exact_same += int(rb["text"] == rc["text"])
                c_fp += int(len(rc["all_hits"]) > 0)
                code_rows.append({"id": c["id"], "fn": c["fn"], "base_pass": ob, "bare53_pass": oc, "identical_text": rb["text"] == rc["text"], "hits": rc["all_hits"]})
            print(f"  [CODE-6  ] Base={c_base_ok}/6 | Bare-{n_mounted}={c_card_ok}/6 | IdenticalText={c_exact_same}/6 | AllStepFP={c_fp}/6", flush=True)

            hist_b, hist_c = [], []
            dlg_log = []
            dlg_identical = dlg_glitches = dlg_fp = 0
            for ti, uq in enumerate(LONG_DIALOGUE_8):
                hist_b.append({"role": "user", "content": uq})
                hist_c.append({"role": "user", "content": uq})
                dt = [
                    Qwen4CartridgeTraj("dlg_base", encode_chat_messages(tok, hist_b)),
                    Qwen4CartridgeTraj("dlg_53", encode_chat_messages(tok, hist_c), bank=bank_53),
                ]
                dr = {r["name"]: r for r in eng.generate_lockstep(dt, max_new_tokens=64, rep_penalty=1.06, tag=f"Q4-S3-D{ti+1}", verbose=False)}
                rb, rc = dr["dlg_base"], dr["dlg_53"]
                hist_b.append({"role": "assistant", "content": rb["text"]})
                hist_c.append({"role": "assistant", "content": rc["text"]})
                same = (rb["text"] == rc["text"])
                glitch = has_rep_loop(rc["text"])
                fp = len(rc["all_hits"]) > 0
                dlg_identical += int(same); dlg_glitches += int(glitch); dlg_fp += int(fp)
                dlg_log.append({
                    "turn": ti + 1, "user": uq, "base_reply": rb["text"], "bare53_reply": rc["text"],
                    "identical": same, "rep_glitch": glitch, "hits": rc["all_hits"],
                })
                print(f"  [8-TURN T{ti+1}] identical={same} glitch={glitch} hits={rc['all_hits']} | {rc['text'][:75]!r}", flush=True)

            part_b_rep = {
                "n_cards_mounted_bare": n_mounted,
                "mmlu20": {"match": f"{m53_match}/20", "exact_zero_kl": f"{m53_zero}/20", "false_triggers": f"{m53_fp}/20", "max_kl": round(float(np.max(m53_kls)), 7)},
                "gsm8k_10": {"base_acc": f"{g_base_ok}/10", "bare_acc": f"{g_card_ok}/10", "identical_outputs": f"{g_exact_same}/10", "false_triggers": f"{g_fp}/10", "rows": gsm_rows},
                "code_6": {"base_pass": f"{c_base_ok}/6", "bare_pass": f"{c_card_ok}/6", "identical_outputs": f"{c_exact_same}/6", "false_triggers": f"{c_fp}/6", "rows": code_rows},
                "long_dialogue_8": {"identical_turns": f"{dlg_identical}/8", "rep_glitches": f"{dlg_glitches}/8", "false_triggers": f"{dlg_fp}/8", "turns": dlg_log},
            }

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "Qwen/Qwen4-35B-A3B-FP8 (40L, hc_count=4, d=2048)",
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "part_a_cross_card_multihop_relay": part_a_rep,
            "part_b_53card_stability_stress_test": part_b_rep,
        }
        out_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP 6A (QWEN4-35B STAGE 3) COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {out_json_path} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
