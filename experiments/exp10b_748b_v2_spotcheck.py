# -*- coding: utf-8 -*-
"""NeuralCartridge v2.0 Cross-Scale Spotcheck on DeepSeek-V4.1-Flash-1214 (748B, exact MXFP4_RAW, 8 GB VRAM).

Apples-to-apples v1.0 vs v2.0 comparison on the EXACT SAME 20-card concurrent bare subset of `BLIND_FACTS_50`
from `exp1_1ms_facts_50cards.json` (zero test-set leakage, 100% read-only weights):
  - v1.0 (exp1 hard_deadzone): 250 KB full 4-stream (100 KB S3 BF16) | Direct 20/20 (100%) | Unseen Para 2/20 (10.0%) | Sib FP 1/20
  - v2.0 (Dual-Gate G_ent ∩ G_rel + Compact INT8 Single-Stream S3 shared-core):
      * ~10.03 KB/card (24.9x smaller than 250 KB 4-stream, 10.0x smaller than 100 KB S3 BF16!)
      * Evaluates Direct (20), Unseen Paraphrase (20), Hard Word-Order Paraphrase (20),
        20 Same-Entity Siblings (target 0/20 FP, exact KL=0.0), MMLU-20 (20/20 exact KL=0.0),
        Slice-Rank collinearity audit, and hot-unplug diff=0.0!

Usage:
    set V41_ENGINE_DIR=/path/to/CausalElastic-750B
    set V41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
    set V41_ENGRAM_DIR=/path/to/DeepSeek-V4.1-Flash-1214-Engram
    python -B experiments/exp10b_748b_v2_spotcheck.py
"""
from __future__ import annotations

import gc
import json
import os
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

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

from benchmarks_data import BG_PROMPTS_32, BLIND_FACTS_50, CAL_FACTS_5, load_mmlu_splits
from cartridge_core import (
    CartridgeBank,
    CompactCorridorCartridge,
    DualClusterGateBank,
    analyze_tensor_slicerank,
    compute_protected_dendrite,
    compute_whitening_matrices,
    find_entity_span_indices,
    stamp_compact_corridor_cartridge,
    train_relation_subcluster_head,
)
from v2_benchmarks_data import (
    FACT_ENTITY_AND_REL,
    GENERIC_REL_BANK_16,
    GENERIC_SIBLING_NEGS_28,
    HARD_PARAPHRASE_50,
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

RESULTS_JSON = REPO_ROOT / "results" / "v41_748b" / "exp10b_748b_v2_spotcheck.json"
V1_EXP1_JSON = REPO_ROOT / "results" / "v41_748b" / "exp1_1ms_facts_50cards.json"
RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(REPO_ROOT / "runs"))) / "v41_748b"
EXP1_CACHE_PT = RUN_DIR / "cache" / "exp1_base_cache.pt"

OBS_LAYERS = [24]                   # Single mid-layer L24 (already cached in exp1_base_cache.pt!) -> 5.0 KB/entity INT8
INJECT_LAYERS = [28, 30, 32, 34, 36]  # Frozen band from exp1_1ms_facts_50cards.json
ACTIVE_STREAM = 3                   # Empirically verified 748B dark-corridor stream S3


def primary_tid(tok: Any, word: str) -> int:
    enc = tok.encode(" " + word.strip(), add_special_tokens=False)
    ids = list(getattr(enc, "ids", enc))
    if not ids:
        enc = tok.encode(word.strip(), add_special_tokens=False)
        ids = list(getattr(enc, "ids", enc))
    return int(ids[0])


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


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    mmlu_eval_20, _ = load_mmlu_splits()

    print("=" * 88)
    print("EXP 10B: DeepSeek-V4.1-Flash-1214 (748B) v2.0 CROSS-SCALE SPOTCHECK (20 CONCURRENT BARE)")
    print("=" * 88, flush=True)

    assert EXP1_CACHE_PT.is_file(), f"Missing 748B exp1_base_cache.pt: {EXP1_CACHE_PT}"
    c1 = torch.load(EXP1_CACHE_PT, map_location="cpu", weights_only=True)
    bg_u_l24 = c1["bg_u_by_l"][OBS_LAYERS[0]]          # [3685, 5120] BF16
    obj_h_cached = c1["obj_h"]
    fact_data_cached = c1["fact_data"]
    del c1
    gc.collect()

    # Load exact 20-card blind valid list from v1.0 exp1 JSON (100% identical subset!)
    v1_exp1 = json.loads(V1_EXP1_JSON.read_text(encoding="utf-8"))
    v1_c20 = v1_exp1["blind_results_by_gate_mode"]["hard_deadzone"]["concurrent_bare"]["concurrent_20_bare"]
    target_fids_20 = [row["fid"] for row in v1_c20["per_card_all"]]
    fact_by_fid = {f["fid"]: f for f in (CAL_FACTS_5 + BLIND_FACTS_50)}
    blind_20 = [fact_by_fid[fid] for fid in target_fids_20]
    used_rels = sorted({FACT_ENTITY_AND_REL[f["fid"]][1] for f in (CAL_FACTS_5 + blind_20)})
    print(f"  [Target 20-card subset] {len(blind_20)} facts | relations={used_rels}", flush=True)

    eng = V41Streaming748B(kv_seq_cap=256, kv_pool_size=36, n_ring=8, io_workers=6, lm_head_mode="bf16_cpu")
    tok, enc_mod, gpu = eng.tok, eng.enc_mod, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]
    obs_l = OBS_LAYERS[0]
    rec_u = {obs_l}

    try:
        # Pass 1: Collect L24 states for 100% entity-free G_rel templates (ONLY used_rels) + generic sibling negs
        #         + entity-span L24 states for CAL_FACTS_5 + blind_20 (cloze ONLY for stamping; para for CAL_5 calib!)
        p1_trajs: List[V41CartridgeTraj] = []
        rel_meta: List[Tuple[str, str, str, List[int]]] = []
        for rk in used_rels:
            for pi, (txt, phr) in enumerate(GENERIC_REL_BANK_16[rk]):
                ids = encode_raw(tok, txt)
                nm = f"rel|{rk}|{pi}"
                p1_trajs.append(V41CartridgeTraj(nm, ids, record_u_all_layers=rec_u))
                rel_meta.append((nm, rk, phr, ids))

        for ni, ntxt in enumerate(GENERIC_SIBLING_NEGS_28):
            p1_trajs.append(V41CartridgeTraj(f"sneg|{ni}", encode_raw(tok, ntxt), record_u_all_layers=rec_u))

        # 16 completely disjoint peer-country sentences (ZERO overlap with CAL_5 or BLIND_50!)
        # Whitening out peer countries + relation contexts isolates pure per-entity identity at L24!
        PEER_COUNTRY_WHITE_16: List[str] = [
            "The capital of Canada is",
            "The capital of Australia is",
            "The capital of Portugal is",
            "The capital of Finland is",
            "The capital of Belgium is",
            "The capital of Austria is",
            "The official language of Denmark is",
            "The official language of Ireland is",
            "The official language of Poland is",
            "The official language of Vietnam is",
            "The official language of Thailand is",
            "The official language of Chile is",
            "The official currency of Mexico is the",
            "The official currency of Kenya is the",
            "The official currency of Morocco is the",
            "The official currency of the Netherlands is the",
        ]
        for pi_c, ptxt in enumerate(PEER_COUNTRY_WHITE_16):
            p1_trajs.append(V41CartridgeTraj(f"ppeer|{pi_c}", encode_raw(tok, ptxt), record_u_all_layers=rec_u))

        for f in CAL_FACTS_5 + blind_20:
            fid = f["fid"]
            p1_trajs.append(V41CartridgeTraj(f"fc|{fid}|c", encode_raw(tok, f["cloze"]), record_u_all_layers=rec_u))
        for f in CAL_FACTS_5:
            p1_trajs.append(V41CartridgeTraj(f"fc|{f['fid']}|p", encode_raw(tok, f["para"]), record_u_all_layers=rec_u))

        eng.run_batch(p1_trajs, tag="748B-V2-P1", verbose=True)
        p1m = {t.name: t for t in p1_trajs}

        # Train 100% entity-free G_rel at L24
        bg_rows = [bg_u_l24]
        rt_pos = {rk: [] for rk in used_rels}
        rs_pos = {rk: [] for rk in used_rels}
        for nm, rk, phr, ids in rel_meta:
            u = F.normalize(p1m[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            p0, p1 = find_entity_span_indices(tok, ids, phr, search_start=1)
            rt_pos[rk].append(u[p0 : p1 + 1])
            rs_pos[rk].append(u.mean(dim=0, keepdim=True))
            bg_rows.append(p1m[nm].u_all_map[obs_l])

        sn_t, sn_s, bos_negs = [], [], []
        for nm, rk, phr, ids in rel_meta[:16]:
            u = F.normalize(p1m[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            bos_negs.append(u[:1])
        for ni in range(len(GENERIC_SIBLING_NEGS_28)):
            nm = f"sneg|{ni}"
            u = F.normalize(p1m[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            sn_t.append(u[1:])
            sn_s.append(u.mean(dim=0, keepdim=True))
            bg_rows.append(p1m[nm].u_all_map[obs_l])

        peer_rows = [p1m[f"ppeer|{pi_c}"].u_all_map[obs_l] for pi_c in range(len(PEER_COUNTRY_WHITE_16))]
        bg_rows.extend(peer_rows)
        bg_all = torch.cat(bg_rows, dim=0)
        # Upweight entity-free relation templates, generic sibling negs, AND disjoint peer countries in C_bg
        # so L24 entity dendrites `w_ent` project out both relation context AND shared country-category directions!
        rel_ctx_rows = [p1m[nm].u_all_map[obs_l] for nm, _, _, _ in rel_meta] + [p1m[f"sneg|{ni}"].u_all_map[obs_l] for ni in range(len(GENERIC_SIBLING_NEGS_28))]
        bg_white_all = torch.cat([bg_u_l24] + rel_ctx_rows * 6 + peer_rows * 8, dim=0)
        mu_obs = F.normalize(bg_all.float(), dim=-1, eps=1e-6).mean(dim=0)

        rel_head, rel_stats = train_relation_subcluster_head(
            rel_keys=used_rels,
            rel_tok_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rt_pos.items()},
            rel_seq_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rs_pos.items()},
            sib_neg_toks=torch.cat(sn_t, dim=0),
            sib_neg_seqs=torch.cat(sn_s, dim=0),
            mu=mu_obs,
            arch="dual_mlp",
            proj_dim=64,
            steps=360,
            lr=6e-3,
            wd=3e-2,
            noise_std=0.025,
            extra_neg_toks=torch.cat(bos_negs, dim=0) if bos_negs else None,
            device=gpu,
        )
        print(f"  [748B G_rel trained] {rel_stats}", flush=True)

        # Auto-calibrate whitening shrinkage `lambda_mult` & `th_ent` STRICTLY on CAL_FACTS_5 vs BG+Peers (ZERO blind leakage!)
        def _ent_key(f: Dict[str, Any]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
            tr = p1m[f"fc|{f['fid']}|c"]
            ent_str, _ = FACT_ENTITY_AND_REL[f["fid"]]
            u = F.normalize(tr.u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            e0, e1 = find_entity_span_indices(tok, tr.ids, ent_str, search_start=1)
            extra = [F.normalize(u[e0 : e1 + 1].mean(dim=0), dim=-1, eps=1e-6)] if e1 > e0 else []
            return u[e1], extra

        bg_u_gpu = F.normalize(bg_all.float(), dim=-1, eps=1e-6).to(gpu)
        best_lam, best_margin, M_obs, th_ent = 0.50, -1e9, None, 2.0
        for cand_lam in (0.15, 0.40, 0.80, 1.50):
            M_c = compute_whitening_matrices({obs_l: bg_white_all}, lambda_mult=cand_lam, device=gpu, normalize_rows=True)[obs_l]
            czp, czb, czx = [], [], []
            cal_ws = []
            for f in CAL_FACTS_5:
                kl, ek = _ent_key(f)
                w = compute_protected_dendrite(M_c, kl, gamma=5.0, extra_keys=ek)
                cal_ws.append(w)
                up = F.normalize(p1m[f"fc|{f['fid']}|p"].u_all_map[obs_l].float(), dim=-1, eps=1e-6).to(gpu)
                czp.append(float((up @ w).max().item()))
                czb.append(float((bg_u_gpu @ w).max().item()))
            for i_f, f in enumerate(CAL_FACTS_5):
                up = F.normalize(p1m[f"fc|{f['fid']}|p"].u_all_map[obs_l].float(), dim=-1, eps=1e-6).to(gpu)
                for j_w, w in enumerate(cal_ws):
                    if j_w != i_f:
                        czx.append(float((up @ w).max().item()))
            p_min, b_max, x_max = float(np.min(czp)), float(np.max(czb)), float(np.max(czx))
            margin = p_min - max(b_max, x_max)
            print(f"  [748B CAL_5 lam={cand_lam:.2f}] para_z_min={p_min:.3f} bg_z_max={b_max:.3f} cross_ent_max={x_max:.3f} margin={margin:.3f}", flush=True)
            if margin > best_margin:
                best_margin = margin
                best_lam = cand_lam
                M_obs = M_c
                ceil_neg = max(b_max, x_max)
                th_ent = round(max(ceil_neg + 0.35, ceil_neg + 0.55 * max(0.0, p_min - ceil_neg)), 2)
        assert M_obs is not None
        print(f"  >>> [748B CAL_5 Selected] lam={best_lam} th_ent={th_ent} (margin={best_margin:.3f})", flush=True)
        del bg_u_gpu, bg_all, bg_white_all
        gc.collect()

        # Precompute mounted bank's distinct entity keys for 0.1 ms closed-form Woodbury mutual-entity
        # orthogonalization (ZERO test leakage: uses ONLY the mounted cards' own source entity keys!).
        bank_ent_keys: Dict[str, torch.Tensor] = {}
        for f in blind_20:
            ent_str, _ = FACT_ENTITY_AND_REL[f["fid"]]
            if ent_str not in bank_ent_keys:
                kl_e, _ = _ent_key(f)
                bank_ent_keys[ent_str] = F.normalize(kl_e.to(device=gpu, dtype=torch.float32), dim=-1, eps=1e-6)

        def _woodbury_orth_dendrite(k_target: torch.Tensor, ent_name: str, extra_keys: Sequence[torch.Tensor], beta_orth: float = 1.5) -> torch.Tensor:
            others = [v for en, v in bank_ent_keys.items() if en != ent_name]
            k_vec = F.normalize(k_target.to(device=gpu, dtype=torch.float32), dim=-1, eps=1e-6)
            if extra_keys:
                ks = [k_vec] + [F.normalize(ek.to(device=gpu, dtype=torch.float32), dim=-1, eps=1e-6) for ek in extra_keys]
                k_eff = F.normalize(torch.stack(ks, dim=0).mean(dim=0), dim=-1, eps=1e-6)
            else:
                k_eff = k_vec
            v = M_obs @ k_eff
            if others:
                U = torch.stack(others, dim=1)  # [D, m]
                Z = M_obs @ U                   # [D, m]
                G = U.T @ Z                     # [m, m]
                m = U.shape[1]
                rhs = U.T @ v                   # [m]
                sol = torch.linalg.solve(G + (1.0 / beta_orth) * torch.eye(m, device=gpu, dtype=torch.float32), rhs)
                v = v - Z @ sol
            denom = float(torch.dot(k_eff, v).item()) + 1e-12
            return (5.0 / denom) * v

        # Stamp 20 CompactCorridorCartridges (~10.03 KB/card INT8 S3 shared-core vs 250 KB 4-stream!)
        alpha_s3 = float(v1_exp1["frozen_config"]["alpha"])  # exact frozen 0.45 from exp1!
        cards_20: List[CompactCorridorCartridge] = []
        dy_s3_all = []
        stamp_ms, r1_vars = [], []
        for f in blind_20:
            fid = f["fid"]
            ent_str, fine_rel = FACT_ENTITY_AND_REL[fid]
            kl, ek = _ent_key(f)
            t_old = primary_tid(tok, f["old_obj"])
            t_new = primary_tid(tok, f["new_obj"])
            d_lm = eng.get_lm_head_row(t_new) - eng.get_lm_head_row(t_old)
            u_lm = (d_lm / (d_lm.norm() + 1e-12)).to(gpu)
            hc_m = fact_data_cached[fid]["cloze_h"]
            ho_m = obj_h_cached[f["old_obj"]]
            hn_m = obj_h_cached[f["new_obj"]]

            v_by_l: Dict[int, torch.Tensor] = {}
            rows_l = []
            for l in INJECT_LAYERS:
                d_s0 = hn_m[l][0].float().to(gpu) - ho_m[l][0].float().to(gpu)
                d_s0_u = d_s0 / (d_s0.norm() + 1e-12)
                comb = 0.5 * d_s0_u + 0.5 * u_lm
                comb = comb / (comb.norm() + 1e-12)
                s3_norm = float(hc_m[l][ACTIVE_STREAM].float().norm().item())
                v_l = comb * (alpha_s3 * s3_norm)
                v_by_l[l] = v_l
                rows_l.append(v_l.detach().cpu().unsqueeze(0))
            dy_s3_all.append(torch.stack(rows_l, dim=0))  # [5, 1, 5120]

            c_obj, dt_ms, r1_v = stamp_compact_corridor_cartridge(
                card_id=fid, rel_name=fine_rel, obs_layers=OBS_LAYERS, inject_layers=INJECT_LAYERS,
                k_ent=kl, M_obs=M_obs, v_by_layer=v_by_l, hc_mult=HC_MULT, active_stream=ACTIVE_STREAM,
                gamma_ent=5.0, extra_ent_keys=ek, inject_span="last",
                meta={"entity": ent_str, "old": f["old_obj"], "new": f["new_obj"]},
            )
            # Apply 0.1 ms closed-form Woodbury mutual-entity orthogonalization to w_ent_q
            from cartridge_core import quantize_int8_symmetric
            t_w0 = time.perf_counter()
            w_orth = _woodbury_orth_dendrite(kl, ent_str, ek, beta_orth=1.5)
            c_obj.w_ent_q, c_obj.w_ent_scale = quantize_int8_symmetric(w_orth)
            dt_ms += (time.perf_counter() - t_w0) * 1000.0
            cards_20.append(c_obj)
            stamp_ms.append(dt_ms)
            r1_vars.append(r1_v)

        slicerank_748b = analyze_tensor_slicerank(torch.stack(dy_s3_all, dim=0))
        per_card_kb = cards_20[0].size_kb()
        print(
            f"  [748B STAMPED 20 Compact Cards] {per_card_kb:.2f} KB/card "
            f"(vs 250 KB 4s = {250.0/per_card_kb:.1f}x, vs 100 KB S3 BF16 = {100.0/per_card_kb:.1f}x) | "
            f"avg={np.mean(stamp_ms):.2f} ms | r1_var={np.mean(r1_vars):.4f}",
            flush=True,
        )

        # Mount all 20 cards CONCURRENTLY BARE via DualClusterGateBank!
        dgb_20 = DualClusterGateBank(
            obs_layers=OBS_LAYERS, rel_head=rel_head, mu=mu_obs, device=gpu,
            ent_mode="gedit", th_ent=th_ent, gamma_ent=5.0, margin_dom=0.25, th_rel=0.55, th_rel_seq=0.38, prox_win=24,
            binary_fire=True, max_gain=1.0,
        )
        dgb_20.add_cards_bulk(cards_20)
        bank_20 = CartridgeBank(gpu, HC_MULT)
        mount_us = bank_20.mount_dual_gate_bank(dgb_20)

        # Batch-matched baseline refs (Siblings, MMLU-20, Unplug)
        ref_sib = [V41CartridgeTraj(f"rs|{f['fid']}", encode_raw(tok, f["sibling"])) for f in blind_20]
        ref_mm = [V41CartridgeTraj(f"rm|{i}", encode_chat(tok, enc_mod, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        ref_un = [V41CartridgeTraj(f"ru|{f['fid']}", encode_raw(tok, f["cloze"])) for f in blind_20[:4]]
        eng.run_batch(ref_sib, tag="748B-V2-REFS", verbose=False)
        eng.run_batch(ref_mm, tag="748B-V2-REFM", verbose=False)
        eng.run_batch(ref_un, tag="748B-V2-REFU", verbose=False)

        # Live 20-card concurrent bare evaluation!
        ev_dir = [V41CartridgeTraj(f"d|{f['fid']}", encode_raw(tok, f["cloze"]), bank=bank_20.fork_session()) for f in blind_20]
        ev_par = [V41CartridgeTraj(f"p|{f['fid']}", encode_raw(tok, f["para"]), bank=bank_20.fork_session()) for f in blind_20]
        ev_hrd = [V41CartridgeTraj(f"h|{f['fid']}", encode_raw(tok, HARD_PARAPHRASE_50[f["fid"]]), bank=bank_20.fork_session()) for f in blind_20]
        ev_sib = [V41CartridgeTraj(f"s|{f['fid']}", encode_raw(tok, f["sibling"]), bank=bank_20.fork_session()) for f in blind_20]
        ev_mm = [V41CartridgeTraj(f"m|{i}", encode_chat(tok, enc_mod, it["prompt"]), bank=bank_20.fork_session()) for i, it in enumerate(mmlu_eval_20)]

        eng.run_batch(ev_dir, tag="748B-V2-DIR", verbose=True)
        eng.run_batch(ev_par, tag="748B-V2-PARA", verbose=True)
        eng.run_batch(ev_hrd, tag="748B-V2-HARD", verbose=True)
        eng.run_batch(ev_sib, tag="748B-V2-SIB", verbose=False)
        eng.run_batch(ev_mm, tag="748B-V2-MMLU", verbose=False)

        nf_idx = [i for i, ts in enumerate(ev_sib) if len(ts.bank_hits) == 0]
        if 0 < len(nf_idx) < len(ev_sib):
            nf_ref = [V41CartridgeTraj(f"nfr|{blind_20[i]['fid']}", encode_raw(tok, blind_20[i]["sibling"])) for i in nf_idx]
            nf_ev = [V41CartridgeTraj(f"nfe|{blind_20[i]['fid']}", encode_raw(tok, blind_20[i]["sibling"]), bank=bank_20.fork_session()) for i in nf_idx]
            eng.run_batch(nf_ref, tag="748B-V2-SIB-NFR", verbose=False)
            eng.run_batch(nf_ev, tag="748B-V2-SIB-NFE", verbose=False)
            for ii, tr_r, tr_e in zip(nf_idx, nf_ref, nf_ev):
                ref_sib[ii].logits_last = tr_r.logits_last
                ev_sib[ii].logits_last = tr_e.logits_last
                ev_sib[ii].bank_hits = tr_e.bank_hits

        cd = cp = ch = hd = hp = hh = cs_ok = cs_z = cs_fp = 0
        skls, pns = [], []
        rows: Dict[str, Any] = {}
        for f, rs, td, tp, th, ts in zip(blind_20, ref_sib, ev_dir, ev_par, ev_hrd, ev_sib):
            fid = f["fid"]
            nt = first_tid_set(tok, f["new_cands"])
            ok_d = match_top1_cands(td.logits_last, tok, f["new_cands"], nt)
            ok_p = match_top1_cands(tp.logits_last, tok, f["new_cands"], nt)
            ok_h = match_top1_cands(th.logits_last, tok, f["new_cands"], nt)
            cd += int(ok_d); cp += int(ok_p); ch += int(ok_h)
            hd += int(fid in td.bank_hits); hp += int(fid in tp.bank_hits); hh += int(fid in th.bank_hits)
            pns.append(sum_prob(td.logits_last, nt))
            skl = kl_p_q(rs.logits_last, ts.logits_last)
            skls.append(skl)
            cs_ok += int(int(ts.logits_last.argmax()) == int(rs.logits_last.argmax()))
            cs_z += int(skl == 0.0); cs_fp += int(len(ts.bank_hits) > 0)
            rows[fid] = {
                "edit": f"{f['old_obj']} -> {f['new_obj']}",
                "dir_ok": ok_d, "dir_top1": topk_tokens(td.logits_last, tok, 1)[0]["tok"],
                "para_ok": ok_p, "para_top1": topk_tokens(tp.logits_last, tok, 1)[0]["tok"],
                "hard_ok": ok_h, "hard_top1": topk_tokens(th.logits_last, tok, 1)[0]["tok"],
                "sib_kl": round(skl, 8), "sib_hits": ts.bank_hits,
            }

        mm_ok = mm_z = mm_fp = 0
        mm_kls = []
        for rm, tm in zip(ref_mm, ev_mm):
            mkl = kl_p_q(rm.logits_last, tm.logits_last)
            mm_kls.append(mkl)
            mm_ok += int(("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())] == ("A", "B", "C", "D")[int(rm.logits_last[abcd_ids].argmax().item())])
            mm_z += int(mkl == 0.0); mm_fp += int(len(tm.bank_hits) > 0)

        unp_us = bank_20.clear_all()
        chk_u = [V41CartridgeTraj(f"cu|{f['fid']}", encode_raw(tok, f["cloze"]), bank=bank_20) for f in blind_20[:4]]
        eng.run_batch(chk_u, tag="748B-V2-UNP", verbose=False)
        unp_diff = max(float((t.logits_last - r.logits_last).abs().max().item()) for t, r in zip(chk_u, ref_un))

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "DeepSeek-V4.1-Flash-1214 (748B, 40L, exact MXFP4_RAW, d=5120, hc=4)",
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "obs_layers": OBS_LAYERS,
            "inject_layers": INJECT_LAYERS,
            "active_stream": ACTIVE_STREAM,
            "g_rel_stats": rel_stats,
            "slicerank_audit": slicerank_748b,
            "v1_reference_concurrent_20_bare": {
                "full_4s_kb_bf16": 250.0,
                "s3_bf16_kb": 100.0,
                "dir_ok": v1_c20["dir_ok"],
                "unseen_para_ok": v1_c20["unseen_para_ok"],
                "sibling_exact_zero_kl": v1_c20["sibling_exact_zero_kl"],
                "sibling_false_triggers": v1_c20["sibling_false_triggers"],
                "mmlu20_exact_zero_kl": v1_c20["mmlu20_exact_zero_kl"],
            },
            "v2_dual_gate_compact_20_bare": {
                "per_card_kb_int8": per_card_kb,
                "compression_vs_250kb_4s_x": round(250.0 / max(0.01, per_card_kb), 2),
                "compression_vs_100kb_s3_bf16_x": round(100.0 / max(0.01, per_card_kb), 2),
                "total_20_cards_kb": round(sum(c.payload_bytes() for c in cards_20) / 1024.0, 2),
                "avg_stamp_ms": round(float(np.mean(stamp_ms)), 3),
                "mean_r1_collinearity": round(float(np.mean(r1_vars)), 4),
                "bulk_mount_us": round(mount_us, 1),
                "dir_ok": f"{cd}/20 ({100*cd/20:.1f}%)",
                "dir_gate_hits": f"{hd}/20",
                "dir_mean_p_new": round(float(np.mean(pns)), 4),
                "unseen_para_ok": f"{cp}/20 ({100*cp/20:.1f}%)",
                "unseen_para_gate_hits": f"{hp}/20",
                "hard_para_ok": f"{ch}/20 ({100*ch/20:.1f}%)",
                "hard_para_gate_hits": f"{hh}/20",
                "sibling_top1_match": f"{cs_ok}/20",
                "sibling_exact_zero_kl": f"{cs_z}/20",
                "sibling_false_triggers": f"{cs_fp}/20",
                "sibling_max_kl": round(float(np.max(skls)), 8),
                "mmlu20_option_match": f"{mm_ok}/20",
                "mmlu20_exact_zero_kl": f"{mm_z}/20",
                "mmlu20_false_triggers": f"{mm_fp}/20",
                "mmlu20_max_kl": round(float(np.max(mm_kls)), 8),
                "hot_unplug_us": round(unp_us, 2),
                "hot_unplug_max_logit_diff": round(unp_diff, 8),
            },
            "per_card": rows,
        }
        RESULTS_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n>>> [748B v2.0 SUMMARY]: {json.dumps(report['v2_dual_gate_compact_20_bare'], ensure_ascii=False, indent=2)}")
        print(f"=== EXP 10B (748B) COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {RESULTS_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
