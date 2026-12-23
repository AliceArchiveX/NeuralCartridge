# -*- coding: utf-8 -*-
"""Public 0.5B Apples-to-Apples Baseline Comparison (Deterministic, Reproducible in ~20s on any GPU/CPU).

Compares ways of injecting 3 brand-new fictional facts into frozen `Qwen/Qwen2.5-0.5B-Instruct`:
  1. Base Model (unmodified)
  2. System Prompt Injection (~45 extra prompt tokens every turn; zero training)
  3. Rank-4 LoRA on `o_proj` across 5 late layers (`70.0 KB BF16`; 24-step AdamW, fixed seed=42,
     evaluated at both gentle `lr=5e-4` and standard `lr=1e-3`, no deadzone gate)
  4. NeuralCartridge v2.0 Dual-Gate INT8 (`1.78 KB / fact`; closed-form millisecond stamp, hard deadzone)

Reports Direct, Unseen Paraphrase, Hard-Paraphrase, Same-Entity Sibling KL, Unrelated Control KL,
extra prompt tokens, per-fact storage, build time, and hot-unplug verification.

Usage:
    python -B scripts/compare_05b_baselines.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks_data import BG_PROMPTS_32
from cartridge_core import (
    CartridgeBank,
    DualClusterGateBank,
    compute_whitening_matrices,
    find_entity_span_indices,
    stamp_compact_corridor_cartridge,
    train_relation_subcluster_head,
)
from quickstart_small_model import (
    CAL_ANCHORS,
    CONTROL_FACTS_3,
    GENERIC_REL_BANK_3,
    GENERIC_SIB_NEGS_12,
    NEW_FACTS_3,
    SmallModelCartridgeHarness,
    _cuda_bf16_supported,
    _find_user_span,
    _load_causal_lm,
    encode_chat_q,
    encode_prompt,
    kl_p_q,
    select_device,
)


def _encode_chat_with_sys(tok: Any, sys_prompt: str, user_text: str) -> torch.Tensor:
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return torch.tensor([tok.encode(s, add_special_tokens=False)], dtype=torch.long)


def _eval_battery(
    harness: SmallModelCartridgeHarness,
    tok: Any,
    base_sib_lg: Dict[str, torch.Tensor],
    base_ctrl_lg: Dict[str, torch.Tensor],
    bank: Any = None,
    sys_prompt: str = "",
) -> Dict[str, Any]:
    dir_ok = para_ok = hard_ok = 0
    sib_kls: List[float] = []
    ctrl_kls: List[float] = []
    ctrl_ok = 0

    def _enc_cloze(stem: str) -> torch.Tensor:
        body = (
            "Complete the following sentence with ONLY the single next word or name "
            f"(no punctuation, no explanation):\n{stem}"
        )
        return _encode_chat_with_sys(tok, sys_prompt, body) if sys_prompt else encode_prompt(tok, stem, use_chat=True)

    def _enc_q(q: str) -> torch.Tensor:
        body = f"{q} Answer with ONLY the single name or word."
        return _encode_chat_with_sys(tok, sys_prompt, body) if sys_prompt else encode_chat_q(tok, q)

    for f in NEW_FACTS_3:
        tgt = f["target"].lower()
        t_dir, _, _ = harness.generate_short(_enc_cloze(f["stem"]), tok, bank=bank, max_new_tokens=6)
        t_par, _, _ = harness.generate_short(_enc_q(f["para"]), tok, bank=bank, max_new_tokens=6)
        t_hrd, _, _ = harness.generate_short(_enc_q(f["hard_para"]), tok, bank=bank, max_new_tokens=6)
        dir_ok += int(tgt in t_dir.lower())
        para_ok += int(tgt in t_par.lower())
        hard_ok += int(tgt in t_hrd.lower())

        _, lg_sib, _ = harness.generate_short(_enc_q(f["sibling"]), tok, bank=bank, max_new_tokens=6)
        sib_kls.append(kl_p_q(base_sib_lg[f["cid"]], lg_sib))

    for c in CONTROL_FACTS_3:
        t_c, lg_c, _ = harness.generate_short(_enc_cloze(c["stem"]), tok, bank=bank, max_new_tokens=6)
        ctrl_ok += int(c["expected"].lower() in t_c.lower())
        ctrl_kls.append(kl_p_q(base_ctrl_lg[c["cid"]], lg_c))

    return {
        "direct": f"{dir_ok}/{len(NEW_FACTS_3)}",
        "unseen_para": f"{para_ok}/{len(NEW_FACTS_3)}",
        "hard_para": f"{hard_ok}/{len(NEW_FACTS_3)}",
        "control_acc": f"{ctrl_ok}/{len(CONTROL_FACTS_3)}",
        "sibling_exact_zero_kl": f"{sum(k == 0.0 for k in sib_kls)}/{len(sib_kls)}",
        "sibling_max_kl": round(max(sib_kls), 6),
        "control_exact_zero_kl": f"{sum(k == 0.0 for k in ctrl_kls)}/{len(ctrl_kls)}",
        "control_max_kl": round(max(ctrl_kls), 6),
    }


def _train_rank4_lora_oproj(
    model: nn.Module,
    tok: Any,
    dev: torch.device,
    layers: List[int],
    rank: int = 4,
    steps: int = 24,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], float, float]:
    """Train a deterministic minimal rank-4 LoRA on `self_attn.o_proj` across `layers` (frozen base weights)."""
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    t0 = time.perf_counter()
    d_model = int(model.config.hidden_size)
    orig_req = [(p, bool(p.requires_grad)) for p in model.parameters()]
    for p, _ in orig_req:
        p.requires_grad_(False)

    lora_A = nn.ParameterDict()
    lora_B = nn.ParameterDict()
    for l in layers:
        k = str(l)
        a = nn.Parameter(torch.randn(rank, d_model, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_model)))
        b = nn.Parameter(torch.zeros(d_model, rank, device=dev, dtype=torch.float32))
        lora_A[k] = a
        lora_B[k] = b

    eos_raw = tok.eos_token_id
    if isinstance(eos_raw, (list, tuple)):
        eos_id = int(eos_raw[0]) if eos_raw and eos_raw[0] is not None else 0
    else:
        eos_id = int(eos_raw) if eos_raw is not None else 0
    encoded = []
    for f in NEW_FACTS_3:
        p_ids = encode_prompt(tok, f["stem"], use_chat=True)[0].tolist()
        a_ids = tok.encode(f["target"], add_special_tokens=False) + [int(eos_id)]
        encoded.append((
            torch.tensor([p_ids + a_ids], dtype=torch.long, device=dev),
            torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long, device=dev),
        ))

    hooks = []
    def _mk_hook(li: int):
        ks = str(li)
        def _h(_m, inp, out):
            x = inp[0].float()
            delta = F.linear(F.linear(x, lora_A[ks]), lora_B[ks])
            return (out.float() + delta).to(out.dtype)
        return _h

    try:
        for li in layers:
            hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_hook(_mk_hook(li)))
        opt = torch.optim.AdamW(list(lora_A.parameters()) + list(lora_B.parameters()), lr=lr, weight_decay=0.01)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for ids_t, lbl_t in encoded:
                out = model(input_ids=ids_t, use_cache=False)
                loss = F.cross_entropy(
                    out.logits[:, :-1, :].float().reshape(-1, out.logits.shape[-1]),
                    lbl_t[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                (loss / float(len(encoded))).backward()
            opt.step()
    finally:
        for hk in hooks:
            hk.remove()
        for p, r in orig_req:
            p.requires_grad_(r)

    train_ms = (time.perf_counter() - t0) * 1000.0
    weights = {l: (lora_A[str(l)].detach().clone(), lora_B[str(l)].detach().clone()) for l in layers}
    size_kb_bf16 = round(len(layers) * 2 * d_model * rank * 2 / 1024.0, 2)
    return weights, round(train_ms, 1), size_kb_bf16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-json", default="", help="Optional path to save JSON report (omit to avoid modifying repo files).")
    args = ap.parse_args()

    dev = select_device(args.device)
    # Use BF16 on Ampere+ CUDA; use FP32 on T4 (avoids unscaled FP16 LoRA backward instability), MPS & CPU
    dt = torch.bfloat16 if (dev.type == "cuda" and _cuda_bf16_supported()) else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    mod = _load_causal_lm(args.model, dt).to(dev).eval()
    harness = SmallModelCartridgeHarness(mod, dev)

    n_layers = int(mod.config.num_hidden_layers)
    obs_l = max(1, int(round(n_layers * 0.55)))
    inj_layers = list(range(max(obs_l + 2, n_layers - 5), n_layers))

    # 0. Base reference logits (controls, siblings, AND target facts for true hot-unplug check!)
    base_new_lg = {f["cid"]: harness.forward_last_logits(encode_prompt(tok, f["stem"], True))[0] for f in NEW_FACTS_3}
    base_sib_lg = {f["cid"]: harness.forward_last_logits(encode_chat_q(tok, f["sibling"]))[0] for f in NEW_FACTS_3}
    base_ctrl_lg = {c["cid"]: harness.forward_last_logits(encode_prompt(tok, c["stem"], True))[0] for c in CONTROL_FACTS_3}
    res_base = _eval_battery(harness, tok, base_sib_lg, base_ctrl_lg, bank=None, sys_prompt="")

    # 1. System Prompt Baseline
    sys_prompt = (
        "Use these authoritative updated facts when asked:\n"
        "- The capital city of Mars Colony Alpha is Nova.\n"
        "- The codename of Starliner Project Helios is Atlas.\n"
        "- The official currency of the Pelagic Basin Federation is Silver."
    )
    sys_extra_toks = len(tok.encode(sys_prompt, add_special_tokens=False))
    res_sys = _eval_battery(harness, tok, base_sib_lg, base_ctrl_lg, bank=None, sys_prompt=sys_prompt)

    # 2. Rank-4 LoRA Baselines (deterministic seed=42, same 5 injection layers, both gentle lr=5e-4 & standard lr=1e-3)
    def _eval_lora_lr(lr_val: float) -> Tuple[Dict[str, Any], float, float]:
        lw, lms, lkb = _train_rank4_lora_oproj(mod, tok, dev, inj_layers, rank=4, steps=24, lr=lr_val, seed=42)
        lhooks = []
        for li, (wA, wB) in lw.items():
            def _mk_inf(a_t=wA, b_t=wB):
                def _h(_m, inp, out):
                    x = inp[0].float()
                    return (out.float() + F.linear(F.linear(x, a_t), b_t)).to(out.dtype)
                return _h
            lhooks.append(mod.model.layers[li].self_attn.o_proj.register_forward_hook(_mk_inf()))
        try:
            r_l = _eval_battery(harness, tok, base_sib_lg, base_ctrl_lg, bank=None, sys_prompt="")
        finally:
            for hk in lhooks:
                hk.remove()
        return r_l, lms, lkb

    res_lora_5e4, lora_ms_5e4, lora_kb = _eval_lora_lr(5e-4)
    res_lora_1e3, lora_ms_1e3, _ = _eval_lora_lr(1e-3)

    # 3. NeuralCartridge v2.0 Dual-Gate INT8 (one-time shared G_rel + M_obs setup, then 1.78 KB / closed-form ms per fact)
    t_setup0 = time.perf_counter()
    bg_obs: List[torch.Tensor] = []
    for bp in BG_PROMPTS_32[:16]:
        bg_obs.append(harness.forward_last_logits(encode_prompt(tok, bp, use_chat=False), rec_all=[obs_l])[1][obs_l])
    for ca in CAL_ANCHORS:
        bg_obs.append(harness.forward_last_logits(encode_prompt(tok, ca, use_chat=True), rec_all=[obs_l])[1][obs_l])
    rel_tok_pos = {rk: [] for rk in GENERIC_REL_BANK_3}
    rel_seq_pos = {rk: [] for rk in GENERIC_REL_BANK_3}
    for rk, pairs in GENERIC_REL_BANK_3.items():
        for txt, phr in pairs:
            iq = encode_chat_q(tok, txt); il = iq[0].tolist()
            u = F.normalize(harness.forward_last_logits(iq, rec_all=[obs_l])[1][obs_l], dim=-1, eps=1e-6)
            us, ue = _find_user_span(tok, il); p0, p1 = find_entity_span_indices(tok, il, phr, us, ue)
            rel_tok_pos[rk].append(u[p0 : p1 + 1]); rel_seq_pos[rk].append(u.mean(0, keepdim=True)); bg_obs.append(u)
    sib_neg_t, sib_neg_s = [], []
    for nt in GENERIC_SIB_NEGS_12:
        iq = encode_chat_q(tok, nt); il = iq[0].tolist()
        u = F.normalize(harness.forward_last_logits(iq, rec_all=[obs_l])[1][obs_l], dim=-1, eps=1e-6)
        us, ue = _find_user_span(tok, il); sib_neg_t.append(u[us:ue]); sib_neg_s.append(u.mean(0, keepdim=True)); bg_obs.append(u)
    bg_all = torch.cat(bg_obs, dim=0)
    mu_obs = F.normalize(bg_all.float(), dim=-1, eps=1e-6).mean(dim=0)
    M_obs = compute_whitening_matrices({obs_l: bg_all}, lambda_mult=0.04, device=dev, normalize_rows=True)[obs_l]
    g_rel, g_rel_stats = train_relation_subcluster_head(
        list(GENERIC_REL_BANK_3.keys()),
        {k: torch.cat(v, 0) for k, v in rel_tok_pos.items()},
        {k: torch.cat(v, 0) for k, v in rel_seq_pos.items()},
        torch.cat(sib_neg_t, 0),
        torch.cat(sib_neg_s, 0),
        mu_obs,
        arch="shared_bottleneck",
        proj_dim=8,
        steps=260,
        device=dev,
        quantize_roundtrip=True,
    )
    one_time_setup_ms = round((time.perf_counter() - t_setup0) * 1000.0, 1)
    g_rel_train_ms = round(float(g_rel_stats.get("train_sec", 0.0)) * 1000.0, 1)
    cards = []
    stamp_ms_list = []
    for f in NEW_FACTS_3:
        ids = encode_prompt(tok, f["stem"], use_chat=True); il = ids[0].tolist()
        lg_b, ha_s, hc, _ = harness.forward_last_logits(ids, rec_all=[obs_l], rec_last=inj_layers)
        us, ue = _find_user_span(tok, il); e0, e1 = find_entity_span_indices(tok, il, f["entity"], us, ue)
        u_s = F.normalize(ha_s[obs_l].float(), dim=-1, eps=1e-6)
        k_ent = u_s[e1]
        extra_k = [F.normalize(u_s[e0 : e1 + 1].mean(0), dim=-1, eps=1e-6)] if e1 > e0 else []
        t_old = int(lg_b.argmax().item())
        t_new = int((tok.encode(f["target"], add_special_tokens=False) or tok.encode(" " + f["target"], add_special_tokens=False))[0])
        u_lm = F.normalize(harness.get_lm_head_row(t_new) - harness.get_lm_head_row(t_old), dim=-1, eps=1e-6).to(dev)
        _, _, hn_t, _ = harness.forward_last_logits(encode_prompt(tok, f"The answer is {f['target']}", use_chat=False), rec_last=inj_layers)
        old_s = tok.decode([t_old]).strip() or "Unknown"
        _, _, ho_t, _ = harness.forward_last_logits(encode_prompt(tok, f"The answer is {old_s}", use_chat=False), rec_last=inj_layers)
        v_map = {
            l: F.normalize(0.45 * F.normalize((hn_t[l] - ho_t[l]).to(dev), dim=-1, eps=1e-6) + 0.55 * u_lm, dim=-1, eps=1e-6) * (0.45 * hc[l].to(dev).norm())
            for l in inj_layers
        }
        c, ms, _ = stamp_compact_corridor_cartridge(
            f["cid"], f["rel"], [obs_l], inj_layers, k_ent, M_obs, v_map,
            hc_mult=1, active_stream=0, extra_ent_keys=extra_k, inject_span="last",
        )
        cards.append(c); stamp_ms_list.append(ms)

    dgb = DualClusterGateBank([obs_l], g_rel, mu_obs, dev, th_ent=2.45, th_rel=0.50, th_rel_seq=0.25, decode_decay=())
    dgb.add_cards_bulk(cards)
    bank = CartridgeBank(dev, hc_mult=1)
    bank.mount_dual_gate_bank(dgb)
    res_nc = _eval_battery(harness, tok, base_sib_lg, base_ctrl_lg, bank=bank, sys_prompt="")
    unplug_us = bank.clear_all()
    unplug_diff = max(
        float((harness.forward_last_logits(encode_prompt(tok, f["stem"], True), bank=bank)[0] - base_new_lg[f["cid"]]).abs().max().item())
        for f in NEW_FACTS_3
    )
    shared_g_rel_kb = round(
        sum(int(t.numel() * t.element_size()) for t in g_rel.export_quantized_state()["tensors"].values()) / 1024.0,
        2,
    )
    total_3facts_payload_kb = round(sum(c.size_kb() for c in cards) + shared_g_rel_kb, 2)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": args.model,
        "device": str(dev),
        "dtype": str(dt),
        "methods": {
            "base": {
                "extra_prompt_tokens": 0, "storage_kb": 0.0, "build_ms": 0.0, "backprop_per_fact": False,
                **res_base,
            },
            "system_prompt": {
                "extra_prompt_tokens": sys_extra_toks, "storage_kb": round(len(sys_prompt.encode("utf-8")) / 1024.0, 2),
                "build_ms": 0.0, "backprop_per_fact": False,
                **res_sys,
            },
            "lora_rank4_oproj_5L_lr5e4": {
                "seed": 42, "lr": 5e-4, "steps": 24,
                "extra_prompt_tokens": 0, "storage_kb_bf16": lora_kb, "build_ms": lora_ms_5e4, "backprop_per_fact": True,
                **res_lora_5e4,
            },
            "lora_rank4_oproj_5L_lr1e3": {
                "seed": 42, "lr": 1e-3, "steps": 24,
                "extra_prompt_tokens": 0, "storage_kb_bf16": lora_kb, "build_ms": lora_ms_1e3, "backprop_per_fact": True,
                **res_lora_1e3,
            },
            "neural_cartridge_v2_dual_gate_int8": {
                "extra_prompt_tokens": 0,
                "per_fact_kb_int8": cards[0].size_kb(),
                "shared_g_rel_kb_int8": shared_g_rel_kb,
                "total_3facts_payload_kb": total_3facts_payload_kb,
                "one_time_g_rel_train_ms": g_rel_train_ms,
                "one_time_setup_total_ms": one_time_setup_ms,
                "mean_stamp_ms": round(sum(stamp_ms_list) / len(stamp_ms_list), 3),
                "backprop_per_fact": False,
                "hot_unplug_us": round(unplug_us, 1),
                "hot_unplug_max_logit_diff": round(unplug_diff, 8),
                **res_nc,
            },
        },
    }
    print(json.dumps(report["methods"], indent=2))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved -> {out_p}")
    harness.close()


if __name__ == "__main__":
    main()
