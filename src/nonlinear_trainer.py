# -*- coding: utf-8 -*-
"""8 GB VRAM Micro-Batched Checkpointed Trainer for v2.0 `NonlinearBehaviorCapsule`.

Supports BOTH:
  1. `train_nonlinear_capsule_qwen4`: Qwen/Qwen4-35B-A3B-FP8 (40L, 4-stream mHC, 256 FP8 experts).
     - Caches `h` before `min(cap_layers)` (e.g., `L0..17`) ONCE in `no_grad`.
     - Backpropagates ONLY through `start_l..39` one CPU-streamed ~80 MB layer at a time via custom
       checkpointed autograd + transient block-128 FP8 expert dequantization + detached chunked `lm_head`.
     - Base weights are 100% FROZEN (read-only); updates ONLY the ~192 KB BF16 capsule parameters!
     - PeakVRAM <= 2.5 GiB on an 8 GB consumer GPU; ~60-120s per capsule!
  2. `train_nonlinear_capsule_hf`: Standard 1-stream HuggingFace models (e.g., Qwen2.5-0.5B-Instruct)
     for rapid (<5s) interactive capsule forging in the 3-in-1 Web Console.
"""
from __future__ import annotations

import gc
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cartridge_core import MultiBranchNeuralGate, NonlinearBehaviorCapsule


# ============================================================================
# 1. QWEN4-35B-FP8 STREAMED CHECKPOINTED TRAINER (PEAK VRAM <= 2.5 GiB!)
# ============================================================================

def _fp8_experts_forward_grad(
    experts_mod: Any,
    hidden_states: torch.Tensor,  # [N_tok, D] BF16 GPU (with grad!)
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    dequant_fn: Any,
) -> torch.Tensor:
    """Grad-enabled exact block-128 FP8 streaming expert pass (read-only weights, PeakVRAM < 150 MB)."""
    dev = hidden_states.device
    out = torch.zeros_like(hidden_states)
    expert_mask = F.one_hot(top_k_index, num_classes=experts_mod.num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).reshape(-1).tolist()
    for eid in expert_hit:
        if eid >= experts_mod.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[eid])
        cur_x = hidden_states[token_idx]
        with torch.no_grad():
            gw_c, gs_c, uw_c, us_c, dw_c, ds_c = experts_mod.expert_cache.get_expert(experts_mod.layer_idx, int(eid))
            gw = dequant_fn(gw_c.to(dev, non_blocking=True), gs_c.to(dev, non_blocking=True))
            uw = dequant_fn(uw_c.to(dev, non_blocking=True), us_c.to(dev, non_blocking=True))
            dw = dequant_fn(dw_c.to(dev, non_blocking=True), ds_c.to(dev, non_blocking=True))
        act = F.silu(F.linear(cur_x, gw)) * F.linear(cur_x, uw)
        y = F.linear(act, dw) * top_k_weights[token_idx, top_k_pos, None].to(cur_x.dtype)
        out = out.index_add(0, token_idx, y.to(out.dtype))
        del gw, uw, dw, act, y
    return out


def _apply_capsule_tensors(
    h_out: torch.Tensor,  # [1, N_all, 4*D]
    dw: torch.Tensor,     # [r, D]
    db: torch.Tensor,     # [r]
    uw: torch.Tensor,     # [D, r]
    sw: torch.Tensor,     # [4]
    hc_mult: int,
    d_model: int,
) -> torch.Tensor:
    B, N_all, _ = h_out.shape
    h4 = h_out.view(B, N_all, hc_mult, d_model)
    x = h4.mean(dim=2).to(dtype=dw.dtype)           # [B, N_all, D]
    d1 = F.linear(F.silu(F.linear(x, dw, db)), uw)  # [B, N_all, D]
    delta = (d1.unsqueeze(2) * sw.to(dtype=d1.dtype).view(1, 1, hc_mult, 1)).reshape(B, N_all, hc_mult * d_model)
    return (h_out.float() + delta.float()).to(h_out.dtype)


def train_nonlinear_capsule_qwen4(
    eng: Any,
    card_id: str,
    qa_pairs: Sequence[Tuple[str, str]],
    cap_layers: Sequence[int] = (18, 20, 22, 24, 26, 28),
    rank: int = 4,
    max_steps: int = 16,
    min_steps: int = 10,
    early_stop_ce: float = 0.04,
    lr: float = 6.0e-3,
    weight_decay: float = 0.02,
    w_bg: float = 0.05,
    bg_anchors: Optional[Dict[int, torch.Tensor]] = None,
    gate: Optional[MultiBranchNeuralGate] = None,
    max_tokens_per_mb: int = 768,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[NonlinearBehaviorCapsule, Dict[str, Any]]:
    """Train a ~192 KB BF16 (`~96 KB` INT8) mid-layer nonlinear `SiLU` capsule on `Qwen4-35B-A3B-FP8`
    strictly within 8 GB VRAM (`PeakVRAM <= 2.5 GiB`, 0 bytes of base model weights modified!)."""
    from qwen4_35b_adapter import (
        D_HIDDEN_Q4,
        HC_MULT_Q4,
        NUM_LAYERS_Q4,
        dequant_fp8_block128,
        encode_chat,
        vram_peak_gib,
    )
    from transformers.masking_utils import create_compression_mask

    torch.manual_seed(seed)
    t_all0 = time.perf_counter()
    tok = eng.tok
    gpu = eng.gpu
    layers_sorted = sorted(int(l) for l in cap_layers)
    layer_set = set(layers_sorted)
    start_l = int(min(layers_sorted))
    im_end_id = int(tok.convert_tokens_to_ids("<|im_end|>"))

    # 1. Tokenize (prompt, target_answer + <|im_end|>) with assistant-only CE mask (`-100` on user tokens!)
    examples: List[Dict[str, Any]] = []
    for q_txt, a_txt in qa_pairs:
        p_ids = encode_chat(tok, q_txt)
        a_ids = tok.encode(a_txt, add_special_tokens=False) + [im_end_id]
        full_ids = p_ids + a_ids
        labels = [-100] * len(p_ids) + a_ids
        examples.append({
            "ids": full_ids,
            "labels": labels,
            "T": len(full_ids),
            "n_ans": len(a_ids),
        })

    # Pack into microbatches under `max_tokens_per_mb`
    microbatches: List[List[Dict[str, Any]]] = []
    cur_mb: List[Dict[str, Any]] = []
    cur_toks = 0
    for ex in examples:
        if cur_mb and cur_toks + ex["T"] > max_tokens_per_mb:
            microbatches.append(cur_mb)
            cur_mb = []
            cur_toks = 0
        cur_mb.append(ex)
        cur_toks += ex["T"]
    if cur_mb:
        microbatches.append(cur_mb)

    # 2. Cache `h` right before `start_l` (`L0..start_l-1`) ONCE in `no_grad`!
    t_cache0 = time.perf_counter()
    mb_packs: List[Dict[str, Any]] = []
    with torch.no_grad():
        for mb in microbatches:
            offsets: List[Tuple[int, int]] = []
            h_list: List[torch.Tensor] = []
            pos_embs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            cmasks: List[Any] = []
            ple_ids_list: List[torch.Tensor] = []
            valid_global_pos: List[int] = []
            valid_targets: List[int] = []
            cur = 0
            for ex in mb:
                ids_t = torch.tensor([ex["ids"]], dtype=torch.long)
                T = int(ids_t.shape[1])
                offsets.append((cur, cur + T))
                shift_lbl = ex["labels"][1:]
                for ti_local, lbl in enumerate(shift_lbl):
                    if lbl != -100:
                        valid_global_pos.append(cur + ti_local)
                        valid_targets.append(int(lbl))
                cur += T

                emb = F.embedding(ids_t, eng.embed_w_cpu)  # [1, T, 2048]
                h_list.append(emb.repeat(1, 1, HC_MULT_Q4).contiguous())
                ple_ids_list.append(ids_t)
                pos_1d = torch.arange(T, device=gpu)
                pos_3d = pos_1d.view(1, 1, -1).expand(3, 1, -1)
                emb_g = emb.to(gpu)
                pos_embs.append(eng.model.rotary_emb(emb_g, pos_3d))
                cmasks.append(create_compression_mask(config=eng.text_cfg, inputs_embeds=emb_g, attention_mask=None, cache=None))
                del emb_g

            N_all = cur
            for li in range(start_l):
                ly = eng.model.layers[li]
                eng._move_layer_trunk(ly, gpu)
                try:
                    mlp_in_all = torch.empty((N_all, D_HIDDEN_Q4), dtype=torch.bfloat16, device=gpu)
                    h_in_m_cpu: List[torch.Tensor] = []
                    inj_m_cpu: List[torch.Tensor] = []
                    for ti, (s0, s1) in enumerate(offsets):
                        h_sub = h_list[ti].to(gpu)
                        if ly.ple is not None:
                            h_sub = h_sub + ly.ple(h_sub, ple_ids_list[ti].to(gpu), None, conv_mask=None)
                        x_a, h_in_a, inj_a = ly.attn_hyper_connection(h_sub)
                        if ly.layer_type == "linear_attention":
                            o_a = ly.linear_attn(x_a, cache=None, attention_mask=None)
                        else:
                            o_a, _ = ly.self_attn(x_a, pos_embs[ti], attention_mask=cmasks[ti], cache=None)
                        h_mid = h_in_a + (o_a.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)
                        x_m, h_in_m, inj_m = ly.mlp_hyper_connection(h_mid)
                        mlp_in_all[s0:s1].copy_(x_m.reshape(-1, D_HIDDEN_Q4))
                        h_in_m_cpu.append(h_in_m.detach().cpu())
                        inj_m_cpu.append(inj_m.detach().cpu())
                        del h_sub, x_a, h_in_a, inj_a, o_a, h_mid, x_m
                    sh_out = ly.mlp.shared_expert(mlp_in_all)
                    _, r_w, r_idx = ly.mlp.gate(mlp_in_all)
                    exp_out = ly.mlp.experts(mlp_in_all, r_idx, r_w)
                    sh_out = torch.sigmoid(ly.mlp.shared_expert_gate(mlp_in_all)) * sh_out
                    mlp_out_all = exp_out + sh_out
                    del sh_out, r_w, r_idx, exp_out, mlp_in_all
                    for ti, (s0, s1) in enumerate(offsets):
                        T_i = s1 - s0
                        h_in_m = h_in_m_cpu[ti].to(gpu)
                        inj_m = inj_m_cpu[ti].to(gpu)
                        o_m = mlp_out_all[s0:s1].view(1, T_i, D_HIDDEN_Q4)
                        h_next = h_in_m + (o_m.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)
                        h_list[ti] = h_next.detach().cpu()
                        del h_in_m, inj_m, o_m, h_next
                    del mlp_out_all, h_in_m_cpu, inj_m_cpu
                finally:
                    eng._move_layer_trunk(ly, torch.device("cpu"))

            h_pre_flat = torch.cat(h_list, dim=1).contiguous()  # [1, N_all, 8192] BF16 CPU
            mb_packs.append({
                "h_pre_flat": h_pre_flat,
                "offsets": offsets,
                "pos_embs": pos_embs,
                "cmasks": cmasks,
                "valid_pos": torch.tensor(valid_global_pos, dtype=torch.long, device=gpu),
                "valid_tgts": torch.tensor(valid_targets, dtype=torch.long, device=gpu),
                "n_toks": N_all,
                "n_valid": len(valid_targets),
            })
            del h_list, ple_ids_list

    cache_sec = round(time.perf_counter() - t_cache0, 2)
    if verbose:
        print(
            f"  [NL-Train {card_id}] Cached L0..{start_l-1} in {cache_sec}s | "
            f"examples={len(examples)} microbatches={len(mb_packs)} "
            f"valid_ans_toks={sum(p['n_valid'] for p in mb_packs)}",
            flush=True,
        )

    # 3. Build capsule in FP32 on GPU (only ~98K params -> <0.4 MB!)
    cap = NonlinearBehaviorCapsule(
        card_id=card_id,
        layers=layers_sorted,
        d_model=D_HIDDEN_Q4,
        hc_mult=HC_MULT_Q4,
        rank=rank,
        gate=gate,
        meta={"trained_examples": len(examples)},
    ).to_device(gpu, dtype=torch.float32)
    cap.train()
    opt = torch.optim.AdamW(cap.parameters(), lr=lr, weight_decay=weight_decay)

    bg_gpu: Dict[int, torch.Tensor] = {}
    if bg_anchors is not None and w_bg > 0.0:
        for l in layers_sorted:
            if l in bg_anchors:
                bg_gpu[l] = bg_anchors[l].detach().to(device=gpu, dtype=torch.float32)

    class _CheckpointedQwen4BatchLayer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h_flat: torch.Tensor, ly_idx: int, offsets: Any, pos_embs: Any, cmasks: Any, *cap_p: torch.Tensor) -> torch.Tensor:
            ctx.ly_idx = ly_idx
            ctx.offsets = offsets
            ctx.pos_embs = pos_embs
            ctx.cmasks = cmasks
            ctx.has_cap = len(cap_p) == 4
            ctx.save_for_backward(h_flat.detach().cpu(), *[p.detach() for p in cap_p])
            ly = eng.model.layers[ly_idx]
            if getattr(ly, "ple", None) is not None:
                raise ValueError(
                    f"train_nonlinear_capsule_qwen4 requires cap_layers after PLE layers (got layer {ly_idx} with ple != None)."
                )
            eng._move_layer_trunk(ly, gpu)
            N_all = int(h_flat.shape[1])
            with torch.no_grad():
                mlp_in_all = torch.empty((N_all, D_HIDDEN_Q4), dtype=torch.bfloat16, device=gpu)
                h_in_m_list: List[torch.Tensor] = []
                inj_m_list: List[torch.Tensor] = []
                for ti, (s0, s1) in enumerate(offsets):
                    h_sub = h_flat[:, s0:s1, :]
                    x_a, h_in_a, inj_a = ly.attn_hyper_connection(h_sub)
                    if ly.layer_type == "linear_attention":
                        o_a = ly.linear_attn(x_a, cache=None, attention_mask=None)
                    else:
                        o_a, _ = ly.self_attn(x_a, pos_embs[ti], attention_mask=cmasks[ti], cache=None)
                    h_mid = h_in_a + (o_a.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)
                    x_m, h_in_m, inj_m = ly.mlp_hyper_connection(h_mid)
                    mlp_in_all[s0:s1].copy_(x_m.reshape(-1, D_HIDDEN_Q4))
                    h_in_m_list.append(h_in_m)
                    inj_m_list.append(inj_m)
                sh_out = ly.mlp.shared_expert(mlp_in_all)
                _, r_w, r_idx = ly.mlp.gate(mlp_in_all)
                exp_out = ly.mlp.experts(mlp_in_all, r_idx, r_w)
                sh_out = torch.sigmoid(ly.mlp.shared_expert_gate(mlp_in_all)) * sh_out
                mlp_out_all = exp_out + sh_out
                out_chunks: List[torch.Tensor] = []
                for ti, (s0, s1) in enumerate(offsets):
                    T_i = s1 - s0
                    o_m = mlp_out_all[s0:s1].view(1, T_i, D_HIDDEN_Q4)
                    out_chunks.append(h_in_m_list[ti] + (o_m.unsqueeze(-2) * inj_m_list[ti].unsqueeze(-1)).flatten(-2))
                h_out = torch.cat(out_chunks, dim=1)
                if len(cap_p) == 4:
                    h_out = _apply_capsule_tensors(h_out, cap_p[0], cap_p[1], cap_p[2], cap_p[3], HC_MULT_Q4, D_HIDDEN_Q4)
            eng._move_layer_trunk(ly, torch.device("cpu"))
            return h_out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            saved = ctx.saved_tensors
            h_cpu = saved[0]
            cap_saved = saved[1:]
            ly_idx = ctx.ly_idx
            offsets = ctx.offsets
            pos_embs = ctx.pos_embs
            cmasks = ctx.cmasks
            ly = eng.model.layers[ly_idx]
            if getattr(ly, "ple", None) is not None:
                raise ValueError(
                    f"train_nonlinear_capsule_qwen4 requires cap_layers after PLE layers (got layer {ly_idx} with ple != None)."
                )
            eng._move_layer_trunk(ly, gpu)
            with torch.enable_grad():
                h_req = h_cpu.to(gpu).detach().requires_grad_(True)
                cap_req = [p.detach().requires_grad_(True) for p in cap_saved]
                mlp_in_chunks: List[torch.Tensor] = []
                h_in_m_list: List[torch.Tensor] = []
                inj_m_list: List[torch.Tensor] = []
                for ti, (s0, s1) in enumerate(offsets):
                    h_sub = h_req[:, s0:s1, :]
                    x_a, h_in_a, inj_a = ly.attn_hyper_connection(h_sub)
                    if ly.layer_type == "linear_attention":
                        o_a = ly.linear_attn(x_a, cache=None, attention_mask=None)
                    else:
                        o_a, _ = ly.self_attn(x_a, pos_embs[ti], attention_mask=cmasks[ti], cache=None)
                    h_mid = h_in_a + (o_a.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)
                    x_m, h_in_m, inj_m = ly.mlp_hyper_connection(h_mid)
                    mlp_in_chunks.append(x_m.reshape(-1, D_HIDDEN_Q4))
                    h_in_m_list.append(h_in_m)
                    inj_m_list.append(inj_m)
                mlp_in_all = torch.cat(mlp_in_chunks, dim=0)
                sh_out = ly.mlp.shared_expert(mlp_in_all)
                _, r_w, r_idx = ly.mlp.gate(mlp_in_all)
                exp_out = _fp8_experts_forward_grad(ly.mlp.experts, mlp_in_all, r_idx, r_w, dequant_fp8_block128)
                sh_out = torch.sigmoid(ly.mlp.shared_expert_gate(mlp_in_all)) * sh_out
                mlp_out_all = exp_out + sh_out
                out_chunks: List[torch.Tensor] = []
                for ti, (s0, s1) in enumerate(offsets):
                    T_i = s1 - s0
                    o_m = mlp_out_all[s0:s1].view(1, T_i, D_HIDDEN_Q4)
                    out_chunks.append(h_in_m_list[ti] + (o_m.unsqueeze(-2) * inj_m_list[ti].unsqueeze(-1)).flatten(-2))
                h_out = torch.cat(out_chunks, dim=1)
                if len(cap_req) == 4:
                    h_out = _apply_capsule_tensors(h_out, cap_req[0], cap_req[1], cap_req[2], cap_req[3], HC_MULT_Q4, D_HIDDEN_Q4)
                grads = torch.autograd.grad(h_out, (h_req, *cap_req), grad_outputs=grad_out, allow_unused=True)
            eng._move_layer_trunk(ly, torch.device("cpu"))
            return grads[0], None, None, None, None, *grads[1:]

    # 4. Closed-loop micro-batched AdamW optimization
    n_mb = len(mb_packs)
    history: List[Dict[str, float]] = []
    torch.cuda.empty_cache()

    try:
        for step in range(int(max_steps)):
            t_s0 = time.perf_counter()
            prog = step / max(1, int(max_steps) - 1)
            cur_lr = lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            ce_accum = 0.0
            for pk in mb_packs:
                h = pk["h_pre_flat"].to(gpu).detach().requires_grad_(True)
                for li in range(start_l, NUM_LAYERS_Q4):
                    if li in layer_set:
                        k = str(li)
                        h = _CheckpointedQwen4BatchLayer.apply(
                            h, li, pk["offsets"], pk["pos_embs"], pk["cmasks"],
                            cap.down[k].weight, cap.down[k].bias, cap.up[k].weight, cap.stream_w[k],
                        )
                    else:
                        h = _CheckpointedQwen4BatchLayer.apply(
                            h, li, pk["offsets"], pk["pos_embs"], pk["cmasks"],
                        )

                # Collapse ONLY valid answer positions + detached chunked lm_head so lm_head never overlaps L39..18 bwd!
                h_valid = h[:, pk["valid_pos"], :]  # [1, N_valid, 8192]
                h_col = eng.model.hyper_connection_mixer(h_valid)[0]  # [N_valid, 2048]
                n_val = int(h_col.shape[0])
                h_col_d = h_col.detach().requires_grad_(True)
                g_hc = torch.zeros_like(h_col_d)
                ce_mb_val = 0.0

                lm_w_gpu = eng.lm_head_w_cpu.to(device=gpu, dtype=torch.bfloat16)
                t_chunk = 64
                for c0 in range(0, n_val, t_chunk):
                    c1 = min(n_val, c0 + t_chunk)
                    sub_h = h_col_d[c0:c1].detach().requires_grad_(True)
                    lg = F.linear(sub_h.to(torch.bfloat16), lm_w_gpu).float()
                    loss_c = F.cross_entropy(lg, pk["valid_tgts"][c0:c1], reduction="sum") / float(n_val * n_mb)
                    ce_mb_val += float(loss_c.item()) * float(n_mb)
                    g_sub = torch.autograd.grad(loss_c, sub_h)[0]
                    g_hc[c0:c1] = g_sub
                    del sub_h, lg, loss_c, g_sub
                del lm_w_gpu
                torch.cuda.empty_cache()

                h_col.backward(g_hc)
                ce_accum += ce_mb_val / float(n_mb)
                del h, h_valid, h_col, h_col_d, g_hc

            # Background null-space preservation penalty
            bg_val = 0.0
            if bg_gpu and w_bg > 0.0:
                bg_loss = torch.tensor(0.0, device=gpu, dtype=torch.float32)
                for l, x_bg in bg_gpu.items():
                    d_bg = cap.compute_delta(l, x_bg.unsqueeze(0)).float()
                    bg_loss = bg_loss + d_bg.pow(2).mean()
                bg_loss = bg_loss / float(len(bg_gpu))
                bg_val = float(bg_loss.item())
                (w_bg * bg_loss).backward()
                del bg_loss

            gnorm = float(torch.nn.utils.clip_grad_norm_(cap.parameters(), 2.0).item())
            opt.step()
            dt = time.perf_counter() - t_s0
            pk_g = round(vram_peak_gib(), 3)
            history.append({
                "step": step + 1,
                "ce": round(ce_accum, 4),
                "bg": round(bg_val, 5),
                "grad_norm": round(gnorm, 3),
                "dt_sec": round(dt, 2),
                "peak_vram_gib": pk_g,
            })
            if verbose:
                print(
                    f"  [NL-Train {card_id} Step {step+1:02d}/{max_steps}] "
                    f"CE={ce_accum:.4f} | BG={bg_val:.5f} | gnorm={gnorm:.2f} | dt={dt:.1f}s | PeakVRAM={pk_g:.2f}G",
                    flush=True,
                )
            if (step + 1) >= int(min_steps) and ce_accum <= float(early_stop_ce):
                if verbose:
                    print(f"  [NL-Train {card_id}] Early stop at step {step+1}: CE={ce_accum:.4f} <= {early_stop_ce}", flush=True)
                break
    finally:
        for li in range(start_l, NUM_LAYERS_Q4):
            eng._move_layer_trunk(eng.model.layers[li], torch.device("cpu"))
        del mb_packs, bg_gpu, opt
        gc.collect()
        torch.cuda.empty_cache()

    cap.to_device(gpu, dtype=torch.bfloat16)
    cap.eval()
    stats = {
        "train_sec": round(time.perf_counter() - t_all0, 2),
        "cache_sec": cache_sec,
        "steps_run": len(history),
        "final_ce": history[-1]["ce"] if history else 0.0,
        "final_bg": history[-1]["bg"] if history else 0.0,
        "peak_vram_gib": round(vram_peak_gib(), 3),
        "size_kb_bf16": cap.size_kb_bf16(),
        "size_kb_int8": cap.size_kb_int8(),
        "history": history,
    }
    return cap, stats


# ============================================================================
# 2. STANDARD 1-STREAM HF MODEL TRAINER (<5s ON 0.5B FOR 3-IN-1 LIVE CONSOLE!)
# ============================================================================

def train_nonlinear_capsule_hf(
    model: nn.Module,
    tok: Any,
    card_id: str,
    qa_pairs: Sequence[Tuple[str, str]],
    cap_layers: Optional[Sequence[int]] = None,
    rank: int = 4,
    steps: int = 28,
    lr: float = 8.0e-3,
    weight_decay: float = 0.02,
    w_bg: float = 0.05,
    seed: int = 42,
) -> Tuple[NonlinearBehaviorCapsule, Dict[str, Any]]:
    """Fast (<5s on 0.5B) mid-layer nonlinear `SiLU` capsule trainer for 1-stream HuggingFace models.
    Base weights remain 100% frozen (`requires_grad=False`); updates ONLY the ~80 KB capsule!"""
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    d_model = int(model.config.hidden_size)
    n_layers = int(model.config.num_hidden_layers)

    if cap_layers is None:
        # Select 6 evenly spaced mid-layers (~40%..75% depth, locking early comprehension & late decoding!)
        lo = max(2, int(round(n_layers * 0.40)))
        hi = min(n_layers - 3, int(round(n_layers * 0.78)))
        step_l = max(1, (hi - lo) // 5)
        cap_layers = sorted({min(hi, lo + i * step_l) for i in range(6)})
    layers_sorted = sorted(int(l) for l in cap_layers)

    # Freeze base model strictly (and always restore original requires_grad flags in finally)
    orig_req_grad = [(p, bool(p.requires_grad)) for p in model.parameters()]
    for p, _ in orig_req_grad:
        p.requires_grad_(False)

    try:
        cap = NonlinearBehaviorCapsule(
            card_id=card_id,
            layers=layers_sorted,
            d_model=d_model,
            hc_mult=1,
            rank=rank,
            meta={"trained_examples": len(qa_pairs)},
        ).to_device(dev, dtype=torch.float32)
        cap.train()
        use_chat = hasattr(tok, "apply_chat_template") and bool(getattr(tok, "chat_template", None))
        decoder_layers = None
        for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
            cur = model
            ok = True
            for attr in path.split("."):
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok:
                decoder_layers = cur
                break
        if decoder_layers is None:
            raise RuntimeError("Could not locate decoder layers on this model architecture.")

        eos_raw = tok.eos_token_id
        if isinstance(eos_raw, (list, tuple)):
            eos_id = int(eos_raw[0]) if eos_raw and eos_raw[0] is not None else 0
        else:
            eos_id = int(eos_raw) if eos_raw is not None else 0
        encoded: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for q_txt, a_txt in qa_pairs:
            msgs = [{"role": "user", "content": q_txt}]
            if use_chat:
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                p_ids = tok.encode(p_str, add_special_tokens=False)
            else:
                p_ids = tok.encode(f"User: {q_txt}\nAssistant: ", add_special_tokens=True)
            a_ids = tok.encode(a_txt, add_special_tokens=False) + [int(eos_id)]
            full_ids = p_ids + a_ids
            lbls = [-100] * len(p_ids) + a_ids
            encoded.append((
                torch.tensor([full_ids], dtype=torch.long, device=dev),
                torch.tensor([lbls], dtype=torch.long, device=dev),
            ))

        # Collect quick neutral BG anchors at cap_layers (1 no_grad pass; hooks cleaned in finally)
        bg_prompts = [
            "Explain briefly why water freezes at zero degrees Celsius.",
            "What is 14 plus 29?",
            "Name three planets in the solar system.",
        ]
        bg_anchors: Dict[int, List[torch.Tensor]] = {l: [] for l in layers_sorted}
        cap_hooks = []
        try:
            with torch.no_grad():
                def _mk_rec(li: int):
                    def _h(_m, _in, out):
                        h = out[0] if isinstance(out, tuple) else out
                        bg_anchors[li].append(h[0].detach().float())
                        return out
                    return _h
                for li in layers_sorted:
                    cap_hooks.append(decoder_layers[li].register_forward_hook(_mk_rec(li)))
                for bp in bg_prompts:
                    if use_chat:
                        s = tok.apply_chat_template([{"role": "user", "content": bp}], tokenize=False, add_generation_prompt=True)
                        ids = torch.tensor([tok.encode(s, add_special_tokens=False)], dtype=torch.long, device=dev)
                    else:
                        ids = torch.tensor([tok.encode(bp, add_special_tokens=True)], dtype=torch.long, device=dev)
                    model(input_ids=ids, use_cache=False)
        finally:
            for hk in cap_hooks:
                hk.remove()
        bg_cat = {l: torch.cat(v, dim=0).unsqueeze(1) for l, v in bg_anchors.items() if v}  # [N_bg, 1, D]

        # Register differentiable mid-layer SiLU capsule hooks
        train_hooks = []
        def _mk_inject(li: int):
            def _h(_m, _in, out):
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                d = cap.compute_delta(li, h.unsqueeze(2)).squeeze(2)
                h_new = (h.float() + d.float()).to(h.dtype)
                return (h_new,) + out[1:] if is_tup else h_new
            return _h

        opt = torch.optim.AdamW(cap.parameters(), lr=lr, weight_decay=weight_decay)
        final_ce = 0.0
        n_steps = max(1, int(steps))
        steps_run = 0
        try:
            for li in layers_sorted:
                train_hooks.append(decoder_layers[li].register_forward_hook(_mk_inject(li)))
            for step in range(n_steps):
                steps_run = step + 1
                prog = step / max(1, n_steps - 1)
                cur_lr = lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                ce_sum = 0.0
                for ids_t, lbl_t in encoded:
                    out = model(input_ids=ids_t, use_cache=False)
                    logits = out.logits[:, :-1, :].float()
                    shift_lbl = lbl_t[:, 1:]
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shift_lbl.reshape(-1), ignore_index=-100)
                    (loss / float(len(encoded))).backward()
                    ce_sum += float(loss.item()) / float(len(encoded))
                if bg_cat and w_bg > 0.0:
                    bg_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
                    for l, xb in bg_cat.items():
                        bg_loss = bg_loss + cap.compute_delta(l, xb.unsqueeze(0)).float().pow(2).mean()
                    (w_bg * bg_loss / float(len(bg_cat))).backward()
                torch.nn.utils.clip_grad_norm_(cap.parameters(), 2.0)
                opt.step()
                final_ce = ce_sum
                if step >= 12 and ce_sum <= 0.05:
                    break
        finally:
            for hk in train_hooks:
                hk.remove()
    finally:
        for p, was_req in orig_req_grad:
            p.requires_grad_(was_req)

    cap.to_device(dev, dtype=next(model.parameters()).dtype)
    cap.eval()
    return cap, {
        "train_sec": round(time.perf_counter() - t0, 2),
        "steps_run": steps_run,
        "final_ce": round(final_ce, 4),
        "size_kb_bf16": cap.size_kb_bf16(),
        "size_kb_int8": cap.size_kb_int8(),
    }
