# -*- coding: utf-8 -*-
"""Read-only 8 GB VRAM Layer-by-Layer Streaming Cartridge Adapter for DeepSeek-V4.1-Flash-1214 (748B).

STRICT CONSTRAINTS:
  - 100% READ-ONLY over the DeepSeek-V4.1 model weights, Engram store, and `CausalElastic-750B` engine.
  - Configure paths via environment variables: `V41_ENGINE_DIR` (or `V41_REPO_ROOT`), `V41_MODEL_DIR`, `V41_ENGRAM_DIR`, `V41_PHASE1A_FREQ_PT`.
  - Forces `PYTHONDONTWRITEBYTECODE=1` before importing `CausalElastic-750B` so zero `.pyc`
    files are written into the engine repository.
  - Uses `lm_head_mode="bf16_cpu"` + `gpu_hot_hub_vram_gb=0.0` + `prefer_mxfp4_raw=True`
    (0% MoE quantization loss, PeakVRAM <= 5.5 GiB safely within an 8 GB consumer GPU!).
  - Injects live `CartridgeBank` inside the exact 40-layer forward pass (both prefill & lockstep
    multi-token greedy generation) with zero external router.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import numpy as np
import psutil
import torch
import torch.nn.functional as F

V41_REPO_ROOT = Path(os.environ.get("V41_ENGINE_DIR") or os.environ.get("V41_REPO_ROOT") or "./CausalElastic-750B")
V41_MODEL_DIR = Path(os.environ.get("V41_MODEL_DIR", "./models/DeepSeek-V4.1-Flash-1214"))
V41_ENGRAM_DIR = Path(os.environ.get("V41_ENGRAM_DIR", "./models/DeepSeek-V4.1-Flash-1214-Engram"))
PHASE1A_FREQ_PT = Path(os.environ.get("V41_PHASE1A_FREQ_PT", "./runs/phase1a_tensors.pt"))

if V41_REPO_ROOT.exists() and str(V41_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(V41_REPO_ROOT))

from engine.engram_runtime import (
    ENGRAM_CLAMP_VALUE,
    ENGRAM_EMBED_FLAT_DIM,
    ENGRAM_INV_SQRT_DIM,
    ENGRAM_LAYER_TO_SLOT,
)
from engine.kernels.attn_ops import (
    make_identity_pre_mix,
    triton_hc_collapse_v41,
    triton_hc_pre_and_norm_v41,
    triton_rmsnorm,
)
from engine.kernels.formats import (
    D_HIDDEN,
    FMT_MXFP4_RAW,
    HC_EPS,
    HC_MULT,
    HEAD_DIM,
    N_HEADS,
    NUM_LAYERS,
    O_GROUPS,
    RMS_NORM_EPS,
    TOP_K_OFFICIAL,
)
from engine.kernels.fused_attn import triton_apply_interleaved_rope
from engine.kernels.linear_shared import triton_hc_writeback, triton_hc_writeback_sum2
from engine.kernels.moe_runner import load_v41_elastic_runner
from engine.kernels.paged_kv import (
    SOFTMAX_SCALE_V41,
    V41SharedKVCache,
    fp8_act_quant_dequant_1x32,
    run_compressor_step,
    run_indexer_step,
    run_sparse_attn_v41,
)
from engine.kernels.prefill_streamer import HAS_TRITON
from engine.kernels.shard_io import EXPERT_TOTAL_BYTES
from engine.kernels.streaming_prefill import _StreamingLayerMoePool
from engine.runtime import (
    _load_official_v41_encoder,
    format_v41_messages,
    tokenize_v41_prompt,
)

from cartridge_core import CartridgeBank


# ============================================================================
# 1. PURE HELPERS (EXACT ENGRAM GATE, KL, TOP-K, OFFICIAL CHAT ENCODING)
# ============================================================================

def engram_gate_add_exact(
    h_4stream: torch.Tensor,   # [1, S, 4, 5120] BF16
    kv: torch.Tensor,          # [1, S, 25600] BF16
    qk_weight: torch.Tensor,   # [4, 5120] FP32
) -> torch.Tensor:
    orig_dtype = h_4stream.dtype
    key, value = kv.split([HC_MULT * D_HIDDEN, D_HIDDEN], dim=-1)
    key_f = key.float().unflatten(-1, (HC_MULT, D_HIDDEN))
    h_f = h_4stream.float()
    rstd = torch.rsqrt(h_f.square().mean(dim=-1) + RMS_NORM_EPS) * torch.rsqrt(
        key_f.square().mean(dim=-1) + RMS_NORM_EPS
    )
    dot = (h_f * qk_weight * key_f).sum(dim=-1) * rstd * ENGRAM_INV_SQRT_DIM
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(ENGRAM_CLAMP_VALUE).sqrt(), dot))
    return (h_f + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(orig_dtype)


def kl_p_q(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    lp = F.log_softmax(logits_p.float().reshape(-1), dim=-1)
    lq = F.log_softmax(logits_q.float().reshape(-1), dim=-1)
    p = lp.exp()
    val = float((p * (lp - lq)).sum().item())
    return max(0.0, val)


def topk_tokens(logits: torch.Tensor, tok: Any, k: int = 5) -> List[Dict[str, Any]]:
    probs = F.softmax(logits.float().reshape(-1), dim=-1)
    vals, idxs = torch.topk(probs, k=int(k))
    out: List[Dict[str, Any]] = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        try:
            s = tok.decode([int(i)], skip_special_tokens=False)
        except Exception:
            s = f"<{i}>"
        out.append({"id": int(i), "tok": s, "p": round(float(v), 5)})
    return out


def first_tid_set(tok: Any, cands: Sequence[str]) -> List[int]:
    out: List[int] = []
    seen: Set[int] = set()
    for c in cands:
        enc = tok.encode(c, add_special_tokens=False)
        ids = list(getattr(enc, "ids", enc))
        if ids:
            tid = int(ids[0])
            if tid not in seen:
                seen.add(tid)
                out.append(tid)
    return out


def sum_prob(logits: torch.Tensor, tids: Sequence[int]) -> float:
    p = F.softmax(logits.float().reshape(-1), dim=-1)
    return float(sum(p[int(t)].item() for t in tids))


def encode_raw(tok: Any, text: str) -> List[int]:
    bos = int(getattr(tok, "bos_token_id", 0) or 0)
    enc = tok.encode(text, add_special_tokens=False)
    ids = [int(x) for x in getattr(enc, "ids", enc)]
    if not ids or ids[0] != bos:
        ids = [bos] + ids
    return ids


def encode_chat_messages(
    tok: Any,
    enc_mod: Any,
    messages: Sequence[Dict[str, str]],
    assistant_prefix: Optional[str] = None,
) -> List[int]:
    prompt_str = format_v41_messages(list(messages), enable_thinking=False, reasoning_effort="low", enc_mod=enc_mod)
    ids = list(tokenize_v41_prompt(prompt_str, tok, enc_mod=enc_mod))
    if assistant_prefix:
        enc = tok.encode(assistant_prefix, add_special_tokens=False)
        ids.extend(int(x) for x in getattr(enc, "ids", enc))
    return [int(x) for x in ids]


def encode_chat(
    tok: Any,
    enc_mod: Any,
    user_text: str,
    system_text: Optional[str] = None,
    assistant_prefix: Optional[str] = None,
) -> List[int]:
    msgs: List[Dict[str, str]] = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
    return encode_chat_messages(tok, enc_mod, msgs, assistant_prefix=assistant_prefix)


def rss_gib() -> float:
    return psutil.Process().memory_info().rss / float(1024**3)


def vram_alloc_gib() -> float:
    return torch.cuda.memory_allocated(0) / float(1024**3) if torch.cuda.is_available() else 0.0


def vram_peak_gib() -> float:
    return torch.cuda.max_memory_allocated(0) / float(1024**3) if torch.cuda.is_available() else 0.0


# ============================================================================
# 2. TRAJECTORY SPEC & LOCKSTEP 40-LAYER STREAMING ENGINE WITH LIVE CARTRIDGES
# ============================================================================

@dataclass
class V41CartridgeTraj:
    name: str
    ids: List[int]
    bank: Optional[CartridgeBank] = None
    add_vec: Optional[Dict[int, torch.Tensor]] = None       # {li: [4, 5120] fp32}
    add_all_tokens: bool = False
    record_h_last: bool = False                             # full [40, 4, 5120] BF16 CPU
    record_h_last_layers: Optional[Set[int]] = None         # {li: [4, 5120] BF16 CPU}
    record_u_all_layers: Optional[Set[int]] = None          # {li: [T, 5120] BF16 CPU} (stream-mean all tokens)
    record_h_all_layers: Optional[Set[int]] = None          # {li: [T, 4, 5120] BF16 CPU}
    # Runtime populated fields
    engram_emb: Optional[List[torch.Tensor]] = None
    start_pos: int = 0
    logits_last: Optional[torch.Tensor] = None
    h_last: Optional[torch.Tensor] = None
    h_last_map: Dict[int, torch.Tensor] = field(default_factory=dict)
    u_all_map: Dict[int, torch.Tensor] = field(default_factory=dict)
    h_all_map: Dict[int, torch.Tensor] = field(default_factory=dict)
    bank_hits: Dict[str, float] = field(default_factory=dict)


class V41Streaming748B:
    """Read-only 8 GB VRAM lockstep streaming engine for DeepSeek-V4.1-Flash-1214 (748B)."""

    def __init__(
        self,
        model_dir: Path = V41_MODEL_DIR,
        engram_dir: Path = V41_ENGRAM_DIR,
        kv_seq_cap: int = 256,
        kv_pool_size: int = 36,
        n_ring: int = 8,
        io_workers: int = 6,
        lm_head_mode: str = "bf16_cpu",
        ram_cap_gb: float = 22.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.engram_dir = Path(engram_dir)
        self.kv_seq_cap = int(kv_seq_cap)
        self.kv_pool_size = int(kv_pool_size)

        t0 = time.perf_counter()
        self.enc_mod = _load_official_v41_encoder(self.model_dir)
        self.runner = load_v41_elastic_runner(
            model_dir=self.model_dir,
            engram_dir=self.engram_dir,
            kv_seq_cap=self.kv_seq_cap,
            diet_preset="auto",
            lm_head_mode=lm_head_mode,
            use_cuda_graphs=False,
            ram_cap_gb=ram_cap_gb,
            gpu_hot_hub_vram_gb=0.0,
            prefer_mxfp4_raw=True,
            turbo_lossy=False,
        )
        self.tok = self.runner.tok
        self.gpu = self.runner.gpu
        self.runner.detach_gpu_hot_hubs()
        self.moe_pool = _StreamingLayerMoePool(self.runner, n_ring=n_ring, io_workers=io_workers)
        self.kv_pool = [
            V41SharedKVCache(seq_cap=self.kv_seq_cap, device=self.gpu, max_batch_size=1)
            for _ in range(self.kv_pool_size)
        ]
        self._pinned_slab: Optional[torch.Tensor] = None
        torch.cuda.reset_peak_memory_stats(0)
        self.boot_sec = round(time.perf_counter() - t0, 2)
        print(
            f"[V41-748B Boot] {self.boot_sec}s | lm_head={lm_head_mode} | kv_pool={kv_pool_size}x{kv_seq_cap} | "
            f"VRAM={vram_alloc_gib():.2f}G | RSS={rss_gib():.1f}G",
            flush=True,
        )

    def pin_hot_experts(self, max_pin: int = 400) -> int:
        """Optionally pin top frequent exact MXFP4 experts into CPU RAM to speed up multi-step decode."""
        if self._pinned_slab is not None or not PHASE1A_FREQ_PT.is_file():
            return 0
        avail_g = psutil.virtual_memory().available / float(1024**3)
        n_pin = min(int(max_pin), int(max(0.0, (avail_g - 14.0) * (1024**3)) // EXPERT_TOTAL_BYTES))
        if n_pin <= 0:
            return 0
        ef = torch.load(PHASE1A_FREQ_PT, map_location="cpu", weights_only=True)["exp_freq"]
        flat = sorted(
            [(int(ef[l, e]), l, e) for l in range(NUM_LAYERS) for e in range(384) if ef[l, e] > 0],
            reverse=True,
        )
        chosen = sorted((l, e) for _, l, e in flat[:n_pin])
        slab = torch.empty((len(chosen), EXPERT_TOTAL_BYTES), dtype=torch.uint8)
        for i, (l, e) in enumerate(chosen):
            self.runner.shard_idx.read_expert_mxfp4_into(l, e, memoryview(slab[i].numpy()))
            self.runner.expert_cache.cache[(l, e)] = (slab[i], int(FMT_MXFP4_RAW))
        self._pinned_slab = slab
        gb = len(chosen) * EXPERT_TOTAL_BYTES / float(1024**3)
        print(f"  [V41-748B PinCache] Pinned {len(chosen)} exact MXFP4 experts ({gb:.2f} GiB CPU RAM)", flush=True)
        return len(chosen)

    def get_lm_head_row(self, tid: int) -> torch.Tensor:
        """Return exact BF16->FP32 unembedding vector `W_U[tid]` (`[5120]`) on CPU."""
        assert self.runner.lm_head_bf16_cpu is not None, "lm_head_bf16_cpu requires lm_head_mode='bf16_cpu'"
        return self.runner.lm_head_bf16_cpu[int(tid)].float().clone()

    @torch.no_grad()
    def fetch_engram_pair(self, ids: Sequence[int]) -> List[torch.Tensor]:
        hs = self.runner.engram.hash_state
        hs.reset(batch_size=1)
        eh = hs.update_batch(torch.tensor([list(ids)], dtype=torch.long)).clone()
        return [self.runner.engram.fetch_embeddings_batch(sl, eh[:, :, sl, :]).clone() for sl in (0, 1)]

    @torch.no_grad()
    def _run_chunk(
        self,
        trajs: List[V41CartridgeTraj],
        kv_indices: Optional[List[int]] = None,
        reset_kv: bool = True,
        tag: str = "V41",
        verbose: bool = True,
    ) -> Dict[str, Any]:
        runner = self.runner
        gpu = self.gpu
        t0 = time.perf_counter()
        n_t = len(trajs)
        kvi = list(range(n_t)) if kv_indices is None else kv_indices
        assert len(kvi) == n_t <= self.kv_pool_size

        for ti, t in enumerate(trajs):
            kv_c = self.kv_pool[kvi[ti]]
            if reset_kv:
                kv_c.reset()
            t.start_pos = int(kv_c.get_seq_length())
            if t.engram_emb is None:
                t.engram_emb = self.fetch_engram_pair(t.ids)
            if t.record_h_last:
                t.h_last = torch.empty((NUM_LAYERS, HC_MULT, D_HIDDEN), dtype=torch.bfloat16)
            if t.record_h_last_layers:
                t.h_last_map.clear()
            if t.record_u_all_layers:
                t.u_all_map.clear()
            if t.record_h_all_layers:
                t.h_all_map.clear()
            t.bank_hits.clear()

        offsets, cur = [], 0
        for t in trajs:
            offsets.append((cur, cur + len(t.ids)))
            cur += len(t.ids)
        N_all = cur

        h_list, pm_list = [], []
        for t in trajs:
            emb = F.embedding(torch.tensor([t.ids], dtype=torch.long), runner.embed.weight)
            h_list.append(emb.unsqueeze(2).repeat(1, 1, HC_MULT, 1).contiguous())
            pm_list.append(make_identity_pre_mix(emb.unsqueeze(2), hc_mult=HC_MULT).contiguous())

        normed_f_all = torch.empty((N_all, D_HIDDEN), dtype=torch.bfloat16, device=gpu)
        routed_f32_all = torch.empty((N_all, D_HIDDEN), dtype=torch.float32, device=gpu)
        r_idx_all = torch.empty((N_all, TOP_K_OFFICIAL), dtype=torch.int64, device=gpu)
        r_sc_all = torch.empty((N_all, TOP_K_OFFICIAL), dtype=torch.float32, device=gpu)

        cos_l, sin_l = runner.rope_cos["local"], runner.rope_sin["local"]
        cos_y, sin_y = runner.rope_cos["yarn"], runner.rope_sin["yarn"]
        freqs_l, freqs_y = (cos_l, sin_l), (cos_y, sin_y)
        n_it = int(runner.profile.hc_sinkhorn_iters)
        saved_k, saved_dyn = runner.router_ctrl.fixed_k, runner.router_ctrl.dynamic_enabled
        runner.router_ctrl.dynamic_enabled = False
        runner.router_ctrl.fixed_k = TOP_K_OFFICIAL

        tot_ram, tot_cold = 0, 0
        try:
            for li in range(NUM_LAYERS):
                ly = runner.layers[li]
                cf = cos_y if ly.uses_yarn_rope else cos_l
                sf = sin_y if ly.uses_yarn_rope else sin_l
                ff = freqs_y if ly.uses_yarn_rope else freqs_l
                eng_slot = ENGRAM_LAYER_TO_SLOT.get(li, -1)

                ffn_post_l, ffn_comb_l, shared_l = [], [], []
                for ti, t in enumerate(trajs):
                    s0, s1 = offsets[ti]
                    sub_s = s1 - s0
                    st_pos = t.start_pos
                    kv_c = self.kv_pool[kvi[ti]]
                    h_sub = h_list[ti].to(device=gpu, non_blocking=False)
                    pre_sub = pm_list[ti].to(device=gpu, non_blocking=False)

                    if eng_slot >= 0 and t.engram_emb is not None and t.engram_emb[eng_slot] is not None:
                        ee = t.engram_emb[eng_slot]
                        ed = ee.reshape(sub_s, ENGRAM_EMBED_FLAT_DIM).to(device=gpu, dtype=h_sub.dtype, non_blocking=False)
                        kve = runner.engram.wkv_layers[eng_slot].forward_batch(ed).view(1, sub_s, -1)
                        h_sub = engram_gate_add_exact(h_sub, kve, runner.engram.qk_weights[eng_slot])

                    attn_pre, attn_post, attn_comb, normed_a = triton_hc_pre_and_norm_v41(
                        h_sub, pre_sub, ly.hc_attn_fn, ly.hc_attn_base, ly.hc_attn_scale, ly.attn_norm_w,
                        hc_eps=HC_EPS, rms_eps=RMS_NORM_EPS, hc_sinkhorn_iters=n_it,
                        tmp_buf=runner._hc_dot_tmp if sub_s == 1 else None,
                    )
                    pc, ps = cf[st_pos : st_pos + sub_s], sf[st_pos : st_pos + sub_s]
                    use_fast_sw = bool(2 <= sub_s <= 16 and gpu.type == "cuda" and HAS_TRITON)
                    q_a, kv_raw = ly.fused_qakv.forward_batch(normed_a)
                    kv = triton_rmsnorm(kv_raw, ly.kv_norm_w, eps=RMS_NORM_EPS)
                    triton_apply_interleaved_rope(kv, pc, ps, inverse=False, inplace=True)
                    fp8_act_quant_dequant_1x32(kv, inplace=True)
                    qr = triton_rmsnorm(q_a, ly.q_norm_w, eps=RMS_NORM_EPS)
                    q = ly.wq_b.forward_batch(qr).view(1, sub_s, N_HEADS, HEAD_DIM)
                    triton_apply_interleaved_rope(q, pc, ps, inverse=False, inplace=True)
                    win_kv, win_idxs = kv_c.update_window_kv(
                        li, kv, start_pos=st_pos, apply_fp8_roundtrip=False, build_win_idxs=(not use_fast_sw)
                    )
                    if ly.is_kv_source:
                        run_compressor_step(
                            layer_id=li, x=normed_a, cache=kv_c, start_pos=st_pos,
                            wkv_weight=ly.comp_wkv, norm_weight=ly.comp_norm, freqs_cis_comp=freqs_y,
                            wgate_weight=ly.comp_wgate, wk_weight=ly.idx_wk, k_norm_weight=ly.idx_k_norm, store_ckv=True,
                        )
                    if ly.is_index_source:
                        run_indexer_step(
                            layer_id=li, x=normed_a, qr=qr, cache=kv_c, start_pos=st_pos,
                            wq_b=ly.idx_wq_b, weights_proj=ly.idx_weights_proj, freqs_cis_comp=freqs_y,
                            pad_s1_to_topk=(sub_s == 1),
                        )
                    o = run_sparse_attn_v41(
                        q=q, layer_id=li, cache=kv_c, attn_sink=ly.attn_sink, start_pos=st_pos, freqs_cis=ff,
                        window_kv=win_kv, window_topk_idxs=win_idxs,
                        comp_topk_idxs=(kv_c.cur_topk_idxs if ly.compress_ratio > 0 else None),
                        softmax_scale=SOFTMAX_SCALE_V41, apply_inv_rope=True,
                    )
                    o_grp = o.view(1, sub_s, O_GROUPS, (N_HEADS * HEAD_DIM) // O_GROUPS)
                    fp8_act_quant_dequant_1x32(o_grp, inplace=True)
                    attn_out = ly.wo_b.forward_batch(ly.wo_a.forward_batch(o_grp))
                    h_mid = triton_hc_writeback(h_sub, attn_out, attn_post, attn_comb)

                    ffn_pre, ffn_post, ffn_comb, normed_f = triton_hc_pre_and_norm_v41(
                        h_mid, attn_pre, ly.hc_ffn_fn, ly.hc_ffn_base, ly.hc_ffn_scale, ly.ffn_norm_w,
                        hc_eps=HC_EPS, rms_eps=RMS_NORM_EPS, hc_sinkhorn_iters=n_it,
                        tmp_buf=runner._hc_dot_tmp if sub_s == 1 else None,
                    )
                    shared_out = ly.shared_expert.forward_batch(normed_f)
                    r_idx, r_sc = runner.router_ctrl.gpu_topk6_raw(li, ly.gate, normed_f, image_mask=None)
                    ri2 = r_idx.view(sub_s, -1)[:, :TOP_K_OFFICIAL]
                    rs2 = r_sc.view(sub_s, -1)[:, :TOP_K_OFFICIAL]

                    h_list[ti].copy_(h_mid, non_blocking=False)
                    pm_list[ti].copy_(ffn_pre, non_blocking=False)
                    ffn_post_l.append(ffn_post.detach().cpu())
                    ffn_comb_l.append(ffn_comb.detach().cpu())
                    shared_l.append(shared_out.detach().cpu())
                    normed_f_all[s0:s1].copy_(normed_f.view(sub_s, D_HIDDEN))
                    r_idx_all[s0:s1].copy_(ri2)
                    r_sc_all[s0:s1].copy_(rs2)

                n_ram, n_cold = self.moe_pool.execute_layer_moe(
                    li=li, x_gpu=normed_f_all, r_idx_gpu=r_idx_all, r_sc_gpu=r_sc_all,
                    out_f32=routed_f32_all, ablated_set=None, gpu_skip_set=None,
                    sub_step=min(128, max(1, N_all)), slots_f32=None,
                )
                tot_ram += int(n_ram)
                tot_cold += int(n_cold)

                for ti, t in enumerate(trajs):
                    s0, s1 = offsets[ti]
                    sub_s = s1 - s0
                    h_mid = h_list[ti].to(device=gpu, non_blocking=False)
                    shared_sub = shared_l[ti].to(device=gpu, non_blocking=False)
                    post_sub = ffn_post_l[ti].to(device=gpu, non_blocking=False)
                    comb_sub = ffn_comb_l[ti].to(device=gpu, non_blocking=False)
                    r_f32 = routed_f32_all[s0:s1]

                    h_next = triton_hc_writeback_sum2(
                        h_mid, r_f32.to(torch.bfloat16).view(1, sub_s, D_HIDDEN), shared_sub, post_sub, comb_sub
                    )

                    # Live state-dependent CartridgeBank execution (1..100+ cards BARE, zero router!)
                    if t.bank is not None and not t.bank.is_empty():
                        t.bank.last_hits.clear()
                        t.bank.apply_inplace(li, h_next)
                        for cid, val in t.bank.last_hits.items():
                            if val > t.bank_hits.get(cid, 0.0):
                                t.bank_hits[cid] = val

                    # Optional static diagnostic vector addition
                    if t.add_vec and li in t.add_vec:
                        dv = t.add_vec[li].to(gpu, dtype=torch.float32).view(1, 1, HC_MULT, D_HIDDEN)
                        if t.add_all_tokens or sub_s == 1:
                            h_next = (h_next.float() + dv).to(torch.bfloat16)
                        else:
                            h_next = h_next.clone()
                            h_next[:, -1:, :, :] = (h_next[:, -1:, :, :].float() + dv).to(torch.bfloat16)

                    # Optional recordings (after cartridge/vector hook so cascaded observations are exact)
                    if t.record_h_last and t.h_last is not None:
                        t.h_last[li].copy_(h_next[0, -1], non_blocking=False)
                    if t.record_h_last_layers and li in t.record_h_last_layers:
                        t.h_last_map[li] = h_next[0, -1].detach().cpu().clone()
                    if t.record_u_all_layers and li in t.record_u_all_layers:
                        t.u_all_map[li] = h_next[0].float().mean(dim=1).to(torch.bfloat16).cpu()
                    if t.record_h_all_layers and li in t.record_h_all_layers:
                        t.h_all_map[li] = h_next[0].detach().cpu().clone()

                    h_list[ti].copy_(h_next, non_blocking=False)

                if verbose and li in (0, 19, 39):
                    print(
                        f"  [{tag}] L{li:02d}/39 ram={n_ram:3d} cold={n_cold:3d} "
                        f"{time.perf_counter()-t0:5.1f}s VRAM={vram_alloc_gib():.2f}G",
                        flush=True,
                    )

            for ti, t in enumerate(trajs):
                self.kv_pool[kvi[ti]].advance_batch(len(t.ids))
                hl = h_list[ti][:, -1:, :, :].to(gpu)
                pl = pm_list[ti][:, -1:].to(gpu)
                hf = triton_hc_collapse_v41(hl, pl)
                hn = triton_rmsnorm(hf, runner.final_norm_w, eps=RMS_NORM_EPS)
                t.logits_last = runner.run_lm_head(hn).detach().float().cpu().reshape(-1)
        finally:
            runner.router_ctrl.fixed_k = saved_k
            runner.router_ctrl.dynamic_enabled = saved_dyn
            del h_list, pm_list, normed_f_all, routed_f32_all, r_idx_all, r_sc_all
            torch.cuda.empty_cache()

        return {
            "tag": tag,
            "n": n_t,
            "toks": N_all,
            "sec": round(time.perf_counter() - t0, 2),
            "ram": tot_ram,
            "cold": tot_cold,
            "vram": round(vram_peak_gib(), 3),
        }

    @torch.no_grad()
    def run_batch(
        self,
        trajs: List[V41CartridgeTraj],
        tag: str = "V41",
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run an arbitrary number of independent prefill trajectories in safe VRAM-bounded chunks."""
        stats: List[Dict[str, Any]] = []
        bs = self.kv_pool_size
        n_chunks = (len(trajs) + bs - 1) // bs
        for ci in range(n_chunks):
            sub = trajs[ci * bs : (ci + 1) * bs]
            ctag = f"{tag}-{ci+1}/{n_chunks}" if n_chunks > 1 else tag
            st = self._run_chunk(sub, kv_indices=list(range(len(sub))), reset_kv=True, tag=ctag, verbose=verbose)
            stats.append(st)
            if verbose and n_chunks > 1:
                print(
                    f"  >>> [{ctag}] done n={st['n']} toks={st['toks']} in {st['sec']}s | PeakVRAM={st['vram']}G",
                    flush=True,
                )
        return stats

    @torch.no_grad()
    def generate_lockstep(
        self,
        trajs: List[V41CartridgeTraj],
        max_new_tokens: int = 32,
        rep_penalty: float = 1.05,
        tag: str = "GEN",
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """Exact lockstep multi-trajectory greedy generation with live CartridgeBank & KV reuse."""
        assert len(trajs) <= self.kv_pool_size, f"Max lockstep batch is {self.kv_pool_size}, got {len(trajs)}"
        t0 = time.perf_counter()
        self._run_chunk(trajs, kv_indices=list(range(len(trajs))), reset_kv=True, tag=f"{tag}-PF", verbose=verbose)

        eos_id = int(self.runner.eos_token_id)
        hists = [list(t.ids) for t in trajs]
        gens: List[List[int]] = [[] for _ in trajs]
        first_logits = [t.logits_last.clone() for t in trajs]
        first_hits = [dict(t.bank_hits) for t in trajs]
        all_hits = [dict(t.bank_hits) for t in trajs]
        done = [False] * len(trajs)

        for step in range(int(max_new_tokens)):
            act_i: List[int] = []
            for i, t in enumerate(trajs):
                if done[i]:
                    continue
                lg = t.logits_last.float().clone()
                if rep_penalty > 1.0 and gens[i]:
                    uniq = list(set(gens[i][-64:]))
                    idx_t = torch.tensor(uniq, dtype=torch.long)
                    vals = lg.index_select(0, idx_t)
                    vals = torch.where(vals > 0.0, vals / rep_penalty, vals * rep_penalty)
                    lg.index_copy_(0, idx_t, vals)
                nxt = int(torch.argmax(lg).item())
                gens[i].append(nxt)
                hists[i].append(nxt)
                if t.bank is not None and hasattr(t.bank, "on_token_decoded"):
                    t.bank.on_token_decoded(self.tok.decode([nxt], skip_special_tokens=False))
                if nxt == eos_id:
                    done[i] = True
                    continue
                ctx4 = hists[i][-4:]
                self.runner.engram.hash_state.reset(batch_size=1)
                h4 = self.runner.engram.hash_state.update_batch(torch.tensor([ctx4], dtype=torch.long))
                t.ids = [nxt]
                t.engram_emb = [
                    self.runner.engram.fetch_embeddings_batch(sl, h4[:, -1:, sl, :]).clone()
                    for sl in (0, 1)
                ]
                act_i.append(i)
            if not act_i or step == int(max_new_tokens) - 1:
                break
            self._run_chunk(
                [trajs[i] for i in act_i],
                kv_indices=act_i,
                reset_kv=False,
                tag=f"{tag}-S{step+1}",
                verbose=False,
            )
            for i in act_i:
                for cid, val in trajs[i].bank_hits.items():
                    if val > all_hits[i].get(cid, 0.0):
                        all_hits[i][cid] = val
            if verbose and (step + 1) in (1, 10, 20, 40, int(max_new_tokens) - 1):
                print(
                    f"  [{tag}] step {step+1}/{max_new_tokens} active={len(act_i)} "
                    f"elapsed={time.perf_counter()-t0:.1f}s VRAM={vram_alloc_gib():.2f}G",
                    flush=True,
                )

        out: List[Dict[str, Any]] = []
        for i, t in enumerate(trajs):
            out.append({
                "name": t.name,
                "text": self.tok.decode(gens[i], skip_special_tokens=True).strip(),
                "gen_ids": gens[i],
                "n_tokens": len(gens[i]),
                "first_logits": first_logits[i],
                "prefill_hits": first_hits[i],
                "all_hits": all_hits[i],
                "final_hits": dict(t.bank_hits),
            })
        return out

    def close(self) -> None:
        self.runner.expert_cache.cache.clear()
        self._pinned_slab = None
        del self.kv_pool
        self.moe_pool.release(empty_cache=True)
        self.runner.close()
        gc.collect()
        torch.cuda.empty_cache()
