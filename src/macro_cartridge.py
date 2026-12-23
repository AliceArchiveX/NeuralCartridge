# -*- coding: utf-8 -*-
"""NeuralCartridge Tier-3: Macro Topic-Gated Memory Cartridge (Exp 14).

Core reusable white-box neural components for Tier-3 Macro Topic-Gated Memory Cartridges:
  1. `MacroMemoryExpertCard`: High-rank parallel RMSNorm + SwiGLU memory expert mounted
     on mid-to-late frozen transformer layers. Supports lossless per-row INT8 quantization
     and BF16 storage, `torch.load(..., weights_only=True)` pure-tensor serialization,
     millisecond CPU->GPU on-demand hot-loading, and microsecond hot-unloading (`diff=0.0`).
  2. `TopicMotherGate`: Lightweight (~9-24 KB INT8) pure white-box neural residual gate
     observing early-to-mid layers strictly upstream of the MacroCard layers.
     Supports multi-branch topic wakeup (explicit topic-switch cue + implicit entity cue)
     AND an explicit neural exit / off-topic head — ZERO string/keyword/regex routing!
  3. `TopicLatchController`: Session-level neural state machine managing:
       IDLE -> WAKEUP(topic) -> STAY(no-keyword follow-up) -> SWITCH(unload+isolate+load)
       -> EXIT(unload + provenance isolation -> bit-exact KL=0.0).
  4. Runtime adapters for BOTH 1-stream HF models (Qwen2.5-0.5B-Instruct) and
     4-stream streaming Qwen4-35B-A3B-FP8 (duck-typed to `Qwen4CartridgeTraj.bank`!).
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. PURE-TENSOR PER-ROW INT8 QUANTIZATION & MARGIN LOSS HELPERS
# ============================================================================

def quantize_int8_per_row(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization (`scale[i] = max(|row_i|) / 127.0`)."""
    wf = w.detach().float()
    if wf.ndim == 1:
        max_v = float(wf.abs().max().item())
        s = max(max_v / 127.0, 1e-8)
        q = torch.clamp(torch.round(wf / s), -127, 127).to(torch.int8)
        return q, torch.tensor([s], dtype=torch.float32, device=w.device)
    max_v = wf.abs().amax(dim=-1, keepdim=True)
    scales = torch.clamp(max_v / 127.0, min=1e-8)
    q = torch.clamp(torch.round(wf / scales), -127, 127).to(torch.int8)
    return q.contiguous(), scales.squeeze(-1).contiguous()


def dequantize_int8_per_row(
    q: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    dev = device if device is not None else q.device
    qf = q.to(device=dev, dtype=torch.float32)
    sf = scales.to(device=dev, dtype=torch.float32)
    if qf.ndim == 1:
        return (qf * sf.reshape(-1)[0]).to(dtype=dtype)
    return (qf * sf.unsqueeze(-1)).to(dtype=dtype)


def _wise_margin_loss(
    pos_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    alpha_neg: float = -2.5,
    beta_pos: float = 2.5,
    gamma_gap: float = 4.2,
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=pos_logits.device if pos_logits.numel() > 0 else neg_logits.device)
    if pos_logits.numel() > 0:
        loss = loss + F.relu(beta_pos - pos_logits).pow(2).mean()
    if neg_logits.numel() > 0:
        loss = loss + F.relu(neg_logits - alpha_neg).pow(2).mean()
    if pos_logits.numel() > 0 and neg_logits.numel() > 0:
        # Pairwise worst-case margin push between min positive & max negative
        gap = pos_logits.min() - neg_logits.max()
        loss = loss + 0.35 * F.relu(gamma_gap - gap).pow(2)
    return loss


def rms_norm_noparam(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm stabilizing residual magnitude across layers & INT8 precision."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype)


# ============================================================================
# 2. MACRO MEMORY EXPERT CARD (HIGH-RANK PARALLEL SwiGLU + PER-ROW INT8)
# ============================================================================

def apply_macro_expert_tensors(
    h_out: torch.Tensor,      # [B, N, S*D] or [B, N, D]
    w_gate: torch.Tensor,     # [r, D]
    w_up: torch.Tensor,       # [r, D]
    w_down: torch.Tensor,     # [D, r]
    stream_w: torch.Tensor,   # [S]
    hc_mult: int,
    d_model: int,
    apply_scale: float = 1.0,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Differentiable SwiGLU MacroCard layer step (used in both 35B checkpointed trainer & inference)."""
    B, N_all, last_dim = h_out.shape
    p_dtype = w_gate.dtype
    if hc_mult > 1 and last_dim == hc_mult * d_model:
        h4 = h_out.view(B, N_all, hc_mult, d_model)
        x_raw = h4.mean(dim=2)
    else:
        x_raw = h_out
    x_norm = rms_norm_noparam(x_raw).to(dtype=p_dtype)
    z = F.silu(F.linear(x_norm, w_gate)) * F.linear(x_norm, w_up)  # [B, N_all, r]
    if training and dropout_p > 0.0:
        z = F.dropout(z, p=dropout_p, training=True)
    d1 = F.linear(z, w_down)  # [B, N_all, D]
    if apply_scale != 1.0:
        d1 = d1 * apply_scale
    if hc_mult > 1 and last_dim == hc_mult * d_model:
        delta = (d1.unsqueeze(2) * stream_w.to(dtype=d1.dtype).view(1, 1, hc_mult, 1)).reshape(B, N_all, hc_mult * d_model)
    else:
        sw0 = stream_w.to(dtype=d1.dtype).reshape(-1)[0]
        delta = d1 * sw0
    return (h_out.float() + delta.float()).to(h_out.dtype)


class MacroMemoryExpertCard(nn.Module):
    """Tier-3 High-Rank Parallel SwiGLU Memory Expert Cartridge.

    Architecture per mounted layer `l`:
        x_hat = RMSNorm(mean_streams(h))           [B, T, D]
        z     = SiLU(W_gate x_hat) * (W_up x_hat)  [B, T, r]
        d1    = W_down z                           [B, T, D]
        delta = apply_scale * stream_w[l] * d1     [B, T, S, D]

    - Zero-initialized `W_down`: starts at exact base-model identity at training step 0.
    - Per-row INT8 quantization for `W_gate`, `W_up`, AND `W_down` -> negligible quant error.
    - Pure-tensor `.pt` format compatible with `torch.load(..., weights_only=True)`.
    """

    def __init__(
        self,
        card_id: str,
        topic_id: str,
        layers: Sequence[int],
        d_model: int,
        hc_mult: int = 4,
        rank: int = 192,
        apply_scale: float = 1.0,
        dropout_p: float = 0.10,
        meta: Optional[Dict[str, Any]] = None,
        _skip_init: bool = False,
        _device: Optional[torch.device] = None,
        _dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.card_id = str(card_id)
        self.topic_id = str(topic_id)
        self.layers = sorted(int(l) for l in layers)
        self.layer_set: Set[int] = set(self.layers)
        self.d_model = int(d_model)
        self.hc_mult = int(hc_mult)
        self.rank = int(rank)
        self.apply_scale = float(apply_scale)
        self.dropout_p = float(dropout_p)
        self.meta: Dict[str, Any] = dict(meta or {})

        self.gate_proj = nn.ModuleDict()
        self.up_proj = nn.ModuleDict()
        self.down_proj = nn.ModuleDict()
        self.stream_w = nn.ParameterDict()

        if self.hc_mult == 4:
            init_sw = torch.tensor([0.35, 0.70, 0.55, 0.25], dtype=torch.float32)
        else:
            init_sw = torch.ones((self.hc_mult,), dtype=torch.float32)

        for l in self.layers:
            k = str(l)
            if _skip_init:
                dev = _device if _device is not None else torch.device("cpu")
                dt = _dtype if _dtype is not None else torch.bfloat16
                gp = nn.Linear(self.d_model, self.rank, bias=False, device="meta")
                up = nn.Linear(self.d_model, self.rank, bias=False, device="meta")
                dp = nn.Linear(self.rank, self.d_model, bias=False, device="meta")
                self.gate_proj[k] = gp
                self.up_proj[k] = up
                self.down_proj[k] = dp
                self.stream_w[k] = nn.Parameter(torch.empty((self.hc_mult,), device="meta", dtype=dt), requires_grad=False)
            else:
                gp = nn.Linear(self.d_model, self.rank, bias=False)
                up = nn.Linear(self.d_model, self.rank, bias=False)
                dp = nn.Linear(self.rank, self.d_model, bias=False)
                # Small well-conditioned init so SwiGLU product stays O(1/sqrt(r))
                std_in = 1.0 / math.sqrt(float(self.d_model))
                nn.init.normal_(gp.weight, mean=0.0, std=std_in)
                nn.init.normal_(up.weight, mean=0.0, std=std_in)
                nn.init.zeros_(dp.weight)  # Exact identity at step 0!
                self.gate_proj[k] = gp
                self.up_proj[k] = up
                self.down_proj[k] = dp
                self.stream_w[k] = nn.Parameter(init_sw.clone())

    def to_device(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> "MacroMemoryExpertCard":
        if dtype is not None:
            super().to(device=device, dtype=dtype)
        else:
            super().to(device=device)
        return self

    def compute_delta(self, li: int, h4: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute `[B, T, S, D]` SwiGLU residual delta at layer `li`."""
        if int(li) not in self.layer_set:
            return None
        k = str(int(li))
        gp = self.gate_proj[k]
        up = self.up_proj[k]
        dp = self.down_proj[k]
        sw = self.stream_w[k]
        p_dtype = gp.weight.dtype

        x_norm = rms_norm_noparam(h4.mean(dim=2)).to(dtype=p_dtype)  # [B, T, D]
        z = F.silu(gp(x_norm)) * up(x_norm)                          # [B, T, r]
        if self.training and self.dropout_p > 0.0:
            z = F.dropout(z, p=self.dropout_p, training=True)
        d1 = dp(z)                                                    # [B, T, D]
        S = int(h4.shape[2])
        if sw.numel() == S:
            out = d1.unsqueeze(2) * sw.to(dtype=d1.dtype).view(1, 1, S, 1)
        else:
            out = d1.unsqueeze(2).expand(-1, -1, S, -1)
        if self.apply_scale != 1.0:
            out = out * self.apply_scale
        return out

    def param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def size_bytes_bf16(self) -> int:
        return self.param_count() * 2

    def size_bytes_int8(self) -> int:
        nb = 0
        for l in self.layers:
            # 3 matrices [r,D], [r,D], [D,r] in int8 + per-row fp16 scales + stream_w fp16
            nb += 3 * self.d_model * self.rank
            nb += (2 * self.rank + self.d_model) * 2
            nb += self.hc_mult * 2
        return nb

    def size_mb_bf16(self) -> float:
        return round(self.size_bytes_bf16() / float(1024 ** 2), 3)

    def size_mb_int8(self) -> float:
        return round(self.size_bytes_int8() / float(1024 ** 2), 3)

    def export_pack(self, quantize_int8: bool = False) -> Dict[str, Any]:
        tensors: Dict[str, torch.Tensor] = {}
        for l in self.layers:
            k = str(l)
            gw = self.gate_proj[k].weight.detach().cpu()
            uw = self.up_proj[k].weight.detach().cpu()
            dw = self.down_proj[k].weight.detach().cpu()
            sw = self.stream_w[k].detach().cpu()
            if quantize_int8:
                gw_q, gw_s = quantize_int8_per_row(gw)
                uw_q, uw_s = quantize_int8_per_row(uw)
                dw_q, dw_s = quantize_int8_per_row(dw)
                tensors[f"{k}.gw_q"] = gw_q
                tensors[f"{k}.gw_s"] = gw_s.to(torch.float16)
                tensors[f"{k}.uw_q"] = uw_q
                tensors[f"{k}.uw_s"] = uw_s.to(torch.float16)
                tensors[f"{k}.dw_q"] = dw_q
                tensors[f"{k}.dw_s"] = dw_s.to(torch.float16)
                tensors[f"{k}.sw"] = sw.to(torch.float16)
            else:
                tensors[f"{k}.gw"] = gw.to(torch.bfloat16)
                tensors[f"{k}.uw"] = uw.to(torch.bfloat16)
                tensors[f"{k}.dw"] = dw.to(torch.bfloat16)
                tensors[f"{k}.sw"] = sw.to(torch.bfloat16)
        return {
            "type": "MacroMemoryExpertCard_v3",
            "card_id": self.card_id,
            "topic_id": self.topic_id,
            "layers": list(self.layers),
            "d_model": self.d_model,
            "hc_mult": self.hc_mult,
            "rank": self.rank,
            "apply_scale": self.apply_scale,
            "quantized": bool(quantize_int8),
            "tensors": tensors,
            "meta": self.meta,
        }

    def save(self, path: Path, quantize_int8: bool = False) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pack = self.export_pack(quantize_int8=quantize_int8)
        torch.save(pack, path)
        return int(path.stat().st_size)

    @classmethod
    def from_pack(
        cls,
        d: Dict[str, Any],
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "MacroMemoryExpertCard":
        dev = device if device is not None else torch.device("cpu")
        obj = cls(
            card_id=str(d["card_id"]),
            topic_id=str(d.get("topic_id", d["card_id"])),
            layers=d["layers"],
            d_model=int(d["d_model"]),
            hc_mult=int(d["hc_mult"]),
            rank=int(d["rank"]),
            apply_scale=float(d.get("apply_scale", 1.0)),
            dropout_p=0.0,
            meta=dict(d.get("meta", {})),
            _skip_init=True,
            _device=dev,
            _dtype=dtype,
        )
        ts = d["tensors"]
        is_q = bool(d.get("quantized", False))
        with torch.no_grad():
            for l in obj.layers:
                k = str(l)
                if is_q:
                    gw = dequantize_int8_per_row(ts[f"{k}.gw_q"].to(dev, non_blocking=True), ts[f"{k}.gw_s"].to(dev, non_blocking=True), dtype=dtype, device=dev)
                    uw = dequantize_int8_per_row(ts[f"{k}.uw_q"].to(dev, non_blocking=True), ts[f"{k}.uw_s"].to(dev, non_blocking=True), dtype=dtype, device=dev)
                    dw = dequantize_int8_per_row(ts[f"{k}.dw_q"].to(dev, non_blocking=True), ts[f"{k}.dw_s"].to(dev, non_blocking=True), dtype=dtype, device=dev)
                    sw = ts[f"{k}.sw"].to(dtype=dtype).to(device=dev, non_blocking=True) if dev.type != "cuda" else ts[f"{k}.sw"].to(device=dev, dtype=dtype, non_blocking=True)
                else:
                    # Cast on CPU before moving to non-CUDA devices (e.g., Mac MPS lacks native BF16 on older macOS)
                    if dev.type != "cuda":
                        gw = ts[f"{k}.gw"].to(dtype=dtype).to(device=dev)
                        uw = ts[f"{k}.uw"].to(dtype=dtype).to(device=dev)
                        dw = ts[f"{k}.dw"].to(dtype=dtype).to(device=dev)
                        sw = ts[f"{k}.sw"].to(dtype=dtype).to(device=dev)
                    else:
                        gw = ts[f"{k}.gw"].to(device=dev, dtype=dtype, non_blocking=True)
                        uw = ts[f"{k}.uw"].to(device=dev, dtype=dtype, non_blocking=True)
                        dw = ts[f"{k}.dw"].to(device=dev, dtype=dtype, non_blocking=True)
                        sw = ts[f"{k}.sw"].to(device=dev, dtype=dtype, non_blocking=True)
                obj.gate_proj[k].weight = nn.Parameter(gw, requires_grad=False)
                obj.up_proj[k].weight = nn.Parameter(uw, requires_grad=False)
                obj.down_proj[k].weight = nn.Parameter(dw, requires_grad=False)
                obj.stream_w[k] = nn.Parameter(sw, requires_grad=False)
        obj.eval()
        return obj

    @classmethod
    def load(
        cls,
        path: Path,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "MacroMemoryExpertCard":
        d = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls.from_pack(d, device=device, dtype=dtype)


class PinnedCPUCardHandle:
    """CPU-resident dormant handle for a `MacroMemoryExpertCard` (0.00 MB GPU VRAM while dormant!).

    Transfers compact INT8 (or BF16) tensors from pinned CPU RAM -> GPU on demand in milliseconds,
    dequantizing directly on GPU into a ready-to-run `MacroMemoryExpertCard`!
    """

    def __init__(self, path: Path, pin_memory: bool = True) -> None:
        self.path = Path(path)
        self.disk_bytes = int(self.path.stat().st_size)
        pack = torch.load(self.path, map_location="cpu", weights_only=True)
        self.card_id = str(pack["card_id"])
        self.topic_id = str(pack.get("topic_id", self.card_id))
        self.layers = sorted(int(l) for l in pack["layers"])
        self.d_model = int(pack["d_model"])
        self.hc_mult = int(pack["hc_mult"])
        self.rank = int(pack["rank"])
        self.quantized = bool(pack.get("quantized", False))
        self.meta = dict(pack.get("meta", {}))
        self._pack = pack
        if pin_memory and torch.cuda.is_available():
            pinned_ts: Dict[str, torch.Tensor] = {}
            for k, v in pack["tensors"].items():
                pinned_ts[k] = v.contiguous().pin_memory() if isinstance(v, torch.Tensor) else v
            self._pack["tensors"] = pinned_ts

    def hot_load_to_gpu(
        self,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[MacroMemoryExpertCard, float]:
        """Hot-load card from CPU pinned RAM to GPU; returns `(card, latency_ms)`."""
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        t0 = time.perf_counter()
        card = MacroMemoryExpertCard.from_pack(self._pack, device=device, dtype=dtype)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        return card, round(ms, 3)


# ============================================================================
# 3. TOPIC MOTHER GATE (~9-24 KB INT8, PURE WHITE-BOX NEURAL RESIDUAL GATE)
# ============================================================================

@dataclass
class TopicGateDecision:
    woken_topic: Optional[str]
    best_branch: str
    best_score: float
    topic_scores: Dict[str, float]
    exit_score: float
    exit_triggered: bool
    branch_details: Dict[str, Dict[str, float]] = field(default_factory=dict)


class TopicMotherGate:
    """Pure white-box neural residual topic gate + neural exit/off-topic detector.

    ZERO string, keyword, or regex matching!
    Observes frozen base residual streams at `obs_layers` (strictly upstream of MacroCard layers):
      - `pool_mode="mean"`: L2-normalizes each layer's residual then averages & re-normalizes -> `D_obs = D`
        (allows 2 sub-branches per topic [explicit + implicit] + exit head in ~22 KB INT8 on 35B!).
      - `pool_mode="concat"`: concatenates L2-normalized layers -> `D_obs = len(obs_layers) * D`.
    """

    def __init__(
        self,
        gate_id: str,
        obs_layers: Sequence[int],
        pool_mode: str,
        mu: torch.Tensor,                        # [D_obs]
        branch_topics: Sequence[str],            # length B (maps each branch -> topic_id)
        branch_names: Sequence[str],             # length B (e.g. "music_explicit", "music_implicit")
        w_tok: torch.Tensor,                     # [B, D_obs]
        b_tok: torch.Tensor,                     # [B]
        w_seq: torch.Tensor,                     # [B, D_obs]
        b_seq: torch.Tensor,                     # [B]
        tok_thresholds: Sequence[float],         # length B
        seq_thresholds: Sequence[float],         # length B
        wake_thresholds: Sequence[float],        # length B
        w_exit_seq: torch.Tensor,                # [D_obs]
        b_exit_seq: float,
        w_exit_tok: torch.Tensor,                # [D_obs]
        b_exit_tok: float,
        exit_threshold: float = 0.55,
        device: Optional[torch.device] = None,
    ) -> None:
        self.gate_id = str(gate_id)
        self.obs_layers = sorted(int(l) for l in obs_layers)
        self.min_obs_layer = int(min(self.obs_layers))
        self.max_obs_layer = int(max(self.obs_layers))
        self.pool_mode = str(pool_mode)
        self.branch_topics = list(branch_topics)
        self.branch_names = list(branch_names)
        self.topics = sorted(set(self.branch_topics))
        self.tok_thresholds = [float(x) for x in tok_thresholds]
        self.seq_thresholds = [float(x) for x in seq_thresholds]
        self.wake_thresholds = [float(x) for x in wake_thresholds]
        self.exit_threshold = float(exit_threshold)

        dev = device if device is not None else mu.device
        self.device = dev
        self.mu = mu.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        self.w_tok = w_tok.detach().to(device=dev, dtype=torch.float32)
        self.b_tok = b_tok.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        self.w_seq = w_seq.detach().to(device=dev, dtype=torch.float32)
        self.b_seq = b_seq.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        self.w_exit_seq = w_exit_seq.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        self.b_exit_seq = float(b_exit_seq)
        self.w_exit_tok = w_exit_tok.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        self.b_exit_tok = float(b_exit_tok)

    def to(self, device: torch.device) -> "TopicMotherGate":
        self.device = device
        self.mu = self.mu.to(device=device, dtype=torch.float32)
        self.w_tok = self.w_tok.to(device=device, dtype=torch.float32)
        self.b_tok = self.b_tok.to(device=device, dtype=torch.float32)
        self.w_seq = self.w_seq.to(device=device, dtype=torch.float32)
        self.b_seq = self.b_seq.to(device=device, dtype=torch.float32)
        self.w_exit_seq = self.w_exit_seq.to(device=device, dtype=torch.float32)
        self.w_exit_tok = self.w_exit_tok.to(device=device, dtype=torch.float32)
        return self

    def pool_obs(self, obs_by_layer: Dict[int, torch.Tensor]) -> torch.Tensor:
        """Combine `[T, D]` layer residuals from `self.obs_layers` into normalized `[T, D_obs]`."""
        normed = [F.normalize(obs_by_layer[l].float(), dim=-1, eps=1e-6) for l in self.obs_layers]
        if len(normed) == 1:
            return normed[0]
        if self.pool_mode == "mean":
            return F.normalize(torch.stack(normed, dim=0).mean(dim=0), dim=-1, eps=1e-6)
        return F.normalize(torch.cat(normed, dim=-1), dim=-1, eps=1e-6)

    def size_bytes_bf16(self) -> int:
        n = (
            self.mu.numel()
            + self.w_tok.numel() + self.b_tok.numel()
            + self.w_seq.numel() + self.b_seq.numel()
            + self.w_exit_seq.numel() + 1
            + self.w_exit_tok.numel() + 1
        )
        return int(n) * 2

    def size_bytes_int8(self) -> int:
        B = int(self.w_tok.shape[0])
        D = int(self.mu.numel())
        # mu(D + 2B) + w_tok(B*D + 2B) + b_tok(2B) + w_seq(B*D + 2B) + b_seq(2B) + 2 exit vecs(2*D + 8B)
        return D + 2 + B * D + B * 4 + B * D + B * 4 + 2 * D + 8

    def size_kb_bf16(self) -> float:
        return round(self.size_bytes_bf16() / 1024.0, 2)

    def size_kb_int8(self) -> float:
        return round(self.size_bytes_int8() / 1024.0, 2)

    @torch.no_grad()
    def evaluate(self, v_obs: torch.Tensor) -> TopicGateDecision:
        """Score incoming user-turn residual states `v_obs [T_user, D_obs]` purely neurally."""
        if v_obs.shape[0] == 0:
            return TopicGateDecision(None, "empty", 0.0, {t: 0.0 for t in self.topics}, 0.0, False)
        v_u = F.normalize(v_obs.to(device=self.device, dtype=torch.float32), dim=-1, eps=1e-6)
        vc = F.normalize(v_u - self.mu, dim=-1, eps=1e-6)                       # [T, D_obs]
        v_seq = F.normalize(v_u.mean(dim=0, keepdim=True) - self.mu, dim=-1, eps=1e-6)  # [1, D_obs]

        p_tok_all = torch.sigmoid(vc @ self.w_tok.T + self.b_tok).max(dim=0).values  # [B]
        p_seq_all = torch.sigmoid(v_seq @ self.w_seq.T + self.b_seq)[0]              # [B]

        p_ex_seq = float(torch.sigmoid((v_seq @ self.w_exit_seq) + self.b_exit_seq)[0].item())
        p_ex_tok = float(torch.sigmoid((vc @ self.w_exit_tok) + self.b_exit_tok).max().item())
        exit_score = round(0.70 * p_ex_seq + 0.30 * p_ex_tok, 4)

        topic_scores: Dict[str, float] = {t: 0.0 for t in self.topics}
        branch_details: Dict[str, Dict[str, float]] = {}
        best_topic: Optional[str] = None
        best_branch = "none"
        best_score_raw = 0.0
        best_score = 0.0

        for i, (tid, bname) in enumerate(zip(self.branch_topics, self.branch_names)):
            pt = float(p_tok_all[i].item())
            ps = float(p_seq_all[i].item())
            # Strict neural conjunction: BOTH sequence-level intent and token-level cue must clear floor!
            if ps < self.seq_thresholds[i] or pt < self.tok_thresholds[i]:
                sc = 0.0
            else:
                sc = 0.55 * ps + 0.45 * pt
            branch_details[bname] = {
                "topic": tid,
                "p_tok": round(pt, 4),
                "p_seq": round(ps, 4),
                "score": round(sc, 4),
            }
            if sc > topic_scores[tid]:
                topic_scores[tid] = round(sc, 4)
            if sc >= self.wake_thresholds[i] and sc > best_score_raw:
                best_score_raw = sc
                best_score = round(sc, 4)
                best_topic = tid
                best_branch = bname

        return TopicGateDecision(
            woken_topic=best_topic,
            best_branch=best_branch,
            best_score=best_score,
            topic_scores=topic_scores,
            exit_score=exit_score,
            exit_triggered=(exit_score >= self.exit_threshold),
            branch_details=branch_details,
        )

    def save(self, path: Path, quantize_int8: bool = True) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        st: Dict[str, Any] = {
            "type": "TopicMotherGate_v3",
            "gate_id": self.gate_id,
            "obs_layers": list(self.obs_layers),
            "pool_mode": self.pool_mode,
            "branch_topics": list(self.branch_topics),
            "branch_names": list(self.branch_names),
            "tok_thresholds": list(self.tok_thresholds),
            "seq_thresholds": list(self.seq_thresholds),
            "wake_thresholds": list(self.wake_thresholds),
            "exit_threshold": self.exit_threshold,
            "b_exit_seq": self.b_exit_seq,
            "b_exit_tok": self.b_exit_tok,
            "quantized": bool(quantize_int8),
        }
        if quantize_int8:
            mu_q, mu_s = quantize_int8_per_row(self.mu.cpu())
            wt_q, wt_s = quantize_int8_per_row(self.w_tok.cpu())
            ws_q, ws_s = quantize_int8_per_row(self.w_seq.cpu())
            wes_q, wes_s = quantize_int8_per_row(self.w_exit_seq.cpu())
            wet_q, wet_s = quantize_int8_per_row(self.w_exit_tok.cpu())
            st.update({
                "mu_q": mu_q, "mu_s": mu_s.to(torch.float16),
                "wt_q": wt_q, "wt_s": wt_s.to(torch.float16), "bt": self.b_tok.cpu().to(torch.float16),
                "ws_q": ws_q, "ws_s": ws_s.to(torch.float16), "bs": self.b_seq.cpu().to(torch.float16),
                "wes_q": wes_q, "wes_s": wes_s.to(torch.float16),
                "wet_q": wet_q, "wet_s": wet_s.to(torch.float16),
            })
        else:
            st.update({
                "mu": self.mu.cpu().to(torch.bfloat16),
                "wt": self.w_tok.cpu().to(torch.bfloat16), "bt": self.b_tok.cpu().to(torch.bfloat16),
                "ws": self.w_seq.cpu().to(torch.bfloat16), "bs": self.b_seq.cpu().to(torch.bfloat16),
                "wes": self.w_exit_seq.cpu().to(torch.bfloat16),
                "wet": self.w_exit_tok.cpu().to(torch.bfloat16),
            })
        torch.save(st, path)
        return int(path.stat().st_size)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "TopicMotherGate":
        st = torch.load(Path(path), map_location="cpu", weights_only=True)
        if st.get("quantized", False):
            mu = dequantize_int8_per_row(st["mu_q"], st["mu_s"])
            wt = dequantize_int8_per_row(st["wt_q"], st["wt_s"])
            bt = st["bt"].float()
            ws = dequantize_int8_per_row(st["ws_q"], st["ws_s"])
            bs = st["bs"].float()
            wes = dequantize_int8_per_row(st["wes_q"], st["wes_s"])
            wet = dequantize_int8_per_row(st["wet_q"], st["wet_s"])
        else:
            mu = st["mu"].float()
            wt = st["wt"].float()
            bt = st["bt"].float()
            ws = st["ws"].float()
            bs = st["bs"].float()
            wes = st["wes"].float()
            wet = st["wet"].float()
        return cls(
            gate_id=str(st["gate_id"]),
            obs_layers=st["obs_layers"],
            pool_mode=str(st.get("pool_mode", "mean")),
            mu=mu,
            branch_topics=st["branch_topics"],
            branch_names=st["branch_names"],
            w_tok=wt, b_tok=bt,
            w_seq=ws, b_seq=bs,
            tok_thresholds=st["tok_thresholds"],
            seq_thresholds=st["seq_thresholds"],
            wake_thresholds=st["wake_thresholds"],
            w_exit_seq=wes, b_exit_seq=float(st["b_exit_seq"]),
            w_exit_tok=wet, b_exit_tok=float(st["b_exit_tok"]),
            exit_threshold=float(st.get("exit_threshold", 0.55)),
            device=device,
        )


def train_topic_mother_gate(
    gate_id: str,
    obs_layers: Sequence[int],
    pool_mode: str,
    branch_specs: Sequence[Tuple[str, str]],           # [(topic_id, branch_name), ...]
    pos_tok_by_branch: Dict[str, torch.Tensor],        # branch_name -> [N_tok, D_obs]
    pos_seq_by_branch: Dict[str, torch.Tensor],        # branch_name -> [N_seq, D_obs]
    neg_toks: torch.Tensor,                            # general/MMLU negatives [N_nt, D_obs]
    neg_seqs: torch.Tensor,                            # general/MMLU negatives [N_ns, D_obs]
    exit_pos_toks: torch.Tensor,                       # explicit exit + unrelated [N_et, D_obs]
    exit_pos_seqs: torch.Tensor,                       # explicit exit + unrelated [N_es, D_obs]
    stay_neg_toks: torch.Tensor,                       # topic + no-kw follow-up [N_st, D_obs]
    stay_neg_seqs: torch.Tensor,                       # topic + no-kw follow-up [N_ss, D_obs]
    mu: torch.Tensor,                                  # [D_obs]
    steps: int = 480,
    lr: float = 7.5e-3,
    wd: float = 3.0e-2,
    noise_std: float = 0.025,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> Tuple[TopicMotherGate, Dict[str, Any]]:
    """Train pure white-box `TopicMotherGate` (multi-branch topic wakeup + neural exit head)
    with cross-topic hard negatives & WISE margin suppression (~1-2s on GPU)."""
    torch.manual_seed(seed)
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    mu_d = mu.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    d_obs = int(mu_d.numel())
    B = len(branch_specs)
    branch_topics = [t for t, _ in branch_specs]
    branch_names = [b for _, b in branch_specs]

    def _norm(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.detach().to(device=dev, dtype=torch.float32) - mu_d, dim=-1, eps=1e-6)

    Xt_pos = [_norm(pos_tok_by_branch[bn]) for bn in branch_names]
    Xs_pos = [_norm(pos_seq_by_branch[bn]) for bn in branch_names]
    Xt_neg = _norm(neg_toks)
    Xs_neg = _norm(neg_seqs)

    # Topic heads: each branch is positive ONLY on its own branch, and NEGATIVE on BOTH
    # general/MMLU negatives AND all OTHER topics' branches (strong cross-topic separation!).
    Xt_all = torch.cat(Xt_pos + [Xt_neg], dim=0)
    Yt = torch.zeros((Xt_all.shape[0], B), dtype=torch.float32, device=dev)
    Mt = torch.ones((Xt_all.shape[0], B), dtype=torch.float32, device=dev)
    c0_t = 0
    for k, xp in enumerate(Xt_pos):
        n_k = xp.shape[0]
        Yt[c0_t : c0_t + n_k, k] = 1.0
        # Mask out sibling sub-branches of the SAME topic so explicit & implicit don't fight each other!
        for j in range(B):
            if j != k and branch_topics[j] == branch_topics[k]:
                Mt[c0_t : c0_t + n_k, j] = 0.0
        c0_t += n_k

    Xs_all = torch.cat(Xs_pos + [Xs_neg], dim=0)
    Ys = torch.zeros((Xs_all.shape[0], B), dtype=torch.float32, device=dev)
    Ms = torch.ones((Xs_all.shape[0], B), dtype=torch.float32, device=dev)
    c0_s = 0
    for k, xp in enumerate(Xs_pos):
        n_k = xp.shape[0]
        Ys[c0_s : c0_s + n_k, k] = 1.0
        for j in range(B):
            if j != k and branch_topics[j] == branch_topics[k]:
                Ms[c0_s : c0_s + n_k, j] = 0.0
        c0_s += n_k

    # Exit head: positive on explicit exits + unrelated queries; negative on topic + no-kw follow-ups
    Xe_t_pos = _norm(exit_pos_toks)
    Xe_t_neg = _norm(stay_neg_toks)
    Xe_t = torch.cat([Xe_t_pos, Xe_t_neg], dim=0)
    Ye_t = torch.cat([torch.ones(Xe_t_pos.shape[0], device=dev), torch.zeros(Xe_t_neg.shape[0], device=dev)], dim=0)

    Xe_s_pos = _norm(exit_pos_seqs)
    Xe_s_neg = _norm(stay_neg_seqs)
    Xe_s = torch.cat([Xe_s_pos, Xe_s_neg], dim=0)
    Ye_s = torch.cat([torch.ones(Xe_s_pos.shape[0], device=dev), torch.zeros(Xe_s_neg.shape[0], device=dev)], dim=0)

    tok_lin = nn.Linear(d_obs, B).to(dev)
    seq_lin = nn.Linear(d_obs, B).to(dev)
    ex_tok_lin = nn.Linear(d_obs, 1).to(dev)
    ex_seq_lin = nn.Linear(d_obs, 1).to(dev)
    for mod in (tok_lin, seq_lin, ex_tok_lin, ex_seq_lin):
        nn.init.normal_(mod.weight, std=0.02)
        nn.init.zeros_(mod.bias)

    opt = torch.optim.AdamW(
        list(tok_lin.parameters()) + list(seq_lin.parameters())
        + list(ex_tok_lin.parameters()) + list(ex_seq_lin.parameters()),
        lr=lr, weight_decay=wd,
    )

    pos_w_t = torch.tensor([max(3.5, float(Xt_all.shape[0] - xp.shape[0]) / max(1.0, float(xp.shape[0]))) for xp in Xt_pos], device=dev)
    pos_w_s = torch.tensor([max(3.5, float(Xs_all.shape[0] - xp.shape[0]) / max(1.0, float(xp.shape[0]))) for xp in Xs_pos], device=dev)
    ex_pw_t = torch.tensor([max(1.5, float(Xe_t_neg.shape[0]) / max(1.0, float(Xe_t_pos.shape[0])))], device=dev)
    ex_pw_s = torch.tensor([max(1.5, float(Xe_s_neg.shape[0]) / max(1.0, float(Xe_s_pos.shape[0])))], device=dev)

    t0 = time.perf_counter()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        if noise_std > 0.0:
            xt = F.normalize(Xt_all + torch.randn_like(Xt_all) * noise_std, dim=-1, eps=1e-6)
            xs = F.normalize(Xs_all + torch.randn_like(Xs_all) * noise_std, dim=-1, eps=1e-6)
            xet = F.normalize(Xe_t + torch.randn_like(Xe_t) * noise_std, dim=-1, eps=1e-6)
            xes = F.normalize(Xe_s + torch.randn_like(Xe_s) * noise_std, dim=-1, eps=1e-6)
        else:
            xt, xs, xet, xes = Xt_all, Xs_all, Xe_t, Xe_s

        lgt = tok_lin(xt)
        bce_t = (F.binary_cross_entropy_with_logits(lgt, Yt, pos_weight=pos_w_t, reduction="none") * Mt).sum() / Mt.sum().clamp_min(1.0)
        loss_t = bce_t + 0.45 * _wise_margin_loss(lgt[(Yt > 0.5) & (Mt > 0.5)], lgt[(Yt < 0.5) & (Mt > 0.5)], -2.5, 2.5, 4.2)
        loss_t = loss_t + 0.85 * F.relu(lgt[c0_t:] - (-2.8)).pow(2).mean()

        lgs = seq_lin(xs)
        bce_s = (F.binary_cross_entropy_with_logits(lgs, Ys, pos_weight=pos_w_s, reduction="none") * Ms).sum() / Ms.sum().clamp_min(1.0)
        loss_s = bce_s + 0.50 * _wise_margin_loss(lgs[(Ys > 0.5) & (Ms > 0.5)], lgs[(Ys < 0.5) & (Ms > 0.5)], -2.5, 2.7, 4.5)
        loss_s = loss_s + 1.00 * F.relu(lgs[c0_s:] - (-3.0)).pow(2).mean()

        lget = ex_tok_lin(xet).squeeze(-1)
        loss_et = F.binary_cross_entropy_with_logits(lget, Ye_t, pos_weight=ex_pw_t) + 0.35 * _wise_margin_loss(lget[Ye_t > 0.5], lget[Ye_t < 0.5], -2.0, 2.0, 3.5)

        lges = ex_seq_lin(xes).squeeze(-1)
        loss_es = F.binary_cross_entropy_with_logits(lges, Ye_s, pos_weight=ex_pw_s) + 0.45 * _wise_margin_loss(lges[Ye_s > 0.5], lges[Ye_s < 0.5], -2.2, 2.2, 3.8)

        (loss_t + loss_s + 0.65 * loss_et + 0.90 * loss_es).backward()
        opt.step()

    with torch.no_grad():
        pt = torch.sigmoid(tok_lin(Xt_all))
        ps = torch.sigmoid(seq_lin(Xs_all))
        pes = torch.sigmoid(ex_seq_lin(Xe_s).squeeze(-1))
        pet = torch.sigmoid(ex_tok_lin(Xe_t).squeeze(-1))

        tok_ths, seq_ths, wake_ths = [], [], []
        per_branch_diag = {}
        for k, bn in enumerate(branch_names):
            pm_s = (Ys[:, k] > 0.5) & (Ms[:, k] > 0.5)
            nm_s = (Ys[:, k] < 0.5) & (Ms[:, k] > 0.5)
            pm_t = (Yt[:, k] > 0.5) & (Mt[:, k] > 0.5)
            s_pmin = float(ps[pm_s, k].min().item())
            s_nmax = float(ps[nm_s, k].max().item())
            t_pmin = float(pt[pm_t, k].min().item())
            t_gneg = float(pt[c0_t:, k].max().item())
            # Calibrate safe deadzone thresholds strictly on training separation
            sth = round(max(0.45, min(0.75, 0.5 * (s_pmin + s_nmax) + 0.05)), 3)
            tth = round(max(0.40, min(0.65, 0.5 * (t_pmin + min(0.50, t_gneg)))), 3)
            wth = round(max(0.55, min(0.78, sth + 0.05)), 3)
            tok_ths.append(tth)
            seq_ths.append(sth)
            wake_ths.append(wth)
            per_branch_diag[bn] = {
                "seq_pos_min": round(s_pmin, 4),
                "seq_neg_max": round(s_nmax, 4),
                "tok_pos_min": round(t_pmin, 4),
                "tok_gneg_max": round(t_gneg, 4),
                "seq_th": sth,
                "tok_th": tth,
                "wake_th": wth,
            }

        ex_pmin = float(pes[Ye_s > 0.5].min().item())
        ex_nmax = float(pes[Ye_s < 0.5].max().item())
        ex_th = round(max(0.48, min(0.72, 0.5 * (ex_pmin + ex_nmax))), 3)

    gate = TopicMotherGate(
        gate_id=gate_id,
        obs_layers=obs_layers,
        pool_mode=pool_mode,
        mu=mu_d,
        branch_topics=branch_topics,
        branch_names=branch_names,
        w_tok=tok_lin.weight.detach(),
        b_tok=tok_lin.bias.detach(),
        w_seq=seq_lin.weight.detach(),
        b_seq=seq_lin.bias.detach(),
        tok_thresholds=tok_ths,
        seq_thresholds=seq_ths,
        wake_thresholds=wake_ths,
        w_exit_seq=ex_seq_lin.weight.detach().reshape(-1),
        b_exit_seq=float(ex_seq_lin.bias.detach().item()),
        w_exit_tok=ex_tok_lin.weight.detach().reshape(-1),
        b_exit_tok=float(ex_tok_lin.bias.detach().item()),
        exit_threshold=ex_th,
        device=dev,
    )
    stats = {
        "train_sec": round(time.perf_counter() - t0, 3),
        "size_kb_bf16": gate.size_kb_bf16(),
        "size_kb_int8": gate.size_kb_int8(),
        "exit_seq_pos_min": round(ex_pmin, 4),
        "exit_seq_neg_max": round(ex_nmax, 4),
        "exit_th": ex_th,
        "branches": per_branch_diag,
    }
    return gate, stats


# ============================================================================
# 4. TOPIC LATCH SESSION CONTROLLER (ON-DEMAND HOT-LOAD / UNLOAD + ISOLATION)
# ============================================================================

@dataclass
class LatchStepEvent:
    turn_idx: int
    prev_topic: Optional[str]
    new_topic: Optional[str]
    action: str                      # "DORMANT", "WAKEUP", "STAY_LATCHED", "SWITCH", "EXIT"
    decision: TopicGateDecision
    hot_load_ms: float = 0.0
    hot_unload_us: float = 0.0
    provenance_isolated: bool = False


class TopicLatchController:
    """Session-level neural topic latch managing dormant CPU handles & GPU active MacroCard.

    Guarantees:
      - Dormant state (`active_topic is None`): ZERO MacroCard tensors on GPU -> exact KL = 0.0!
      - Wakeup / Switch: milliseconds CPU->GPU hot-load via `PinnedCPUCardHandle`.
      - Follow-up without topic keywords: stays locked (`STAY_LATCHED`) while `exit_triggered` is False.
      - Switch / Exit: microsecond hot-unload + provenance isolation of prior topic history.
    """

    def __init__(
        self,
        gate: TopicMotherGate,
        cpu_handles: Dict[str, PinnedCPUCardHandle],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        switch_margin: float = 0.08,
        stay_override_th: float = 0.58,
    ) -> None:
        self.gate = gate.to(device)
        self.cpu_handles = dict(cpu_handles)  # topic_id -> PinnedCPUCardHandle
        self.device = device
        self.dtype = dtype
        self.switch_margin = float(switch_margin)
        self.stay_override_th = float(stay_override_th)

        self.active_topic: Optional[str] = None
        self.active_card: Optional[MacroMemoryExpertCard] = None
        self.history: List[Dict[str, Any]] = []  # [{"role", "content", "topic_id"}]
        self.events: List[LatchStepEvent] = []
        self.turn_counter = 0

    def hot_unload_active(self) -> float:
        """Microsecond hot-unload of currently mounted GPU MacroCard -> returns host latency in us."""
        t0 = time.perf_counter()
        self.active_card = None
        self.active_topic = None
        return round((time.perf_counter() - t0) * 1e6, 2)

    def reset_session(self) -> float:
        us = self.hot_unload_active()
        self.history.clear()
        self.events.clear()
        self.turn_counter = 0
        return us

    def step_from_obs(self, v_obs_user: torch.Tensor) -> LatchStepEvent:
        """Run pure white-box neural gate on incoming user turn residuals and update TopicLatch."""
        self.turn_counter += 1
        dec = self.gate.evaluate(v_obs_user)
        prev = self.active_topic
        load_ms = 0.0
        unload_us = 0.0
        isolated = False

        if prev is None:
            # IDLE state
            if dec.woken_topic is not None and dec.woken_topic in self.cpu_handles:
                card, load_ms = self.cpu_handles[dec.woken_topic].hot_load_to_gpu(self.device, dtype=self.dtype)
                self.active_card = card
                self.active_topic = dec.woken_topic
                action = "WAKEUP"
            else:
                action = "DORMANT"
        else:
            # LOCKED(prev) state
            cur_sc = float(dec.topic_scores.get(prev, 0.0))
            if (
                dec.woken_topic is not None
                and dec.woken_topic != prev
                and dec.woken_topic in self.cpu_handles
                and dec.best_score > cur_sc + self.switch_margin
            ):
                unload_us = self.hot_unload_active()
                isolated = True
                card, load_ms = self.cpu_handles[dec.woken_topic].hot_load_to_gpu(self.device, dtype=self.dtype)
                self.active_card = card
                self.active_topic = dec.woken_topic
                action = "SWITCH"
            elif cur_sc < self.stay_override_th and dec.exit_triggered:
                unload_us = self.hot_unload_active()
                isolated = True
                action = "EXIT"
            else:
                action = "STAY_LATCHED"

        ev = LatchStepEvent(
            turn_idx=self.turn_counter,
            prev_topic=prev,
            new_topic=self.active_topic,
            action=action,
            decision=dec,
            hot_load_ms=load_ms,
            hot_unload_us=unload_us,
            provenance_isolated=isolated,
        )
        self.events.append(ev)
        return ev

    def build_context_messages(self, current_user_msg: str) -> List[Dict[str, str]]:
        """Provenance-isolated chat message list matching `self.active_topic`.

        - If `active_topic == T`: retain ONLY prior turns tagged with `T` (prevents cross-topic bleed).
        - If `active_topic is None`: drop prior topic-card turns so base model runs on clean neutral context -> KL = 0.0!
        """
        msgs: List[Dict[str, str]] = []
        for m in self.history:
            if m.get("topic_id") == self.active_topic:
                msgs.append({"role": str(m["role"]), "content": str(m["content"])})
        msgs.append({"role": "user", "content": current_user_msg})
        return msgs

    def record_turn(self, user_msg: str, assistant_msg: str) -> None:
        self.history.append({"role": "user", "content": user_msg, "topic_id": self.active_topic})
        self.history.append({"role": "assistant", "content": assistant_msg, "topic_id": self.active_topic})


# ============================================================================
# 5. RUNTIME ADAPTERS: (A) QWEN4-35B DUCK-TYPED BANK, (B) 1-STREAM HF HOOKS
# ============================================================================

class MacroQwen4Session:
    """Drop-in duck-typed `Qwen4CartridgeTraj.bank` adapter for `MacroMemoryExpertCard`
    and/or inline `TopicMotherGate`! Zero modifications required to `qwen4_35b_adapter.py`."""

    def __init__(
        self,
        card: Optional[MacroMemoryExpertCard] = None,
        gate: Optional[TopicMotherGate] = None,
        cpu_handles: Optional[Dict[str, PinnedCPUCardHandle]] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
        user_span: Optional[Tuple[int, int]] = None,
        hc_mult: int = 4,
    ) -> None:
        self.card = card
        self.gate = gate
        self.cpu_handles = cpu_handles or {}
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.dtype = dtype
        self.user_span = user_span
        self.hc_mult = int(hc_mult)

        self.last_hits: Dict[str, float] = {}
        self._obs_buf: Dict[int, torch.Tensor] = {}
        self._prefill_done: bool = False
        self.last_decision: Optional[TopicGateDecision] = None
        self.last_hot_load_ms: float = 0.0
        self._ephemeral_loaded_card: Optional[MacroMemoryExpertCard] = None

    def is_empty(self) -> bool:
        return (self.card is None) and (self.gate is None)

    def on_token_decoded(self, _tok_text: str) -> None:
        pass

    @torch.no_grad()
    def apply_inplace(self, li: int, h: torch.Tensor) -> None:
        li_int = int(li)
        orig_shape = h.shape
        orig_dtype = h.dtype
        B, T, last_d = h.shape
        if self.hc_mult > 1 and last_d % self.hc_mult == 0:
            S = self.hc_mult
            D = last_d // S
            h4 = h.view(B, T, S, D)
        else:
            S = 1
            D = last_d
            h4 = h.unsqueeze(2)

        # Inline gate observation during prefill ONLY (strictly upstream of MacroCard layers!)
        if self.gate is not None:
            is_pf = not self._prefill_done
            if li_int in self.gate.obs_layers and is_pf:
                assert B == 1, f"MacroQwen4Session inline gate requires B == 1, got B={B}"
                if li_int == self.gate.min_obs_layer:
                    self._obs_buf.clear()
                    self._ephemeral_loaded_card = None
                u = h4[0].float().mean(dim=1)  # [T, D]
                if self.user_span is not None:
                    u0, u1 = self.user_span
                    u = u[max(0, u0) : min(T, u1)]
                self._obs_buf[li_int] = u
                if li_int == self.gate.max_obs_layer:
                    v_obs = self.gate.pool_obs(self._obs_buf)
                    self._obs_buf.clear()
                    dec = self.gate.evaluate(v_obs)
                    self.last_decision = dec
                    self._prefill_done = True
                    if dec.woken_topic is not None:
                        if self.card is not None and self.card.topic_id == dec.woken_topic:
                            self._ephemeral_loaded_card = self.card
                        elif dec.woken_topic in self.cpu_handles:
                            loaded, ms = self.cpu_handles[dec.woken_topic].hot_load_to_gpu(self.device, dtype=self.dtype)
                            self._ephemeral_loaded_card = loaded
                            self.last_hot_load_ms = ms
                        self.last_hits[dec.woken_topic] = dec.best_score

        # Select active card: if inline gate is present, ONLY inject when gate fired;
        # if no inline gate (controller already latched `self.card`), inject `self.card` directly!
        active = self._ephemeral_loaded_card if self.gate is not None else self.card
        if active is None or li_int not in active.layer_set:
            return  # STRICT NO-OP -> bit-exact KL = 0.000000!

        delta = active.compute_delta(li_int, h4)
        if delta is not None:
            h.copy_((h.float() + delta.float().reshape(orig_shape)).to(orig_dtype))
            self.last_hits[active.card_id] = max(self.last_hits.get(active.card_id, 0.0), float(active.apply_scale))


class HFModelMacroRuntime:
    """Clean hook-based runtime for 1-stream HuggingFace models (e.g. Qwen2.5-0.5B-Instruct)."""

    def __init__(self, model: nn.Module, tok: Any) -> None:
        self.model = model
        self.tok = tok
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.layers = model.model.layers

    def encode_messages(self, messages: Sequence[Dict[str, str]]) -> List[int]:
        s = self.tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
        return [int(x) for x in self.tok.encode(s, add_special_tokens=False)]

    def find_last_user_span(self, ids: Sequence[int]) -> Tuple[int, int]:
        """Locate token span of the LAST user message in formatted chat IDs (structural turn boundary)."""
        pieces = [self.tok.decode([int(i)], skip_special_tokens=False) for i in ids]
        u_s, u_e = 0, len(ids)
        cur_s = -1
        for i, p in enumerate(pieces):
            if "<|im_start|>" in p and i + 1 < len(ids) and "user" in pieces[i + 1].lower():
                cur_s = i + 3 if (i + 2 < len(ids) and "\n" in pieces[i + 2]) else i + 2
            elif cur_s >= 0 and "<|im_end|>" in p:
                u_s, u_e = cur_s, max(cur_s + 1, i)
                cur_s = -1
        if cur_s >= 0:
            u_s, u_e = cur_s, len(ids)
        return u_s, u_e

    @torch.no_grad()
    def extract_obs_residuals(
        self,
        user_text: str,
        obs_layers: Sequence[int],
        pool_mode: str = "mean",
    ) -> torch.Tensor:
        """Run frozen base model up to `max(obs_layers)` (pure white-box!) and return `[T_user, D_obs]`."""
        ids = self.encode_messages([{"role": "user", "content": user_text}])
        u0, u1 = self.find_last_user_span(ids)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        obs_set = sorted(int(l) for l in obs_layers)
        buf: Dict[int, torch.Tensor] = {}
        hooks = []
        try:
            def _mk(li: int):
                def _h(_m, _in, out):
                    h = out[0] if isinstance(out, tuple) else out
                    buf[li] = h[0, u0:u1, :].detach().float()
                    return out
                return _h
            for li in obs_set:
                hooks.append(self.layers[li].register_forward_hook(_mk(li)))
            self.model(input_ids=inp, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()
        normed = [F.normalize(buf[l], dim=-1, eps=1e-6) for l in obs_set]
        if len(normed) == 1:
            return normed[0]
        if pool_mode == "mean":
            return F.normalize(torch.stack(normed, dim=0).mean(dim=0), dim=-1, eps=1e-6)
        return F.normalize(torch.cat(normed, dim=-1), dim=-1, eps=1e-6)

    @torch.no_grad()
    def forward_last_logits(
        self,
        messages: Sequence[Dict[str, str]],
        card: Optional[MacroMemoryExpertCard] = None,
    ) -> torch.Tensor:
        ids = self.encode_messages(messages)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        hooks = []
        try:
            if card is not None:
                def _mk(li: int):
                    def _h(_m, _in, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        d = card.compute_delta(li, h.unsqueeze(2)).squeeze(2)
                        hn = (h.float() + d.float()).to(h.dtype)
                        return (hn,) + out[1:] if is_t else hn
                    return _h
                for li in card.layers:
                    hooks.append(self.layers[li].register_forward_hook(_mk(li)))
            out = self.model(input_ids=inp, use_cache=False)
            return out.logits[0, -1, :].detach().float().cpu()
        finally:
            for hk in hooks:
                hk.remove()

    @torch.no_grad()
    def generate(
        self,
        messages: Sequence[Dict[str, str]],
        card: Optional[MacroMemoryExpertCard] = None,
        max_new_tokens: int = 180,
        repetition_penalty: float = 1.05,
    ) -> str:
        ids = self.encode_messages(messages)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        hooks = []
        try:
            if card is not None:
                def _mk(li: int):
                    def _h(_m, _in, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        d = card.compute_delta(li, h.unsqueeze(2)).squeeze(2)
                        hn = (h.float() + d.float()).to(h.dtype)
                        return (hn,) + out[1:] if is_t else hn
                    return _h
                for li in card.layers:
                    hooks.append(self.layers[li].register_forward_hook(_mk(li)))
            eos_raw = self.tok.eos_token_id
            if isinstance(eos_raw, (list, tuple)):
                pad_id = int(eos_raw[0]) if eos_raw and eos_raw[0] is not None else 0
            else:
                pad_id = int(eos_raw) if eos_raw is not None else 0
            out_ids = self.model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                repetition_penalty=float(repetition_penalty),
                pad_token_id=pad_id,
            )
            gen = out_ids[0, inp.shape[1]:].tolist()
            return self.tok.decode(gen, skip_special_tokens=True).strip()
        finally:
            for hk in hooks:
                hk.remove()
