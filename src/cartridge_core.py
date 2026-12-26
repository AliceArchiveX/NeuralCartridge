# -*- coding: utf-8 -*-
"""Unified NeuralCartridge core math & container primitives.

Architecture-agnostic across:
  - 4-stream Hyper-Connection / mHC models (`DeepSeek-V4.1-Flash-1214 748B`, `Qwen4-35B-A3B`)
  - 1-stream standard dense/MoE models (Stage 2 non-mHC models)

Three unified cartridge types:
  1. `FactCartridge`        : 1 ms closed-form GEdit-whitened zero-training knowledge cartridge
                              supporting both `hard_deadzone` (bit-exact KL=0.000000!) and
                              `silu_cancel` (smooth rank-2 cancellation shell).
  2. `DarkCorridorCapsule`  : ~40-80 KB 2-factor hard-deadzone silent 2-hop (Zero-CoT) capsule
                              targeting the hidden semantic corridor stream (`S0->S3` on 748B,
                              auto-discovered stream on Qwen4-35B).
  3. `PersonaCartridge`     : ~96-240 KB zero-training promptless (`system_prompt=""`) persona /
                              style / rule cartridge with instant <5 us hot-plug & hot-unplug.
  4. `NonlinearBehaviorCapsule` + `MultiBranchNeuralGate`:
                              v2.0 mid-layer low-rank nonlinear SiLU capsule (~192 KB BF16 /
                              ~96 KB INT8) with optional multi-branch semantic hard-deadzone
                              gate for high-fidelity promptless personas, strict JSON/code
                              tools, and zero-KL conditional compliance guards.

`CartridgeBank` executes 1..100+ mounted cartridges concurrently BARE (zero external router)
in a single fused GPU GEMM per layer with exact zero-overhead fast exit when no gate fires.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. CLOSED-FORM GEDIT WHITENING & DENDRITE STAMPER (1 ms, ZERO BACKPROP)
# ============================================================================

def compute_whitening_matrices(
    bg_states_by_layer: Dict[int, torch.Tensor],
    lambda_mult: float = 0.05,
    device: Optional[torch.device] = None,
    normalize_rows: bool = True,
) -> Dict[int, torch.Tensor]:
    """Compute `M_l = (C_bg,l + lam_l * I)^{-1}` in FP64 -> FP32 from background token states.

    When `normalize_rows=True` (default, Unit-Sphere GEdit Whitening), each token vector is
    L2-normalized before forming `C_bg`, making whitening immune to massive BOS attention-sink
    norm spikes (which can exceed normal token norms by >5,000x!).
    """
    M_by_l: Dict[int, torch.Tensor] = {}
    for l, X_raw in bg_states_by_layer.items():
        X = X_raw.detach().to(dtype=torch.float64, device="cpu")
        if X.ndim == 3:
            X = X.mean(dim=1)
        if normalize_rows:
            X = F.normalize(X, dim=-1, eps=1e-6)
        N, D = int(X.shape[0]), int(X.shape[1])
        C = (X.T @ X) / max(1, N)
        lam = float(lambda_mult) * float(torch.trace(C).item() / max(1, D))
        C_reg = C + lam * torch.eye(D, dtype=torch.float64)
        M = torch.linalg.inv(C_reg).to(dtype=torch.float32)
        if device is not None:
            M = M.to(device)
        M_by_l[int(l)] = M
    return M_by_l


def compute_protected_dendrite(
    M_l: torch.Tensor,
    k1: torch.Tensor,
    gamma: float = 5.0,
    k2: Optional[torch.Tensor] = None,
    extra_keys: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """Exact closed-form GEdit protected dendrite `w*` satisfying `w* . k_i == gamma`
    while minimizing expected squared leakage `E_bg[(w* . h)^2] = w*^T (C_bg + lam I) w*`."""
    dev = M_l.device
    keys = [k1.to(device=dev, dtype=torch.float32).reshape(-1)]
    if k2 is not None:
        keys.append(k2.to(device=dev, dtype=torch.float32).reshape(-1))
    if extra_keys:
        for ek in extra_keys:
            keys.append(ek.to(device=dev, dtype=torch.float32).reshape(-1))

    if len(keys) == 1:
        k = keys[0]
        Mk = M_l @ k
        denom = float(torch.dot(k, Mk).item()) + 1e-12
        return (float(gamma) / denom) * Mk

    K = torch.stack(keys, dim=1)  # [D, m]
    MK = M_l @ K                  # [D, m]
    m = len(keys)
    G = K.T @ MK + 1e-5 * torch.eye(m, device=dev, dtype=torch.float32)
    rhs = torch.full((m,), float(gamma), device=dev, dtype=torch.float32)
    # Run tiny [m, m] solve on CPU for Mac MPS compatibility (PyTorch MPS lacks native linalg.solve)
    coeff = torch.linalg.solve(G.cpu(), rhs.cpu()).to(dev)
    return MK @ coeff


# ============================================================================
# 2. CARTRIDGE TYPES
# ============================================================================

@dataclass
class FactCartridge:
    """1 ms closed-form zero-training knowledge cartridge.

    Stores per-layer:
      - `w[l]`: `[D]` BF16 protected dendrite (operates on stream-mean `u = h.mean(dim=2)` or single stream)
      - `v[l]`: `[S, D]` BF16 output delta tensor (`S=4` for 4-stream models, `S=1` for standard models)

    Gate modes:
      - `hard_deadzone`: `g(z) = clamp(ReLU(z - tau) / (gamma - tau), 0.0, max_gain)`
                         Mathematically EXACT `0.0` for all `z <= tau` -> 0.000000 KL!
      - `silu_cancel`  : `g(z) = (SiLU(z - tau) - SiLU(-tau)) / (SiLU(gamma - tau) - SiLU(-tau))`
                         Smooth rank-2 cancellation shell (exact closed-form SiLU gate).
    """
    card_id: str
    layers: List[int]
    d_model: int
    hc_mult: int
    w_by_layer: Dict[int, torch.Tensor]   # {l: [D] bf16}
    v_by_layer: Dict[int, torch.Tensor]   # {l: [S, D] bf16}
    tau: float = 2.8
    gamma: float = 5.0
    gate_mode: str = "hard_deadzone"
    max_gain: float = 1.35
    normalize_key: bool = True
    b_by_layer: Optional[Dict[int, float]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def size_bytes_bf16(self) -> int:
        """Exact stored parameter footprint in BF16 (w + v + optional scalar bias per layer)."""
        total = 0
        for l in self.layers:
            total += (self.w_by_layer[l].numel() + self.v_by_layer[l].numel()) * 2
            if self.b_by_layer is not None and l in self.b_by_layer:
                total += 2
        return total

    def explicit_rank2_bytes_bf16(self) -> int:
        total = 0
        for l in self.layers:
            total += (2 * self.d_model + 2 + 2 * self.hc_mult * self.d_model) * 2
        return total

    def size_kb_bf16(self) -> float:
        return round(self.size_bytes_bf16() / 1024.0, 2)

    def to(self, device: torch.device) -> "FactCartridge":
        self.w_by_layer = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.w_by_layer.items()}
        self.v_by_layer = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.v_by_layer.items()}
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "type": "FactCartridge",
            "card_id": self.card_id,
            "layers": self.layers,
            "d_model": self.d_model,
            "hc_mult": self.hc_mult,
            "w_by_layer": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.w_by_layer.items()},
            "v_by_layer": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.v_by_layer.items()},
            "tau": self.tau,
            "gamma": self.gamma,
            "gate_mode": self.gate_mode,
            "max_gain": self.max_gain,
            "normalize_key": self.normalize_key,
            "b_by_layer": self.b_by_layer,
            "meta": self.meta,
        }, path)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "FactCartridge":
        d = torch.load(path, map_location="cpu", weights_only=True)
        c = cls(
            card_id=d["card_id"],
            layers=list(d["layers"]),
            d_model=int(d["d_model"]),
            hc_mult=int(d["hc_mult"]),
            w_by_layer=d["w_by_layer"],
            v_by_layer=d["v_by_layer"],
            tau=float(d["tau"]),
            gamma=float(d["gamma"]),
            gate_mode=str(d["gate_mode"]),
            max_gain=float(d.get("max_gain", 1.35)),
            normalize_key=bool(d.get("normalize_key", True)),
            b_by_layer=d.get("b_by_layer", None),
            meta=dict(d.get("meta", {})),
        )
        if device is not None:
            c.to(device)
        return c


def stamp_fact_cartridge(
    card_id: str,
    layers: Sequence[int],
    k1_by_layer: Dict[int, torch.Tensor],
    v_by_layer: Dict[int, torch.Tensor],
    M_by_layer: Dict[int, torch.Tensor],
    hc_mult: int = 4,
    tau: float = 2.8,
    gamma: float = 5.0,
    gate_mode: str = "hard_deadzone",
    max_gain: float = 1.35,
    normalize_key: bool = True,
    k2_by_layer: Optional[Dict[int, torch.Tensor]] = None,
    extra_keys_by_layer: Optional[Dict[int, List[torch.Tensor]]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Tuple[FactCartridge, float]:
    """Stamp a zero-training FactCartridge in closed form; returns `(cartridge, elapsed_ms)`."""
    t0 = time.perf_counter()
    w_map: Dict[int, torch.Tensor] = {}
    v_map: Dict[int, torch.Tensor] = {}
    d_model = 0
    for l in layers:
        li = int(l)
        k1 = k1_by_layer[li].float()
        if normalize_key:
            k1 = F.normalize(k1, dim=-1, eps=1e-6)
        d_model = int(k1.numel())
        k2 = k2_by_layer[li].float() if k2_by_layer is not None else None
        if k2 is not None and normalize_key:
            k2 = F.normalize(k2, dim=-1, eps=1e-6)
        ek = extra_keys_by_layer[li] if extra_keys_by_layer is not None else None
        if ek is not None and normalize_key:
            ek = [F.normalize(e.float(), dim=-1, eps=1e-6) for e in ek]
        w_star = compute_protected_dendrite(M_by_layer[li], k1, gamma=gamma, k2=k2, extra_keys=ek)
        w_map[li] = w_star.to(torch.bfloat16)
        v_t = v_by_layer[li].to(device=M_by_layer[li].device, dtype=torch.bfloat16).reshape(hc_mult, d_model)
        v_map[li] = v_t
    if next(iter(M_by_layer.values())).is_cuda:
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    card = FactCartridge(
        card_id=card_id,
        layers=[int(l) for l in layers],
        d_model=d_model,
        hc_mult=hc_mult,
        w_by_layer=w_map,
        v_by_layer=v_map,
        tau=tau,
        gamma=gamma,
        gate_mode=gate_mode,
        max_gain=max_gain,
        normalize_key=normalize_key,
        meta=meta or {},
    )
    return card, dt_ms


@dataclass
class DarkCorridorCapsule:
    """~40-80 KB 2-factor hard-deadzone silent 2-hop (Zero-CoT) dark-corridor capsule.

    Operates on unit-normalized 4-stream mean `u_t = F.normalize(h.mean(dim=2), dim=-1)`:
      `g_subj = clamp(ReLU(u_t @ w_subj + b_subj - tau_s), 0, 1)`
      `g_rel  = clamp(ReLU(u_t @ w_rel  + b_rel  - tau_r), 0, 1)`
      `gate   = g_subj * g_rel`  (exact 0.0 on MMLU & same-subject siblings!)
    Writes `gate * v_bridge[l]` EXCLUSIVELY into `dst_stream` (e.g., S3 on 748B L28/L30).
    """
    card_id: str
    layers: List[int]
    d_model: int
    hc_mult: int
    dst_stream: int
    w_subj: Dict[int, torch.Tensor]    # {l: [D] bf16}
    b_subj: Dict[int, torch.Tensor]    # {l: [1] fp32}
    w_rel: Dict[int, torch.Tensor]     # {l: [D] bf16}
    b_rel: Dict[int, torch.Tensor]     # {l: [1] fp32}
    v_bridge: Dict[int, torch.Tensor]  # {l: [D] bf16}
    tau_s: float = 0.50
    tau_r: float = 0.35
    gain: float = 1.0
    last_gate_max: Dict[int, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def size_bytes_bf16(self) -> int:
        # 3 BF16 vectors of length D per layer (w_subj, w_rel, v_bridge) + 2 FP32 scalar biases
        return len(self.layers) * (3 * self.d_model * 2 + 2 * 4)

    def size_kb_bf16(self) -> float:
        return round(self.size_bytes_bf16() / 1024.0, 2)

    def to(self, device: torch.device) -> "DarkCorridorCapsule":
        self.w_subj = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.w_subj.items()}
        self.b_subj = {l: t.to(device=device, dtype=torch.float32) for l, t in self.b_subj.items()}
        self.w_rel = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.w_rel.items()}
        self.b_rel = {l: t.to(device=device, dtype=torch.float32) for l, t in self.b_rel.items()}
        self.v_bridge = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.v_bridge.items()}
        return self

    def compute_delta(self, li: int, h: torch.Tensor) -> Optional[torch.Tensor]:
        """`h`: `[B, T, S, D]`. Returns `[B, T, S, D]` float32 delta or None if gate==0."""
        if li not in self.w_subj:
            return None
        u = F.normalize(h.float().mean(dim=2), dim=-1, eps=1e-6)  # [B, T, D]
        zs = torch.matmul(u, self.w_subj[li].float()) + self.b_subj[li].float()
        zr = torch.matmul(u, self.w_rel[li].float()) + self.b_rel[li].float()
        gs = torch.clamp(F.relu(zs - self.tau_s), 0.0, 1.0)
        gr = torch.clamp(F.relu(zr - self.tau_r), 0.0, 1.0)
        gate = gs * gr  # [B, T]
        gmax = float(gate.max().item())
        self.last_gate_max[li] = gmax
        if gmax == 0.0:
            return None
        out = torch.zeros_like(h, dtype=torch.float32)
        out[:, :, self.dst_stream, :] = (gate * self.gain).unsqueeze(-1) * self.v_bridge[li].float().view(1, 1, -1)
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "type": "DarkCorridorCapsule",
            "card_id": self.card_id,
            "layers": self.layers,
            "d_model": self.d_model,
            "hc_mult": self.hc_mult,
            "dst_stream": self.dst_stream,
            "w_subj": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.w_subj.items()},
            "b_subj": {l: t.detach().cpu().to(torch.float32) for l, t in self.b_subj.items()},
            "w_rel": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.w_rel.items()},
            "b_rel": {l: t.detach().cpu().to(torch.float32) for l, t in self.b_rel.items()},
            "v_bridge": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.v_bridge.items()},
            "tau_s": self.tau_s,
            "tau_r": self.tau_r,
            "gain": self.gain,
            "meta": self.meta,
        }, path)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "DarkCorridorCapsule":
        d = torch.load(path, map_location="cpu", weights_only=True)
        c = cls(
            card_id=d["card_id"],
            layers=list(d["layers"]),
            d_model=int(d["d_model"]),
            hc_mult=int(d["hc_mult"]),
            dst_stream=int(d["dst_stream"]),
            w_subj=d["w_subj"],
            b_subj=d["b_subj"],
            w_rel=d["w_rel"],
            b_rel=d["b_rel"],
            v_bridge=d["v_bridge"],
            tau_s=float(d["tau_s"]),
            tau_r=float(d["tau_r"]),
            gain=float(d.get("gain", 1.0)),
            meta=dict(d.get("meta", {})),
        )
        if device is not None:
            c.to(device)
        return c


def fit_binary_hard_gate(
    pos_x: torch.Tensor,
    neg_x: torch.Tensor,
    pos_target: float = 2.2,
    neg_target: float = -1.6,
    steps: int = 350,
    wd: float = 2e-2,
    noise_std: float = 0.03,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Train a heavily regularized hard-deadzone linear margin hyperplane (`D -> 1`)
    with Gaussian augmentation for maximum generalization and exact 0.0 deadzone on negatives."""
    dev = pos_x.device
    pos_x = F.normalize(pos_x.float(), dim=-1, eps=1e-6)
    neg_x = F.normalize(neg_x.float(), dim=-1, eps=1e-6)
    mu_p = F.normalize(pos_x.mean(dim=0), dim=-1, eps=1e-6)
    mu_n = F.normalize(neg_x.mean(dim=0), dim=-1, eps=1e-6)
    w = nn.Parameter(F.normalize(mu_p - mu_n, dim=-1, eps=1e-6) * 4.0)
    b = nn.Parameter(torch.zeros(1, device=dev))
    opt = torch.optim.AdamW([w, b], lr=4e-2, weight_decay=0.0)

    for _ in range(steps):
        opt.zero_grad()
        xp = F.normalize(pos_x + torch.randn_like(pos_x) * noise_std, dim=-1, eps=1e-6)
        xn = F.normalize(neg_x + torch.randn_like(neg_x) * noise_std, dim=-1, eps=1e-6)
        zp = xp @ w + b
        zn = xn @ w + b
        loss_p = F.relu(pos_target - zp).pow(2).mean()
        loss_n = F.relu(zn - neg_target).pow(2).mean()
        loss_max_n = F.relu(zn - (-0.8)).pow(2).max() * 3.0
        reg = wd * w.pow(2).mean()
        loss = loss_p + 2.0 * loss_n + loss_max_n + reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        zp_c = pos_x @ w + b
        zn_c = neg_x @ w + b
        stats = {
            "pos_min": round(float(zp_c.min().item()), 3),
            "pos_mean": round(float(zp_c.mean().item()), 3),
            "neg_max": round(float(zn_c.max().item()), 3),
            "neg_mean": round(float(zn_c.mean().item()), 3),
            "w_norm": round(float(w.norm().item()), 2),
        }
    return w.detach(), b.detach(), stats


@dataclass
class PersonaCartridge:
    """Zero-prompt (`system_prompt=""`) hot-plug persona / style / rule cartridge (~96-240 KB)."""
    card_id: str
    layers: List[int]
    d_model: int
    hc_mult: int
    vec_by_layer: Dict[int, torch.Tensor]  # {l: [S, D] bf16}
    alpha: float = 0.35
    all_tokens: bool = True
    streams: Optional[List[int]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def size_bytes_bf16(self) -> int:
        n_s = len(self.streams) if self.streams is not None else self.hc_mult
        return len(self.layers) * n_s * self.d_model * 2

    def size_kb_bf16(self) -> float:
        return round(self.size_bytes_bf16() / 1024.0, 2)

    def to(self, device: torch.device) -> "PersonaCartridge":
        self.vec_by_layer = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.vec_by_layer.items()}
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "type": "PersonaCartridge",
            "card_id": self.card_id,
            "layers": self.layers,
            "d_model": self.d_model,
            "hc_mult": self.hc_mult,
            "vec_by_layer": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.vec_by_layer.items()},
            "alpha": self.alpha,
            "all_tokens": self.all_tokens,
            "streams": self.streams,
            "meta": self.meta,
        }, path)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "PersonaCartridge":
        d = torch.load(path, map_location="cpu", weights_only=True)
        c = cls(
            card_id=d["card_id"],
            layers=list(d["layers"]),
            d_model=int(d["d_model"]),
            hc_mult=int(d["hc_mult"]),
            vec_by_layer=d["vec_by_layer"],
            alpha=float(d["alpha"]),
            all_tokens=bool(d.get("all_tokens", True)),
            streams=d.get("streams"),
            meta=dict(d.get("meta", {})),
        )
        if device is not None:
            c.to(device)
        return c


# ============================================================================
# 2B. v2.0 COMPACT DUAL-CLUSTER INTERSECTION GATE & CORRIDOR PRIMITIVES
# ============================================================================

def quantize_int8_symmetric(x: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Per-tensor symmetric INT8 quantization (`cos > 0.9999` on D>=512 unit vectors)."""
    xf = x.detach().float()
    max_abs = float(xf.abs().max().item())
    if max_abs < 1e-12:
        return torch.zeros(xf.shape, dtype=torch.int8, device=xf.device), 1.0
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0).to(torch.int8)
    return q, float(scale)


def dequantize_int8_symmetric(
    q: torch.Tensor, scale: float, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None
) -> torch.Tensor:
    t = q.to(device=device, dtype=dtype) if device is not None else q.to(dtype=dtype)
    return t * float(scale)


def quantize_int8_per_row(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization for 2D projection matrices `[Out, In]`."""
    wf = w.detach().float()
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scales = (max_abs / 127.0).squeeze(-1)  # [Out] fp32
    q = torch.clamp(torch.round(wf / (scales.unsqueeze(-1) + 1e-12)), -127.0, 127.0).to(torch.int8)
    return q, scales


def dequantize_int8_per_row(
    q: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None
) -> torch.Tensor:
    qf = q.to(device=device, dtype=dtype) if device is not None else q.to(dtype=dtype)
    sf = scales.to(device=qf.device, dtype=dtype)
    return qf * sf.unsqueeze(-1)


def wise_margin_loss(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
    alpha_neg: float = -2.2,
    beta_pos: float = 2.2,
    gamma_gap: float = 3.5,
) -> torch.Tensor:
    """WISE 3-term activation/logit margin contrastive loss:
      L_wise = mean(relu(s_neg - alpha)) + mean(relu(beta - s_pos)) + 0.5 * relu(gamma - (mean_pos - top15%_hard_neg))."""
    if pos_scores.numel() == 0 or neg_scores.numel() == 0:
        return torch.tensor(0.0, device=pos_scores.device, dtype=torch.float32)
    l_neg = F.relu(neg_scores - float(alpha_neg)).mean()
    l_pos = F.relu(float(beta_pos) - pos_scores).mean()
    k_hard = max(1, int(0.15 * neg_scores.numel()))
    hard_neg = torch.topk(neg_scores.reshape(-1), k=k_hard).values.mean()
    l_gap = F.relu(float(gamma_gap) - (pos_scores.mean() - hard_neg))
    return l_neg + l_pos + 0.5 * l_gap


def find_entity_span_indices(
    tok: Any,
    ids: Sequence[int],
    entity_text: str,
    search_start: int = 0,
    search_end: Optional[int] = None,
) -> Tuple[int, int]:
    """Locate inclusive `(start_tok_idx, end_tok_idx)` of `entity_text` inside token sequence `ids`.

    Falls back cleanly to the last distinctive word (e.g. surname 'Mozart' in 'Wolfgang Amadeus Mozart')
    if the full surface form is shortened in a paraphrase.
    """
    n_tok = len(ids)
    if n_tok == 0:
        return 0, 0
    lo = max(0, int(search_start))
    hi = n_tok if search_end is None else min(n_tok, int(search_end))
    if hi <= lo:
        return max(0, n_tok - 1), max(0, n_tok - 1)

    pieces: List[str] = []
    char_spans: List[Tuple[int, int]] = []
    cur = 0
    for idx in range(lo, hi):
        s = tok.decode([int(ids[idx])], skip_special_tokens=False)
        pieces.append(s)
        char_spans.append((cur, cur + len(s)))
        cur += len(s)
    full_low = "".join(pieces).lower()

    def _locate(needle: str) -> Optional[Tuple[int, int]]:
        nl = needle.strip().lower()
        if not nl:
            return None
        # Prefer ASCII alphanumeric word boundaries so short entities ("Sun", "Ion")
        # never falsely match substrings inside longer words ("Sunday", "Nation").
        m = re.search(r"(?<![a-z0-9])" + re.escape(nl) + r"(?![a-z0-9])", full_low)
        if m is not None:
            pos = m.start()
        elif len(nl) >= 5 or any(ord(ch) > 127 for ch in nl):
            pos = full_low.find(nl)
            if pos < 0:
                return None
        else:
            return None
        end_c = pos + len(nl)
        t_s, t_e = lo, lo
        found_s = False
        for rel_i, (c0, c1) in enumerate(char_spans):
            if c1 > pos and c0 < end_c:
                if not found_s:
                    t_s = lo + rel_i
                    found_s = True
                t_e = lo + rel_i
        return (t_s, t_e) if found_s else None

    hit = _locate(entity_text)
    if hit is not None:
        return hit

    # Try stripping leading articles ("the ", "a ", "an ") or trailing punctuation
    cleaned = entity_text.strip(" .,;:!?\"'")
    for pref in ("the ", "a ", "an "):
        if cleaned.lower().startswith(pref):
            hit = _locate(cleaned[len(pref):])
            if hit is not None:
                return hit

    # Fallback: longest or last distinctive word (len >= 3)
    words = [w.strip(" .,;:!?\"'") for w in cleaned.split() if len(w.strip(" .,;:!?\"'")) >= 3]
    for w in reversed(words):
        hit = _locate(w)
        if hit is not None:
            return hit
    return max(lo, hi - 1), max(lo, hi - 1)


def analyze_tensor_slicerank(dy_tensor: torch.Tensor) -> Dict[str, Any]:
    """Gauge-invariant SVD & Tucker/Slice-Rank energy audit on `[N, L, S, D]` value delta tensors.

    Quantifies cross-layer collinearity, single-stream dominance, and shared-basis compression ratio.
    """
    N, L, S, D = [int(x) for x in dy_tensor.shape]
    X = dy_tensor.detach().cpu().reshape(N, L * S * D).double()
    sv_all = torch.linalg.svdvals(X).numpy()
    e_all = sv_all ** 2
    cum_all = np.cumsum(e_all) / (float(e_all.sum()) + 1e-18)

    stream_shares = []
    mode_l_cum, mode_s_cum, mode_h_cum = [], [], []
    ratios_95 = []
    raw_elems = L * S * D
    for i in range(N):
        T = dy_tensor[i].detach().cpu().double()  # [L, S, D]
        se = T.pow(2).sum(dim=(0, 2)).numpy()
        stream_shares.append(se / (float(se.sum()) + 1e-18))

        sv1 = torch.linalg.svdvals(T.reshape(L, S * D)).numpy() ** 2
        c1 = np.cumsum(sv1) / (float(sv1.sum()) + 1e-18)
        mode_l_cum.append(c1)

        sv2 = torch.linalg.svdvals(T.permute(1, 0, 2).reshape(S, L * D)).numpy() ** 2
        c2 = np.cumsum(sv2) / (float(sv2.sum()) + 1e-18)
        mode_s_cum.append(c2)

        sv3 = torch.linalg.svdvals(T.reshape(L * S, D)).numpy() ** 2
        c3 = np.cumsum(sv3) / (float(sv3.sum()) + 1e-18)
        mode_h_cum.append(c3)

        rL = int(np.searchsorted(c1, 0.95)) + 1
        rS = int(np.searchsorted(c2, 0.95)) + 1
        rH = int(np.searchsorted(c3, 0.95)) + 1
        tucker_p = rL * rS * rH + L * rL + S * rS + D * rH
        ratios_95.append(raw_elems / float(max(1, tucker_p)))

    mean_se = np.mean(stream_shares, axis=0)
    mean_c1 = np.mean(mode_l_cum, axis=0)
    mean_c2 = np.mean(mode_s_cum, axis=0)
    mean_c3 = np.mean(mode_h_cum, axis=0)
    return {
        "n_cards": N,
        "tensor_shape": [N, L, S, D],
        "global_var_k1": round(float(cum_all[0]), 4),
        "global_var_k4": round(float(cum_all[min(3, len(cum_all) - 1)]), 4),
        "global_var_k8": round(float(cum_all[min(7, len(cum_all) - 1)]), 4),
        "stream_energy_share": [round(float(v), 4) for v in mean_se],
        "mode_layer_cum_var": [round(float(v), 4) for v in mean_c1],
        "mode_stream_cum_var": [round(float(v), 4) for v in mean_c2],
        "mode_hidden_k1_var": round(float(mean_c3[0]), 4),
        "tucker_95pct_avg_compression_x": round(float(np.mean(ratios_95)), 2),
    }


@dataclass
class CompactCorridorCartridge:
    """Ultra-compact (~4.1 KB on D=2048!) INT8 single-stream shared-core cartridge for v2.0.

    Replaces v1.0's 100 KB 5-layer x 4-stream dense storage with:
      1. One INT8 entity-territory dendrite `w_ent_q` (`[D_obs]`, 2.0 KB on D=2048 single obs layer)
      2. One INT8 shared unit semantic delta `v_core_q` (`[D]`, 2.0 KB on D=2048) targeting ONLY
         the empirically verified active corridor stream (`S2` on Qwen4, `S3` on 748B, `S0` on 1-stream)
      3. Per-layer FP16 gain scalars `layer_gains` (2 bytes/layer) + optional secondary readout band
    """
    card_id: str
    rel_name: str
    obs_layers: List[int]
    inject_layers: List[int]
    d_model: int
    hc_mult: int
    active_stream: int
    w_ent_q: torch.Tensor                  # [D_obs] int8
    w_ent_scale: float                     # fp32
    v_core_q: torch.Tensor                 # [D] int8
    v_core_scale: float                    # fp32
    layer_gains: Dict[int, float]          # {li: gain_fp16}
    b_ent: float = 0.0
    inject_span: str = "last"              # "last" | "post_entity" | "from_entity" | "all"
    stream_weights: Optional[List[float]] = None  # Optional [S] FP16 CP rank-1 stream weights (+8 bytes for 4 streams!)
    # Optional secondary band (e.g., mid-layer dark corridor + upper readout sharing ONE w_ent!)
    aux_layers: List[int] = field(default_factory=list)
    aux_stream: int = 0
    aux_inject_span: str = "last"
    v_aux_q: Optional[torch.Tensor] = None
    v_aux_scale: float = 1.0
    aux_gains: Dict[int, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def payload_bytes(self) -> int:
        """Exact raw parameter byte ledger (INT8 vectors + FP32 scales/bias + FP16 layer/stream gains + 8B header)."""
        n = int(self.w_ent_q.numel()) + 4 + 4  # w_ent_q (int8) + scale (fp32) + b_ent (fp32)
        n += int(self.v_core_q.numel()) + 4    # v_core_q (int8) + scale (fp32)
        n += len(self.layer_gains) * 2         # fp16 scalar per inject layer
        if self.stream_weights is not None:
            n += len(self.stream_weights) * 2  # fp16 scalar per stream (+8 bytes for S=4!)
        n += 8                                 # rel_idx(2B) + stream(1B) + span(1B) + layer indices
        if self.v_aux_q is not None and self.aux_gains:
            n += int(self.v_aux_q.numel()) + 4 + len(self.aux_gains) * 2
        return n

    def size_kb(self) -> float:
        return round(self.payload_bytes() / 1024.0, 2)

    def dequant_w_ent(self, device: Optional[torch.device] = None) -> torch.Tensor:
        return dequantize_int8_symmetric(self.w_ent_q, self.w_ent_scale, dtype=torch.float32, device=device)

    def dequant_v_core(self, device: Optional[torch.device] = None) -> torch.Tensor:
        return dequantize_int8_symmetric(self.v_core_q, self.v_core_scale, dtype=torch.float32, device=device)

    def dequant_v_aux(self, device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
        if self.v_aux_q is None:
            return None
        return dequantize_int8_symmetric(self.v_aux_q, self.v_aux_scale, dtype=torch.float32, device=device)

    def to(self, device: torch.device) -> "CompactCorridorCartridge":
        self.w_ent_q = self.w_ent_q.to(device=device, dtype=torch.int8)
        self.v_core_q = self.v_core_q.to(device=device, dtype=torch.int8)
        if self.v_aux_q is not None:
            self.v_aux_q = self.v_aux_q.to(device=device, dtype=torch.int8)
        return self

    def save(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "CompactCorridorCartridge",
            "card_id": self.card_id,
            "rel_name": self.rel_name,
            "obs_layers": self.obs_layers,
            "inject_layers": self.inject_layers,
            "d_model": self.d_model,
            "hc_mult": self.hc_mult,
            "active_stream": self.active_stream,
            "w_ent_q": self.w_ent_q.detach().cpu().to(torch.int8),
            "w_ent_scale": float(self.w_ent_scale),
            "b_ent": float(self.b_ent),
            "v_core_q": self.v_core_q.detach().cpu().to(torch.int8),
            "v_core_scale": float(self.v_core_scale),
            "layer_gains": {int(k): float(torch.tensor(v, dtype=torch.float16).item()) for k, v in self.layer_gains.items()},
            "inject_span": self.inject_span,
            "stream_weights": None if self.stream_weights is None else [float(torch.tensor(x, dtype=torch.float16).item()) for x in self.stream_weights],
            "aux_layers": self.aux_layers,
            "aux_stream": self.aux_stream,
            "aux_inject_span": self.aux_inject_span,
            "v_aux_q": None if self.v_aux_q is None else self.v_aux_q.detach().cpu().to(torch.int8),
            "v_aux_scale": float(self.v_aux_scale),
            "aux_gains": {int(k): float(torch.tensor(v, dtype=torch.float16).item()) for k, v in self.aux_gains.items()},
            "meta": self.meta,
        }
        torch.save(payload, path)
        return int(path.stat().st_size)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "CompactCorridorCartridge":
        d = torch.load(path, map_location="cpu", weights_only=True)
        c = cls(
            card_id=str(d["card_id"]),
            rel_name=str(d["rel_name"]),
            obs_layers=[int(x) for x in d["obs_layers"]],
            inject_layers=[int(x) for x in d["inject_layers"]],
            d_model=int(d["d_model"]),
            hc_mult=int(d["hc_mult"]),
            active_stream=int(d["active_stream"]),
            w_ent_q=d["w_ent_q"].to(torch.int8),
            w_ent_scale=float(d["w_ent_scale"]),
            v_core_q=d["v_core_q"].to(torch.int8),
            v_core_scale=float(d["v_core_scale"]),
            layer_gains={int(k): float(v) for k, v in d["layer_gains"].items()},
            b_ent=float(d.get("b_ent", 0.0)),
            inject_span=str(d.get("inject_span", "last")),
            stream_weights=None if d.get("stream_weights") is None else [float(x) for x in d["stream_weights"]],
            aux_layers=[int(x) for x in d.get("aux_layers", [])],
            aux_stream=int(d.get("aux_stream", 0)),
            aux_inject_span=str(d.get("aux_inject_span", "last")),
            v_aux_q=d.get("v_aux_q", None),
            v_aux_scale=float(d.get("v_aux_scale", 1.0)),
            aux_gains={int(k): float(v) for k, v in d.get("aux_gains", {}).items()},
            meta=dict(d.get("meta", {})),
        )
        if device is not None:
            c.to(device)
        return c


def collapse_layer_deltas_to_shared_core(
    v_by_layer: Dict[int, torch.Tensor],
    layers: Sequence[int],
    active_stream: int = 0,
) -> Tuple[torch.Tensor, Dict[int, float], float]:
    """Slice-Rank rank-1 cross-layer compression:
    Extracts the dominant shared unit core vector `v_core [D]` via top-1 SVD across `layers`
    in `active_stream`, plus optimal per-layer scalar gains `g_l = <v_l, v_core>`!
    Returns `(v_core_unit, layer_gains, explained_variance_ratio)`."""
    rows: List[torch.Tensor] = []
    l_list = [int(l) for l in layers]
    for l in l_list:
        t = v_by_layer[l].detach().float()
        if t.ndim == 2:
            vec = t[active_stream] if (0 <= active_stream < t.shape[0]) else t.mean(dim=0)
        else:
            vec = t.reshape(-1)
        rows.append(vec)
    M = torch.stack(rows, dim=0)  # [L, D]
    orig_dev = M.device
    # Run tiny [L, D] rank-1 SVD on CPU for Mac MPS compatibility (PyTorch MPS lacks native linalg.svd)
    M_cpu = M.cpu()
    U, S, Vh = torch.linalg.svd(M_cpu, full_matrices=False)
    v_core = Vh[0]  # unit [D]
    # Align sign so sum of gains is positive
    gains_raw = (M_cpu @ v_core)
    if float(gains_raw.sum().item()) < 0.0:
        v_core = -v_core
        gains_raw = -gains_raw
    e_tot = float((S ** 2).sum().item()) + 1e-12
    e_r1 = float((S[0] ** 2).item()) / e_tot
    layer_gains = {l_list[i]: float(torch.tensor(gains_raw[i].item(), dtype=torch.float16).item()) for i in range(len(l_list))}
    return v_core.to(orig_dev), layer_gains, e_r1


def collapse_4stream_to_cp_rank1(
    v_by_layer: Dict[int, torch.Tensor],
    layers: Sequence[int],
    n_iters: int = 8,
) -> Tuple[torch.Tensor, Dict[int, float], List[float], float]:
    """Exact CP Rank-(1,1,1) / Tucker-1 alternating factorization on `[L, S, D]` tensor:
      `T[l, s, d] ≈ layer_gain[l] * stream_weight[s] * v_core[d]`
    where `||v_core||_2 = 1` and `||stream_weight||_2 = 1`.
    Adds ONLY `2 * S` bytes (+8 bytes for S=4!) while preserving optimal multi-stream readout ratios!
    Returns `(v_core_unit, layer_gains, stream_weights, explained_var_ratio)`."""
    l_list = [int(l) for l in layers]
    T_in = torch.stack([v_by_layer[l].detach().float() for l in l_list], dim=0)  # [L, S, D]
    orig_dev = T_in.device
    # Run tiny [L, S, D] CP-Rank1 SVD/ALS on CPU for Mac MPS compatibility
    T = T_in.cpu()
    if T.ndim == 2:
        T = T.unsqueeze(1)
    L, S, D = [int(x) for x in T.shape]
    # Initialize v_core from top-1 SVD of [L*S, D]
    _, _, Vh = torch.linalg.svd(T.reshape(L * S, D), full_matrices=False)
    v = Vh[0]  # [D] unit
    s_w = torch.ones((S,), device=T.device, dtype=torch.float32) / math.sqrt(max(1, S))
    l_g = torch.ones((L,), device=T.device, dtype=torch.float32)

    for _ in range(int(n_iters)):
        # Mode-(L,S) matrix M_ls = T @ v -> [L, S]
        M_ls = torch.einsum("lsd,d->ls", T, v)
        u_l, sv_ls, vh_s = torch.linalg.svd(M_ls, full_matrices=False)
        l_g = u_l[:, 0] * sv_ls[0]
        s_w = vh_s[0]
        if float(s_w.sum().item()) < 0.0:
            s_w = -s_w
            l_g = -l_g
        # Update v = einsum(T, l_g, s_w)
        v_raw = torch.einsum("lsd,l,s->d", T, l_g, s_w)
        v_n = float(v_raw.norm().item())
        if v_n > 1e-12:
            v = v_raw / v_n
            l_g = torch.einsum("lsd,s,d->l", T, s_w, v)

    if float(l_g.sum().item()) < 0.0:
        v = -v
        l_g = -l_g

    recon = torch.einsum("l,s,d->lsd", l_g, s_w, v)
    e_tot = float(T.pow(2).sum().item()) + 1e-12
    e_res = float((T - recon).pow(2).sum().item())
    r1_var = max(0.0, 1.0 - e_res / e_tot)

    layer_gains = {l_list[i]: float(torch.tensor(l_g[i].item(), dtype=torch.float16).item()) for i in range(L)}
    stream_weights = [float(torch.tensor(s_w[i].item(), dtype=torch.float16).item()) for i in range(S)]
    return v.to(orig_dev), layer_gains, stream_weights, r1_var


def stamp_compact_corridor_cartridge(
    card_id: str,
    rel_name: str,
    obs_layers: Sequence[int],
    inject_layers: Sequence[int],
    k_ent: torch.Tensor,
    M_obs: torch.Tensor,
    v_by_layer: Dict[int, torch.Tensor],
    hc_mult: int = 4,
    active_stream: int = 2,
    gamma_ent: float = 5.0,
    extra_ent_keys: Optional[Sequence[torch.Tensor]] = None,
    inject_span: str = "last",
    use_stream_weights: bool = False,
    meta: Optional[Dict[str, Any]] = None,
) -> Tuple[CompactCorridorCartridge, float, float]:
    """1 ms closed-form stamping of a ~4.04 KB INT8 `CompactCorridorCartridge`!
    When `use_stream_weights=True`, uses exact CP Rank-(1,1,1) outer-product factorization
    (`+8 bytes` for 4 FP16 stream weights!) preserving optimal multi-stream readout energy ratios.
    Returns `(cartridge, elapsed_ms, r1_collinearity_var)`."""
    t0 = time.perf_counter()
    k1 = F.normalize(k_ent.detach().float().reshape(-1), dim=-1, eps=1e-6)
    ek = [F.normalize(e.detach().float().reshape(-1), dim=-1, eps=1e-6) for e in extra_ent_keys] if extra_ent_keys else None
    w_star = compute_protected_dendrite(M_obs, k1, gamma=gamma_ent, extra_keys=ek)
    w_q, w_sc = quantize_int8_symmetric(w_star)

    s_weights: Optional[List[float]] = None
    if use_stream_weights:
        v_core, layer_gains, s_weights, r1_var = collapse_4stream_to_cp_rank1(v_by_layer, inject_layers)
    else:
        v_core, layer_gains, r1_var = collapse_layer_deltas_to_shared_core(v_by_layer, inject_layers, active_stream=active_stream)
    v_q, v_sc = quantize_int8_symmetric(v_core)
    d_model = int(v_core.numel())
    if M_obs.is_cuda:
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    card = CompactCorridorCartridge(
        card_id=card_id,
        rel_name=rel_name,
        obs_layers=[int(l) for l in obs_layers],
        inject_layers=[int(l) for l in inject_layers],
        d_model=d_model,
        hc_mult=int(hc_mult),
        active_stream=int(active_stream),
        w_ent_q=w_q,
        w_ent_scale=w_sc,
        b_ent=0.0,
        v_core_q=v_q,
        v_core_scale=v_sc,
        layer_gains=layer_gains,
        inject_span=inject_span,
        stream_weights=s_weights,
        meta=dict(meta or {}, r1_collinearity=round(r1_var, 4)),
    )
    return card, dt_ms, r1_var


class RelationSubclusterHead(nn.Module):
    """100% Entity-Free Dual-Branch Relation Sub-Cluster Gate (`G_rel`).

    Supports:
      - `dual_mlp`          : Separate token & sequence bottleneck MLPs (`in_dim -> proj_dim -> GELU -> n_rel`)
      - `shared_bottleneck` : Ultra-compact shared encoder (`in_dim -> proj_dim -> GELU`) + separate `tok` & `seq` heads
                              (packs the entire shared `G_rel` into ~12-16 KB INT8 for self-contained DocMemoryBundles!)
      - `dual_linear`       : Direct linear `tok` and `seq` projections (`in_dim -> n_rel`)
    """

    def __init__(
        self,
        in_dim: int,
        rel_keys: Sequence[str],
        arch: str = "dual_mlp",
        proj_dim: int = 64,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.rel_keys = list(rel_keys)
        self.rel_to_idx = {rk: i for i, rk in enumerate(self.rel_keys)}
        self.arch = str(arch)
        self.proj_dim = int(proj_dim)
        n_rel = len(self.rel_keys)

        if self.arch == "dual_mlp":
            self.tok_in = nn.Linear(self.in_dim, self.proj_dim)
            self.tok_out = nn.Linear(self.proj_dim, n_rel)
            self.seq_in = nn.Linear(self.in_dim, self.proj_dim)
            self.seq_out = nn.Linear(self.proj_dim, n_rel)
        elif self.arch == "shared_bottleneck":
            self.shared_in = nn.Linear(self.in_dim, self.proj_dim)
            self.tok_out = nn.Linear(self.proj_dim, n_rel)
            self.seq_out = nn.Linear(self.proj_dim, n_rel)
        elif self.arch == "dual_linear":
            self.tok_out = nn.Linear(self.in_dim, n_rel)
            self.seq_out = nn.Linear(self.in_dim, n_rel)
        else:
            raise ValueError(f"Unsupported RelationSubclusterHead arch: {arch}")

    def forward_tok(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "dual_mlp":
            return self.tok_out(F.gelu(self.tok_in(x)))
        if self.arch == "shared_bottleneck":
            return self.tok_out(F.gelu(self.shared_in(x)))
        return self.tok_out(x)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "dual_mlp":
            return self.seq_out(F.gelu(self.seq_in(x)))
        if self.arch == "shared_bottleneck":
            return self.seq_out(F.gelu(self.shared_in(x)))
        return self.seq_out(x)

    def export_quantized_state(self) -> Dict[str, Any]:
        """Serialize all large projection weights in per-row INT8 + FP32 scales, small heads/biases in FP16."""
        out: Dict[str, Any] = {
            "in_dim": self.in_dim,
            "rel_keys": list(self.rel_keys),
            "arch": self.arch,
            "proj_dim": self.proj_dim,
            "tensors": {},
        }
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if mod.weight.numel() >= 512:
                    q, sc = quantize_int8_per_row(mod.weight.detach().cpu())
                    out["tensors"][f"{name}.w_q"] = q
                    out["tensors"][f"{name}.w_s"] = sc.to(torch.float16)
                else:
                    out["tensors"][f"{name}.w_f16"] = mod.weight.detach().cpu().to(torch.float16)
                out["tensors"][f"{name}.b_f16"] = mod.bias.detach().cpu().to(torch.float16)
        return out

    @classmethod
    def from_quantized_state(cls, state: Dict[str, Any], device: Optional[torch.device] = None) -> "RelationSubclusterHead":
        obj = cls(
            in_dim=int(state["in_dim"]),
            rel_keys=list(state["rel_keys"]),
            arch=str(state["arch"]),
            proj_dim=int(state["proj_dim"]),
        )
        ts = state["tensors"]
        with torch.no_grad():
            for name, mod in obj.named_modules():
                if isinstance(mod, nn.Linear):
                    if f"{name}.w_q" in ts:
                        w = dequantize_int8_per_row(ts[f"{name}.w_q"], ts[f"{name}.w_s"].float())
                    else:
                        w = ts[f"{name}.w_f16"].float()
                    mod.weight.copy_(w)
                    mod.bias.copy_(ts[f"{name}.b_f16"].float())
        if device is not None:
            obj.to(device)
        obj.eval()
        return obj

    def quantized_payload_bytes(self) -> int:
        st = self.export_quantized_state()
        return sum(int(t.numel() * t.element_size()) for t in st["tensors"].values())


def train_relation_subcluster_head(
    rel_keys: Sequence[str],
    rel_tok_pos_by_rk: Dict[str, torch.Tensor],
    rel_seq_pos_by_rk: Dict[str, torch.Tensor],
    sib_neg_toks: torch.Tensor,
    sib_neg_seqs: torch.Tensor,
    mu: torch.Tensor,
    arch: str = "dual_mlp",
    proj_dim: int = 64,
    steps: int = 320,
    lr: float = 6e-3,
    wd: float = 3e-2,
    noise_std: float = 0.02,
    extra_neg_toks: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
    quantize_roundtrip: bool = False,
) -> Tuple[RelationSubclusterHead, Dict[str, float]]:
    """Train 100% entity-free `RelationSubclusterHead` using BCE + WISE Margin Contrastive Loss
    + Dedicated Generic Sibling-Attribute Hard-Negative Suppression.

    ENTITY-ZERO-SHOT: Uses de-lexicalized generic relation frames (zero test entity names);
    trains in ~1-3 seconds on GPU and generalizes zero-shot across unseen entities.
    """
    torch.manual_seed(seed)
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    mu_d = mu.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    in_dim = int(mu_d.numel())
    rk_list = list(rel_keys)
    n_rel = len(rk_list)

    def _norm(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.detach().to(device=dev, dtype=torch.float32) - mu_d, dim=-1, eps=1e-6)

    head = RelationSubclusterHead(in_dim=in_dim, rel_keys=rk_list, arch=arch, proj_dim=proj_dim).to(dev)

    X_tok_pos = [_norm(rel_tok_pos_by_rk[rk]) for rk in rk_list]
    X_seq_pos = [_norm(rel_seq_pos_by_rk[rk]) for rk in rk_list]
    X_sib_tok = _norm(sib_neg_toks)
    X_sib_seq = _norm(sib_neg_seqs)
    neg_tok_parts = [X_sib_tok]
    if extra_neg_toks is not None and extra_neg_toks.numel() > 0:
        neg_tok_parts.append(_norm(extra_neg_toks))

    X_tok_all = torch.cat(X_tok_pos + neg_tok_parts, dim=0)
    Y_tok = torch.zeros((X_tok_all.shape[0], n_rel), dtype=torch.float32, device=dev)
    c0_t = 0
    for ri, xp in enumerate(X_tok_pos):
        Y_tok[c0_t : c0_t + xp.shape[0], ri] = 1.0
        c0_t += xp.shape[0]
    n_sib_t = X_tok_all.shape[0] - c0_t

    X_seq_all = torch.cat(X_seq_pos + [X_sib_seq], dim=0)
    Y_seq = torch.zeros((X_seq_all.shape[0], n_rel), dtype=torch.float32, device=dev)
    c0_s = 0
    for ri, xp in enumerate(X_seq_pos):
        Y_seq[c0_s : c0_s + xp.shape[0], ri] = 1.0
        c0_s += xp.shape[0]
    n_sib_s = X_sib_seq.shape[0]

    pos_w = torch.full((n_rel,), max(4.0, float(n_rel)), device=dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)

    t0 = time.perf_counter()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        if noise_std > 0.0:
            xt = F.normalize(X_tok_all + torch.randn_like(X_tok_all) * noise_std, dim=-1, eps=1e-6)
            xs = F.normalize(X_seq_all + torch.randn_like(X_seq_all) * noise_std, dim=-1, eps=1e-6)
        else:
            xt, xs = X_tok_all, X_seq_all

        lg_t = head.forward_tok(xt)
        bce_t = F.binary_cross_entropy_with_logits(lg_t, Y_tok, pos_weight=pos_w)
        wm_t = wise_margin_loss(lg_t[Y_tok > 0.5], lg_t[Y_tok < 0.5], alpha_neg=-2.2, beta_pos=2.4, gamma_gap=3.8)
        sib_t = F.relu(lg_t[c0_t : c0_t + n_sib_t] - (-2.5)).pow(2).mean()
        loss_t = bce_t + 0.40 * wm_t + 0.60 * sib_t

        lg_s = head.forward_seq(xs)
        bce_s = F.binary_cross_entropy_with_logits(lg_s, Y_seq, pos_weight=pos_w)
        wm_s = wise_margin_loss(lg_s[Y_seq > 0.5], lg_s[Y_seq < 0.5], alpha_neg=-2.2, beta_pos=2.4, gamma_gap=3.8)
        sib_s = F.relu(lg_s[c0_s : c0_s + n_sib_s] - (-2.5)).pow(2).mean()
        loss_s = bce_s + 0.40 * wm_s + 0.60 * sib_s

        (loss_t + loss_s).backward()
        opt.step()

    if quantize_roundtrip:
        head = RelationSubclusterHead.from_quantized_state(head.export_quantized_state(), device=dev)

    head.eval()
    with torch.no_grad():
        pt = torch.sigmoid(head.forward_tok(X_tok_all))
        ps = torch.sigmoid(head.forward_seq(X_seq_all))
        stats = {
            "train_sec": round(time.perf_counter() - t0, 3),
            "tok_pos_min": round(float(pt[Y_tok > 0.5].min().item()), 4),
            "tok_sib_max": round(float(pt[c0_t : c0_t + n_sib_t].max().item()), 4),
            "seq_pos_min": round(float(ps[Y_seq > 0.5].min().item()), 4),
            "seq_sib_max": round(float(ps[c0_s : c0_s + n_sib_s].max().item()), 4),
            "quantized_kb": round(head.quantized_payload_bytes() / 1024.0, 2),
        }
    return head, stats


class DualClusterGateBank:
    """Dual-Cluster Intersection Gate (`G_ent ∩ G_rel`) managing N `CompactCorridorCartridge`s.

    Executes inside a single transformer forward pass (zero external router, zero extra forward passes):
      - Gate 1 (`G_ent`): Fused GPU GEMM across ALL tokens `0..T-1` at `obs_layers` (`U_obs @ W_ent.T + b_ent`),
        extracting `(ent_max, ent_pos)` per card + Dominant Entity Territory Binding (`ent_max >= top_ent - margin_dom`).
      - Gate 2 (`G_rel`): 100% entity-free dual-branch relation head (`rel_tok` in proximity window `|t - t_e| <= prox_win`
        fused with `0.96 * rel_seq` and `0.92 * rel_glb`).
      - Strict Hard-Deadzone AND: Fires ONLY when BOTH `G_ent >= th_ent` (dominant) AND `G_rel >= th_rel`;
        otherwise strictly returns empty `{}` (guaranteed bit-exact `KL = 0.000000`!).
    """

    def __init__(
        self,
        obs_layers: Sequence[int],
        rel_head: RelationSubclusterHead,
        mu: torch.Tensor,
        device: torch.device,
        ent_mode: str = "gedit",         # "gedit" (1ms closed-form on unit u) | "wise_linear" (sigmoid on centered vc)
        th_ent: float = 2.6,
        gamma_ent: float = 5.0,
        margin_dom: float = 1.25,
        th_rel: float = 0.58,
        th_rel_seq: float = 0.35,
        prox_win: int = 16,
        binary_fire: bool = True,
        max_gain: float = 1.0,
        multi_fire: bool = False,
        decode_decay: Sequence[float] = (),
        bank_id: str = "dual_gate_bank",
        recency_window: int = 0,
    ) -> None:
        self.bank_id = str(bank_id)
        self.obs_layers = sorted(int(l) for l in obs_layers)
        self.max_obs_layer = int(max(self.obs_layers))
        self.min_obs_layer = int(min(self.obs_layers))
        self.device = device
        self.rel_head = rel_head.to(device).eval()
        self.mu = mu.detach().to(device=device, dtype=torch.float32).reshape(-1)
        self.ent_mode = str(ent_mode)
        self.th_ent = float(th_ent)
        self.gamma_ent = float(gamma_ent)
        self.margin_dom = float(margin_dom)
        self.th_rel = float(th_rel)
        self.th_rel_seq = float(th_rel_seq)
        self.prox_win = int(prox_win)
        self.binary_fire = bool(binary_fire)
        self.max_gain = float(max_gain)
        self.multi_fire = bool(multi_fire)
        self.decode_decay = tuple(float(x) for x in decode_decay)
        self.recency_window = max(0, int(recency_window))

        self.cards: Dict[str, CompactCorridorCartridge] = {}
        self.card_ids: List[str] = []
        self._dirty: bool = True
        self._W_ent_T: Optional[torch.Tensor] = None      # [D_obs, N] fp32 GPU
        self._b_ent: Optional[torch.Tensor] = None        # [N] fp32 GPU
        self._card_rel_idx: Optional[torch.Tensor] = None # [N] long GPU
        self._v_core_cache: Dict[str, torch.Tensor] = {}  # {cid: [D] fp32 GPU}
        self._v_aux_cache: Dict[str, torch.Tensor] = {}   # {cid: [D] fp32 GPU}
        self.inject_layer_set: Set[int] = set()

    def add_card(self, card: CompactCorridorCartridge) -> None:
        assert card.rel_name in self.rel_head.rel_to_idx, (
            f"Card {card.card_id!r} relation {card.rel_name!r} not in G_rel keys {self.rel_head.rel_keys}"
        )
        card.to(self.device)
        self.cards[card.card_id] = card
        self._dirty = True

    def add_cards_bulk(self, cards: Sequence[CompactCorridorCartridge]) -> None:
        for c in cards:
            self.add_card(c)
        self._rebuild_packed()

    def remove_card(self, card_id: str) -> bool:
        if card_id in self.cards:
            del self.cards[card_id]
            self._dirty = True
            self._rebuild_packed()
            return True
        return False

    def clear(self) -> None:
        self.cards.clear()
        self.card_ids.clear()
        self._W_ent_T = None
        self._b_ent = None
        self._card_rel_idx = None
        self._v_core_cache.clear()
        self._v_aux_cache.clear()
        self.inject_layer_set.clear()
        self._dirty = False

    def _rebuild_packed(self) -> None:
        self.card_ids = list(self.cards.keys())
        self._v_core_cache.clear()
        self._v_aux_cache.clear()
        self.inject_layer_set.clear()
        if not self.card_ids:
            self._W_ent_T = None
            self._b_ent = None
            self._card_rel_idx = None
            self._dirty = False
            return
        w_rows: List[torch.Tensor] = []
        b_vals: List[float] = []
        r_idxs: List[int] = []
        for cid in self.card_ids:
            c = self.cards[cid]
            w_rows.append(c.dequant_w_ent(device=self.device))
            b_vals.append(float(c.b_ent))
            r_idxs.append(int(self.rel_head.rel_to_idx[c.rel_name]))
            self._v_core_cache[cid] = c.dequant_v_core(device=self.device)
            if c.v_aux_q is not None and c.aux_gains:
                self._v_aux_cache[cid] = c.dequant_v_aux(device=self.device)
            self.inject_layer_set.update(int(l) for l in c.layer_gains.keys())
            self.inject_layer_set.update(int(l) for l in c.aux_gains.keys())
        self._W_ent_T = torch.stack(w_rows, dim=0).T.contiguous()  # [D_obs, N]
        self._b_ent = torch.tensor(b_vals, device=self.device, dtype=torch.float32)
        self._card_rel_idx = torch.tensor(r_idxs, device=self.device, dtype=torch.long)
        self._dirty = False

    def expected_d_model(self) -> Optional[int]:
        for c in self.cards.values():
            return int(c.d_model)
        return None

    @torch.no_grad()
    def route(
        self,
        v_obs: torch.Tensor,
        exclude_ids: Optional[Set[str]] = None,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        """Evaluate `G_ent ∩ G_rel` on sequence `v_obs [T, D_obs]`.

        Returns `(active_hits, diag)` where `active_hits` is `{}` when NO card passes BOTH gates!
        """
        if self._dirty:
            self._rebuild_packed()
        if self._W_ent_T is None or not self.card_ids:
            return {}, {"ent_top": 0.0, "rel_top": 0.0, "n_ent_cands": 0}

        dev = self.device
        v_full = v_obs.to(device=dev, dtype=torch.float32)
        t_offset = 0
        if self.recency_window > 0 and int(v_full.shape[0]) > self.recency_window:
            t_offset = int(v_full.shape[0]) - self.recency_window
            v_full = v_full[t_offset:]
        v_u = F.normalize(v_full, dim=-1, eps=1e-6)                                    # [T, D_obs]
        vc = F.normalize(v_u - self.mu, dim=-1, eps=1e-6)                              # [T, D_obs]
        T = int(v_u.shape[0])
        N = len(self.card_ids)

        # --- Gate 1: Entity Territory GEMM across ALL tokens 0..T-1 ---
        ent_in = v_u if self.ent_mode == "gedit" else vc
        z_ent = torch.matmul(ent_in, self._W_ent_T) + self._b_ent  # [T, N]
        ent_raw_max, ent_pos = z_ent.max(dim=0)                    # [N], [N]

        active_mask = torch.ones((N,), dtype=torch.bool, device=dev)
        if exclude_ids:
            for idx, cid in enumerate(self.card_ids):
                if cid in exclude_ids:
                    active_mask[idx] = False
        if not bool(active_mask.any()):
            return {}, {"ent_top": 0.0, "rel_top": 0.0, "n_ent_cands": 0}

        if self.ent_mode == "wise_linear":
            ent_score = torch.sigmoid(ent_raw_max)
        else:
            ent_score = ent_raw_max

        masked_raw = ent_raw_max.masked_fill(~active_mask, -1e9)
        top_raw = float(masked_raw.max().item())
        top_sc = float(ent_score.masked_fill(~active_mask, -1e9).max().item())

        # Dominant Entity Territory Binding: must pass deadzone th_ent AND be within margin_dom of #1 entity!
        dom_mask = (ent_score >= self.th_ent) & (ent_raw_max >= (top_raw - self.margin_dom)) & active_mask
        cand_ks = torch.nonzero(dom_mask, as_tuple=False).reshape(-1).tolist()
        if not cand_ks:
            return {}, {"ent_top": round(top_sc, 4), "rel_top": 0.0, "n_ent_cands": 0}

        # --- Gate 2: 100% Entity-Free Relation Sub-Cluster Intersection ---
        v_seq = F.normalize(v_u.mean(dim=0, keepdim=True) - self.mu, dim=-1, eps=1e-6)  # [1, D_obs]
        p_rel_tok = torch.sigmoid(self.rel_head.forward_tok(vc))                        # [T, R]
        p_rel_seq = torch.sigmoid(self.rel_head.forward_seq(v_seq))[0]                  # [R]
        idx_t = torch.arange(T, device=dev)

        passed: List[Tuple[float, str, Dict[str, Any]]] = []
        best_rel_diag = 0.0
        for k in cand_ks:
            rk = int(self._card_rel_idx[k].item())
            t_e = int(ent_pos[k].item())
            prox_mask = (idx_t - t_e).abs() <= self.prox_win
            rel_loc = float(p_rel_tok[prox_mask, rk].max().item()) if bool(prox_mask.any()) else 0.0
            rel_glb = float(p_rel_tok[:, rk].max().item())
            rel_seq = float(p_rel_seq[rk].item())
            if bool(prox_mask.any()):
                v_loc_seq = F.normalize(v_u[prox_mask].mean(dim=0, keepdim=True) - self.mu, dim=-1, eps=1e-6)
                rel_loc_seq = float(torch.sigmoid(self.rel_head.forward_seq(v_loc_seq))[0, rk].item())
            else:
                rel_loc_seq = 0.0
            # Strict sequence-level relation barrier: NEVER let a single stray wrapper/stopword token override low rel_seq!
            rel_seq_eff = max(rel_seq, rel_loc_seq)
            if rel_seq_eff < self.th_rel_seq:
                rel_sc = 0.0
            else:
                rel_tok_eff = max(rel_loc, 0.92 * rel_glb)
                rel_sc = max(rel_seq_eff, 0.5 * rel_seq_eff + 0.5 * rel_tok_eff)
            if rel_sc > best_rel_diag:
                best_rel_diag = rel_sc
            if rel_sc >= self.th_rel:
                es = float(ent_score[k].item())
                if self.ent_mode == "wise_linear":
                    ent_conf = es
                else:
                    ent_conf = max(0.0, min(1.0, (es - self.th_ent) / max(1e-4, self.gamma_ent - self.th_ent)))
                joint = min(ent_conf if self.ent_mode == "wise_linear" else (0.5 + 0.5 * ent_conf), rel_sc)
                gate_val = self.max_gain if self.binary_fire else min(self.max_gain, max(0.55, ent_conf))
                passed.append((
                    joint,
                    self.card_ids[k],
                    {
                        "gate": float(gate_val),
                        "ent_pos": t_e + t_offset,
                        "ent_score": round(es, 4),
                        "rel_score": round(rel_sc, 4),
                        "joint": round(joint, 4),
                    },
                ))

        if not passed:
            return {}, {
                "ent_top": round(top_sc, 4),
                "rel_top": round(best_rel_diag, 4),
                "n_ent_cands": len(cand_ks),
            }

        passed.sort(key=lambda x: x[0], reverse=True)
        if self.multi_fire:
            hits = {cid: info for _, cid, info in passed}
        else:
            _, win_cid, win_info = passed[0]
            hits = {win_cid: win_info}

        return hits, {
            "ent_top": round(top_sc, 4),
            "rel_top": round(best_rel_diag, 4),
            "n_ent_cands": len(cand_ks),
            "winner": passed[0][1],
            "winner_joint": passed[0][2]["joint"],
        }

    @torch.no_grad()
    def compute_layer_delta(
        self,
        li: int,
        h4_shape: Tuple[int, int, int, int],
        active_hits_by_b: List[Dict[str, Dict[str, Any]]],
        last_hits_out: Dict[str, float],
    ) -> Optional[torch.Tensor]:
        """Compute compact injection delta `[B, T, S, D]` fp32 for layer `li`, or `None` if no active hit."""
        if li not in self.inject_layer_set:
            return None
        B, T, S, D = h4_shape
        delta: Optional[torch.Tensor] = None
        for b in range(B):
            hits = active_hits_by_b[b] if b < len(active_hits_by_b) else {}
            if not hits:
                continue
            for cid, hinfo in hits.items():
                strength = float(hinfo.get("gate", 0.0))
                if strength <= 0.0 or cid not in self.cards:
                    continue
                c = self.cards[cid]
                ent_pos = int(hinfo.get("ent_pos", T - 1))

                # Check primary band
                if li in c.layer_gains:
                    gain = float(c.layer_gains[li]) * strength
                    if gain != 0.0:
                        vec = self._v_core_cache[cid] * gain  # [D]
                        delta = self._accum_band(
                            delta, h4_shape, b, T, S, vec, c.active_stream, c.inject_span, ent_pos,
                            stream_weights=c.stream_weights,
                        )
                        if strength > last_hits_out.get(cid, 0.0):
                            last_hits_out[cid] = strength

                # Check optional secondary band
                if li in c.aux_gains and cid in self._v_aux_cache:
                    gain_a = float(c.aux_gains[li]) * strength
                    if gain_a != 0.0:
                        vec_a = self._v_aux_cache[cid] * gain_a
                        delta = self._accum_band(delta, h4_shape, b, T, S, vec_a, c.aux_stream, c.aux_inject_span, ent_pos)
                        if strength > last_hits_out.get(cid, 0.0):
                            last_hits_out[cid] = strength
        return delta

    def _accum_band(
        self,
        delta: Optional[torch.Tensor],
        h4_shape: Tuple[int, int, int, int],
        b: int,
        T: int,
        S: int,
        vec: torch.Tensor,
        stream_idx: int,
        inject_span: str,
        ent_pos: int,
        stream_weights: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        if delta is None:
            delta = torch.zeros(h4_shape, device=self.device, dtype=torch.float32)
        if T == 1:
            t_slice = slice(0, 1)
        elif inject_span in ("last", "last_token"):
            t_slice = slice(T - 1, T)
        elif inject_span == "post_entity":
            t0 = min(T - 1, max(0, ent_pos + 1))
            t_slice = slice(t0, T)
        elif inject_span == "from_entity":
            t0 = min(T - 1, max(0, ent_pos))
            t_slice = slice(t0, T)
        elif inject_span == "all":
            t_slice = slice(0, T)
        else:
            raise ValueError(f"Unsupported inject_span={inject_span!r}; expected 'last', 'post_entity', 'from_entity', or 'all'.")

        if stream_weights is not None and len(stream_weights) == S:
            sw = torch.tensor(stream_weights, device=self.device, dtype=torch.float32).view(1, S, 1)
            delta[b, t_slice, :, :] += sw * vec.view(1, 1, -1)
        elif 0 <= stream_idx < S:
            delta[b, t_slice, stream_idx, :] += vec.view(1, -1)
        elif S == 1:
            delta[b, t_slice, 0, :] += vec.view(1, -1)
        else:
            delta[b, t_slice, :, :] += vec.view(1, 1, -1)
        return delta


class DynamicWaveMonitor:
    """Autoregressive Token-Timeline Dynamic Wave Monitor.

    Periodically re-scans the growing neural state timeline `(prompt + generated_so_far)` every
    `check_every` decoded tokens and at sentence boundaries (`.` / `\\n`):
      - Dynamically mounts newly surfaced cards (e.g., Card B once Sentence 1 states an intermediate entity!)
      - Smoothly decays active cards after their sentence ends (`1.0 -> 0.5 -> 0.0`) and marks them completed
        so downstream reasoning runs with zero contamination or repetition loops!
    """

    def __init__(
        self,
        check_every: int = 4,
        min_active_tokens: int = 4,
        decay_schedule: Sequence[float] = (0.5, 0.0),
        post_sentence_floor: float = 0.0,
        allow_sequential_relay: bool = True,
        stop_markers: Sequence[str] = ("final answer:",),
    ) -> None:
        self.check_every = max(1, int(check_every))
        self.min_active_tokens = max(1, int(min_active_tokens))
        self.decay_schedule = tuple(float(x) for x in decay_schedule)
        self.post_sentence_floor = max(0.0, float(post_sentence_floor))
        self.allow_sequential_relay = bool(allow_sequential_relay)
        self.stop_markers = tuple(str(m).lower() for m in stop_markers if str(m).strip())
        self.reset()

    def reset(self) -> None:
        self.obs_chunks: List[torch.Tensor] = []
        self.step: int = 0
        self.active_cid: Optional[str] = None
        self.active_info: Dict[str, Any] = {}
        self.trig_step: int = -1
        self.decay_idx: Optional[int] = None
        self.completed_ids: Set[str] = set()
        self.pending_boundary: bool = False
        self._pending_digit_dot: bool = False
        self.gen_text_buf: str = ""
        self.in_warm_hold: bool = False
        self.trace: List[Dict[str, Any]] = []

    def on_token_decoded(self, token_text: str) -> None:
        """Notify monitor of the latest decoded token text to detect sentence boundaries.
        Supports English & Chinese punctuation (`。`, `！`, `？`), defers numeric periods (`3.14` vs `42.`)
        by one token, and ignores common abbreviations (`Dr.`, `Mr.`, `vs.`, `e.g.`, `i.e.`, `v2.0`)."""
        if self._pending_digit_dot:
            self._pending_digit_dot = False
            # If the next token does NOT start with a digit, the previous '42.' was a real sentence end!
            if not (token_text and token_text[0].isdigit()):
                self.pending_boundary = True

        self.gen_text_buf += token_text
        if any(ch in token_text for ch in ("\n", "!", "?", "。", "！", "？")):
            self.pending_boundary = True
        elif "." in token_text:
            dot_pos = self.gen_text_buf.rfind(".")
            buf_before = self.gen_text_buf[:dot_pos]
            buf_after = self.gen_text_buf[dot_pos + 1 :]
            # Inline decimal / version inside the same token ("3.14", "v2.0")
            if buf_after and buf_after[0].isdigit():
                return
            # Known abbreviations & single-letter Latin initials ("Dr.", "e.", "e.g.", "i.e.", "v2.")
            if re.search(
                r"(?:(?:^|[\s(])(?:Dr|Mr|Mrs|Ms|Prof|St|Sr|Jr|vs|etc|eg|ie|e\.g|i\.e|e|i)|v\d+)$",
                buf_before,
                flags=re.IGNORECASE,
            ):
                return
            # Numbered list marker at start of line ("1.", "\n2.")
            if re.search(r"(?:^|\n)\s*\d{1,2}$", buf_before):
                return
            # Hyphenated identifier ending in digit ("Solstice-8.") -> genuine sentence end immediately!
            if re.search(r"-\d+$", buf_before):
                self.pending_boundary = True
                return
            # Trailing bare number ("The answer is 42." vs split "3" + "." + "14"):
            # if already followed by whitespace, boundary now; else defer 1 token to rule out decimals.
            if re.search(r"\b\d+$", buf_before):
                if buf_after and buf_after[0].isspace():
                    self.pending_boundary = True
                else:
                    self._pending_digit_dot = True
                return
            self.pending_boundary = True

    def on_prefill(self, v_obs: torch.Tensor, prefill_hits: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        self.reset()
        self.obs_chunks.append(v_obs.detach().float().cpu())
        if prefill_hits:
            cid, info = next(iter(prefill_hits.items()))
            self.active_cid = cid
            self.active_info = dict(info)
            self.trig_step = 0
            self.trace.append({"step": 0, "event": "prefill_trigger", "cid": cid, "gate": info["gate"]})
            return {cid: dict(self.active_info)}
        return {}

    def on_decode_step(self, v_1: torch.Tensor, gate_bank: DualClusterGateBank) -> Dict[str, Dict[str, Any]]:
        self.step += 1
        self.obs_chunks.append(v_1.detach().float().cpu())
        is_boundary = self.pending_boundary
        self.pending_boundary = False
        buf_low = self.gen_text_buf.lower()
        has_final = any(mk in buf_low for mk in self.stop_markers)

        # 1) Advance post-sentence decay (with optional gentle warm-hold floor until 'Final Answer:'!)
        if self.active_cid is not None:
            if has_final and self.in_warm_hold:
                finished = self.active_cid
                self.completed_ids.add(finished)
                self.trace.append({"step": self.step, "event": "final_answer_complete", "cid": finished})
                self.active_cid = None
                self.active_info = {}
                self.decay_idx = None
                self.in_warm_hold = False
            elif self.decay_idx is not None:
                if self.decay_idx < len(self.decay_schedule):
                    new_g = self.decay_schedule[self.decay_idx]
                    self.decay_idx += 1
                else:
                    new_g = self.post_sentence_floor
                if new_g <= 0.0:
                    finished = self.active_cid
                    self.completed_ids.add(finished)
                    self.trace.append({"step": self.step, "event": "decay_complete", "cid": finished})
                    self.active_cid = None
                    self.active_info = {}
                    self.decay_idx = None
                else:
                    self.active_info["gate"] = new_g
                    if self.decay_idx >= len(self.decay_schedule) and self.post_sentence_floor > 0.0:
                        self.in_warm_hold = True
            elif is_boundary and (self.step - self.trig_step) >= self.min_active_tokens:
                if self.decay_schedule and self.decay_schedule[0] > 0.0:
                    self.active_info["gate"] = max(self.post_sentence_floor, self.decay_schedule[0])
                    self.decay_idx = 1
                    self.trace.append({"step": self.step, "event": "sentence_decay_start", "cid": self.active_cid, "gate": self.active_info["gate"]})
                elif self.post_sentence_floor > 0.0:
                    self.active_info["gate"] = self.post_sentence_floor
                    self.in_warm_hold = True
                    self.trace.append({"step": self.step, "event": "warm_hold_start", "cid": self.active_cid, "gate": self.post_sentence_floor})
                else:
                    finished = self.active_cid
                    self.completed_ids.add(finished)
                    self.trace.append({"step": self.step, "event": "sentence_complete", "cid": finished})
                    self.active_cid = None
                    self.active_info = {}
                    self.decay_idx = None

        # 2) Rescan growing timeline when idle (at step % check_every == 0 OR sentence boundary)
        if self.active_cid is None and (self.allow_sequential_relay or not self.completed_ids):
            if (self.step % self.check_every == 0) or is_boundary:
                full_tl = torch.cat(self.obs_chunks, dim=0)
                hits, _ = gate_bank.route(full_tl, exclude_ids=self.completed_ids)
                if hits:
                    cid, info = next(iter(hits.items()))
                    self.active_cid = cid
                    self.active_info = dict(info)
                    self.trig_step = self.step
                    self.decay_idx = None
                    self.trace.append({"step": self.step, "event": "dynamic_trigger", "cid": cid, "gate": info["gate"]})

        if self.active_cid is not None and float(self.active_info.get("gate", 0.0)) > 0.0:
            return {self.active_cid: dict(self.active_info)}
        return {}


@dataclass
class DocMemoryBundle:
    """Self-contained ultra-compact binary memory bundle (<80 KB on disk for >=25K-token documents!).

    Packs N `CompactCorridorCartridge`s + quantized `G_rel` sub-cluster head + `mu` into ONE
    contiguous tensor bundle with minimal serialization overhead (<2 KB zip header).
    """
    bundle_id: str
    obs_layers: List[int]
    inject_layers: List[int]
    d_model: int
    hc_mult: int
    active_stream: int
    inject_span: str
    ent_mode: str
    th_ent: float
    gamma_ent: float
    margin_dom: float
    th_rel: float
    th_rel_seq: float
    prox_win: int
    decode_decay: Tuple[float, ...]
    cards: List[CompactCorridorCartridge]
    rel_head_quant: Dict[str, Any]
    mu_q: torch.Tensor                  # [D_obs] int8
    mu_scale: float                     # fp32
    meta: Dict[str, Any] = field(default_factory=dict)
    binary_fire: bool = True
    max_gain: float = 1.0
    multi_fire: bool = False

    @classmethod
    def from_gate_bank(
        cls,
        bundle_id: str,
        gate_bank: DualClusterGateBank,
        meta: Optional[Dict[str, Any]] = None,
    ) -> "DocMemoryBundle":
        cards = list(gate_bank.cards.values())
        assert cards, "Cannot build DocMemoryBundle from an empty DualClusterGateBank."
        c0 = cards[0]
        mu_q, mu_sc = quantize_int8_symmetric(gate_bank.mu.detach().cpu())
        return cls(
            bundle_id=bundle_id,
            obs_layers=list(gate_bank.obs_layers),
            inject_layers=list(c0.inject_layers),
            d_model=int(c0.d_model),
            hc_mult=int(c0.hc_mult),
            active_stream=int(c0.active_stream),
            inject_span=str(c0.inject_span),
            ent_mode=str(gate_bank.ent_mode),
            th_ent=float(gate_bank.th_ent),
            gamma_ent=float(gate_bank.gamma_ent),
            margin_dom=float(gate_bank.margin_dom),
            th_rel=float(gate_bank.th_rel),
            th_rel_seq=float(gate_bank.th_rel_seq),
            prox_win=int(gate_bank.prox_win),
            decode_decay=tuple(gate_bank.decode_decay),
            cards=cards,
            rel_head_quant=gate_bank.rel_head.export_quantized_state(),
            mu_q=mu_q,
            mu_scale=mu_sc,
            meta=dict(meta or {}),
            binary_fire=bool(gate_bank.binary_fire),
            max_gain=float(gate_bank.max_gain),
            multi_fire=bool(gate_bank.multi_fire),
        )

    def payload_bytes(self) -> int:
        n_cards_b = sum(c.payload_bytes() for c in self.cards)
        n_rel_b = sum(int(t.numel() * t.element_size()) for t in self.rel_head_quant["tensors"].values())
        n_mu_b = int(self.mu_q.numel()) + 4
        return n_cards_b + n_rel_b + n_mu_b

    def payload_kb(self) -> float:
        return round(self.payload_bytes() / 1024.0, 2)

    def _validate_homogeneous_cards(self) -> None:
        """Ensure all packed cards share one layer/stream/span schema so save() never silently drops fields."""
        if not self.cards:
            raise ValueError("DocMemoryBundle contains no cards.")
        ref_obs = list(self.obs_layers)
        ref_layers = list(self.inject_layers)
        has_sw = [c.stream_weights is not None for c in self.cards]
        if any(has_sw) and not all(has_sw):
            raise ValueError("DocMemoryBundle requires either all cards or no cards to specify stream_weights.")
        for c in self.cards:
            if list(c.obs_layers) != ref_obs:
                raise ValueError(
                    f"Heterogeneous obs_layers in DocMemoryBundle ({c.card_id}: {c.obs_layers} != {ref_obs})."
                )
            if list(c.inject_layers) != ref_layers:
                raise ValueError(
                    f"Heterogeneous inject_layers in DocMemoryBundle ({c.card_id}: {c.inject_layers} != {ref_layers}). "
                    "Save heterogeneous layer bands as separate bundles or individual CompactCorridorCartridge files."
                )
            if int(c.active_stream) != int(self.active_stream):
                raise ValueError(
                    f"Heterogeneous active_stream in DocMemoryBundle ({c.card_id}: {c.active_stream} != {self.active_stream})."
                )
            if str(c.inject_span) != str(self.inject_span):
                raise ValueError(
                    f"Heterogeneous inject_span in DocMemoryBundle ({c.card_id}: {c.inject_span!r} != {self.inject_span!r})."
                )
            if c.aux_layers or c.v_aux_q is not None:
                raise ValueError(
                    f"Card {c.card_id} contains aux_layers/v_aux_q which DocMemoryBundle does not serialize; "
                    "save it individually via CompactCorridorCartridge.save()."
                )

    def save(self, path: Path) -> int:
        """Save all homogeneous cards packed into contiguous INT8 tensors for minimum disk footprint; returns exact disk bytes."""
        self._validate_homogeneous_cards()
        path.parent.mkdir(parents=True, exist_ok=True)
        rel_keys = list(self.rel_head_quant["rel_keys"])
        rk_to_i = {rk: i for i, rk in enumerate(rel_keys)}
        N = len(self.cards)
        L = len(self.inject_layers)

        W_ent_q = torch.stack([c.w_ent_q.detach().cpu().to(torch.int8) for c in self.cards], dim=0)
        V_core_q = torch.stack([c.v_core_q.detach().cpu().to(torch.int8) for c in self.cards], dim=0)
        scales_b = torch.tensor(
            [[float(c.w_ent_scale), float(c.v_core_scale), float(c.b_ent)] for c in self.cards],
            dtype=torch.float32,
        )
        gains = torch.tensor(
            [[float(c.layer_gains.get(l, 0.0)) for l in self.inject_layers] for c in self.cards],
            dtype=torch.float16,
        )
        rel_idxs = torch.tensor([rk_to_i[c.rel_name] for c in self.cards], dtype=torch.int16)

        pack: Dict[str, Any] = {
            "t": "DocMemoryBundle_v2",
            "id": self.bundle_id,
            "cfg": [
                self.obs_layers, self.inject_layers, self.d_model, self.hc_mult, self.active_stream,
                self.inject_span, self.ent_mode, self.th_ent, self.gamma_ent, self.margin_dom,
                self.th_rel, self.prox_win, list(self.decode_decay), self.th_rel_seq,
                self.binary_fire, self.max_gain, self.multi_fire,
            ],
            "cids": [c.card_id for c in self.cards],
            "W_ent_q": W_ent_q,
            "V_core_q": V_core_q,
            "scales_b": scales_b,
            "gains": gains,
            "s_weights": (
                torch.tensor([c.stream_weights for c in self.cards], dtype=torch.float16)
                if all(c.stream_weights is not None for c in self.cards) else None
            ),
            "rel_idxs": rel_idxs,
            "rel_q": self.rel_head_quant,
            "mu_q": self.mu_q.detach().cpu().to(torch.int8),
            "mu_s": float(self.mu_scale),
            "meta": self.meta,
        }
        torch.save(pack, path)
        return int(path.stat().st_size)

    @classmethod
    def load(cls, path: Path) -> "DocMemoryBundle":
        d = torch.load(path, map_location="cpu", weights_only=True)
        cfg_l = d["cfg"]
        (
            obs_layers, inject_layers, d_model, hc_mult, active_stream,
            inject_span, ent_mode, th_ent, gamma_ent, margin_dom,
            th_rel, prox_win, decode_decay,
        ) = cfg_l[:13]
        th_rel_seq = float(cfg_l[13]) if len(cfg_l) > 13 else 0.35
        binary_fire = bool(cfg_l[14]) if len(cfg_l) > 14 else True
        max_gain = float(cfg_l[15]) if len(cfg_l) > 15 else 1.0
        multi_fire = bool(cfg_l[16]) if len(cfg_l) > 16 else False
        rel_keys = list(d["rel_q"]["rel_keys"])
        cids = list(d["cids"])
        W_ent_q = d["W_ent_q"]
        V_core_q = d["V_core_q"]
        scales_b = d["scales_b"]
        gains = d["gains"]
        s_weights_t = d.get("s_weights", None)
        rel_idxs = d["rel_idxs"]
        cards: List[CompactCorridorCartridge] = []
        for i, cid in enumerate(cids):
            lg = {int(inject_layers[j]): float(gains[i, j].item()) for j in range(len(inject_layers))}
            sw_i = [float(x) for x in s_weights_t[i].tolist()] if s_weights_t is not None else None
            cards.append(CompactCorridorCartridge(
                card_id=cid,
                rel_name=rel_keys[int(rel_idxs[i].item())],
                obs_layers=[int(x) for x in obs_layers],
                inject_layers=[int(x) for x in inject_layers],
                d_model=int(d_model),
                hc_mult=int(hc_mult),
                active_stream=int(active_stream),
                w_ent_q=W_ent_q[i].clone(),
                w_ent_scale=float(scales_b[i, 0].item()),
                b_ent=float(scales_b[i, 2].item()),
                v_core_q=V_core_q[i].clone(),
                v_core_scale=float(scales_b[i, 1].item()),
                layer_gains=lg,
                inject_span=str(inject_span),
                stream_weights=sw_i,
            ))
        return cls(
            bundle_id=str(d["id"]),
            obs_layers=[int(x) for x in obs_layers],
            inject_layers=[int(x) for x in inject_layers],
            d_model=int(d_model),
            hc_mult=int(hc_mult),
            active_stream=int(active_stream),
            inject_span=str(inject_span),
            ent_mode=str(ent_mode),
            th_ent=float(th_ent),
            gamma_ent=float(gamma_ent),
            margin_dom=float(margin_dom),
            th_rel=float(th_rel),
            th_rel_seq=th_rel_seq,
            prox_win=int(prox_win),
            decode_decay=tuple(float(x) for x in decode_decay),
            cards=cards,
            rel_head_quant=d["rel_q"],
            mu_q=d["mu_q"],
            mu_scale=float(d["mu_s"]),
            meta=dict(d.get("meta", {})),
            binary_fire=binary_fire,
            max_gain=max_gain,
            multi_fire=multi_fire,
        )

    def to_gate_bank(self, device: torch.device) -> DualClusterGateBank:
        rel_head = RelationSubclusterHead.from_quantized_state(self.rel_head_quant, device=device)
        mu = dequantize_int8_symmetric(self.mu_q, self.mu_scale, dtype=torch.float32, device=device)
        gb = DualClusterGateBank(
            obs_layers=self.obs_layers,
            rel_head=rel_head,
            mu=mu,
            device=device,
            ent_mode=self.ent_mode,
            th_ent=self.th_ent,
            gamma_ent=self.gamma_ent,
            margin_dom=self.margin_dom,
            th_rel=self.th_rel,
            th_rel_seq=self.th_rel_seq,
            prox_win=self.prox_win,
            binary_fire=self.binary_fire,
            max_gain=self.max_gain,
            multi_fire=self.multi_fire,
            decode_decay=self.decode_decay,
            bank_id=self.bundle_id,
        )
        gb.add_cards_bulk(self.cards)
        return gb


# ============================================================================
# 2.5 v2.0 NONLINEAR MID-LAYER SiLU CAPSULE + MULTI-BRANCH NEURAL GATE
# ============================================================================

class MultiBranchNeuralGate:
    """Pure mid-layer multi-branch semantic gate with strict hard-deadzone bypass (ZERO string matching!).

    Observes normalized hidden states at `obs_layers` strictly upstream of capsule injection layers.
    Supports both token-max scoring (`W_tok`) and optional sequence-level intent gating (`W_seq`,
    preventing single stray domain keywords in benign queries from causing false triggers).
    When no branch passes its threshold, returns `(None, score, "none")` so the downstream
    `NonlinearBehaviorCapsule` is strictly bypassed -> guaranteed bit-exact `KL = 0.000000`.
    """

    def __init__(
        self,
        capsule_id: str,
        obs_layers: Sequence[int],
        mu: torch.Tensor,                      # [D_obs]
        w_branches: torch.Tensor,              # [K, D_obs]
        b_branches: torch.Tensor,              # [K]
        branch_names: Sequence[str],
        thresholds: Sequence[float],
        w_seq: Optional[torch.Tensor] = None,  # [K, D_obs]
        b_seq: Optional[torch.Tensor] = None,  # [K]
        seq_thresholds: Optional[Sequence[float]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.capsule_id = str(capsule_id)
        self.obs_layers = sorted(int(l) for l in obs_layers)
        self.min_obs_layer = int(min(self.obs_layers))
        self.max_obs_layer = int(max(self.obs_layers))
        self.branch_names = list(branch_names)
        self.thresholds = [float(t) for t in thresholds]
        self.seq_thresholds = (
            [float(t) for t in seq_thresholds]
            if seq_thresholds is not None
            else [0.35] * len(self.branch_names)
        )
        dev = device or mu.device
        self.device = dev
        self.mu = mu.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        self.w = w_branches.detach().to(device=dev, dtype=torch.float32)
        self.b = b_branches.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        self.w_seq = None if w_seq is None else w_seq.detach().to(device=dev, dtype=torch.float32)
        self.b_seq = None if b_seq is None else b_seq.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        self.active = True

    def to(self, device: torch.device) -> "MultiBranchNeuralGate":
        self.device = device
        self.mu = self.mu.to(device=device, dtype=torch.float32)
        self.w = self.w.to(device=device, dtype=torch.float32)
        self.b = self.b.to(device=device, dtype=torch.float32)
        if self.w_seq is not None:
            self.w_seq = self.w_seq.to(device=device, dtype=torch.float32)
        if self.b_seq is not None:
            self.b_seq = self.b_seq.to(device=device, dtype=torch.float32)
        return self

    def disable(self) -> float:
        t0 = time.perf_counter()
        self.active = False
        return (time.perf_counter() - t0) * 1e6

    def enable(self) -> None:
        self.active = True

    def size_bytes_bf16(self) -> int:
        n = int(self.mu.numel() + self.w.numel() + self.b.numel())
        if self.w_seq is not None and self.b_seq is not None:
            n += int(self.w_seq.numel() + self.b_seq.numel())
        return n * 2

    def size_bytes_int8(self) -> int:
        n = int(self.mu.numel() + self.w.numel()) + 4 * (1 + int(self.w.shape[0])) + int(self.b.numel()) * 2
        if self.w_seq is not None and self.b_seq is not None:
            n += int(self.w_seq.numel()) + 4 * int(self.w_seq.shape[0]) + int(self.b_seq.numel()) * 2
        return n

    @torch.no_grad()
    def route(self, v_obs: torch.Tensor) -> Tuple[Optional[str], float, str]:
        if not self.active or v_obs.shape[0] == 0:
            return None, 0.0, "disabled"
        v_u = F.normalize(v_obs.to(device=self.device, dtype=torch.float32), dim=-1, eps=1e-6)
        vc = F.normalize(v_u - self.mu, dim=-1, eps=1e-6)  # [T, D_obs]
        p_tok = torch.sigmoid(vc @ self.w.T + self.b).max(dim=0).values  # [K]
        if self.w_seq is not None and self.b_seq is not None:
            v_seq = F.normalize(v_u.mean(dim=0, keepdim=True) - self.mu, dim=-1, eps=1e-6)
            p_seq = torch.sigmoid(v_seq @ self.w_seq.T + self.b_seq)[0]  # [K]
        else:
            p_seq = None

        best_k = -1
        best_sc = 0.0
        max_diag = 0.0
        for k in range(len(self.branch_names)):
            pt = float(p_tok[k].item())
            if p_seq is not None:
                ps = float(p_seq[k].item())
                if ps < self.seq_thresholds[k]:
                    sc = 0.0
                else:
                    sc = max(ps, 0.5 * ps + 0.5 * pt)
            else:
                sc = pt
            if sc > max_diag:
                max_diag = sc
            if sc >= self.thresholds[k] and sc > best_sc:
                best_sc = sc
                best_k = k
        if best_k >= 0:
            return self.capsule_id, round(best_sc, 4), self.branch_names[best_k]
        return None, round(max_diag, 4), "none"

    def export_state(self, quantize_int8: bool = False) -> Dict[str, Any]:
        st: Dict[str, Any] = {
            "capsule_id": self.capsule_id,
            "obs_layers": list(self.obs_layers),
            "branch_names": list(self.branch_names),
            "thresholds": list(self.thresholds),
            "seq_thresholds": list(self.seq_thresholds),
            "quantized": bool(quantize_int8),
        }
        if quantize_int8:
            mu_q, mu_s = quantize_int8_symmetric(self.mu.detach().cpu())
            wq, ws = quantize_int8_per_row(self.w.detach().cpu())
            st.update({
                "mu_q": mu_q, "mu_s": mu_s,
                "w_q": wq, "w_s": ws.to(torch.float16),
                "b": self.b.detach().cpu().to(torch.float16),
            })
            if self.w_seq is not None and self.b_seq is not None:
                wsq, wss = quantize_int8_per_row(self.w_seq.detach().cpu())
                st.update({
                    "w_seq_q": wsq, "w_seq_s": wss.to(torch.float16),
                    "b_seq": self.b_seq.detach().cpu().to(torch.float16),
                })
        else:
            st.update({
                "mu": self.mu.detach().cpu().to(torch.bfloat16),
                "w": self.w.detach().cpu().to(torch.bfloat16),
                "b": self.b.detach().cpu().to(torch.bfloat16),
            })
            if self.w_seq is not None and self.b_seq is not None:
                st.update({
                    "w_seq": self.w_seq.detach().cpu().to(torch.bfloat16),
                    "b_seq": self.b_seq.detach().cpu().to(torch.bfloat16),
                })
        return st

    @classmethod
    def from_state(cls, st: Dict[str, Any], device: Optional[torch.device] = None) -> "MultiBranchNeuralGate":
        if st.get("quantized", False):
            mu = dequantize_int8_symmetric(st["mu_q"], float(st["mu_s"]), dtype=torch.float32)
            w = dequantize_int8_per_row(st["w_q"], st["w_s"].float())
            b = st["b"].float()
            w_seq = dequantize_int8_per_row(st["w_seq_q"], st["w_seq_s"].float()) if "w_seq_q" in st else None
            b_seq = st["b_seq"].float() if "b_seq" in st else None
        else:
            mu = st["mu"].float()
            w = st["w"].float()
            b = st["b"].float()
            w_seq = st["w_seq"].float() if "w_seq" in st else None
            b_seq = st["b_seq"].float() if "b_seq" in st else None
        return cls(
            capsule_id=str(st["capsule_id"]),
            obs_layers=st["obs_layers"],
            mu=mu,
            w_branches=w,
            b_branches=b,
            branch_names=st["branch_names"],
            thresholds=st["thresholds"],
            w_seq=w_seq,
            b_seq=b_seq,
            seq_thresholds=st.get("seq_thresholds"),
            device=device,
        )


def train_multi_branch_neural_gate(
    capsule_id: str,
    obs_layers: Sequence[int],
    branch_names: Sequence[str],
    pos_tok_by_branch: Dict[str, torch.Tensor],
    pos_seq_by_branch: Dict[str, torch.Tensor],
    neg_toks: torch.Tensor,
    neg_seqs: torch.Tensor,
    mu: torch.Tensor,
    steps: int = 360,
    lr: float = 8e-3,
    wd: float = 3e-2,
    noise_std: float = 0.025,
    thresholds: Optional[Sequence[float]] = None,
    seq_thresholds: Optional[Sequence[float]] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> Tuple[MultiBranchNeuralGate, Dict[str, float]]:
    """Train a pure mid-layer `MultiBranchNeuralGate` (dual token + sequence branches) with
    BCE + WISE margin + hard-negative deadzone suppression (~1-2s on GPU, strictly zero-leakage!)."""
    torch.manual_seed(seed)
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    mu_d = mu.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    d_obs = int(mu_d.numel())
    bnames = list(branch_names)
    K = len(bnames)

    def _norm(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.detach().to(device=dev, dtype=torch.float32) - mu_d, dim=-1, eps=1e-6)

    Xt_pos = [_norm(pos_tok_by_branch[bn]) for bn in bnames]
    Xs_pos = [_norm(pos_seq_by_branch[bn]) for bn in bnames]
    Xt_neg = _norm(neg_toks)
    Xs_neg = _norm(neg_seqs)

    Xt_all = torch.cat(Xt_pos + [Xt_neg], dim=0)
    Yt = torch.zeros((Xt_all.shape[0], K), dtype=torch.float32, device=dev)
    c0_t = 0
    for k, xp in enumerate(Xt_pos):
        Yt[c0_t : c0_t + xp.shape[0], k] = 1.0
        c0_t += xp.shape[0]

    Xs_all = torch.cat(Xs_pos + [Xs_neg], dim=0)
    Ys = torch.zeros((Xs_all.shape[0], K), dtype=torch.float32, device=dev)
    c0_s = 0
    for k, xp in enumerate(Xs_pos):
        Ys[c0_s : c0_s + xp.shape[0], k] = 1.0
        c0_s += xp.shape[0]

    tok_lin = nn.Linear(d_obs, K).to(dev)
    seq_lin = nn.Linear(d_obs, K).to(dev)
    nn.init.normal_(tok_lin.weight, std=0.02)
    nn.init.zeros_(tok_lin.bias)
    nn.init.normal_(seq_lin.weight, std=0.02)
    nn.init.zeros_(seq_lin.bias)

    opt = torch.optim.AdamW(list(tok_lin.parameters()) + list(seq_lin.parameters()), lr=lr, weight_decay=wd)
    pos_w_t = torch.full((K,), max(4.0, float(Xt_neg.shape[0]) / max(1.0, float(c0_t))), device=dev)
    pos_w_s = torch.full((K,), max(4.0, float(Xs_neg.shape[0]) / max(1.0, float(c0_s))), device=dev)

    t0 = time.perf_counter()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        if noise_std > 0.0:
            xt = F.normalize(Xt_all + torch.randn_like(Xt_all) * noise_std, dim=-1, eps=1e-6)
            xs = F.normalize(Xs_all + torch.randn_like(Xs_all) * noise_std, dim=-1, eps=1e-6)
        else:
            xt, xs = Xt_all, Xs_all

        lgt = tok_lin(xt)
        loss_t = (
            F.binary_cross_entropy_with_logits(lgt, Yt, pos_weight=pos_w_t)
            + 0.40 * wise_margin_loss(lgt[Yt > 0.5], lgt[Yt < 0.5], alpha_neg=-2.4, beta_pos=2.4, gamma_gap=4.0)
            + 0.70 * F.relu(lgt[c0_t:] - (-2.6)).pow(2).mean()
        )
        lgs = seq_lin(xs)
        loss_s = (
            F.binary_cross_entropy_with_logits(lgs, Ys, pos_weight=pos_w_s)
            + 0.45 * wise_margin_loss(lgs[Ys > 0.5], lgs[Ys < 0.5], alpha_neg=-2.4, beta_pos=2.6, gamma_gap=4.2)
            + 0.80 * F.relu(lgs[c0_s:] - (-2.8)).pow(2).mean()
        )
        (loss_t + loss_s).backward()
        opt.step()

    with torch.no_grad():
        pt = torch.sigmoid(tok_lin(Xt_all))
        ps = torch.sigmoid(seq_lin(Xs_all))
        tok_pos_min = float(pt[Yt > 0.5].min().item())
        tok_neg_max = float(pt[c0_t:].max().item())
        seq_pos_min = float(ps[Ys > 0.5].min().item())
        seq_neg_max = float(ps[c0_s:].max().item())

    ths = list(thresholds) if thresholds is not None else [0.60] * K
    sths = list(seq_thresholds) if seq_thresholds is not None else [max(0.45, min(0.70, 0.5 * (seq_pos_min + seq_neg_max)))] * K

    gate = MultiBranchNeuralGate(
        capsule_id=capsule_id,
        obs_layers=obs_layers,
        mu=mu_d,
        w_branches=tok_lin.weight.detach(),
        b_branches=tok_lin.bias.detach(),
        branch_names=bnames,
        thresholds=ths,
        w_seq=seq_lin.weight.detach(),
        b_seq=seq_lin.bias.detach(),
        seq_thresholds=sths,
        device=dev,
    )
    stats = {
        "train_sec": round(time.perf_counter() - t0, 3),
        "tok_pos_min": round(tok_pos_min, 4),
        "tok_neg_max": round(tok_neg_max, 4),
        "seq_pos_min": round(seq_pos_min, 4),
        "seq_neg_max": round(seq_neg_max, 4),
        "size_kb_bf16": round(gate.size_bytes_bf16() / 1024.0, 2),
        "size_kb_int8": round(gate.size_bytes_int8() / 1024.0, 2),
    }
    return gate, stats


class NonlinearBehaviorCapsule(nn.Module):
    """v2.0 Mid-Layer Low-Rank Nonlinear SiLU Behavior Capsule (~192 KB BF16 / ~96 KB INT8 on 35B!).

    Replaces brittle v1.0 static CAA constant-vector additions (`h += alpha * v`) with an
    input-conditioned mid-layer nonlinear bottleneck:
        h_in [B, T, S, D] -> collapse/mean -> x [B, T, D]
        -> Linear(D, rank, bias=True) -> SiLU -> Linear(rank, D, bias=False) -> delta_1 [B, T, D]
        -> outer multiply by learned stream_w[l] [S] -> delta_4s [B, T, S, D]

    Can be mounted either unconditionally (promptless persona / strict JSON / pure Python tools)
    or behind a pure mid-layer `MultiBranchNeuralGate` (conditional compliance guard with
    guaranteed bit-exact `KL = 0.000000` on unrelated/benign inputs).
    """

    def __init__(
        self,
        card_id: str,
        layers: Sequence[int],
        d_model: int,
        hc_mult: int = 4,
        rank: int = 4,
        gate: Optional[MultiBranchNeuralGate] = None,
        apply_scale: float = 1.0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.card_id = str(card_id)
        self.layers = sorted(int(l) for l in layers)
        self.layer_set: Set[int] = set(self.layers)
        self.d_model = int(d_model)
        self.hc_mult = int(hc_mult)
        self.rank = int(rank)
        self.gate: Optional[MultiBranchNeuralGate] = gate
        self.apply_scale = float(apply_scale)
        self.meta: Dict[str, Any] = dict(meta or {})

        self.down = nn.ModuleDict()
        self.up = nn.ModuleDict()
        self.stream_w = nn.ParameterDict()

        if self.hc_mult == 4:
            init_sw = torch.tensor([0.35, 0.70, 0.55, 0.25], dtype=torch.float32)
        else:
            init_sw = torch.ones((self.hc_mult,), dtype=torch.float32)

        for l in self.layers:
            k = str(l)
            dl = nn.Linear(self.d_model, self.rank, bias=True)
            ul = nn.Linear(self.rank, self.d_model, bias=False)
            nn.init.kaiming_uniform_(dl.weight, a=math.sqrt(5))
            nn.init.zeros_(dl.bias)
            nn.init.zeros_(ul.weight)  # Zero-init so step 0 starts at exact base model identity!
            self.down[k] = dl
            self.up[k] = ul
            self.stream_w[k] = nn.Parameter(init_sw.clone())

    def to_device(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> "NonlinearBehaviorCapsule":
        if dtype is not None:
            super().to(device=device, dtype=dtype)
        else:
            super().to(device=device)
        if self.gate is not None:
            self.gate.to(device)
        return self

    def compute_delta(self, li: int, h4: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute `[B, T, S, D]` state-dependent nonlinear SiLU delta at layer `li`."""
        if int(li) not in self.layer_set:
            return None
        k = str(int(li))
        dl = self.down[k]
        ul = self.up[k]
        sw = self.stream_w[k]
        p_dtype = dl.weight.dtype
        x = h4.mean(dim=2).to(dtype=p_dtype)  # [B, T, D]
        mid = F.silu(dl(x))                   # [B, T, rank]
        d1 = ul(mid)                          # [B, T, D]
        S = int(h4.shape[2])
        if sw.numel() == S:
            sw_v = sw.to(dtype=d1.dtype).view(1, 1, S, 1)
            out = d1.unsqueeze(2) * sw_v
        else:
            out = d1.unsqueeze(2).expand(-1, -1, S, -1)
        if self.apply_scale != 1.0:
            out = out * self.apply_scale
        return out

    def param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def size_bytes_bf16(self, include_gate: bool = True) -> int:
        nb = self.param_count() * 2
        if include_gate and self.gate is not None:
            nb += self.gate.size_bytes_bf16()
        return nb

    def size_bytes_int8(self, include_gate: bool = True) -> int:
        nb = 0
        for l in self.layers:
            k = str(l)
            # down.weight [r, D] int8 + r*2B scale + r*2B bias
            nb += int(self.down[k].weight.numel()) + self.rank * 4
            # up.weight [D, r] int8 + D*2B scale (or r*2B col-wise scale)
            nb += int(self.up[k].weight.numel()) + self.rank * 2
            # stream_w [S] fp16
            nb += self.hc_mult * 2
        if include_gate and self.gate is not None:
            nb += self.gate.size_bytes_int8()
        return nb

    def size_kb_bf16(self, include_gate: bool = True) -> float:
        return round(self.size_bytes_bf16(include_gate=include_gate) / 1024.0, 2)

    def size_kb_int8(self, include_gate: bool = True) -> float:
        return round(self.size_bytes_int8(include_gate=include_gate) / 1024.0, 2)

    def save(self, path: Path, quantize_int8: bool = False) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, Any] = {}
        for l in self.layers:
            k = str(l)
            dw = self.down[k].weight.detach().cpu()
            db = self.down[k].bias.detach().cpu()
            uw = self.up[k].weight.detach().cpu()
            sw = self.stream_w[k].detach().cpu()
            if quantize_int8:
                dw_q, dw_s = quantize_int8_per_row(dw)
                # Quantize up.weight [D, r] column-wise (only r scales!) for minimal overhead + exact precision
                uw_t_q, uw_t_s = quantize_int8_per_row(uw.T.contiguous())
                tensors[f"{k}.dw_q"] = dw_q
                tensors[f"{k}.dw_s"] = dw_s.to(torch.float16)
                tensors[f"{k}.db"] = db.to(torch.float16)
                tensors[f"{k}.uw_tq"] = uw_t_q
                tensors[f"{k}.uw_ts"] = uw_t_s.to(torch.float16)
                tensors[f"{k}.sw"] = sw.to(torch.float16)
            else:
                tensors[f"{k}.dw"] = dw.to(torch.bfloat16)
                tensors[f"{k}.db"] = db.to(torch.bfloat16)
                tensors[f"{k}.uw"] = uw.to(torch.bfloat16)
                tensors[f"{k}.sw"] = sw.to(torch.bfloat16)

        pack = {
            "type": "NonlinearBehaviorCapsule_v2",
            "card_id": self.card_id,
            "layers": list(self.layers),
            "d_model": self.d_model,
            "hc_mult": self.hc_mult,
            "rank": self.rank,
            "apply_scale": self.apply_scale,
            "quantized": bool(quantize_int8),
            "tensors": tensors,
            "gate": None if self.gate is None else self.gate.export_state(quantize_int8=quantize_int8),
            "meta": self.meta,
        }
        torch.save(pack, path)
        return int(path.stat().st_size)

    @classmethod
    def load(
        cls,
        path: Path,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "NonlinearBehaviorCapsule":
        d = torch.load(path, map_location="cpu", weights_only=True)
        gate_st = d.get("gate")
        gate = MultiBranchNeuralGate.from_state(gate_st, device=device) if gate_st is not None else None
        obj = cls(
            card_id=str(d["card_id"]),
            layers=d["layers"],
            d_model=int(d["d_model"]),
            hc_mult=int(d["hc_mult"]),
            rank=int(d["rank"]),
            gate=gate,
            apply_scale=float(d.get("apply_scale", 1.0)),
            meta=dict(d.get("meta", {})),
        )
        ts = d["tensors"]
        is_q = bool(d.get("quantized", False))
        with torch.no_grad():
            for l in obj.layers:
                k = str(l)
                if is_q:
                    dw = dequantize_int8_per_row(ts[f"{k}.dw_q"], ts[f"{k}.dw_s"].float())
                    uw = dequantize_int8_per_row(ts[f"{k}.uw_tq"], ts[f"{k}.uw_ts"].float()).T.contiguous()
                    db = ts[f"{k}.db"].float()
                    sw = ts[f"{k}.sw"].float()
                else:
                    dw = ts[f"{k}.dw"].float()
                    uw = ts[f"{k}.uw"].float()
                    db = ts[f"{k}.db"].float()
                    sw = ts[f"{k}.sw"].float()
                obj.down[k].weight.copy_(dw)
                obj.down[k].bias.copy_(db)
                obj.up[k].weight.copy_(uw)
                obj.stream_w[k].copy_(sw)
        if device is not None:
            obj.to_device(device=device, dtype=dtype)
        obj.eval()
        return obj


def build_provenance_aware_messages(
    history: Sequence[Dict[str, Any]],
    active_card_ids: Sequence[str],
    isolate_unplugged_turns: bool = True,
) -> List[Dict[str, str]]:
    """Lightweight provenance-tracked multi-turn unplug helper.

    Each item in `history` is `{"role": "user"|"assistant", "content": str, "mounted_cards": List[str]}`.
    When `isolate_unplugged_turns=True`, any previous assistant turn generated under a cartridge that
    has since been hot-unplugged is replaced with a concise provenance boundary marker so the base
    model's own attention does NOT continue mimicking the unplugged persona from raw conversation history!
    """
    active_set = set(active_card_ids)
    out: List[Dict[str, str]] = []
    for m in history:
        role = str(m["role"])
        content = str(m["content"])
        mounted = list(m.get("mounted_cards", []))
        if isolate_unplugged_turns and mounted:
            unplugged = [cid for cid in mounted if cid not in active_set]
            if unplugged:
                if role == "assistant":
                    out.append({
                        "role": "assistant",
                        "content": "[Previous turn generated by a temporary role cartridge that has now been unplugged; resume normal default assistant behavior.]",
                    })
                elif role == "user":
                    out.append({
                        "role": "user",
                        "content": "[Private user note stored on a living memory cartridge that has now been unplugged.]",
                    })
                continue
        out.append({"role": role, "content": content})
    return out


class CartridgeBankSession:
    """Zero-copy per-trajectory execution view over a shared `CartridgeBank`.

    Guarantees isolated `DualClusterGateBank` observation/hit buffers, `NonlinearBehaviorCapsule`
    gate states, and `DynamicWaveMonitor` timelines across lockstep batched trajectories with
    ZERO duplicated GPU parameter memory!
    """

    def __init__(
        self,
        parent: "CartridgeBank",
        wave_monitors: Optional[Dict[int, DynamicWaveMonitor]] = None,
    ) -> None:
        self.parent = parent
        self.wave_monitors: Dict[int, DynamicWaveMonitor] = dict(wave_monitors or {})
        self._dgb_states: Dict[int, Dict[str, Any]] = {}
        self._nl_states: Dict[str, Dict[str, Any]] = {}
        self.last_hits: Dict[str, float] = {}
        self.last_layer_us: float = 0.0

    def is_empty(self) -> bool:
        return self.parent.is_empty()

    def reset_telemetry(self) -> None:
        self.last_hits.clear()
        self.last_layer_us = 0.0
        self._dgb_states.clear()
        self._nl_states.clear()
        for wm in self.wave_monitors.values():
            wm.reset()

    def on_token_decoded(self, token_text: str) -> None:
        for wm in self.wave_monitors.values():
            wm.on_token_decoded(token_text)

    @torch.no_grad()
    def apply_inplace(self, li: int, h: torch.Tensor) -> None:
        self.parent._apply_inplace_impl(
            li=li,
            h=h,
            dgb_states=self._dgb_states,
            nl_states=self._nl_states,
            wave_monitors=self.wave_monitors,
            last_hits=self.last_hits,
            session=self,
        )


# ============================================================================
# 3. FUSED MULTI-CARTRIDGE RUNTIME BANK (1..100+ BARE CONCURRENT, <5 us UNPLUG)
# ============================================================================

class CartridgeBank:
    """High-speed fused GPU runtime container mounting FactCartridges, DarkCorridorCapsules,
    PersonaCartridges, and v2.0 DualClusterGateBanks / DocMemoryBundles concurrently BARE.

    Calling `apply_inplace(layer_idx, h)` modifies `h` (`[B, T, S, D]` or `[B, T, D]`) in-place.
    When no gate fires, `h` is NOT touched (guaranteed bit-exact `KL = 0.000000`).
    """

    def __init__(self, device: torch.device, hc_mult: int = 4) -> None:
        self.device = device
        self.hc_mult = int(hc_mult)
        self.facts: Dict[str, FactCartridge] = {}
        self.corridors: Dict[str, DarkCorridorCapsule] = {}
        self.personas: Dict[str, PersonaCartridge] = {}
        self.nonlinear_capsules: Dict[str, NonlinearBehaviorCapsule] = {}
        self.dual_gate_banks: List[DualClusterGateBank] = []
        # Fused per-layer packed tensors for O(1) GEMM across 50-100+ FactCartridges!
        self._dirty: bool = True
        self._packed_facts: Dict[int, Dict[str, Any]] = {}
        # Default single-trajectory session state
        self._default_dgb_states: Dict[int, Dict[str, Any]] = {}
        self._default_nl_states: Dict[str, Dict[str, Any]] = {}
        self._default_wave_monitors: Dict[int, DynamicWaveMonitor] = {}
        # Live telemetry (reset per forward pass if desired)
        self.last_hits: Dict[str, float] = {}
        self.last_layer_us: float = 0.0

    def mount_dual_gate_bank(self, dgb: DualClusterGateBank) -> float:
        """Mount a v2.0 `DualClusterGateBank` (G_ent ∩ G_rel + CompactCorridorCartridges)."""
        t0 = time.perf_counter()
        dgb._rebuild_packed()
        self.dual_gate_banks.append(dgb)
        return (time.perf_counter() - t0) * 1e6

    def mount_doc_bundle(self, bundle: DocMemoryBundle) -> float:
        """Mount a self-contained compact `DocMemoryBundle` (<80 KB) directly onto GPU."""
        t0 = time.perf_counter()
        dgb = bundle.to_gate_bank(self.device)
        self.dual_gate_banks.append(dgb)
        return (time.perf_counter() - t0) * 1e6

    def unmount_dual_gate_bank(self, dgb: DualClusterGateBank) -> float:
        """Safely unmount a DualClusterGateBank without shifting state keys of remaining banks."""
        t0 = time.perf_counter()
        if dgb in self.dual_gate_banks:
            idx = self.dual_gate_banks.index(dgb)
            self.dual_gate_banks.pop(idx)
            self._default_dgb_states.pop(id(dgb), None)
            self._default_wave_monitors.pop(id(dgb), None)
            # Re-index any legacy integer fallback keys bound before mount_dual_gate_bank
            if any(isinstance(k, int) and k < 1_000_000 for k in self._default_wave_monitors):
                rebuilt: Dict[int, DynamicWaveMonitor] = {}
                for k, v in self._default_wave_monitors.items():
                    if isinstance(k, int) and k < 1_000_000:
                        if k == idx:
                            continue
                        rebuilt[k - 1 if k > idx else k] = v
                    else:
                        rebuilt[k] = v
                self._default_wave_monitors = rebuilt
        return (time.perf_counter() - t0) * 1e6

    def attach_wave_monitor(self, bank_index: int, monitor: DynamicWaveMonitor) -> None:
        """Bind a DynamicWaveMonitor to the bank currently at `bank_index` using its object identity `id(dgb)`."""
        idx = int(bank_index)
        if 0 <= idx < len(self.dual_gate_banks):
            self._default_wave_monitors[id(self.dual_gate_banks[idx])] = monitor
        else:
            self._default_wave_monitors[idx] = monitor

    def on_token_decoded(self, token_text: str) -> None:
        for wm in self._default_wave_monitors.values():
            wm.on_token_decoded(token_text)

    def fork_session(
        self,
        wave_monitors: Optional[Dict[int, DynamicWaveMonitor]] = None,
    ) -> CartridgeBankSession:
        """Create a zero-copy per-trajectory session for lockstep batched execution."""
        if self._dirty:
            self._rebuild_packed()
        for dgb in self.dual_gate_banks:
            if dgb._dirty:
                dgb._rebuild_packed()
        return CartridgeBankSession(self, wave_monitors=wave_monitors)

    def mount_fact(self, card: FactCartridge) -> float:
        """Mount a single FactCartridge (lazy-packed into fused per-layer GEMM tensors on next forward)."""
        t0 = time.perf_counter()
        card.to(self.device)
        self.facts[card.card_id] = card
        self._dirty = True
        return (time.perf_counter() - t0) * 1e6

    def mount_facts_bulk(self, cards: Sequence[FactCartridge]) -> float:
        t0 = time.perf_counter()
        for c in cards:
            c.to(self.device)
            self.facts[c.card_id] = c
        self._dirty = True
        self._rebuild_packed()
        return (time.perf_counter() - t0) * 1e6

    def mount_corridor(self, cap: DarkCorridorCapsule) -> float:
        t0 = time.perf_counter()
        cap.to(self.device)
        self.corridors[cap.card_id] = cap
        return (time.perf_counter() - t0) * 1e6

    def mount_persona(self, card: PersonaCartridge) -> float:
        t0 = time.perf_counter()
        card.to(self.device)
        self.personas[card.card_id] = card
        return (time.perf_counter() - t0) * 1e6

    def mount_nonlinear_capsule(self, cap: NonlinearBehaviorCapsule, dtype: Optional[torch.dtype] = None) -> float:
        """Mount a v2.0 `NonlinearBehaviorCapsule` (mid-layer SiLU + optional MultiBranchNeuralGate)."""
        t0 = time.perf_counter()
        cap.to_device(self.device, dtype=dtype)
        cap.eval()
        self.nonlinear_capsules[cap.card_id] = cap
        return (time.perf_counter() - t0) * 1e6

    def unplug(self, card_id: str) -> float:
        """Hot-unplug a cartridge and repack remaining active cards (`O(N_cards)` repack); returns host latency in us."""
        t0 = time.perf_counter()
        removed = False
        if card_id in self.facts:
            del self.facts[card_id]
            self._dirty = True
            removed = True
        if card_id in self.corridors:
            del self.corridors[card_id]
            removed = True
        if card_id in self.personas:
            del self.personas[card_id]
            removed = True
        if card_id in self.nonlinear_capsules:
            del self.nonlinear_capsules[card_id]
            self._default_nl_states.pop(card_id, None)
            removed = True
        for dgb in self.dual_gate_banks:
            if dgb.remove_card(card_id):
                removed = True
        if removed and self._dirty:
            self._rebuild_packed()
        return (time.perf_counter() - t0) * 1e6

    def clear_all(self) -> float:
        """Instant host-side unplug of all mounted cartridges (registry clear, no GPU sync); returns latency in us."""
        t0 = time.perf_counter()
        self.facts.clear()
        self.corridors.clear()
        self.personas.clear()
        self.nonlinear_capsules.clear()
        self.dual_gate_banks.clear()
        self._packed_facts.clear()
        self._default_dgb_states.clear()
        self._default_nl_states.clear()
        self._default_wave_monitors.clear()
        self._dirty = False
        self.last_hits.clear()
        return (time.perf_counter() - t0) * 1e6

    def reset_telemetry(self) -> None:
        self.last_hits.clear()
        self.last_layer_us = 0.0
        self._default_dgb_states.clear()
        self._default_nl_states.clear()
        for wm in self._default_wave_monitors.values():
            wm.reset()
        for cap in self.corridors.values():
            cap.last_gate_max.clear()

    def is_empty(self) -> bool:
        has_dgb = any(bool(dgb.cards) for dgb in self.dual_gate_banks)
        return not (self.facts or self.corridors or self.personas or self.nonlinear_capsules or has_dgb)

    def _rebuild_packed(self) -> None:
        self._packed_facts.clear()
        if not self.facts:
            self._dirty = False
            return
        by_layer_group: Dict[int, Dict[Tuple[str, bool], List[FactCartridge]]] = {}
        for c in self.facts.values():
            gkey = (str(c.gate_mode), bool(c.normalize_key))
            for l in c.layers:
                by_layer_group.setdefault(int(l), {}).setdefault(gkey, []).append(c)

        for l, groups in by_layer_group.items():
            packed_list: List[Dict[str, Any]] = []
            for (mode, norm_k), clist in groups.items():
                ids = [c.card_id for c in clist]
                W = torch.stack([c.w_by_layer[l].float() for c in clist], dim=0)  # [N, D]
                B_bias = torch.tensor(
                    [float(c.b_by_layer.get(l, 0.0)) if c.b_by_layer is not None else 0.0 for c in clist],
                    device=self.device, dtype=torch.float32,
                )  # [N]
                V = torch.stack([c.v_by_layer[l].float().reshape(-1) for c in clist], dim=0)  # [N, S*D]
                taus = torch.tensor([c.tau for c in clist], device=self.device, dtype=torch.float32)
                gammas = torch.tensor([c.gamma for c in clist], device=self.device, dtype=torch.float32)
                max_gains = torch.tensor([c.max_gain for c in clist], device=self.device, dtype=torch.float32)
                if mode == "silu_cancel":
                    s_neg = F.silu(-taus)
                    c_vals = F.silu(gammas - taus) - s_neg
                else:
                    s_neg = None
                    c_vals = (gammas - taus).clamp_min(1e-6)
                packed_list.append({
                    "ids": ids,
                    "W_T": W.T.contiguous(),  # [D, N]
                    "B_bias": B_bias,         # [N]
                    "V": V.contiguous(),      # [N, S*D]
                    "taus": taus,
                    "max_gains": max_gains,
                    "mode": mode,
                    "normalize_key": norm_k,
                    "s_neg": s_neg,
                    "c_vals": c_vals,
                })
            self._packed_facts[l] = packed_list
        self._dirty = False

    def _expected_d_model(self) -> Optional[int]:
        for c in self.facts.values():
            return int(c.d_model)
        for c in self.corridors.values():
            return int(c.d_model)
        for c in self.personas.values():
            return int(c.d_model)
        for c in self.nonlinear_capsules.values():
            return int(c.d_model)
        for dgb in self.dual_gate_banks:
            dm = dgb.expected_d_model()
            if dm is not None:
                return dm
        return None

    @torch.no_grad()
    def apply_inplace(self, li: int, h: torch.Tensor) -> None:
        """Apply all active cartridges at layer `li` IN-PLACE on `h`.

        Accepts `h` of shape `[B, T, S, D]` (4-stream) OR `[B, T, D]` (1-stream) OR `[B, T, S*D]` (flattened 4-stream).
        """
        self._apply_inplace_impl(
            li=li,
            h=h,
            dgb_states=self._default_dgb_states,
            nl_states=self._default_nl_states,
            wave_monitors=self._default_wave_monitors,
            last_hits=self.last_hits,
            session=None,
        )

    @torch.no_grad()
    def _apply_inplace_impl(
        self,
        li: int,
        h: torch.Tensor,
        dgb_states: Dict[int, Dict[str, Any]],
        nl_states: Dict[str, Dict[str, Any]],
        wave_monitors: Dict[int, DynamicWaveMonitor],
        last_hits: Dict[str, float],
        session: Optional[CartridgeBankSession],
    ) -> None:
        if self.is_empty():
            return
        if self._dirty:
            self._rebuild_packed()

        t0 = time.perf_counter()
        orig_shape = h.shape
        orig_dtype = h.dtype
        exp_d = self._expected_d_model()

        # Normalize view to [B, T, S, D] safely (avoid mis-splitting 1-stream tensors if hc_mult mismatch)
        if h.ndim == 4:
            B, T, S, D = h.shape
            h4 = h
        elif h.ndim == 3 and self.hc_mult > 1 and (
            (exp_d is not None and h.shape[-1] == self.hc_mult * exp_d)
            or (exp_d is None and h.shape[-1] % self.hc_mult == 0)
        ):
            B, T, SD = h.shape
            S = self.hc_mult
            D = SD // S
            h4 = h.reshape(B, T, S, D)
        elif h.ndim == 3:
            B, T, D = h.shape
            S = 1
            h4 = h.unsqueeze(2)
        else:
            raise ValueError(f"Unsupported hidden state shape: {h.shape}")

        delta_tot: Optional[torch.Tensor] = None
        li_int = int(li)

        # --- 0. v2.0 DualClusterGateBanks (G_ent ∩ G_rel + Compact INT8 Single-Stream + DynamicWaveMonitor) ---
        if self.dual_gate_banks:
            u_obs_norm: Optional[torch.Tensor] = None
            for bi, dgb in enumerate(self.dual_gate_banks):
                if not dgb.cards:
                    continue
                if dgb._dirty:
                    dgb._rebuild_packed()
                dgb_key = id(dgb)
                st = dgb_states.setdefault(
                    dgb_key,
                    {"obs_buf": {}, "active_hits": [{} for _ in range(B)], "decode_step": 0, "prefill_done": False},
                )
                wm = wave_monitors.get(dgb_key, wave_monitors.get(bi))

                # Step A: Observe hidden state at dgb.obs_layers
                if li_int in dgb.obs_layers:
                    if u_obs_norm is None:
                        u_obs_norm = F.normalize(h4.float().mean(dim=2), dim=-1, eps=1e-6)  # [B, T, D]
                    is_prefill = (T > 1) or (not st.get("prefill_done", False))
                    if li_int == dgb.min_obs_layer and is_prefill:
                        st["obs_buf"].clear()
                        st["decode_step"] = 0
                    st["obs_buf"][li_int] = u_obs_norm

                    if li_int == dgb.max_obs_layer:
                        if len(dgb.obs_layers) == 1:
                            v_obs_b = st["obs_buf"][li_int]
                        else:
                            v_obs_b = F.normalize(
                                torch.cat([st["obs_buf"][ol] for ol in dgb.obs_layers], dim=-1),
                                dim=-1, eps=1e-6,
                            )
                        if is_prefill:
                            hits_b: List[Dict[str, Dict[str, Any]]] = []
                            for b_i in range(B):
                                hb, _ = dgb.route(v_obs_b[b_i])
                                if b_i == 0 and wm is not None:
                                    hb = wm.on_prefill(v_obs_b[0], hb)
                                hits_b.append(hb)
                            st["active_hits"] = hits_b
                            st["prefill_done"] = True
                        else:
                            st["decode_step"] = int(st.get("decode_step", 0)) + 1
                            prev_hits = st.get("active_hits", [{} for _ in range(B)])
                            if len(prev_hits) < B:
                                prev_hits = list(prev_hits) + [{} for _ in range(B - len(prev_hits))]
                            if dgb.decode_decay:
                                idx_d = st["decode_step"] - 1
                                sc_d = dgb.decode_decay[idx_d] if idx_d < len(dgb.decode_decay) else 0.0
                                if sc_d <= 0.0:
                                    decayed = [{} for _ in range(B)]
                                else:
                                    decayed = [
                                        {
                                            cid: {
                                                **info,
                                                "gate": float(info.get("base_gate", info["gate"])) * sc_d,
                                                "base_gate": float(info.get("base_gate", info["gate"])),
                                            }
                                            for cid, info in hb.items()
                                        }
                                        for hb in prev_hits[:B]
                                    ]
                            else:
                                decayed = [{} for _ in range(B)]
                            if wm is not None:
                                decayed[0] = wm.on_decode_step(v_obs_b[0], dgb)
                            st["active_hits"] = decayed

                # Step B: Inject compact delta at dgb.inject_layer_set (strictly NO-OP if active_hits is empty!)
                if li_int in dgb.inject_layer_set:
                    d_dgb = dgb.compute_layer_delta(li_int, (B, T, S, D), st["active_hits"], last_hits)
                    if d_dgb is not None:
                        delta_tot = d_dgb if delta_tot is None else (delta_tot + d_dgb)

        # --- 1. Fused FactCartridges (v1.0 backward compatibility) ---
        pk_groups = self._packed_facts.get(li_int)
        if pk_groups:
            u_raw = h4.float().mean(dim=2)  # [B, T, D]
            u_norm = None
            for pk in pk_groups:
                if pk["normalize_key"]:
                    if u_norm is None:
                        u_norm = F.normalize(u_raw, dim=-1, eps=1e-6)
                    u = u_norm
                else:
                    u = u_raw
                z = torch.matmul(u, pk["W_T"]) + pk["B_bias"]  # [B, T, N]
                if pk["mode"] == "hard_deadzone":
                    g = torch.clamp(F.relu(z - pk["taus"]) / pk["c_vals"], min=0.0)
                    g = torch.minimum(g, pk["max_gains"])
                    gmax = float(g.max().item())
                    if gmax > 0.0:
                        d_fact = torch.matmul(g, pk["V"]).view(B, T, S, D)
                        delta_tot = d_fact if delta_tot is None else (delta_tot + d_fact)
                        per_c = g.amax(dim=(0, 1))
                        nz = torch.nonzero(per_c > 0.0, as_tuple=False).reshape(-1).tolist()
                        for idx in nz:
                            cid = pk["ids"][idx]
                            val = float(per_c[idx].item())
                            if val > last_hits.get(cid, 0.0):
                                last_hits[cid] = val
                else:
                    g = (F.silu(z - pk["taus"]) - pk["s_neg"]) / pk["c_vals"]
                    if float(g.abs().max().item()) > 0.0:
                        d_fact = torch.matmul(g, pk["V"]).view(B, T, S, D)
                        delta_tot = d_fact if delta_tot is None else (delta_tot + d_fact)
                        per_c = g.abs().amax(dim=(0, 1))
                        nz = torch.nonzero(per_c > 0.05, as_tuple=False).reshape(-1).tolist()
                        for idx in nz:
                            cid = pk["ids"][idx]
                            val = float(per_c[idx].item())
                            if val > last_hits.get(cid, 0.0):
                                last_hits[cid] = val

        # --- 2. DarkCorridorCapsules (v1.0 backward compatibility) ---
        for cap in self.corridors.values():
            d_cap = cap.compute_delta(li_int, h4)
            if d_cap is not None:
                delta_tot = d_cap if delta_tot is None else (delta_tot + d_cap)
                gmax = cap.last_gate_max.get(li_int, 0.0)
                if gmax > last_hits.get(cap.card_id, 0.0):
                    last_hits[cap.card_id] = gmax

        # --- 3. PersonaCartridges (promptless steering) ---
        for pcard in self.personas.values():
            vec = pcard.vec_by_layer.get(li_int)
            if vec is None:
                continue
            vf = vec.float() * pcard.alpha
            if pcard.streams is not None and len(pcard.streams) < S:
                dv = torch.zeros((1, 1, S, D), device=h.device, dtype=torch.float32)
                if vf.ndim == 2 and vf.shape[0] == len(pcard.streams):
                    for si_idx, s_idx in enumerate(pcard.streams):
                        dv[0, 0, int(s_idx), :] = vf[si_idx]
                elif vf.ndim == 2 and vf.shape[0] == S:
                    for s_idx in pcard.streams:
                        dv[0, 0, int(s_idx), :] = vf[int(s_idx)]
                else:
                    for s_idx in pcard.streams:
                        dv[0, 0, int(s_idx), :] = vf.reshape(-1)[:D]
            else:
                dv = vf.reshape(1, 1, S, D)
            if pcard.all_tokens or T == 1:
                delta_tot = dv.expand(B, T, S, D).clone() if delta_tot is None else (delta_tot + dv)
            else:
                if delta_tot is None:
                    delta_tot = torch.zeros((B, T, S, D), device=h.device, dtype=torch.float32)
                delta_tot[:, -1:, :, :] = delta_tot[:, -1:, :, :] + dv
            last_hits[pcard.card_id] = pcard.alpha

        # --- 4. v2.0 NonlinearBehaviorCapsules (Mid-layer SiLU + optional MultiBranchNeuralGate) ---
        if self.nonlinear_capsules:
            u_nl_norm: Optional[torch.Tensor] = None
            for cid, ncap in self.nonlinear_capsules.items():
                g = ncap.gate
                if g is not None:
                    nst = nl_states.setdefault(
                        cid,
                        {"obs_buf": {}, "active_b": [False] * B, "scores_b": [0.0] * B, "prefill_done": False},
                    )
                    is_nl_prefill = (T > 1) or (not nst.get("prefill_done", False))
                    if li_int in g.obs_layers and is_nl_prefill:
                        if u_nl_norm is None:
                            u_nl_norm = F.normalize(h4.float().mean(dim=2), dim=-1, eps=1e-6)
                        if li_int == g.min_obs_layer:
                            nst["obs_buf"].clear()
                        nst["obs_buf"][li_int] = u_nl_norm
                        if li_int == g.max_obs_layer:
                            if len(g.obs_layers) == 1:
                                v_obs_b = nst["obs_buf"][li_int]
                            else:
                                v_obs_b = F.normalize(
                                    torch.cat([nst["obs_buf"][ol] for ol in g.obs_layers], dim=-1),
                                    dim=-1, eps=1e-6,
                                )
                            act_list: List[bool] = []
                            sc_list: List[float] = []
                            for b_i in range(B):
                                hit_id, sc, _br = g.route(v_obs_b[b_i])
                                act_list.append(hit_id is not None)
                                sc_list.append(float(sc))
                            nst["active_b"] = act_list
                            nst["scores_b"] = sc_list
                            nst["prefill_done"] = True
                    if li_int in ncap.layer_set:
                        raw_act = list(nst.get("active_b", [False] * B))
                        if len(raw_act) < B:
                            raw_act.extend([False] * (B - len(raw_act)))
                        act_b = raw_act[:B]
                        if not any(act_b):
                            continue  # STRICT NO-OP -> bit-exact KL=0.000000!
                        d_nl = ncap.compute_delta(li_int, h4).float()
                        if all(act_b):
                            delta_tot = d_nl if delta_tot is None else (delta_tot + d_nl)
                        else:
                            mask_b = torch.tensor(act_b, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                            d_nl = d_nl * mask_b
                            delta_tot = d_nl if delta_tot is None else (delta_tot + d_nl)
                        raw_sc = list(nst.get("scores_b", [1.0] * B))[:B]
                        top_sc = max((s for a, s in zip(act_b, raw_sc) if a), default=1.0)
                        if top_sc > last_hits.get(cid, 0.0):
                            last_hits[cid] = top_sc
                else:
                    if li_int in ncap.layer_set:
                        d_nl = ncap.compute_delta(li_int, h4).float()
                        delta_tot = d_nl if delta_tot is None else (delta_tot + d_nl)
                        last_hits[cid] = float(ncap.apply_scale)

        if delta_tot is not None:
            if h.ndim == 4:
                h.copy_((h.float() + delta_tot).to(orig_dtype))
            elif h.ndim == 3 and S > 1:
                h.copy_((h.float() + delta_tot.reshape(orig_shape)).to(orig_dtype))
            else:
                h.copy_((h.float() + delta_tot.squeeze(2)).to(orig_dtype))

        elapsed_us = (time.perf_counter() - t0) * 1e6
        if session is not None:
            session.last_layer_us += elapsed_us
        else:
            self.last_layer_us += elapsed_us
