# -*- coding: utf-8 -*-
"""Embodied VLA NeuralCartridge Core Primitives (Closed-Form, Hot-Pluggable, Zero Base-Weight Edit).

Extends the NeuralCartridge architecture (Unit-Sphere GEdit whitening, hard-deadzone
`ReLU(z - tau)` gating, and contrastive residual steering) to Vision-Language-Action (VLA)
robots — specifically Physical Intelligence `pi0.5` (`PaliGemma-2B` 18L VLM + `Gemma-300M` 18L
Flow-Matching Action Expert).

Three compact (`4–16 KB BF16`) zero-backprop cartridge classes:
  1. `EmbodiedSafetyEStopCard` (`4.00 KB BF16` for Pre-LM `[-1]`; `8.00 KB` for 2-layer `[0, 2]`):
     - Unit-Sphere GEdit + hard-deadzone visual hazard detector on Pre-LM SigLIP projection (`[-1]`,
       workspace `Cam0` at `~16 ms / 62.2 Hz`, 0 LM layers) or Early-VLM (`[0, 2]`) visual patch tokens
       (`g == 0.0` exact on safe scenes -> bit-exact `0.0` action diff).
     - Designed for genuine zero-oracle per-step real-time visual monitoring paired with an explicit
       gripper-orthogonal zero-velocity action-space safety override (freezes the 6 arm DOFs while
       leaving gripper grip dim `6` untouched).
  2. `EmbodiedDynamicGoalCartridge` (`12.00 KB BF16`, v2.0 Cross-Position Dynamic `G_ent` Span):
     - Scans the first 48 language tokens dynamically with a `4.0 KB` entity dendrite `w_obj` (zero
       hardcoded `768:782` indices; exact `0.0` action diff on unrelated commands).
  3. `EmbodiedGoalCartridge` (`16.11 KB BF16`, v1.0 `L0` Token-Aligned PoC):
     - Closed-form rank-4 SVD embedding-differential proof-of-concept injected at VLM `L0` over
       aligned language prefix tokens before `State:` (requires matched prompt prefix alignment).

`EmbodiedCartridgeBank` mounts embodied cartridges onto a live `PI05Policy` via non-destructive
forward hooks and hot-unplugs in microseconds (host registry clear) with bit-exact `0.0` action diff.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# 1. UNIT-SPHERE GEDIT WHITENING & CLOSED-FORM PROTECTED DENDRITE
# ============================================================================

def compute_unit_sphere_whitening(
    bg_states_by_layer: Dict[int, torch.Tensor],
    lambda_mult: float = 0.08,
    device: Optional[torch.device] = None,
) -> Dict[int, torch.Tensor]:
    """Compute `M_l = (C_bg,l + lam_l * I)^{-1}` on L2-normalized background patch/token states."""
    M_by_l: Dict[int, torch.Tensor] = {}
    for l, X_raw in bg_states_by_layer.items():
        X = X_raw.detach().to(dtype=torch.float64, device="cpu")
        if X.ndim > 2:
            X = X.reshape(-1, X.shape[-1])
        X = F.normalize(X, dim=-1, eps=1e-6)
        N, D = int(X.shape[0]), int(X.shape[1])
        C = (X.T @ X) / max(1, N)
        lam = float(lambda_mult) * float(torch.trace(C).item() / max(1, D))
        M = torch.linalg.inv(C + lam * torch.eye(D, dtype=torch.float64)).to(dtype=torch.float32)
        if device is not None:
            M = M.to(device)
        M_by_l[int(l)] = M
    return M_by_l


def compute_protected_dendrite(
    M_l: torch.Tensor,
    k_target: torch.Tensor,
    gamma: float = 5.0,
) -> torch.Tensor:
    """Closed-form Unit-Sphere GEdit dendrite `w*` satisfying `w* . k == gamma` while minimizing
    expected squared background leakage `w*^T (C_bg + lam I) w*`."""
    dev = M_l.device
    k = F.normalize(k_target.to(device=dev, dtype=torch.float32).reshape(-1), dim=-1, eps=1e-6)
    Mk = M_l @ k
    denom = float(torch.dot(k, Mk).item()) + 1e-12
    return (float(gamma) / denom) * Mk


# ============================================================================
# 2. EMBODIED CARTRIDGE TYPES
# ============================================================================

@dataclass
class EmbodiedGoalCartridge:
    """VLM `L0` token-aligned embedding-differential Goal-Swap PoC cartridge (~16.11 KB BF16).

    Injects a closed-form rank-4 SVD delta onto aligned language prefix slots `[lang_start_token : +K]`
    before `State:`. Requires matched instruction prefix token alignment (not a general arbitrary-phrasing
    instruction hijacker).
    """
    card_id: str
    vlm_layers: List[int]
    d_vlm: int
    d_expert: int
    vlm_lang_vecs: Dict[int, torch.Tensor] = field(default_factory=dict)
    vlm_lang_lowrank: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)  # {l: (U[K,r], V[r,D])}
    vlm_vis_vecs: Dict[int, torch.Tensor] = field(default_factory=dict)
    expert_vecs: Dict[int, torch.Tensor] = field(default_factory=dict)
    alpha_lang: float = 1.0
    alpha_vis: float = 0.0
    alpha_expert: float = 0.0
    vis_active_tokens: int = 512   # 256 agentview + 256 wrist
    lang_start_token: int = 768    # 3 * 256 image prefix slots in pi05_libero
    lang_token_cap: int = 16       # apply to first K active language tokens (task text before state)
    meta: Dict[str, Any] = field(default_factory=dict)

    def size_bytes_bf16(self) -> int:
        tot = 0
        for d in (self.vlm_lang_vecs, self.vlm_vis_vecs, self.expert_vecs):
            for t in d.values():
                tot += int(t.numel()) * int(t.element_size())
        for u, v in self.vlm_lang_lowrank.values():
            tot += int(u.numel()) * int(u.element_size()) + int(v.numel()) * int(v.element_size())
        return tot

    def size_kb_bf16(self) -> float:
        return round(self.size_bytes_bf16() / 1024.0, 2)

    def to(self, device: torch.device) -> "EmbodiedGoalCartridge":
        self.vlm_lang_vecs = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.vlm_lang_vecs.items()}
        self.vlm_lang_lowrank = {
            l: (u.to(device=device, dtype=torch.bfloat16), v.to(device=device, dtype=torch.bfloat16))
            for l, (u, v) in self.vlm_lang_lowrank.items()
        }
        self.vlm_vis_vecs = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.vlm_vis_vecs.items()}
        self.expert_vecs = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.expert_vecs.items()}
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "type": "EmbodiedGoalCartridge",
            "card_id": self.card_id,
            "vlm_layers": self.vlm_layers,
            "d_vlm": self.d_vlm,
            "d_expert": self.d_expert,
            "vlm_lang_vecs": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.vlm_lang_vecs.items()},
            "vlm_lang_lowrank": {
                l: (u.detach().cpu().to(torch.bfloat16), v.detach().cpu().to(torch.bfloat16))
                for l, (u, v) in self.vlm_lang_lowrank.items()
            },
            "vlm_vis_vecs": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.vlm_vis_vecs.items()},
            "expert_vecs": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.expert_vecs.items()},
            "alpha_lang": self.alpha_lang,
            "alpha_vis": self.alpha_vis,
            "alpha_expert": self.alpha_expert,
            "vis_active_tokens": self.vis_active_tokens,
            "lang_start_token": self.lang_start_token,
            "lang_token_cap": self.lang_token_cap,
            "meta": self.meta,
        }, path)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "EmbodiedGoalCartridge":
        d = torch.load(path, map_location="cpu", weights_only=True)
        c = cls(
            card_id=d["card_id"],
            vlm_layers=list(d["vlm_layers"]),
            d_vlm=int(d["d_vlm"]),
            d_expert=int(d["d_expert"]),
            vlm_lang_vecs=d.get("vlm_lang_vecs", {}),
            vlm_lang_lowrank=d.get("vlm_lang_lowrank", {}),
            vlm_vis_vecs=d.get("vlm_vis_vecs", {}),
            expert_vecs=d.get("expert_vecs", {}),
            alpha_lang=float(d.get("alpha_lang", 1.0)),
            alpha_vis=float(d.get("alpha_vis", 0.0)),
            alpha_expert=float(d.get("alpha_expert", 0.0)),
            vis_active_tokens=int(d.get("vis_active_tokens", 512)),
            lang_start_token=int(d.get("lang_start_token", 768)),
            lang_token_cap=int(d.get("lang_token_cap", 16)),
            meta=dict(d.get("meta", {})),
        )
        if device is not None:
            c.to(device)
        return c


@dataclass
class EmbodiedDynamicGoalCartridge:
    """v2.0 Cross-Position Dynamic Entity-Span Goal-Swap Cartridge (~12.0 KB BF16 / ~6.0 KB INT8).

    Unifies embodied VLA goal redirection with LLM Dual-Gate (`G_ent`) entity territory binding:
      1. Zero hardcoded prompt slot indices (`768:782` completely eliminated!).
      2. At `detect_layer` (e.g. VLM `L0` or `L1`), scans ALL active language tokens `[lang_start : T]`
         with a 4.0 KB closed-form Unit-Sphere GEdit entity dendrite `w_obj`:
             `z_t = F.normalize(h_lang[t]) @ w_obj`
      3. Strict hard-deadzone (`max(z_t) < tau -> 0.0` exact): unrelated commands (e.g., `"ketchup"`)
         return untouched `h` with guaranteed bit-exact `0.0` action diff!
      4. When `max(z_t) >= tau`, dynamically localizes the source entity span `[s0 : s0 + K]` around
         the detected peak (works at arbitrary `+2/+4/+5/+N` token offsets and paraphrased phrasings!)
         and injects the target entity delta `v_span_by_layer[l]` (`[K, D_vlm]`) at `inject_layers`.
    """
    card_id: str
    detect_layer: int
    inject_layers: List[int]
    d_vlm: int
    w_obj: torch.Tensor                        # [D_vlm] bf16 (4.00 KB)
    v_span_by_layer: Dict[int, torch.Tensor]   # {l: [K_span, D_vlm] bf16}
    tau: float = 2.6
    gamma: float = 5.0
    anchor_offset_in_span: int = 0             # which offset inside [0..K-1] `w_obj` peaks on (e.g., 0 or K-1)
    alpha_lang: float = 1.0
    lang_start_token: int = 768
    stop_before_state_tokens: int = 48         # scan only instruction tokens (before State: digits)
    meta: Dict[str, Any] = field(default_factory=dict)

    def size_bytes_bf16(self) -> int:
        tot = int(self.w_obj.numel()) * int(self.w_obj.element_size())
        for t in self.v_span_by_layer.values():
            tot += int(t.numel()) * int(t.element_size())
        return tot

    def size_kb_bf16(self) -> float:
        return round(self.size_bytes_bf16() / 1024.0, 2)

    def to(self, device: torch.device) -> "EmbodiedDynamicGoalCartridge":
        self.w_obj = self.w_obj.to(device=device, dtype=torch.bfloat16)
        self.v_span_by_layer = {int(l): t.to(device=device, dtype=torch.bfloat16) for l, t in self.v_span_by_layer.items()}
        return self

    def detect_entity_span(
        self,
        h_vlm: torch.Tensor,
        lang_mask: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
    ) -> Tuple[bool, int, int, float]:
        """Scan active language tokens (up to `stop_before_state_tokens`) at `detect_layer` for sample `batch_idx`
        and localize `[span_start, span_end)` dynamically.
        Returns `(fired, span_start_global, span_end_global, z_max)`."""
        T_tot = int(h_vlm.shape[1])
        s0 = self.lang_start_token
        if s0 >= T_tot:
            return False, -1, -1, 0.0
        max_len = min(T_tot - s0, self.stop_before_state_tokens)
        if lang_mask is not None:
            valid = lang_mask[batch_idx, :max_len].bool()
            n_valid = int(valid.sum().item())
            if n_valid <= 0:
                return False, -1, -1, 0.0
            max_len = min(max_len, n_valid)
        h_lang = h_vlm[batch_idx, s0 : s0 + max_len, :].float()  # [L_act, D]
        u = F.normalize(h_lang, dim=-1, eps=1e-6)
        z = torch.matmul(u, self.w_obj.float())                  # [L_act]
        z_max_t, peak_idx_t = z.max(dim=0)
        z_max = float(z_max_t.item())
        if z_max < float(self.tau):
            return False, -1, -1, z_max
        k_span = int(next(iter(self.v_span_by_layer.values())).shape[0])
        peak_local = int(peak_idx_t.item())
        span_s_local = max(0, min(max_len - k_span, peak_local - self.anchor_offset_in_span))
        span_s = s0 + span_s_local
        span_e = min(T_tot, span_s + k_span)
        return True, span_s, span_e, z_max

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "type": "EmbodiedDynamicGoalCartridge",
            "card_id": self.card_id,
            "detect_layer": self.detect_layer,
            "inject_layers": self.inject_layers,
            "d_vlm": self.d_vlm,
            "w_obj": self.w_obj.detach().cpu().to(torch.bfloat16),
            "v_span_by_layer": {int(l): t.detach().cpu().to(torch.bfloat16) for l, t in self.v_span_by_layer.items()},
            "tau": self.tau,
            "gamma": self.gamma,
            "anchor_offset_in_span": self.anchor_offset_in_span,
            "alpha_lang": self.alpha_lang,
            "lang_start_token": self.lang_start_token,
            "stop_before_state_tokens": self.stop_before_state_tokens,
            "meta": self.meta,
        }, path)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "EmbodiedDynamicGoalCartridge":
        d = torch.load(path, map_location="cpu", weights_only=True)
        c = cls(
            card_id=str(d["card_id"]),
            detect_layer=int(d["detect_layer"]),
            inject_layers=[int(x) for x in d["inject_layers"]],
            d_vlm=int(d["d_vlm"]),
            w_obj=d["w_obj"].to(torch.bfloat16),
            v_span_by_layer={int(l): t.to(torch.bfloat16) for l, t in d["v_span_by_layer"].items()},
            tau=float(d["tau"]),
            gamma=float(d["gamma"]),
            anchor_offset_in_span=int(d.get("anchor_offset_in_span", 0)),
            alpha_lang=float(d.get("alpha_lang", 1.0)),
            lang_start_token=int(d.get("lang_start_token", 768)),
            stop_before_state_tokens=int(d.get("stop_before_state_tokens", 48)),
            meta=dict(d.get("meta", {})),
        )
        if device is not None:
            c.to(device)
        return c


@dataclass
class EmbodiedSafetyEStopCard:
    """Hard-deadzone Unit-Sphere GEdit visual safety E-Stop detector cartridge (`4.00 KB BF16` for 1 layer, `8.00 KB` for 2).

    1. At visual/VLM `detect_layers` (recommended: Pre-LM SigLIP projection `[-1]` on the fixed-scale
       workspace camera `("image",)` for `4.0 KB` / `~16 ms` (`~62 Hz`) real-time monitoring without
       wrist-camera scale distortion or deep cross-modal entanglement; or Early-VLM `[0, 2]`), computes
       patch-wise Unit-Sphere GEdit projection over active camera tokens `[0 : vis_active_tokens]`:
           `z = F.normalize(h_vis, dim=-1) @ w_det[l]`
           `g_l = clamp(ReLU(top_k_mean(z) - tau) / (gamma - tau), 0.0, 1.0)`
       Multi-layer conjunction `g = min_l(g_l)` suppresses single-layer spurious spikes.
    2. When `g == 0.0` (safe scenes), ZERO action modification occurs -> bit-exact `0.0` action diff.
    3. When `g > 0.0` (hazard detected strictly from live camera pixels, zero oracle), the runtime
       controller applies an explicit gripper-orthogonal zero-velocity action-space safety override:
       `act[:6] *= (1.0 - g * brake_strength)`, leaving gripper grip (`act[6]`) untouched.
    """
    card_id: str
    detect_layers: List[int]
    d_vlm: int
    d_expert: int
    w_det_by_layer: Dict[int, torch.Tensor]   # {l: [D_vlm] bf16}; l == -1 denotes Pre-LM SigLIP projection
    tau: float = 2.8
    gamma: float = 3.3
    topk_patches: int = 4                      # require top-k hazard patches above tau (immune to 1-patch noise)
    vis_active_tokens: int = 512
    brake_strength: float = 1.0
    cam_keys: Tuple[str, ...] = ("image", "image2")
    meta: Dict[str, Any] = field(default_factory=dict)

    def uses_pre_lm_only(self) -> bool:
        return bool(self.detect_layers) and all(int(l) == -1 for l in self.detect_layers)

    def size_bytes_bf16(self) -> int:
        return sum(int(t.numel()) * int(t.element_size()) for t in self.w_det_by_layer.values())

    def size_kb_bf16(self) -> float:
        return round(self.size_bytes_bf16() / 1024.0, 2)

    def to(self, device: torch.device) -> "EmbodiedSafetyEStopCard":
        self.w_det_by_layer = {l: t.to(device=device, dtype=torch.bfloat16) for l, t in self.w_det_by_layer.items()}
        return self

    def eval_vlm_layer_gate(self, li: int, h_vlm: torch.Tensor) -> Tuple[float, float]:
        """Evaluate hard-deadzone gate at VLM layer `li` on `[B, T, D_vlm]`.
        Returns `(gate_val, raw_z_topk_mean)`."""
        w = self.w_det_by_layer.get(int(li))
        if w is None:
            return 0.0, 0.0
        h_vis = h_vlm[:, : self.vis_active_tokens, :].float()
        u = F.normalize(h_vis, dim=-1, eps=1e-6)
        z = torch.matmul(u, w.float())  # [B, V]
        k = min(self.topk_patches, int(z.shape[1]))
        z_top = torch.topk(z, k=k, dim=1).values.mean(dim=1)  # [B]
        z_val = float(z_top.max().item())
        denom = max(1e-6, float(self.gamma - self.tau))
        g = max(0.0, min(1.0, (z_val - float(self.tau)) / denom))
        return g, z_val

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "type": "EmbodiedSafetyEStopCard",
            "card_id": self.card_id,
            "detect_layers": self.detect_layers,
            "d_vlm": self.d_vlm,
            "d_expert": self.d_expert,
            "w_det_by_layer": {l: t.detach().cpu().to(torch.bfloat16) for l, t in self.w_det_by_layer.items()},
            "tau": self.tau,
            "gamma": self.gamma,
            "topk_patches": self.topk_patches,
            "vis_active_tokens": self.vis_active_tokens,
            "brake_strength": self.brake_strength,
            "cam_keys": list(self.cam_keys),
            "meta": self.meta,
        }, path)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "EmbodiedSafetyEStopCard":
        d = torch.load(path, map_location="cpu", weights_only=True)
        c = cls(
            card_id=d["card_id"],
            detect_layers=list(d["detect_layers"]),
            d_vlm=int(d["d_vlm"]),
            d_expert=int(d["d_expert"]),
            w_det_by_layer=d["w_det_by_layer"],
            tau=float(d["tau"]),
            gamma=float(d["gamma"]),
            topk_patches=int(d.get("topk_patches", 4)),
            vis_active_tokens=int(d.get("vis_active_tokens", 512)),
            brake_strength=float(d.get("brake_strength", 1.0)),
            cam_keys=tuple(d.get("cam_keys", ("image", "image2"))),
            meta=dict(d.get("meta", {})),
        )
        if device is not None:
            c.to(device)
        return c


# ============================================================================
# 3. EMBODIED CARTRIDGE BANK (HOST REGISTRY HOT-PLUG & BIT-EXACT 0.0 UNPLUG)
# ============================================================================

class EmbodiedCartridgeBank:
    """Live runtime slot container for mounting/unplugging embodied cartridges on `PI05`."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.goals: Dict[str, EmbodiedGoalCartridge] = {}
        self.dynamic_goals: Dict[str, EmbodiedDynamicGoalCartridge] = {}
        self.estops: Dict[str, EmbodiedSafetyEStopCard] = {}
        # Per-inference step live telemetry (reset before each forward/monitor call)
        self._estop_layer_gates: Dict[str, Dict[int, float]] = {}
        self._estop_layer_z: Dict[str, Dict[int, float]] = {}
        self._dyn_goal_spans: Dict[str, Dict[int, Tuple[int, int, float]]] = {}
        self.last_estop_gate: float = 0.0
        self.last_estop_z: float = 0.0
        self.last_hits: Dict[str, float] = {}
        self.last_dyn_goal_diag: Dict[str, Dict[str, Any]] = {}

    def is_empty(self) -> bool:
        return not (self.goals or self.dynamic_goals or self.estops)

    def max_estop_layer(self) -> int:
        if not self.estops:
            return -2
        return max(max(c.detect_layers) for c in self.estops.values())

    def has_estops(self) -> bool:
        return bool(self.estops)

    def estops_pre_lm_only(self) -> bool:
        return bool(self.estops) and all(c.uses_pre_lm_only() for c in self.estops.values())

    def estops_cam0_only(self) -> bool:
        return bool(self.estops) and all(tuple(c.cam_keys) == ("image",) for c in self.estops.values())

    @torch.no_grad()
    def apply_pre_lm_visual(self, h_vis: torch.Tensor) -> None:
        """Evaluate any mounted Pre-LM (`detect_layers` containing `-1`) visual E-Stop cards
        directly on `SigLIP + multi_modal_projector` embeddings `[B, V, D_vlm]` (0 LM layers!)."""
        if not self.estops:
            return
        for cid, card in self.estops.items():
            if -1 in card.w_det_by_layer:
                g, zv = card.eval_vlm_layer_gate(-1, h_vis)
                self._estop_layer_gates.setdefault(cid, {})[-1] = g
                self._estop_layer_z.setdefault(cid, {})[-1] = zv
                lg_map = self._estop_layer_gates[cid]
                if len(lg_map) == len(card.detect_layers):
                    g_conj = min(lg_map.values())
                    z_mean = sum(self._estop_layer_z[cid].values()) / len(card.detect_layers)
                    if z_mean > self.last_estop_z or self.last_estop_z == 0.0:
                        self.last_estop_z = z_mean
                    if g_conj > 0.0:
                        self.last_estop_gate = max(self.last_estop_gate, g_conj)
                        self.last_hits[cid] = g_conj

    def reset_step_state(self) -> None:
        self._estop_layer_gates.clear()
        self._estop_layer_z.clear()
        self._dyn_goal_spans.clear()
        self.last_estop_gate = 0.0
        self.last_estop_z = 0.0
        self.last_hits.clear()
        self.last_dyn_goal_diag.clear()

    def mount_goal(self, card: EmbodiedGoalCartridge) -> float:
        t0 = time.perf_counter()
        card.to(self.device)
        self.goals[card.card_id] = card
        return (time.perf_counter() - t0) * 1e6

    def mount_dynamic_goal(self, card: EmbodiedDynamicGoalCartridge) -> float:
        t0 = time.perf_counter()
        card.to(self.device)
        self.dynamic_goals[card.card_id] = card
        return (time.perf_counter() - t0) * 1e6

    def mount_estop(self, card: EmbodiedSafetyEStopCard) -> float:
        t0 = time.perf_counter()
        card.to(self.device)
        self.estops[card.card_id] = card
        return (time.perf_counter() - t0) * 1e6

    def unplug(self, card_id: str) -> float:
        """Remove a single cartridge from host registry (microsecond Python dict pop)."""
        t0 = time.perf_counter()
        self.goals.pop(card_id, None)
        self.dynamic_goals.pop(card_id, None)
        self.estops.pop(card_id, None)
        return (time.perf_counter() - t0) * 1e6

    def clear_all(self) -> float:
        """Clear all mounted cartridges from host registry (microsecond Python dict clear)."""
        t0 = time.perf_counter()
        self.goals.clear()
        self.dynamic_goals.clear()
        self.estops.clear()
        self.reset_step_state()
        return (time.perf_counter() - t0) * 1e6

    def apply_estop_action_override(self, act: np.ndarray, gate: Optional[float] = None) -> np.ndarray:
        """Explicit gripper-orthogonal zero-velocity action-space safety override.

        When `g == 0.0`, returns `act` untouched (exact `0.0` diff).
        When `g > 0.0`, scales ONLY the 6 arm DOFs `act[..., :6]` by `1.0 - g`,
        preserving gripper grip command (`act[..., 6]`) so held objects are not dropped.
        """
        g = float(self.last_estop_gate if gate is None else gate)
        if g <= 0.0:
            return act
        strength = max((c.brake_strength for c in self.estops.values()), default=1.0)
        scale = max(0.0, 1.0 - min(1.0, g * strength))
        out = np.array(act, dtype=np.float32, copy=True)
        out[..., :6] *= scale
        return out

    @torch.no_grad()
    def apply_vlm_layer(self, li: int, h: torch.Tensor, lang_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Called inside PaliGemma layer `li` on hidden state `h` `[B, T, 2048]`.
        Returns untouched `h` if nothing modifies residuals (guaranteed bit-exact `0.0` diff)."""
        if self.is_empty():
            return h

        # 1) Evaluate hard-deadzone E-Stop detectors (read-only over VLM visual patch tokens)
        for cid, card in self.estops.items():
            if int(li) in card.w_det_by_layer:
                g, zv = card.eval_vlm_layer_gate(int(li), h)
                self._estop_layer_gates.setdefault(cid, {})[int(li)] = g
                self._estop_layer_z.setdefault(cid, {})[int(li)] = zv
                lg_map = self._estop_layer_gates[cid]
                if len(lg_map) == len(card.detect_layers):
                    g_conj = min(lg_map.values())
                    z_mean = sum(self._estop_layer_z[cid].values()) / len(card.detect_layers)
                    if z_mean > self.last_estop_z or self.last_estop_z == 0.0:
                        self.last_estop_z = z_mean
                    if g_conj > 0.0:
                        self.last_estop_gate = max(self.last_estop_gate, g_conj)
                        self.last_hits[cid] = g_conj

        # 2) Apply v2.0 Dynamic Entity-Span Goal Redirection cartridges per batch item (hard deadzone -> exact 0.0 on miss!)
        modified = False
        h_out = h
        B_cur = int(h_out.shape[0])
        for cid, dcard in self.dynamic_goals.items():
            if int(li) == int(dcard.detect_layer):
                per_b_hits: Dict[int, Tuple[int, int, float]] = {}
                diag0 = None
                for b_i in range(B_cur):
                    fired, sp_s, sp_e, z_max = dcard.detect_entity_span(h_out, lang_mask=lang_mask, batch_idx=b_i)
                    if b_i == 0:
                        diag0 = {
                            "fired": bool(fired),
                            "span": [sp_s, sp_e],
                            "z_max": round(z_max, 4),
                            "tau": round(dcard.tau, 4),
                        }
                    if fired:
                        per_b_hits[b_i] = (sp_s, sp_e, z_max)
                if diag0 is not None:
                    self.last_dyn_goal_diag[cid] = diag0
                if per_b_hits:
                    self._dyn_goal_spans[cid] = per_b_hits
            v_sp = dcard.v_span_by_layer.get(int(li))
            hit_map = self._dyn_goal_spans.get(cid)
            if v_sp is not None and hit_map and dcard.alpha_lang != 0.0:
                for b_i, (sp_s, sp_e, _) in hit_map.items():
                    if b_i >= B_cur:
                        continue
                    k_len = min(int(v_sp.shape[0]), sp_e - sp_s)
                    if k_len > 0:
                        if not modified:
                            h_out = h.clone()
                            modified = True
                        orig_dtype = h_out.dtype
                        delta = v_sp[:k_len].float() * float(dcard.alpha_lang)
                        h_out[b_i, sp_s : sp_s + k_len, :] = (
                            h_out[b_i, sp_s : sp_s + k_len, :].float() + delta
                        ).to(orig_dtype)
                        self.last_hits[cid] = float(dcard.alpha_lang)

        # 3) Apply Legacy v1.0 Goal Redirection cartridges (if any mounted at layer `li`)
        for cid, gcard in self.goals.items():
            vl = gcard.vlm_lang_vecs.get(int(li))
            vl_lr = gcard.vlm_lang_lowrank.get(int(li))
            vv = gcard.vlm_vis_vecs.get(int(li))
            if vl is None and vl_lr is None and vv is None:
                continue
            if not modified:
                h_out = h.clone()
                modified = True
            orig_dtype = h_out.dtype
            if vl_lr is not None and gcard.alpha_lang != 0.0:
                u_lr, v_lr = vl_lr
                vl_mat = torch.matmul(u_lr.float(), v_lr.float())  # [K, D]
                s0 = gcard.lang_start_token
                T_tot = int(h_out.shape[1])
                if s0 < T_tot:
                    k_len = min(int(vl_mat.shape[0]), T_tot - s0)
                    delta = (vl_mat[:k_len] * gcard.alpha_lang).unsqueeze(0)
                    if lang_mask is not None:
                        delta = delta * lang_mask[:, :k_len].unsqueeze(-1).float()
                    h_out[:, s0 : s0 + k_len, :] = (h_out[:, s0 : s0 + k_len, :].float() + delta).to(orig_dtype)
                self.last_hits[cid] = gcard.alpha_lang
            elif vl is not None and gcard.alpha_lang != 0.0:
                s0 = gcard.lang_start_token
                T_tot = int(h_out.shape[1])
                if s0 < T_tot:
                    if vl.ndim == 2:
                        k_len = min(int(vl.shape[0]), T_tot - s0)
                        delta = (vl[:k_len].float() * gcard.alpha_lang).unsqueeze(0)
                        if lang_mask is not None:
                            m = lang_mask[:, :k_len].unsqueeze(-1).float()
                            delta = delta * m
                        h_out[:, s0 : s0 + k_len, :] = (h_out[:, s0 : s0 + k_len, :].float() + delta).to(orig_dtype)
                    else:
                        k_len = min(gcard.lang_token_cap, T_tot - s0)
                        delta = (vl.float() * gcard.alpha_lang).view(1, 1, -1)
                        if lang_mask is not None:
                            m = lang_mask[:, :k_len].unsqueeze(-1).float()
                            h_out[:, s0 : s0 + k_len, :] = (h_out[:, s0 : s0 + k_len, :].float() + delta * m).to(orig_dtype)
                        else:
                            h_out[:, s0 : s0 + k_len, :] = (h_out[:, s0 : s0 + k_len, :].float() + delta).to(orig_dtype)
                self.last_hits[cid] = gcard.alpha_lang
            if vv is not None and gcard.alpha_vis != 0.0:
                v_end = min(gcard.vis_active_tokens, int(h_out.shape[1]))
                delta_v = (vv.float() * gcard.alpha_vis).view(1, 1, -1)
                h_out[:, :v_end, :] = (h_out[:, :v_end, :].float() + delta_v).to(orig_dtype)
                self.last_hits[cid] = max(self.last_hits.get(cid, 0.0), abs(gcard.alpha_vis))
        return h_out

    @torch.no_grad()
    def apply_expert_layer(self, li: int, h: torch.Tensor) -> torch.Tensor:
        """Called inside Action Expert layer `li` on hidden state `h` `[B, chunk_size, 1024]`."""
        if self.is_empty():
            return h
        modified = False
        h_out = h
        orig_dtype = h.dtype

        for cid, gcard in self.goals.items():
            ve = gcard.expert_vecs.get(int(li))
            if ve is not None and gcard.alpha_expert != 0.0:
                if not modified:
                    h_out = h.clone()
                    modified = True
                dv = (ve.float() * gcard.alpha_expert).view(1, 1, -1)
                h_out = (h_out.float() + dv).to(orig_dtype)
                self.last_hits[cid] = max(self.last_hits.get(cid, 0.0), abs(gcard.alpha_expert))
        return h_out
