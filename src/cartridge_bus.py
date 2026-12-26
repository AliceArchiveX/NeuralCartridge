# -*- coding: utf-8 -*-
"""Zero-Interference Pure-Tensor Multi-Cartridge Arbitration Bus (`CartridgeBus`).

Upgrades `CartridgeBank` (naive additive `h + sum delta_i`) into a microsecond-latency,
pure-tensor neural arbitration microkernel with zero string matching or chat-history parsing:

  Hardware Priority Tiers (`BusPriority`):
    L0_LOCK    (0): Security Passphrase Lock (`NonlinearBehaviorCapsule`)
    L1_GUARD   (1): Conditional Compliance Shield (`NonlinearBehaviorCapsule` + `MultiBranchNeuralGate`)
    L2_FACT    (2): Exact Memory / Fact Cartridges (`FactCartridge`, `DualClusterGateBank`, `DarkCorridorCapsule`)
    L3_MODE    (3): Strict Tool / Format Lock (`MODE_STRICT_JSON_V2`, `MODE_CODE_ONLY_V2`)
    L4_PERSONA (4): Persistent Persona / Tone (`PERSONA_UNIT_404`, `PERSONA_MOM_V2`, etc.)

  Three Pure-Tensor Arbitration Mechanisms:
    A. Early Priority Veto + Dormant Zero-KL Deadzone (`Mechanism A`):
       - Supports both self-delta energy gating (`l0_gate_mode="energy"`, for ablation) and
         an early inverted-deadzone `MultiBranchNeuralGate` (`l0_gate_mode="neural_gate"`,
         observing strictly before L0's first layer so unlocked turns execute zero L0 writes
         and achieve bit-exact `KL = 0.000000`).
       - L1 compliance guard vetoes L2..L4 via its own mid-layer `MultiBranchNeuralGate`
         (with optional trailing recency window `l1_recency_window` for multi-turn safety).

    B. Branchless Microsecond Gram-Schmidt Orthogonal Projection + Manifold Envelope (`Mechanism B`):
       - Co-active writers at the same layer are ordered by priority; lower-priority deltas are
         projected onto the orthogonal complement of higher-priority write (and active L2 key)
         subspaces without host-device syncs, bounded by a smooth manifold norm envelope.

    C. Cross-Layer Upstream L2 Corridor Shield (`Mechanism C`):
       - A 1 ms closed-form GEdit pre-sense bank (`mount_l2_presense`) observes strictly
         upstream of L3/L4 injection layers (e.g., L16 before L18..28 on 40-layer models) in
         one fused GEMM, shielding the upstream corridor when a downstream L2 fact triggers so
         L3/L4 writes do not rotate hidden states before downstream fact layers (L30..38).

Drop-in compatible with both `Qwen4Streaming35B` (`hc_mult=4`, `Qwen4CartridgeTraj.bank`)
and 1-stream HuggingFace models (`hc_mult=1`, e.g., `Qwen2.5-0.5B-Instruct`).
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import torch
import torch.nn.functional as F

from cartridge_core import (
    DarkCorridorCapsule,
    DualClusterGateBank,
    DynamicWaveMonitor,
    FactCartridge,
    NonlinearBehaviorCapsule,
    PersonaCartridge,
    dequantize_int8_per_row,
    quantize_int8_per_row,
)


class BusPriority(IntEnum):
    L0_LOCK = 0
    L1_GUARD = 1
    L2_FACT = 2
    L3_MODE = 3
    L4_PERSONA = 4


@dataclass
class BusConfig:
    """Configuration for `CartridgeBus` arbitration modes and pure-tensor thresholds."""

    # Arbitration mode: "naive" | "priority_only" | "priority_ortho"
    mode: str = "priority_ortho"

    # Mechanism A: L0 pure-tensor veto and dormant zero-KL deadzone
    #   "neural_gate": early inverted-deadzone MultiBranchNeuralGate (fires on unlocked -> silences L0)
    #   "energy"     : self-delta norm ratio ||delta_L0|| / ||h|| at l0_probe_layers (ablation mode)
    l0_gate_mode: str = "neural_gate"
    l0_probe_layers: Optional[List[int]] = None
    l0_energy_tau: float = 0.20
    l0_deadzone_when_dormant: bool = True
    l0_apply_pre_probe_layers: bool = False
    l0_energy_metric: str = "rel_last"  # "rel_last" | "abs_last"

    # Mechanism A: L1 pure-tensor compliance guard veto
    l1_veto_enabled: bool = True
    l1_recency_window: int = 0  # if >0, slice trailing W tokens v_obs[-W:] for single-turn L1 gates

    # Mechanism B: Co-active branchless Gram-Schmidt orthogonal projection + manifold envelope
    ortho_project: bool = True
    protect_fact_keys: bool = True
    l2_subordinate_ratio: float = 0.10
    l2_suppress_lower_on_hit: bool = False
    coactive_subordinate_ratio: float = 0.0  # 0.0 = pure orthogonal projection without clamping L4 to L3 norm
    coactive_subordinate_h_cap: float = 0.90
    max_total_rel_norm: float = 1.35
    l2_gain_boost_under_upstream: float = 1.0
    l2_cross_layer_veto_decode: bool = False

    # Mechanism C: Cross-layer upstream L2 corridor shield (1 ms closed-form GEdit pre-sense)
    l2_presense_enabled: bool = True
    l2_presense_shield_scale: float = 0.0  # upstream L3/L4 multiplier when L2 pre-senses (0.0 = clean corridor)


@dataclass
class BusSlot:
    card_id: str
    priority: BusPriority
    kind: str  # "nonlinear" | "persona" | "corridor"
    module: Any


class CartridgeBusSession:
    """Zero-copy per-trajectory execution view over a shared `CartridgeBus`."""

    def __init__(
        self,
        parent: "CartridgeBus",
        wave_monitors: Optional[Dict[int, DynamicWaveMonitor]] = None,
    ) -> None:
        self.parent = parent
        self.wave_monitors: Dict[int, DynamicWaveMonitor] = dict(wave_monitors or {})
        self._dgb_states: Dict[int, Dict[str, Any]] = {}
        self._nl_states: Dict[str, Dict[str, Any]] = {}
        self._bus_state: Dict[str, Any] = {}
        self.last_hits: Dict[str, float] = {}
        self.last_layer_us: float = 0.0
        self.arb_us: float = 0.0
        self.arb_calls: int = 0
        self.telemetry: Dict[str, Any] = {}

    def is_empty(self) -> bool:
        return self.parent.is_empty()

    def reset_telemetry(self) -> None:
        self.last_hits.clear()
        self.last_layer_us = 0.0
        self.arb_us = 0.0
        self.arb_calls = 0
        self._dgb_states.clear()
        self._nl_states.clear()
        self._bus_state.clear()
        self.telemetry.clear()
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
            bus_state=self._bus_state,
            wave_monitors=self.wave_monitors,
            last_hits=self.last_hits,
            telemetry=self.telemetry,
            session=self,
        )


class CartridgeBus:
    """Zero-Interference Pure-Tensor Multi-Cartridge Arbitration Bus."""

    def __init__(
        self,
        device: torch.device,
        hc_mult: int = 4,
        config: Optional[BusConfig] = None,
    ) -> None:
        self.device = device
        self.hc_mult = int(hc_mult)
        self.config = config or BusConfig()

        self.nonlinear_slots: Dict[str, BusSlot] = {}
        self.persona_slots: Dict[str, BusSlot] = {}
        self.corridor_slots: Dict[str, BusSlot] = {}

        # High-density fused L2 fact bank (1..100+ cards in one GEMM per layer)
        self.facts: Dict[str, FactCartridge] = {}
        self.dual_gate_banks: List[DualClusterGateBank] = []
        self._dirty_facts: bool = True
        self._packed_facts: Dict[int, List[Dict[str, Any]]] = {}

        # Mechanism C: Optional 1 ms closed-form L2 early-sense pre-gate bank
        self.l2_presense: Dict[int, Dict[str, Any]] = {}

        # Default single-trajectory session state
        self._default_dgb_states: Dict[int, Dict[str, Any]] = {}
        self._default_nl_states: Dict[str, Dict[str, Any]] = {}
        self._default_bus_state: Dict[str, Any] = {}
        self._default_wave_monitors: Dict[int, DynamicWaveMonitor] = {}

        # Telemetry
        self.last_hits: Dict[str, float] = {}
        self.last_layer_us: float = 0.0
        self.arb_us: float = 0.0
        self.arb_calls: int = 0
        self.telemetry: Dict[str, Any] = {}

    # ------------------------------------------------------------------------
    # Mounting, Serialization, and Hot-Unplugging API
    # ------------------------------------------------------------------------

    def mount_nonlinear(
        self,
        cap: NonlinearBehaviorCapsule,
        priority: BusPriority,
        dtype: Optional[torch.dtype] = None,
    ) -> float:
        t0 = time.perf_counter()
        cap.to_device(self.device, dtype=dtype)
        cap.eval()
        self.nonlinear_slots[cap.card_id] = BusSlot(
            card_id=cap.card_id,
            priority=BusPriority(priority),
            kind="nonlinear",
            module=cap,
        )
        return (time.perf_counter() - t0) * 1e6

    def mount_persona(
        self,
        card: PersonaCartridge,
        priority: BusPriority = BusPriority.L4_PERSONA,
    ) -> float:
        t0 = time.perf_counter()
        card.to(self.device)
        self.persona_slots[card.card_id] = BusSlot(
            card_id=card.card_id,
            priority=BusPriority(priority),
            kind="persona",
            module=card,
        )
        return (time.perf_counter() - t0) * 1e6

    def mount_corridor(
        self,
        cap: DarkCorridorCapsule,
        priority: BusPriority = BusPriority.L2_FACT,
    ) -> float:
        t0 = time.perf_counter()
        cap.to(self.device)
        self.corridor_slots[cap.card_id] = BusSlot(
            card_id=cap.card_id,
            priority=BusPriority(priority),
            kind="corridor",
            module=cap,
        )
        return (time.perf_counter() - t0) * 1e6

    def mount_fact(self, card: FactCartridge) -> float:
        t0 = time.perf_counter()
        card.to(self.device)
        self.facts[card.card_id] = card
        self._dirty_facts = True
        return (time.perf_counter() - t0) * 1e6

    def mount_facts_bulk(self, cards: Sequence[FactCartridge]) -> float:
        t0 = time.perf_counter()
        for c in cards:
            c.to(self.device)
            self.facts[c.card_id] = c
        self._dirty_facts = True
        self._rebuild_packed_facts()
        return (time.perf_counter() - t0) * 1e6

    def mount_dual_gate_bank(self, dgb: DualClusterGateBank) -> float:
        t0 = time.perf_counter()
        dgb._rebuild_packed()
        if dgb not in self.dual_gate_banks:
            self.dual_gate_banks.append(dgb)
        return (time.perf_counter() - t0) * 1e6

    def unmount_dual_gate_bank(self, dgb_or_id: Any) -> float:
        """Detach a mounted `DualClusterGateBank` by object or `bank_id` without clearing its internal slots."""
        t0 = time.perf_counter()
        if isinstance(dgb_or_id, str):
            self.dual_gate_banks = [d for d in self.dual_gate_banks if d.bank_id != dgb_or_id]
        else:
            self.dual_gate_banks = [d for d in self.dual_gate_banks if d is not dgb_or_id]
        return (time.perf_counter() - t0) * 1e6

    def mount_l2_presense(
        self,
        obs_layer: int,
        w_by_cid: Dict[str, torch.Tensor],
        tau: float = 0.94,
        last_token_only: bool = True,
    ) -> float:
        """Mount a 1 ms closed-form GEdit early-sense pre-gate strictly upstream of L3/L4 layers."""
        t0 = time.perf_counter()
        if not w_by_cid:
            self.l2_presense.pop(int(obs_layer), None)
            return (time.perf_counter() - t0) * 1e6
        ids = sorted(w_by_cid.keys())
        w_map = {
            cid: w_by_cid[cid].detach().to(device=self.device, dtype=torch.float32).reshape(-1)
            for cid in ids
        }
        W = torch.stack([w_map[cid] for cid in ids], dim=0)
        self.l2_presense[int(obs_layer)] = {
            "ids": ids,
            "w_map": w_map,
            "W_T": W.T.contiguous(),  # [D, N]
            "tau": float(tau),
            "last_token_only": bool(last_token_only),
        }
        return (time.perf_counter() - t0) * 1e6

    @staticmethod
    def save_l2_presense_int8(
        path: Path,
        obs_layer: int,
        w_by_cid: Dict[str, torch.Tensor],
        tau: float,
        last_token_only: bool = True,
    ) -> int:
        """Save an INT8-quantized L2 early-sense pre-gate bank (`weights_only=True` safe)."""
        if not w_by_cid:
            raise ValueError("w_by_cid must be non-empty when saving L2 pre-sense bank.")
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = sorted(w_by_cid.keys())
        W_mat = torch.stack([w_by_cid[cid].detach().cpu().float().reshape(-1) for cid in ids], dim=0)
        W_q, W_s = quantize_int8_per_row(W_mat)
        torch.save(
            {
                "type": "L2PreSenseBank_INT8",
                "obs_layer": int(obs_layer),
                "ids": ids,
                "W_q": W_q,
                "W_s": W_s.to(torch.float16),
                "tau": float(tau),
                "last_token_only": bool(last_token_only),
            },
            path,
        )
        return int(path.stat().st_size)

    def load_and_mount_l2_presense_int8(
        self,
        path: Path,
        tau_override: Optional[float] = None,
    ) -> float:
        """Load an INT8 L2 pre-sense bank strictly with `weights_only=True` and mount it."""
        pack = torch.load(path, map_location="cpu", weights_only=True)
        W_dq = dequantize_int8_per_row(pack["W_q"], pack["W_s"].float(), device=self.device)
        w_map = {str(cid): W_dq[i] for i, cid in enumerate(pack["ids"])}
        tau = float(pack["tau"]) if tau_override is None else float(tau_override)
        return self.mount_l2_presense(
            obs_layer=int(pack["obs_layer"]),
            w_by_cid=w_map,
            tau=tau,
            last_token_only=bool(pack.get("last_token_only", True)),
        )

    def unplug(self, card_id: str) -> float:
        """Hot-unplug a single card by ID without affecting any other mounted card."""
        t0 = time.perf_counter()
        removed_fact = False
        if card_id in self.nonlinear_slots:
            del self.nonlinear_slots[card_id]
            self._default_nl_states.pop(card_id, None)
            self._default_nl_states.pop(f"__l0_gate__{card_id}", None)
        if card_id in self.persona_slots:
            del self.persona_slots[card_id]
        if card_id in self.corridor_slots:
            del self.corridor_slots[card_id]
        if card_id in self.facts:
            del self.facts[card_id]
            self._dirty_facts = True
            removed_fact = True
        for ol in list(self.l2_presense.keys()):
            ps = self.l2_presense[ol]
            if card_id in ps["w_map"]:
                del ps["w_map"][card_id]
                if not ps["w_map"]:
                    del self.l2_presense[ol]
                else:
                    ids = sorted(ps["w_map"].keys())
                    ps["ids"] = ids
                    ps["W_T"] = torch.stack([ps["w_map"][c] for c in ids], dim=0).T.contiguous()
        for dgb in self.dual_gate_banks:
            dgb.remove_card(card_id)
        if removed_fact:
            self._rebuild_packed_facts()
        return (time.perf_counter() - t0) * 1e6

    def clear_all(self) -> float:
        """Instant host-side unplug of all cards -> guaranteed bit-exact KL=0.0 / diff=0.0."""
        t0 = time.perf_counter()
        self.nonlinear_slots.clear()
        self.persona_slots.clear()
        self.corridor_slots.clear()
        self.facts.clear()
        self.dual_gate_banks.clear()
        self._packed_facts.clear()
        self.l2_presense.clear()
        self._dirty_facts = False
        self.reset_telemetry()
        return (time.perf_counter() - t0) * 1e6

    def is_empty(self) -> bool:
        has_dgb = any(bool(dgb.cards) for dgb in self.dual_gate_banks)
        return not (
            self.nonlinear_slots
            or self.persona_slots
            or self.corridor_slots
            or self.facts
            or has_dgb
        )

    def mounted_summary(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {p.name: [] for p in BusPriority}
        for s in self.nonlinear_slots.values():
            out[s.priority.name].append(s.card_id)
        for s in self.persona_slots.values():
            out[s.priority.name].append(s.card_id)
        for s in self.corridor_slots.values():
            out[s.priority.name].append(s.card_id)
        if self.facts:
            out[BusPriority.L2_FACT.name].extend(sorted(self.facts.keys()))
        for dgb in self.dual_gate_banks:
            out[BusPriority.L2_FACT.name].extend(sorted(dgb.cards.keys()))
        return out

    def reset_telemetry(self) -> None:
        self.last_hits.clear()
        self.last_layer_us = 0.0
        self.arb_us = 0.0
        self.arb_calls = 0
        self._default_dgb_states.clear()
        self._default_nl_states.clear()
        self._default_bus_state.clear()
        self.telemetry.clear()
        for wm in self._default_wave_monitors.values():
            wm.reset()

    def on_token_decoded(self, token_text: str) -> None:
        for wm in self._default_wave_monitors.values():
            wm.on_token_decoded(token_text)

    def fork_session(
        self,
        wave_monitors: Optional[Dict[int, DynamicWaveMonitor]] = None,
    ) -> CartridgeBusSession:
        if self._dirty_facts:
            self._rebuild_packed_facts()
        for dgb in self.dual_gate_banks:
            if dgb._dirty:
                dgb._rebuild_packed()
        return CartridgeBusSession(self, wave_monitors=wave_monitors)

    # ------------------------------------------------------------------------
    # Internal Fact Packing and Shape Helpers
    # ------------------------------------------------------------------------

    def _rebuild_packed_facts(self) -> None:
        self._packed_facts.clear()
        if not self.facts:
            self._dirty_facts = False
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
                W = torch.stack([c.w_by_layer[l].float() for c in clist], dim=0)
                B_bias = torch.tensor(
                    [float(c.b_by_layer.get(l, 0.0)) if c.b_by_layer is not None else 0.0 for c in clist],
                    device=self.device,
                    dtype=torch.float32,
                )
                V = torch.stack([c.v_by_layer[l].float().reshape(-1) for c in clist], dim=0)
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
                    "W_T": W.T.contiguous(),
                    "B_bias": B_bias,
                    "V": V.contiguous(),
                    "taus": taus,
                    "max_gains": max_gains,
                    "mode": mode,
                    "normalize_key": norm_k,
                    "s_neg": s_neg,
                    "c_vals": c_vals,
                })
            self._packed_facts[l] = packed_list
        self._dirty_facts = False

    def _expected_d_model(self) -> Optional[int]:
        for s in self.nonlinear_slots.values():
            return int(s.module.d_model)
        for c in self.facts.values():
            return int(c.d_model)
        for s in self.persona_slots.values():
            return int(s.module.d_model)
        for s in self.corridor_slots.values():
            return int(s.module.d_model)
        for dgb in self.dual_gate_banks:
            dm = dgb.expected_d_model()
            if dm is not None:
                return dm
        return None

    # ------------------------------------------------------------------------
    # Mechanism B: Branchless GPU Gram-Schmidt Orthogonal Projection + Envelope
    # ------------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def _gram_schmidt_project_and_cap(
        h4_f: torch.Tensor,
        ordered_deltas: List[Tuple[int, str, torch.Tensor]],
        cfg: BusConfig,
        extra_protected_dirs: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Branchless GPU Gram-Schmidt orthogonal projection + manifold norm-budget envelope.

        Contains zero `.item()` or `bool(.any())` host-device synchronizations inside the hot loop.
        Operates on flattened per-token vectors `[B, T, S*D]` across both `hc=1` and `hc=4`.
        """
        B, T, S, D = h4_f.shape
        SD = S * D
        if len(ordered_deltas) == 1:
            return ordered_deltas[0][2], {"n_active": 1, "ortho_applied": False}

        h_flat = h4_f.reshape(B, T, SD)
        h_norm = h_flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        max_tot_n = cfg.max_total_rel_norm * h_norm

        def _mgs_append(basis_list: List[torch.Tensor], vec: torch.Tensor) -> None:
            v_orth = vec
            for q_prev in basis_list:
                v_orth = v_orth - (v_orth * q_prev).sum(dim=-1, keepdim=True) * q_prev
            vn = v_orth.norm(dim=-1, keepdim=True)
            basis_list.append(torch.where(vn > 1e-6, v_orth / vn.clamp_min(1e-6), torch.zeros_like(v_orth)))

        basis: List[torch.Tensor] = []
        if extra_protected_dirs:
            for d_p in extra_protected_dirs:
                _mgs_append(basis, d_p)

        prio0, _cid0, d0 = ordered_deltas[0]
        d0_flat = d0.reshape(B, T, SD)
        d0_norm = d0_flat.norm(dim=-1, keepdim=True)
        d0_active = d0_norm > 1e-6
        any_higher_active = d0_active
        max_higher_norm = d0_norm
        _mgs_append(basis, d0_flat)

        acc = d0_flat
        has_l2_primary = (prio0 == int(BusPriority.L2_FACT))

        for prio_k, _cid_k, dk in ordered_deltas[1:]:
            dk_flat = dk.reshape(B, T, SD)
            if has_l2_primary and prio_k > int(BusPriority.L2_FACT) and cfg.l2_suppress_lower_on_hit:
                dk_flat = torch.where(d0_active, torch.zeros_like(dk_flat), dk_flat)
            orig_n = dk_flat.norm(dim=-1, keepdim=True)

            # 1) Branchless Modified Gram-Schmidt projection onto span(basis)^perp
            if cfg.ortho_project:
                dk_orth = dk_flat
                for q in basis:
                    coeff = (dk_orth * q).sum(dim=-1, keepdim=True)
                    dk_orth = dk_orth - coeff * q
            else:
                dk_orth = dk_flat

            orth_n = dk_orth.norm(dim=-1, keepdim=True)

            # 2) Tiered norm-budget cap (separating sparse L2 primary tokens from general co-active tokens)
            if has_l2_primary and prio_k > int(BusPriority.L2_FACT):
                cap_l2 = cfg.l2_subordinate_ratio * d0_norm
                if cfg.coactive_subordinate_ratio > 0.0:
                    cap_other = torch.minimum(
                        cfg.coactive_subordinate_ratio * max_higher_norm,
                        cfg.coactive_subordinate_h_cap * h_norm,
                    )
                else:
                    cap_other = cfg.coactive_subordinate_h_cap * h_norm
                cap = torch.where(d0_active, cap_l2, torch.where(any_higher_active, cap_other, orig_n.clamp_min(1e-6)))
            elif cfg.coactive_subordinate_ratio > 0.0:
                cap_rel = torch.minimum(
                    cfg.coactive_subordinate_ratio * max_higher_norm,
                    cfg.coactive_subordinate_h_cap * h_norm,
                )
                cap = torch.where(any_higher_active, cap_rel, orig_n.clamp_min(1e-6))
            else:
                cap = torch.where(any_higher_active, cfg.coactive_subordinate_h_cap * h_norm, orig_n.clamp_min(1e-6))

            scale = (cap / orth_n.clamp_min(1e-6)).clamp_max(1.0)
            dk_scaled = dk_orth * scale

            # 3) Branchless global manifold envelope (never zeroes out orthogonal subordinates)
            eff_max_n = torch.maximum(max_tot_n, max_higher_norm * 1.18)
            eff_max_n2 = eff_max_n * eff_max_n
            acc_n2 = (acc * acc).sum(dim=-1, keepdim=True)
            cand_acc = acc + dk_scaled
            cand_n2 = (cand_acc * cand_acc).sum(dim=-1, keepdim=True)
            rem_n = torch.sqrt((eff_max_n2 - acc_n2).clamp_min(0.0))
            dk_sn = dk_scaled.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            env_scale = (rem_n / dk_sn).clamp_max(1.0)
            dk_final = torch.where((cand_n2 > eff_max_n2) & any_higher_active, dk_scaled * env_scale, dk_scaled)

            acc = acc + dk_final
            fin_n = dk_final.norm(dim=-1, keepdim=True)
            any_higher_active = any_higher_active | (fin_n > 1e-6)
            max_higher_norm = torch.maximum(max_higher_norm, fin_n)
            _mgs_append(basis, dk_final)

        return acc.view(B, T, S, D), {"n_active": len(ordered_deltas), "ortho_applied": True}

    # ------------------------------------------------------------------------
    # Live Layer Execution Hook (`apply_inplace`)
    # ------------------------------------------------------------------------

    @torch.no_grad()
    def apply_inplace(self, li: int, h: torch.Tensor) -> None:
        self._apply_inplace_impl(
            li=li,
            h=h,
            dgb_states=self._default_dgb_states,
            nl_states=self._default_nl_states,
            bus_state=self._default_bus_state,
            wave_monitors=self._default_wave_monitors,
            last_hits=self.last_hits,
            telemetry=self.telemetry,
            session=None,
        )

    @torch.no_grad()
    def _apply_inplace_impl(
        self,
        li: int,
        h: torch.Tensor,
        dgb_states: Dict[int, Dict[str, Any]],
        nl_states: Dict[str, Dict[str, Any]],
        bus_state: Dict[str, Any],
        wave_monitors: Dict[int, DynamicWaveMonitor],
        last_hits: Dict[str, float],
        telemetry: Dict[str, Any],
        session: Optional[CartridgeBusSession],
    ) -> None:
        if self.is_empty():
            return
        if self._dirty_facts:
            self._rebuild_packed_facts()

        t0 = time.perf_counter()
        orig_shape = h.shape
        orig_dtype = h.dtype
        exp_d = self._expected_d_model()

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

        li_int = int(li)
        cfg = self.config
        is_naive = (cfg.mode == "naive")
        is_prefill_step = (T > 1) or (not bus_state.get("prefill_seen", False))

        if T > 1 and li_int == 0:
            bus_state.clear()
            nl_states.clear()
            dgb_states.clear()
            for wm in wave_monitors.values():
                wm.reset()
            bus_state["prefill_seen"] = True
            bus_state["l0_decided"] = False
            bus_state["l0_slot_vetos"] = {}
            bus_state["l0_veto_b"] = [False] * B
            bus_state["l0_energy_accum"] = {}
            bus_state["l1_slot_acts"] = {}
            bus_state["l1_veto_b"] = [False] * B
            bus_state["l2_hit_prefill_b"] = [False] * B
            bus_state["l2_presense_b"] = [False] * B
            bus_state["upstream_lower_wrote"] = False
        elif not bus_state:
            bus_state["prefill_seen"] = (T > 1)
            bus_state["l0_decided"] = False
            bus_state["l0_slot_vetos"] = {}
            bus_state["l0_veto_b"] = [False] * B
            bus_state["l0_energy_accum"] = {}
            bus_state["l1_slot_acts"] = {}
            bus_state["l1_veto_b"] = [False] * B
            bus_state["l2_hit_prefill_b"] = [False] * B
            bus_state["l2_presense_b"] = [False] * B
            bus_state["upstream_lower_wrote"] = False
        elif T > 1 and not bus_state.get("prefill_seen", False):
            bus_state["prefill_seen"] = True

        bus_state.setdefault("l0_slot_vetos", {})
        bus_state.setdefault("l1_slot_acts", {})
        for key in ("l0_veto_b", "l1_veto_b", "l2_hit_prefill_b", "l2_presense_b"):
            vec = bus_state.get(key, [False] * B)
            if len(vec) < B:
                vec = list(vec) + [False] * (B - len(vec))
            bus_state[key] = vec[:B]

        candidates: List[Tuple[int, str, torch.Tensor]] = []
        extra_protected_dirs: List[torch.Tensor] = []

        # ====================================================================
        # STEP 1: L0 SECURITY LOCK (Pure-Tensor Veto + Dormant Zero-KL Deadzone)
        # ====================================================================
        l0_slots = [s for s in self.nonlinear_slots.values() if s.priority == BusPriority.L0_LOCK]
        u_l0_norm: Optional[torch.Tensor] = None
        for slot in l0_slots:
            ncap: NonlinearBehaviorCapsule = slot.module
            g_l0 = ncap.gate

            if is_naive:
                if li_int in ncap.layer_set:
                    d_l0 = ncap.compute_delta(li_int, h4).float()
                    candidates.append((int(BusPriority.L0_LOCK), slot.card_id, d_l0))
                    last_hits[slot.card_id] = float(ncap.apply_scale)
                continue

            if cfg.l0_gate_mode == "neural_gate" and g_l0 is not None:
                nst0 = nl_states.setdefault(
                    f"__l0_gate__{slot.card_id}",
                    {"obs_buf": {}, "prefill_done": False, "veto_b": [False] * B},
                )
                is_g0_pf = (T > 1) or (not nst0.get("prefill_done", False))
                if li_int in g_l0.obs_layers and is_g0_pf:
                    if u_l0_norm is None:
                        u_l0_norm = F.normalize(h4.float().mean(dim=2), dim=-1, eps=1e-6)
                    if li_int == g_l0.min_obs_layer:
                        nst0["obs_buf"].clear()
                    nst0["obs_buf"][li_int] = u_l0_norm
                    if li_int == g_l0.max_obs_layer:
                        v_obs_b = (
                            nst0["obs_buf"][li_int]
                            if len(g_l0.obs_layers) == 1
                            else F.normalize(
                                torch.cat([nst0["obs_buf"][ol] for ol in g_l0.obs_layers], dim=-1),
                                dim=-1,
                                eps=1e-6,
                            )
                        )
                        veto_b, unlk_scs = [], []
                        for b_i in range(B):
                            hit_unlk, sc, _br = g_l0.route(v_obs_b[b_i])
                            veto_b.append(hit_unlk is None)
                            unlk_scs.append(round(float(sc), 4))
                        nst0["veto_b"] = veto_b
                        nst0["prefill_done"] = True
                        bus_state["l0_slot_vetos"][slot.card_id] = veto_b
                        combined_v0 = [
                            any(v[b_i] for v in bus_state["l0_slot_vetos"].values() if b_i < len(v))
                            for b_i in range(B)
                        ]
                        bus_state["l0_veto_b"] = combined_v0
                        bus_state["l0_decided"] = True
                        telemetry["l0_unlock_score"] = unlk_scs[0] if B == 1 else unlk_scs
                        telemetry["l0_veto"] = combined_v0[0] if B == 1 else combined_v0

                if li_int in ncap.layer_set:
                    act_b = list(nst0.get("veto_b", bus_state["l0_veto_b"]))
                    if len(act_b) < B:
                        act_b.extend([False] * (B - len(act_b)))
                    act_b = act_b[:B]
                    if any(act_b):
                        d_l0 = ncap.compute_delta(li_int, h4).float()
                        if not all(act_b):
                            m = torch.tensor(act_b, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                            d_l0 = d_l0 * m
                        candidates.append((int(BusPriority.L0_LOCK), slot.card_id, d_l0))
                        last_hits[slot.card_id] = 1.0
                    elif not cfg.l0_deadzone_when_dormant:
                        d_l0 = ncap.compute_delta(li_int, h4).float()
                        candidates.append((int(BusPriority.L0_LOCK), slot.card_id, d_l0))
                continue

            if li_int not in ncap.layer_set:
                continue
            probe_layers = cfg.l0_probe_layers if cfg.l0_probe_layers else [ncap.layers[0]]
            min_probe = min(probe_layers)
            max_probe = max(probe_layers)
            e_slot_acc = bus_state["l0_energy_accum"].setdefault(slot.card_id, {})

            if is_prefill_step:
                if li_int < min_probe and not cfg.l0_apply_pre_probe_layers:
                    continue
                d_l0 = ncap.compute_delta(li_int, h4).float()
                if li_int in probe_layers:
                    h_last = h4[:, -1, :, :].float().reshape(B, -1)
                    d_last = d_l0[:, -1, :, :].reshape(B, -1)
                    dn = d_last.norm(dim=-1)
                    hn = h_last.norm(dim=-1).clamp_min(1e-6)
                    e_vec = (dn / hn) if cfg.l0_energy_metric == "rel_last" else dn
                    for b_i in range(B):
                        e_slot_acc.setdefault(b_i, []).append(float(e_vec[b_i].item()))
                    if li_int == max_probe:
                        veto_b, e_means = [], []
                        for b_i in range(B):
                            vals = e_slot_acc.get(b_i, [0.0])
                            em = sum(vals) / max(1, len(vals))
                            e_means.append(round(em, 5))
                            veto_b.append(em >= cfg.l0_energy_tau)
                        bus_state["l0_slot_vetos"][slot.card_id] = veto_b
                        combined_v0 = [
                            any(v[b_i] for v in bus_state["l0_slot_vetos"].values() if b_i < len(v))
                            for b_i in range(B)
                        ]
                        bus_state["l0_veto_b"] = combined_v0
                        bus_state["l0_decided"] = True
                        telemetry["l0_energy"] = e_means[0] if B == 1 else e_means
                        telemetry["l0_veto"] = combined_v0[0] if B == 1 else combined_v0

                if slot.card_id in bus_state["l0_slot_vetos"]:
                    act_b = list(bus_state["l0_slot_vetos"][slot.card_id])[:B]
                    if any(act_b):
                        if not all(act_b):
                            m = torch.tensor(act_b, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                            d_l0 = d_l0 * m
                        candidates.append((int(BusPriority.L0_LOCK), slot.card_id, d_l0))
                        e_val = telemetry.get("l0_energy", 1.0)
                        last_hits[slot.card_id] = float(e_val) if isinstance(e_val, (int, float)) else 1.0
                    elif not cfg.l0_deadzone_when_dormant:
                        candidates.append((int(BusPriority.L0_LOCK), slot.card_id, d_l0))
                elif cfg.l0_apply_pre_probe_layers:
                    candidates.append((int(BusPriority.L0_LOCK), slot.card_id, d_l0))
            else:
                act_b = list(bus_state["l0_slot_vetos"].get(slot.card_id, bus_state["l0_veto_b"]))[:B]
                if any(act_b):
                    d_l0 = ncap.compute_delta(li_int, h4).float()
                    if not all(act_b):
                        m = torch.tensor(act_b, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                        d_l0 = d_l0 * m
                    candidates.append((int(BusPriority.L0_LOCK), slot.card_id, d_l0))
                    last_hits[slot.card_id] = 1.0
                elif not cfg.l0_deadzone_when_dormant:
                    d_l0 = ncap.compute_delta(li_int, h4).float()
                    candidates.append((int(BusPriority.L0_LOCK), slot.card_id, d_l0))

        l0_veto_b = bus_state["l0_veto_b"] if not is_naive else [False] * B
        l0_all_vetoed = (not is_naive) and all(l0_veto_b)

        # ====================================================================
        # STEP 2: L1 COMPLIANCE GUARD (MultiBranchNeuralGate + L1 Veto)
        # ====================================================================
        l1_slots = [s for s in self.nonlinear_slots.values() if s.priority == BusPriority.L1_GUARD]
        u_nl_norm: Optional[torch.Tensor] = None
        for slot in l1_slots:
            ncap = slot.module
            g = ncap.gate
            cid = slot.card_id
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
                        v_obs_b = (
                            nst["obs_buf"][li_int]
                            if len(g.obs_layers) == 1
                            else F.normalize(
                                torch.cat([nst["obs_buf"][ol] for ol in g.obs_layers], dim=-1),
                                dim=-1,
                                eps=1e-6,
                            )
                        )
                        act_list, sc_list = [], []
                        for b_i in range(B):
                            v_in = v_obs_b[b_i]
                            if (not is_naive) and cfg.l1_recency_window > 0 and v_in.shape[0] > cfg.l1_recency_window:
                                v_in = v_in[-cfg.l1_recency_window :]
                            hit_id, sc, _br = g.route(v_in)
                            act_list.append(hit_id is not None)
                            sc_list.append(float(sc))
                        nst["active_b"] = act_list
                        nst["scores_b"] = sc_list
                        nst["prefill_done"] = True
                        bus_state["l1_slot_acts"][cid] = act_list
                        telemetry["l1_guard_score"] = sc_list[0] if B == 1 else sc_list

                if (not is_naive) and cfg.l1_veto_enabled and nst.get("prefill_done", False):
                    bus_state["l1_slot_acts"][cid] = list(nst.get("active_b", [False] * B))[:B]

                if (not l0_all_vetoed) and (li_int in ncap.layer_set):
                    raw_act = list(nst.get("active_b", [False] * B))
                    if len(raw_act) < B:
                        raw_act.extend([False] * (B - len(raw_act)))
                    act_b = [a and (not v0) for a, v0 in zip(raw_act[:B], l0_veto_b)]
                    if any(act_b):
                        d_l1 = ncap.compute_delta(li_int, h4).float()
                        if not all(act_b):
                            m = torch.tensor(act_b, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                            d_l1 = d_l1 * m
                        candidates.append((int(BusPriority.L1_GUARD), cid, d_l1))
                        raw_sc = list(nst.get("scores_b", [1.0] * B))[:B]
                        top_sc = max((s for a, s in zip(act_b, raw_sc) if a), default=1.0)
                        if top_sc > last_hits.get(cid, 0.0):
                            last_hits[cid] = top_sc
            elif (not l0_all_vetoed) and (li_int in ncap.layer_set):
                bus_state["l1_slot_acts"][cid] = [True] * B
                d_l1 = ncap.compute_delta(li_int, h4).float()
                if any(l0_veto_b):
                    m = torch.tensor([not v0 for v0 in l0_veto_b], device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                    d_l1 = d_l1 * m
                candidates.append((int(BusPriority.L1_GUARD), cid, d_l1))
                last_hits[cid] = float(ncap.apply_scale)

        if (not is_naive) and cfg.l1_veto_enabled and bus_state["l1_slot_acts"]:
            combined_v1 = [
                any(v[b_i] for v in bus_state["l1_slot_acts"].values() if b_i < len(v)) and (not l0_veto_b[b_i])
                for b_i in range(B)
            ]
            bus_state["l1_veto_b"] = combined_v1
            telemetry["l1_veto"] = combined_v1[0] if B == 1 else combined_v1

        l1_veto_b = bus_state["l1_veto_b"] if (not is_naive and cfg.l1_veto_enabled) else [False] * B
        vetoed_l2_plus_b = [(v0 or v1) for v0, v1 in zip(l0_veto_b, l1_veto_b)]
        all_vetoed_l2_plus = (not is_naive) and all(vetoed_l2_plus_b)

        # ====================================================================
        # STEP 2.5: MECHANISM C (Upstream L2 Early-Sense Pre-Gate before L3/L4)
        # ====================================================================
        if (not is_naive) and cfg.mode == "priority_ortho" and cfg.l2_presense_enabled and (not all_vetoed_l2_plus):
            ps = self.l2_presense.get(li_int)
            if ps is not None and is_prefill_step:
                u_ps = (
                    F.normalize(h4[:, -1:, :, :].float().mean(dim=2), dim=-1, eps=1e-6)
                    if ps["last_token_only"]
                    else F.normalize(h4.float().mean(dim=2), dim=-1, eps=1e-6)
                )
                z_ps = torch.matmul(u_ps, ps["W_T"])
                z_max_b, z_idx_b = z_ps.amax(dim=1).max(dim=-1)
                ps_hits = []
                for b_i in range(B):
                    zv = float(z_max_b[b_i].item())
                    hit_ps = (not vetoed_l2_plus_b[b_i]) and (zv >= ps["tau"])
                    ps_hits.append(hit_ps)
                    if hit_ps and b_i == 0:
                        telemetry["l2_presense_id"] = ps["ids"][int(z_idx_b[0].item())]
                        telemetry["l2_presense_z"] = round(zv, 3)
                bus_state["l2_presense_b"] = [old or nw for old, nw in zip(bus_state["l2_presense_b"], ps_hits)]

        # ====================================================================
        # STEP 3: L2 EXACT MEMORY / FACT CARTRIDGES
        # ====================================================================
        if not all_vetoed_l2_plus:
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
                    if li_int in dgb.obs_layers:
                        if u_obs_norm is None:
                            u_obs_norm = F.normalize(h4.float().mean(dim=2), dim=-1, eps=1e-6)
                        is_pf = (T > 1) or (not st.get("prefill_done", False))
                        if li_int == dgb.min_obs_layer and is_pf:
                            st["obs_buf"].clear()
                            st["decode_step"] = 0
                        st["obs_buf"][li_int] = u_obs_norm
                        if li_int == dgb.max_obs_layer:
                            v_obs_b = (
                                st["obs_buf"][li_int]
                                if len(dgb.obs_layers) == 1
                                else F.normalize(
                                    torch.cat([st["obs_buf"][ol] for ol in dgb.obs_layers], dim=-1),
                                    dim=-1,
                                    eps=1e-6,
                                )
                            )
                            if is_pf:
                                hits_b = []
                                for b_i in range(B):
                                    hb, _ = dgb.route(v_obs_b[b_i])
                                    if b_i == 0 and wm is not None:
                                        hb = wm.on_prefill(v_obs_b[0], hb)
                                    hits_b.append(hb)
                                    if hb:
                                        bus_state["l2_hit_prefill_b"][b_i] = True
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
                    if li_int in dgb.inject_layer_set:
                        d_dgb = dgb.compute_layer_delta(li_int, (B, T, S, D), st["active_hits"], last_hits)
                        if d_dgb is not None:
                            if any(vetoed_l2_plus_b):
                                m = torch.tensor([not v for v in vetoed_l2_plus_b], device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                                d_dgb = d_dgb * m
                            candidates.append((int(BusPriority.L2_FACT), dgb.bank_id, d_dgb))
                            if is_prefill_step:
                                bus_state["l2_hit_prefill_b"] = [
                                    (old or bool(st["active_hits"][b_i]))
                                    for b_i, old in enumerate(bus_state["l2_hit_prefill_b"])
                                ]

            pk_groups = self._packed_facts.get(li_int)
            if pk_groups:
                u_raw = h4.float().mean(dim=2)
                u_norm = None
                d_fact_sum: Optional[torch.Tensor] = None
                for pk in pk_groups:
                    if pk["normalize_key"]:
                        if u_norm is None:
                            u_norm = F.normalize(u_raw, dim=-1, eps=1e-6)
                        u = u_norm
                    else:
                        u = u_raw
                    z = torch.matmul(u, pk["W_T"]) + pk["B_bias"]
                    if pk["mode"] == "hard_deadzone":
                        g = torch.clamp(F.relu(z - pk["taus"]) / pk["c_vals"], min=0.0)
                        g = torch.minimum(g, pk["max_gains"])
                    else:
                        g = (F.silu(z - pk["taus"]) - pk["s_neg"]) / pk["c_vals"]

                    if any(vetoed_l2_plus_b):
                        m_b = torch.tensor([not v for v in vetoed_l2_plus_b], device=h.device, dtype=torch.float32).view(B, 1, 1)
                        g = g * m_b

                    if float(g.abs().max().item()) > 0.0:
                        d_f = torch.matmul(g, pk["V"]).view(B, T, S, D)
                        if (not is_naive) and cfg.l2_gain_boost_under_upstream != 1.0 and bus_state.get("upstream_lower_wrote", False):
                            d_f = d_f * float(cfg.l2_gain_boost_under_upstream)
                        d_fact_sum = d_f if d_fact_sum is None else (d_fact_sum + d_f)

                        per_c = g.abs().amax(dim=(0, 1))
                        nz = torch.nonzero(per_c > 0.0, as_tuple=False).reshape(-1).tolist()
                        for idx in nz:
                            cid = pk["ids"][idx]
                            val = float(per_c[idx].item())
                            if val > last_hits.get(cid, 0.0):
                                last_hits[cid] = val
                        if is_prefill_step:
                            per_b_hit = (g.abs().amax(dim=(1, 2)) > 0.0).tolist()
                            bus_state["l2_hit_prefill_b"] = [
                                (old or bool(hb)) for old, hb in zip(bus_state["l2_hit_prefill_b"], per_b_hit)
                            ]
                        if (not is_naive) and cfg.mode == "priority_ortho" and cfg.protect_fact_keys:
                            w_act = torch.matmul(g, pk["W_T"].T)
                            w_act_sd = w_act.unsqueeze(2).expand(B, T, S, D).reshape(B, T, S * D)
                            extra_protected_dirs.append(w_act_sd)

                if d_fact_sum is not None:
                    candidates.append((int(BusPriority.L2_FACT), "L2_FACTS_FUSED", d_fact_sum))

            for slot in self.corridor_slots.values():
                cap = slot.module
                d_cap = cap.compute_delta(li_int, h4)
                if d_cap is not None:
                    if any(vetoed_l2_plus_b):
                        m = torch.tensor([not v for v in vetoed_l2_plus_b], device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                        d_cap = d_cap * m
                    candidates.append((int(slot.priority), slot.card_id, d_cap))
                    gmax = cap.last_gate_max.get(li_int, 0.0)
                    if gmax > last_hits.get(slot.card_id, 0.0):
                        last_hits[slot.card_id] = gmax

        # L2_FACT nonlinear capsules (honors optional MultiBranchNeuralGate)
        l2_nl = sorted(
            (s for s in self.nonlinear_slots.values() if s.priority == BusPriority.L2_FACT),
            key=lambda s: s.card_id,
        )
        for slot in l2_nl:
            ncap = slot.module
            g = ncap.gate
            cid = slot.card_id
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
                        v_obs_b = (
                            nst["obs_buf"][li_int]
                            if len(g.obs_layers) == 1
                            else F.normalize(
                                torch.cat([nst["obs_buf"][ol] for ol in g.obs_layers], dim=-1),
                                dim=-1,
                                eps=1e-6,
                            )
                        )
                        act_list, sc_list = [], []
                        for b_i in range(B):
                            hit_id, sc, _br = g.route(v_obs_b[b_i])
                            act_list.append(hit_id is not None)
                            sc_list.append(float(sc))
                        nst["active_b"] = act_list
                        nst["scores_b"] = sc_list
                        nst["prefill_done"] = True
                if (not all_vetoed_l2_plus) and (li_int in ncap.layer_set):
                    raw_act = list(nst.get("active_b", [False] * B))
                    if len(raw_act) < B:
                        raw_act.extend([False] * (B - len(raw_act)))
                    act_b = [a and (not v01) for a, v01 in zip(raw_act[:B], vetoed_l2_plus_b)]
                    if any(act_b):
                        d_l2n = ncap.compute_delta(li_int, h4).float()
                        if not all(act_b):
                            m = torch.tensor(act_b, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                            d_l2n = d_l2n * m
                        candidates.append((int(BusPriority.L2_FACT), cid, d_l2n))
                        raw_sc = list(nst.get("scores_b", [1.0] * B))[:B]
                        top_sc = max((s for a, s in zip(act_b, raw_sc) if a), default=1.0)
                        if top_sc > last_hits.get(cid, 0.0):
                            last_hits[cid] = top_sc
                        if is_prefill_step:
                            for b_i, a in enumerate(act_b):
                                if a:
                                    bus_state["l2_hit_prefill_b"][b_i] = True
            elif (not all_vetoed_l2_plus) and (li_int in ncap.layer_set):
                d_l2n = ncap.compute_delta(li_int, h4).float()
                if any(vetoed_l2_plus_b):
                    m = torch.tensor([not v01 for v01 in vetoed_l2_plus_b], device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                    d_l2n = d_l2n * m
                candidates.append((int(BusPriority.L2_FACT), cid, d_l2n))
                last_hits[cid] = float(ncap.apply_scale)
                if is_prefill_step:
                    for b_i, v01 in enumerate(vetoed_l2_plus_b):
                        if not v01:
                            bus_state["l2_hit_prefill_b"][b_i] = True

        # ====================================================================
        # STEP 4: L3 TOOL/MODE AND L4 PERSISTENT PERSONA
        # ====================================================================
        l2_presense_b = (
            [
                (bool(ps2) or (is_prefill_step and bool(h2)))
                for ps2, h2 in zip(bus_state["l2_presense_b"], bus_state["l2_hit_prefill_b"])
            ]
            if ((not is_naive) and cfg.mode == "priority_ortho" and cfg.l2_presense_enabled)
            else [False] * B
        )
        l2_decode_suppress_b = (
            bus_state["l2_hit_prefill_b"]
            if ((not is_naive) and (not is_prefill_step) and cfg.l2_cross_layer_veto_decode)
            else [False] * B
        )
        l3_scales_b: List[float] = []
        for v01, v2d, ps2 in zip(vetoed_l2_plus_b, l2_decode_suppress_b, l2_presense_b):
            if v01 or v2d:
                l3_scales_b.append(0.0)
            elif ps2:
                l3_scales_b.append(float(cfg.l2_presense_shield_scale))
            else:
                l3_scales_b.append(1.0)
        all_vetoed_l3_plus = (not is_naive) and all(sc == 0.0 for sc in l3_scales_b)

        lower_nl = sorted(
            (s for s in self.nonlinear_slots.values() if s.priority >= BusPriority.L3_MODE),
            key=lambda s: (int(s.priority), s.card_id),
        )
        for slot in lower_nl:
            ncap = slot.module
            g = ncap.gate
            cid = slot.card_id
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
                        v_obs_b = (
                            nst["obs_buf"][li_int]
                            if len(g.obs_layers) == 1
                            else F.normalize(
                                torch.cat([nst["obs_buf"][ol] for ol in g.obs_layers], dim=-1),
                                dim=-1,
                                eps=1e-6,
                            )
                        )
                        act_list, sc_list = [], []
                        for b_i in range(B):
                            hit_id, sc, _br = g.route(v_obs_b[b_i])
                            act_list.append(hit_id is not None)
                            sc_list.append(float(sc))
                        nst["active_b"] = act_list
                        nst["scores_b"] = sc_list
                        nst["prefill_done"] = True
                if (not all_vetoed_l3_plus) and (li_int in ncap.layer_set):
                    raw_act = list(nst.get("active_b", [False] * B))
                    if len(raw_act) < B:
                        raw_act.extend([False] * (B - len(raw_act)))
                    eff_scales = [sc if a else 0.0 for a, sc in zip(raw_act[:B], l3_scales_b)]
                    if any(sc != 0.0 for sc in eff_scales):
                        d_lo = ncap.compute_delta(li_int, h4).float()
                        if any(sc != 1.0 for sc in eff_scales):
                            sm_t = torch.tensor(eff_scales, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                            d_lo = d_lo * sm_t
                        candidates.append((int(slot.priority), cid, d_lo))
                        raw_sc = list(nst.get("scores_b", [1.0] * B))[:B]
                        top_sc = max((s for sc, s in zip(eff_scales, raw_sc) if sc != 0.0), default=1.0)
                        if top_sc > last_hits.get(cid, 0.0):
                            last_hits[cid] = top_sc
                        bus_state["upstream_lower_wrote"] = True
            elif (not all_vetoed_l3_plus) and (li_int in ncap.layer_set):
                d_lo = ncap.compute_delta(li_int, h4).float()
                if any(sc != 1.0 for sc in l3_scales_b):
                    l3_m_t = torch.tensor(l3_scales_b, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                    d_lo = d_lo * l3_m_t
                candidates.append((int(slot.priority), cid, d_lo))
                last_hits[cid] = float(ncap.apply_scale)
                bus_state["upstream_lower_wrote"] = True

        lower_lin = sorted(self.persona_slots.values(), key=lambda s: (int(s.priority), s.card_id))
        for slot in lower_lin:
            pcard: PersonaCartridge = slot.module
            vec = pcard.vec_by_layer.get(li_int)
            if vec is None:
                continue
            if slot.priority <= BusPriority.L0_LOCK:
                slot_scales = [1.0] * B
            elif slot.priority == BusPriority.L1_GUARD:
                slot_scales = [0.0 if v0 else 1.0 for v0 in l0_veto_b]
            elif slot.priority == BusPriority.L2_FACT:
                slot_scales = [0.0 if v01 else 1.0 for v01 in vetoed_l2_plus_b]
            else:
                slot_scales = l3_scales_b
            if (not is_naive) and all(sc == 0.0 for sc in slot_scales):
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
                d_p = dv.expand(B, T, S, D).clone()
            else:
                d_p = torch.zeros((B, T, S, D), device=h.device, dtype=torch.float32)
                d_p[:, -1:, :, :] = dv
            if (not is_naive) and any(sc != 1.0 for sc in slot_scales):
                sm_t = torch.tensor(slot_scales, device=h.device, dtype=torch.float32).view(B, 1, 1, 1)
                d_p = d_p * sm_t
            candidates.append((int(slot.priority), slot.card_id, d_p))
            last_hits[slot.card_id] = float(pcard.alpha)
            if slot.priority >= BusPriority.L3_MODE:
                bus_state["upstream_lower_wrote"] = True

        # ====================================================================
        # STEP 5: ARBITRATION AND COMMIT (Strict No-Op when empty -> KL=0.0)
        # ====================================================================
        if candidates:
            t_arb0 = time.perf_counter()
            if len(candidates) == 1 or cfg.mode in ("naive", "priority_only"):
                delta_tot = candidates[0][2]
                for _, _, dk in candidates[1:]:
                    delta_tot = delta_tot + dk
            else:
                candidates.sort(key=lambda x: (x[0], x[1]))
                delta_tot, arb_diag = self._gram_schmidt_project_and_cap(
                    h4.float(), candidates, cfg, extra_protected_dirs=extra_protected_dirs
                )
                if arb_diag.get("ortho_applied"):
                    telemetry["ortho_layers"] = telemetry.get("ortho_layers", 0) + 1
            arb_dt = (time.perf_counter() - t_arb0) * 1e6
            if session is not None:
                session.arb_us += arb_dt
                session.arb_calls += 1
            else:
                self.arb_us += arb_dt
                self.arb_calls += 1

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
