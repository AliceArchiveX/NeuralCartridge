# -*- coding: utf-8 -*-
"""Online Living Memory Core Engine: Causal Online Template Sieve + LivingMemoryCartridge (Pure Tensor, Zero Backprop).

Architecture:
  1. `OnlineTemplateSieve`:
     - Strictly causal turn-by-turn salience detector operating on a single frozen forward pass:
       * `surp_topk` : Top-3 token cross-entropy surprise inside the user turn (excluding opener tokens)
       * `defl`      : Residual deflection `1 - cos(h_sieve(t), mu_stream)` against causal EMA centroid `mu_stream`
       * `G_rel`     : 100% entity-free `RelationSubclusterHead` confidence score on `u_obs`
       * `G_assert`  : Tiny 1-vector pure-neural declarative-assertion probe on `u_obs` (trained strictly on
                       generic de-lexicalized sentences, zero test entities, zero regex rules)
     - Updates `mu_stream` strictly AFTER scoring turn `t` (100% causal; never peeks at future turns).
  2. `LivingMemoryCartridge`:
     - Manages compact INT8 `CompactCorridorCartridge` slots (~1.8 KB on 0.5B / ~4.0 KB on Qwen4-35B)
       behind a live `DualClusterGateBank` (`G_ent ∩ G_rel`).
     - Zero-extra-byte mathematical key inversion (`k_old_est = normalize((C_bg + lam I) @ w_ent_j)`) paired
       with deterministic 128-byte Johnson-Lindenstrauss Layer-0 frozen embedding projection (`0.125 KB/slot`)
       for dual-depth context-invariant geometric conflict resolution in `(G_ent@L_obs, E_ent@L0, G_rel)`.
     - 3-way online state machine (pure tensor, zero entity-string dictionary lookup):
       * `INSERT`    : Novel `(G_ent, G_rel)` -> stamp new INT8 slot in milliseconds (closed form)
       * `REINFORCE` : Collision in `(G_ent, G_rel)` + high value cosine (`>= theta_reinforce_cos`) ->
                       boost `reinforce_count`, refresh `last_turn`, zero duplicate slot
       * `SUPERSEDE` : Collision in `(G_ent, G_rel)` + low value cosine (`< theta_reinforce_cos`) ->
                       atomically overwrite `v_core`, `layer_gains`, fuse multi-view `w_ent`, bump `version`,
                       eliminating old-value ghost superposition
     - Lightweight reinforcement + exponential forgetting decay under a fixed `max_slots` capacity cap.
     - Pure-tensor `weights_only=True` serialization and microsecond hot-plug / privacy hot-unplug (`KL = 0.0`).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cartridge_core import (
    CartridgeBank,
    CompactCorridorCartridge,
    DocMemoryBundle,
    DualClusterGateBank,
    RelationSubclusterHead,
    dequantize_int8_symmetric,
    quantize_int8_symmetric,
    stamp_compact_corridor_cartridge,
    wise_margin_loss,
)


# ============================================================================
# 1. PURE-TENSOR WHITE-BOX HELPERS (ZERO GT LOOKUP, ZERO ANSWER REGEX)
# ============================================================================

# Standard English grammatical function-word stopset (zero domain/benchmark nouns).
_ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "so", "yet", "nor",
    "in", "on", "at", "of", "for", "to", "from", "by", "with", "about",
    "into", "over", "after", "under", "as", "up", "out", "off", "per",
    "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "i", "me", "my", "we", "us", "our", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "there", "here", "who", "which", "what",
    "not", "no", "just", "now", "still", "very", "also", "actually", "recently",
}


def compute_whitening_pair(
    bg_states: torch.Tensor,
    lambda_mult: float = 0.04,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(M, C_reg)` where `M = C_reg^{-1}` on unit-sphere normalized background states.

    Keeping `C_reg = C_bg + lam * I` enables exact zero-extra-byte entity key recovery
    `k_est = normalize(C_reg @ w_ent)` from stored GEdit dendrites `w_ent`.
    """
    X = bg_states.detach().to(dtype=torch.float64, device="cpu")
    if X.ndim == 3:
        X = X.mean(dim=1)
    X = F.normalize(X, dim=-1, eps=1e-6)
    N, D = int(X.shape[0]), int(X.shape[1])
    C = (X.T @ X) / max(1, N)
    lam = float(lambda_mult) * float(torch.trace(C).item() / max(1, D))
    C_reg = C + lam * torch.eye(D, dtype=torch.float64)
    M = torch.linalg.inv(C_reg).to(dtype=torch.float32)
    C_reg_f = C_reg.to(dtype=torch.float32)
    if device is not None:
        M = M.to(device)
        C_reg_f = C_reg_f.to(device)
    return M, C_reg_f


def find_user_span(tok: Any, ids: Sequence[int]) -> Tuple[int, int]:
    """Locate `[u_s, u_e)` token span of the LAST user turn inside chat-templated `ids`."""
    n = len(ids)
    if n == 0:
        return 0, 0
    pieces = [tok.decode([int(i)], skip_special_tokens=False) for i in ids]
    spans: List[Tuple[int, int]] = []
    u_s = -1
    for i, p in enumerate(pieces):
        if "<|im_start|>" in p and i + 1 < n and "user" in pieces[i + 1].lower():
            u_s = i + 3 if (i + 2 < n and "\n" in pieces[i + 2]) else i + 2
        elif u_s >= 0 and "<|im_end|>" in p:
            spans.append((u_s, max(u_s + 1, i)))
            u_s = -1
    if u_s >= 0:
        spans.append((u_s, max(u_s + 1, n)))
    return spans[-1] if spans else (0, n)


def whitebox_extract_entity_and_target(
    tok: Any,
    text: str,
    ids: Sequence[int],
    token_ce: np.ndarray,
    u_start: int = 0,
    u_end: Optional[int] = None,
) -> Tuple[int, int, str, str]:
    """Zero-GT-label, zero-external-LLM white-box extractor from a Sieve-surviving user turn:
      - `target_word`: trailing value token at the end of the declarative statement.
      - `[e0, e1]`   : highest-surprisal mid-sentence proper-noun span inside `[u_start, u_end)`
                       using only model cross-entropy (`token_ce`), capitalization, and standard
                       English function stopwords (zero domain-specific word lists).
    `token_ce` has length `len(ids) - 1` where `token_ce[i]` is the NLL of predicting `ids[i+1]`.
    """
    n_t = len(ids)
    if n_t == 0:
        return 0, 0, "entity", "unknown"
    lo = max(0, min(n_t - 1, int(u_start)))
    hi = n_t if u_end is None else max(lo + 1, min(n_t, int(u_end)))
    clean = text.strip().rstrip(".!?")
    words = clean.split()
    target_word = words[-1].strip(",;:\"'().!?") if words else "unknown"

    pieces = [tok.decode([int(tid)], skip_special_tokens=True) for tid in ids]

    per_tok_ce = np.zeros((n_t,), dtype=np.float32)
    for i in range(1, n_t):
        if (i - 1) < len(token_ce):
            per_tok_ce[i] = float(token_ce[i - 1])

    # Walk backward across ALL subwords comprising `target_word` so multi-token targets are fully excluded.
    tgt_clean = target_word.lower()
    tgt_lo = max(lo + 1, hi - 1)
    acc_buf = ""
    matched_any = False
    for ti in range(hi - 1, lo, -1):
        p_raw = pieces[ti]
        p_strip = p_raw.strip(" .,;:!?\"'()")
        if not p_strip:
            if matched_any:
                break
            continue
        cand = p_strip.lower() + acc_buf
        if tgt_clean.endswith(cand):
            acc_buf = cand
            tgt_lo = ti
            matched_any = True
            if acc_buf == tgt_clean:
                break
        elif matched_any:
            break

    s_lo = min(lo + 1, max(lo, tgt_lo - 1))
    s_hi = max(s_lo + 1, tgt_lo)

    word_spans: List[Tuple[int, int, str, float, float, bool]] = []
    i = s_lo
    while i < s_hi:
        p = pieces[i]
        if not p.strip() or re.fullmatch(r"[\s\-.,;:!?\"'()]+", p):
            i += 1
            continue
        w0 = i
        w1 = i
        while (w1 + 1) < s_hi:
            nxt = pieces[w1 + 1]
            if not nxt or nxt[0].isspace() or re.match(r"[\-.,;:!?\"'()]", nxt):
                break
            w1 += 1
        w_str = "".join(pieces[w0 : w1 + 1]).strip(" .,;:!?\"'()-")
        if w_str and not re.fullmatch(r"[\d\-]+", w_str) and w_str.lower() not in _ENGLISH_STOPWORDS:
            prev_txt = "".join(pieces[lo:w0]).rstrip()
            at_sent_start = (w0 == lo) or (not prev_txt) or (prev_txt[-1] in ".!?:\n")
            is_mid_cap = bool(w_str[0].isupper()) and (not at_sent_start)
            ce_max = float(per_tok_ce[w0 : w1 + 1].max())
            ce_sum = float(per_tok_ce[w0 : w1 + 1].sum())
            word_spans.append((w0, w1, w_str, ce_max, ce_sum, is_mid_cap))
        i = w1 + 1

    if word_spans:
        # Group consecutive mid-sentence Title-Case tokens into proper-noun phrases (e.g., "Project Kestrel"),
        # score each candidate by total surprisal (with a Title-Case boost), and inside a multi-word proper-noun
        # phrase pick the most distinctive (highest-surprisal) word so generic prefixes never pollute keys.
        phrases: List[List[Tuple[int, int, str, float, float, bool]]] = []
        for ws in word_spans:
            if (
                phrases
                and ws[5]
                and phrases[-1][-1][5]
                and (ws[0] - phrases[-1][-1][1]) <= 2
                and not re.search(r"[,.;:!?]", "".join(pieces[phrases[-1][-1][1] + 1 : ws[0]]))
            ):
                phrases[-1].append(ws)
            else:
                phrases.append([ws])

        def _phrase_score(ph: List[Tuple[int, int, str, float, float, bool]]) -> float:
            is_cap = ph[0][5]
            p_max = max(w[3] for w in ph)
            p_sum = sum(w[4] for w in ph)
            return (0.45 * p_max + 0.55 * min(p_sum, 30.0)) * (2.2 if is_cap else 0.55)

        best_ph = max(phrases, key=_phrase_score)
        if len(best_ph) > 1:
            # Prefer the highest-surprisal word inside the proper-noun phrase (ties break toward the head/later word).
            best_w = max(enumerate(best_ph), key=lambda pair: (round(pair[1][4], 3), pair[0]))[1]
        else:
            best_w = best_ph[0]
        e0, e1, ent_piece = best_w[0], best_w[1], best_w[2]
    else:
        e0 = max(lo, min(n_t - 1, s_lo))
        e1 = e0
        ent_piece = pieces[e0].strip() or "entity"
    return e0, e1, ent_piece, target_word


def text_matches_any(text: str, targets: Sequence[str]) -> bool:
    tl = text.strip().lower()
    for t in targets:
        w = t.strip().lower()
        if w and re.search(rf"(?<![a-z0-9-]){re.escape(w)}(?![a-z0-9-])", tl):
            return True
    return False


# ============================================================================
# 2. PURE-NEURAL DECLARATIVE ASSERTION PROBE (`G_assert`, ~0.9-2.0 KB INT8)
# ============================================================================

class DeclarativeAssertionProbe(nn.Module):
    """Tiny 1-vector pure-neural probe on centered `u_obs` distinguishing declarative
    memory-worthy assertions from questions or casual chitchat (zero test entities, zero regex)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.lin = nn.Linear(self.d_model, 1)
        nn.init.normal_(self.lin.weight, std=0.02)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.lin(x_seq).squeeze(-1)

    def export_quantized_state(self) -> Dict[str, Any]:
        wq, ws = quantize_int8_symmetric(self.lin.weight.detach().cpu().reshape(-1))
        return {
            "d_model": self.d_model,
            "w_q": wq,
            "w_s": float(ws),
            "b": float(self.lin.bias.detach().cpu().item()),
        }

    @classmethod
    def from_quantized_state(cls, st: Dict[str, Any], device: Optional[torch.device] = None) -> "DeclarativeAssertionProbe":
        obj = cls(int(st["d_model"]))
        w = dequantize_int8_symmetric(st["w_q"], float(st["w_s"]), dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            obj.lin.weight.copy_(w)
            obj.lin.bias.fill_(float(st["b"]))
        if device is not None:
            obj.to(device)
        obj.eval()
        return obj

    def payload_bytes(self) -> int:
        return self.d_model + 8


def train_declarative_assertion_probe(
    pos_seqs: torch.Tensor,
    neg_seqs: torch.Tensor,
    mu: torch.Tensor,
    steps: int = 260,
    lr: float = 1e-2,
    wd: float = 4e-2,
    noise_std: float = 0.025,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> Tuple[DeclarativeAssertionProbe, Dict[str, float]]:
    """Train 100% entity-free `DeclarativeAssertionProbe` using BCE + WISE margin loss."""
    torch.manual_seed(seed)
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    mu_d = mu.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    xp = F.normalize(pos_seqs.detach().to(device=dev, dtype=torch.float32) - mu_d, dim=-1, eps=1e-6)
    xn = F.normalize(neg_seqs.detach().to(device=dev, dtype=torch.float32) - mu_d, dim=-1, eps=1e-6)
    X = torch.cat([xp, xn], dim=0)
    Y = torch.cat([torch.ones(xp.shape[0], device=dev), torch.zeros(xn.shape[0], device=dev)], dim=0)

    probe = DeclarativeAssertionProbe(int(mu_d.numel())).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    t0 = time.perf_counter()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        x_in = F.normalize(X + torch.randn_like(X) * noise_std, dim=-1, eps=1e-6) if noise_std > 0 else X
        lg = probe(x_in)
        bce = F.binary_cross_entropy_with_logits(lg, Y)
        wm = wise_margin_loss(lg[Y > 0.5], lg[Y < 0.5], alpha_neg=-2.0, beta_pos=2.0, gamma_gap=3.5)
        (bce + 0.40 * wm).backward()
        opt.step()

    probe = DeclarativeAssertionProbe.from_quantized_state(probe.export_quantized_state(), device=dev)
    with torch.no_grad():
        pp = torch.sigmoid(probe(xp))
        pn = torch.sigmoid(probe(xn))
    stats = {
        "train_sec": round(time.perf_counter() - t0, 3),
        "pos_min": round(float(pp.min().item()), 4),
        "neg_max": round(float(pn.max().item()), 4),
        "payload_kb": round(probe.payload_bytes() / 1024.0, 2),
    }
    return probe, stats


# ============================================================================
# 3. CAUSAL STREAMING ONLINE TEMPLATE SIEVE
# ============================================================================

@dataclass
class SieveDecision:
    turn_idx: int
    accepted: bool
    surp_topk: float
    deflection: float
    sxd_score: float
    rel_pred: str
    rel_prob: float
    rel_seq_prob: float
    assert_prob: float
    passed_sxd: bool
    passed_rel: bool
    passed_assert: bool
    detect_ms: float


class OnlineTemplateSieve:
    """Strictly causal turn-by-turn salience filter (never peeks at future turns).

    Initialized strictly from disjoint background/warmup states (`mu_bg_sieve`, `tau_sxd`),
    plus entity-free `G_rel` (`RelationSubclusterHead`) and optional `G_assert` probe.
    On every incoming turn `t`:
      1. Computes Top-3 CE surprise (`surp_topk`) inside the user span (skipping opener tokens).
      2. Computes causal residual deflection `1 - cos(h_sieve_mean, mu_stream)`.
      3. Evaluates entity-free `G_rel` and `G_assert` on `u_obs` (reusing the same forward pass).
      4. Updates `mu_stream` via gentle causal EMA strictly AFTER scoring turn `t` on rejected turns.
    """

    def __init__(
        self,
        mu_bg_sieve: torch.Tensor,
        mu_obs: torch.Tensor,
        rel_head: RelationSubclusterHead,
        assert_probe: Optional[DeclarativeAssertionProbe],
        device: torch.device,
        tau_sxd: float = 0.85,
        tau_rel_comb: float = 0.65,
        tau_rel_seq: float = 0.35,
        tau_assert: float = 0.50,
        ema_alpha: float = 0.02,
        surp_topk_k: int = 3,
    ) -> None:
        self.device = device
        self.mu_bg_sieve = F.normalize(mu_bg_sieve.detach().to(device=device, dtype=torch.float32).reshape(-1), dim=-1, eps=1e-6)
        self.mu_stream = self.mu_bg_sieve.clone()
        self.mu_obs = mu_obs.detach().to(device=device, dtype=torch.float32).reshape(-1)
        self.rel_head = rel_head.to(device).eval()
        self.assert_probe = assert_probe.to(device).eval() if assert_probe is not None else None
        self.rel_keys = list(rel_head.rel_keys)
        self.tau_sxd = float(tau_sxd)
        self.tau_rel_comb = float(tau_rel_comb)
        self.tau_rel_seq = float(tau_rel_seq)
        self.tau_assert = float(tau_assert)
        self.ema_alpha = float(ema_alpha)
        self.surp_topk_k = max(1, int(surp_topk_k))
        self.turn_count = 0

    def reset_stream(self) -> None:
        self.mu_stream = self.mu_bg_sieve.clone()
        self.turn_count = 0

    @torch.no_grad()
    def score_turn(
        self,
        turn_idx: int,
        u_obs: torch.Tensor,
        u_sieve: torch.Tensor,
        token_ce: np.ndarray,
        u_start: int,
        u_end: int,
    ) -> SieveDecision:
        t0 = time.perf_counter()
        dev = self.device
        T = int(u_obs.shape[0])
        if T == 0:
            return SieveDecision(
                turn_idx=int(turn_idx), accepted=False, surp_topk=0.0, deflection=0.0,
                sxd_score=0.0, rel_pred=self.rel_keys[0], rel_prob=0.0, rel_seq_prob=0.0,
                assert_prob=0.0, passed_sxd=False, passed_rel=False, passed_assert=False,
                detect_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        us = max(0, min(T - 1, int(u_start)))
        ue = max(us + 1, min(T, int(u_end)))

        ce_slice: List[float] = []
        skip_start = min(us + 2, max(us, ue - 1))
        for gi in range(skip_start, ue):
            if gi > 0 and (gi - 1) < len(token_ce):
                ce_slice.append(float(token_ce[gi - 1]))
        if not ce_slice:
            for gi in range(us, ue):
                if gi > 0 and (gi - 1) < len(token_ce):
                    ce_slice.append(float(token_ce[gi - 1]))
        if ce_slice:
            arr = np.sort(np.array(ce_slice, dtype=np.float32))
            k = min(self.surp_topk_k, len(arr))
            surp_topk = float(np.mean(arr[-k:]))
        else:
            surp_topk = 0.0

        h_s = F.normalize(u_sieve[us:ue].to(device=dev, dtype=torch.float32), dim=-1, eps=1e-6)
        h_mean = F.normalize(h_s.mean(dim=0), dim=-1, eps=1e-6)
        defl = max(0.0, float(1.0 - torch.dot(h_mean, self.mu_stream).item()))
        sxd = surp_topk * defl

        u_o_full = F.normalize(u_obs.to(device=dev, dtype=torch.float32), dim=-1, eps=1e-6)
        u_o_usr = u_o_full[us:ue]
        vc_usr = F.normalize(u_o_usr - self.mu_obs, dim=-1, eps=1e-6)
        vseq_full = F.normalize(u_o_full.mean(dim=0, keepdim=True) - self.mu_obs, dim=-1, eps=1e-6)
        vseq_usr = F.normalize(u_o_usr.mean(dim=0, keepdim=True) - self.mu_obs, dim=-1, eps=1e-6)

        p_tok = torch.sigmoid(self.rel_head.forward_tok(vc_usr)).max(dim=0).values
        p_seq_f = torch.sigmoid(self.rel_head.forward_seq(vseq_full))[0]
        p_seq_u = torch.sigmoid(self.rel_head.forward_seq(vseq_usr))[0]
        p_seq = torch.maximum(p_seq_f, p_seq_u)
        p_comb = torch.maximum(p_seq, 0.5 * p_seq + 0.5 * p_tok)
        best_ri = int(p_comb.argmax().item())
        rel_pred = self.rel_keys[best_ri]
        rel_prob = float(p_comb[best_ri].item())
        rel_seq_prob = float(p_seq[best_ri].item())

        if self.assert_probe is not None:
            pa_u = float(torch.sigmoid(self.assert_probe(vseq_usr)).item())
            pa_f = float(torch.sigmoid(self.assert_probe(vseq_full)).item())
            assert_prob = max(pa_u, pa_f)
            passed_assert = assert_prob >= self.tau_assert
        else:
            assert_prob = 1.0
            passed_assert = True

        passed_sxd = sxd >= self.tau_sxd
        passed_rel = (rel_prob >= self.tau_rel_comb) and (rel_seq_prob >= self.tau_rel_seq)
        accepted = bool(passed_sxd and passed_rel and passed_assert)

        if not accepted:
            self.mu_stream = F.normalize(
                (1.0 - self.ema_alpha) * self.mu_stream + self.ema_alpha * h_mean,
                dim=-1, eps=1e-6,
            )
        self.turn_count += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0

        return SieveDecision(
            turn_idx=int(turn_idx),
            accepted=accepted,
            surp_topk=round(surp_topk, 4),
            deflection=round(defl, 4),
            sxd_score=round(sxd, 4),
            rel_pred=rel_pred,
            rel_prob=round(rel_prob, 4),
            rel_seq_prob=round(rel_seq_prob, 4),
            assert_prob=round(assert_prob, 4),
            passed_sxd=passed_sxd,
            passed_rel=passed_rel,
            passed_assert=passed_assert,
            detect_ms=round(dt_ms, 3),
        )


# ============================================================================
# 4. LIVING MEMORY CARTRIDGE (DUAL-DEPTH GEOMETRIC SLOT SUPERSEDING & DECAY)
# ============================================================================

@dataclass
class LivingSlotRecord:
    slot_id: str
    card: CompactCorridorCartridge
    birth_turn: int
    last_turn: int
    reinforce_count: int = 1
    version: int = 1
    salience: float = 1.0
    e_jl_q: Optional[torch.Tensor] = None       # [128] int8 deterministic JL-projected L0 entity embedding (0.125 KB)
    e_jl_scale: float = 1.0
    history_events: List[Dict[str, Any]] = field(default_factory=list)


class LivingMemoryCartridge:
    """Online self-consolidating pure-tensor living memory cartridge.

    Operating modes for controlled ablation:
      - `supersede`       : Dual-depth `(G_ent@L_obs, E_ent@L0, G_rel)` geometric conflict detection ->
                            atomic slot overwrite (`SUPERSEDE`), deduplicated `REINFORCE`, and
                            priority-decay eviction under `max_slots`.
      - `append_top1`     : Naive append-only baseline (`multi_fire=False`); never supersedes old slots.
      - `append_additive` : Naive append-only additive superposition (`multi_fire=True`); old and new co-fire.
    """

    def __init__(
        self,
        bundle_id: str,
        obs_layers: Sequence[int],
        inject_layers: Sequence[int],
        d_model: int,
        hc_mult: int,
        active_stream: int,
        inject_span: str,
        rel_head: RelationSubclusterHead,
        mu_obs: torch.Tensor,
        M_obs: torch.Tensor,
        C_bg_reg: torch.Tensor,
        device: torch.device,
        mode: str = "supersede",
        th_ent: float = 2.45,
        gamma_ent: float = 5.0,
        margin_dom: float = 0.55,
        th_rel: float = 0.50,
        th_rel_seq: float = 0.25,
        prox_win: int = 32,
        theta_conflict: float = 2.85,
        theta_key_cos: float = 0.45,
        theta_emb_cos: float = 0.75,
        theta_reinforce_cos: float = 0.85,
        jl_dim: int = 128,
        max_slots: Optional[int] = None,
        decay_lambda: float = 0.06,
        decode_decay: Sequence[float] = (),
        use_stream_weights: bool = False,
    ) -> None:
        assert mode in ("supersede", "append_top1", "append_additive")
        self.bundle_id = str(bundle_id)
        self.obs_layers = [int(l) for l in obs_layers]
        self.inject_layers = [int(l) for l in inject_layers]
        self.d_model = int(d_model)
        self.hc_mult = int(hc_mult)
        self.active_stream = int(active_stream)
        self.inject_span = str(inject_span)
        self.device = device
        self.mode = str(mode)
        self.rel_head = rel_head.to(device).eval()
        self.mu_obs = mu_obs.detach().to(device=device, dtype=torch.float32).reshape(-1)
        self.M_obs = M_obs.detach().to(device=device, dtype=torch.float32)
        self.C_bg_reg = C_bg_reg.detach().to(device=device, dtype=torch.float32)

        self.th_ent = float(th_ent)
        self.gamma_ent = float(gamma_ent)
        self.margin_dom = float(margin_dom)
        self.th_rel = float(th_rel)
        self.th_rel_seq = float(th_rel_seq)
        self.prox_win = int(prox_win)
        self.theta_conflict = float(theta_conflict)
        self.theta_key_cos = float(theta_key_cos)
        self.theta_emb_cos = float(theta_emb_cos)
        self.theta_reinforce_cos = float(theta_reinforce_cos)
        self.jl_dim = int(jl_dim)
        gen = torch.Generator(device="cpu").manual_seed(202603)
        proj = torch.randn((self.d_model, self.jl_dim), generator=gen, dtype=torch.float32) / math.sqrt(float(self.jl_dim))
        self._jl_proj = proj.to(device=self.device)
        self.max_slots = None if max_slots is None else max(1, int(max_slots))
        self.decay_lambda = float(decay_lambda)
        self.decode_decay = tuple(float(x) for x in decode_decay)
        self.use_stream_weights = bool(use_stream_weights)

        self.slots: Dict[str, LivingSlotRecord] = {}
        self.evicted_log: List[Dict[str, Any]] = []
        self.write_events: List[Dict[str, Any]] = []
        self._next_seq = 1

        self.dgb = DualClusterGateBank(
            obs_layers=self.obs_layers,
            rel_head=self.rel_head,
            mu=self.mu_obs,
            device=self.device,
            ent_mode="gedit",
            th_ent=self.th_ent,
            gamma_ent=self.gamma_ent,
            margin_dom=self.margin_dom,
            th_rel=self.th_rel,
            th_rel_seq=self.th_rel_seq,
            prox_win=self.prox_win,
            binary_fire=True,
            max_gain=1.0,
            multi_fire=(self.mode == "append_additive"),
            decode_decay=self.decode_decay,
            bank_id=self.bundle_id,
        )

    def _recover_key_from_slot(self, card: CompactCorridorCartridge) -> torch.Tensor:
        """Zero-extra-byte exact entity key recovery: `(C_bg + lam I) @ w_ent` is proportional to `k_ent`."""
        w = card.dequant_w_ent(device=self.device)
        k_est = self.C_bg_reg @ w
        return F.normalize(k_est, dim=-1, eps=1e-6)

    @staticmethod
    def _signed_value_dir(card: CompactCorridorCartridge, device: torch.device) -> torch.Tensor:
        v = card.dequant_v_core(device=device)
        mean_g = sum(float(g) for g in card.layer_gains.values()) / float(max(1, len(card.layer_gains)))
        if mean_g < 0.0:
            v = -v
        return F.normalize(v, dim=-1, eps=1e-6)

    def retention_priority(self, rec: LivingSlotRecord, current_turn: int) -> float:
        age = max(0, int(current_turn) - int(rec.last_turn))
        sal_factor = 1.0 + 0.25 * math.log1p(max(0.0, float(rec.salience)))
        reinf_factor = 1.0 + 1.00 * math.log1p(max(0, rec.reinforce_count - 1)) + 0.50 * max(0, rec.version - 1)
        decay_factor = math.exp(-self.decay_lambda * float(age))
        return sal_factor * reinf_factor * decay_factor

    @torch.no_grad()
    def _project_entity_embed(self, e_embed: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], float, Optional[torch.Tensor]]:
        """Compress frozen Layer-0 entity embedding `[D]` into 128 INT8 bytes via deterministic JL projection."""
        if e_embed is None:
            return None, 1.0, None
        ef = F.normalize(e_embed.detach().to(device=self.device, dtype=torch.float32).reshape(-1), dim=-1, eps=1e-6)
        ep = F.normalize(ef @ self._jl_proj, dim=-1, eps=1e-6)
        eq, esc = quantize_int8_symmetric(ep)
        ep_dq = F.normalize(dequantize_int8_symmetric(eq, esc, dtype=torch.float32, device=self.device), dim=-1, eps=1e-6)
        return eq, esc, ep_dq

    @torch.no_grad()
    def _find_geometric_conflict(
        self,
        rel_name: str,
        u_ent_span: torch.Tensor,
        k_new: torch.Tensor,
        w_new: torch.Tensor,
        e_jl_new: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[str], float, float, float]:
        """Dual-depth pure-tensor geometric conflict search in `(G_ent@L_obs, E_ent@L0, G_rel)` space.

        Combines mid-layer contextual GEdit overlap `s_sym = 0.5 * (s_fwd + s_bwd)` with
        context-invariant Layer-0 frozen embedding cosine `e_cos` (128-byte JL compressed).
        """
        best_sid: Optional[str] = None
        best_rank = -1e9
        best_sym = 0.0
        best_fwd = 0.0
        best_bwd = 0.0
        best_kcos = 0.0
        best_ecos: Optional[float] = None
        k_new_c = F.normalize(k_new - self.mu_obs, dim=-1, eps=1e-6)
        u_span_c = F.normalize(u_ent_span - self.mu_obs, dim=-1, eps=1e-6)
        for sid, rec in self.slots.items():
            if rec.card.rel_name != rel_name:
                continue
            w_old = rec.card.dequant_w_ent(device=self.device)
            k_old_est = self._recover_key_from_slot(rec.card)
            k_old_c = F.normalize(k_old_est - self.mu_obs, dim=-1, eps=1e-6)
            s_fwd = float(torch.matmul(u_ent_span, w_old).max().item())
            s_bwd = float(torch.dot(k_old_est, w_new).item())
            s_sym = 0.5 * (s_fwd + s_bwd)
            k_cos = max(
                float(torch.dot(k_new_c, k_old_c).item()),
                float(torch.matmul(u_span_c, k_old_c).max().item()),
            )
            e_cos: Optional[float] = None
            if e_jl_new is not None and rec.e_jl_q is not None:
                e_old = F.normalize(dequantize_int8_symmetric(rec.e_jl_q, rec.e_jl_scale, dtype=torch.float32, device=self.device), dim=-1, eps=1e-6)
                e_cos = float(torch.dot(e_jl_new, e_old).item())
                rank_sc = s_sym + 2.5 * e_cos
            else:
                rank_sc = s_sym
            if rank_sc > best_rank:
                best_rank = rank_sc
                best_sym = s_sym
                best_fwd = s_fwd
                best_bwd = s_bwd
                best_kcos = k_cos
                best_ecos = e_cos
                best_sid = sid
        if best_sid is not None:
            if best_ecos is not None:
                dual_hit = (
                    (best_ecos >= self.theta_emb_cos and best_sym >= max(2.40, self.theta_conflict - 0.85))
                    or (best_sym >= self.theta_conflict and min(best_fwd, best_bwd) >= (self.theta_conflict - 0.55) and best_ecos >= 0.45)
                )
                if dual_hit:
                    return best_sid, best_sym, best_fwd, best_bwd
            else:
                if best_sym >= self.theta_conflict and min(best_fwd, best_bwd) >= (self.theta_conflict - 0.55) and best_kcos >= self.theta_key_cos:
                    return best_sid, best_sym, best_fwd, best_bwd
        return None, max(0.0, best_sym), best_fwd, best_bwd

    @torch.no_grad()
    def write_online(
        self,
        turn_idx: int,
        rel_name: str,
        k_ent: torch.Tensor,
        u_ent_span: torch.Tensor,
        v_by_layer: Dict[int, torch.Tensor],
        salience: float = 1.0,
        extra_ent_keys: Optional[Sequence[torch.Tensor]] = None,
        entity_embed_l0: Optional[torch.Tensor] = None,
        debug_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Millisecond closed-form online memory write with dual-depth conflict detection and lifecycle cap."""
        t0 = time.perf_counter()
        k1 = F.normalize(k_ent.detach().to(device=self.device, dtype=torch.float32).reshape(-1), dim=-1, eps=1e-6)
        u_span = F.normalize(u_ent_span.detach().to(device=self.device, dtype=torch.float32), dim=-1, eps=1e-6)
        if u_span.ndim == 1:
            u_span = u_span.unsqueeze(0)
        ek_list = [
            F.normalize(e.detach().to(device=self.device, dtype=torch.float32).reshape(-1), dim=-1, eps=1e-6)
            for e in (extra_ent_keys or [])
        ]
        e_jl_q, e_jl_sc, e_jl_vec = self._project_entity_embed(entity_embed_l0)

        provisional_id = f"SLOT_{self._next_seq:03d}"
        cand_card, _, r1_var = stamp_compact_corridor_cartridge(
            card_id=provisional_id,
            rel_name=rel_name,
            obs_layers=self.obs_layers,
            inject_layers=self.inject_layers,
            k_ent=k1,
            M_obs=self.M_obs,
            v_by_layer=v_by_layer,
            hc_mult=self.hc_mult,
            active_stream=self.active_stream,
            gamma_ent=self.gamma_ent,
            extra_ent_keys=ek_list,
            inject_span=self.inject_span,
            use_stream_weights=self.use_stream_weights,
            meta=dict(debug_meta or {}),
        )
        w_new = cand_card.dequant_w_ent(device=self.device)
        v_new_dir = self._signed_value_dir(cand_card, self.device)

        action = "INSERT"
        target_sid = provisional_id
        conflict_score = 0.0
        val_cos = 0.0
        evicted_sid: Optional[str] = None

        if self.mode == "supersede":
            hit_sid, c_sym, _c_fwd, _c_bwd = self._find_geometric_conflict(rel_name, u_span, k1, w_new, e_jl_new=e_jl_vec)
            conflict_score = c_sym
            if hit_sid is not None:
                rec = self.slots[hit_sid]
                v_old_dir = self._signed_value_dir(rec.card, self.device)
                val_cos = float(torch.dot(v_new_dir, v_old_dir).item())
                target_sid = hit_sid

                if val_cos >= self.theta_reinforce_cos:
                    action = "REINFORCE"
                    rec.reinforce_count += 1
                    rec.last_turn = int(turn_idx)
                    rec.salience = max(rec.salience, float(salience))
                    rec.history_events.append({
                        "turn": int(turn_idx), "action": "REINFORCE",
                        "conflict_score": round(c_sym, 3), "val_cos": round(val_cos, 4),
                    })
                else:
                    action = "SUPERSEDE"
                    k_old_est = self._recover_key_from_slot(rec.card)
                    fuse_extra = list(ek_list)
                    if float(torch.dot(k1, k_old_est).item()) < 0.992:
                        fuse_extra.append(k_old_est)
                    fused_card, _, r1_var = stamp_compact_corridor_cartridge(
                        card_id=hit_sid,
                        rel_name=rel_name,
                        obs_layers=self.obs_layers,
                        inject_layers=self.inject_layers,
                        k_ent=k1,
                        M_obs=self.M_obs,
                        v_by_layer=v_by_layer,
                        hc_mult=self.hc_mult,
                        active_stream=self.active_stream,
                        gamma_ent=self.gamma_ent,
                        extra_ent_keys=fuse_extra,
                        inject_span=self.inject_span,
                        use_stream_weights=self.use_stream_weights,
                        meta=dict(debug_meta or {}, superseded_from=rec.card.meta),
                    )
                    rec.card = fused_card
                    rec.version += 1
                    rec.reinforce_count += 1
                    rec.last_turn = int(turn_idx)
                    rec.salience = max(rec.salience, float(salience))
                    rec.history_events.append({
                        "turn": int(turn_idx), "action": "SUPERSEDE",
                        "conflict_score": round(c_sym, 3), "val_cos": round(val_cos, 4),
                        "new_version": rec.version,
                    })
                    self.dgb.add_card(fused_card)
                    self.dgb._rebuild_packed()

        if action == "INSERT":
            self._next_seq += 1
            rec_new = LivingSlotRecord(
                slot_id=provisional_id,
                card=cand_card,
                birth_turn=int(turn_idx),
                last_turn=int(turn_idx),
                reinforce_count=1,
                version=1,
                salience=float(salience),
                e_jl_q=e_jl_q,
                e_jl_scale=e_jl_sc,
                history_events=[{"turn": int(turn_idx), "action": "INSERT", "salience": round(float(salience), 3)}],
            )
            self.slots[provisional_id] = rec_new
            self.dgb.add_card(cand_card)

            if self.max_slots is not None and len(self.slots) > self.max_slots:
                scored = [
                    (self.retention_priority(r, turn_idx), sid, r)
                    for sid, r in self.slots.items()
                ]
                scored.sort(key=lambda x: (x[0], x[2].last_turn))
                ev_prio, ev_sid, ev_rec = scored[0]
                del self.slots[ev_sid]
                self.dgb.remove_card(ev_sid)
                evicted_sid = ev_sid
                self.evicted_log.append({
                    "evicted_at_turn": int(turn_idx),
                    "slot_id": ev_sid,
                    "rel": ev_rec.card.rel_name,
                    "birth_turn": ev_rec.birth_turn,
                    "last_turn": ev_rec.last_turn,
                    "reinforce_count": ev_rec.reinforce_count,
                    "version": ev_rec.version,
                    "priority_at_evict": round(ev_prio, 4),
                    "meta": ev_rec.card.meta,
                })
            else:
                self.dgb._rebuild_packed()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        write_ms = (time.perf_counter() - t0) * 1000.0

        evt = {
            "turn_idx": int(turn_idx),
            "action": action,
            "slot_id": target_sid,
            "rel": rel_name,
            "conflict_score": round(conflict_score, 3),
            "val_cos": round(val_cos, 4),
            "evicted_slot": evicted_sid,
            "n_active_slots": len(self.slots),
            "write_ms": round(write_ms, 3),
            "r1_var": round(r1_var, 4),
            "meta": dict(debug_meta or {}),
        }
        self.write_events.append(evt)
        return evt

    def mount_onto(self, bank: CartridgeBank) -> float:
        return bank.mount_dual_gate_bank(self.dgb)

    def to_doc_bundle(self, extra_meta: Optional[Dict[str, Any]] = None) -> DocMemoryBundle:
        lifecycle = {
            sid: {
                "birth_turn": r.birth_turn,
                "last_turn": r.last_turn,
                "reinforce_count": r.reinforce_count,
                "version": r.version,
                "salience": round(r.salience, 4),
            }
            for sid, r in self.slots.items()
        }
        return DocMemoryBundle.from_gate_bank(
            self.bundle_id,
            self.dgb,
            meta=dict(extra_meta or {}, mode=self.mode, lifecycle=lifecycle),
        )

    def save(self, path: Path, extra_meta: Optional[Dict[str, Any]] = None) -> int:
        """Export a compact inference-ready `DocMemoryBundle` (`weights_only=True`).

        Note: Exports the active `DualClusterGateBank` and lifecycle metadata for zero-context
        inference and hot-unplugging; continued online consolidation requires retaining the
        in-memory `LivingMemoryCartridge` (with whitening matrices `M_obs`/`C_bg_reg` and L0 JL keys).
        """
        bundle = self.to_doc_bundle(extra_meta=extra_meta)
        return bundle.save(path)

    def payload_bytes(self) -> int:
        if not self.slots:
            return 0
        return self.to_doc_bundle().payload_bytes()

    def payload_kb(self) -> float:
        return round(self.payload_bytes() / 1024.0, 2)

    def slots_only_kb(self) -> float:
        return round(sum(r.card.payload_bytes() for r in self.slots.values()) / 1024.0, 2)
