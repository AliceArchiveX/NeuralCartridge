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
    dequantize_int8_per_row,
    dequantize_int8_symmetric,
    find_entity_span_indices,
    quantize_int8_per_row,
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
    "where", "when", "while", "since", "because", "then", "than", "both",
    "all", "any", "some", "each", "own", "same", "other", "another",
}

# Minimal universal conversational polite-closing and calendar-time words (strictly zero domain/benchmark nouns).
_ENGLISH_DISCOURSE_STOPWORDS = {
    "please", "thanks", "thank", "thx", "remember", "note", "fyi", "btw",
    "okay", "ok", "sure", "alright", "anyway", "sorry", "hey", "hi", "hello",
    "keep", "mind", "know", "today", "yesterday", "tomorrow", "tonight",
    "morning", "afternoon", "evening", "week", "weeks", "month", "months",
    "year", "years", "day", "days", "earlier", "later", "ago", "soon",
    "currently", "nowadays", "already", "again",
}

# Universal Chinese grammatical particles, pronouns, time words, and polite closings (zero domain nouns).
_CHINESE_STOPWORDS = {
    "的", "了", "是", "在", "把", "将", "被", "给", "到", "到了", "为", "成", "成了",
    "改", "改成", "改成了", "换", "换成", "换成了", "调整", "调整为", "定在", "定在了",
    "搬", "搬到", "搬到了", "搬去", "搬去了", "和", "与", "跟", "也", "都", "就", "才",
    "已", "已经", "刚", "刚刚", "最近", "现在", "目前", "最新", "以后", "今后", "这周",
    "本周", "上周", "下周", "今天", "昨天", "明天", "今年", "去年", "顺便", "对了", "其实",
    "另外", "关于", "麻烦", "帮我", "请", "记住", "记一下", "记一下吧", "一下", "一下吧",
    "吧", "呢", "啊", "吗", "哦", "谢谢", "感谢", "知道", "注意", "说", "说一下", "告诉你",
    "同步", "同步给你", "你", "我", "他", "她", "它", "我们", "你们", "他们", "这个", "那个",
    "这", "那", "个", "来", "去", "做", "担任", "负责", "接手", "接手了", "管理", "领导",
    "带领", "新", "新的", "安排", "确认", "通知", "提醒", "消息", "情况", "事情", "这里",
    "那里", "这边", "那边", "还是", "依然", "仍然", "一直", "本来", "原来", "之前", "以前",
    "后来", "如今", "联系", "更新", "公布", "批复", "留意", "存档", "一声",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


# 100% Entity-Disjoint, Value-Disjoint, Template-Disjoint Generic Bilingual Training Bank
# for the lightweight INT8 `ValueRoleProbe` (zero overlap with exp18, freeform, or Studio tests).
GENERIC_VALUE_ROLE_TRAIN_BANK: List[Tuple[str, str, str, str]] = [
    # --- project_codename (trailing, trailing-polite, mid-sentence, fronted, ZH) ---
    ("Module Willow uses the internal codename Falcon.", "Willow", "Falcon", "project_codename"),
    ("We registered Prism as the call sign for Probe Sequoia, please keep that in mind.", "Sequoia", "Prism", "project_codename"),
    ("Vortex is the new secret alias chosen for Venture Redwood this month.", "Redwood", "Vortex", "project_codename"),
    ("Engineering renamed Tooling Cedar to use the codename Osprey, thanks!", "Cedar", "Osprey", "project_codename"),
    ("By the way, Beacon became the operational codename for Vessel Alder yesterday.", "Alder", "Beacon", "project_codename"),
    ("Just FYI, we switched Subsystem Spruce over to codename Quartz last week.", "Spruce", "Quartz", "project_codename"),
    ("对了，晨曦计划的内部代号已经改成了破晓，麻烦帮我记一下。", "晨曦", "破晓", "project_codename"),
    ("凌云是寒梅项目最新的内部代号，顺便告诉你一声。", "寒梅", "凌云", "project_codename"),
    # --- location_city (trailing, trailing-polite, mid-sentence, fronted, ZH) ---
    ("Studio Alder moved its main branch to Portland.", "Alder", "Portland", "location_city"),
    ("We relocated Office Birch to Zurich, please remember that.", "Birch", "Zurich", "location_city"),
    ("Osaka is where Division Maple opened its regional headquarters this spring.", "Maple", "Osaka", "location_city"),
    ("My colleague Sam settled down in Dublin earlier this year, just so you know.", "Sam", "Dublin", "location_city"),
    ("Earlier this quarter, Branch Cypress shifted operations to Lisbon for client work.", "Cypress", "Lisbon", "location_city"),
    ("Munich serves as the hub city for Workshop Larch nowadays, thanks.", "Larch", "Munich", "location_city"),
    ("顺便说一下，青松工作室最近把总部搬到了成都，请记住。", "青松", "成都", "location_city"),
    ("苏州现在是松涛实验室的新驻地城市，麻烦记一下吧。", "松涛", "苏州", "location_city"),
    # --- chief_lead (trailing, trailing-polite, mid-sentence, fronted, ZH) ---
    ("The engineering director leading Division Maple is Alice.", "Maple", "Alice", "chief_lead"),
    ("By the way, David took over Squad Cedar this week.", "Cedar", "David", "chief_lead"),
    ("Management appointed Chen to direct Group Juniper, please note that.", "Juniper", "Chen", "chief_lead"),
    ("Hannah now leads architecture for Platform Aspen after the reorg.", "Aspen", "Hannah", "chief_lead"),
    ("Our board selected Patel as the chief architect of Wing Cypress, thanks!", "Cypress", "Patel", "chief_lead"),
    ("Since Monday, Lucas has overseen all firmware work at Venture Redwood.", "Redwood", "Lucas", "chief_lead"),
    ("最新安排是王芳来负责海鸥平台的整体架构，这周刚公布。", "海鸥", "王芳", "chief_lead"),
    ("林涛刚刚接手了赤道系统的首席负责人职务，帮我记一下。", "赤道", "林涛", "chief_lead"),
    # --- annual_budget (trailing, trailing-polite, mid-sentence, fronted, ZH) ---
    ("The yearly operating grant cap for Division Larch stands at Twelve.", "Larch", "Twelve", "annual_budget"),
    ("Treasury set aside Fifty million for Grant Juniper this fiscal cycle, please note.", "Juniper", "Fifty", "annual_budget"),
    ("Eighteen is the updated yearly budget in millions for Wing Cypress.", "Cypress", "Eighteen", "annual_budget"),
    ("Finance raised the yearly funding cap of Venture Redwood to Eleven million, thanks.", "Redwood", "Eleven", "annual_budget"),
    ("Earlier today, executives ratified Fifteen million for Module Willow next year.", "Willow", "Fifteen", "annual_budget"),
    ("Fourteen million covers the revised annual allowance for Squad Cedar, just FYI.", "Cedar", "Fourteen", "annual_budget"),
    ("财务刚批复，飞燕项目的年度预算调整为十五百万，麻烦更新。", "飞燕", "十五", "annual_budget"),
    ("十八百万是赤道计划最新批复的年度预算，顺便同步给你。", "赤道", "十八", "annual_budget"),
    # --- primary_stack (trailing, trailing-polite, mid-sentence, fronted, ZH) ---
    ("The primary programming language powering Toolkit Aspen is Python.", "Aspen", "Python", "primary_stack"),
    ("Developers migrated Service Birch over to Kotlin, please remember that.", "Birch", "Kotlin", "primary_stack"),
    ("Go powers the backend runtime of Subsystem Spruce nowadays, just FYI.", "Spruce", "Go", "primary_stack"),
    ("Our engineers rebuilt Module Willow using Julia last month for speed.", "Willow", "Julia", "primary_stack"),
    ("TypeScript became the core language behind Portal Alder this quarter, thanks.", "Alder", "TypeScript", "primary_stack"),
    ("Actually, Firmware Larch runs primarily on Zig for low latency.", "Larch", "Zig", "primary_stack"),
    ("工程组已经把海鸥系统的主力编程语言换成了Python，顺便同步给你。", "海鸥", "Python", "primary_stack"),
    ("Kotlin现在是飞燕平台的核心开发语言，麻烦帮我记住。", "飞燕", "Kotlin", "primary_stack"),
    # --- host_country (trailing, trailing-polite, mid-sentence, fronted, ZH) ---
    ("The partner host country administering Outpost Spruce is Norway.", "Spruce", "Norway", "host_country"),
    ("My former advisor Owen originally hails from Chile, please remember that.", "Owen", "Chile", "host_country"),
    ("Sweden serves as the diplomatic host nation for Station Willow nowadays.", "Willow", "Sweden", "host_country"),
    ("Earlier this month, Poland signed the treaty hosting Beacon Birch.", "Birch", "Poland", "host_country"),
    ("Austria sponsors and operates Relay Sequoia across the alpine network, thanks.", "Sequoia", "Austria", "host_country"),
    ("By the way, my classmate Nora grew up in Greece before university.", "Nora", "Greece", "host_country"),
    ("档案同步：远航观测站的合作主办国家定在了德国，麻烦记一下。", "远航", "德国", "host_country"),
    ("瑞典现在担任寒梅观测站的合作主办国家，顺便告诉你。", "寒梅", "瑞典", "host_country"),
]


class ValueRoleProbe(nn.Module):
    """Lightweight INT8-quantizable white-box probe on centered `u_obs` separating
    Entity tokens, Relation-conditioned Value tokens, and Background/Filler tokens."""

    def __init__(self, d_model: int, rel_keys: Sequence[str], proj_dim: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rel_keys = list(rel_keys)
        self.proj_dim = int(proj_dim)
        self.proj = nn.Linear(self.d_model, self.proj_dim)
        self.ent_head = nn.Linear(self.proj_dim, 1)
        self.val_gen_head = nn.Linear(self.proj_dim, 1)
        self.val_rel_head = nn.Linear(self.proj_dim, len(self.rel_keys))
        nn.init.normal_(self.proj.weight, std=0.03)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.ent_head.weight, std=0.05)
        nn.init.zeros_(self.ent_head.bias)
        nn.init.normal_(self.val_gen_head.weight, std=0.05)
        nn.init.zeros_(self.val_gen_head.bias)
        nn.init.normal_(self.val_rel_head.weight, std=0.05)
        nn.init.zeros_(self.val_rel_head.bias)

    def forward(self, vc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.silu(self.proj(vc))
        ent_lg = self.ent_head(h).squeeze(-1)
        val_gen_lg = self.val_gen_head(h).squeeze(-1)
        val_rel_lg = self.val_rel_head(h)
        return ent_lg, val_gen_lg, val_rel_lg

    @torch.no_grad()
    def predict_probs(self, vc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        el, vgl, vrl = self.forward(vc)
        return torch.sigmoid(el), torch.sigmoid(vgl), torch.sigmoid(vrl)

    def export_quantized_state(self) -> Dict[str, Any]:
        tensors: Dict[str, torch.Tensor] = {}
        for name, mod in (
            ("proj", self.proj),
            ("ent", self.ent_head),
            ("vgen", self.val_gen_head),
            ("vrel", self.val_rel_head),
        ):
            wq, ws = quantize_int8_per_row(mod.weight.detach().cpu())
            tensors[f"{name}_wq"] = wq.to(torch.int8)
            tensors[f"{name}_ws"] = ws.to(torch.float16)
            tensors[f"{name}_b"] = mod.bias.detach().cpu().to(torch.float16)
        return {
            "type": "ValueRoleProbe_INT8",
            "d_model": self.d_model,
            "proj_dim": self.proj_dim,
            "rel_keys": list(self.rel_keys),
            "tensors": tensors,
        }

    @classmethod
    def from_quantized_state(cls, st: Dict[str, Any], device: Optional[torch.device] = None) -> "ValueRoleProbe":
        obj = cls(int(st["d_model"]), list(st["rel_keys"]), proj_dim=int(st["proj_dim"]))
        tensors = st["tensors"]
        with torch.no_grad():
            for name, mod in (
                ("proj", obj.proj),
                ("ent", obj.ent_head),
                ("vgen", obj.val_gen_head),
                ("vrel", obj.val_rel_head),
            ):
                w = dequantize_int8_per_row(tensors[f"{name}_wq"], tensors[f"{name}_ws"].float(), dtype=torch.float32)
                mod.weight.copy_(w)
                mod.bias.copy_(tensors[f"{name}_b"].float())
        if device is not None:
            obj.to(device)
        obj.eval()
        return obj

    def payload_bytes(self) -> int:
        st = self.export_quantized_state()
        return sum(int(t.numel() * t.element_size()) for t in st["tensors"].values())


def train_value_role_probe(
    samples: Sequence[Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int], str]],
    rel_keys: Sequence[str],
    mu_obs: torch.Tensor,
    extra_neg_toks: Optional[torch.Tensor] = None,
    proj_dim: int = 16,
    steps: int = 460,
    lr: float = 9e-3,
    wd: float = 2.0e-2,
    noise_std: float = 0.02,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> Tuple[ValueRoleProbe, Dict[str, Any]]:
    """Train 100% entity-disjoint INT8 `ValueRoleProbe` on generic de-lexicalized sentences.

    Each item in `samples` is `(u_obs_usr [T_usr, D], (e0_rel, e1_rel), (v0_rel, v1_rel), rel_name)`
    where spans are 0-indexed inclusive indices relative to `u_obs_usr`.
    """
    torch.manual_seed(seed)
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    mu_d = mu_obs.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    rk_list = list(rel_keys)
    rk_to_i = {rk: i for i, rk in enumerate(rk_list)}
    R = len(rk_list)

    x_chunks: List[torch.Tensor] = []
    y_ent_chunks: List[torch.Tensor] = []
    y_vgen_chunks: List[torch.Tensor] = []
    y_vrel_chunks: List[torch.Tensor] = []

    for u_usr, (e0, e1), (v0, v1), rel_name in samples:
        u_f = F.normalize(u_usr.detach().to(device=dev, dtype=torch.float32), dim=-1, eps=1e-6)
        T_u = int(u_f.shape[0])
        if T_u == 0 or rel_name not in rk_to_i:
            continue
        ri = rk_to_i[rel_name]
        vc = F.normalize(u_f - mu_d, dim=-1, eps=1e-6)
        ye = torch.zeros((T_u,), device=dev, dtype=torch.float32)
        yvg = torch.zeros((T_u,), device=dev, dtype=torch.float32)
        yvr = torch.zeros((T_u, R), device=dev, dtype=torch.float32)

        ea = max(0, min(T_u - 1, int(e0)))
        eb = max(ea, min(T_u - 1, int(e1)))
        va = max(0, min(T_u - 1, int(v0)))
        vb = max(va, min(T_u - 1, int(v1)))
        ye[ea : eb + 1] = 1.0
        yvg[va : vb + 1] = 1.0
        yvr[va : vb + 1, ri] = 1.0

        x_chunks.append(vc)
        y_ent_chunks.append(ye)
        y_vgen_chunks.append(yvg)
        y_vrel_chunks.append(yvr)

    if extra_neg_toks is not None and extra_neg_toks.numel() > 0:
        un = F.normalize(extra_neg_toks.detach().to(device=dev, dtype=torch.float32), dim=-1, eps=1e-6)
        vcn = F.normalize(un - mu_d, dim=-1, eps=1e-6)
        Nn = int(vcn.shape[0])
        x_chunks.append(vcn)
        y_ent_chunks.append(torch.zeros((Nn,), device=dev, dtype=torch.float32))
        y_vgen_chunks.append(torch.zeros((Nn,), device=dev, dtype=torch.float32))
        y_vrel_chunks.append(torch.zeros((Nn, R), device=dev, dtype=torch.float32))

    X = torch.cat(x_chunks, dim=0)
    Y_ent = torch.cat(y_ent_chunks, dim=0)
    Y_vgen = torch.cat(y_vgen_chunks, dim=0)
    Y_vrel = torch.cat(y_vrel_chunks, dim=0)

    pw_ent = torch.tensor(max(1.0, float((Y_ent < 0.5).sum().item()) / max(1.0, float((Y_ent > 0.5).sum().item()))), device=dev).clamp_max(12.0)
    pw_vg = torch.tensor(max(1.0, float((Y_vgen < 0.5).sum().item()) / max(1.0, float((Y_vgen > 0.5).sum().item()))), device=dev).clamp_max(12.0)
    pw_vr = torch.tensor(
        [
            min(24.0, max(1.0, float((Y_vrel[:, r] < 0.5).sum().item()) / max(1.0, float((Y_vrel[:, r] > 0.5).sum().item()))))
            for r in range(R)
        ],
        device=dev,
        dtype=torch.float32,
    )

    probe = ValueRoleProbe(int(mu_d.numel()), rk_list, proj_dim=proj_dim).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    t0 = time.perf_counter()

    m_ent_pos = Y_ent > 0.5
    m_ent_neg = ~m_ent_pos
    m_vg_pos = Y_vgen > 0.5
    m_vg_neg = ~m_vg_pos
    rel_pos_masks = [Y_vrel[:, r] > 0.5 for r in range(R)]
    rel_neg_masks = [~m for m in rel_pos_masks]

    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        x_in = F.normalize(X + torch.randn_like(X) * noise_std, dim=-1, eps=1e-6) if noise_std > 0 else X
        el, vgl, vrl = probe(x_in)

        l_ent = F.binary_cross_entropy_with_logits(el, Y_ent, pos_weight=pw_ent)
        l_vg = F.binary_cross_entropy_with_logits(vgl, Y_vgen, pos_weight=pw_vg)
        l_vr = F.binary_cross_entropy_with_logits(vrl, Y_vrel, pos_weight=pw_vr)

        wm_e = wise_margin_loss(el[m_ent_pos], el[m_ent_neg], alpha_neg=-2.0, beta_pos=2.0, gamma_gap=3.5)
        wm_vg = wise_margin_loss(vgl[m_vg_pos], vgl[m_vg_neg], alpha_neg=-2.0, beta_pos=2.0, gamma_gap=3.5)
        wm_vr = sum(
            wise_margin_loss(vrl[rel_pos_masks[r], r], vrl[rel_neg_masks[r], r], alpha_neg=-2.2, beta_pos=2.2, gamma_gap=3.8)
            for r in range(R)
            if rel_pos_masks[r].any()
        ) / float(max(1, R))

        loss = l_ent + l_vg + 1.35 * l_vr + 0.30 * wm_e + 0.30 * wm_vg + 0.40 * wm_vr
        loss.backward()
        opt.step()

    probe = ValueRoleProbe.from_quantized_state(probe.export_quantized_state(), device=dev)
    with torch.no_grad():
        pe, pvg, pvr = probe.predict_probs(X)
        vr_pos_min = min(float(pvr[rel_pos_masks[r], r].min().item()) for r in range(R) if rel_pos_masks[r].any())
        vr_neg_max = max(float(pvr[rel_neg_masks[r], r].max().item()) for r in range(R) if rel_neg_masks[r].any())
    stats = {
        "train_sec": round(time.perf_counter() - t0, 3),
        "n_train_sentences": len(samples),
        "n_train_tokens": int(X.shape[0]),
        "proj_dim": int(proj_dim),
        "ent_pos_min": round(float(pe[m_ent_pos].min().item()), 4),
        "ent_neg_max": round(float(pe[m_ent_neg].max().item()), 4),
        "vgen_pos_min": round(float(pvg[m_vg_pos].min().item()), 4),
        "vgen_neg_max": round(float(pvg[m_vg_neg].max().item()), 4),
        "vrel_pos_min": round(vr_pos_min, 4),
        "vrel_neg_max": round(vr_neg_max, 4),
        "payload_kb": round(probe.payload_bytes() / 1024.0, 2),
    }
    return probe, stats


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


def _legacy_trailing_extract_entity_and_target(
    pieces: Sequence[str],
    text: str,
    per_tok_ce: np.ndarray,
    lo: int,
    hi: int,
) -> Tuple[int, int, str, str]:
    """Original v3.0 trailing-word baseline (`words[-1]`) kept strictly for controlled ablation."""
    n_t = len(pieces)
    clean = text.strip().rstrip(".!?。！？")
    words = clean.split()
    target_word = words[-1].strip(",;:\"'().!?，。！？；：") if words else "unknown"

    tgt_clean = target_word.lower()
    tgt_lo = max(lo + 1, hi - 1)
    acc_buf = ""
    matched_any = False
    for ti in range(hi - 1, lo, -1):
        p_raw = pieces[ti]
        p_strip = p_raw.strip(" .,;:!?\"'()，。！？；：")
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
            best_w = max(enumerate(best_ph), key=lambda pair: (round(pair[1][4], 3), pair[0]))[1]
        else:
            best_w = best_ph[0]
        e0, e1, ent_piece = best_w[0], best_w[1], best_w[2]
    else:
        e0 = max(lo, min(n_t - 1, s_lo))
        e1 = e0
        ent_piece = pieces[e0].strip() or "entity"
    return e0, e1, ent_piece, target_word


@dataclass
class _CandidateSpan:
    t0: int
    t1: int
    text: str
    ce_max: float
    ce_sum: float
    is_cjk: bool
    is_mid_cap: bool
    is_any_cap: bool
    is_pure_digit: bool
    after_hyphen: bool
    phrase_id: int = -1
    in_cjk_pair: bool = False


def _build_freeform_candidates(
    pieces: Sequence[str],
    per_tok_ce: np.ndarray,
    lo: int,
    hi: int,
) -> List[_CandidateSpan]:
    """Build language-aware content spans across `[lo, hi)` excluding punctuation,
    standard grammatical stopwords, and universal polite/time closing markers."""
    punct_re = re.compile(r"^[\s\-.,;:!?\"'()\[\]{}，。！？；：、“”‘’（）【】《》/\\]+$")
    cands: List[_CandidateSpan] = []
    cjk_singles: List[Tuple[int, str, float]] = []

    i = lo
    while i < hi:
        p = pieces[i]
        if not p.strip() or punct_re.match(p):
            i += 1
            continue

        if has_cjk(p):
            raw_s = p.strip(" \t\r\n.,;:!?\"'()[]{}，。！？；：、“”‘’（）【】《》-")
            if raw_s.startswith("的") and len(raw_s) >= 2:
                raw_s = raw_s[1:]
            if raw_s.endswith("的") and len(raw_s) >= 2:
                raw_s = raw_s[:-1]
            if raw_s and raw_s not in _CHINESE_STOPWORDS:
                ce_v = float(per_tok_ce[i])
                cands.append(_CandidateSpan(
                    t0=i, t1=i, text=raw_s, ce_max=ce_v, ce_sum=ce_v,
                    is_cjk=True, is_mid_cap=False, is_any_cap=False,
                    is_pure_digit=False, after_hyphen=False, phrase_id=-1,
                ))
                if len(raw_s) == 1 and re.fullmatch(r"[\u4e00-\u9fff]", raw_s):
                    cjk_singles.append((i, raw_s, ce_v))
            i += 1
            continue

        # Latin / alphanumeric BPE word assembly
        w0 = i
        w1 = i
        while (w1 + 1) < hi:
            nxt = pieces[w1 + 1]
            if not nxt or nxt[0].isspace() or has_cjk(nxt) or re.match(r"[\-.,;:!?\"'()，。！？；：、/\\]", nxt):
                break
            w1 += 1
        w_str = "".join(pieces[w0 : w1 + 1]).strip(" .,;:!?\"'()-，。！？；：、")
        w_low = w_str.lower()
        if w_str and (w_low not in _ENGLISH_STOPWORDS) and (w_low not in _ENGLISH_DISCOURSE_STOPWORDS):
            prev_txt = "".join(pieces[lo:w0]).rstrip()
            at_sent_start = (w0 == lo) or (not prev_txt) or (prev_txt[-1] in ".!?:\n。！？：")
            is_any_cap = bool(w_str[0].isupper())
            is_mid_cap = is_any_cap and (not at_sent_start)
            is_pure_digit = bool(re.fullmatch(r"\d+(?:\.\d+)?", w_str))
            after_hyphen = (w0 > lo) and pieces[w0 - 1].rstrip().endswith("-")
            ce_max = float(per_tok_ce[w0 : w1 + 1].max())
            ce_sum = float(per_tok_ce[w0 : w1 + 1].sum())
            cands.append(_CandidateSpan(
                t0=w0, t1=w1, text=w_str, ce_max=ce_max, ce_sum=ce_sum,
                is_cjk=False, is_mid_cap=is_mid_cap, is_any_cap=is_any_cap,
                is_pure_digit=is_pure_digit, after_hyphen=after_hyphen, phrase_id=-1,
            ))
        i = w1 + 1

    # Reconstruct 2-char CJK proper names/codenames split by BPE into consecutive 1-char tokens.
    paired_cjk_toks = set()
    for idx_a in range(len(cjk_singles) - 1):
        ta, sa, cea = cjk_singles[idx_a]
        tb, sb, ceb = cjk_singles[idx_a + 1]
        if tb == ta + 1:
            comb = sa + sb
            if comb not in _CHINESE_STOPWORDS:
                paired_cjk_toks.add(ta)
                paired_cjk_toks.add(tb)
                cands.append(_CandidateSpan(
                    t0=ta, t1=tb, text=comb, ce_max=max(cea, ceb), ce_sum=cea + ceb,
                    is_cjk=True, is_mid_cap=False, is_any_cap=False,
                    is_pure_digit=False, after_hyphen=False, phrase_id=-1,
                    in_cjk_pair=False,
                ))
    for c in cands:
        if c.is_cjk and c.t0 == c.t1 and len(c.text) == 1 and c.t0 in paired_cjk_toks:
            c.in_cjk_pair = True

    # Group strictly adjacent Title-Case Latin words into shared phrase IDs (e.g., "Project Kestrel")
    # so the container word of an entity phrase is never mistakenly paired as the target value,
    # while distinct proper nouns separated by prepositions ("Zenith to Project Valkyrie") stay separate.
    latin_cands = [c for c in cands if not c.is_cjk]
    cur_pid = 0
    for idx, c in enumerate(latin_cands):
        if idx > 0:
            prev = latin_cands[idx - 1]
            gap_txt = "".join(pieces[prev.t1 + 1 : c.t0])
            if (
                c.is_any_cap
                and prev.is_any_cap
                and (c.t0 == prev.t1 + 1)
                and (not gap_txt.strip())
            ):
                if prev.phrase_id < 0:
                    cur_pid += 1
                    prev.phrase_id = cur_pid
                c.phrase_id = prev.phrase_id

    return cands


@torch.no_grad()
def whitebox_extract_entity_and_target_detailed(
    tok: Any,
    text: str,
    ids: Sequence[int],
    token_ce: np.ndarray,
    u_start: int = 0,
    u_end: Optional[int] = None,
    u_obs: Optional[torch.Tensor] = None,
    mu_obs: Optional[torch.Tensor] = None,
    value_probe: Optional[ValueRoleProbe] = None,
    rel_name: Optional[str] = None,
    legacy_trailing_target: bool = False,
) -> Tuple[int, int, str, int, int, str, Dict[str, Any]]:
    """Pure-whitebox free-form Entity + Value extractor using single-forward token surprisal
    (`token_ce`) and optional INT8 `ValueRoleProbe` over centered `u_obs`.

    Supports free English word order (trailing polite remarks, mid-sentence values, fronted values)
    and basic Chinese declarative statements with zero domain regex and zero GT lookup.
    """
    n_t = len(ids)
    if n_t == 0:
        return 0, 0, "entity", 0, 0, "unknown", {"mode": "empty"}
    lo = max(0, min(n_t - 1, int(u_start)))
    hi = n_t if u_end is None else max(lo + 1, min(n_t, int(u_end)))
    pieces = [tok.decode([int(tid)], skip_special_tokens=True) for tid in ids]

    per_tok_ce = np.zeros((n_t,), dtype=np.float32)
    for i in range(1, n_t):
        if (i - 1) < len(token_ce):
            per_tok_ce[i] = float(token_ce[i - 1])

    if legacy_trailing_target:
        e0, e1, ent_p, tgt_w = _legacy_trailing_extract_entity_and_target(pieces, text, per_tok_ce, lo, hi)
        return e0, e1, ent_p, max(lo, hi - 1), max(lo, hi - 1), tgt_w, {"mode": "legacy_trailing"}

    cands = _build_freeform_candidates(pieces, per_tok_ce, lo, hi)
    if not cands:
        e0 = max(lo, min(n_t - 1, lo))
        v0 = max(lo, min(n_t - 1, hi - 1))
        return e0, e0, (pieces[e0].strip() or "entity"), v0, v0, (pieces[v0].strip() or "unknown"), {"mode": "fallback_empty"}

    use_probe = (
        value_probe is not None
        and u_obs is not None
        and mu_obs is not None
        and int(u_obs.shape[0]) >= hi
    )
    pe_arr: Optional[np.ndarray] = None
    pvg_arr: Optional[np.ndarray] = None
    pvr_arr: Optional[np.ndarray] = None
    rel_idx = -1

    if use_probe:
        assert value_probe is not None and u_obs is not None and mu_obs is not None
        dev = next(value_probe.parameters()).device
        u_usr = F.normalize(u_obs[lo:hi].detach().to(device=dev, dtype=torch.float32), dim=-1, eps=1e-6)
        mu_d = mu_obs.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        vc_usr = F.normalize(u_usr - mu_d, dim=-1, eps=1e-6)
        pe_t, pvg_t, pvr_t = value_probe.predict_probs(vc_usr)
        pe_arr = pe_t.detach().cpu().numpy()
        pvg_arr = pvg_t.detach().cpu().numpy()
        pvr_arr = pvr_t.detach().cpu().numpy()
        if rel_name is not None and rel_name in value_probe.rel_keys:
            rel_idx = value_probe.rel_keys.index(rel_name)

    ent_scores: List[float] = []
    val_scores: List[float] = []

    for c in cands:
        r0 = max(0, c.t0 - lo)
        r1 = max(r0, min((hi - lo) - 1, c.t1 - lo))
        ce_max_n = min(1.0, c.ce_max / 10.0)
        ce_sum_n = min(1.0, c.ce_sum / 16.0)
        ce_feat = 0.55 * ce_max_n + 0.45 * ce_sum_n

        if use_probe and pe_arr is not None and pvg_arr is not None and pvr_arr is not None:
            sl_e = pe_arr[r0 : r1 + 1]
            sl_vg = pvg_arr[r0 : r1 + 1]
            pe = 0.65 * float(sl_e.max()) + 0.35 * float(sl_e.mean())
            pvg = 0.65 * float(sl_vg.max()) + 0.35 * float(sl_vg.mean())
            if rel_idx >= 0:
                sl_vr = pvr_arr[r0 : r1 + 1, rel_idx]
                pvr = 0.65 * float(sl_vr.max()) + 0.35 * float(sl_vr.mean())
                pv = 0.72 * pvr + 0.28 * pvg
            else:
                pv = pvg

            cjk_pair_bonus = 0.34 if (c.is_cjk and len(c.text) >= 2) else (-0.28 if c.in_cjk_pair else 0.0)
            lower_hyph = c.after_hyphen and (not c.is_any_cap) and (not c.is_pure_digit)
            if c.is_pure_digit:
                s_ent = -1e6
            else:
                cap_e = 0.28 if c.is_mid_cap else (0.10 if c.is_any_cap else 0.0)
                low_ce_pen = -0.80 * max(0.0, (4.0 - c.ce_max) / 4.0)
                hyph_pen = -0.35 if lower_hyph else 0.0
                s_ent = 1.65 * pe - 0.85 * pv + 0.95 * ce_feat + low_ce_pen + cap_e + cjk_pair_bonus + hyph_pen

            cap_v = 0.12 if c.is_any_cap else 0.0
            hyph_v_pen = -0.35 if lower_hyph else 0.0
            s_val = 1.90 * pv - 0.80 * pe + 0.45 * ce_feat + cap_v + cjk_pair_bonus + hyph_v_pen
        else:
            # Pure-surprisal white-box fallback (still zero `words[-1]` assumption)
            cjk_pair_bonus = 0.34 if (c.is_cjk and len(c.text) >= 2) else (-0.28 if c.in_cjk_pair else 0.0)
            lower_hyph = c.after_hyphen and (not c.is_any_cap) and (not c.is_pure_digit)
            if c.is_pure_digit:
                s_ent = -1e6
            else:
                s_ent = (0.45 * ce_max_n + 0.55 * ce_sum_n) * (2.0 if c.is_mid_cap else (1.2 if c.is_cjk else 0.65)) + cjk_pair_bonus + (-0.35 if lower_hyph else 0.0)
            s_val = (0.55 * ce_max_n + 0.45 * ce_sum_n) * (1.5 if c.is_any_cap else (1.2 if c.is_cjk else 0.85)) + cjk_pair_bonus + (-0.35 if lower_hyph else 0.0)

        ent_scores.append(float(s_ent))
        val_scores.append(float(s_val))

    # Exact joint non-overlapping (Entity, Value) assignment over all candidate spans.
    best_pair: Optional[Tuple[int, int]] = None
    best_joint = -1e18
    for ie, ce in enumerate(cands):
        if ent_scores[ie] < -1e5:
            continue
        for iv, cv in enumerate(cands):
            if ie == iv or val_scores[iv] < -1e5:
                continue
            if not (ce.t1 < cv.t0 or cv.t1 < ce.t0):
                continue
            if ce.text.lower() == cv.text.lower():
                continue
            if ce.phrase_id > 0 and ce.phrase_id == cv.phrase_id:
                continue
            j_sc = ent_scores[ie] + val_scores[iv]
            if j_sc > best_joint:
                best_joint = j_sc
                best_pair = (ie, iv)

    if best_pair is not None:
        ie, iv = best_pair
        ce, cv = cands[ie], cands[iv]
        diag = {
            "mode": "whitebox_probe_joint" if use_probe else "whitebox_surprisal_joint",
            "ent_score": round(ent_scores[ie], 4),
            "val_score": round(val_scores[iv], 4),
            "joint_score": round(best_joint, 4),
            "n_candidates": len(cands),
        }
        return ce.t0, ce.t1, ce.text, cv.t0, cv.t1, cv.text, diag

    # Single-candidate fallback
    ie = int(np.argmax(ent_scores))
    ce = cands[ie]
    iv = int(np.argmax(val_scores))
    cv = cands[iv]
    return ce.t0, ce.t1, ce.text, cv.t0, cv.t1, cv.text, {"mode": "single_cand_fallback", "n_candidates": len(cands)}


def whitebox_extract_entity_and_target(
    tok: Any,
    text: str,
    ids: Sequence[int],
    token_ce: np.ndarray,
    u_start: int = 0,
    u_end: Optional[int] = None,
    u_obs: Optional[torch.Tensor] = None,
    mu_obs: Optional[torch.Tensor] = None,
    value_probe: Optional[ValueRoleProbe] = None,
    rel_name: Optional[str] = None,
    legacy_trailing_target: bool = False,
) -> Tuple[int, int, str, str]:
    """Zero-GT-label, zero-external-LLM, zero-domain-regex white-box Entity + Value extractor.

    Replaces the v3.0 `words[-1]` shortcut with joint `(Entity, Value)` decoding over single-forward
    token surprisal (`token_ce`) and optional INT8 `ValueRoleProbe` over centered `u_obs`.
    """
    e0, e1, ent_piece, _v0, _v1, target_word, _diag = whitebox_extract_entity_and_target_detailed(
        tok=tok,
        text=text,
        ids=ids,
        token_ce=token_ce,
        u_start=u_start,
        u_end=u_end,
        u_obs=u_obs,
        mu_obs=mu_obs,
        value_probe=value_probe,
        rel_name=rel_name,
        legacy_trailing_target=legacy_trailing_target,
    )
    return e0, e1, ent_piece, target_word


def text_matches_any(text: str, targets: Sequence[str]) -> bool:
    tl = text.strip().lower()
    for t in targets:
        w = t.strip().lower()
        if not w:
            continue
        if has_cjk(w):
            if w in tl:
                return True
        elif re.search(rf"(?<![a-z0-9-]){re.escape(w)}(?![a-z0-9-])", tl):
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
        value_probe: Optional[ValueRoleProbe] = None,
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
        self.value_probe = value_probe.to(device).eval() if value_probe is not None else None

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
                    or (best_ecos >= 0.92 and best_sym >= 1.85)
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

    def mount_onto(self, bank: Any) -> float:
        return bank.mount_dual_gate_bank(self.dgb)

    def clear_slots(self) -> int:
        """Clear all active memory slots in place while keeping calibrated heads and whitening matrices."""
        n_prev = len(self.slots)
        self.slots.clear()
        self.evicted_log.clear()
        self.write_events.clear()
        self._next_seq = 1
        self.dgb.clear()
        return n_prev

    def to_doc_bundle(
        self,
        extra_meta: Optional[Dict[str, Any]] = None,
        include_value_probe: bool = True,
    ) -> DocMemoryBundle:
        lifecycle = {
            sid: {
                "birth_turn": r.birth_turn,
                "last_turn": r.last_turn,
                "reinforce_count": r.reinforce_count,
                "version": r.version,
                "salience": round(r.salience, 4),
                "meta": dict(r.card.meta or {}),
            }
            for sid, r in self.slots.items()
        }
        meta_out: Dict[str, Any] = dict(extra_meta or {}, mode=self.mode, lifecycle=lifecycle)
        ordered_sids = list(self.dgb.cards.keys())
        e_jl_rows = []
        e_jl_scales = []
        has_all_jl = bool(ordered_sids)
        for sid in ordered_sids:
            rec = self.slots.get(sid)
            if rec is None or rec.e_jl_q is None:
                has_all_jl = False
                break
            e_jl_rows.append(rec.e_jl_q.detach().cpu().to(torch.int8))
            e_jl_scales.append(float(rec.e_jl_scale))
        if has_all_jl and e_jl_rows:
            meta_out["slot_e_jl_q"] = torch.stack(e_jl_rows, dim=0)
            meta_out["slot_e_jl_scale"] = torch.tensor(e_jl_scales, dtype=torch.float32)
        if include_value_probe and self.value_probe is not None:
            meta_out["value_probe_q"] = self.value_probe.export_quantized_state()
        return DocMemoryBundle.from_gate_bank(
            self.bundle_id,
            self.dgb,
            meta=meta_out,
        )

    def save(
        self,
        path: Path,
        extra_meta: Optional[Dict[str, Any]] = None,
        include_value_probe: bool = True,
    ) -> int:
        """Export a pure-tensor `DocMemoryBundle` (`weights_only=True`) including INT8 `ValueRoleProbe`
        and slot L0 JL keys so both zero-context inference and live reload work cleanly."""
        bundle = self.to_doc_bundle(extra_meta=extra_meta, include_value_probe=include_value_probe)
        return bundle.save(path)

    def reload_from_pt(self, path: Path) -> Dict[str, Any]:
        """Restore active INT8 slots, lifecycle metadata, L0 JL keys, and INT8 `ValueRoleProbe`
        from a pure-tensor `.pt` file strictly via `torch.load(..., weights_only=True)`."""
        bundle = DocMemoryBundle.load(path)
        if int(bundle.d_model) != self.d_model or int(bundle.hc_mult) != self.hc_mult:
            raise ValueError(
                f"Cartridge dimension mismatch: file has d={bundle.d_model}, hc={bundle.hc_mult}; "
                f"expected d={self.d_model}, hc={self.hc_mult}."
            )
        if list(bundle.obs_layers) != list(self.obs_layers) or list(bundle.inject_layers) != list(self.inject_layers):
            raise ValueError(
                f"Cartridge layer mismatch: file has obs={bundle.obs_layers}, inject={bundle.inject_layers}; "
                f"expected obs={self.obs_layers}, inject={self.inject_layers}."
            )
        file_rel_keys = (bundle.rel_head_quant or {}).get("rel_keys")
        if file_rel_keys is not None and list(file_rel_keys) != list(self.dgb.rel_head.rel_keys):
            raise ValueError(
                f"Cartridge relation schema mismatch: file has rel_keys={file_rel_keys}; "
                f"expected {self.dgb.rel_head.rel_keys}."
            )
        for card in bundle.cards:
            if list(card.obs_layers) != list(self.obs_layers) or list(card.inject_layers) != list(self.inject_layers):
                raise ValueError(
                    f"Cartridge layer mismatch on {card.card_id}: file has obs={card.obs_layers}, "
                    f"inject={card.inject_layers}; expected obs={self.obs_layers}, inject={self.inject_layers}."
                )
        self.clear_slots()
        meta = dict(bundle.meta or {})
        lifecycle = dict(meta.get("lifecycle", {}))
        e_jl_q_all = meta.get("slot_e_jl_q")
        e_jl_s_all = meta.get("slot_e_jl_scale")

        max_seq = 0
        for idx, card in enumerate(bundle.cards):
            sid = str(card.card_id)
            m_seq = re.search(r"(\d+)$", sid)
            if m_seq:
                max_seq = max(max_seq, int(m_seq.group(1)))
            lc = dict(lifecycle.get(sid, {}))
            if lc.get("meta"):
                card.meta = dict(lc["meta"])
            e_q = None
            e_sc = 1.0
            if isinstance(e_jl_q_all, torch.Tensor) and idx < int(e_jl_q_all.shape[0]):
                e_q = e_jl_q_all[idx].to(device=self.device, dtype=torch.int8)
            if isinstance(e_jl_s_all, torch.Tensor) and idx < int(e_jl_s_all.shape[0]):
                e_sc = float(e_jl_s_all[idx].item())
            card.to(self.device)
            self.slots[sid] = LivingSlotRecord(
                slot_id=sid,
                card=card,
                birth_turn=int(lc.get("birth_turn", 0)),
                last_turn=int(lc.get("last_turn", 0)),
                reinforce_count=int(lc.get("reinforce_count", 1)),
                version=int(lc.get("version", 1)),
                salience=float(lc.get("salience", 1.0)),
                e_jl_q=e_q,
                e_jl_scale=e_sc,
            )
            self.dgb.add_card(card)
        self._next_seq = max(1, max_seq + 1)
        self.dgb._rebuild_packed()

        vp_q = meta.get("value_probe_q")
        if isinstance(vp_q, dict) and vp_q.get("type") == "ValueRoleProbe_INT8":
            self.value_probe = ValueRoleProbe.from_quantized_state(vp_q, device=self.device)

        return {
            "n_slots": len(self.slots),
            "slots_only_kb": self.slots_only_kb(),
            "payload_kb": self.payload_kb(),
            "value_probe_loaded": self.value_probe is not None,
        }

    def payload_bytes(self) -> int:
        if not self.slots:
            return 0
        base = self.to_doc_bundle(include_value_probe=False).payload_bytes()
        if self.value_probe is not None:
            base += self.value_probe.payload_bytes()
        return base

    def payload_kb(self) -> float:
        return round(self.payload_bytes() / 1024.0, 2)

    def slots_only_kb(self) -> float:
        return round(sum(r.card.payload_bytes() for r in self.slots.values()) / 1024.0, 2)
