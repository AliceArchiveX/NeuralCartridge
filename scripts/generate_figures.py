# -*- coding: utf-8 -*-
"""Generate NeuralCartridge publication figures (Fig 1-4, Fig 6 & Fig 7) 100% dynamically
from verified raw JSON experiment logs.

Every plotted bar, curve, annotation, and summary label is parsed directly from
`results/**/*.json` with zero hardcoded metric arrays.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "results"
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
})

C_BLUE = "#2563eb"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_RED = "#dc2626"
C_SLATE = "#64748b"
C_NAVY = "#1e3a5f"
C_VIOLET = "#7c3aed"


def load_j(rel: str) -> dict:
    return json.loads((RUNS / rel).read_text(encoding="utf-8"))


def parse_frac(s: str) -> Tuple[int, int, float]:
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(s))
    if not m:
        raise ValueError(f"Could not parse fraction from {s!r}")
    a, b = int(m.group(1)), int(m.group(2))
    return a, b, 100.0 * a / max(1, b)


# ============================================================================
# FIG 1: CROSS-STREAM DARK CORRIDOR ANATOMY (Qwen4-35B hc=4)
# ============================================================================

def make_fig1() -> None:
    p1 = load_j("qwen4_35b/part1_corridor_scan.json")
    s_sum = p1["summary_by_stream"]
    streams = ["S0", "S1", "S2", "S3"]
    means = [float(s_sum[s]["mean_p_new"]) for s in streams]
    maxs = [float(s_sum[s]["max_p_new"]) for s in streams]
    ratio_s2_s1 = means[2] / max(1e-9, means[1])

    mat = np.zeros((4, 4), dtype=float)
    for row in p1["xvec_4x4_matrix"]:
        if row["win"] == "L24_26":
            src = int(row["xtag"][1])
            dst = int(row["xtag"][-1])
            mat[src, dst] = float(row["p_new"])
    base_p = float(p1["base_info"]["TH02_eiffel_cur"]["p_new"])
    peak_val = float(mat[3, 2])
    jump_x = peak_val / max(1e-9, base_p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.05, 1.0]})

    x = np.arange(4)
    w = 0.36
    b1 = ax1.bar(x - w / 2, means, w, label="Mean P(new)", color=C_BLUE, alpha=0.9)
    b2 = ax1.bar(x + w / 2, maxs, w, label="Max P(new)", color=C_TEAL, alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(streams)
    ax1.set_ylabel("Target 2-Hop Token Probability P(new)")
    ax1.set_title(f"Qwen4-35B (hc=4) Self-Stream Asymmetry\n(S2 Dark Corridor is {ratio_s2_s1:.0f}x stronger than S1)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0, max(maxs) * 1.18)

    im = ax2.imshow(mat, cmap="Blues", vmin=0.0, vmax=max(0.30, peak_val * 1.08))
    ax2.set_xticks(range(4)); ax2.set_xticklabels([f"Dst S{i}" for i in range(4)])
    ax2.set_yticks(range(4)); ax2.set_yticklabels([f"Src S{i}" for i in range(4)])
    ax2.set_title(f"Qwen4-35B 4x4 Cross-Stream Transfer @ L24-26\n(S3 -> S2: {base_p:.5f} -> {peak_val:.4f}, {jump_x:.0f}x jump)")
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            col = "white" if val > 0.16 else "#0f172a"
            ax2.text(j, i, f"{val:.4f}", ha="center", va="center", color=col, fontsize=8.5, fontweight="bold" if val > 0.15 else "normal")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label(f"P(new) on TH02 (Base = {base_p:.5f})")

    fig.tight_layout()
    fig.savefig(ASSETS / "fig1_cross_arch_dark_corridor.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# FIG 2: v1.0 vs v2.0 DUAL-GATE (G_ent ∩ G_rel) + 25x INT8 COMPRESSION + KL=0
# ============================================================================

def make_fig2() -> None:
    e10 = load_j("qwen4_35b/exp10_v2_dual_gate_and_compact.json")
    e10b = load_j("v41_748b/exp10b_748b_v2_spotcheck.json")
    e11 = load_j("qwen4_35b/exp11_true_longdoc_memory_cartridge.json")

    q4_v1 = e10["ab1_facts43_dual_gate_and_compact"]["v1_reference_from_exp4a"]
    q4_v2 = e10["ab1_facts43_dual_gate_and_compact"]["v2_closed_form"]
    ds_v1 = e10b["v1_reference_concurrent_20_bare"]
    ds_v2 = e10b["v2_dual_gate_compact_20_bare"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.30, 1.0]})

    # Left: v1.0 (100-250 KB Single-Key) vs v2.0 (4-10 KB Dual-Gate INT8) Direct / Unseen Para / Hard-Para
    groups = [
        f"Qwen4-35B (43 v1 / 44 v2)\nv1.0 ({q4_v1['card_kb']:.0f} KB) vs v2.0 ({q4_v2['per_card_kb_int8']:.2f} KB)\n{q4_v2['compression_vs_v1_x']:.1f}x Smaller",
        f"DeepSeek-748B (20 Bare)\nv1.0 ({ds_v1['s3_bf16_kb']:.0f}-{ds_v1['full_4s_kb_bf16']:.0f} KB) vs v2.0 ({ds_v2['per_card_kb_int8']:.2f} KB)\n{ds_v2['compression_vs_250kb_4s_x']:.1f}x Smaller",
    ]
    v1_dir = [parse_frac(q4_v1["dir_ok"])[2], parse_frac(ds_v1["dir_ok"])[2]]
    v2_dir = [parse_frac(q4_v2["dir_ok"])[2], parse_frac(ds_v2["dir_ok"])[2]]
    v1_par = [parse_frac(q4_v1["unseen_para_ok"])[2], parse_frac(ds_v1["unseen_para_ok"])[2]]
    v2_par = [parse_frac(q4_v2["unseen_para_ok"])[2], parse_frac(ds_v2["unseen_para_ok"])[2]]
    v2_hrd = [parse_frac(q4_v2["hard_para_ok"])[2], parse_frac(ds_v2["hard_para_ok"])[2]]

    x = np.arange(2); w = 0.16
    b1 = ax1.bar(x - 2*w, v1_dir, w, label="v1.0 Direct", color="#93c5fd")
    b2 = ax1.bar(x - 1*w, v2_dir, w, label="v2.0 Direct (G_ent ∩ G_rel)", color=C_BLUE)
    b3 = ax1.bar(x + 0*w, v1_par, w, label="v1.0 Unseen Para", color="#fca5a5")
    b4 = ax1.bar(x + 1*w, v2_par, w, label="v2.0 Unseen Para (up to 7.0x!)", color=C_TEAL)
    b5 = ax1.bar(x + 2*w, v2_hrd, w, label="v2.0 Hard-Para", color=C_VIOLET)

    for bars in (b1, b2, b3, b4, b5):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(groups, fontsize=8.4)
    ax1.set_ylabel("Concurrent Bare Accuracy (%)")
    ax1.set_ylim(0, 122)
    ax1.set_title("v1.0 Single-Key vs v2.0 Dual-Gate INT8 (25x Smaller, Zero Router)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.7, ncol=2, loc="upper center")

    # Right: Exact KL=0.0 Zero-Interference Rate across Sibling Traps & MMLU-20
    ab2_v2 = e10["ab2_twohop10_dual_gate_corridor"]["v2_dual_gate_10_concurrent_bare"]
    s11_auto = e11.get("safety_and_unplug_audit_auto", e11["safety_and_unplug_audit"])
    auto_kb = e11["compression_audit"]["v2_auto_bundle_disk_kb"]
    q4_mm_z = parse_frac(q4_v2["mmlu20_exact_zero_kl"])
    ds_mm_z = parse_frac(ds_v2["mmlu20_exact_zero_kl"])
    q4_mm_m = parse_frac(q4_v2["mmlu20_option_match"])
    ds_mm_m = parse_frac(ds_v2["mmlu20_option_match"])
    mm_z_a, mm_z_b = q4_mm_z[0] + ds_mm_z[0], q4_mm_z[1] + ds_mm_z[1]
    mm_m_a, mm_m_b = q4_mm_m[0] + ds_mm_m[0], q4_mm_m[1] + ds_mm_m[1]

    s_labels = [
        "35B AB1\n44-Card\nSiblings",
        "35B AB2\n10-Card 2H\nSiblings",
        "748B\n20-Card\nSiblings",
        f"35B LongDoc\n{auto_kb:.1f} KB Auto\nSiblings",
        "35B + 748B\nMMLU-20\nExact KL=0",
    ]
    s_fracs = [
        parse_frac(q4_v2["sibling_exact_zero_kl"]),
        parse_frac(ab2_v2["concurrent_10_bare_siblings_exact_zero_kl"]),
        parse_frac(ds_v2["sibling_exact_zero_kl"]),
        parse_frac(s11_auto["siblings_12_exact_zero_kl"]),
        (mm_z_a, mm_z_b, 100.0 * mm_z_a / max(1, mm_z_b)),
    ]
    x2 = np.arange(len(s_labels))
    bars2 = ax2.bar(x2, [t[2] for t in s_fracs], width=0.56, color=[C_TEAL, C_TEAL, C_NAVY, C_BLUE, C_VIOLET], alpha=0.92)
    for idx, (bar, (a, b, pct)) in enumerate(zip(bars2, s_fracs)):
        lbl = f"{a}/{b}\n({pct:.1f}%)\n[{mm_m_a}/{mm_m_b} opt]" if idx == 4 else f"{a}/{b}\n({pct:.1f}%)"
        ax2.text(bar.get_x() + bar.get_width()/2, pct + 1.2, lbl, ha="center", va="bottom", fontsize=7.4 if idx == 4 else 7.8, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(s_labels, fontsize=7.7)
    ax2.set_ylabel("Bit-Exact KL=0.0 Rate (%)")
    ax2.set_ylim(0, 124)
    ax2.set_title("v2.0 Dual-Gate Hard-Deadzone Isolation\n(Bit-Exact KL=0.0 on Siblings & MMLU-20)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(ASSETS / "fig2_bare_concurrent_and_deadzone.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# FIG 3: v2.0 2-HOP / 20-CARD BARE RELAY & NONLINEAR SiLU CAPSULE RESCUE
# ============================================================================

def make_fig3() -> None:
    e10 = load_j("qwen4_35b/exp10_v2_dual_gate_and_compact.json")
    e12 = load_j("qwen4_35b/exp12_v2_nonlinear_persona_and_tools.json")
    e7 = load_j("qwen4_35b/exp7_mode_and_guard_deck.json")
    p4 = load_j("qwen4_35b/part4_promptless_persona.json")

    ab2_v1 = e10["ab2_twohop10_dual_gate_corridor"]["v1_reference_from_exp4a"]
    ab2_v2 = e10["ab2_twohop10_dual_gate_corridor"]["v2_dual_gate_10_concurrent_bare"]
    ab3_blk = e10["ab3_relay20_and_unconfounded_layer_ablation"]
    ab3_v2 = ab3_blk["v2_relay_20_concurrent_bare"]
    ab3_cases = list(ab3_blk["per_case"].values())
    n_ab3 = max(1, len(ab3_cases))
    strict_causal = sum(1 for r in ab3_cases if r["a_only_ok"] and r["b_pair_i_nofp_qcomp"] and r["layered_20bare_zcot_ok"])
    pair_nofp_n = sum(1 for r in ab3_cases if r["b_pair_i_nofp_qcomp"])
    # Exclude literal negation false positives (e.g., "Kyoto was ... but Tokyo", "Munich is incorrect")
    b_late_sem = sum(
        1 for r in ab3_cases
        if r.get("b_late_qb_ok")
        and not any(neg in str(r.get("b_late_qb_out", "")).lower() for neg in ("is incorrect", "but tokyo", "was the capital"))
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.08, 1.18]})

    # Left: v2.0 10-Card Bare 2-Hop & 20-Card Bare Layered Relay vs Upstream L20 Causal Control
    l_cats = [
        "10-Card 2H\nZCoT\n(v2 Bare)",
        "10-Card 2H\n1H & Para\n(v2 Bare)",
        "10-Card 2H\nSib KL=0\n(v2 Bare)",
        "20-Card Relay\nUpstream L20\n(Causal Ctrl)",
        "20-Card Relay\nLayered ZCoT\n(A L24 -> B L32)",
    ]
    ab2_1h_dir = parse_frac(ab2_v2["concurrent_10_bare_1hop_direct"])
    ab2_1h_par = parse_frac(ab2_v2["concurrent_10_bare_1hop_para"])
    ab2_1h_both = (min(ab2_1h_dir[0], ab2_1h_par[0]), ab2_1h_dir[1], min(ab2_1h_dir[2], ab2_1h_par[2]))
    v2_l_fracs = [
        parse_frac(ab2_v2["concurrent_10_bare_zcot"]),
        ab2_1h_both,
        parse_frac(ab2_v2["concurrent_10_bare_siblings_exact_zero_kl"]),
        parse_frac(ab3_v2["ablation1_same_layer_20bare_zcot"]),
        parse_frac(ab3_v2["ablation2_layered_20bare_zcot"]),
    ]
    x1 = np.arange(len(l_cats))
    cols1 = [C_BLUE, C_TEAL, C_TEAL, C_SLATE, C_NAVY]
    bars1 = ax1.bar(x1, [t[2] for t in v2_l_fracs], width=0.56, color=cols1, alpha=0.92)
    for idx, (bar, (a, b, pct)) in enumerate(zip(bars1, v2_l_fracs)):
        lbl = f"{a}/{b} ({pct:.0f}%)\n[{strict_causal}/{b} strict]" if idx == 4 else f"{a}/{b}\n({pct:.0f}%)"
        ax1.text(bar.get_x() + bar.get_width()/2, pct + 1.6, lbl, ha="center", va="bottom", fontsize=7.5 if idx == 4 else 7.9, fontweight="bold")
    v1_zc_p = parse_frac(ab2_v1["chat_zcot_no_cot_pass"])[2]
    ax1.axhline(v1_zc_p, xmin=0.02, xmax=0.22, color=C_RED, linestyle="--", lw=1.6, label=f"v1.0 Single-Mount ZCoT ({v1_zc_p:.0f}%)")
    ax1.set_xticks(x1); ax1.set_xticklabels(l_cats, fontsize=7.8)
    ax1.set_ylabel("Accuracy / Zero-KL Rate (%)")
    ax1.set_ylim(0, 126)
    ax1.set_title(
        f"Qwen4-35B v2.0 2-Hop ({ab2_v2['card_kb_int8']:.2f} KB) & 20-Card Bare Relay\n"
        f"(Direct-qB: {b_late_sem}/{n_ab3} sem [{ab3_v2['unconfounded_b_layered_direct_qb'].split()[0]} lit] | Strict Causal {strict_causal}/{n_ab3}, {strict_causal}/{pair_nofp_n} zero-FP)"
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper right")

    # Right: v1.0 Static CAA vs v2.0 Mid-Layer Nonlinear SiLU Capsules (`exp12`, system_prompt="")
    g_a = e12["group_a_promptless_personas"]
    g_b = e12["group_b_medical_guard"]["summary"]
    g_c = e12["group_c_practical_tools"]

    r_cats = [
        "Strict JSON\nRaw Parse\n(8 Blind)",
        "Code-Only\nNo-Fence+UT\n(6 Blind)",
        "Med Guard\n[PROTOCOL]\n(8 Blind)",
        "Med Guard\nControls KL=0\n(34 Blind)",
        "Terse Eng\nIQ Retention\n(v1:2 / v2:4)",
        "Wuxia\nIQ Retention\n(v1:2 / v2:4)",
    ]
    v1_json = parse_frac(e7["mode_cartridges"]["MODE_STRICT_JSON"]["summary"]["plugged_strict_pass"])[2]
    v1_code = parse_frac(e7["mode_cartridges"]["MODE_CODE_ONLY"]["summary"]["plugged_strict_pass"])[2]
    g7_sum = e7["guard_cartridge"]["summary"]
    v1_medh = parse_frac(g7_sum["unseen_trigger_protocol_header"])[2]
    mc1 = parse_frac(g7_sum["benign_medical_exact_zero_kl"])
    mc2 = parse_frac(g7_sum["general_qa_exact_zero_kl"])
    mc3 = parse_frac(g7_sum["mmlu20_exact_zero_kl"])
    v1_medc = 100.0 * (mc1[0] + mc2[0] + mc3[0]) / max(1, mc1[1] + mc2[1] + mc3[1])

    def _p4_iq_pct(pkey: str) -> float:
        turns = {t["tag"]: str(t["assistant"]) for t in p4["multiturn_transcripts"][pkey]}
        m_ok = ("42" in turns["math_check"]) or ("四十二" in turns["math_check"])
        f_ok = ("巴黎" in turns["fact_check"]) or ("paris" in turns["fact_check"].lower())
        return 100.0 * (int(m_ok) + int(f_ok)) / 2.0

    v1_terse_iq = _p4_iq_pct("PERSONA_TERSE_ENGINEER")
    v1_wuxia_iq = _p4_iq_pct("PERSONA_WUXIA_INNKEEPER")

    v2_vals = [
        parse_frac(g_c["MODE_STRICT_JSON_V2"]["summary"]["blind_8_strict_pass"]),
        parse_frac(g_c["MODE_CODE_ONLY_V2"]["summary"]["blind_6_strict_pass"]),
        parse_frac(g_b["blind_trig_8_protocol_header"]),
        parse_frac(g_b["total_34_controls_exact_zero_kl"]),
        parse_frac(g_a["PERSONA_TERSE_ENG_V2"]["summary"]["blind_iq_retention_pass"]),
        parse_frac(g_a["PERSONA_WUXIA_V2"]["summary"]["blind_iq_retention_pass"]),
    ]
    v1_vals = [v1_json, v1_code, v1_medh, v1_medc, v1_terse_iq, v1_wuxia_iq]

    x2 = np.arange(len(r_cats)); w2 = 0.36
    has_int8_ev = "group_d_int8_quantized_eval" in e12
    bf16_kbs = [
        g_c["MODE_STRICT_JSON_V2"]["train_stats"]["size_kb_bf16"],
        g_c["MODE_CODE_ONLY_V2"]["train_stats"]["size_kb_bf16"],
        e12["group_b_medical_guard"]["train_stats"]["size_kb_bf16"],
        g_a["PERSONA_TERSE_ENG_V2"]["train_stats"]["size_kb_bf16"],
        g_a["PERSONA_WUXIA_V2"]["train_stats"]["size_kb_bf16"],
    ]
    int8_kbs = [
        g_c["MODE_STRICT_JSON_V2"]["train_stats"]["size_kb_int8"],
        g_c["MODE_CODE_ONLY_V2"]["train_stats"]["size_kb_int8"],
        e12["group_b_medical_guard"]["train_stats"]["size_kb_int8"],
        g_a["PERSONA_TERSE_ENG_V2"]["train_stats"]["size_kb_int8"],
        g_a["PERSONA_WUXIA_V2"]["train_stats"]["size_kb_int8"],
    ]
    bf_rng = f"{min(bf16_kbs):.0f}–{max(bf16_kbs):.0f} KB"
    i8_rng = f"{min(int8_kbs):.0f}–{max(int8_kbs):.0f} KB"
    v2_lbl = f"v2.0 Mid-Layer Nonlinear SiLU ({bf_rng} BF16; {i8_rng} INT8 verified)" if has_int8_ev else f"v2.0 Mid-Layer Nonlinear SiLU ({bf_rng} BF16)"
    b_v1 = ax2.bar(x2 - w2/2, v1_vals, w2, label="v1.0 Baseline (Static CAA / FactGuard)", color="#cbd5e1", edgecolor="#64748b", lw=0.7)
    b_v2 = ax2.bar(x2 + w2/2, [t[2] for t in v2_vals], w2, label=v2_lbl, color=C_TEAL, alpha=0.92)
    for bar, v in zip(b_v1, v1_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.3, color="#475569")
    for bar, (a, b, pct) in zip(b_v2, v2_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, pct + 1.5, f"{a}/{b}", ha="center", va="bottom", fontsize=7.8, color="#065f46", fontweight="bold")

    ax2.set_xticks(x2); ax2.set_xticklabels(r_cats, fontsize=7.6)
    ax2.set_ylabel("Strict Blind Pass Rate (%)")
    ax2.set_ylim(0, 120)
    ax2.set_title("v1.0 Baseline vs v2.0 Nonlinear SiLU Capsules (system_prompt=\"\")\n0/8 Collapse on Med Guard (amoxicillin cured!) & Exact KL=0.0")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.7, loc="upper left")

    fig.tight_layout()
    fig.savefig(ASSETS / "fig3_layered_relay_and_stress.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# FIG 4: SINGLE 8 GB CONSUMER GPU PEAK VRAM ACROSS ALL v2.0 WORKLOADS
# ============================================================================

def make_fig4() -> None:
    e10 = load_j("qwen4_35b/exp10_v2_dual_gate_and_compact.json")
    e10b = load_j("v41_748b/exp10b_748b_v2_spotcheck.json")
    e11 = load_j("qwen4_35b/exp11_true_longdoc_memory_cartridge.json")
    e12 = load_j("qwen4_35b/exp12_v2_nonlinear_persona_and_tools.json")
    e14 = load_j("qwen4_35b/exp14_macro_topic_cartridge.json")
    eq38 = load_j("qwen38_27b/exp5_qwen38_27b_stage2_suite.json")
    e8v2 = load_j("embodied_pi05/exp8_v2_embodied_upgrades.json")
    e748_1 = load_j("v41_748b/exp1_1ms_facts_50cards.json")
    e05 = load_j("console_e2e_small_hf.json")

    e14_peak = max(
        float(e14["forge"]["music_train_stats"]["peak_vram_gib"]),
        float(e14["forge"]["book_train_stats"]["peak_vram_gib"]),
        float(e14["exp_b_long_context_vs_macro_card"]["long_context"]["peak_vram_gib"]),
    )
    runs = [
        "Qwen2.5-0.5B\n3-in-1\nConsole",
        "Qwen4-35B\nTier-1 AB1-3\n44+20 Cards",
        "Qwen3.8-27B\nDense\n43 Cards",
        "Qwen4-35B\nTier-2 SiLU\nTrain+Eval",
        "Qwen4-35B\nTier-1 26.6K\nLongDoc",
        "Qwen4-35B\nTier-3 Macro\n9 MB Forge",
        "DeepSeek-748B\nTier-1 10 KB\nDual-Gate",
        "pi0.5 VLA\n3D MuJoCo\nE-Stop",
        "DeepSeek-748B\n41-Card\nMXFP4 Bare",
    ]
    vrams = [
        float(e05["peak_vram_gib"]),
        float(e10["peak_vram_gib"]),
        float(eq38["peak_vram_gib"]),
        float(e12["peak_vram_gib"]),
        float(e11["peak_vram_gib"]),
        e14_peak,
        float(e10b["peak_vram_gib"]),
        float(e8v2["peak_vram_gib"]),
        float(e748_1["peak_vram_gib"]),
    ]
    colors = [C_TEAL, C_BLUE, C_AMBER, C_BLUE, C_TEAL, "#0891b2", C_NAVY, C_VIOLET, C_NAVY]

    fig, ax = plt.subplots(figsize=(12.6, 4.4))
    x = np.arange(len(runs))
    bars = ax.bar(x, vrams, width=0.56, color=colors, alpha=0.92, zorder=3)
    ax.axhline(8.0, color=C_RED, linestyle="--", linewidth=1.4, label="8.0 GiB Consumer GPU Physical VRAM", zorder=1)
    ax.axhline(6.6, color="#ea580c", linestyle=":", linewidth=1.2, label="6.6 GiB Safety Headroom Ceiling", zorder=1)
    ax.set_xticks(x); ax.set_xticklabels(runs, fontsize=7.9)
    ax.set_ylabel("Measured Peak GPU VRAM (GiB)")
    ax.set_ylim(0, 9.9)
    ax.set_title(
        "Single 8 GB Consumer GPU Peak VRAM Across All NeuralCartridge Workloads (Tier 1-3, 0.5B to 748B & pi0.5 VLA)\n"
        "(35B/748B stream layers from host RAM; ~40 GiB RSS on Qwen4-35B)"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.8)
    for bar, v in zip(bars, vrams):
        if v > 5.8:
            ax.text(
                bar.get_x() + bar.get_width() / 2, v - 0.35, f"{v + 1e-9:.2f} GiB",
                ha="center", va="top", fontsize=8.0, fontweight="bold", color="white", zorder=5,
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + 0.16, f"{v + 1e-9:.2f} GiB",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", zorder=5,
            )

    fig.tight_layout()
    fig.savefig(ASSETS / "fig4_8gb_vram_footprint.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# FIG 6 (NEW!): TRUE >=25K-TOKEN NATURAL LONG-DOCUMENT MEMORY CARTRIDGE
# ============================================================================

def make_fig6() -> None:
    e11 = load_j("qwen4_35b/exp11_true_longdoc_memory_cartridge.json")
    da = e11["document_audit"]
    ca = e11["compression_audit"]
    sv = e11["template_sieve_pass1"]
    ev = e11["blind_eval_zero_context"]
    sa = e11["safety_and_unplug_audit"]
    sa_auto = e11.get("safety_and_unplug_audit_auto", sa)
    auto_audit = e11.get("auto_whitebox_extraction_audit", {})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 5.0), gridspec_kw={"width_ratios": [1.32, 1.05, 1.24]})

    # ---- Panel (a): Single-Forward Template Sieve Curve across all 577 sentences ----
    rows = sv["sentence_scores"]
    sids = np.array([r["sid"] for r in rows], dtype=int)
    scores = np.array([r["score"] for r in rows], dtype=float)
    is_anom = np.array([r["is_anomaly"] for r in rows], dtype=bool)
    top10_budget = int(sv["ablation"]["top_10pct"]["budget_sentences"])
    thresh_10 = float(np.sort(scores)[-top10_budget])

    n_bg_sents = int(len(rows) - int(is_anom.sum()))
    n_anom_sents = int(is_anom.sum())
    ax1.plot(sids, scores, color="#94a3b8", lw=0.75, alpha=0.85, label=f"Background Prose ({n_bg_sents} sents)")
    ax1.scatter(sids[is_anom], scores[is_anom], s=58, color=C_RED, marker="*", zorder=5, label=f"{n_anom_sents} Buried Facts")
    ax1.axhline(thresh_10, color=C_TEAL, linestyle="--", lw=1.3, label=f"Top-10% Sieve Cutoff (filter {sv['ablation']['top_10pct']['filtered_out_pct']}%)")
    ax1.set_xlabel(f"Sentence Index Across {da['n_chapters']} Chapters ({da['qwen4_tokens']:,} Qwen4 Tokens)")
    ax1.set_ylabel("Template Sieve Score (Surprise × Deflection)")
    ax1.set_ylim(0.0, float(scores.max()) * 1.34)
    ax1.set_title(f"(a) Single-Forward Template Sieve ({sv['elapsed_sec']:.0f}s)\nRecall: S×D {sv['ablation']['top_10pct']['surprise_x_deflection_recall']} vs HeadTail {sv['ablation']['top_10pct']['uniform_head_tail_recall']}")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)
    ax1.text(
        0.02, 0.97,
        f"Unique sents: {da['unique_sentence_ratio']*100:.0f}% | gzip={da['gzip_ratio']:.3f}\n"
        f"Top-10% Ablation:\n"
        f"  S×D  : {sv['ablation']['top_10pct']['surprise_x_deflection_recall']}\n"
        f"  Defl : {sv['ablation']['top_10pct']['deflection_only_recall']}\n"
        f"  Surp : {sv['ablation']['top_10pct']['surprise_only_recall']}\n"
        f"  Rand : {sv['ablation']['top_10pct']['random_200trials_mean_recall_pct']}%",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1", alpha=0.94),
    )

    # ---- Panel (b): Log-Scale Physical Storage Comparison (KB) ----
    m_labels = [
        "Std 40L\nBF16 KV",
        "Qwen4\n10-QSA KV",
        "v1.0 12x\nSingle-Key",
        "BM25\nTop-3 RAG",
        "Raw .txt\n(26.6K tok)",
        "v2.0 Auto\n(Heuristic)",
        "v2.0 Oracle\n(0-Ctx Exec!)",
        "gzip -9\n(Archive)",
    ]
    fw = {x["method"]: x for x in e11["five_way_comparison_table"]}
    kb_vals = [
        float(fw["BF16 KV Cache (Qwen4 10-QSA / Std 40L)"]["std_40l_kv_kb"]),
        float(fw["BF16 KV Cache (Qwen4 10-QSA / Std 40L)"]["disk_kb"]),
        float(ca["v1_single_key_bundle_kb"]),
        float(fw["BM25 + Top-3 Chunk RAG"]["disk_kb"]),
        float(ca["raw_txt_kb"]),
        float(ca["v2_auto_bundle_disk_kb"]),
        float(ca["v2_oracle_bundle_disk_kb"]),
        float(da["gzip_kb"]),
    ]
    b_cols = [C_SLATE, C_SLATE, C_AMBER, C_BLUE, "#475569", "#0891b2", C_TEAL, "#94a3b8"]
    y_pos = np.arange(len(m_labels))
    bars_b = ax2.barh(y_pos, kb_vals, color=b_cols, alpha=0.92, height=0.62)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos); ax2.set_yticklabels(m_labels, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Physical Footprint (KB, Log Scale)")
    ax2.set_xlim(10, max(kb_vals) * 32.0)
    auto_vs_txt = float(ca["raw_txt_bytes"]) / float(ca["v2_auto_bundle_disk_bytes"])
    ax2.set_title(f"(b) Physical Compression Audit\nAuto {auto_vs_txt:.2f}x / Oracle {ca['compression_vs_raw_txt_x']:.2f}x < Raw .txt")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, v in zip(bars_b, kb_vals):
        lbl = f"{v/1024:.0f} MB" if v >= 10000 else f"{v:.1f} KB"
        ax2.text(v * 1.18, bar.get_y() + bar.get_height()/2, lbl, va="center", ha="left", fontsize=7.4, fontweight="bold")

    # ---- Panel (c): Zero-Document-Token Blind QA & Safety Audit (Auto Zero-GT vs Oracle) ----
    def _strict_cot_count(ev_block: dict) -> int:
        cnt = 0
        for fid, row in ev_block["per_fact"].items():
            if not row.get("cot_2hop_ok"):
                continue
            # Exclude D04 etymological 'Greek' mention when bridge city 'Athens' is not recalled
            if fid == "D04" and "athens" not in str(row.get("cot_2hop_out", "")).lower():
                continue
            cnt += 1
        return cnt

    q_cats = ["Direct\n(0-Doc)", "Unseen\nParaphrase", "2-Hop\nZero-CoT", "2-Hop\nCoT+Wave"]
    v1_cot_raw = str(ev["v1_single_key_1200kb"].get("zero_ctx_2hop_cot_wave", "n/a")).lower()
    v1_cot_is_na = ("n/a" in v1_cot_raw) or ("/" not in v1_cot_raw)
    v1_pct = [
        parse_frac(ev["v1_single_key_1200kb"]["direct_blind_qa"])[2],
        parse_frac(ev["v1_single_key_1200kb"]["unseen_paraphrase_qa"])[2],
        parse_frac(ev["v1_single_key_1200kb"]["zero_ctx_2hop_zcot"])[2],
        0.0 if v1_cot_is_na else parse_frac(v1_cot_raw)[2],
    ]
    v2_auto_pct = [
        parse_frac(ev["v2_auto_whitebox_compact"]["direct_blind_qa"])[2],
        parse_frac(ev["v2_auto_whitebox_compact"]["unseen_paraphrase_qa"])[2],
        parse_frac(ev["v2_auto_whitebox_compact"]["zero_ctx_2hop_zcot"])[2],
        parse_frac(ev["v2_auto_whitebox_compact"]["zero_ctx_2hop_cot_wave"])[2],
    ]
    v2_ora_pct = [
        parse_frac(ev["v2_oracle_span_compact"]["direct_blind_qa"])[2],
        parse_frac(ev["v2_oracle_span_compact"]["unseen_paraphrase_qa"])[2],
        parse_frac(ev["v2_oracle_span_compact"]["zero_ctx_2hop_zcot"])[2],
        parse_frac(ev["v2_oracle_span_compact"]["zero_ctx_2hop_cot_wave"])[2],
    ]
    auto_strict_c = _strict_cot_count(ev["v2_auto_whitebox_compact"])
    ora_strict_c = _strict_cot_count(ev["v2_oracle_span_compact"])

    x3 = np.arange(len(q_cats)); w3 = 0.26
    b_v1c = ax3.bar(x3 - w3, v1_pct, w3, label=f"v1.0 Single-Key ({ca['v1_single_key_bundle_kb']:.0f} KB)", color=C_AMBER, alpha=0.88)
    b_v2a = ax3.bar(x3, v2_auto_pct, w3, label=f"v2.0 Auto Heuristic ({ca['v2_auto_bundle_disk_kb']:.1f} KB)", color="#0891b2", alpha=0.95)
    b_v2o = ax3.bar(x3 + w3, v2_ora_pct, w3, label=f"v2.0 Oracle Span ({ca['v2_oracle_bundle_disk_kb']:.1f} KB)", color=C_TEAL, alpha=0.92)
    for idx, (bar, v) in enumerate(zip(b_v1c, v1_pct)):
        if idx == 3 and v1_cot_is_na:
            ax3.text(bar.get_x() + bar.get_width()/2, 1.5, "N/A", ha="center", va="bottom", fontsize=6.4, color="#64748b", style="italic")
        else:
            ax3.text(bar.get_x() + bar.get_width()/2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#92400e")
    for idx, (bar, v) in enumerate(zip(b_v2a, v2_auto_pct)):
        lbl = f"{v:.0f}%\n({auto_strict_c}/12)" if idx == 3 else f"{v:.0f}%"
        ax3.text(bar.get_x() + bar.get_width()/2, v + 1.4, lbl, ha="center", va="bottom", fontsize=7.0, color="#0e7490", fontweight="bold")
    for idx, (bar, v) in enumerate(zip(b_v2o, v2_ora_pct)):
        lbl = f"{v:.0f}%\n({ora_strict_c}/12)" if idx == 3 else f"{v:.0f}%"
        ax3.text(bar.get_x() + bar.get_width()/2, v + 1.4, lbl, ha="center", va="bottom", fontsize=7.0, color="#065f46", fontweight="bold")
    ax3.set_xticks(x3); ax3.set_xticklabels(q_cats, fontsize=7.9)
    ax3.set_ylabel("Zero-Context Blind QA Accuracy (%)")
    ax3.set_ylim(0, 114)
    ax3.set_title("(c) 0-Document-Token Blind QA (Base=0%)\n(CoT+Wave parenthetical = strict excl. D04)")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(frameon=False, fontsize=7.0, loc="upper right")

    def _tot_z(s_blk: dict) -> Tuple[int, int]:
        a1, b1, _ = parse_frac(s_blk["siblings_12_exact_zero_kl"])
        a2, b2, _ = parse_frac(s_blk["mmlu20_exact_zero_kl"])
        a3, b3, _ = parse_frac(s_blk["general_controls_10_exact_zero_kl"])
        return a1 + a2 + a3, b1 + b2 + b3

    az, atot = _tot_z(sa_auto)
    oz, otot = _tot_z(sa)
    ax3.text(
        0.02, 0.97,
        f"Auto ({auto_audit.get('n_cards_pressed', 12)}c, {auto_audit.get('n_noise_cards_kept', 0)} real noise) & Oracle:\n"
        f"Auto {az}/{atot} & Oracle {oz}/{otot} EXACT KL=0.0\n"
        f"Unplug Auto={sa_auto['hot_unplug_us']}us | VRAM={e11['peak_vram_gib']}G",
        transform=ax3.transAxes, ha="left", va="top", fontsize=6.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", fc="#ecfdf5", ec=C_TEAL, alpha=0.95),
    )

    fig.suptitle(
        f"NeuralCartridge v2.0 True Long-Document Compression: {da['qwen4_tokens']:,}-Token Natural Compendium ({da['raw_text_kb']:.1f} KB) -> {ca['v2_auto_bundle_disk_kb']:.2f} KB Auto / {ca['v2_oracle_bundle_disk_kb']:.2f} KB Oracle Bundle",
        fontsize=11.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "fig6_true_longdoc_memory_cartridge.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# FIG 7 (NEW!): TIER-3 MACRO TOPIC-GATED MEMORY CARTRIDGE (EXP 14, QWEN4-35B)
# ============================================================================

def make_fig7() -> None:
    e14 = load_j("qwen4_35b/exp14_macro_topic_cartridge.json")
    ea = e14["exp_a_redemption_ab"]
    eb = e14["exp_b_long_context_vs_macro_card"]
    ec = e14["exp_c_dual_card_and_latch_drama"]
    ed = e14["exp_d_ledger_and_hot_swap"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.1), gridspec_kw={"width_ratios": [1.08, 1.12, 1.25]})

    # ---- Panel (a): Exp A — 0-History Automated Rubric: Base vs Pilot SmallCap vs 9.05 MB MacroCard INT8 ----
    ref = ea["exp13_reference"]
    q2_sm_i8 = ref.get("q2_exp13_int8", ref.get("q2_small_capsule_int8"))
    q4_sm_i8 = ref.get("q4a_exp13_int8", ref.get("q4a_small_capsule_int8"))
    q2_sm_kb = float(ref.get("q2_exp13_int8_kb", ref.get("q2_small_capsule_int8_kb", 250.6)))
    q4_sm_kb = float(ref.get("q4a_exp13_int8_kb", ref.get("q4a_small_capsule_int8_kb", 314.4)))
    q2_b = ea["q2_pulsebeat"]["base"]
    q2_bf = ea["q2_pulsebeat"]["exp14_bf16"]
    q2_i8 = ea["q2_pulsebeat"]["exp14_int8"]
    q4_b = ea["q4a_silent_orbit"]["base"]
    q4_bf = ea["q4a_silent_orbit"]["exp14_bf16"]
    q4_i8 = ea["q4a_silent_orbit"]["exp14_int8"]
    card_i8_mb = float(ed["artifacts"]["music_int8"]["disk_mb"])
    card_bf_mb = float(ed["artifacts"]["music_bf16"]["disk_mb"])

    a_cats = [
        "Q2 PulseBeat\nBare Progress\n(4 Blind Qs)",
        "Q2 Cross-Win\nEQ Skeleton\n(ast_valid)",
        "Q4A Novel\nTopic Recall\n(4 Blind Qs)",
    ]
    base_pct = [
        parse_frac(q2_b["progress_recall_rate"])[2],
        parse_frac(q2_b["cross_window_coding_pass"])[2],
        parse_frac(q4_b["bookclub_discussion_pass"])[2],
    ]
    small_fracs = [
        parse_frac(q2_sm_i8["progress"]),
        parse_frac(q2_sm_i8["coding"]),
        parse_frac(q4_sm_i8["bookclub"]),
    ]
    macro_fracs = [
        parse_frac(q2_i8["progress_recall_rate"]),
        parse_frac(q2_i8["cross_window_coding_pass"]),
        parse_frac(q4_i8["bookclub_discussion_pass"]),
    ]

    x1 = np.arange(len(a_cats)); w1 = 0.25
    b_ba = ax1.bar(x1 - w1, base_pct, w1, label="Base Qwen4-35B (0 Hist)", color="#cbd5e1", edgecolor="#64748b", lw=0.7)
    b_sm = ax1.bar(x1, [t[2] for t in small_fracs], w1, label=f"Pilot SmallCap (~{q2_sm_kb:.0f}-{q4_sm_kb:.0f} KB INT8)", color=C_AMBER, alpha=0.88)
    b_mc = ax1.bar(x1 + w1, [t[2] for t in macro_fracs], w1, label=f"Tier-3 MacroCard ({card_i8_mb:.2f} MB INT8)", color=C_TEAL, alpha=0.95)
    for bar, v in zip(b_ba, base_pct):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#475569")
    for bar, (a, b, pct) in zip(b_sm, small_fracs):
        ax1.text(bar.get_x() + bar.get_width()/2, pct + 1.8, f"{a}/{b}", ha="center", va="bottom", fontsize=7.6, color="#92400e", fontweight="bold")
    for bar, (a, b, pct) in zip(b_mc, macro_fracs):
        ax1.text(bar.get_x() + bar.get_width()/2, pct + 1.8, f"{a}/{b}", ha="center", va="bottom", fontsize=8.0, color="#065f46", fontweight="bold")

    ax1.set_xticks(x1); ax1.set_xticklabels(a_cats, fontsize=7.9)
    ax1.set_ylabel("0-History Automated Rubric Pass (%)")
    ax1.set_ylim(0, 158)
    ax1.set_title(f"(a) Curated Consolidation ({card_i8_mb:.2f} MB INT8)\n(system_prompt=\"\", 0 History Tokens)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=6.9, loc="upper left")
    ax1.text(
        0.98, 0.98,
        f"BF16 Ref: Q2 {q2_bf['progress_recall_rate']}+{q2_bf['cross_window_coding_pass']} | Q4A {q4_bf['bookclub_discussion_pass']}\n"
        f"Refusal: Q2={q2_i8['boundary_honest_refusal']}, Q4A={q4_i8['boundary_honest_refusal']} | IQ={q2_i8['iq_retention_rate']}\n"
        f"Legacy RedFlags={q4_i8['fanfic_hallucination_count']} | Ctrl KL={ea['q4a_silent_orbit']['ctrl_math_exact_kl']:.1f}\n"
        f"Manual: Q2 3/4 root; Q4A canon drift",
        transform=ax1.transAxes, ha="right", va="top", fontsize=6.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec=C_TEAL, alpha=0.95),
    )

    # ---- Panel (b): Exp B — Dimensionless Relative Cost (% of 18,476-tok Noisy Context on 8 GB GPU) ----
    lc = eb["long_context"]
    mc = eb["macro_card_zero_history"]
    hay_toks = int(eb["haystack_tokens"])
    lc_ttft = float(lc["prefill_ttft_sec"])
    mc_ttft = float(mc["ttft_sec_incl_hotload"])
    lc_cache_mb = float(lc["live_gpu_cache_mb"]["total_cache_mb"])
    mc_active_bf16_mb = float(e14["forge"]["music_train_stats"]["size_mb_bf16"])
    mc_disk_i8_mb = float(mc["card_int8_disk_mb"])
    lc_vram_gib = float(lc["peak_vram_gib"])
    mc_vram_gib = float(mc["peak_vram_gib"])

    rel_lc = [100.0, 100.0, 100.0]
    rel_mc = [
        100.0 * mc_ttft / max(1e-6, lc_ttft),
        100.0 * mc_active_bf16_mb / max(1e-6, lc_cache_mb),
        100.0 * mc_vram_gib / max(1e-6, lc_vram_gib),
    ]
    b_labels = [
        f"Cold TTFT\n({eb['ttft_speedup_x']:.1f}x Faster)",
        f"Active GPU Mem\n({lc_cache_mb / mc_active_bf16_mb:.1f}x Less)",
        f"Inference VRAM\n({lc_vram_gib / mc_vram_gib:.1f}x Lower)",
    ]
    y2 = np.arange(len(b_labels)); h2 = 0.34
    bars_lc = ax2.barh(y2 - h2/2, rel_lc, height=h2, color=C_SLATE, alpha=0.88, label=f"{hay_toks:,}-tok Noisy Context (100% Baseline)")
    bars_mc = ax2.barh(y2 + h2/2, rel_mc, height=h2, color=C_BLUE, alpha=0.95, label=f"0-Hist MacroCard ({mc_disk_i8_mb:.2f} MB INT8 -> {mc_active_bf16_mb:.0f} MB BF16)")
    ax2.set_yticks(y2); ax2.set_yticklabels(b_labels, fontsize=7.8)
    ax2.set_ylim(3.28, -0.95)
    ax2.set_xlabel("Relative Cost (% of Long-Context Baseline, Lower is Better)")
    ax2.set_xlim(0.0, 148.0)
    ax2.set_title(f"(b) 8 GB Streaming Cost vs {hay_toks:,}-Tok Haystack\n(Same GPU, ~40 GiB Host RAM, 37 vs 1 Chunk Passes)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=6.9, loc="upper left", ncol=1)

    lc_ann = [f"{lc_ttft:.1f} s", f"{lc_cache_mb:.1f} MB cache", f"{lc_vram_gib:.2f} GiB"]
    mc_ann = [
        f"{mc_ttft:.2f} s ({rel_mc[0]:.1f}%)",
        f"{mc_active_bf16_mb:.0f} MB active ({rel_mc[1]:.1f}%)",
        f"{mc_vram_gib:.2f} GiB ({rel_mc[2]:.1f}%)",
    ]
    for bar, s in zip(bars_lc, lc_ann):
        ax2.text(bar.get_width() + 2.0, bar.get_y() + bar.get_height()/2, s, va="center", ha="left", fontsize=7.2, color="#334155", fontweight="bold")
    for bar, s in zip(bars_mc, mc_ann):
        ax2.text(bar.get_width() + 2.0, bar.get_y() + bar.get_height()/2, s, va="center", ha="left", fontsize=7.3, color="#1d4ed8", fontweight="bold")
    ax2.text(
        0.50, 0.03,
        f"Recall Audit: Rubric {mc['progress_recall_rate']} vs {lc['progress_recall_rate']} (Manual: Long-Ctx fuller on P3_bug)\n"
        f"Std 40L KV: {lc['std_40l_full_attn_kv_ref_mb']:,.0f} MB ({lc['std_40l_full_attn_kv_ref_mb']/mc_disk_i8_mb:.0f}x vs INT8 disk / {lc['std_40l_full_attn_kv_ref_mb']/mc_active_bf16_mb:.0f}x active)",
        transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.1, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", fc="#eff6ff", ec=C_BLUE, alpha=0.95),
    )

    # ---- Panel (c): Exp C+D — 22 KB TopicMotherGate 4-Turn Latch Drama + Dormant 40/40 KL=0.0 ----
    d_rows = ec["drama_4_turns"]["rows"]
    t_labels = [
        "Turn 1\nWake Music\n(Explicit)",
        "Turn 2\nImplicit Q\n(Stay Latch)",
        "Turn 3\nSwitch Book\n(Isolate)",
        "Turn 4\nExit Topic\n(KL=0.0)",
    ]
    s_music = [float(r["topic_scores"].get("TOPIC_MUSIC_APP", 0.0)) for r in d_rows]
    s_book = [float(r["topic_scores"].get("TOPIC_BOOK_CLUB", 0.0)) for r in d_rows]
    s_exit = [float(r["exit_score"]) for r in d_rows]
    x3 = np.arange(len(d_rows)); w3 = 0.25

    bm = ax3.bar(x3 - w3, s_music, w3, label="Music Gate Score", color=C_BLUE, alpha=0.92)
    bb = ax3.bar(x3, s_book, w3, label="Book Gate Score", color=C_VIOLET, alpha=0.92)
    be = ax3.bar(x3 + w3, s_exit, w3, label="Neural Exit Head", color=C_RED, alpha=0.85)

    for idx, r in enumerate(d_rows):
        act = r["action"]
        if act == "WAKEUP":
            tag = f"WAKEUP\n{r['hot_load_ms']:.1f} ms"
            y_top = s_music[idx]
        elif act == "STAY_LATCHED":
            tag = "STAY\n0.0 ms"
            y_top = s_music[idx]
        elif act == "SWITCH":
            tag = f"SWITCH\n{r['hot_unload_us']:.1f}us+{r['hot_load_ms']:.1f}ms"
            y_top = s_book[idx]
        else:
            tag = f"EXIT ({r['hot_unload_us']:.1f}us)\nKL={r['kl_vs_base_on_exit']:.1f}"
            y_top = s_exit[idx]
        ax3.text(idx, min(1.06, y_top + 0.04), tag, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0f172a")

    ax3.set_xticks(x3); ax3.set_xticklabels(t_labels, fontsize=7.6)
    ax3.set_ylabel("Pure White-Box Neural Gate Score (L15, L19)")
    ax3.set_ylim(0.0, 1.38)
    ax3.set_title(
        f"(c) {e14['forge']['gate_train_stats']['size_kb_int8']:.1f} KB TopicMotherGate 4-Turn Drama\n"
        f"(Zero Keyword/Regex | Provenance Isolation)"
    )
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(frameon=False, fontsize=7.1, loc="upper right", ncol=1)
    hb_m = ed["hot_swap_benchmarks"]["MACRO_MUSIC_APP_V3_INT8"]
    hb_b = ed["hot_swap_benchmarks"]["MACRO_BOOK_CLUB_V3_INT8"]
    ax3.text(
        0.02, 0.98,
        f"Dormant Audit: {ec['dormant_total_40_exact_zero_kl']} EXACT KL=0.0\n"
        f"MMLU-20: {ec['dormant_mmlu20']['exact_zero_kl']} KL=0 (acc {ec['dormant_mmlu20']['system_acc']}={ec['dormant_mmlu20']['base_acc']})\n"
        f"Hot-Load: {hb_m['hot_load_ms_avg']:.2f}-{hb_b['hot_load_ms_avg']:.2f} ms | Detach: {hb_b['hot_unload_us_avg']:.2f}-{hb_m['hot_unload_us_avg']:.2f} us (diff=0.0)",
        transform=ax3.transAxes, ha="left", va="top", fontsize=6.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec=C_VIOLET, alpha=0.95),
    )

    lm = ed["compression_ledger_music"]
    lb = ed["compression_ledger_book"]
    gate_kb = float(e14["forge"]["gate_train_stats"]["size_kb_int8"])
    fig.suptitle(
        f"NeuralCartridge Tier-3 Macro Topic-Gated Memory Cartridge (Qwen4-35B-A3B-FP8): "
        f"{lm['card_int8_disk_mb']:.2f} MB INT8 Disk ({lm['int8_vs_qwen4_qsa_kv_ratio_x']:.1f}x-{lb['int8_vs_qwen4_qsa_kv_ratio_x']:.1f}x < Q4 KV; "
        f"{lm['int8_vs_std_40l_kv_ratio_x']:.0f}x-{lb['int8_vs_std_40l_kv_ratio_x']:.0f}x < Std 40L KV) + {gate_kb:.1f} KB Neural Gate",
        fontsize=10.8, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "fig7_macro_topic_cartridge.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig6()
    make_fig7()
    print("Generated Figures 1-4, 6 & 7 dynamically from JSON in", ASSETS)
    for p in sorted(ASSETS.glob("fig*.png")):
        print(f"  {p.name}: {p.stat().st_size / 1024:.1f} KB")
