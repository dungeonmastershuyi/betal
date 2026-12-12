"""Generate publication-grade conference figures (vector PDF + 300-DPI PNG) for the Betal report.

Uses Matplotlib's built-in STIX-Sans TeX mathtext engine for clean, genuine mathematical
typesetting (true subscripts, superscripts, accents, and symbols) and reads all metrics
directly from dec12run/runs/ artifacts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-betal-paper")

import matplotlib as mpl
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np


DEC12_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = DEC12_ROOT / "runs"
OUT_DIR = DEC12_ROOT / "paper/figures"

# Crisp sans-serif prose paired with publication-grade STIX-Sans TeX mathtext
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "mathtext.default": "it",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe academic palette
C_NAVY = "#1F3A5F"
C_BLUE = "#2E6F9E"
C_TEAL = "#2A9D8F"
C_AMBER = "#D97706"
C_CORAL = "#C84B31"
C_SLATE = "#475569"
C_LIGHT_BLUE = "#EAF3FA"
C_LIGHT_TEAL = "#E8F6F4"
C_LIGHT_AMBER = "#FEF5E7"
C_LIGHT_CORAL = "#FCECE8"


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    fc: str = "#FFFFFF",
    ec: str = C_NAVY,
    lw: float = 1.3,
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    title_size: float = 8.4,
    sub_size: float = 7.2,
    title_y: float = 0.74,
    sub_y: float = 0.32,
    linespacing: float = 1.32,
    radius: float = 0.08,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx, y + h * title_y, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=zorder + 1,
        )
        ax.text(
            cx, y + h * sub_y, subtitle,
            ha="center", va="center", fontsize=sub_size,
            color=sub_color, linespacing=linespacing, zorder=zorder + 1,
        )
    else:
        ax.text(
            cx, y + h * 0.50, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, linespacing=1.2, zorder=zorder + 1,
        )


def _arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = C_SLATE,
    lw: float = 1.45,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.2,head_width=3.0",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _elbow(
    ax,
    pts: list[tuple[float, float]],
    *,
    color: str = C_SLATE,
    lw: float = 1.45,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_joinstyle="round", zorder=zorder)
    _arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls, zorder=zorder)


def make_fig1_architecture() -> None:
    """Figure 1: End-to-end Betal architecture diagram with clean TeX mathtext."""
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    ax.set_xlim(0.0, 12.8)
    ax.set_ylim(0.0, 5.4)
    ax.axis("off")

    bands = [
        (0.12, 0.20, 3.88, 4.74, C_LIGHT_BLUE, "#93C5FD", "STAGE 2  ·  Language-to-Game Scoring"),
        (4.26, 0.20, 2.42, 4.74, C_LIGHT_TEAL, "#5EEAD4", "STAGE 1 + M2 ceta"),
        (6.94, 0.20, 2.72, 4.74, C_LIGHT_AMBER, "#FCD34D", "STAGE 3  ·  Crazy Teacher"),
        (9.92, 0.20, 2.76, 4.74, C_LIGHT_CORAL, "#FCA5A5", "STAGE 4  ·  Student & Bot"),
    ]
    for bx, by, bw, bh, fc, ec, label in bands:
        panel = FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.0, alpha=0.55, zorder=1,
        )
        ax.add_patch(panel)
        ax.text(
            bx + bw / 2.0, by + bh - 0.20, label,
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_NAVY, zorder=2,
        )

    # --- STAGE 2 ---
    _box(
        ax, 0.27, 3.46, 3.58, 1.04,
        "Natural-Language Style Prompt",
        "\"White creates immediate tactical threats ...\nwhile Black reinforces attacked pieces defensively.\"",
        fc="#FFFFFF", ec=C_NAVY, lw=1.5, title_size=8.4, sub_size=6.9,
    )
    _box(
        ax, 0.27, 2.06, 1.67, 1.00,
        "BERT-Mini (MLM)",
        r"11.2M frozen weights" + "\n"
        r"Chess literature adapted" + "\n"
        r"(loss $3.58 \rightarrow 2.88$)",
        fc="#FFFFFF", ec=C_BLUE, title_size=8.1, sub_size=6.8,
    )
    _box(
        ax, 2.18, 2.06, 1.67, 1.00,
        "20k Game Ranker",
        r"3.01M self-attn + MHA" + "\n"
        r"Direct MECE targets" + "\n"
        r"$\rightarrow$ Softmax $p(g)$",
        fc="#FFFFFF", ec=C_BLUE, title_size=8.1, sub_size=6.8,
    )
    _box(
        ax, 0.27, 0.42, 3.58, 1.26,
        "Offline MECE Supervision & LLM Prompt Bank",
        "4-branch / 13-leaf MECE move tree (34 W/B shrunk axes)\n"
        "No blunder filtering · 1.71M legal choices (20k games)\n"
        "Qwen2.5-1.5B: 986 split-isolated ASCII prompts",
        fc="#F8FAFC", ec="#64748B", lw=1.0, title_size=7.9, sub_size=6.6, title_y=0.79, sub_y=0.34,
    )
    _arrow(ax, 1.10, 3.44, 1.10, 3.08, color=C_NAVY)
    _arrow(ax, 1.96, 2.56, 2.16, 2.56, color=C_BLUE)
    _arrow(ax, 3.02, 1.70, 3.02, 2.04, color="#64748B", ls="--", lw=1.2)

    # --- STAGE 1 + M2 ceta ---
    _box(
        ax, 4.41, 3.46, 2.12, 1.04,
        "Stage 1 Phase Splitter",
        r"Pure board-state monotonic:" + "\n"
        r"$P = 4Q + 2R + B + N$ & ranks" + "\n"
        r"$\rightarrow$ open / mid / endgame",
        fc="#FFFFFF", ec=C_TEAL, title_size=8.1, sub_size=6.8,
    )
    _box(
        ax, 4.41, 1.96, 2.12, 1.14,
        "M2 ceta Mapping",
        r"$\tilde{p}(g) = \min(1,\, p(g)/Q_{0.99})$" + "\n"
        r"$\mathrm{ceta}(g,c,\mathrm{ph}) \in [0.25,\, 1.0]$" + "\n"
        r"from MECE phase TV dist.",
        fc="#FFFFFF", ec=C_TEAL, lw=1.5, title_size=8.1, sub_size=6.9, title_y=0.78, sub_y=0.34,
    )
    _box(
        ax, 4.41, 0.42, 2.12, 1.18,
        "Per-Position Dual Targets",
        r"1.74M HalfKP positions:" + "\n"
        r"$s_W(i) = \tilde{p}(g)\cdot\mathrm{ceta}(g,\mathrm{W},\mathrm{ph})$" + "\n"
        r"$s_B(i) = \tilde{p}(g)\cdot\mathrm{ceta}(g,\mathrm{B},\mathrm{ph})$",
        fc="#F8FAFC", ec=C_TEAL, title_size=7.9, sub_size=6.7, title_y=0.78, sub_y=0.34,
    )
    _arrow(ax, 3.87, 2.54, 4.39, 2.54, color=C_NAVY, lw=1.6)
    _arrow(ax, 5.47, 3.44, 5.47, 3.12, color=C_TEAL)
    _arrow(ax, 5.47, 1.94, 5.47, 1.62, color=C_TEAL)

    # --- STAGE 3 Dual-Head Crazy Teacher ---
    _box(
        ax, 7.09, 3.46, 2.42, 1.04,
        "Shared HalfKP Trunk",
        r"Sparse HalfKP-40960 (stm, opp)" + "\n"
        r"EmbeddingBag($256{\times}2$) $\rightarrow 32 \rightarrow 32$" + "\n"
        r"(10.5M params, SGD)",
        fc="#FFFFFF", ec=C_AMBER, title_size=8.1, sub_size=6.7,
    )
    _box(
        ax, 7.09, 2.04, 1.15, 1.02,
        "Value Head",
        r"$32 \rightarrow 1$ (zero-sum)" + "\n"
        r"$0.4 \times \mathrm{BCE}$" + "\n"
        r"(outcomes only)",
        fc="#FFFBEB", ec="#B45309", lw=1.35, title_size=7.8, sub_size=6.5,
    )
    _box(
        ax, 8.36, 2.04, 1.15, 1.02,
        "Style Head",
        r"$32 \rightarrow 2$ (unsigned)" + "\n"
        r"$0.6 \times \mathrm{BCE}$" + "\n"
        r"$(s_{\mathrm{stm}},\, s_{\mathrm{opp}})$",
        fc="#FFFBEB", ec="#B45309", lw=1.35, title_size=7.8, sub_size=6.5,
    )
    _box(
        ax, 7.09, 0.42, 2.42, 1.26,
        "Parity-Safe Teacher Search",
        r"Root-perspective $\alpha$-$\beta$ ($w_s = 0.6$):" + "\n"
        r"$J_c = (1-w_s)\,v_c + w_s\,(2u_c - 1)$" + "\n"
        r"PV backup: $(v_{\mathrm{root}},\, u_W,\, u_B)$",
        fc="#FFFFFF", ec=C_AMBER, lw=1.4, title_size=8.0, sub_size=6.8, title_y=0.79, sub_y=0.34,
    )
    _elbow(ax, [(6.55, 1.01), (6.81, 1.01), (6.81, 3.98), (7.07, 3.98)], color=C_TEAL, lw=1.5)
    _arrow(ax, 7.66, 3.44, 7.66, 3.08, color="#B45309")
    _arrow(ax, 8.94, 3.44, 8.94, 3.08, color="#B45309")
    _arrow(ax, 7.66, 2.02, 7.90, 1.70, color="#B45309")
    _arrow(ax, 8.94, 2.02, 8.70, 1.70, color="#B45309")

    # --- STAGE 4 Student & Bot ---
    _box(
        ax, 10.07, 3.46, 2.46, 1.04,
        "Phase 1 · Historical PV",
        r"347k pos ($d_t = 2$ teacher PV)" + "\n"
        r"Val: $1/3$ teacher $+ 2/3$ result" + "\n"
        r"Style: $1/2$ teacher $+ 1/2$ ceta",
        fc="#FFFFFF", ec=C_CORAL, title_size=8.1, sub_size=6.8,
    )
    _box(
        ax, 10.07, 1.96, 2.46, 1.16,
        "Phases 2 & 3 · Self-Play",
        r"$d_p = 2,\; d_t = 3,\; d_s = 3$" + "\n"
        r"P2 ($45/50/5$) $\rightarrow$ P3 ($30/30/40$)" + "\n"
        r"$+15\%$ anchor · 40-game val+MECE",
        fc="#FFFFFF", ec=C_CORAL, title_size=8.1, sub_size=6.7,
    )
    _box(
        ax, 10.07, 0.42, 2.46, 1.18,
        "Final Betal Chess Engine",
        r"DualHeadNNUE (student-phase3)" + "\n"
        r"Parity-safe search · tunable $w_s$" + "\n"
        r"Verified on 20 locked test starts",
        fc=C_NAVY, ec=C_NAVY, lw=1.6, title_color="#FFFFFF", sub_color="#E2E8F0",
        title_size=8.2, sub_size=6.8, title_y=0.78, sub_y=0.33,
    )
    _elbow(ax, [(9.53, 1.14), (9.76, 1.14), (9.76, 3.98), (10.05, 3.98)], color=C_AMBER, lw=1.5)
    _elbow(ax, [(9.53, 0.92), (9.83, 0.92), (9.83, 2.54), (10.05, 2.54)], color=C_AMBER, lw=1.25, ls="--")
    _arrow(ax, 11.30, 3.44, 11.30, 3.14, color=C_CORAL, lw=1.5)
    _arrow(ax, 11.30, 1.94, 11.30, 1.62, color=C_CORAL, lw=1.6)

    ax.text(
        6.40, 5.20,
        "Betal End-to-End Architecture: Natural-Language Style Conditioning with Dual-Head Parity-Safe NNUE",
        ha="center", va="center", fontsize=10.6, fontweight="bold", color=C_NAVY,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig1_architecture.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig2_parity_fix() -> None:
    """Figure 2: Gate 4A Parity Bug vs. Dual-Head Root-Perspective Solution with TeX math."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.45), gridspec_kw={"wspace": 0.12})

    for ax in (ax1, ax2):
        ax.set_xlim(0.0, 5.8)
        ax.set_ylim(0.0, 4.4)
        ax.axis("off")

    # ---- Left Panel: Legacy Single-Head Parity Bug ----
    bg1 = FancyBboxPatch(
        (0.08, 0.12), 5.64, 4.12, boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=C_LIGHT_CORAL, edgecolor="#FCA5A5", lw=1.1, alpha=0.55, zorder=1,
    )
    ax1.add_patch(bg1)
    ax1.text(
        2.90, 4.02, "(a) Legacy Single-Head NNUE: Odd/Even Parity Cancellation",
        ha="center", va="center", fontsize=8.7, fontweight="bold", color="#991B1B",
    )

    _box(
        ax1, 1.45, 3.00, 2.90, 0.70,
        "Ply 0 · White to Move (Root)",
        r"Negamax maximizes $-\mathrm{reply}$ from child",
        fc="#FFFFFF", ec=C_CORAL, title_size=8.2, sub_size=7.1,
    )
    _box(
        ax1, 0.22, 1.52, 2.54, 0.98,
        "Ply 1 Leaf · Black to Move",
        r"$v(s_B) = 0.6\,\mathrm{style} + 0.4\,\mathrm{res}$" + "\n"
        r"Negated once: White gets $-0.6\,\mathrm{style}$" + "\n"
        r"$\rightarrow$ AVOIDS target style!",
        fc="#FEF2F2", ec="#DC2626", lw=1.4, title_size=8.0, sub_size=6.9,
        sub_color="#991B1B", title_y=0.79, sub_y=0.34,
    )
    _box(
        ax1, 3.04, 1.52, 2.54, 0.98,
        "Ply 2 Leaf · White to Move",
        r"$v(s_W) = 0.6\,\mathrm{style} + 0.4\,\mathrm{res}$" + "\n"
        r"Negated twice: White gets $+0.6\,\mathrm{style}$" + "\n"
        r"$\rightarrow$ CHASES target style!",
        fc="#FFFBEB", ec=C_AMBER, lw=1.4, title_size=8.0, sub_size=6.9,
        sub_color="#92400E", title_y=0.79, sub_y=0.34,
    )
    _box(
        ax1, 0.28, 0.28, 5.24, 0.96,
        "Root Cause: Unsigned Style Violates Zero-Sum Symmetry",
        r"Negamax requires $v(s_W) \approx -v(s_B)$. Adding $+0.6\,\mathrm{style}$ to both colors" + "\n"
        r"breaks symmetry, making odd depths ($1, 3$) and even depths ($2, 4$) cancel out.",
        fc="#FFFFFF", ec="#DC2626", lw=1.2, title_size=8.0, sub_size=6.9, title_y=0.75, sub_y=0.32,
    )

    _arrow(ax1, 2.30, 2.98, 1.58, 2.52, color="#DC2626", lw=1.5)
    _arrow(ax1, 3.50, 2.98, 4.22, 2.52, color=C_AMBER, lw=1.5)
    ax1.text(0.86, 2.77, "Depth 1 (odd)", ha="center", fontsize=7.3, fontweight="bold", color="#DC2626")
    ax1.text(4.92, 2.77, "Depth 2 (even)", ha="center", fontsize=7.3, fontweight="bold", color="#B45309")

    # ---- Right Panel: Dual-Head Root-Perspective Solution ----
    bg2 = FancyBboxPatch(
        (0.08, 0.12), 5.64, 4.12, boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=C_LIGHT_TEAL, edgecolor="#5EEAD4", lw=1.1, alpha=0.55, zorder=1,
    )
    ax2.add_patch(bg2)
    ax2.text(
        2.90, 4.02, "(b) Dual-Head NNUE + Root-Perspective Search (Gate 4A)",
        ha="center", va="center", fontsize=8.7, fontweight="bold", color="#115E59",
    )

    _box(
        ax2, 0.88, 3.00, 4.04, 0.70,
        "DualHeadNNUE Leaf Output (any ply)",
        r"Zero-sum $v_{\mathrm{stm}} \in [-1,\, 1]$   |   Unsigned $(u_W,\, u_B) \in [0,\, 1]^2$",
        fc="#FFFFFF", ec=C_TEAL, title_size=8.2, sub_size=7.1,
    )
    _box(
        ax2, 0.22, 1.52, 2.54, 0.98,
        r"Odd Ply ($s.\mathrm{turn} \neq c$)",
        r"$v_c = -v_{\mathrm{stm}}$  (zero-sum flipped)" + "\n"
        r"$u_c = u_{\mathrm{root}}$  (NEVER flipped!)" + "\n"
        r"Return $-J_c \rightarrow$ Root gets $+J_c$",
        fc="#F0FDFA", ec=C_TEAL, lw=1.4, title_size=8.0, sub_size=6.9,
        sub_color="#115E59", title_y=0.79, sub_y=0.34,
    )
    _box(
        ax2, 3.04, 1.52, 2.54, 0.98,
        r"Even Ply ($s.\mathrm{turn} = c$)",
        r"$v_c = +v_{\mathrm{stm}}$  (zero-sum aligned)" + "\n"
        r"$u_c = u_{\mathrm{root}}$  (NEVER flipped!)" + "\n"
        r"Return $+J_c \rightarrow$ Root gets $+J_c$",
        fc="#F0FDFA", ec=C_TEAL, lw=1.4, title_size=8.0, sub_size=6.9,
        sub_color="#115E59", title_y=0.79, sub_y=0.34,
    )
    _box(
        ax2, 0.28, 0.28, 5.24, 0.96,
        r"Parity-Invariant Objective: $J_c(s) = (1 - w_s)\,v_c(s) + w_s\,(2u_c(s) - 1)$",
        r"Verified: identical high-style move chosen across depths $1, 2, 3, 4$ for both" + "\n"
        r"White and Black; mate ($\pm 10^5$) overrides style; PV backs up $(v,\, u_W,\, u_B)$.",
        fc="#FFFFFF", ec=C_TEAL, lw=1.3, title_size=7.7, sub_size=6.8, title_y=0.75, sub_y=0.32,
    )

    _arrow(ax2, 2.30, 2.98, 1.58, 2.52, color=C_TEAL, lw=1.5)
    _arrow(ax2, 3.50, 2.98, 4.22, 2.52, color=C_TEAL, lw=1.5)
    ax2.text(0.86, 2.77, r"Depth $1, 3, \ldots$", ha="center", fontsize=7.3, fontweight="bold", color="#0F766E")
    ax2.text(4.92, 2.77, r"Depth $2, 4, \ldots$", ha="center", fontsize=7.3, fontweight="bold", color="#0F766E")

    fig.savefig(OUT_DIR / "fig2_parity_fix.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / "fig2_parity_fix.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig3_results() -> None:
    """Figure 3: Three-panel empirical results with clean TeX mathtext."""
    s2 = json.loads((RUNS_DIR / "stage2/ranker/complete.json").read_text())
    s3_curve = json.loads((RUNS_DIR / "stage3/flagship-p1/cal-lr004/curve.json").read_text())
    s4_test = json.loads((RUNS_DIR / "stage4/flagship-p1/final-test-eval/results.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), gridspec_kw={"wspace": 0.48})

    # ---- Panel (a): Stage 2 Held-Out Test Lift ----
    ax = axes[0]
    cats = ["Single-Axis\n($n=68$)", "Compound\n($n=68$)", "Balanced\nMean"]
    rk = [
        s2["heldout_test_ranker"]["single"]["mean_lift"],
        s2["heldout_test_ranker"]["compound"]["mean_lift"],
        s2["heldout_test_ranker"]["balanced_mean_lift"],
    ]
    lx = [
        s2["heldout_test_lexical"]["single"]["mean_lift"],
        s2["heldout_test_lexical"]["compound"]["mean_lift"],
        s2["heldout_test_lexical"]["balanced_mean_lift"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, rk, width=w, color=C_BLUE, label="Direct-MECE Ranker", zorder=3)
    b2 = ax.bar(x + w / 2, lx, width=w, color="#94A3B8", label="TF-IDF Lexical", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Mean Top-100 Percentile Lift")
    ax.set_title("(a) Stage 2 Unseen Prompt Retrieval")
    ax.set_ylim(0.0, 0.335)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.legend(frameon=False, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.annotate(
        "3.2×", xy=(1 - w / 2, rk[1] + 0.025), xytext=(1.0, 0.218),
        ha="center", fontsize=8.8, fontweight="bold", color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1),
    )

    # ---- Panel (b): Stage 3 Crazy Teacher Validation Curve ----
    ax = axes[1]
    epochs = [row["epoch"] for row in s3_curve]
    val_loss = [row["validation"]["total_loss"] for row in s3_curve]
    style_r = [row["validation"]["style_agreement"]["centered_within_outcome_correlation"] for row in s3_curve]

    l1, = ax.plot(epochs, val_loss, marker="o", color=C_NAVY, lw=1.8, markersize=5, label="Val Total Loss")
    ax.axvline(6, color=C_TEAL, ls="--", lw=1.2, alpha=0.85)
    ax.text(5.78, 0.5625, "Selected\n(Epoch 6)", ha="right", va="bottom", fontsize=7.6, color="#0F766E", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Total Loss (BCE)", color=C_NAVY)
    ax.tick_params(axis="y", labelcolor=C_NAVY)
    ax.set_xticks(epochs)
    ax.set_ylim(0.560, 0.583)
    ax.set_title("(b) Stage 3 Dual-Head Teacher")
    ax.grid(axis="y", alpha=0.22)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    l2, = ax_r.plot(epochs, style_r, marker="s", color=C_AMBER, lw=1.8, markersize=4.8, label=r"Within-Outcome $r$")
    ax_r.set_ylabel(r"Within-Outcome Style $r$", color="#B45309", labelpad=6)
    ax_r.tick_params(axis="y", labelcolor="#B45309")
    ax_r.set_ylim(0.30, 0.52)
    ax.legend([l1, l2], ["Val Total Loss", r"Style Corr. $r$"], frameon=False, loc="lower left", fontsize=7.6)

    # ---- Panel (c): Stage 4 Stockfish 19 ACPL + Odd-Depth Parity ----
    ax = axes[2]
    stages = ["Phase 1\n($d=2$)", "Phase 3\n($d=2$)", "Teacher\n($d=2$)", "Phase 3\n($d=3$)"]
    acpls = [
        s4_test["p1_styled_vs_neutral"]["stockfish_a"]["acpl"],
        s4_test["p3_d2_styled_vs_neutral"]["stockfish_a"]["acpl"],
        s4_test["teacher_vs_p3_sf"]["stockfish_a"]["acpl"],
        s4_test["p3_d3_styled_vs_neutral_odd_parity"]["stockfish_a"]["acpl"],
    ]
    colors = ["#94A3B8", C_BLUE, C_AMBER, C_TEAL]
    x = np.arange(len(stages))
    bars = ax.bar(x, acpls, width=0.55, color=colors, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel(r"Stockfish 19 ACPL ($\downarrow$ stronger)")
    ax.set_title("(c) Stage 4 Test Move Quality (SF d=10)")
    ax.set_ylim(0, 405)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    for bar, val in zip(bars, acpls):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.annotate(
        "Odd d=3 parity:\n0.500 score & +22.8% style",
        xy=(3, acpls[3] + 26), xytext=(2.05, 348),
        ha="center", fontsize=7.6, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.28", fc=C_LIGHT_TEAL, ec=C_TEAL, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
    )

    fig.savefig(OUT_DIR / "fig3_results.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / "fig3_results.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_parity_fix()
    make_fig3_results()
    print("Generated TeX-mathtext figures in", OUT_DIR)
