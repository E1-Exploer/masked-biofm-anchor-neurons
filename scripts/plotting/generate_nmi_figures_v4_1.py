#!/usr/bin/env python3
"""Generate 5 publication-grade Nature Machine Intelligence (NMI) figures (PDF + 300 DPI PNG)
strictly from verified experimental data in manuscript_zh_nmi_v4_1.md.
"""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(r"c:\Users\pc\Desktop\改稿\第二篇_晚层超级神经元\figures")
OUT.mkdir(parents=True, exist_ok=True)

# Global NMI publication styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"

def panel_label(ax, letter, x=-0.14, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left", color="black")

def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {stem}.pdf & {stem}.png")


# ==============================================================================
# FIGURE 1: Cross-modal & 2025 frontier atlas + causal falsification
# ==============================================================================
def make_fig1():
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), gridspec_kw={"wspace": 0.30, "hspace": 0.36})

    # Panel a: 22-model + 2025 frontier scatter (Depth % vs top1_cv)
    ax = axes[0, 0]
    models = [
        # (name, depth_pct, cv, modality, paradigm, dx, dy)
        ("Geneformer-V2-316M", 100.0, 0.037, "RNA", "MLM", -56, 12),
        ("CellFM-800M (2025)", 92.5, 0.031, "RNA", "MLM", -76, -10),
        ("C2S-Scale-2B", 7.7, 0.349, "RNA", "AR", 8, -3),
        ("Geneformer-V1-10M", 50.0, 0.085, "RNA", "MLM", 5, 4),
        ("Geneformer-V2-104M", 16.7, 0.081, "RNA", "MLM", 5, -10),
        ("UCE-650M", 3.0, 0.007, "RNA", "MLM", 6, 18),
        ("Tahoe-x1-70M", 100.0, 0.598, "RNA", "MLM", -38, 5),
        ("ESMC-600M (2025)", 97.2, 0.0052, "Prot", "MLM", -84, 6),
        ("ESM-2-650M", 84.8, 0.042, "Prot", "MLM", -40, 18),
        ("ESM-2-150M", 96.7, 0.049, "Prot", "MLM", -42, -14),
        ("ESM-2-3B", 66.7, 0.082, "Prot", "MLM", -28, 7),
        ("ESM-2-35M", 66.7, 0.065, "Prot", "MLM", 5, -9),
        ("ESM-2-8M", 66.7, 0.105, "Prot", "MLM", 5, 4),
        ("ESMC-300M", 93.3, 0.192, "Prot", "MLM", -36, 7),
        ("ESM3-1.4B", 97.9, 0.278, "Prot", "MLM", -30, 8),
        ("ProGen2-small", 100.0, 0.957, "Prot", "AR", -52, -10),
        ("NT-v2-500M", 100.0, 0.395, "DNA", "MLM", -62, -12),
        ("NT-v2-250M", 91.7, 0.118, "DNA", "MLM", -38, -2),
        ("NT-v2-50M", 70.8, 0.254, "DNA", "MLM", -24, 7),
        ("Caduceus-16L", 100.0, 0.471, "DNA", "Mean", -42, 4),
        ("Evo2-1B", 92.0, 0.237, "DNA", "AR", -28, -11),
        ("Evo2-7B", 93.8, 0.303, "DNA", "AR", -52, 16),
    ]
    markers = {"RNA": "o", "Prot": "s", "DNA": "^"}
    colors = {"MLM": C_BLUE, "AR": C_VERM, "Mean": C_ORANGE}

    # Highlight late-layer constant anchor zone
    ax.axvspan(80, 104, ymin=0.0, ymax=0.52, color=C_BLUE, alpha=0.07, zorder=0)
    ax.axhline(0.05, color=C_GRAY, linestyle="--", linewidth=0.8, alpha=0.8)
    ax.axvline(80.0, color=C_GRAY, linestyle=":", linewidth=0.8, alpha=0.8)
    ax.text(81.5, 0.0115, "Late-layer\nconstant zone\n(CV < 0.05)", fontsize=6.6, color=C_BLUE, fontweight="bold")

    key_labels = {"Geneformer-V2-316M", "CellFM-800M (2025)", "C2S-Scale-2B", "ESMC-600M (2025)", "ESM-2-650M", "NT-v2-500M", "ProGen2-small", "Evo2-7B", "UCE-650M"}
    for name, d, cv, mod, par, dx, dy in models:
        sz = 55 if name in key_labels else 28
        ec = "black" if name in {"ESMC-600M (2025)", "CellFM-800M (2025)", "Geneformer-V2-316M"} else "white"
        lw = 1.0 if ec == "black" else 0.5
        ax.scatter(d, cv, s=sz, marker=markers[mod], color=colors[par], edgecolor=ec, linewidth=lw, zorder=3)
        if name in key_labels:
            ax.annotate(name, (d, cv), xytext=(dx, dy), textcoords="offset points", fontsize=6.8,
                        fontweight="bold" if "2025" in name or "Geneformer-V2-316M" in name else "normal",
                        color=C_DARK, arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.5))

    ax.set_yscale("log")
    ax.set_xlim(-2, 106)
    ax.set_ylim(0.0025, 1.8)
    ax.set_xlabel("Peak-layer relative depth (%)")
    ax.set_ylabel("Cross-sample CV of peak channel (log)")
    ax.set_title("Cross-modal 22-model & 2025 frontier atlas")
    leg_els = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, label="Bidirectional MLM", markersize=6),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_VERM, label="Autoregressive (AR)", markersize=6),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GRAY, label="RNA", markersize=5.5),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_GRAY, label="Protein", markersize=5.5),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_GRAY, label="DNA", markersize=5.5),
    ]
    ax.legend(handles=leg_els, loc="lower left", frameon=True, framealpha=0.9, ncol=2, fontsize=6.6)
    panel_label(ax, "a")

    # Panel b: Matched-input PBMC comparison (Geneformer-V2-316M vs C2S-Scale-2B)
    ax = axes[0, 1]
    cats = ["Peak Depth\n(%)", "Cross-Sample\nCV (×100)", "log10(Top1/\nMean)"]
    gf_v = [100.0, 3.7, np.log10(1279.0) * 25]  # scaled visually? Better: clean 2-axis or normalized bars
    # Actually let's plot direct side-by-side 2-metric grouped bars with exact value annotations!
    x = np.arange(2)
    w = 0.34
    bars1 = ax.bar(x - w/2, [100.0, 7.7], width=w, color=[C_BLUE, C_VERM], alpha=0.88, label="Peak relative depth (%)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bars2 = ax2.bar(x + w/2, [0.037, 0.349], width=w, color=[C_SKY, C_ORANGE], edgecolor=C_DARK, linewidth=0.7, hatch="//", label="Peak channel CV")
    ax.set_xticks(x)
    ax.set_xticklabels(["Geneformer-V2-316M\n(Bidirectional MLM, L18/18)", "C2S-Scale-2B\n(Autoregressive, L2/26)"])
    ax.set_ylabel("Peak relative depth (%)", color=C_DARK)
    ax2.set_ylabel("Cross-sample CV", color=C_DARK)
    ax.set_ylim(0, 122)
    ax2.set_ylim(0, 0.45)
    for b, txt in zip(bars1, ["100.0%\n(L18/18)", "7.7%\n(L2/26)"]):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.5, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b, txt in zip(bars2, ["CV = 0.037\n(Constant)", "CV = 0.349\n(Dynamic)"]):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_title("Matched 256-cell PBMC: MLM vs. Autoregressive")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", frameon=False, fontsize=7.3)
    panel_label(ax, "b")

    # Panel c: 2025 Frontier Architectures (ESMC-600M vs CellFM-800M)
    ax = axes[1, 0]
    metrics = ["Top1 / Mean\n(Isolation)", "[CLS] / Non-[CLS]\nSelectivity", "1 / CV\n(Constancy)"]
    esmc_vals = [1026.6, 7532.0, 1.0 / 0.0052]
    cellfm_vals = [14.5, 3.46, 1.0 / 0.0309]
    gf_hlca_vals = [1607.2, 152.1, 1.0 / 0.0677]
    x = np.arange(len(metrics))
    w = 0.25
    b1 = ax.bar(x - w, esmc_vals, width=w, color=C_BLUE, label="ESMC-600M (2025 SwiGLU, L35 #402)")
    b2 = ax.bar(x, gf_hlca_vals, width=w, color=C_GREEN, label="Geneformer-V2 (HLCA, L17 #1785)")
    b3 = ax.bar(x + w, cellfm_vals, width=w, color=C_VERM, label="CellFM-800M (2025 RetNet, L37 #101)")
    ax.set_yscale("log")
    ax.set_ylim(1, 35000)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Ratio (log scale)")
    ax.set_title("2025 frontier architectures: strong vs. weak isolation")
    for bars in [b1, b2, b3]:
        for b in bars:
            v = b.get_height()
            lbl = f"{v:,.0f}×" if v >= 100 else f"{v:.1f}×"
            ax.text(b.get_x() + b.get_width()/2, v * 1.18, lbl, ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.8)
    panel_label(ax, "c")

    # Panel d: Causal falsification of 3 LLM hypotheses on L17 #1785
    ax = axes[1, 1]
    intervs = [
        "LN norm proxy\n(Entropy neuron)",
        "Top-1 scalar\n(Super weight)",
        "Top-4 scalars\n(Super weight)",
        "Top-16 scalars\n(Super weight)",
        "Top-3 attn heads\n(Attn sink)",
        "Full column\n(L17 #1785)"
    ]
    vals = [-4.23, -0.92, 1.13, 14.87, 12.25, 94.36]
    cols = [C_GRAY, C_GRAY, C_GRAY, C_ORANGE, C_ORANGE, C_BLUE]
    y = np.arange(len(intervs))
    bars = ax.barh(y, vals, color=cols, height=0.58)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(intervs, fontsize=7.4)
    ax.set_xlim(-18, 112)
    ax.set_xlabel("Directional drift explained / eliminated (%)")
    ax.set_title("Causal falsification of LLM hypotheses (L17 #1785)")
    for b, v in zip(bars, vals):
        xp = v + 2.2 if v >= 0 else v - 2.2
        ha = "left" if v >= 0 else "right"
        ax.text(xp, b.get_y() + b.get_height()/2, f"{v:+.1f}%", va="center", ha=ha, fontsize=7.4,
                fontweight="bold" if v > 50 else "normal")
    panel_label(ax, "d")

    save_fig(fig, "Fig1_cross_modal_atlas")


# ==============================================================================
# FIGURE 2: HLCA 300-donor IPF deconfounding, LOSO stability & gene decoding
# ==============================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw={"wspace": 0.34})

    # Panel a: Cross-generation IPF mediation collapse vs study-robust neurons
    ax = axes[0]
    neurons = ["GF L17\n#1785\n(Anchor)", "CellFM\nL37 #101\n(2025)", "GF L17\n#1326\n(Batch)", "GF L16\n#2969\n(Indep.)", "GF L17\n#2415\n(Indep.)"]
    p_univ = [-np.log10(2.28e-4), -np.log10(1.38e-3), -np.log10(6.01e-15), -np.log10(2.42e-12), -np.log10(1.98e-8)]
    p_deconf = [-np.log10(0.239), -np.log10(0.198), -np.log10(2.00e-7), -np.log10(6.34e-7), -np.log10(1.85e-6)]
    p_study = [-np.log10(0.020), -np.log10(0.550), -np.log10(0.091), -np.log10(4.38e-5), -np.log10(1.35e-3)]
    x = np.arange(len(neurons))
    w = 0.25
    ax.bar(x - w, p_univ, width=w, color=C_GRAY, alpha=0.85, label="Univariate IPF")
    ax.bar(x, p_deconf, width=w, color=C_SKY, label="OLS (no study)")
    ax.bar(x + w, p_study, width=w, color=C_BLUE, label="OLS (+48 studies)")
    ax.axhline(-np.log10(0.05), color=C_VERM, linestyle="--", linewidth=0.9, label="p = 0.05")
    ax.set_xticks(x)
    ax.set_xticklabels(neurons, fontsize=6.6)
    ax.set_ylabel("-log10(p-value)")
    ax.set_ylim(0, 16.5)
    ax.set_title("HLCA 300-donor IPF deconfounding")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.8)
    panel_label(ax, "a")

    # Panel b: Leave-One-Study-Out (LOSO) across 5 IPF studies
    ax = axes[1]
    loso_names = ["L16 #2969\n(5/5 p<0.05)", "L17 #2415\n(5/5 p<0.05)", "L17 #1785\n(0/5, Anchor)", "L17 #1326\n(3/5, Sign flip)"]
    b_min = [0.2103, 0.0947, 0.0389, -0.2325]
    b_med = [0.2592, 0.1101, 0.0580, 0.1133]
    b_max = [0.2992, 0.1306, 0.0670, 0.1337]
    cols = [C_GREEN, C_BLUE, C_GRAY, C_VERM]
    y = np.arange(len(loso_names))
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    for i in range(len(loso_names)):
        ax.plot([b_min[i], b_max[i]], [y[i], y[i]], color=cols[i], linewidth=2.5, zorder=2)
        ax.scatter([b_min[i], b_max[i]], [y[i], y[i]], color=cols[i], s=28, zorder=3)
        ax.scatter([b_med[i]], [y[i]], color=cols[i], edgecolor="black", s=65, zorder=4)
        ax.text(b_max[i] + 0.015, y[i], f"med {b_med[i]:+.2f}", va="center", fontsize=7.2, fontweight="bold", color=cols[i])
    ax.set_yticks(y)
    ax.set_yticklabels(loso_names, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.28, 0.43)
    ax.set_xlabel("Standardized IPF β across 5 LOSO folds")
    ax.set_title("Leave-one-study-out (LOSO) stability")
    panel_label(ax, "b")

    # Panel c: End-to-end causal gene decoding contrast
    ax = axes[2]
    ch_names = ["L17 #1785\n(Background\nsubtractor)", "L17 #2415\n(S100A4/SLPI↑\nMT-OXPHOS↓)", "L16 #2969\n(EGFR/RPL↑\nMT/LUM↓)"]
    rhos = [-0.419, 0.125, 0.228]
    cols = [C_VERM, C_BLUE, C_GREEN]
    x = np.arange(len(ch_names))
    bars = ax.bar(x, rhos, width=0.52, color=cols)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ch_names, fontsize=7.0)
    ax.set_ylim(-0.55, 0.36)
    ax.set_ylabel("Spearman ρ (clamp logit shift vs. lung freq.)")
    ax.set_title("Causal gene decoding separates anchors")
    for b, v in zip(bars, rhos):
        yp = v + 0.02 if v >= 0 else v - 0.025
        va = "bottom" if v >= 0 else "top"
        ax.text(b.get_x() + b.get_width()/2, yp, f"ρ = {v:+.3f}", ha="center", va=va, fontsize=7.8, fontweight="bold")
    panel_label(ax, "c")

    save_fig(fig, "Fig2_hlca_clinical_deconfounding")


# ==============================================================================
# FIGURE 3: NVFP4 physics, HLCA IPF DE collapse & ESMC-600M pathogenic miss-calling
# ==============================================================================
def make_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), gridspec_kw={"wspace": 0.30, "hspace": 0.38})

    # Panel a: Static weight vs activation share in NVFP4 block-16 (HLCA 512 cells)
    ax = axes[0, 0]
    bnds = ["CD8_T / NK\n(Resident immune)", "Macrophage / AT2\n(Parenchymal)"]
    wgt_s = [98.71, 90.29]
    act_s = [1.29, 9.71]
    x = np.arange(len(bnds))
    ax.bar(x, wgt_s, width=0.46, color=C_BLUE, label="Static weight error (γ̃·μ)")
    ax.bar(x, act_s, bottom=wgt_s, width=0.46, color=C_ORANGE, label="Activation rounding (α·E[ε])")
    ax.set_xticks(x)
    ax.set_xticklabels(bnds)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Share of coherent boundary drift (%)")
    ax.set_title("HLCA NVFP4 block-16 drift decomposition\n(100% block-max rate; 97.6% exact agreement)")
    for i, wv in enumerate(wgt_s):
        ax.text(x[i], wv / 2, f"{wv:.2f}%", ha="center", va="center", color="white", fontsize=9.0, fontweight="bold")
        ax.text(x[i], 102, f"Act: {act_s[i]:.2f}%", ha="center", va="bottom", color=C_DARK, fontsize=7.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    panel_label(ax, "a")

    # Panel b: HLCA IPF pseudobulk DE Jaccard (Macrophage, AT2, CD8_T 7 vs 30)
    ax = axes[0, 1]
    cts = ["Macrophage\n(27 vs 61)", "AT2\n(5 vs 38)", "CD8_T (rot=on)\n(7 vs 30)", "CD8_T (rot=off)\n(7 vs 30)"]
    j_unp = [0.8735, 0.9137, 0.2911, 0.2143]
    j_p48 = [0.8811, 0.9137, 0.3418, 0.6304]
    x = np.arange(len(cts))
    w = 0.34
    b1 = ax.bar(x - w/2, j_unp, width=w, color=C_VERM, label="NVFP4 Unprotected (2.39×)")
    b2 = ax.bar(x + w/2, j_p48, width=w, color=C_GREEN, label="Protect 48ch (0.018%, +1.9% lat.)")
    ax.set_xticks(x)
    ax.set_xticklabels(cts, fontsize=7.2)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("IPF pseudobulk DE Jaccard vs. BF16")
    ax.set_title("Silent 1% global flip collapses CD8_T IPF DE")
    for bars in [b1, b2]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.annotate("+41.6 pp\n(55→12 lost)", xy=(3 + w/2, 0.63), xytext=(2.25, 0.78),
                fontsize=7.3, fontweight="bold", color=C_GREEN,
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2))
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.0)
    panel_label(ax, "b")

    # Panel c: 2025 ESMC-600M Ranking invariance paradox (Spearman rho vs LLR mean shift)
    ax = axes[1, 0]
    prots = ["MSH2_HUMAN", "HSP82_YEAST", "ADRB2_HUMAN"]
    rho_ref = [0.3745, 0.3803, 0.5707]
    rho_q = [0.3942, 0.3538, 0.5685]
    shifts = [0.9843, 0.7468, 1.0554]
    x = np.arange(len(prots))
    w = 0.28
    ax.bar(x - w/2, rho_ref, width=w, color=C_GRAY, label="BF16 Spearman ρ")
    ax.bar(x + w/2, rho_q, width=w, color=C_SKY, label="NVFP4 Spearman ρ (masked!)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, shifts, color=C_VERM, marker="D", markersize=7, linewidth=2.0, label="Mean LLR shift (+nats)")
    for i, s in enumerate(shifts):
        ax2.text(x[i], s + 0.06, f"+{s:.2f} nats", ha="center", va="bottom", color=C_VERM, fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(prots)
    ax.set_ylim(0, 0.75)
    ax2.set_ylim(0, 1.35)
    ax.set_ylabel("DMS Spearman ρ")
    ax2.set_ylabel("Systematic LLR shift (+nats)", color=C_VERM)
    ax.set_title("2025 ESMC-600M: Spearman hides +1 nat shift")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.9, fontsize=6.8)
    panel_label(ax, "c")

    # Panel d: Unidirectional pathogenic miss-calling at LLR < -7.5
    ax = axes[1, 1]
    miss = [33, 43, 45]
    fp = [3, 4, 1]
    kappas = [0.833, 0.830, 0.957]
    x = np.arange(len(prots))
    w = 0.34
    b1 = ax.bar(x - w/2, miss, width=w, color=C_VERM, label="Missed pathogenic (FN)")
    b2 = ax.bar(x + w/2, fp, width=w, color=C_BLUE, label="False pathogenic (FP)")
    ax.set_xticks(x)
    ax.set_xticklabels(prots)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Mutants flipping across LLR < −7.5 (n=400)")
    ax.set_title("2025 ESMC-600M clinical cutoff miss-calling")
    for i in range(len(prots)):
        ax.text(x[i] - w/2, miss[i] + 1.2, f"{miss[i]}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_VERM)
        ax.text(x[i] + w/2, fp[i] + 1.2, f"{fp[i]}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
        ax.text(x[i], miss[i] + 6.5, f"κ = {kappas[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec=C_VERM, lw=0.7))
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    panel_label(ax, "d")

    save_fig(fig, "Fig3_nvfp4_physics_clinical_failures")


# ==============================================================================
# FIGURE 4: 2x2 double dissociation, zero-point calibration & CellFM boundary
# ==============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), gridspec_kw={"wspace": 0.32})

    # Panel a: 2025 ESMC-600M 2x2 double dissociation
    ax = axes[0]
    prots = ["MSH2", "HSP82", "ADRB2", "A4D664*"]
    cls_p96 = [12.67, 28.99, 27.19, 40.65]
    cls_r96 = [1.21, 0.44, 1.09, -0.18]
    llr_p96 = [-0.09, 3.55, 3.11, np.nan]  # A4D664 low-signal denominator shaded/omitted
    x = np.arange(len(prots))
    w = 0.26
    ax.axvspan(2.55, 3.45, color="#F3F4F6", zorder=0)
    ax.bar(x - w, cls_p96, width=w, color=C_BLUE, label="[CLS] drift red. (prot96)")
    ax.bar(x, cls_r96, width=w, color=C_GRAY, label="[CLS] drift red. (rand96)")
    ax.bar(x[:3] + w, llr_p96[:3], width=w, color=C_VERM, label="[MASK] LLR red. (prot96)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.text(3.0, 2.0, "Low-signal\nLLR (0/0)", ha="center", va="bottom", fontsize=6.5, color=C_GRAY, style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(prots)
    ax.set_ylim(-6, 49)
    ax.set_ylabel("Drift reduction (%)")
    ax.set_title("2025 ESMC-600M: 2×2 double dissociation")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.8)
    panel_label(ax, "a")

    # Panel b: Unlabeled 16- and 32-mutant zero-point bias calibration rescue
    ax = axes[1]
    p3 = ["MSH2", "HSP82", "ADRB2"]
    raw_m = [33.0, 43.0, 45.0]
    c16_m = [23.4, 16.7, 24.6]
    c32_m = [23.1, 17.2, 25.2]
    x = np.arange(len(p3))
    w = 0.25
    b1 = ax.bar(x - w, raw_m, width=w, color=C_VERM, label="Unadjusted NVFP4")
    b2 = ax.bar(x, c16_m, width=w, color=C_ORANGE, label="16-mut zero-point cal.")
    b3 = ax.bar(x + w, c32_m, width=w, color=C_GREEN, label="32-mut zero-point cal.")
    reds = ["-29%", "-61%", "-45%"]
    for i in range(len(p3)):
        ax.text(x[i], c16_m[i] + 1.2, reds[i], ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(p3)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Missed pathogenic calls at LLR < −7.5")
    ax.set_title("Zero-point calibration rescue & diffusion floor")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.8)
    panel_label(ax, "b")

    # Panel c: Three necessary conditions — Geneformer vs CellFM-800M vs NT-v2-500M
    ax = axes[2]
    cases = ["Geneformer\n(HLCA rot=on)\n3ch / 12ch", "CellFM-800M\n(2025 RetNet)\n6–96ch", "NT-v2-500M\n(DNA high-CV)\nTop-K ch"]
    # Plot max JSD reduction achieved
    vals = [61.32, 0.22, -123.3]
    # Better: clip negative visual cleanly or plot [0..70%] for positive and annotate NT-v2!
    # Actually let's plot exact JSD values before vs after for Geneformer (scaled) & CellFM! Even cleaner: % JSD reduction with broken/annotated bar for NT-v2
    y = np.arange(3)
    cols = [C_GREEN, C_VERM, C_GRAY]
    # Plot CellFM (0.22%), Geneformer 3ch (39.25%), Geneformer 12ch (61.32%)!
    cats_c = ["Geneformer\n12ch (rot=on)\n[CLS]+LowCV+Isol.", "Geneformer\n3ch (rot=on)\n[CLS]+LowCV+Isol.", "CellFM-800M\n96ch (Weak Isol.\n14.5×, 3.46× CLS)", "NT-v2-500M\nHigh-CV (0.395)\n(Splice: +55.4%)"]
    v_c = [61.32, 39.25, 0.22, -25.0]  # represent negative as -25 visual bar with exact "-123% avg" label
    cols_c = [C_GREEN, C_BLUE, C_VERM, C_GRAY]
    yc = np.arange(len(cats_c))
    bars = ax.barh(yc, v_c, color=cols_c, height=0.55)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(yc)
    ax.set_yticklabels(cats_c, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(-42, 82)
    ax.set_xlabel("Global JSD reduction (%)")
    ax.set_title("Three necessary conditions for protection")
    lbls = ["+61.3%", "+39.3%", "+0.22%\n(87% collapse)", "−123% avg\n(high CV)"]
    for b, v, l in zip(bars, v_c, lbls):
        if v >= 0:
            ax.text(v + 2.0, b.get_y() + b.get_height()/2, l, va="center", ha="left", fontsize=7.0, fontweight="bold")
        else:
            ax.text(2.5, b.get_y() + b.get_height()/2, l, va="center", ha="left", fontsize=7.0, fontweight="bold", color=C_DARK)
    panel_label(ax, "c")

    save_fig(fig, "Fig4_double_dissociation_boundaries")


# ==============================================================================
# FIGURE 5: 500k-cell HLCA 5-architecture pretraining + MeanPool 1/sqrt(T) + M2 L6
# ==============================================================================
def make_fig5():
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), gridspec_kw={"wspace": 0.30, "hspace": 0.38})

    # Panel a: 5 architectures BF16 10-class Acc & 301-donor IPF Purity
    ax = axes[0, 0]
    archs = ["M0\nBase", "M1\nUnb", "M2\nTech", "M2\nDetr", "M2+\nMean", "M3\nSp64"]
    acc = [33.47, 93.33, 94.55, 94.21, 93.99, 93.49]
    pur = [0.21, 2.02, 4.43, 3.35, 2.83, 1.69]
    x = np.arange(len(archs))
    w = 0.35
    b1 = ax.bar(x - w/2, acc, width=w, color=C_SKY, label="BF16 10-class Acc (%)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + w/2, pur, width=w, color=C_GREEN, label="301-donor IPF purity")
    ax.set_xticks(x)
    ax.set_xticklabels(archs, fontsize=7.5)
    ax.set_ylim(0, 126)
    ax2.set_ylim(0, 6.0)
    ax.set_ylabel("Donor-held-out BF16 Acc (%)")
    ax2.set_ylabel("IPF purity |ρ_fib| / (|ρ_seq| + 0.05)", color=C_GREEN)
    ax.set_title("500k-cell HLCA pretraining: accuracy & IPF purity")
    for i in [2, 5]:
        if i == 2:
            ax2.text(x[i] + w/2, pur[i] - 0.55, f"{pur[i]:.2f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
        else:
            ax2.text(x[i] + w/2, pur[i] + 0.14, f"{pur[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GREEN)
    ax.text(x[2] - w/2, acc[2] + 2.5, "94.6%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_BLUE)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.9, fontsize=6.9)
    panel_label(ax, "a")

    # Panel b: Zero-protection NVFP4 rot=off vs rot=on 10-class JSD (log scale)
    ax = axes[0, 1]
    jsd_off = [1.000, 0.072554, 0.000172, 0.000798, 0.030539, 0.215317]
    jsd_on = [1.000, 0.039958, 0.026402, 0.020476, 0.056413, 0.068985]
    x = np.arange(len(archs))
    w = 0.34
    ax.bar(x - w/2, jsd_off, width=w, color=C_BLUE, label="NVFP4 rot=off")
    ax.bar(x + w/2, jsd_on, width=w, color=C_VERM, label="NVFP4 rot=on")
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 3.0)
    ax.set_xticks(x)
    ax.set_xticklabels(archs, fontsize=7.5)
    ax.set_ylabel("Zero-protection 10-class JSD (log)")
    ax.set_title("M2_TechCond cuts rot=off JSD 422×; M3 & MeanPool backfire")
    ax.annotate("422× drop\n(0.00017)", xy=(2 - w/2, 0.00024), xytext=(1.45, 0.25),
                fontsize=7.0, fontweight="bold", color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0))
    ax.annotate("M3 backfire\n(704:0 flips)", xy=(5 - w/2, 0.215), xytext=(3.85, 0.65),
                fontsize=7.0, fontweight="bold", color=C_VERM,
                arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0))
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.2)
    panel_label(ax, "b")

    # Panel c: Empirical 1/sqrt(T) coherent-bias purification on M2_TechCond_MeanPool
    ax = axes[1, 0]
    T_vals = [1, 16, 64, 256, 511]
    coh_off = [0.7638, 0.5533, 0.4988, 0.6139, 0.7442]
    rms_off = [1.2295, 0.5187, 0.3802, 0.3454, 0.3272]
    rat_off = [0.5507, 0.7434, 0.7998, 0.8817, 0.9268]
    rat_on = [0.5213, 0.7412, 0.8253, 0.8964, 0.9393]

    ax.plot(T_vals, rms_off, color=C_ORANGE, marker="s", linewidth=2.0, label="Random RMS error (rot=off, ↓3.76×)")
    ax.plot(T_vals, coh_off, color=C_BLUE, marker="o", linewidth=2.0, linestyle="--", label="Coherent norm ||E[dh]|| (flat)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(T_vals, rat_off, color=C_VERM, marker="^", linewidth=2.2, label="Coherent ratio (rot=off)")
    ax2.plot(T_vals, rat_on, color=C_PURPLE, marker="v", linewidth=1.8, linestyle=":", label="Coherent ratio (rot=on)")
    ax.set_xscale("log")
    ax.set_xticks(T_vals)
    ax.set_xticklabels([str(t) for t in T_vals])
    ax.set_ylim(0.15, 1.65)
    ax2.set_ylim(0.42, 1.15)
    ax.set_xlabel("Pooled token count T (log scale)")
    ax.set_ylabel("Error norm (L2)")
    ax2.set_ylabel("Coherent drift ratio (coh_ratio)", color=C_VERM)
    ax.set_title("Empirical 1/√T coherent-bias purification (MeanPool)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.2)
    panel_label(ax, "c")

    # Panel d: M2_TechCond layer-by-layer rot=off vs rot=on residual drift & L6 sign flip
    ax = axes[1, 1]
    layers = np.arange(1, 7)
    m2_off = [139.8, 340.5, 418.8, 543.0, 874.3, 1638.2]
    m2_on = [149.9, 388.3, 418.3, 561.2, 994.4, 2251.7]
    cos_dir = [0.0235, 0.3066, 0.2176, 0.0382, -0.1266, -0.5114]
    w = 0.34
    ax.bar(layers - w/2, m2_off, width=w, color=C_BLUE, label="rot=off coh_norm")
    ax.bar(layers + w/2, m2_on, width=w, color=C_VERM, label="rot=on coh_norm")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.axhline(0, color=C_GRAY, linestyle="--", linewidth=0.8)
    ax2.plot(layers, cos_dir, color=C_DARK, marker="o", linewidth=2.0, label="cos(rot=off, rot=on)")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_ylim(0, 2750)
    ax2.set_ylim(-0.70, 0.55)
    ax.set_xlabel("Transformer layer (M2_TechCond)")
    ax.set_ylabel("Residual coherent drift norm")
    ax2.set_ylabel("Drift direction cosine", color=C_DARK)
    ax.set_title("M2_TechCond rot=on divergence erupts at L6")
    ax.annotate("+37.5% at L6\ncos = −0.511", xy=(6 + w/2, 2252), xytext=(3.6, 2180),
                fontsize=7.3, fontweight="bold", color=C_VERM,
                arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.9, fontsize=6.8)
    panel_label(ax, "d")

    save_fig(fig, "Fig5_hlca_500k_pretraining")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("[ALL 5 NMI FIGURES GENERATED SUCCESSFULLY]")
