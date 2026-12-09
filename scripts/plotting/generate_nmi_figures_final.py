#!/usr/bin/env python3
"""Generate 5 publication-grade Nature Machine Intelligence (NMI) figures (PDF + 300 DPI PNG)
strictly aligned with manuscript_zh_nmi_final.md (zero CD8_T/NK overlap, strict 52 IPF,
pre-registered ESMC-300M 5-arm comparison, 3-seed M1 vs M2, 6/6 frozen [CLS]->MeanPool,
and HLCA IPF myeloid clinical collapse).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(r"c:\Users\pc\Desktop\改稿\第二篇_晚层超级神经元\figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.2,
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
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color="black")


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {stem}.pdf & {stem}.png")


# ==============================================================================
# FIGURE 1: Cross-modal & 2025 frontier atlas + causal falsification
# ==============================================================================
def make_fig1():
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), gridspec_kw={"wspace": 0.30, "hspace": 0.36})

    # Panel a: 22-model + 2025 frontier scatter (Depth % vs top1_cv)
    ax = axes[0, 0]
    models = [
        ("Geneformer-V2-316M", 100.0, 0.037, "RNA", "MLM", -58, 12),
        ("CellFM-800M (2025)", 92.5, 0.031, "RNA", "MLM", -92, -10),
        ("C2S-Scale-2B", 7.7, 0.349, "RNA", "AR", 8, -3),
        ("Geneformer-V1-10M", 50.0, 0.085, "RNA", "MLM", 5, 4),
        ("Geneformer-V2-104M", 16.7, 0.081, "RNA", "MLM", 5, -10),
        ("UCE-650M", 3.0, 0.007, "RNA", "MLM", 6, 18),
        ("Tahoe-x1-70M", 100.0, 0.598, "RNA", "MLM", -38, 5),
        ("ESMC-600M (1-prot)", 97.2, 0.0052, "Prot", "MLM", -88, 6),
        ("ESM-2-650M", 84.8, 0.042, "Prot", "MLM", -42, 18),
        ("ESM-2-150M", 96.7, 0.049, "Prot", "MLM", -42, -14),
        ("ESM-2-3B", 66.7, 0.0964, "Prot", "MLM", -28, 7),
        ("ESM-2-35M", 66.7, 0.0567, "Prot", "MLM", 5, -9),
        ("ESM-2-8M", 66.7, 0.105, "Prot", "MLM", 5, 4),
        ("ESMC-300M", 93.3, 0.278, "Prot", "MLM", -36, 7),
        ("ESM3-1.4B", 97.9, 0.216, "Prot", "MLM", -30, 8),
        ("ProGen2-small", 100.0, 0.957, "Prot", "AR", -52, -10),
        ("NT-v2-500M", 100.0, 0.395, "DNA", "MLM", -62, -12),
        ("NT-v2-250M", 70.8, 0.118, "DNA", "MLM", -38, -2),
        ("NT-v2-50M", 91.7, 0.254, "DNA", "MLM", -24, 7),
        ("Caduceus-16L", 100.0, 0.471, "DNA", "Mean", -42, 4),
        ("Evo2-1B", 92.0, 0.303, "DNA", "AR", -28, -11),
        ("Evo2-7B", 93.8, 0.237, "DNA", "AR", -52, 16),
    ]
    markers = {"RNA": "o", "Prot": "s", "DNA": "^"}
    colors = {"MLM": C_BLUE, "AR": C_VERM, "Mean": C_ORANGE}

    ax.axvspan(80, 104, ymin=0.0, ymax=0.52, color=C_BLUE, alpha=0.07, zorder=0)
    ax.axhline(0.05, color=C_GRAY, linestyle="--", linewidth=0.8, alpha=0.8)
    ax.axvline(80.0, color=C_GRAY, linestyle=":", linewidth=0.8, alpha=0.8)
    ax.text(81.5, 0.0095, "Late-layer\nconstant zone\n(CV < 0.05)", fontsize=6.4, color=C_BLUE, fontweight="bold")

    key_labels = {
        "Geneformer-V2-316M", "CellFM-800M (2025)", "C2S-Scale-2B",
        "ESMC-600M (1-prot)", "ESM-2-650M", "NT-v2-500M",
        "ProGen2-small", "Evo2-7B", "UCE-650M"
    }
    for name, d, cv, mod, par, dx, dy in models:
        sz = 55 if name in key_labels else 28
        ec = "black" if name in {"ESMC-600M (1-prot)", "CellFM-800M (2025)", "Geneformer-V2-316M"} else "white"
        lw = 1.0 if ec == "black" else 0.5
        ax.scatter(d, cv, s=sz, marker=markers[mod], color=colors[par], edgecolor=ec, linewidth=lw, zorder=3)
        if name in key_labels:
            ax.annotate(name, (d, cv), xytext=(dx, dy), textcoords="offset points", fontsize=6.7,
                        fontweight="bold" if ("2025" in name or "ESMC-600M" in name or "Geneformer-V2-316M" in name) else "normal",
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
    ax.legend(handles=leg_els, loc="lower left", frameon=True, framealpha=0.9, ncol=2, fontsize=6.5)
    panel_label(ax, "a")

    # Panel b: Matched-input 256-cell PBMC comparison
    ax = axes[0, 1]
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
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.5, txt, ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for b, txt in zip(bars2, ["CV = 0.037\n(Constant)", "CV = 0.349\n(Dynamic)"]):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012, txt, ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_title("Matched 256-cell PBMC: MLM vs. Autoregressive")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", frameon=False, fontsize=7.2)
    panel_label(ax, "b")

    # Panel c: 2025 Frontier Architectures
    ax = axes[1, 0]
    metrics = ["Top1 / Mean\n(Isolation)", "[CLS] / Non-[CLS]\nSelectivity", "1 / CV\n(Constancy)"]
    esmc_vals = [1026.6, 7532.0, 1.0 / 0.0052]
    gf_hlca_vals = [1607.2, 152.1, 1.0 / 0.0677]
    cellfm_vals = [14.5, 3.46, 1.0 / 0.0309]
    x = np.arange(len(metrics))
    w = 0.25
    b1 = ax.bar(x - w, esmc_vals, width=w, color=C_BLUE, label="ESMC-600M (2025 SwiGLU, L35 #402)")
    b2 = ax.bar(x, gf_hlca_vals, width=w, color=C_GREEN, label="Geneformer-V2 (HLCA, L17 #1785)")
    b3 = ax.bar(x + w, cellfm_vals, width=w, color=C_VERM, label="CellFM-800M (2025 RetNet, L37 #101)")
    ax.set_yscale("log")
    ax.set_ylim(1, 38000)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Ratio (log scale)")
    ax.set_title("2025 frontier architectures: strong vs. weak isolation")
    for bars in [b1, b2, b3]:
        for b in bars:
            v = b.get_height()
            lbl = f"{v:,.0f}×" if v >= 100 else f"{v:.1f}×"
            ax.text(b.get_x() + b.get_width()/2, v * 1.18, lbl, ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.7)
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
    ax.set_xlim(-18, 114)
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
# FIGURE 2: Strict 52-IPF HLCA deconfounding, 4-fold LOSO + held-out & decoding
# ==============================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3), gridspec_kw={"wspace": 0.34})

    # Panel a: Strict 52 IPF (4 studies) vs 245 normal deconfounding
    ax = axes[0]
    neurons = ["GF L17\n#1785\n(Anchor)", "CellFM\nL37 #101\n(55/245 broad)", "GF L17\n#1326\n(Batch)", "GF L16\n#2969\n(Indep.)", "GF L17\n#2415\n(Indep.)"]
    p_univ = [-np.log10(1.23e-5), -np.log10(1.38e-3), -np.log10(2.12e-16), -np.log10(5.86e-14), -np.log10(3.03e-8)]
    p_deconf = [-np.log10(0.378), -np.log10(0.198), -np.log10(3.40e-8), -np.log10(1.33e-7), -np.log10(1.01e-6)]
    p_study = [-np.log10(0.0288), -np.log10(0.550), -np.log10(0.0967), -np.log10(1.38e-5), -np.log10(0.00192)]
    x = np.arange(len(neurons))
    w = 0.25
    ax.bar(x - w, p_univ, width=w, color=C_GRAY, alpha=0.85, label="Univariate IPF")
    ax.bar(x, p_deconf, width=w, color=C_SKY, label="OLS (no study)")
    ax.bar(x + w, p_study, width=w, color=C_BLUE, label="OLS (+study FE)")
    ax.axhline(-np.log10(0.05), color=C_VERM, linestyle="--", linewidth=0.9, label="p = 0.05")
    ax.set_xticks(x)
    ax.set_xticklabels(neurons, fontsize=6.6)
    ax.set_ylabel("-log10(p-value)")
    ax.set_ylim(0, 16.5)
    ax.set_title("HLCA IPF deconfounding (GF 52/245; CellFM 55/245)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.8)
    panel_label(ax, "a")

    # Panel b: +study OLS 95% CI, 4-fold LOSO & zero-leakage held-out validation
    ax = axes[1]
    labels = [
        "L17 #2415\nLOSO 4/4\nHeld-out p=0.025",
        "L16 #2969\nLOSO 3/4\nHeld-out p=0.099",
        "L17 #1785 (Anchor)\nLOSO 1/4\nBH-FDR = 1.0",
        "L17 #1326 (Batch)\nLOSO 0/4\n+study p=0.097",
    ]
    betas = [0.1508, 0.3637, 0.0739, 0.1074]
    ci_lo = [0.0561, 0.2021, 0.0077, -0.0190]
    ci_hi = [0.2455, 0.5253, 0.1401, 0.2338]
    cols = [C_BLUE, C_GREEN, C_GRAY, C_VERM]
    y = np.arange(len(labels))
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    for i in range(len(labels)):
        ax.plot([ci_lo[i], ci_hi[i]], [y[i], y[i]], color=cols[i], linewidth=2.5, zorder=2)
        ax.scatter([ci_lo[i], ci_hi[i]], [y[i], y[i]], color=cols[i], s=22, zorder=3)
        ax.scatter([betas[i]], [y[i]], color=cols[i], edgecolor="black", s=65, zorder=4)
        ax.text(ci_hi[i] + 0.018, y[i], f"β={betas[i]:+.2f}", va="center", fontsize=7.2, fontweight="bold", color=cols[i])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(-0.08, 0.68)
    ax.set_xlabel("+study OLS IPF β (95% CI; strict 52 IPF)")
    ax.set_title("4-study LOSO & held-out donor validation")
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
# FIGURE 3: Pure solid-lung NVFP4 physics + ESMC-600M pathogenic miss-calling
# ==============================================================================
def make_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), gridspec_kw={"wspace": 0.30, "hspace": 0.38})

    # Panel a: Static weight vs activation share on PURE SOLID-LUNG boundaries (NO CD8_T/NK!)
    ax = axes[0, 0]
    bnds = ["Macrophage / AT2\n(Parenchymal)", "Basal / Multiciliated\n(Airway epith.)", "Macrophage / Mono.\n(Myeloid)"]
    wgt_s = [90.29, 62.41, 54.87]
    act_s = [9.71, 37.59, 45.13]
    x = np.arange(len(bnds))
    ax.bar(x, wgt_s, width=0.50, color=C_BLUE, label="Static weight error (γ̃·μ)")
    ax.bar(x, act_s, bottom=wgt_s, width=0.50, color=C_ORANGE, label="Activation rounding (α·E[ε])")
    ax.set_xticks(x)
    ax.set_xticklabels(bnds, fontsize=7.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Share of coherent boundary drift (%)")
    ax.set_title("Solid-lung NVFP4 block-16 drift decomposition\n(L17 #1785; 100% block-max rate)")
    for i, wv in enumerate(wgt_s):
        ax.text(x[i], wv / 2, f"{wv:.1f}%", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold")
        ax.text(x[i], 102, f"Act: {act_s[i]:.1f}%", ha="center", va="bottom", color=C_DARK, fontsize=7.2)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.0)
    panel_label(ax, "a")

    # Panel b: Geneformer HLCA Macrophage <-> Monocyte flip asymmetry (rot=on rescue vs rot=off null)
    ax = axes[0, 1]
    conds = ["rot=on\nUnprotected\n(17 / 35)", "rot=on\nProtect 48ch\n(29 / 25)", "rot=off\nUnprotected\n(13 / 47)", "rot=off\nProtect 48ch\n(14 / 52)"]
    kappas = [0.346, 0.074, 0.567, 0.576]
    cols = [C_VERM, C_GREEN, C_GRAY, C_ORANGE]
    x = np.arange(len(conds))
    bars = ax.bar(x, kappas, width=0.54, color=cols)
    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=7.1)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Macrophage ↔ Monocyte asymmetry |κ|")
    ax.set_title("HLCA myeloid boundary: rot=on rescue vs. rot=off null\n(RTX 5090 2.39× speedup; 48ch +1.9% latency)")
    for b, v in zip(bars, kappas):
        ax.text(b.get_x() + b.get_width()/2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.annotate("−78.6% asymmetry\n(symmetrized)", xy=(1, 0.11), xytext=(0.45, 0.52),
                fontsize=7.3, fontweight="bold", color=C_GREEN,
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2))
    ax.text(2.5, 0.67, "No reduction\nunder rot=off", ha="center", va="bottom", fontsize=7.0, color=C_DARK, style="italic")
    panel_label(ax, "b")

    # Panel c: 2025 ESMC-600M Ranking invariance paradox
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
    ax2.set_ylim(0, 1.38)
    ax.set_ylabel("DMS Spearman ρ")
    ax2.set_ylabel("Systematic LLR shift (+nats)", color=C_VERM)
    ax.set_title("2025 ESMC-600M: Spearman hides +1 nat shift")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.9, fontsize=6.7)
    panel_label(ax, "c")

    # Panel d: Unidirectional pathogenic miss-calling at LLR < -7.5
    ax = axes[1, 1]
    miss = [33, 43, 45]
    fp = [3, 4, 1]
    kappas_p = [0.833, 0.830, 0.957]
    x = np.arange(len(prots))
    w = 0.34
    ax.bar(x - w/2, miss, width=w, color=C_VERM, label="Missed vs BF16 (LLR < −7.5)")
    ax.bar(x + w/2, fp, width=w, color=C_BLUE, label="Extra vs BF16 (LLR < −7.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(prots)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Mutants flipping across LLR < −7.5 (n=400)")
    ax.set_title("2025 ESMC-600M threshold flips vs. BF16 (LLR < −7.5)")
    for i in range(len(prots)):
        ax.text(x[i] - w/2, miss[i] + 1.2, f"{miss[i]}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_VERM)
        ax.text(x[i] + w/2, fp[i] + 1.2, f"{fp[i]}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
        ax.text(x[i], miss[i] + 6.5, f"κ = {kappas_p[i]:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec=C_VERM, lw=0.7))
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    panel_label(ax, "d")

    save_fig(fig, "Fig3_nvfp4_physics_clinical_failures")


# ==============================================================================
# FIGURE 4: Double dissociation, bidirectional calibration & ESMC-300M frozen rule
# ==============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3), gridspec_kw={"wspace": 0.32})

    # Panel a: 2025 ESMC-600M 2x2 double dissociation
    ax = axes[0]
    prots = ["MSH2", "HSP82", "ADRB2", "A4D664*"]
    cls_p96 = [12.67, 28.99, 27.19, 40.65]
    cls_r96 = [1.21, 0.44, 1.09, -0.18]
    llr_p96 = [-0.09, 3.55, 3.11, np.nan]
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
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.7)
    panel_label(ax, "a")

    # Panel b: Bidirectional FN + FP totals before vs after 16-mut zero-point calibration
    ax = axes[1]
    p3 = ["MSH2", "HSP82", "ADRB2"]
    raw_fn = np.array([33.0, 43.0, 45.0])
    raw_fp = np.array([3.0, 4.0, 1.0])
    cal_fn = np.array([23.4, 16.7, 24.6])
    cal_fp = np.array([12.1, 14.8, 4.7])
    x = np.arange(len(p3))
    w = 0.34
    ax.bar(x - w/2, raw_fn, width=w, color=C_VERM, label="Unadj. FN (missed)")
    ax.bar(x - w/2, raw_fp, bottom=raw_fn, width=w, color="#FCA5A5", edgecolor=C_VERM, linewidth=0.6, label="Unadj. FP")
    ax.bar(x + w/2, cal_fn, width=w, color=C_BLUE, label="16-mut cal. FN")
    ax.bar(x + w/2, cal_fp, bottom=cal_fn, width=w, color=C_SKY, edgecolor=C_BLUE, linewidth=0.6, label="16-mut cal. FP")
    for i in range(len(p3)):
        rt = raw_fn[i] + raw_fp[i]
        ct = cal_fn[i] + cal_fp[i]
        ax.text(x[i] - w/2, rt + 1.0, f"{rt:.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_VERM)
        ax.text(x[i] + w/2, ct + 1.0, f"{ct:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(p3)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Total cutoff flips (FN + FP, n=400)")
    ax.set_title("Zero-point calibration: FN↓ vs. FP↑ trade-off")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, fontsize=6.4)
    panel_label(ax, "b")

    # Panel c: Unseen ESMC-300M pre-registered frozen-rule 5-arm comparison
    ax = axes[2]
    arms = ["Unprot.", "Rand-48", "Mag-48", "Thm1-48", "Bias\nShift"]
    env_k = [0.979, 0.996, 0.971, 0.971, 0.068]
    sc6_k = [1.000, 1.000, 0.998, 0.998, 0.042]
    x = np.arange(len(arms))
    w = 0.35
    ax.bar(x - w/2, env_k, width=w, color=C_BLUE, label="ENV_HV1BR (dir. HIT)")
    ax.bar(x + w/2, sc6_k, width=w, color=C_ORANGE, label="SC6A4_HUMAN (dir. HIT)")
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=7.2)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("[CLS] flip asymmetry |κ|")
    ax.set_title("Unseen ESMC-300M: 5-arm frozen-rule test")
    ax.annotate("−93–96% |κ|\n(beats 48ch!)", xy=(4.0, 0.09), xytext=(4.0, 0.48),
                ha="center", fontsize=7.0, fontweight="bold", color=C_GREEN,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GREEN, lw=0.8, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2))
    ax.text(2.5, 1.04, "Thm1 ties Mag", ha="center", va="bottom", fontsize=6.8, color=C_DARK, style="italic")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.8)
    panel_label(ax, "c")

    save_fig(fig, "Fig4_double_dissociation_boundaries")


# ==============================================================================
# FIGURE 5: 3-seed M1 vs M2, 1/sqrt(T) scaling, 6/6 [CLS]->MeanPool & IPF clinical collapse
# ==============================================================================
def make_fig5():
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), gridspec_kw={"wspace": 0.32, "hspace": 0.38})

    # Panel a: 3-paired-seed M1_Unbound vs M2_TechCond rot=off flip rate (transparent seed variance!)
    ax = axes[0, 0]
    seeds = ["Seed 1\n(20261205)", "Seed 2\n(20261206)", "Seed 3\n(20261207)", "3-Seed\nMean"]
    m1_f = [36.57, 47.88, 11.80, 32.08]
    m2_f = [7.81, 26.13, 12.96, 15.63]
    x = np.arange(len(seeds))
    w = 0.34
    b1 = ax.bar(x - w/2, m1_f, width=w, color=C_VERM, alpha=0.88, label="M1_Unbound ([CLS] rot=off)")
    b2 = ax.bar(x + w/2, m2_f, width=w, color=C_BLUE, alpha=0.90, label="M2_TechCond ([CLS] rot=off)")
    ax.axvline(2.5, color=C_GRAY, linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(seeds, fontsize=7.4)
    ax.set_ylim(0, 58)
    ax.set_ylabel("Zero-protection 10-class flip rate (%)")
    ax.set_title("Exploratory H4: 3-seed M1 vs. M2 (high seed variance)")
    for bars in [b1, b2]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.0)
    panel_label(ax, "a")

    # Panel b: Empirical 1/sqrt(T) coherent-bias amplification on M2_TechCond_MeanPool
    ax = axes[0, 1]
    T_vals = [1, 16, 64, 256, 511]
    coh_off = [0.7638, 0.5533, 0.4988, 0.6139, 0.7442]
    rms_off = [1.2295, 0.5187, 0.3802, 0.3454, 0.3272]
    rat_off = [0.5507, 0.7434, 0.7998, 0.8817, 0.9268]
    rat_on = [0.5213, 0.7412, 0.8253, 0.8964, 0.9393]

    ax.plot(T_vals, rms_off, color=C_ORANGE, marker="s", linewidth=2.0, label="Random RMS (↓3.76×)")
    ax.plot(T_vals, coh_off, color=C_BLUE, marker="o", linewidth=2.0, linestyle="--", label="Coherent ||E[dh]|| (flat)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(T_vals, rat_off, color=C_VERM, marker="^", linewidth=2.2, label="Coherent share (rot=off)")
    ax2.plot(T_vals, rat_on, color=C_PURPLE, marker="v", linewidth=1.8, linestyle=":", label="Coherent share (rot=on)")
    ax.set_xscale("log")
    ax.set_xticks(T_vals)
    ax.set_xticklabels([str(t) for t in T_vals])
    ax.set_ylim(0.15, 1.65)
    ax2.set_ylim(0.42, 1.15)
    ax.set_xlabel("Pooled token count T (log scale)")
    ax.set_ylabel("Error norm (L2)")
    ax2.set_ylabel("Coherent bias share (coh_ratio)", color=C_VERM)
    ax.set_title("1/√T random cancellation amplifies coherent bias")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.2)
    panel_label(ax, "b")

    # Panel c: 6/6 Frozen Checkpoints same-weight [CLS] -> MeanPool coh_ratio jump (100%)
    ax = axes[1, 0]
    # Exact 6 frozen checkpoints (M1 s1/s2/s3, M2 s1/s2/s3) from Stage 3 CSV
    cls_off = [0.6805, 0.6540, 0.5624, 0.5582, 0.6820, 0.5719]
    mp_off = [0.9036, 0.9022, 0.9096, 0.9228, 0.9163, 0.8920]
    cls_on = [0.6929, 0.6746, 0.5469, 0.5446, 0.6778, 0.5641]
    mp_on = [0.9389, 0.9347, 0.9422, 0.9436, 0.9488, 0.9317]

    # Plot paired lines for rot=off (x=0 -> 1) and rot=on (x=2 -> 3)
    for i in range(6):
        c_line = C_VERM if i < 3 else C_BLUE
        ax.plot([0, 1], [cls_off[i], mp_off[i]], color=c_line, alpha=0.65, linewidth=1.6, marker="o", markersize=5)
        ax.plot([2, 3], [cls_on[i], mp_on[i]], color=c_line, alpha=0.65, linewidth=1.6, marker="s", markersize=5)

    ax.axvline(1.5, color=C_GRAY, linestyle=":", linewidth=0.9)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["[CLS]\n(rot=off)", "MeanPool\n(rot=off)", "[CLS]\n(rot=on)", "MeanPool\n(rot=on)"], fontsize=7.6)
    ax.set_ylim(0.45, 1.03)
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylabel("Coherent bias share (coh_ratio)")
    ax.set_title("Same frozen weights: 6/6 checkpoints jump under MeanPool")
    ax.text(0.5, 0.955, "0.62 → 0.91\n(6/6 jump)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_DARK)
    ax.text(2.5, 0.965, "0.62 → 0.94\n(6/6 jump)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_DARK)
    leg_c = [
        Line2D([0], [0], color=C_VERM, marker="o", label="M1_Unbound (3 seeds)", markersize=5),
        Line2D([0], [0], color=C_BLUE, marker="o", label="M2_TechCond (3 seeds)", markersize=5),
    ]
    ax.legend(handles=leg_c, loc="lower right", frameon=True, framealpha=0.9, fontsize=7.0)
    panel_label(ax, "c")

    # Panel d: HLCA IPF myeloid clinical collapse under MeanPool (lineage evaporation + profibrotic hallucination)
    ax = axes[1, 1]
    cases = [
        "s1 M1 off\nMonocyte %",
        "s2 M1 on\nMonocyte %",
        "s2 M2 off\nMacrophage %",
        "s2 M2 off\nMonocyte %",
        "s3 M2 off\nMacrophage %",
    ]
    bf16_pct = [6.37, 6.52, 29.96, 6.32, 29.78]
    q_pct = [0.11, 0.13, 2.01, 37.27, 12.27]
    x = np.arange(len(cases))
    w = 0.34
    b1 = ax.bar(x - w/2, bf16_pct, width=w, color=C_GRAY, alpha=0.85, label="BF16 (MeanPool)")
    b2 = ax.bar(x + w/2, q_pct, width=w, color=C_VERM, label="NVFP4 (MeanPool)")
    ax.set_xticks(x)
    ax.set_xticklabels(cases, fontsize=6.9)
    ax.set_ylim(0, 48)
    ax.set_ylabel("Predicted cell share in HLCA test (%)")
    ax.set_title("HLCA IPF myeloid clinical collapse under MeanPool")
    notes = ["Evap.\n(0v0)", "Evap.\n(0v0)", "Collapse\n(0v8)", "DE: 806→2398\nSPP1/FN1\nCHI3L1/APOE!", "Mac J=0.53\n+SPP1/FN1"]
    for i in range(len(cases)):
        top_y = max(bf16_pct[i], q_pct[i]) + 1.2
        col = C_VERM if i == 3 else C_DARK
        ax.text(x[i], top_y, notes[i], ha="center", va="bottom", fontsize=6.4,
                fontweight="bold" if i in (2, 3) else "normal", color=col)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.0)
    panel_label(ax, "d")

    save_fig(fig, "Fig5_hlca_500k_pretraining")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("[ALL 5 FINAL NMI FIGURES GENERATED SUCCESSFULLY]")
