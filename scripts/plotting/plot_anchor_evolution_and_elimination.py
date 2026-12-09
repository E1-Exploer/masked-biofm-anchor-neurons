#!/usr/bin/env python3
"""Generate publication-grade 6-panel validation figure for Paper 2 overnight experiments & Theorem 5-8:
Outputs:
  - c:/Users/pc/Desktop/改稿/第二篇_晚层超级神经元/数学工作_锚点通道/anchor_evolution_and_elimination_validation.{pdf,png}
  - C:/Users/pc/.gemini/antigravity/brain/302fd59b-9c8d-4f8b-af61-7539f8335ed0/anchor_evolution_and_elimination_validation.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRATCH = Path(r"C:\Users\pc\.gemini\antigravity\brain\302fd59b-9c8d-4f8b-af61-7539f8335ed0\scratch")
ARTIFACT_DIR = Path(r"C:\Users\pc\.gemini\antigravity\brain\302fd59b-9c8d-4f8b-af61-7539f8335ed0")
MATH_DIR = Path(r"c:\Users\pc\Desktop\改稿\第二篇_晚层超级神经元\数学工作_锚点通道")
RAW = SCRATCH / "server_raw"

PALETTE = {
    "V0_StdPreLN": "#333333",
    "V1_VocabPrior": "#56B4E9",
    "V2_LogitDepthBypass": "#0072B2",
    "V3_MidFFNCap": "#E69F00",
    "V4_BypassPlusCap": "#009E73",
    "V5_AnchorFree": "#D55E00",
    "V6_PairedThinning": "#CC79A7",
    "V7_VarPreservedDeconf": "#1B4F72",
}
SHORT = {
    "V0_StdPreLN": "V0 StdPreLN",
    "V1_VocabPrior": "V1 +VocabPrior",
    "V2_LogitDepthBypass": "V2 +DepthBypass",
    "V3_MidFFNCap": "V3 +MidFFNCap",
    "V4_BypassPlusCap": "V4 Bypass+Cap",
    "V5_AnchorFree": "V5 UncondOrth",
    "V6_PairedThinning": "V6 UncentThin",
    "V7_VarPreservedDeconf": "V7 VarPresDeconf",
}


def load_r2_all():
    df6 = pd.read_csv(RAW / "anchor_evol_150k_12000s_v6" / "pilot_metrics.csv")
    tr6 = pd.read_csv(RAW / "anchor_evol_150k_12000s" / "pilot_trajectory.csv")
    tr_v6 = pd.read_csv(RAW / "anchor_evol_150k_12000s_v6" / "pilot_trajectory.csv")
    tr_all = pd.concat([tr6, tr_v6[tr_v6.variant == "V6_PairedThinning"]], ignore_index=True)
    v7_dir = RAW / "anchor_evol_150k_12000s_v7"
    if (v7_dir / "pilot_metrics.csv").exists():
        df7 = pd.read_csv(v7_dir / "pilot_metrics.csv")
        df6 = pd.concat([df6[df6.variant != "V7_VarPreservedDeconf"], df7], ignore_index=True)
    if (v7_dir / "pilot_trajectory.csv").exists():
        tr7 = pd.read_csv(v7_dir / "pilot_trajectory.csv")
        tr_all = pd.concat([tr_all[tr_all.variant != "V7_VarPreservedDeconf"], tr7], ignore_index=True)
    return df6, tr_all


def compute_297_stats():
    arch = json.loads((MATH_DIR / "ref_unified_table2_297donors_summary.json").read_bytes())
    table = pd.DataFrame(arch["canonical_donor_table"]).set_index("donor_id")
    center = lambda a: (a - a.groupby(table.study).transform("mean")).to_numpy(dtype=float)
    h, d = center(table.is_ipf), center(table.seq_len)
    n = len(h)
    H, D = h / np.linalg.norm(h), d / np.linalg.norm(d)
    c = float(H @ D)
    r = D - c * H
    r_u = r / np.linalg.norm(r)
    factor = np.sqrt(n) * abs(c) / (np.linalg.norm(h) * (r @ r))
    d297 = RAW / "donor297_subspace_matrices"

    entries = [("Geneformer (4ch)", table[["L16_2969", "L17_1785", "L17_1326", "L17_2415"]])]
    if (d297 / "scgpt_297donors_2peaks.csv").exists():
        entries.append(("scGPT (2ch)", pd.read_csv(d297 / "scgpt_297donors_2peaks.csv", dtype={"donor_id": str}).set_index("donor_id")))
    if (d297 / "scgpt_297donors_cls512.csv").exists():
        entries.append(("scGPT (512d)", pd.read_csv(d297 / "scgpt_297donors_cls512.csv", dtype={"donor_id": str}).set_index("donor_id")))

    v_files = [
        ("V0 [CLS]", "r2_150k_V0_StdPreLN_297donors_cls.csv"),
        ("V2 [CLS]", "r2_150k_V2_LogitDepthBypass_297donors_cls.csv"),
        ("V4 [CLS]", "r2_150k_V4_BypassPlusCap_297donors_cls.csv"),
        ("V5 [CLS]", "r2_150k_V5_AnchorFree_297donors_cls.csv"),
        ("V6 [CLS]", "r2v6_150k_V6_PairedThinning_297donors_cls.csv"),
        ("V7 [CLS]", "r2v7_150k_V7_VarPreservedDeconf_297donors_cls.csv"),
    ]
    for lbl, fn in v_files:
        if (d297 / fn).exists():
            entries.append((lbl, pd.read_csv(d297 / fn, dtype={"donor_id": str}).set_index("donor_id")))

    rows = []
    for lbl, df in entries:
        df = df.loc[table.index].astype(float)
        mat = df.to_numpy()
        mu_n = float(np.linalg.norm(mat.mean(0)))
        sd_n = float(np.sqrt(mat.var(0, ddof=0).sum()))
        const_e = (mu_n ** 2) / (mu_n ** 2 + sd_n ** 2) if (mu_n + sd_n) > 0 else 0.0
        X_raw = center(df)
        sc = np.std(X_raw, axis=0, ddof=0)
        X = X_raw / np.where(sc > 1e-12, sc, 1.0)
        U, sv, _ = np.linalg.svd(X, full_matrices=False)
        act = sv > 1e-10 * sv[0]
        U, sv = U[:, act], sv[act]
        b_ols = float(factor * np.linalg.norm(U @ (U.T @ r)))
        eig = (sv ** 2) / X.shape[1]
        j_r = float(((U.T @ r_u) ** 2) @ (eig / (eig + 0.1)))
        b_ridge = float(factor * np.linalg.norm(r) * np.sqrt(j_r))
        unit_cols = X / np.where(np.linalg.norm(X, axis=0) > 0, np.linalg.norm(X, axis=0), 1.0)
        col_y = np.sqrt(n) * unit_cols
        max_coord = float(np.max(np.abs((c / np.linalg.norm(h)) * (r @ col_y) / (r @ r))))
        rows.append({"label": lbl, "const_e": const_e, "b_ols": b_ols, "b_ridge": b_ridge, "max_coord": max_coord})
    return pd.DataFrame(rows)


def compute_const_e_all_r2():
    d297 = RAW / "donor297_subspace_matrices"
    mapping = [
        ("V0_StdPreLN", "r2_150k_V0_StdPreLN"),
        ("V1_VocabPrior", "r2_150k_V1_VocabPrior"),
        ("V2_LogitDepthBypass", "r2_150k_V2_LogitDepthBypass"),
        ("V3_MidFFNCap", "r2_150k_V3_MidFFNCap"),
        ("V4_BypassPlusCap", "r2_150k_V4_BypassPlusCap"),
        ("V5_AnchorFree", "r2_150k_V5_AnchorFree"),
        ("V6_PairedThinning", "r2v6_150k_V6_PairedThinning"),
        ("V7_VarPreservedDeconf", "r2v7_150k_V7_VarPreservedDeconf"),
    ]
    out = {}
    for v, pref in mapping:
        for pool in ("cls", "mean"):
            p = d297 / f"{pref}_297donors_{pool}.csv"
            if p.exists():
                mat = pd.read_csv(p).drop(columns=["donor_id"]).to_numpy(dtype=float)
                m2 = float(np.sum(mat.mean(0) ** 2))
                v2 = float(np.sum(mat.var(0, ddof=0)))
                out[(v, pool)] = 100.0 * m2 / (m2 + v2)
    return out


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df_m, df_t = load_r2_all()
    df_297 = compute_297_stats()
    const_map = compute_const_e_all_r2()

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), dpi=300)
    plt.subplots_adjust(wspace=0.30, hspace=0.36)

    # Panel a: MLM validation loss evolution (0 -> 12,000 steps)
    ax = axes[0, 0]
    show_vars = [v for v in ["V0_StdPreLN", "V3_MidFFNCap", "V4_BypassPlusCap", "V5_AnchorFree", "V6_PairedThinning", "V7_VarPreservedDeconf"]
                 if v in df_t.variant.unique()]
    for v in show_vars:
        sub = df_t[df_t.variant == v].sort_values("step")
        ax.plot(sub["step"], sub["val_loss_mlm"], marker="o", ms=3.2, lw=1.6,
                color=PALETTE[v], label=SHORT[v])
    ax.axvspan(0, 500, color="#EBEDEF", alpha=0.9, zorder=0)
    ax.annotate("Phase I:\nUnigram plateau", xy=(250, 9.55), xytext=(1500, 9.55),
                fontsize=7.0, color="#444444", va="center",
                arrowprops=dict(arrowstyle="->", color="#777777", lw=0.7))
    ax.set_xlabel("Pretraining optimizer steps (150k cells)")
    ax.set_ylabel("Validation masked CE (nats)")
    ax.set_title("a  Marginal prior bypasses unigram plateau", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")

    # Panel b: Late-layer symmetry breaking & Theorem-1 T_low_minus_high
    ax = axes[0, 1]
    for v in [x for x in ["V0_StdPreLN", "V3_MidFFNCap", "V4_BypassPlusCap", "V5_AnchorFree", "V7_VarPreservedDeconf"]
              if x in df_t.variant.unique()]:
        sub = df_t[df_t.variant == v].sort_values("step")
        ax.plot(sub["step"], sub["T_low_minus_high"] * 1e3, marker="s", ms=3.0, lw=1.6,
                color=PALETTE[v], label=SHORT[v])
    ax.axhline(0, color="#888888", lw=0.8, ls="--")
    ax.set_xlabel("Pretraining optimizer steps")
    ax.set_ylabel(r"Masked loss contrast $T_{\mathrm{low}-\mathrm{high}}$ ($10^{-3}$ nats)")
    ax.set_title("b  Decoder bypass eliminates L6 frequency burden", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")

    # Panel c: Theorem-8 LayerNorm Constant-Offset Collapse vs 4-bit NVFP4 Flips
    ax = axes[0, 2]
    nv_off = df_m[df_m.quant_mode == "nvfp4_rot_off"].copy()
    for _, row in nv_off.iterrows():
        v, p = row["variant"], row["readout"]
        if (v, p) not in const_map:
            continue
        ce = const_map[(v, p)]
        mk = "o" if p == "cls" else "^"
        ax.scatter(ce, row["flip_pct"], s=52, marker=mk, color=PALETTE.get(v, "#333333"),
                   edgecolor="white", lw=0.6, zorder=3)
        if v in ("V5_AnchorFree", "V6_PairedThinning", "V7_VarPreservedDeconf") or (v == "V4_BypassPlusCap" and p == "cls"):
            off_y = 6 if p == "cls" else -10
            ax.annotate(f"{v.split('_')[0]} ({p})", (ce, row["flip_pct"]),
                        xytext=(0, off_y), textcoords="offset points", ha="center", fontsize=6.8)
    ax.annotate("V0-V4 healthy cluster\n(1.6%-4.1% flips)", xy=(39.0, 2.5), xytext=(12.0, 11.5),
                fontsize=7.0, color="#1E8449",
                arrowprops=dict(arrowstyle="->", color="#1E8449", lw=0.8))
    ax.set_xlim(-2, 104)
    ax.set_ylim(-1.5, max(40.0, float(nv_off["flip_pct"].max()) + 4.0))
    ax.axvspan(90, 104, color="#FADBD8", alpha=0.45, zorder=0)
    ax.text(97.0, 21.5, "Constant\ncollapse\ntrap",
            color="#922B21", fontsize=7.2, ha="center")
    ax.set_xlabel(r"Constant-offset energy share $\kappa_{\mathrm{const}}(Z)$ (%)")
    ax.set_ylabel("NVFP4 4-bit label flip rate (%)")
    ax.set_title("c  Theorem 8 constant-collapse drives 4-bit flips", loc="left", fontweight="bold")

    # Panel d: Full-Precision Cell-Type Accuracy vs Raw Depth R^2 & Lineage Bound eta_C^2
    ax = axes[1, 0]
    eta2 = float(nv_off["bio_eta2_raw"].dropna().iloc[0]) if "bio_eta2_raw" in nv_off else 0.1188
    ax.axvline(eta2, color="#B03A2E", lw=1.3, ls="--", label=rf"Lineage lower bound $\eta_C^2={eta2:.3f}$")
    for _, row in nv_off.iterrows():
        v, p = row["variant"], row["readout"]
        mk = "o" if p == "cls" else "^"
        ax.scatter(row["depth_r2_raw"], 100.0 * row["bf16_acc"], s=52, marker=mk,
                   color=PALETTE.get(v, "#333333"), edgecolor="white", lw=0.6, zorder=3)
        if v in ("V5_AnchorFree", "V7_VarPreservedDeconf"):
            off_y = 6 if p == "cls" else -11
            ax.annotate(f"{v.split('_')[0]} ({p})", (row["depth_r2_raw"], 100.0 * row["bf16_acc"]),
                        xytext=(4, off_y), textcoords="offset points", fontsize=6.8)
    ax.annotate("V0-V4, V6\n(92.3%-95.7% Acc)", xy=(0.96, 94.5), xytext=(0.66, 79.0),
                fontsize=7.0, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8))
    ax.set_xlim(0.0, 1.06)
    ax.set_ylim(66.0, 98.5)
    ax.set_xlabel(r"Held-out clean raw-depth predictability $R^2(Z \to \log L)$")
    ax.set_ylabel("Held-out 230-donor BF16 10-class Acc (%)")
    ax.set_title("d  Accuracy vs depth leakage & lineage bound", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")

    # Panel e: Canonical 297-Donor Theorem-6 Omitted-Depth IPF Bias Bounds
    ax = axes[1, 1]
    y_pos = np.arange(len(df_297))
    h_bar = 0.27
    ax.barh(y_pos - h_bar, df_297["b_ols"], height=h_bar, color="#AEB6BF", label=r"Unreg. $B_{\mathrm{OLS}}$")
    ax.barh(y_pos, df_297["b_ridge"], height=h_bar, color="#2E86C1", label=r"Ridge $B_{\mathrm{Ridge},0.1}$")
    ax.barh(y_pos + h_bar, df_297["max_coord"], height=h_bar, color="#1B4F72", label="Max single coord")
    ax.axvline(0.576711, color="#922B21", lw=1.0, ls=":", label=r"Design ceiling $B_{\max}=0.577$")
    ax.set_xlim(0.0, 0.78)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_297["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Worst-case omitted-depth IPF bias (SD units)")
    ax.set_title("e  297-donor Theorem-6 bias: OLS saturation vs Ridge", loc="left", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="upper right", fontsize=6.5)

    # Panel f: 500k Multi-Seed Summary (if available) or L6 Isolation vs Clinical LOSO Survivors
    ax = axes[1, 2]
    s500_dirs = sorted(RAW.glob("anchor_500k_*"))
    s500_frames = [pd.read_csv(d / "pilot_metrics.csv") for d in s500_dirs if (d / "pilot_metrics.csv").exists()]
    if s500_frames:
        df500 = pd.concat(s500_frames, ignore_index=True)
        df500 = df500[df500.quant_mode == "nvfp4_rot_off"]
        grp = df500.groupby(["variant", "readout"], as_index=False).agg(
            acc_m=("bf16_acc", "mean"), acc_sd=("bf16_acc", "std"),
            flip_m=("flip_pct", "mean"), flip_sd=("flip_pct", "std"),
            n_seeds=("bf16_acc", "count"),
        )
        x = np.arange(len(grp))
        w = 0.36
        b1 = ax.bar(x - w / 2, 100.0 * grp["acc_m"], width=w, yerr=100.0 * grp["acc_sd"].fillna(0.0),
                    capsize=2.5, color="#1F618D", label="BF16 Acc (%)")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        b2 = ax2.bar(x + w / 2, grp["flip_m"], width=w, yerr=grp["flip_sd"].fillna(0.0),
                     capsize=2.5, color="#E67E22", label="NVFP4 Flip (%)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.variant.split('_')[0]}\n({r.readout})" for _, r in grp.iterrows()], fontsize=7.0)
        ax.set_ylim(60, 103)
        ax2.set_ylim(0, max(25.0, float((grp["flip_m"] + grp["flip_sd"].fillna(0.0)).max()) + 4.0))
        ax.set_ylabel("500k-cell BF16 10-class Acc (%)", color="#1F618D")
        ax2.set_ylabel("NVFP4 4-bit flip rate (%)", color="#BA4A00")
        ax.legend([b1, b2], ["BF16 Acc (%)", "NVFP4 Flip (%)"], frameon=False, loc="upper right", fontsize=6.8)
        n_s = int(grp["n_seeds"].max())
        ax.set_title(f"f  500k-cell ({n_s}-seed) full-scale verification", loc="left", fontweight="bold")
    else:
        cls_rows = nv_off[nv_off.readout == "cls"]
        x = np.arange(len(cls_rows))
        w = 0.38
        ax.bar(x - w / 2, cls_rows["l6_iso"], width=w, color="#2874A6", label="L6 isolation (x)")
        ax.bar(x + w / 2, cls_rows["loso_survivors"], width=w, color="#CB4335", label="297-donor LOSO hits (/10)")
        ax.set_xticks(x)
        ax.set_xticklabels([v.split("_")[0] for v in cls_rows["variant"]])
        ax.set_ylabel("L6 isolation / Confounded LOSO survivors")
        ax.set_title("f  L6 isolation & 297-donor IPF confounding ([CLS])", loc="left", fontweight="bold")
        ax.legend(frameon=False, loc="upper right")

    out_pdf = MATH_DIR / "anchor_evolution_and_elimination_validation.pdf"
    out_png = MATH_DIR / "anchor_evolution_and_elimination_validation.png"
    art_png = ARTIFACT_DIR / "anchor_evolution_and_elimination_validation.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(art_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED FIGURE] {out_pdf}")
    print(f"[SAVED FIGURE] {art_png}")


if __name__ == "__main__":
    main()
