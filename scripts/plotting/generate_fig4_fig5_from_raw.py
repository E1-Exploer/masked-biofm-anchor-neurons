#!/usr/bin/env python3
"""Redraw Fig. 4 and Fig. 5 with every plotted number read directly from raw server outputs
(scratch/server_raw/). No hand-typed values except Fig.4a/4b and Fig.5b, which are kept from the
previous script and flagged as 'not re-verified this round'. Also writes a source-to-plot audit table.
"""
import csv
import json
import re
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RAW = REPO_ROOT / "source_data" / "summaries"
sys.path.insert(0, str(HERE))
import generate_nmi_figures_final as G  # styles, palette, save_fig, panel_label

AUDIT = []


def audit(fig, panel, item, value, source):
    AUDIT.append((fig, panel, item, value, source))


# ------------------------------------------------------------------ load raw
s1 = json.load(open(RAW / "stage1_summary.json"))["1C_h4_unified_depth_and_same_ckpt_readout"]
s2 = json.load(open(RAW / "stage2_summary.json"))
s2l = json.load(open(RAW / "stage2_mac_mono_summary.json"))
s3 = list(csv.DictReader(open(RAW / "stage3_multiseed_results.csv")))
lung = list(csv.DictReader(open(RAW / "h4_3seed_pure_lung_pairs.csv")))
mlog = open(RAW / "myeloid.log", encoding="utf-8").read()


def s3row(seed, var, mode, q):
    for r in s3:
        if r["seed"] == str(seed) and r["variant"] == var and r["eval_mode"] == mode and r["quant_mode"] == q:
            return r
    raise KeyError((seed, var, mode, q))


# checkpoint-level coh / flip (seed 20261205 from Stage 1C; 20261206/07 from Stage 3)
CKPTS = [(20261205, "M1_Unbound"), (20261205, "M2_TechCond"),
         (20261206, "M1_Unbound"), (20261206, "M2_TechCond"),
         (20261207, "M1_Unbound"), (20261207, "M2_TechCond")]


def ckpt_metric(seed, var, readout, q, key):
    if seed == 20261205:
        mode = "untrunc_cls" if readout == "cls" else "untrunc_meanpool_same_ckpt"
        v = s1[var][mode]["nvfp4"][q][key]
        src = f"stage1_summary.json 1C/{var}/{mode}/{q}/{key}"
    else:
        mode = "cls_raw" if readout == "cls" else "meanpool_same_ckpt"
        v = float(s3row(seed, var, mode, q)[key])
        src = f"stage3_multiseed_results.csv {seed}/{var}/{mode}/{q}/{key}"
    return float(v), src


# myeloid log parse
pat = re.compile(r"\[s=(\d+) (M\d_\w+)\s+(cls|mean_pool)\s+(rot_o\w+)\s*\] Mac% ([\d.]+)->([\d.]+), Mono% ([\d.]+)->([\d.]+).*?hm_fp=(\[.*?\]|None)\)")
MYE = {}
for m in pat.finditer(mlog):
    seed, var, ro, q = int(m.group(1)), m.group(2), m.group(3), m.group(4)
    mac0, mac1, mo0, mo1 = map(float, m.group(5, 6, 7, 8))
    hm = m.group(9)
    hm_list = [] if hm in ("None", "[]") else re.findall(r"'(\w+)'", hm)
    MYE[(seed, var, ro, q)] = dict(shift=abs(mac1 - mac0) + abs(mo1 - mo0), mac=(mac0, mac1), mono=(mo0, mo1), hm=hm_list)
assert len(MYE) == 24, f"parsed {len(MYE)} myeloid rows, expected 24"


# ============================================================ FIGURE 4
def make_fig4():
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4), gridspec_kw={"wspace": 0.30, "hspace": 0.42})

    # a: ESMC-600M 2x2 double dissociation (kept from previous script; not re-verified this round)
    ax = axes[0, 0]
    prots = ["MSH2", "HSP82", "ADRB2", "A4D664*"]
    cls_p96 = [12.67, 28.99, 27.19, 40.65]
    cls_r96 = [1.21, 0.44, 1.09, -0.18]
    llr_p96 = [-0.09, 3.55, 3.11]
    x = np.arange(len(prots)); w = 0.26
    ax.axvspan(2.55, 3.45, color="#F3F4F6", zorder=0)
    ax.bar(x - w, cls_p96, width=w, color=G.C_BLUE, label="[CLS] drift red. (prot96)")
    ax.bar(x, cls_r96, width=w, color=G.C_GRAY, label="[CLS] drift red. (rand96)")
    ax.bar(x[:3] + w, llr_p96, width=w, color=G.C_VERM, label="[MASK] LLR red. (prot96)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.text(3.0, 8.0, "Low-signal\nLLR (0/0)", ha="center", va="bottom", fontsize=6.5, color=G.C_GRAY, style="italic")
    ax.set_xticks(x); ax.set_xticklabels(prots); ax.set_ylim(-6, 49)
    ax.set_ylabel("Drift reduction (%)")
    ax.set_title("ESMC-600M: 2×2 double dissociation")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.7)
    G.panel_label(ax, "a")

    # b: zero-point calibration FN/FP totals (kept; not re-verified this round)
    ax = axes[0, 1]
    p3 = ["MSH2", "HSP82", "ADRB2"]
    raw_fn = np.array([33.0, 43.0, 45.0]); raw_fp = np.array([3.0, 4.0, 1.0])
    cal_fn = np.array([23.4, 16.7, 24.6]); cal_tot = np.array([35.5, 31.5, 29.3])
    cal_fp = cal_tot - cal_fn
    x = np.arange(3); w = 0.34
    ax.bar(x - w/2, raw_fn, width=w, color=G.C_VERM, label="Unadj. FN (missed)")
    ax.bar(x - w/2, raw_fp, bottom=raw_fn, width=w, color="#FCA5A5", edgecolor=G.C_VERM, linewidth=0.6, label="Unadj. FP")
    ax.bar(x + w/2, cal_fn, width=w, color=G.C_BLUE, label="16-mut cal. FN")
    ax.bar(x + w/2, cal_fp, bottom=cal_fn, width=w, color=G.C_SKY, edgecolor=G.C_BLUE, linewidth=0.6, label="16-mut cal. FP")
    for i in range(3):
        ax.text(x[i] - w/2, raw_fn[i] + raw_fp[i] + 1, f"{raw_fn[i]+raw_fp[i]:.0f}", ha="center", fontsize=7.3, fontweight="bold", color=G.C_VERM)
        ax.text(x[i] + w/2, cal_tot[i] + 1, f"{cal_tot[i]:.1f}", ha="center", fontsize=7.3, fontweight="bold", color=G.C_BLUE)
    ax.set_xticks(x); ax.set_xticklabels(p3); ax.set_ylim(0, 64)
    ax.set_ylabel("Cutoff flips at LLR < −7.5 (FN + FP)")
    ax.set_title("Zero-point calibration trades missed calls for false calls")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, fontsize=6.4)
    G.panel_label(ax, "b")

    # c, d: pre-registered frozen-rule test on 3 unseen tasks — read from raw JSON
    arms = ["unprot", "rand_3s", "mag_only", "theorem1", "bias_shift"]
    arm_lbl = ["Unprot.", "Random-K", "Magnitude-K", "Rule-K", "Bias shift"]
    tasks = [
        ("ESMC-300M\nENV_HV1BR", s2["ESMC_300M_ProteinGym"]["ENV_HV1BR_Haddox_2016"], "flip_pct", "stage2_summary.json ESMC_300M/ENV_HV1BR"),
        ("ESMC-300M\nSC6A4", s2["ESMC_300M_ProteinGym"]["SC6A4_HUMAN_Young_2021"], "flip_pct", "stage2_summary.json ESMC_300M/SC6A4"),
        ("Geneformer-104M\nMac↔Mono", s2l, "mm_flip_pct", "stage2_mac_mono_summary.json"),
    ]
    cols = [G.C_GRAY, G.C_SKY, G.C_ORANGE, G.C_BLUE, G.C_GREEN]
    x = np.arange(len(tasks)); w = 0.16
    for panel_i, (ax, metric_name) in enumerate([(axes[1, 0], "kappa"), (axes[1, 1], "flip")]):
        for j, a in enumerate(arms):
            vals = []
            for tname, tj, fkey, src in tasks:
                key = "kappa" if metric_name == "kappa" else fkey
                v = float(tj["arms"][a][key])
                vals.append(v)
                audit("Fig4", "c" if metric_name == "kappa" else "d", f"{tname.replace(chr(10), ' ')} | {a} | {key}", v, src)
            ax.bar(x + (j - 2) * w, vals, width=w, color=cols[j], label=arm_lbl[j], edgecolor="white", linewidth=0.4)
        ax.set_xticks(x)
        hits = ["direction hit" if t[1]["dir_hit"] else "direction miss" for t in tasks]
        ax.set_xticklabels([f"{t[0]}\n({h})" for t, h in zip(tasks, hits)], fontsize=7.2)
        if metric_name == "kappa":
            ax.set_ylim(0, 1.22)
            ax.set_ylabel("Flip asymmetry |κ| (0 = symmetric)")
            ax.set_title("Pre-registered test: direction balance")
            ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=6.5)
            G.panel_label(ax, "c")
        else:
            ax.set_ylim(0, 68)
            ax.set_ylabel("Boundary flip rate (%)")
            ax.set_title("Pre-registered test: total flips (no arm clearly better)")
            G.panel_label(ax, "d")
    audit("Fig4", "c/d", "Geneformer-104M protocol SHA-256", s2l["sha256"], "frozen_stage2_mac_mono_protocol.sha256")
    G.save_fig(fig, "Fig4_double_dissociation_boundaries")


# ============================================================ FIGURE 5
def make_fig5():
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6), gridspec_kw={"wspace": 0.32, "hspace": 0.40})

    # a: 3-seed [CLS] rot=off 10-class flip, M1 vs M2 (raw)
    ax = axes[0, 0]
    seeds = [20261205, 20261206, 20261207]
    m1, m2 = [], []
    for sd in seeds:
        v1, src1 = ckpt_metric(sd, "M1_Unbound", "cls", "rot_off", "flip_pct")
        v2, src2 = ckpt_metric(sd, "M2_TechCond", "cls", "rot_off", "flip_pct")
        m1.append(v1); m2.append(v2)
        audit("Fig5", "a", f"{sd} M1 cls rot_off flip_pct", v1, src1)
        audit("Fig5", "a", f"{sd} M2 cls rot_off flip_pct", v2, src2)
    m1.append(float(np.mean(m1))); m2.append(float(np.mean(m2)))
    x = np.arange(4); w = 0.34
    b1 = ax.bar(x - w/2, m1, width=w, color=G.C_VERM, alpha=0.88, label="M1_Unbound")
    b2 = ax.bar(x + w/2, m2, width=w, color=G.C_BLUE, alpha=0.9, label="M2_TechCond")
    sd1 = float(np.std(m1[:3], ddof=1)); sd2 = float(np.std(m2[:3], ddof=1))
    ax.errorbar([3 - w/2, 3 + w/2], [m1[3], m2[3]], yerr=[sd1, sd2], fmt="none", ecolor="black", capsize=3, lw=0.9)
    for bars in (b1, b2):
        for b in bars[:3]:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", fontsize=6.9, fontweight="bold")
    ax.axvline(2.5, color=G.C_GRAY, linestyle=":", linewidth=0.9)
    ax.set_xticks(x); ax.set_xticklabels(["Seed 1", "Seed 2", "Seed 3", "Mean ± s.d."], fontsize=7.6)
    ax.set_ylim(0, 72)
    ax.set_ylabel("4-bit 10-class flip rate, [CLS] rot=off (%)")
    ax.set_title("Exploratory architecture change: large seed variance")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.0)
    G.panel_label(ax, "a")

    # b: 1/sqrt(T) curve (kept from previous script; not re-verified this round)
    ax = axes[0, 1]
    T_vals = [1, 16, 64, 256, 511]
    coh_off = [0.7638, 0.5533, 0.4988, 0.6139, 0.7442]
    rms_off = [1.2295, 0.5187, 0.3802, 0.3454, 0.3272]
    rat_off = [0.5507, 0.7434, 0.7998, 0.8817, 0.9268]
    rat_on = [0.5213, 0.7412, 0.8253, 0.8964, 0.9393]
    ax.plot(T_vals, rms_off, color=G.C_ORANGE, marker="s", lw=2.0, label="Random part (RMS)")
    ax.plot(T_vals, coh_off, color=G.C_BLUE, marker="o", lw=2.0, ls="--", label="Shared part ||E[dh]||")
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ax2.plot(T_vals, rat_off, color=G.C_VERM, marker="^", lw=2.2, label="Shared share (rot=off)")
    ax2.plot(T_vals, rat_on, color=G.C_PURPLE, marker="v", lw=1.8, ls=":", label="Shared share (rot=on)")
    ax.set_xscale("log"); ax.set_xticks(T_vals); ax.set_xticklabels([str(t) for t in T_vals])
    ax.set_ylim(0.15, 1.65); ax2.set_ylim(0.42, 1.15)
    ax.set_xlabel("Number of pooled tokens T (log)")
    ax.set_ylabel("Error norm (L2)")
    ax2.set_ylabel("Shared-error share (coh_ratio)", color=G.C_VERM)
    ax.set_title("Pooling averages out random error, not shared error")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.2)
    G.panel_label(ax, "b")

    # c: same frozen weights, [CLS] -> MeanPool coh_ratio (raw, 6 checkpoints x 2 rot)
    ax = axes[1, 0]
    summ = {}
    for qi, q in enumerate(["rot_off", "rot_on"]):
        cs, ms = [], []
        for sd, var in CKPTS:
            c, srcc = ckpt_metric(sd, var, "cls", q, "coh")
            mval, srcm = ckpt_metric(sd, var, "mean", q, "coh")
            cs.append(c); ms.append(mval)
            audit("Fig5", "c", f"{sd} {var} cls {q} coh", c, srcc)
            audit("Fig5", "c", f"{sd} {var} meanpool {q} coh", mval, srcm)
            col = G.C_VERM if var == "M1_Unbound" else G.C_BLUE
            ax.plot([2*qi, 2*qi + 1], [c, mval], color=col, alpha=0.7, lw=1.5, marker="o", ms=4.5)
        n_up = sum(m_ > c_ for c_, m_ in zip(cs, ms))
        summ[q] = (np.mean(cs), np.std(cs, ddof=1), np.mean(ms), np.std(ms, ddof=1), n_up)
        ax.text(2*qi + 0.5, 1.0, f"{np.mean(cs):.2f} → {np.mean(ms):.2f}\n({n_up}/6 increase)", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.axvline(1.5, color=G.C_GRAY, ls=":", lw=0.9)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["[CLS]\nrot=off", "MeanPool\nrot=off", "[CLS]\nrot=on", "MeanPool\nrot=on"], fontsize=7.6)
    ax.set_xlim(-0.35, 3.35); ax.set_ylim(0.45, 1.09)
    ax.set_ylabel("Shared-error share (coh_ratio)")
    ax.set_title("Same frozen weights: MeanPool raises the shared-error share")
    ax.legend(handles=[Line2D([0], [0], color=G.C_VERM, marker="o", label="M1_Unbound"),
                       Line2D([0], [0], color=G.C_BLUE, marker="o", label="M2_TechCond")],
              loc="lower right", frameon=True, framealpha=0.9, fontsize=7.0)
    G.panel_label(ax, "c")

    # d: myeloid composition shift, [CLS] vs MeanPool on same checkpoint (all 12 pairs, raw log)
    ax = axes[1, 1]
    lim = 64
    ax.plot([0, lim], [0, lim], color=G.C_GRAY, ls="--", lw=0.8)
    n_above = 0
    for sd, var in CKPTS:
        for q, mk in (("rot_off", "o"), ("rot_on", "s")):
            c = MYE[(sd, var, "cls", q)]; m_ = MYE[(sd, var, "mean_pool", q)]
            n_above += m_["shift"] > c["shift"]
            hm = len(m_["hm"]) > 0
            ax.scatter(c["shift"], m_["shift"], marker=mk, s=60 if hm else 42,
                       color=G.C_VERM if var == "M1_Unbound" else G.C_BLUE,
                       edgecolor="black" if hm else "white", linewidth=1.1 if hm else 0.5, zorder=3)
            audit("Fig5", "d", f"{sd} {var} {q} cls |dMac|+|dMono|", round(c["shift"], 2), "myeloid.log")
            audit("Fig5", "d", f"{sd} {var} {q} meanpool |dMac|+|dMono|", round(m_["shift"], 2), "myeloid.log")
    worst = MYE[(20261206, "M2_TechCond", "mean_pool", "rot_off")]
    ax.annotate(f"Mac {worst['mac'][0]:.0f}%→{worst['mac'][1]:.0f}%\nMono {worst['mono'][0]:.0f}%→{worst['mono'][1]:.0f}%\n+SPP1/FN1/CHI3L1/GPNMB/APOE",
                xy=(MYE[(20261206, 'M2_TechCond', 'cls', 'rot_off')]['shift'], worst["shift"]),
                xytext=(24, 50), fontsize=6.6, fontweight="bold", color=G.C_VERM,
                arrowprops=dict(arrowstyle="->", color=G.C_VERM, lw=1.0))
    ax.text(0.97, 0.05, f"MeanPool > [CLS] in {n_above}/12 pairs", transform=ax.transAxes, ha="right", fontsize=7.3, fontweight="bold")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("[CLS]: myeloid share shift |ΔMac| + |ΔMono| (pp)")
    ax.set_ylabel("MeanPool: myeloid share shift (pp)")
    ax.set_title("IPF myeloid composition under 4-bit: all 12 pairs")
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=G.C_GRAY, label="rot=off", ms=6),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=G.C_GRAY, label="rot=on", ms=6),
                       Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="black", label="MeanPool adds fibrosis\nmarker false positives", ms=7)],
              loc="center right", frameon=True, framealpha=0.9, fontsize=6.6)
    G.panel_label(ax, "d")
    G.save_fig(fig, "Fig5_hlca_500k_pretraining")
    return summ, n_above


if __name__ == "__main__":
    make_fig4()
    summ, n_above = make_fig5()
    print("[coh summary]", {k: tuple(round(float(x), 3) for x in v) for k, v in summ.items()})
    print("[myeloid MeanPool>CLS]", n_above, "/12")
    hm_cls = sum(1 for k, v in MYE.items() if k[2] == "cls" and v["hm"])
    hm_mp = sum(1 for k, v in MYE.items() if k[2] == "mean_pool" and v["hm"])
    print("[hallmark FP rows] cls:", hm_cls, "/12  meanpool:", hm_mp, "/12")
    out = HERE / "figure_source_audit_fig4_fig5.tsv"
    with open(out, "w", encoding="utf-8") as f:
        f.write("figure\tpanel\titem\tvalue\tsource\n")
        for r in AUDIT:
            f.write("\t".join(str(x) for x in r) + "\n")
    print("[audit rows]", len(AUDIT), "->", out)
