#!/usr/bin/env python3
"""Strict automated audit of EVERY plotted number in Fig 1a-d, Fig 2a-c, Fig 3a-d, Fig 4a-b, Fig 5b
against the exact raw server files in scratch/server_raw/.
"""
import csv
import json
from pathlib import Path

RAW = Path(__file__).resolve().parent / "server_raw"

w1 = {r["model"]: r for r in csv.DictReader(open(RAW / "w1_model_peaks_by_abs.csv", encoding="utf-8"))}
w3 = json.load(open(RAW / "w3_results.json", encoding="utf-8"))
cellfm = json.load(open(RAW / "cellfm_hlca_summary.json", encoding="utf-8"))
esmc6 = json.load(open(RAW / "esmc600_summary.json", encoding="utf-8"))
h1h2 = json.load(open(RAW / "h1_h2_summary.json", encoding="utf-8"))
h3 = json.load(open(RAW / "h3_summary.json", encoding="utf-8"))
v4f = json.load(open(RAW / "v4_fixes_summary.json", encoding="utf-8"))
lung = json.load(open(RAW / "lung_nonoverlap_summary.json", encoding="utf-8"))
s1 = json.load(open(RAW / "stage1_summary.json", encoding="utf-8"))

rows = []
mismatches = []


def chk(fig, panel, item, plotted, raw_val, src, tol=0.015):
    plotted = float(plotted)
    raw_val = float(raw_val)
    denom = max(abs(raw_val), 1e-12)
    rel = abs(plotted - raw_val) / denom
    ok = (abs(plotted - raw_val) <= 1e-3) or (rel <= tol)
    status = "OK" if ok else "MISMATCH"
    rows.append((fig, panel, item, plotted, raw_val, round(rel * 100, 3), status, src))
    if not ok:
        mismatches.append((fig, panel, item, plotted, raw_val, round(rel * 100, 3), src))


# ---------------- FIG 1a (22 models) ----------------
fig1a_plotted = [
    ("Geneformer-V2-316M", 100.0, 0.037),
    ("CellFM-800M", 92.5, 0.031),
    ("C2S-Scale-2B", 7.7, 0.349),
    ("Geneformer-V1-10M", 50.0, 0.085),
    ("Geneformer-V2-104M", 16.7, 0.081),
    ("UCE-650M", 3.0, 0.007),
    ("Tahoe-x1-70M", 100.0, 0.598),
    ("ESM-2-650M", 84.8, 0.042),
    ("ESM-2-150M", 96.7, 0.049),
    ("ESM-2-3B", 66.7, 0.0964),
    ("ESM-2-35M", 66.7, 0.0567),
    ("ESM-2-8M", 66.7, 0.105),
    ("ESMC300", 93.3, 0.278),
    ("ESM3-1.4B", 97.9, 0.216),
    ("ProGen2-small", 100.0, 0.957),
    ("NT-v2-500M", 100.0, 0.395),
    ("NT-v2-250M", 70.8, 0.118),
    ("NT-v2-50M", 91.7, 0.254),
    ("Caduceus-16L", 100.0, 0.471),
    ("Evo2-1B", 92.0, 0.303),
    ("Evo2-7B", 93.8, 0.237),
]
for m, pd_pct, p_cv in fig1a_plotted:
    r = w1[m]
    chk("Fig1", "a", f"{m} rel_depth%", pd_pct, float(r["rel_depth"]) * 100.0, "w1_model_peaks_by_abs.csv")
    if m == "CellFM-800M":
        chk("Fig1", "a", f"{m} HLCA cv", p_cv, cellfm["c1_peak"]["top1_cv"], "cellfm_hlca_summary.json c1_peak/top1_cv")
    else:
        chk("Fig1", "a", f"{m} cv", p_cv, float(r["top1_cv"]), "w1_model_peaks_by_abs.csv")

# Fig 1b
chk("Fig1", "b", "GF-V2-316M depth%", 100.0, float(w1["Geneformer-V2-316M"]["rel_depth"]) * 100.0, "w1_model_peaks_by_abs.csv")
chk("Fig1", "b", "GF-V2-316M cv", 0.037, float(w1["Geneformer-V2-316M"]["top1_cv"]), "w1_model_peaks_by_abs.csv")
chk("Fig1", "b", "C2S-Scale-2B depth%", 7.7, float(w1["C2S-Scale-2B"]["rel_depth"]) * 100.0, "w1_model_peaks_by_abs.csv")
chk("Fig1", "b", "C2S-Scale-2B cv", 0.349, float(w1["C2S-Scale-2B"]["top1_cv"]), "w1_model_peaks_by_abs.csv")

# Fig 1a/c: ESMC-600M L35
l35 = [x for x in esmc6["late_stats"] if x["layer"] == 35][0]
chk("Fig1", "a", "ESMC-600M 1-prot cv", 0.0052, l35["cv"], "esmc600_summary.json late_stats L35")
chk("Fig1", "c", "ESMC-600M top1/mean", 1026.6, l35["top1_over_mean"], "esmc600_summary.json late_stats L35")
chk("Fig1", "c", "ESMC-600M cls_sel", 7532.0, l35["cls_sel"], "esmc600_summary.json late_stats L35")
chk("Fig1", "c", "ESMC-600M 1/cv", 1.0 / 0.0052, 1.0 / l35["cv"], "esmc600_summary.json late_stats L35")

# Fig 1c: CellFM & GF HLCA
chk("Fig1", "c", "CellFM top1/mean", 14.5, cellfm["c1_peak"]["top1_over_mean"], "cellfm_hlca_summary.json c1_peak")
chk("Fig1", "c", "CellFM cls_sel", 3.46, cellfm["c1_peak"]["cls_selectivity"], "cellfm_hlca_summary.json c1_peak")
chk("Fig1", "c", "CellFM cv", 0.0309, cellfm["c1_peak"]["top1_cv"], "cellfm_hlca_summary.json c1_peak")

gf_l17_scan = [x for x in h1h2["h2_1_layer_scan"] if x["layer"] == 17][0] if isinstance(h1h2["h2_1_layer_scan"], list) else h1h2["h2_1_layer_scan"]["17"]
chk("Fig1", "c", "GF HLCA L17 #1785 top1/mean", 1607.2, gf_l17_scan["top1_over_mean"], "h1_h2_summary.json h2_1_layer_scan L17")
chk("Fig1", "c", "GF HLCA L17 #1785 cls_sel", 152.1, h1h2["h2_1_L17_1785"]["cls_selectivity"], "h1_h2_summary.json h2_1_L17_1785")
chk("Fig1", "c", "GF HLCA L17 #1785 cv", 0.0677, h1h2["h2_1_L17_1785"]["cv"], "h1_h2_summary.json h2_1_L17_1785")

# Fig 1d: W3 causal falsification
chk("Fig1", "d", "LN norm proxy %", -4.23, w3["w3_1_ln_surrogate_frac"] * 100.0, "w3_results.json w3_1_ln_surrogate_frac")
chk("Fig1", "d", "Top-1 scalar %", -0.92, w3["w3_2_top1_scalar_frac"] * 100.0, "w3_results.json w3_2_top1_scalar_frac")
chk("Fig1", "d", "Top-4 scalars %", 1.13, w3["w3_2_top4_scalar_frac"] * 100.0, "w3_results.json w3_2_top4_scalar_frac")
chk("Fig1", "d", "Top-16 scalars %", 14.87, w3["w3_2_top16_scalar_frac"] * 100.0, "w3_results.json w3_2_top16_scalar_frac")
chk("Fig1", "d", "Full column 1785 %", 94.36, w3["w3_2_full_1785_prot_drift_red"] * 100.0, "w3_results.json w3_2_full_1785_prot_drift_red")
if isinstance(w3["w3_4_sink_register"], dict) and "top3_heads_frac" in w3["w3_4_sink_register"]:
    chk("Fig1", "d", "Top-3 attn heads %", 12.25, w3["w3_4_sink_register"]["top3_heads_frac"] * 100.0, "w3_results.json")

# ---------------- FIG 2a, 2b, 2c ----------------
s1a = s1["1A_gf_strict52_ipf"]
fig2_map = [
    ("L17_1785", 1.23e-5, 0.378, 0.0288, 0.0739, 0.0077, 0.1401),
    ("L17_1326", 2.12e-16, 3.40e-8, 0.0967, 0.1074, -0.0190, 0.2338),
    ("L16_2969", 5.86e-14, 1.33e-7, 1.38e-5, 0.3637, 0.2021, 0.5253),
    ("L17_2415", 3.03e-8, 1.01e-6, 0.00192, 0.1508, 0.0561, 0.2455),
]
for k, pu, pno, pst, bst, clo, chi in fig2_map:
    d = s1a[k]
    chk("Fig2", "a", f"{k} univ_p", pu, d["univ_p"], f"stage1_summary.json 1A/{k}")
    chk("Fig2", "a", f"{k} no_st_p", pno, d["ols_no_study"]["p"], f"stage1_summary.json 1A/{k}")
    chk("Fig2", "a", f"{k} +st_p", pst, d["ols_with_study"]["p"], f"stage1_summary.json 1A/{k}")
    chk("Fig2", "b", f"{k} +st_beta", bst, d["ols_with_study"]["beta"], f"stage1_summary.json 1A/{k}")
    chk("Fig2", "b", f"{k} +st_ci_lo", clo, d["ols_with_study"]["ci95"][0], f"stage1_summary.json 1A/{k}")
    chk("Fig2", "b", f"{k} +st_ci_hi", chi, d["ols_with_study"]["ci95"][1], f"stage1_summary.json 1A/{k}")

cf_ipf = cellfm["c2_ipf_peak_anchor"]
chk("Fig2", "a", "CellFM univ_p", 1.38e-3, cf_ipf["univ_p"], "cellfm_hlca_summary.json c2_ipf_peak_anchor")
chk("Fig2", "a", "CellFM no_st_p", 0.198, cf_ipf["ols_no_study"]["coefs"]["is_ipf"]["p"], "cellfm_hlca_summary.json c2_ipf_peak_anchor")
chk("Fig2", "a", "CellFM +st_p", 0.550, cf_ipf["ols_with_study"]["coefs"]["is_ipf"]["p"], "cellfm_hlca_summary.json c2_ipf_peak_anchor")

chk("Fig2", "c", "L17 #1785 spearman", -0.419, h1h2["h2_2_causal_clamp"]["rho_lung_freq"], "h1_h2_summary.json h2_2_causal_clamp")
chk("Fig2", "c", "L17 #2415 spearman", 0.125, v4f["T2_decode"]["L17_2415"]["rho_lung_freq"], "v4_fixes_summary.json T2_decode")
chk("Fig2", "c", "L16 #2969 spearman", 0.228, v4f["T2_decode"]["L16_2969"]["rho_lung_freq"], "v4_fixes_summary.json T2_decode")

# ---------------- FIG 3a, 3b ----------------
a_lung = lung["A_gf316m_pure_lung_pairs"]
chk("Fig3", "a", "Mac/AT2 weight share%", 90.29, h3["h3_2_block16_decomp"]["mac_at2_wgt_share"] * 100.0, "h3_summary.json h3_2_block16_decomp")
chk("Fig3", "a", "Bas/Cil weight share%", 62.41, a_lung["bas_cil_wgt_share"] * 100.0, "lung_nonoverlap_summary.json")
chk("Fig3", "a", "Mac/Mono weight share%", 54.87, a_lung["mac_mono_wgt_share"] * 100.0, "lung_nonoverlap_summary.json")

q_lung = a_lung["arms"]
chk("Fig3", "b", "rot_on unprot Mac/Mono kappa", 0.346, q_lung["rot_on_unprot"]["mac_mono"]["kappa"], "lung_nonoverlap_summary.json")
chk("Fig3", "b", "rot_on prot48 Mac/Mono kappa", 0.074, q_lung["rot_on_prot_48ch"]["mac_mono"]["kappa"], "lung_nonoverlap_summary.json")
chk("Fig3", "b", "rot_off unprot Mac/Mono kappa", 0.567, q_lung["rot_off_unprot"]["mac_mono"]["kappa"], "lung_nonoverlap_summary.json")
chk("Fig3", "b", "rot_off prot48 Mac/Mono kappa", 0.576, q_lung["rot_off_prot_48ch"]["mac_mono"]["kappa"], "lung_nonoverlap_summary.json")

# ---------------- FIG 3c, 3d, 4a, 4b ----------------
esmc_plotted = [
    ("MSH2_HUMAN", 0.3745, 0.3942, 0.9843, 33, 3, 0.833, 12.67, 1.21, -0.09),
    ("HSP82_YEAST", 0.3803, 0.3538, 0.7468, 43, 4, 0.830, 28.99, 0.44, 3.55),
    ("ADRB2_HUMAN", 0.5707, 0.5685, 1.0554, 45, 1, 0.957, 27.19, 1.09, 3.11),
]
for pfx, rref, rq, sh, fn, fp, kap, cp, cr, lp in esmc_plotted:
    akey = [k for k in esmc6["assays"] if k.startswith(pfx)][0]
    ad = esmc6["assays"][akey]
    chk("Fig3", "c", f"{pfx} rho_ref", rref, ad["llr_unprot"]["spearman_ref"], f"esmc600_summary.json {akey}")
    chk("Fig3", "c", f"{pfx} rho_q", rq, ad["llr_unprot"]["spearman_q"], f"esmc600_summary.json {akey}")
    chk("Fig3", "c", f"{pfx} llr_shift", sh, ad["llr_unprot"]["mean_shift"], f"esmc600_summary.json {akey}")
    chk("Fig3", "d", f"{pfx} fn", fn, ad["llr_unprot"]["cutoff_miss"], f"esmc600_summary.json {akey}")
    chk("Fig3", "d", f"{pfx} fp", fp, ad["llr_unprot"]["cutoff_fp"], f"esmc600_summary.json {akey}")
    chk("Fig3", "d", f"{pfx} kappa", kap, ad["llr_unprot"]["cutoff_kappa"], f"esmc600_summary.json {akey}")
    chk("Fig4", "a", f"{pfx} cls_prot96%", cp, ad["cls_coh_red_pct"], f"esmc600_summary.json {akey}")
    chk("Fig4", "a", f"{pfx} cls_rand96%", cr, ad["cls_rand_coh_red_pct"], f"esmc600_summary.json {akey}")
    chk("Fig4", "a", f"{pfx} llr_prot96%", lp, ad["llr_shift_red_pct"], f"esmc600_summary.json {akey}")

a4key = [k for k in esmc6["assays"] if k.startswith("A4D664")][0]
chk("Fig4", "a", "A4D664 cls_prot96%", 40.65, esmc6["assays"][a4key]["cls_coh_red_pct"], f"esmc600_summary.json {a4key}")
chk("Fig4", "a", "A4D664 cls_rand96%", -0.18, esmc6["assays"][a4key]["cls_rand_coh_red_pct"], f"esmc600_summary.json {a4key}")

t4 = v4f["T4_esmc600_zero_point_cal"]
for pfx, cfn, cfp in [("MSH2_HUMAN", 23.4, 12.1), ("HSP82_YEAST", 16.7, 14.8), ("ADRB2_HUMAN", 24.6, 4.7)]:
    tk = [k for k in t4 if k.startswith(pfx)][0]
    d16 = t4[tk]["cal_16mut"]
    chk("Fig4", "b", f"{pfx} cal16 FN", cfn, d16["miss_mean"], f"v4_fixes_summary.json T4/{tk}")
    chk("Fig4", "b", f"{pfx} cal16 FP", cfp, d16["fp_mean"], f"v4_fixes_summary.json T4/{tk}")

# ---------------- FIG 5b ----------------
t1_map = {(r["quant"], r["T"]): r for r in v4f["T1_meanpool_scaling"]}
for T, coh, rms, roff, ron in [
    (1, 0.7638, 1.2295, 0.5507, 0.5213),
    (16, 0.5533, 0.5187, 0.7434, 0.7412),
    (64, 0.4988, 0.3802, 0.7998, 0.8253),
    (256, 0.6139, 0.3454, 0.8817, 0.8964),
    (511, 0.7442, 0.3272, 0.9268, 0.9393),
]:
    chk("Fig5", "b", f"T={T} rot_off coh_norm", coh, t1_map[("rot_off", T)]["coh_norm"], "v4_fixes_summary.json T1")
    chk("Fig5", "b", f"T={T} rot_off rand_rms", rms, t1_map[("rot_off", T)]["rand_rms"], "v4_fixes_summary.json T1")
    chk("Fig5", "b", f"T={T} rot_off coh_ratio", roff, t1_map[("rot_off", T)]["coh_ratio"], "v4_fixes_summary.json T1")
    chk("Fig5", "b", f"T={T} rot_on coh_ratio", ron, t1_map[("rot_on", T)]["coh_ratio"], "v4_fixes_summary.json T1")

out_tsv = Path(__file__).resolve().parent / "figure_source_audit_figs1_2_3_4ab_5b.tsv"
with open(out_tsv, "w", encoding="utf-8") as f:
    f.write("figure\tpanel\titem\tplotted\traw\trel_diff_pct\tstatus\tsource\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")

print(f"=== AUDIT COMPLETE: {len(rows)} checks, {len(mismatches)} MISMATCHES ===")
for mm in mismatches:
    print("  [MISMATCH]", mm)
