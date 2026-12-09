#!/usr/bin/env python3
"""3-min Clinical Downstream Consequence Test on HLCA IPF Myeloid Axis (Macrophage <-> Monocyte):
Across ALL 6 frozen H4 checkpoints (3 seeds x M1/M2), switching [CLS] vs MeanPool on the EXACT SAME WEIGHTS:
  1) Donor-level IPF vs Normal Macrophage/(Macrophage+Monocyte) ratio distortion (strict 27 IPF vs 123 normal held-out donors).
  2) Well-powered STRICT COMMON-DONOR IPF pseudobulk Welch DE (log1p(CPM) + BH-FDR<0.05) on Macrophage & Monocyte,
     measuring DE Jaccard, injected false-positive IPF genes, and hallmark profibrotic markers (SPP1, FN1, CCL18, MMP7, CHI3L1, LGMN, GPNMB, APOE).
"""
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import (
    CLASSES, C2ID, SEED, GF_DIR, E2M1_VALS,
    map_10class, bh_fdr, get_hadamard16, Stage0CellModel,
)

t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_ipf_myeloid_downstream")
S3_OUT = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_ipf_myeloid_downstream")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S3_OUT.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

MAC_ID, MONO_ID = C2ID["Macrophage"], C2ID["Monocyte"]
HALLMARK_GENES = ["SPP1", "FN1", "CCL18", "MMP7", "CHI3L1", "LGMN", "GPNMB", "APOE", "MARCO", "FABP4"]

print("[Myeloid-DE] Loading HLCA Eval 35k panel, raw counts & exact 218/230 donor split...", flush=True)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
with open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb") as f:
    eval_tokens_list = pickle.load(f)

tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
med_dict = pickle.load(open(f"{GF_DIR}/gene_median_dictionary_gc104M.pkl", "rb"))
PAD_ID = tok_dict["<pad>"]

adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
raw_var = adata.raw.var
sym_col = "feature_name" if "feature_name" in raw_var.columns else "original_gene_symbols"
var_syms = list(raw_var[sym_col].astype(str))
hallmark_col_idx = {g: var_syms.index(g) for g in HALLMARK_GENES if g in var_syms}
print(f"[Myeloid-DE] Matched hallmark genes: {list(hallmark_col_idx.keys())}", flush=True)

eval_orig_idx = eval_df["orig_idx"].values.astype(np.int64)
eval_df["lung_condition"] = adata.obs["lung_condition"].astype(str).values[eval_orig_idx]
eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
idx10 = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
y10 = np.array([C2ID[c] for c in df10["cls10"]], dtype=np.int64)

rng_sp = np.random.default_rng(SEED)
unique_donors = df10.groupby("donor_id", observed=True)["disease"].first().reset_index()
train_donors, test_donors = set(), set()
for dis, grp in unique_donors.groupby("disease", observed=True):
    ds = list(grp["donor_id"].values)
    rng_sp.shuffle(ds)
    half = len(ds) // 2
    train_donors.update(ds[:half])
    test_donors.update(ds[half:])
tr10_idx = np.where(df10["donor_id"].isin(train_donors).values)[0]
te10_idx = np.where(df10["donor_id"].isin(test_donors).values)[0]
te_eval_idx = idx10[te10_idx]
df10_te = df10.iloc[te10_idx].copy().reset_index(drop=True)

# Load raw integer counts for the 12,098 test cells ONCE
te_orig = df10_te["orig_idx"].values.astype(np.int64)
ord_te = np.argsort(te_orig)
inv_te = np.argsort(ord_te)
mat_te = adata.raw.X[te_orig[ord_te]]
mat_te = mat_te.tocsr() if sp.issparse(mat_te) else sp.csr_matrix(mat_te)
mat_te = mat_te[inv_te]

# Exact untruncated raw lengths & frozen H4 training (mu=7.2573, sd=0.7237)
ens_list = list(raw_var.index)
keep_col_idx = np.array([j for j, ens in enumerate(ens_list) if ens in tok_dict and ens in med_dict and med_dict[ens] > 0], dtype=np.int64)
ord_e = np.argsort(eval_orig_idx); inv_e = np.argsort(ord_e)
eval_untrunc = np.zeros(len(eval_df), dtype=np.int32)
for st in range(0, len(eval_df), 10000):
    ed = min(st + 10000, len(eval_df))
    mat = adata.raw.X[eval_orig_idx[ord_e[st:ed]]]
    mat = mat.tocsr() if sp.issparse(mat) else sp.csr_matrix(mat)
    eval_untrunc[st:ed] = np.diff(mat[:, keep_col_idx].tocsr().indptr) + 1
eval_untrunc = eval_untrunc[inv_e]
z_untrunc = (np.log1p(eval_untrunc.astype(np.float32)) - 7.2573) / 0.7237

MAX_LEN = 512
eval_toks_512 = np.full((len(eval_df), MAX_LEN), PAD_ID, dtype=np.int64)
eval_lens_512 = np.zeros(len(eval_df), dtype=np.int64)
for i, s in enumerate(eval_tokens_list):
    L = min(len(s), MAX_LEN)
    eval_toks_512[i, :L] = s[:L]
    eval_lens_512[i] = L

e2m1_dev = E2M1_VALS.cuda()
Q16_dev = get_hadamard16("cuda", seed=20261112)

def extract_pm(model, toks, lens, z_arr, pm, quant_cfg=None, bs=64):
    model.eval()
    orig = model.cfg["pool_mode"]
    model.cfg["pool_mode"] = pm
    outs = np.empty((len(lens), model.cfg["d_model"]), dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, len(lens), bs):
            hi = min(lo + bs, len(lens))
            t = torch.from_numpy(toks[lo:hi]).cuda()
            l = torch.from_numpy(lens[lo:hi]).cuda()
            m = torch.arange(t.shape[1], device="cuda")[None, :] < l[:, None]
            tz = torch.from_numpy(z_arr[lo:hi, None]).cuda() if model.cfg["tech_film"] else None
            if quant_cfg is None:
                with torch.autocast("cuda", torch.bfloat16):
                    h = model.encode_cell(t, m, tech_z=(tz.to(torch.bfloat16) if tz is not None else None), quant_cfg=None)
            else:
                h = model.encode_cell(t, m, tech_z=(tz.float() if tz is not None else None), quant_cfg=quant_cfg)
            outs[lo:hi] = h.float().cpu().numpy()
    model.cfg["pool_mode"] = orig
    return outs

def get_donors_for_ct(pred_arr, ct_id):
    m = (pred_arr == ct_id)
    sub = df10_te[m]
    ipf_m = (sub["disease"].astype(str) == "pulmonary fibrosis") & (sub["lung_condition"].astype(str) == "IPF")
    norm_m = (sub["disease"].astype(str) == "normal")
    ci = sub[ipf_m]["donor_id"].astype(str).value_counts()
    cn = sub[norm_m]["donor_id"].astype(str).value_counts()
    return set(ci[ci >= 5].index), set(cn[cn >= 5].index)

def welch_de_on_donors(pred_arr, ct_id, d_ipf, d_norm):
    m = (pred_arr == ct_id)
    sub_df = df10_te[m]
    sub_X = mat_te[m]
    d_all = d_ipf + d_norm
    n_ipf = len(d_ipf)
    pb = np.zeros((len(d_all), sub_X.shape[1]), dtype=np.float64)
    cd = sub_df["donor_id"].astype(str).values
    for i, d in enumerate(d_all):
        pb[i] = np.asarray(sub_X[cd == d].sum(axis=0)).ravel()
    keep_g = (pb >= 1).sum(axis=0) >= 5
    rs = pb.sum(axis=1, keepdims=True)
    log_cpm_full = np.log1p(pb / np.maximum(rs, 1.0) * 1e6)
    g1, g0 = log_cpm_full[:n_ipf, keep_g], log_cpm_full[n_ipf:, keep_g]
    _, pvals = stats.ttest_ind(g1, g0, axis=0, equal_var=False)
    pvals = np.nan_to_num(pvals, nan=1.0)
    fdr = bh_fdr(pvals)
    g_idx = np.where(keep_g)[0]
    sig_set = set(g_idx[fdr < 0.05].tolist())
    # Map hallmark gene FDR & mean diff
    g2pos = {int(gi): pos for pos, gi in enumerate(g_idx)}
    hm_stats = {}
    for gname, gcol in hallmark_col_idx.items():
        if gcol in g2pos:
            pos = g2pos[gcol]
            hm_stats[gname] = {"diff": round(float(g1[:, pos].mean() - g0[:, pos].mean()), 3), "fdr": float(fdr[pos]), "sig": bool(fdr[pos] < 0.05)}
    return sig_set, hm_stats

def donor_myeloid_ratio_test(pred_arr):
    # Strict IPF (27) vs Normal (123) donor-level Macrophage/(Macrophage+Monocyte) ratio
    ipf_m = (df10_te["disease"].astype(str) == "pulmonary fibrosis") & (df10_te["lung_condition"].astype(str) == "IPF")
    norm_m = (df10_te["disease"].astype(str) == "normal")
    sub_m = ipf_m | norm_m
    sub = df10_te[sub_m].copy()
    sub["pred"] = pred_arr[sub_m]
    sub["is_ipf"] = ipf_m[sub_m].astype(int)
    mac_ratios_ipf, mac_ratios_norm = [], []
    mac_fracs_all, mono_fracs_all = [], []
    for d, grp in sub.groupby("donor_id", observed=True):
        nm = int((grp["pred"] == MAC_ID).sum())
        nmo = int((grp["pred"] == MONO_ID).sum())
        mac_fracs_all.append(nm / len(grp))
        mono_fracs_all.append(nmo / len(grp))
        if (nm + nmo) >= 5:
            r = nm / (nm + nmo)
            if grp["is_ipf"].iloc[0] == 1:
                mac_ratios_ipf.append(r)
            else:
                mac_ratios_norm.append(r)
    p = float(stats.mannwhitneyu(mac_ratios_ipf, mac_ratios_norm, alternative="two-sided")[1]) if (len(mac_ratios_ipf) >= 3 and len(mac_ratios_norm) >= 3) else 1.0
    return {
        "mean_mac_pct": round(float(np.mean(mac_fracs_all) * 100), 2),
        "mean_mono_pct": round(float(np.mean(mono_fracs_all) * 100), 2),
        "ipf_mac_ratio_med": round(float(np.median(mac_ratios_ipf)), 4),
        "norm_mac_ratio_med": round(float(np.median(mac_ratios_norm)), 4),
        "mw_p": p,
    }

ckpt_specs = [
    (20261205, "M1_Unbound", "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M1_Unbound.pt"),
    (20261205, "M2_TechCond", "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M2_TechCond.pt"),
    (20261206, "M1_Unbound", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M1_Unbound_s20261206.pt"),
    (20261206, "M2_TechCond", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M2_TechCond_s20261206.pt"),
    (20261207, "M1_Unbound", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M1_Unbound_s20261207.pt"),
    (20261207, "M2_TechCond", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M2_TechCond_s20261207.pt"),
]

rows = []
for sd, vn, cp in ckpt_specs:
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    vsz = ck["state_dict"]["tok_emb.weight"].shape[0]
    mod = Stage0CellModel(vsz, ck["cfg"]).cuda().eval()
    mod.load_state_dict(ck["state_dict"])

    for pm in ["cls", "mean_pool"]:
        h_all = extract_pm(mod, eval_toks_512[idx10], eval_lens_512[idx10], z_untrunc[idx10], pm, None)
        sc = StandardScaler().fit(h_all[tr10_idx])
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(h_all[tr10_idx]), y10[tr10_idx])
        pred_bf = clf.predict(sc.transform(h_all[te10_idx]))
        comp_bf = donor_myeloid_ratio_test(pred_bf)

        for qn, Q16 in [("rot_off", None), ("rot_on", Q16_dev)]:
            hq = extract_pm(mod, eval_toks_512[te_eval_idx], eval_lens_512[te_eval_idx], z_untrunc[te_eval_idx], pm, {"e2m1": e2m1_dev, "Q16": Q16})
            pred_q = clf.predict(sc.transform(hq))
            comp_q = donor_myeloid_ratio_test(pred_q)

            # Strict common-donor DE for Macrophage AND Monocyte
            de_out = {}
            for ct_name, ct_id in [("Macrophage", MAC_ID), ("Monocyte", MONO_ID)]:
                di_bf, dn_bf = get_donors_for_ct(pred_bf, ct_id)
                di_q, dn_q = get_donors_for_ct(pred_q, ct_id)
                c_ipf = sorted(di_bf & di_q)
                c_norm = sorted(dn_bf & dn_q)
                if len(c_ipf) >= 4 and len(c_norm) >= 10:
                    s_bf, hm_bf = welch_de_on_donors(pred_bf, ct_id, c_ipf, c_norm)
                    s_q, hm_q = welch_de_on_donors(pred_q, ct_id, c_ipf, c_norm)
                    ov = len(s_bf & s_q)
                    un = len(s_bf | s_q)
                    j = ov / max(un, 1)
                    # Count hallmark genes newly falsely significant in Monocyte
                    hm_fp = [g for g in hm_q if hm_q[g]["sig"] and not hm_bf.get(g, {}).get("sig", False)]
                    de_out[ct_name] = {
                        "n_ipf": len(c_ipf), "n_norm": len(c_norm),
                        "ref_sig": len(s_bf), "q_sig": len(s_q),
                        "lost": len(s_bf - s_q), "gained": len(s_q - s_bf),
                        "jaccard": round(j, 4), "hallmark_fp": hm_fp,
                    }
                else:
                    de_out[ct_name] = {"n_ipf": len(c_ipf), "n_norm": len(c_norm), "jaccard": None}

            row = {
                "seed": sd, "variant": vn, "pool": pm, "quant": qn,
                "bf_mac_pct": comp_bf["mean_mac_pct"], "q_mac_pct": comp_q["mean_mac_pct"],
                "bf_mono_pct": comp_bf["mean_mono_pct"], "q_mono_pct": comp_q["mean_mono_pct"],
                "bf_ratio_ipf": comp_bf["ipf_mac_ratio_med"], "q_ratio_ipf": comp_q["ipf_mac_ratio_med"],
                "bf_ratio_norm": comp_bf["norm_mac_ratio_med"], "q_ratio_norm": comp_q["norm_mac_ratio_med"],
                "mac_de": de_out["Macrophage"], "mono_de": de_out["Monocyte"],
            }
            rows.append(row)
            md, mod_de = de_out["Macrophage"], de_out["Monocyte"]
            print(f"  [s={sd} {vn:11s} {pm:9s} {qn:7s}] Mac% {comp_bf['mean_mac_pct']}->{comp_q['mean_mac_pct']}, Mono% {comp_bf['mean_mono_pct']}->{comp_q['mean_mono_pct']} | Mac_DE({md['n_ipf']}v{md['n_norm']}) J={md.get('jaccard')} (ref={md.get('ref_sig')},q={md.get('q_sig')}) | Mono_DE({mod_de['n_ipf']}v{mod_de['n_norm']}) J={mod_de.get('jaccard')} (ref={mod_de.get('ref_sig')},q={mod_de.get('q_sig')}, hm_fp={mod_de.get('hallmark_fp')})", flush=True)
    del mod; gc.collect(); torch.cuda.empty_cache()

for d in [OUT_DIR, S3_OUT]:
    (d / "ipf_myeloid_downstream_summary.json").write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "rows": rows}, indent=2))
print(f"\n[IPF MYELOID DOWNSTREAM COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
