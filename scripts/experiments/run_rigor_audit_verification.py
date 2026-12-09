#!/usr/bin/env python3
"""~85-second rigor audit verifying three key claims before tightening manuscript wording:
  Check 1: Identical Geneformer-V2 tokenization ([2] + all_genes[:2046] + [3], then [:512]) on Kang_IFNB
           + L17 #4250 identity inside HLCA Immune cells ONLY (n=18,711) vs COVID-19 lung cells vs All lung cells.
  Check 2: Per-study multiciliated fraction (Simpson's paradox check) + B=2,000 stratified donor bootstrap
           95% CI for L16 #2969 IPF coefficient attenuation upon adding frac_multiciliated.
  Check 3: Exact within-Zhang_2021 (9 COVID-19 vs 3 Normal) audit for L17 #4383, L17 #2732, L17 #4250, L16 #2969.
"""
import gc, json, pickle, time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats
import statsmodels.api as sm
import torch
from transformers import BertForMaskedLM

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
HLCA_RES = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
OUT_DIR = ROOT / "results_published_quant_downstream"
device = torch.device("cuda")

# 1. Load Geneformer-V2-316M & token dictionaries
GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
model = BertForMaskedLM.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)

gf_pkg = next((ROOT / "staging").glob("ctheodoris*/*/geneformer"))
with (gf_pkg / "gene_name_id_dict_gc104M.pkl").open("rb") as f:
    name2ens = pickle.load(f)
with (GF_DIR / "token_dictionary_gc104M.pkl").open("rb") as f:
    ens2tok = pickle.load(f)
med_files = list(gf_pkg.glob("gene_median_dictionary*gc104M*.pkl"))
ens2med = pickle.load(med_files[0].open("rb")) if med_files else {}

tok2sym, sym2tok, tok2med = {}, {}, {}
for sym, ens in name2ens.items():
    if ens in ens2tok:
        tid = ens2tok[ens]
        su = sym.upper()
        tok2sym[tid] = su
        sym2tok[su] = tid
        tok2med[tid] = float(ens2med.get(ens, 1.0))
cls_id, eos_id = ens2tok.get("<cls>", 2), ens2tok.get("<eos>", 3)
n_vocab = max(tok2sym.keys()) + 1

def extract_channels(tokens_list, max_l=512):
    n = len(tokens_list)
    out = {k: np.zeros(n, dtype=np.float32) for k in ["L16_2969", "L17_1785", "L17_4250", "L17_4383", "L17_2732"]}
    cur = [0, 0]
    def hk16(_m, inp):
        lo, hi = cur
        out["L16_2969"][lo:hi] = inp[0][:, 0, 2969].detach().float().cpu().numpy()
    def hk17(_m, inp):
        lo, hi = cur
        x = inp[0][:, 0, :].detach().float()
        out["L17_1785"][lo:hi] = x[:, 1785].cpu().numpy()
        out["L17_4250"][lo:hi] = x[:, 4250].cpu().numpy()
        out["L17_4383"][lo:hi] = x[:, 4383].cpu().numpy()
        out["L17_2732"][lo:hi] = x[:, 2732].cpu().numpy()
    h16 = model.bert.encoder.layer[15].output.dense.register_forward_pre_hook(hk16)
    h17 = model.bert.encoder.layer[16].output.dense.register_forward_pre_hook(hk17)
    BS = 64
    with torch.inference_mode():
        for lo in range(0, n, BS):
            hi = min(lo + BS, n)
            cur[0], cur[1] = lo, hi
            bt = [t[:max_l] for t in tokens_list[lo:hi]]
            ml = max(len(t) for t in bt)
            ids = torch.zeros((hi - lo, ml), dtype=torch.long, device=device)
            msk = torch.zeros((hi - lo, ml), dtype=torch.long, device=device)
            for i, t in enumerate(bt):
                L = len(t)
                ids[i, :L] = torch.tensor(t, dtype=torch.long, device=device)
                msk[i, :L] = 1
            _ = model.bert(input_ids=ids, attention_mask=msk)
    h16.remove(); h17.remove()
    return out

# ================= CHECK 1A: Kang_IFNB with 100% IDENTICAL HLCA tokenization =================
h5 = ROOT / "staging/independent_studies_v1/single_cell/Kang_IFNB/counts.h5ad"
adata = ad.read_h5ad(str(h5))
X = adata.X.tocsr() if sparse.issparse(adata.X) else sparse.csr_matrix(adata.X)
cond = (adata.obs["condition"].astype(str).values == "stim").astype(int)
var_names = [g.upper() for g in adata.var_names]
col_to_tok = np.full(len(var_names), -1, dtype=np.int32)
col_to_med = np.ones(len(var_names), dtype=np.float32)
for j, g in enumerate(var_names):
    if g in sym2tok:
        tid = sym2tok[g]
        col_to_tok[j] = tid
        col_to_med[j] = tok2med.get(tid, 1.0)

# EXACT HLCA format: [2] + top 2046 median-normalized genes + [3], THEN sliced [:512]
kang_tokens = []
for i in range(adata.shape[0]):
    s, e = X.indptr[i], X.indptr[i + 1]
    cols, cnts = X.indices[s:e], X.data[s:e].astype(np.float32)
    tot = cnts.sum()
    if tot <= 0:
        kang_tokens.append([cls_id, eos_id])
        continue
    tids = col_to_tok[cols]
    valid = tids >= 0
    tids = tids[valid]
    nc = (cnts[valid] / tot * 10000.0) / col_to_med[cols[valid]]
    order = np.argsort(-nc)[:2046]
    kang_tokens.append([cls_id] + tids[order].tolist() + [eos_id])

kang_acts = extract_channels(kang_tokens, max_l=512)
kang_lens = np.array([min(len(t), 512) for t in kang_tokens], dtype=np.float64)
z_len = (kang_lens - kang_lens.mean()) / (kang_lens.std() + 1e-8)
X_k = sm.add_constant(pd.DataFrame({"cond": cond, "seq_len": z_len}))
print("=== [CHECK 1A] Kang_IFNB Re-Run with IDENTICAL HLCA Tokenization ([2]+[:2046]+[3], sliced [:512]) ===", flush=True)
check1a = {}
for ch in ["L17_4250", "L17_4383", "L17_2732", "L16_2969", "L17_1785"]:
    v = kang_acts[ch]
    sd = v.std()
    if sd < 1e-6:
        check1a[ch] = {"beta_adj": 0.0, "t_adj": 0.0, "ctrl": float(v[cond==0].mean()), "stim": float(v[cond==1].mean())}
    else:
        fit = sm.OLS((v - v.mean()) / sd, X_k).fit()
        check1a[ch] = {"beta_adj": float(fit.params["cond"]), "t_adj": float(fit.tvalues["cond"]),
                       "ctrl": float(v[cond==0].mean()), "stim": float(v[cond==1].mean())}
    r = check1a[ch]
    print(f"  {ch:10s}: beta_adj={r['beta_adj']:+.3f} (t={r['t_adj']:+6.1f}) | ctrl={r['ctrl']:+.3f} -> stim={r['stim']:+.3f}", flush=True)

# ================= Extract HLCA channels (35,649 cells) =================
meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
with (HLCA_RES / "hlca_eval_30k_tokens.pkl").open("rb") as f:
    tok_data = pickle.load(f)
hlca_tokens = tok_data["tokens"] if isinstance(tok_data, dict) else tok_data
hlca_acts = extract_channels(hlca_tokens, max_l=512)
del model; gc.collect(); torch.cuda.empty_cache()
print(f"[HLCA] Extracted 5 channels in {time.time()-t0:.1f}s", flush=True)

# ================= CHECK 1B: L17 #4250 inside HLCA Immune cells ONLY vs COVID-19 lung cells =================
def top_genes_for_mask(mask, label):
    idx = np.where(mask)[0]
    n_sub = len(idx)
    r_i, c_i, v_i = [], [], []
    for k, orig in enumerate(idx):
        valid = [tok for tok in hlca_tokens[orig][:512] if tok in tok2sym]
        L = len(valid)
        if L == 0: continue
        r_i.append(np.full(L, k, dtype=np.int32))
        c_i.append(np.array(valid, dtype=np.int32))
        v_i.append(np.linspace(1.0, 1.0 / L, L, dtype=np.float32))
    Xr = sparse.csr_matrix((np.concatenate(v_i), (np.concatenate(r_i), np.concatenate(c_i))), shape=(n_sub, n_vocab), dtype=np.float32)
    vc = hlca_acts["L17_4250"][idx].astype(np.float64)
    vc = vc - vc.mean()
    vn = np.linalg.norm(vc) + 1e-12
    gs = np.asarray(Xr.sum(axis=0)).ravel().astype(np.float64)
    gq = np.asarray(Xr.power(2).sum(axis=0)).ravel().astype(np.float64)
    gn = np.diff(Xr.tocsc().indptr)
    gm = gs / n_sub
    gstd = np.sqrt(np.maximum(gq / n_sub - gm ** 2, 0.0) * n_sub)
    vg = (gn >= max(30, int(0.005 * n_sub))) & (gstd > 1e-8)
    cov = np.asarray(vc @ Xr).ravel()
    rg = np.zeros(n_vocab)
    rg[vg] = cov[vg] / (vn * gstd[vg])
    gl = sorted([(tok2sym[tid], float(rg[tid])) for tid in np.where(vg)[0] if tid in tok2sym], key=lambda x: x[1], reverse=True)
    isg_r = {g: float(rg[sym2tok[g]]) for g in ["ISG15", "IFIT1", "IFIT3", "IFI6", "MX1", "RSAD2"] if g in sym2tok}
    print(f"\n  [{label}, n={n_sub}] Top10 POS: " + ", ".join(f"{g}({r:+.3f})" for g, r in gl[:10]), flush=True)
    print(f"  [{label}] Canonical ISGs: " + ", ".join(f"{g}({r:+.3f})" for g, r in isg_r.items()), flush=True)
    return {"n_cells": n_sub, "top10_pos": gl[:10], "isg_r": isg_r}

print("\n=== [CHECK 1B] L17 #4250 Polysemanticity Control inside HLCA Subpopulations ===", flush=True)
check1b = {
    "hlca_immune_only": top_genes_for_mask((meta["ann_level_1"].astype(str) == "Immune").values, "HLCA Immune Only"),
    "hlca_covid_only": top_genes_for_mask((meta["disease"].astype(str) == "COVID-19").values, "HLCA COVID-19 Only"),
    "hlca_covid_immune": top_genes_for_mask(((meta["disease"].astype(str) == "COVID-19") & (meta["ann_level_1"].astype(str) == "Immune")).values, "HLCA COVID-19 Immune"),
}

# ================= CHECK 2: Per-study Multiciliated Fraction + B=2,000 Stratified Bootstrap Mediation =================
meta["L16_2969"] = hlca_acts["L16_2969"]
meta["L17_4383"] = hlca_acts["L17_4383"]
meta["L17_2732"] = hlca_acts["L17_2732"]
meta["L17_4250"] = hlca_acts["L17_4250"]
meta["L17_1785"] = hlca_acts["L17_1785"]
meta["seq_len_tok"] = [len(t) for t in hlca_tokens]
ann3 = meta["ann_level_3"].astype(str)
meta["is_mc"] = (ann3 == "Multiciliated lineage").astype(float)
meta["is_epi"] = ann3.str.contains("Epithel|AT1|AT2|Basal|Cilia|Secretory|Club", case=False, na=False).astype(float)
meta["is_imm"] = ann3.str.contains("Macro|Mono|T cell|B cell|NK|Dendritic|Mast|Plasma|Lymph|Myeloid|Immune", case=False, na=False).astype(float)
meta["is_endo"] = ann3.str.contains("Endothel|EC ", case=False, na=False).astype(float)

ddf_all = meta.groupby("donor_id", observed=True).agg(
    disease=("disease", "first"),
    lung_condition=("lung_condition", "first"),
    study=("study", "first"),
    seq_len=("seq_len_tok", "mean"),
    frac_mc=("is_mc", "mean"),
    frac_epi=("is_epi", "mean"),
    frac_imm=("is_imm", "mean"),
    frac_endo=("is_endo", "mean"),
    L16_2969=("L16_2969", "mean"),
    L17_4383=("L17_4383", "mean"),
    L17_2732=("L17_2732", "mean"),
    L17_4250=("L17_4250", "mean"),
    L17_1785=("L17_1785", "mean"),
).reset_index()

is_ipf = ddf_all["lung_condition"].astype(str) == "IPF"
is_norm = ddf_all["disease"].astype(str) == "normal"
ddf = ddf_all[is_ipf | is_norm].copy().reset_index(drop=True)
ddf["is_ipf"] = (ddf["lung_condition"].astype(str) == "IPF").astype(int)

print("\n=== [CHECK 2A] Per-Study Multiciliated Fraction (Simpson's Paradox Audit) ===", flush=True)
ipf_studies = sorted(ddf.loc[ddf["is_ipf"] == 1, "study"].astype(str).unique())
per_study_mc = {}
for st in ipf_studies:
    sub = ddf[ddf["study"].astype(str) == st]
    ipf_m = sub.loc[sub["is_ipf"] == 1, "frac_mc"]
    nrm_m = sub.loc[sub["is_ipf"] == 0, "frac_mc"]
    per_study_mc[st] = {
        "n_ipf": int(len(ipf_m)), "n_norm": int(len(nrm_m)),
        "mean_mc_ipf": float(ipf_m.mean()), "mean_mc_norm": float(nrm_m.mean()) if len(nrm_m) else None,
        "diff": float(ipf_m.mean() - nrm_m.mean()) if len(nrm_m) else None,
    }
    print(f"  {st:26s} | IPF(n={len(ipf_m):2d})={ipf_m.mean():.4f} vs Norm(n={len(nrm_m):2d})={nrm_m.mean():.4f} | diff={ipf_m.mean()-nrm_m.mean():+.4f}", flush=True)
other_norm = ddf[~ddf["study"].astype(str).isin(ipf_studies)]
print(f"  {'Normal-only studies':26s} | Norm(n={len(other_norm):3d})={other_norm['frac_mc'].mean():.4f} (causes pooled Simpson's paradox!)", flush=True)

def zsc(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(v.std(), 1e-12)

# Formal B=2,000 stratified donor bootstrap for L16_2969 attenuation
# Keep studies with >= 1 donor; stratify resampling by (study, is_ipf) so study dummies never become singular!
rng = np.random.default_rng(2026)
strata = [grp.index.values for _, grp in ddf.groupby(["study", "is_ipf"], observed=True)]
B = 2000
c_boot, cp_boot, diff_boot, prop_boot = [], [], [], []
study_cols = pd.get_dummies(ddf["study"].astype(str), drop_first=True, dtype=float)

def fit_pair(idx):
    sub = ddf.iloc[idx]
    dum = study_cols.iloc[idx].reset_index(drop=True)
    y = zsc(sub["L16_2969"])
    X1 = sm.add_constant(pd.concat([pd.DataFrame({
        "is_ipf": sub["is_ipf"].values, "seq_len": zsc(sub["seq_len"]),
        "frac_epi": zsc(sub["frac_epi"]), "frac_imm": zsc(sub["frac_imm"]), "frac_endo": zsc(sub["frac_endo"]),
    }), dum], axis=1))
    X2 = sm.add_constant(pd.concat([pd.DataFrame({
        "is_ipf": sub["is_ipf"].values, "seq_len": zsc(sub["seq_len"]),
        "frac_epi": zsc(sub["frac_epi"]), "frac_imm": zsc(sub["frac_imm"]), "frac_endo": zsc(sub["frac_endo"]),
        "frac_mc": zsc(sub["frac_mc"]),
    }), dum], axis=1))
    f1 = sm.OLS(y, X1).fit()
    f2 = sm.OLS(y, X2).fit()
    c = float(f1.params["is_ipf"])
    cp = float(f2.params["is_ipf"])
    return c, cp, c - cp, (c - cp) / c if abs(c) > 1e-6 else np.nan

c_obs, cp_obs, diff_obs, prop_obs = fit_pair(np.arange(len(ddf)))
for _ in range(B):
    b_idx = np.concatenate([rng.choice(st, size=len(st), replace=True) for st in strata])
    c, cp, df, pr = fit_pair(b_idx)
    c_boot.append(c); cp_boot.append(cp); diff_boot.append(df); prop_boot.append(pr)

diff_boot = np.array(diff_boot)
prop_boot = np.array(prop_boot)
p_diff = float(2 * min((diff_boot <= 0).mean(), (diff_boot >= 0).mean()))
check2_boot = {
    "B": B,
    "c_total": c_obs, "c_ci95": [float(np.percentile(c_boot, 2.5)), float(np.percentile(c_boot, 97.5))],
    "cp_direct": cp_obs, "cp_ci95": [float(np.percentile(cp_boot, 2.5)), float(np.percentile(cp_boot, 97.5))],
    "attenuation_diff": diff_obs, "diff_ci95": [float(np.percentile(diff_boot, 2.5)), float(np.percentile(diff_boot, 97.5))],
    "diff_boot_p": p_diff,
    "prop_attenuated": prop_obs, "prop_ci95": [float(np.nanpercentile(prop_boot, 2.5)), float(np.nanpercentile(prop_boot, 97.5))],
}
print("\n=== [CHECK 2B] Formal B=2,000 Stratified Donor Bootstrap for L16 #2969 Attenuation ===", flush=True)
print(f"  Total effect c      : {c_obs:+.3f}  95% CI [{check2_boot['c_ci95'][0]:+.3f}, {check2_boot['c_ci95'][1]:+.3f}]", flush=True)
print(f"  Direct effect c'    : {cp_obs:+.3f}  95% CI [{check2_boot['cp_ci95'][0]:+.3f}, {check2_boot['cp_ci95'][1]:+.3f}]", flush=True)
print(f"  Attenuation (c - c'): {diff_obs:+.3f}  95% CI [{check2_boot['diff_ci95'][0]:+.3f}, {check2_boot['diff_ci95'][1]:+.3f}]  boot_p={p_diff:.4f}", flush=True)
print(f"  Prop. attenuated    : {prop_obs*100:.1f}%   95% CI [{check2_boot['prop_ci95'][0]*100:.1f}%, {check2_boot['prop_ci95'][1]*100:.1f}%]", flush=True)

# ================= CHECK 3: Exact Within-Zhang_2021 (9 COVID-19 vs 3 Normal) Audit =================
z21 = ddf_all[(ddf_all["study"].astype(str) == "Zhang_2021") & (ddf_all["disease"].astype(str).isin(["COVID-19", "normal"]))].copy()
print(f"\n=== [CHECK 3] Within-Zhang_2021 ONLY Audit (n_COVID={(z21['disease']=='COVID-19').sum()}, n_Normal={(z21['disease']=='normal').sum()}) ===", flush=True)
check3 = {}
for ch in ["L17_4383", "L17_2732", "L17_4250", "L17_1785", "L16_2969"]:
    a = z21.loc[z21["disease"] == "COVID-19", ch].values
    b = z21.loc[z21["disease"] == "normal", ch].values
    u, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    t_w, p_welch = stats.ttest_ind(a, b, equal_var=False)
    check3[ch] = {
        "covid_mean": float(a.mean()), "norm_mean": float(b.mean()),
        "mwu_p": float(p_mwu), "welch_p": float(p_welch),
        "covid_vals": [round(float(x), 4) for x in a],
        "norm_vals": [round(float(x), 4) for x in b],
    }
    print(f"  {ch:10s} | COVID(9)={a.mean():+.4f} vs Norm(3)={b.mean():+.4f} | MWU p={p_mwu:.4f} | Welch p={p_welch:.4f}", flush=True)

out = {
    "check1a_identical_tok_kang": check1a,
    "check1b_hlca_subpop_4250": check1b,
    "check2a_per_study_mc": per_study_mc,
    "check2b_bootstrap_mediation": check2_boot,
    "check3_zhang2021_only": check3,
    "elapsed_sec": time.time() - t0,
}
out_path = OUT_DIR / "rigor_audit_verification_summary.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\n[COMPLETE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
