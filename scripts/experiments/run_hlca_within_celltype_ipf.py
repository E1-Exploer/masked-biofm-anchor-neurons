#!/usr/bin/env python3
"""~70-second within-cell-type IPF vs Normal (+study) & multiciliated-fraction mediation test
for L16 #2969 (and L17 #2415, L17 #1785, L17 #1326) on strict IPF (n=52) vs Normal (n=245) in HLCA.
"""
import gc, json, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from transformers import BertForMaskedLM

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
HLCA_RES = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
OUT_DIR = ROOT / "results_published_quant_downstream"
device = torch.device("cuda")

# 1. Load HLCA metadata & tokens and filter to strict IPF + Normal ONLY (even faster: ~24k cells!)
meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
with (HLCA_RES / "hlca_eval_30k_tokens.pkl").open("rb") as f:
    tok_data = pickle.load(f)
tokens_list = tok_data["tokens"] if isinstance(tok_data, dict) else tok_data

is_ipf_cell = (meta["lung_condition"].astype(str) == "IPF").values
is_norm_cell = (meta["disease"].astype(str) == "normal").values
keep = is_ipf_cell | is_norm_cell
keep_idx = np.where(keep)[0]
sub_meta = meta.iloc[keep_idx].reset_index(drop=True)
sub_tokens = [tokens_list[i] for i in keep_idx]
sub_meta["is_ipf"] = (sub_meta["lung_condition"].astype(str) == "IPF").astype(int)
sub_meta["seq_len_tok"] = [len(t) for t in sub_tokens]
print(f"[HLCA] Filtered to {len(sub_meta)} cells ({sub_meta['donor_id'].nunique()} donors: "
      f"IPF={sub_meta.loc[sub_meta['is_ipf']==1,'donor_id'].nunique()}, "
      f"Normal={sub_meta.loc[sub_meta['is_ipf']==0,'donor_id'].nunique()})", flush=True)

# 2. Load Geneformer-V2-316M & extract 4 channels on filtered cells (~40s)
GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
model = BertForMaskedLM.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)

n_cells = len(sub_tokens)
acts = {k: np.zeros(n_cells, dtype=np.float32) for k in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"]}
cur = [0, 0]
def hk16(_m, inp):
    lo, hi = cur
    acts["L16_2969"][lo:hi] = inp[0][:, 0, 2969].detach().float().cpu().numpy()
def hk17(_m, inp):
    lo, hi = cur
    x = inp[0][:, 0, :].detach().float()
    acts["L17_1785"][lo:hi] = x[:, 1785].cpu().numpy()
    acts["L17_1326"][lo:hi] = x[:, 1326].cpu().numpy()
    acts["L17_2415"][lo:hi] = x[:, 2415].cpu().numpy()

h16 = model.bert.encoder.layer[15].output.dense.register_forward_pre_hook(hk16)
h17 = model.bert.encoder.layer[16].output.dense.register_forward_pre_hook(hk17)

BS, MAX_L = 64, 512
with torch.inference_mode():
    for lo in range(0, n_cells, BS):
        hi = min(lo + BS, n_cells)
        cur[0], cur[1] = lo, hi
        bt = [t[:MAX_L] for t in sub_tokens[lo:hi]]
        ml = max(len(t) for t in bt)
        ids = torch.zeros((hi - lo, ml), dtype=torch.long, device=device)
        msk = torch.zeros((hi - lo, ml), dtype=torch.long, device=device)
        for i, t in enumerate(bt):
            L = len(t)
            ids[i, :L] = torch.tensor(t, dtype=torch.long, device=device)
            msk[i, :L] = 1
        _ = model.bert(input_ids=ids, attention_mask=msk)

h16.remove(); h17.remove()
del model; gc.collect(); torch.cuda.empty_cache()
for k, v in acts.items():
    sub_meta[k] = v
print(f"[ACTS] Extracted in {time.time()-t0:.1f}s", flush=True)

def zsc(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(v.std(), 1e-12)

# 3. Donor-level mediation test: does L16_2969 IPF signal survive adding frac_multiciliated?
ann3 = sub_meta["ann_level_3"].astype(str)
sub_meta["is_mc"] = (ann3 == "Multiciliated lineage").astype(float)
sub_meta["is_epi"] = ann3.str.contains("Epithel|AT1|AT2|Basal|Cilia|Secretory|Club", case=False, na=False).astype(float)
sub_meta["is_imm"] = ann3.str.contains("Macro|Mono|T cell|B cell|NK|Dendritic|Mast|Plasma|Lymph|Myeloid|Immune", case=False, na=False).astype(float)
sub_meta["is_endo"] = ann3.str.contains("Endothel|EC ", case=False, na=False).astype(float)

ddf = sub_meta.groupby("donor_id", observed=True).agg(
    study=("study", "first"),
    is_ipf=("is_ipf", "first"),
    seq_len=("seq_len_tok", "mean"),
    frac_mc=("is_mc", "mean"),
    frac_epi=("is_epi", "mean"),
    frac_imm=("is_imm", "mean"),
    frac_endo=("is_endo", "mean"),
    L16_2969=("L16_2969", "mean"),
    L17_2415=("L17_2415", "mean"),
    L17_1785=("L17_1785", "mean"),
    L17_1326=("L17_1326", "mean"),
).reset_index()

dummies = pd.get_dummies(ddf["study"].astype(str), drop_first=True, dtype=float)

# Check if frac_mc itself is elevated in IPF (+study)
X_base = sm.add_constant(pd.concat([
    pd.DataFrame({"is_ipf": ddf["is_ipf"].values, "seq_len": zsc(ddf["seq_len"]),
                  "frac_epi": zsc(ddf["frac_epi"]), "frac_imm": zsc(ddf["frac_imm"]), "frac_endo": zsc(ddf["frac_endo"])}),
    dummies.reset_index(drop=True)
], axis=1))
X_plus_mc = sm.add_constant(pd.concat([
    pd.DataFrame({"is_ipf": ddf["is_ipf"].values, "seq_len": zsc(ddf["seq_len"]),
                  "frac_epi": zsc(ddf["frac_epi"]), "frac_imm": zsc(ddf["frac_imm"]), "frac_endo": zsc(ddf["frac_endo"]),
                  "frac_mc": zsc(ddf["frac_mc"])}),
    dummies.reset_index(drop=True)
], axis=1))

# frac_mc ~ is_ipf + study
X_mc_only = sm.add_constant(pd.concat([pd.DataFrame({"is_ipf": ddf["is_ipf"].values}), dummies.reset_index(drop=True)], axis=1))
fit_mc = sm.OLS(zsc(ddf["frac_mc"]), X_mc_only).fit()
mean_mc_ipf = float(ddf.loc[ddf["is_ipf"]==1, "frac_mc"].mean())
mean_mc_norm = float(ddf.loc[ddf["is_ipf"]==0, "frac_mc"].mean())
print(f"\n=== [1] Bronchiolization Check: Multiciliated Fraction in strict IPF vs Normal ===", flush=True)
print(f"  Mean frac_multiciliated: IPF={mean_mc_ipf:.4f} vs Normal={mean_mc_norm:.4f} | +study beta={fit_mc.params['is_ipf']:+.3f} (p={fit_mc.pvalues['is_ipf']:.2e})", flush=True)

mediation = {
    "frac_mc_ipf_mean": mean_mc_ipf,
    "frac_mc_norm_mean": mean_mc_norm,
    "frac_mc_plus_study_beta": float(fit_mc.params["is_ipf"]),
    "frac_mc_plus_study_p": float(fit_mc.pvalues["is_ipf"]),
    "channels": {}
}

print(f"\n=== [2] Donor-Level Mediation: +study vs +study + frac_multiciliated ===", flush=True)
for ch in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"]:
    f1 = sm.OLS(zsc(ddf[ch]), X_base).fit()
    f2 = sm.OLS(zsc(ddf[ch]), X_plus_mc).fit()
    b1, p1 = float(f1.params["is_ipf"]), float(f1.pvalues["is_ipf"])
    b2, p2 = float(f2.params["is_ipf"]), float(f2.pvalues["is_ipf"])
    bmc, pmc = float(f2.params["frac_mc"]), float(f2.pvalues["frac_mc"])
    mediation["channels"][ch] = {
        "beta_base": b1, "p_base": p1,
        "beta_plus_mc": b2, "p_plus_mc": p2,
        "beta_frac_mc": bmc, "p_frac_mc": pmc,
    }
    print(f"  {ch:10s} | +study: beta={b1:+.3f} (p={p1:.2e}) -> +frac_mc: beta={b2:+.3f} (p={p2:.2e}) | frac_mc effect={bmc:+.3f} (p={pmc:.2e})", flush=True)

# 4. Within-cell-type donor-level IPF vs Normal (+study)
within_res = {}
for col in ["ann_level_1", "ann_level_2", "ann_level_3"]:
    res_col = {}
    print(f"\n=== [3] Within-Cell-Type Donor-Level IPF vs Normal (+study) [{col}] ===", flush=True)
    for ct, grp in sub_meta.groupby(col, observed=True):
        cd = grp.groupby(["donor_id", "study", "is_ipf"], as_index=False, observed=True).agg(
            n_cells=("seq_len_tok", "size"),
            seq_len=("seq_len_tok", "mean"),
            L16_2969=("L16_2969", "mean"),
            L17_2415=("L17_2415", "mean"),
            L17_1785=("L17_1785", "mean"),
            L17_1326=("L17_1326", "mean"),
        )
        cd = cd[cd["n_cells"] >= 3].copy()
        n_ipf = int((cd["is_ipf"] == 1).sum())
        n_norm = int((cd["is_ipf"] == 0).sum())
        if n_ipf < 8 or n_norm < 15:
            continue
        sh = set(cd.loc[cd["is_ipf"] == 1, "study"]) & set(cd.loc[cd["is_ipf"] == 0, "study"])
        if len(sh) < 1:
            continue
        ct_entry = {"n_ipf": n_ipf, "n_norm": n_norm, "n_shared_studies": len(sh), "channels": {}}
        dum = pd.get_dummies(cd["study"].astype(str), drop_first=True, dtype=float)
        Xc = sm.add_constant(pd.concat([
            pd.DataFrame({"is_ipf": cd["is_ipf"].values, "seq_len": zsc(cd["seq_len"]), "log_n": np.log1p(cd["n_cells"].values)}),
            dum.reset_index(drop=True)
        ], axis=1))
        for ch in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"]:
            fit = sm.OLS(zsc(cd[ch]), Xc).fit()
            ct_entry["channels"][ch] = {"beta": float(fit.params["is_ipf"]), "p": float(fit.pvalues["is_ipf"])}
        res_col[str(ct)] = ct_entry
        b16, p16 = ct_entry["channels"]["L16_2969"]["beta"], ct_entry["channels"]["L16_2969"]["p"]
        b24, p24 = ct_entry["channels"]["L17_2415"]["beta"], ct_entry["channels"]["L17_2415"]["p"]
        print(f"  {str(ct):30s} (IPF={n_ipf:2d}, Norm={n_norm:3d}, sh={len(sh)}) | L16_2969: {b16:+.3f} (p={p16:.2e}) | L17_2415: {b24:+.3f} (p={p24:.2e})", flush=True)
    within_res[col] = res_col

out = {"mediation": mediation, "within_celltype": within_res, "elapsed_sec": time.time() - t0}
out_path = OUT_DIR / "hlca_within_celltype_ipf_summary.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\n[COMPLETE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
