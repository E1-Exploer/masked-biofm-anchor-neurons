#!/usr/bin/env python3
"""~70-second zero-shot cross-tissue transfer:
PBMC IFN-beta neurons discovered in Kang_IFNB (L17 #4250 ISG+, L16 #4499 IFN-, L17 #4383 B-cell/IFN-, L17 #2732 Ribo)
evaluated zero-shot across ALL 35,649 HLCA human lung cells (449 donors, 7 lung diseases vs 245 Normal),
plus unbiased 20,271-gene & 50-Hallmark correlation of L17 #4250 inside human lung tissue.
"""
import gc, json, pickle, time
from pathlib import Path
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

# 1. Load Geneformer-V2-316M & gene dict
GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
model = BertForMaskedLM.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)

gf_pkg = next((ROOT / "staging").glob("ctheodoris*/*/geneformer"))
with (gf_pkg / "gene_name_id_dict_gc104M.pkl").open("rb") as f:
    name2ens = pickle.load(f)
with (GF_DIR / "token_dictionary_gc104M.pkl").open("rb") as f:
    ens2tok = pickle.load(f)
tok2sym, sym2tok = {}, {}
for sym, ens in name2ens.items():
    if ens in ens2tok:
        tid = ens2tok[ens]
        tok2sym[tid] = sym.upper()
        sym2tok[sym.upper()] = tid
n_vocab = max(tok2sym.keys()) + 1

# 2. Load HLCA 35,649 cells
meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
with (HLCA_RES / "hlca_eval_30k_tokens.pkl").open("rb") as f:
    tok_data = pickle.load(f)
tokens_list = tok_data["tokens"] if isinstance(tok_data, dict) else tok_data
n_cells = len(tokens_list)

# 3. Extract PBMC-discovered channels zero-shot on all 35,649 HLCA lung cells
channels = ["L17_4250", "L16_4499", "L17_4383", "L17_2732"]
acts = {k: np.zeros(n_cells, dtype=np.float32) for k in channels}
cur = [0, 0]
def hk16(_m, inp):
    lo, hi = cur
    acts["L16_4499"][lo:hi] = inp[0][:, 0, 4499].detach().float().cpu().numpy()
def hk17(_m, inp):
    lo, hi = cur
    x = inp[0][:, 0, :].detach().float()
    acts["L17_4250"][lo:hi] = x[:, 4250].cpu().numpy()
    acts["L17_4383"][lo:hi] = x[:, 4383].cpu().numpy()
    acts["L17_2732"][lo:hi] = x[:, 2732].cpu().numpy()

h16 = model.bert.encoder.layer[15].output.dense.register_forward_pre_hook(hk16)
h17 = model.bert.encoder.layer[16].output.dense.register_forward_pre_hook(hk17)

BS, MAX_L = 64, 512
with torch.inference_mode():
    for lo in range(0, n_cells, BS):
        hi = min(lo + BS, n_cells)
        cur[0], cur[1] = lo, hi
        bt = [t[:MAX_L] for t in tokens_list[lo:hi]]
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
print(f"[ACTS] Extracted 4 PBMC channels zero-shot on {n_cells} HLCA lung cells in {time.time()-t0:.1f}s", flush=True)

# 4. 7-Disease Specificity Matrix vs 245 Normal (identical formula to run_hlca_disease_specificity_and_hallmark.py)
for k, v in acts.items():
    meta[k] = v
meta["seq_len_tok"] = [len(t) for t in tokens_list]
ann3 = meta["ann_level_3"].astype(str)
meta["is_epi"] = ann3.str.contains("Epithel|AT1|AT2|Basal|Cilia|Secretory|Club", case=False, na=False).astype(float)
meta["is_imm"] = ann3.str.contains("Macro|Mono|T cell|B cell|NK|Dendritic|Mast|Plasma|Lymph|Myeloid|Immune", case=False, na=False).astype(float)
meta["is_endo"] = ann3.str.contains("Endothel|EC ", case=False, na=False).astype(float)

donor_df = meta.groupby("donor_id", observed=True).agg(
    disease=("disease", "first"),
    lung_condition=("lung_condition", "first"),
    study=("study", "first"),
    seq_len=("seq_len_tok", "mean"),
    frac_epi=("is_epi", "mean"),
    frac_imm=("is_imm", "mean"),
    frac_endo=("is_endo", "mean"),
    L17_4250=("L17_4250", "mean"),
    L16_4499=("L16_4499", "mean"),
    L17_4383=("L17_4383", "mean"),
    L17_2732=("L17_2732", "mean"),
).reset_index()

def zsc(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(v.std(), 1e-12)

dis_defs = [
    ("strict_IPF", donor_df["lung_condition"].astype(str) == "IPF"),
    ("ILD_independent", donor_df["disease"].astype(str) == "interstitial lung disease"),
    ("lung_adenocarcinoma", donor_df["disease"].astype(str) == "lung adenocarcinoma"),
    ("COPD", donor_df["disease"].astype(str) == "chronic obstructive pulmonary disease"),
    ("cystic_fibrosis", donor_df["disease"].astype(str) == "cystic fibrosis"),
    ("pneumonia", donor_df["disease"].astype(str) == "pneumonia"),
    ("COVID-19", donor_df["disease"].astype(str) == "COVID-19"),
]
norm_mask = donor_df["disease"].astype(str) == "normal"

spec_res = {}
print("\n=== Zero-Shot 7-Disease Matrix in HLCA Lung (PBMC-Discovered Neurons) ===", flush=True)
for dname, dmask in dis_defs:
    sub = donor_df[dmask | norm_mask].copy().reset_index(drop=True)
    sub["is_dis"] = (dmask[dmask | norm_mask]).astype(int).values
    n_dis = int(sub["is_dis"].sum())
    dis_st = set(sub.loc[sub["is_dis"] == 1, "study"].astype(str))
    norm_st = set(sub.loc[sub["is_dis"] == 0, "study"].astype(str))
    shared = dis_st & norm_st
    print(f"\n--- {dname} (n={n_dis}, studies={len(dis_st)}, shared_ctrl_studies={len(shared)}) ---", flush=True)
    spec_res[dname] = {"n_dis": n_dis, "n_shared_studies": len(shared), "channels": {}}
    X_cov = pd.DataFrame({
        "is_dis": sub["is_dis"].values,
        "seq_len": zsc(sub["seq_len"]),
        "frac_epi": zsc(sub["frac_epi"]),
        "frac_imm": zsc(sub["frac_imm"]),
        "frac_endo": zsc(sub["frac_endo"]),
    })
    dummies = pd.get_dummies(sub["study"].astype(str), drop_first=True, dtype=float)
    X_st = sm.add_constant(pd.concat([X_cov.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1))
    X_cov_c = sm.add_constant(X_cov)
    for ch in channels:
        y = zsc(sub[ch])
        u_stat, u_p = stats.mannwhitneyu(y[sub["is_dis"]==1], y[sub["is_dis"]==0], alternative="two-sided")
        d_u = float(y[sub["is_dis"]==1].mean() - y[sub["is_dis"]==0].mean())
        fc = sm.OLS(y, X_cov_c).fit()
        entry = {"univ_d": d_u, "univ_p": float(u_p), "cov_beta": float(fc.params["is_dis"]), "cov_p": float(fc.pvalues["is_dis"])}
        if len(shared) >= 1:
            fs = sm.OLS(y, X_st).fit()
            entry["study_beta"] = float(fs.params["is_dis"])
            entry["study_p"] = float(fs.pvalues["is_dis"])
            print(f"  {ch:10s}: univ={d_u:+.3f} (p={u_p:.2e}) | cov={entry['cov_beta']:+.3f} (p={entry['cov_p']:.2e}) | +study={entry['study_beta']:+.3f} (p={entry['study_p']:.2e})", flush=True)
        else:
            print(f"  {ch:10s}: univ={d_u:+.3f} (p={u_p:.2e}) | cov={entry['cov_beta']:+.3f} (p={entry['cov_p']:.2e})", flush=True)
        spec_res[dname]["channels"][ch] = entry

# 5. Check unbiased Top 10 genes & Top 5 Hallmarks of L17 #4250 INSIDE HLCA LUNG (n=35,649)!
rows_idx, cols_idx, vals = [], [], []
for i, toks in enumerate(tokens_list):
    valid = [tok for tok in toks[:MAX_L] if tok in tok2sym]
    L = len(valid)
    if L == 0: continue
    rows_idx.append(np.full(L, i, dtype=np.int32))
    cols_idx.append(np.array(valid, dtype=np.int32))
    vals.append(np.linspace(1.0, 1.0 / L, L, dtype=np.float32))
X_rank = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows_idx), np.concatenate(cols_idx))), shape=(n_cells, n_vocab), dtype=np.float32)

gene_sum = np.asarray(X_rank.sum(axis=0)).ravel().astype(np.float64)
gene_sq = np.asarray(X_rank.power(2).sum(axis=0)).ravel().astype(np.float64)
gene_nnz = np.diff(X_rank.tocsc().indptr)
gene_mean = gene_sum / n_cells
gene_std = np.sqrt(np.maximum(gene_sq / n_cells - gene_mean ** 2, 0.0) * n_cells)
valid_g = (gene_nnz >= 100) & (gene_std > 1e-8)

vc = acts["L17_4250"].astype(np.float64) - acts["L17_4250"].mean()
vn = np.linalg.norm(vc) + 1e-12
cov_num = np.asarray(vc @ X_rank).ravel()
r_g = np.zeros(n_vocab)
r_g[valid_g] = cov_num[valid_g] / (vn * gene_std[valid_g])
g_list = sorted([(tok2sym[tid], float(r_g[tid])) for tid in np.where(valid_g)[0] if tid in tok2sym], key=lambda x: x[1], reverse=True)

# Top 5 Hallmarks in HLCA Lung
gmt_path = Path("/cloud/cloud-ssd1/paper3_virtual_cell/datasets/arc_vcc_2025/champion_cache/MSigDB_Hallmark_2020.gmt")
hallmarks = {}
with gmt_path.open("r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) < 3: continue
        tids = [sym2tok[g.upper()] for g in parts[2:] if g.upper() in sym2tok]
        if len(tids) >= 5: hallmarks[parts[0]] = sorted(set(tids))
p_names = list(hallmarks.keys())
W_mod = np.zeros((n_vocab, len(p_names)), dtype=np.float32)
for j, pn in enumerate(p_names):
    W_mod[hallmarks[pn], j] = 1.0 / len(hallmarks[pn])
mod_scores = X_rank @ W_mod
Mc = mod_scores - mod_scores.mean(axis=0, keepdims=True)
r_hall = (vc @ Mc) / (vn * (np.linalg.norm(Mc, axis=0) + 1e-12))
h_list = sorted([(p_names[j], float(r_hall[j])) for j in range(len(p_names))], key=lambda x: abs(x[1]), reverse=True)

print("\n=== Zero-Shot Identity of L17 #4250 INSIDE HLCA Human Lung (n=35,649 cells) ===", flush=True)
print("  Top5 Hallmarks:", ", ".join(f"{p}({v:+.3f})" for p, v in h_list[:5]), flush=True)
print("  Top15 POS genes:", ", ".join(f"{g}({v:+.3f})" for g, v in g_list[:15]), flush=True)

out = {
    "hlca_7disease_zeroshot": spec_res,
    "L17_4250_in_hlca_lung": {"top5_hallmarks": h_list[:5], "top15_pos_genes": g_list[:15]},
    "elapsed_sec": time.time() - t0,
}
out_path = OUT_DIR / "hlca_zeroshot_ifnb_transfer_summary.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\n[COMPLETE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
