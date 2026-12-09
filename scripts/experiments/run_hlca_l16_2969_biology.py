#!/usr/bin/env python3
"""~80-second cell-level & donor-level biological validation of L16 #2969 (IPF-specific neuron)
vs L17 #2415, L17 #1785, L17 #1326, and 10 random L16 channels across HLCA (35,649 cells, 449 donors).

Part A: Cell-type specificity & within-cell-type IPF vs Normal (+study) deconfounding.
Part B: Unbiased 50-Pathway MSigDB Hallmark 2020 cell-level & donor-level rank-expression correlation
        + 4 literature IPF/housekeeping modules + top 15 individual correlated genes (20,271 genes)
        + 10 random L16 channel controls.
"""
import gc, json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats
import statsmodels.api as sm
import torch
from transformers import BertForMaskedLM

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import bh_fdr

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
HLCA_RES = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
OUT_DIR = ROOT / "results_published_quant_downstream"
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

# 1. Load Geneformer-V2-316M & gene dictionary
GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
model = BertForMaskedLM.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)

with next((ROOT / "staging").glob("ctheodoris*/*/geneformer/gene_name_id_dict_gc104M.pkl")).open("rb") as f:
    name2ens = pickle.load(f)
with (GF_DIR / "token_dictionary_gc104M.pkl").open("rb") as f:
    ens2tok = pickle.load(f)
tok2sym = {}
sym2tok = {}
for sym, ens in name2ens.items():
    if ens in ens2tok:
        tid = ens2tok[ens]
        su = sym.upper()
        tok2sym[tid] = su
        sym2tok[su] = tid
n_vocab = max(tok2sym.keys()) + 1
print(f"[GF-316M] Loaded model & {len(tok2sym)} token->symbol mappings", flush=True)

# 2. Load HLCA metadata & tokens
meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
with (HLCA_RES / "hlca_eval_30k_tokens.pkl").open("rb") as f:
    tok_data = pickle.load(f)
tokens_list = tok_data["tokens"] if isinstance(tok_data, dict) else tok_data
n_cells = len(tokens_list)
print(f"[HLCA] {n_cells} cells, {meta['donor_id'].nunique()} donors. Meta cols: {list(meta.columns)}", flush=True)

# 3. Extract activations for target channels + 10 random L16 channels
rng = np.random.default_rng(2026)
rand_l16 = sorted(rng.choice([c for c in range(4608) if c != 2969], size=10, replace=False).tolist())
acts = {
    "L16_2969": np.zeros(n_cells, dtype=np.float32),
    "L17_1785": np.zeros(n_cells, dtype=np.float32),
    "L17_1326": np.zeros(n_cells, dtype=np.float32),
    "L17_2415": np.zeros(n_cells, dtype=np.float32),
}
for c in rand_l16:
    acts[f"rand_L16_{c}"] = np.zeros(n_cells, dtype=np.float32)

cur = [0, 0]
def hk16(_m, inp):
    lo, hi = cur
    x = inp[0][:, 0, :].detach().float()
    acts["L16_2969"][lo:hi] = x[:, 2969].cpu().numpy()
    for c in rand_l16:
        acts[f"rand_L16_{c}"][lo:hi] = x[:, c].cpu().numpy()

def hk17(_m, inp):
    lo, hi = cur
    x = inp[0][:, 0, :].detach().float()
    acts["L17_1785"][lo:hi] = x[:, 1785].cpu().numpy()
    acts["L17_1326"][lo:hi] = x[:, 1326].cpu().numpy()
    acts["L17_2415"][lo:hi] = x[:, 2415].cpu().numpy()

h16 = model.bert.encoder.layer[15].output.dense.register_forward_pre_hook(hk16)
h17 = model.bert.encoder.layer[16].output.dense.register_forward_pre_hook(hk17)

BS = 64
MAX_L = 512
with torch.inference_mode():
    for lo in range(0, n_cells, BS):
        hi = min(lo + BS, n_cells)
        cur[0], cur[1] = lo, hi
        batch_toks = [t[:MAX_L] for t in tokens_list[lo:hi]]
        ml = max(len(t) for t in batch_toks)
        ids = torch.zeros((hi - lo, ml), dtype=torch.long, device=device)
        mask = torch.zeros((hi - lo, ml), dtype=torch.long, device=device)
        for i, t in enumerate(batch_toks):
            L = len(t)
            ids[i, :L] = torch.tensor(t, dtype=torch.long, device=device)
            mask[i, :L] = 1
        _ = model.bert(input_ids=ids, attention_mask=mask)

h16.remove()
h17.remove()
del model
gc.collect()
torch.cuda.empty_cache()
print(f"[ACTS] Extracted 14 channels across {n_cells} cells in {time.time()-t0:.1f}s", flush=True)

# 4. Identify cell-type column(s)
ct_candidates = [c for c in ["ann_level_1", "ann_level_2", "ann_level_3", "ann_finest_level", "cell_type", "lineage", "broad_cell_type"] if c in meta.columns]
print(f"[META] Cell-type columns found: {ct_candidates}", flush=True)

part_a = {"cell_type_cols": ct_candidates, "cell_type_profiles": {}, "within_celltype_ipf": {}}

# Z-score L16_2969 for intuitive cell-type profiling
for col in ct_candidates[:3]:
    prof = {}
    vc = meta[col].value_counts()
    valid_cts = vc[vc >= 100].index.tolist()
    for ch in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"]:
        z = (acts[ch] - acts[ch].mean()) / (acts[ch].std() + 1e-8)
        rows = []
        for ct in valid_cts:
            m = (meta[col].values == ct)
            rows.append({"cell_type": str(ct), "n_cells": int(m.sum()), "mean_z": float(z[m].mean()), "std_z": float(z[m].std())})
        rows.sort(key=lambda r: r["mean_z"], reverse=True)
        prof[ch] = rows
    part_a["cell_type_profiles"][col] = prof
    print(f"\n--- Top & Bottom cell types for L16_2969 ({col}) ---", flush=True)
    for r in prof["L16_2969"][:6]:
        print(f"  TOP  {r['cell_type']:35s} n={r['n_cells']:5d}  mean_z={r['mean_z']:+.3f}", flush=True)
    for r in prof["L16_2969"][-4:]:
        print(f"  BOT  {r['cell_type']:35s} n={r['n_cells']:5d}  mean_z={r['mean_z']:+.3f}", flush=True)

# Within-cell-type donor-level IPF vs Normal (+study) regression
dis_col = "disease" if "disease" in meta.columns else [c for c in meta.columns if "dis" in c.lower()][0]
study_col = "study" if "study" in meta.columns else [c for c in meta.columns if "study" in c.lower() or "dataset" in c.lower()][0]
seq_lens = np.array([min(len(t), MAX_L) for t in tokens_list], dtype=np.float32)

# Pick the best broad lineage column (prefer ann_level_1 or ann_level_2 or first available)
broad_col = next((c for c in ["ann_level_1", "ann_level_2", "ann_level_3", "cell_type"] if c in ct_candidates), None)
finer_col = next((c for c in ["ann_level_2", "ann_level_3", "cell_type"] if c in ct_candidates and c != broad_col), None)

for col in [c for c in [broad_col, finer_col] if c is not None]:
    res_col = {}
    is_ipf_norm = meta[dis_col].isin(["idiopathic pulmonary fibrosis", "normal"]).values
    sub_meta = meta.loc[is_ipf_norm].copy()
    sub_meta["seq_len"] = seq_lens[is_ipf_norm]
    sub_meta["is_ipf"] = (sub_meta[dis_col] == "idiopathic pulmonary fibrosis").astype(int)
    for ch in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"]:
        sub_meta[ch] = acts[ch][is_ipf_norm]

    print(f"\n=== Within-Cell-Type Donor-Level IPF vs Normal (+study) [{col}] ===", flush=True)
    for ct, grp in sub_meta.groupby(col):
        ddf = grp.groupby(["donor_id", study_col, "is_ipf"], as_index=False).agg(
            n_cells=("seq_len", "size"),
            seq_len=("seq_len", "mean"),
            L16_2969=("L16_2969", "mean"),
            L17_2415=("L17_2415", "mean"),
            L17_1785=("L17_1785", "mean"),
            L17_1326=("L17_1326", "mean"),
        )
        # require >= 5 cells per donor in this cell type, >= 10 IPF donors, >= 20 normal donors
        ddf = ddf[ddf["n_cells"] >= 5].copy()
        n_ipf = int((ddf["is_ipf"] == 1).sum())
        n_norm = int((ddf["is_ipf"] == 0).sum())
        if n_ipf < 10 or n_norm < 20:
            continue
        # check shared studies
        ipf_studies = set(ddf.loc[ddf["is_ipf"] == 1, study_col])
        norm_studies = set(ddf.loc[ddf["is_ipf"] == 0, study_col])
        shared = ipf_studies & norm_studies
        if len(shared) < 1:
            continue
        ct_res = {"n_ipf_donors": n_ipf, "n_norm_donors": n_norm, "n_shared_studies": len(shared), "channels": {}}
        for ch in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"]:
            y = (ddf[ch].values - ddf[ch].mean()) / (ddf[ch].std() + 1e-8)
            X_cov = pd.DataFrame({
                "is_ipf": ddf["is_ipf"].values,
                "seq_len": (ddf["seq_len"].values - ddf["seq_len"].mean()) / (ddf["seq_len"].std() + 1e-8),
                "log_n": np.log1p(ddf["n_cells"].values),
            })
            dummies = pd.get_dummies(ddf[study_col].astype(str), drop_first=True, dtype=float)
            X = sm.add_constant(pd.concat([X_cov.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1))
            fit = sm.OLS(y, X).fit()
            beta = float(fit.params["is_ipf"])
            pval = float(fit.pvalues["is_ipf"])
            ct_res["channels"][ch] = {"beta_plus_study": beta, "p_plus_study": pval}
        res_col[str(ct)] = ct_res
        b2969 = ct_res["channels"]["L16_2969"]["beta_plus_study"]
        p2969 = ct_res["channels"]["L16_2969"]["p_plus_study"]
        b2415 = ct_res["channels"]["L17_2415"]["beta_plus_study"]
        p2415 = ct_res["channels"]["L17_2415"]["p_plus_study"]
        print(f"  {str(ct):32s} (IPF={n_ipf:2d}, Norm={n_norm:3d}, sh={len(shared)}) | L16_2969: {b2969:+.3f} (p={p2969:.2e}) | L17_2415: {b2415:+.3f} (p={p2415:.2e})", flush=True)
    part_a["within_celltype_ipf"][col] = res_col

# 5. Part B: Build sparse cell x gene rank-percentile matrix directly from tokens_list
print("\n[PART B] Building sparse cell x gene rank-percentile matrix...", flush=True)
rows_idx, cols_idx, vals = [], [], []
for i, toks in enumerate(tokens_list):
    t = toks[:MAX_L]
    # skip special tokens (< 3 or not in tok2sym)
    valid = [tok for tok in t if tok in tok2sym]
    L = len(valid)
    if L == 0:
        continue
    # rank percentile: top gene = 1.0, bottom gene = 1/L
    scores = np.linspace(1.0, 1.0 / L, L, dtype=np.float32)
    rows_idx.append(np.full(L, i, dtype=np.int32))
    cols_idx.append(np.array(valid, dtype=np.int32))
    vals.append(scores)

X_rank = sparse.csr_matrix(
    (np.concatenate(vals), (np.concatenate(rows_idx), np.concatenate(cols_idx))),
    shape=(n_cells, n_vocab),
    dtype=np.float32,
)
print(f"[PART B] Built X_rank {X_rank.shape}, nnz={X_rank.nnz:,} in {time.time()-t0:.1f}s", flush=True)

# Load 50 official MSigDB Hallmark pathways
gmt_path = Path("/cloud/cloud-ssd1/paper3_virtual_cell/datasets/arc_vcc_2025/champion_cache/MSigDB_Hallmark_2020.gmt")
hallmarks = {}
with gmt_path.open("r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        pname = parts[0]
        tids = [sym2tok[g.upper()] for g in parts[2:] if g.upper() in sym2tok]
        if len(tids) >= 5:
            hallmarks[pname] = sorted(set(tids))

# 4 literature-defined IPF / housekeeping gene modules (clearly labeled as targeted checks)
lit_modules = {
    "LIT_IPF_SPP1_Macrophage": ["SPP1", "MMP9", "GPNMB", "TREM2", "LGMN", "CHIT1", "CCL18", "FABP5", "CTSK", "CD9", "MERTK", "LIPA"],
    "LIT_IPF_Aberrant_Basaloid": ["KRT17", "KRT5", "TP63", "MMP7", "COL1A1", "FN1", "VIM", "CDKN2A", "CDKN1A", "EPHB2", "SOX9", "ITGB6"],
    "LIT_IPF_Myofibroblast_ECM": ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "LUM", "DCN", "MMP2", "LOXL2", "TAGLN"],
    "LIT_Ribosomal_RPL_RPS": [s for s in sym2tok if s.startswith("RPL") or s.startswith("RPS")],
}
lit_tids = {k: sorted(set(sym2tok[g] for g in v if g in sym2tok)) for k, v in lit_modules.items()}

# Compute cell-level module score matrix: (n_cells, 50 + 4)
p_names = list(hallmarks.keys())
l_names = list(lit_tids.keys())
all_mod_names = p_names + l_names
W_mod = np.zeros((n_vocab, len(all_mod_names)), dtype=np.float32)
for j, pn in enumerate(p_names):
    tids = hallmarks[pn]
    W_mod[tids, j] = 1.0 / len(tids)
for j, ln in enumerate(l_names):
    tids = lit_tids[ln]
    W_mod[tids, len(p_names) + j] = 1.0 / len(tids)

mod_scores = X_rank @ W_mod  # (n_cells, 54) dense float32

# Fast vectorized Pearson correlation across all 35,649 cells (and Spearman for target channels)
def corr_vec_mat(v, M):
    vc = v - v.mean()
    Mc = M - M.mean(axis=0, keepdims=True)
    num = vc @ Mc
    den = (np.linalg.norm(vc) * np.linalg.norm(Mc, axis=0)) + 1e-12
    return num / den

# Also compute donor-level IPF+Normal (+study residualized) correlation for the 54 modules!
is_ipf_norm = meta[dis_col].isin(["idiopathic pulmonary fibrosis", "normal"]).values
df_d = pd.DataFrame({
    "donor_id": meta.loc[is_ipf_norm, "donor_id"].values,
    "study": meta.loc[is_ipf_norm, study_col].values,
    "is_ipf": (meta.loc[is_ipf_norm, dis_col].values == "idiopathic pulmonary fibrosis").astype(int),
})
for ch in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"] + [f"rand_L16_{c}" for c in rand_l16]:
    df_d[ch] = acts[ch][is_ipf_norm]
for j, mn in enumerate(all_mod_names):
    df_d[f"m_{j}"] = mod_scores[is_ipf_norm, j]

donor_agg = df_d.groupby(["donor_id", "study", "is_ipf"], as_index=False).mean(numeric_only=True)
# Residualize study fixed effects on donor_agg
study_dummies = sm.add_constant(pd.get_dummies(donor_agg["study"].astype(str), drop_first=True, dtype=float))
proj = study_dummies.values @ np.linalg.pinv(study_dummies.values)
def resid_study(arr):
    return arr - proj @ arr

M_donor_res = resid_study(donor_agg[[f"m_{j}" for j in range(len(all_mod_names))]].values)

part_b = {"hallmark_50_cell_and_donor": {}, "lit_modules": {}, "rand10_L16_max_abs_r": {}, "top_genes_L16_2969": {}}

print("\n=== [PART B] Cell-level (n=35,649) & Study-Adjusted Donor-level (n=297) Hallmark & IPF Modules ===", flush=True)
for ch in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"] + [f"rand_L16_{c}" for c in rand_l16]:
    r_cell = corr_vec_mat(acts[ch], mod_scores)
    y_d_res = resid_study(donor_agg[ch].values)
    r_donor = corr_vec_mat(y_d_res, M_donor_res)

    if ch.startswith("rand_L16_"):
        part_b["rand10_L16_max_abs_r"][ch] = {
            "max_abs_r_cell_hallmark50": float(np.max(np.abs(r_cell[:50]))),
            "max_abs_r_donor_hallmark50": float(np.max(np.abs(r_donor[:50]))),
        }
        continue

    h_rows = []
    for j, pn in enumerate(p_names):
        h_rows.append({"pathway": pn, "r_cell": float(r_cell[j]), "r_donor_study_adj": float(r_donor[j])})
    h_rows.sort(key=lambda r: abs(r["r_cell"]), reverse=True)
    part_b["hallmark_50_cell_and_donor"][ch] = h_rows

    l_rows = []
    for j, ln in enumerate(l_names):
        idx = 50 + j
        l_rows.append({"module": ln, "r_cell": float(r_cell[idx]), "r_donor_study_adj": float(r_donor[idx])})
    part_b["lit_modules"][ch] = l_rows

    print(f"\n  [{ch}] Top 8 MSigDB Hallmarks (cell r | donor +study r):", flush=True)
    for r in h_rows[:8]:
        print(f"    {r['pathway']:42s} r_cell={r['r_cell']:+.3f}  r_donor(+study)={r['r_donor_study_adj']:+.3f}", flush=True)
    print(f"  [{ch}] 4 Literature IPF/Housekeeping Modules:", flush=True)
    for r in l_rows:
        print(f"    {r['module']:42s} r_cell={r['r_cell']:+.3f}  r_donor(+study)={r['r_donor_study_adj']:+.3f}", flush=True)

rand_cell_max = [v["max_abs_r_cell_hallmark50"] for v in part_b["rand10_L16_max_abs_r"].values()]
rand_donor_max = [v["max_abs_r_donor_hallmark50"] for v in part_b["rand10_L16_max_abs_r"].values()]
print(f"\n  [rand10_L16_ctrl] max|r_cell| mean={np.mean(rand_cell_max):.3f} (range {np.min(rand_cell_max):.3f}-{np.max(rand_cell_max):.3f})", flush=True)
print(f"  [rand10_L16_ctrl] max|r_donor| mean={np.mean(rand_donor_max):.3f} (range {np.min(rand_donor_max):.3f}-{np.max(rand_donor_max):.3f})", flush=True)

# 6. Top 15 positively and negatively correlated individual genes for L16 #2969 (across all 20,271 genes!)
# Use sparse matrix multiplication: cov(y, X) = (y_c @ X) / n
y2969 = acts["L16_2969"].astype(np.float64)
y2969_c = y2969 - y2969.mean()
y_norm = np.linalg.norm(y2969_c)
# gene means & stds from sparse X_rank
gene_sum = np.asarray(X_rank.sum(axis=0)).ravel().astype(np.float64)
gene_sq = np.asarray(X_rank.power(2).sum(axis=0)).ravel().astype(np.float64)
gene_nnz = np.diff(X_rank.tocsc().indptr)
gene_mean = gene_sum / n_cells
gene_var = np.maximum(gene_sq / n_cells - gene_mean ** 2, 0.0)
gene_std = np.sqrt(gene_var * n_cells)
# cov_num = y2969_c @ X_rank (since y2969_c sums to 0, centering X_rank drops out!)
cov_num = np.asarray(y2969_c @ X_rank).ravel()
r_genes = np.zeros(n_vocab, dtype=np.float64)
valid_g = (gene_nnz >= 100) & (gene_std > 1e-8)
r_genes[valid_g] = cov_num[valid_g] / (y_norm * gene_std[valid_g])

gene_list = [(tok2sym[tid], float(r_genes[tid]), int(gene_nnz[tid])) for tid in np.where(valid_g)[0] if tid in tok2sym]
gene_list.sort(key=lambda x: x[1], reverse=True)
part_b["top_genes_L16_2969"] = {
    "top15_pos": [{"gene": g, "r_cell": r, "n_expr_cells": n} for g, r, n in gene_list[:15]],
    "top15_neg": [{"gene": g, "r_cell": r, "n_expr_cells": n} for g, r, n in gene_list[-15:][::-1]],
}
print("\n=== Top 15 Positively & Negatively Correlated Individual Genes with L16 #2969 (n=35,649) ===", flush=True)
print("  POS:", ", ".join(f"{g}({r:+.3f})" for g, r, _ in gene_list[:15]), flush=True)
print("  NEG:", ", ".join(f"{g}({r:+.3f})" for g, r, _ in gene_list[-15:][::-1]), flush=True)

out = {"part_a": part_a, "part_b": part_b, "elapsed_sec": time.time() - t0}
out_path = OUT_DIR / "hlca_l16_2969_biology_summary.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\n[COMPLETE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
