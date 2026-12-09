import json
import os
import pickle
import time
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
import torch
from transformers import BertForMaskedLM

t_start = time.time()
OUT_DIR = "/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2"
LOCAL_OUT = "/cloud/cloud-ssd1/paper2_cross_model_validation/results_hlca_h1_h2"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOCAL_OUT, exist_ok=True)

SEED = 20261205
rng = np.random.default_rng(SEED)

print("[H1] Loading Geneformer-V2-316M dictionaries...", flush=True)
GF_DIR = "/cloud/cloud-ssd1/geneformer/weights"
tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
med_dict = pickle.load(open(f"{GF_DIR}/gene_median_dictionary_gc104M.pkl", "rb"))
CLS_ID = tok_dict["<cls>"]
EOS_ID = tok_dict["<eos>"]
PAD_ID = tok_dict["<pad>"]
id2ens = {v: k for k, v in tok_dict.items()}

print("[H1] Loading HLCA Full obs/var in backed mode...", flush=True)
adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
obs = adata.obs.copy()
raw_var = adata.raw.var.copy()

# Map Ensembl IDs in raw_var to Geneformer tokens & medians
ens_list = list(raw_var.index)
sym_col = "feature_name" if "feature_name" in raw_var.columns else "original_gene_symbols"
sym_list = list(raw_var[sym_col].astype(str))
ens2sym = dict(zip(ens_list, sym_list))

keep_col_idx = []
keep_tok_ids = []
keep_medians = []
keep_syms = []
for j, ens in enumerate(ens_list):
    if ens in tok_dict and ens in med_dict and med_dict[ens] > 0:
        keep_col_idx.append(j)
        keep_tok_ids.append(tok_dict[ens])
        keep_medians.append(float(med_dict[ens]))
        keep_syms.append(sym_list[j])

keep_col_idx = np.array(keep_col_idx, dtype=np.int64)
keep_tok_ids = np.array(keep_tok_ids, dtype=np.int32)
keep_medians = np.array(keep_medians, dtype=np.float32)
print(f"[H1] Matched {len(keep_col_idx)} genes to Geneformer-V2-316M vocab + medians.", flush=True)

# Identify biological marker token IDs
IFN_GENES = {"ISG15", "IFI6", "IFI44L", "IFIT1", "IFIT3", "MX1", "OAS1", "RSAD2", "SIGLEC1", "LY6E", "IFI27", "IFITM3"}
FIB_GENES = {"FN1", "COL1A1", "COL1A2", "COL3A1", "SPP1", "POSTN", "MMP7", "TGFBI", "ACTA2", "TIMP1", "CTHRC1"}
B2M_TOKS = {tok for tok, sym in zip(keep_tok_ids, keep_syms) if sym == "B2M"}
IFN_TOKS = {tok for tok, sym in zip(keep_tok_ids, keep_syms) if sym in IFN_GENES}
FIB_TOKS = {tok for tok, sym in zip(keep_tok_ids, keep_syms) if sym in FIB_GENES}
RIBO_TOKS = {tok for tok, sym in zip(keep_tok_ids, keep_syms) if sym.startswith("RPL") or sym.startswith("RPS")}
MITO_TOKS = {tok for tok, sym in zip(keep_tok_ids, keep_syms) if sym.startswith("MT-")}
print(f"[H1] Marker sets: B2M={len(B2M_TOKS)}, IFN={len(IFN_TOKS)}, FIB={len(FIB_TOKS)}, RIBO={len(RIBO_TOKS)}, MITO={len(MITO_TOKS)}", flush=True)

# Filter to single cells (exclude nuclei) with valid ann_level_1
valid_mask = (obs["suspension_type"].astype(str) == "cell") & (obs["ann_level_1"].astype(str) != "Unknown")
valid_idx = np.where(valid_mask.values)[0]
obs_valid = obs.iloc[valid_idx].copy()
obs_valid["orig_idx"] = valid_idx
print(f"[H1] Valid single cells (non-nuclei, annotated): {len(obs_valid)} across {obs_valid['donor_id'].nunique()} donors", flush=True)

# Stratified donor sampling: up to 80 cells per donor -> ~30k cells covering all ~430+ valid donors
sampled_rows = []
for donor, grp in obs_valid.groupby("donor_id", observed=True):
    n_take = min(len(grp), 80)
    if len(grp) <= n_take:
        take = grp
    else:
        take = grp.sample(n=n_take, random_state=int(rng.integers(0, 2**31 - 1)))
    sampled_rows.append(take)
eval_df = pd.concat(sampled_rows, axis=0).reset_index(drop=True)
# Deterministic shuffle
eval_df = eval_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
eval_orig_idx = eval_df["orig_idx"].values
print(f"[H1] HLCA_Eval panel: {len(eval_df)} cells, {eval_df['donor_id'].nunique()} unique donors.", flush=True)
print("[H1] Disease donor counts in Eval:", eval_df.groupby("donor_id", observed=True)["disease"].first().astype(str).value_counts().head(10).to_dict(), flush=True)

# Read raw counts in sorted index order for fast HDF5 I/O
order = np.argsort(eval_orig_idx)
inv_order = np.argsort(order)
sorted_idx = eval_orig_idx[order]

print("[H1] Extracting raw counts from HDF5 in chunks...", flush=True)
MAX_LEN = 2048
chunk_sz = 4000
all_tokens = [None] * len(eval_df)
all_lens = np.zeros(len(eval_df), dtype=np.int32)
b2m_rank = np.ones(len(eval_df), dtype=np.float32)
ribo_top50 = np.zeros(len(eval_df), dtype=np.float32)
mito_top50 = np.zeros(len(eval_df), dtype=np.float32)
ifn_count = np.zeros(len(eval_df), dtype=np.float32)
fib_count = np.zeros(len(eval_df), dtype=np.float32)
gene_top200_freq = np.zeros(len(tok_dict), dtype=np.int64)

raw_X = adata.raw.X
for start in range(0, len(sorted_idx), chunk_sz):
    end = min(start + chunk_sz, len(sorted_idx))
    idx_slice = sorted_idx[start:end]
    mat = raw_X[idx_slice]
    if not sp.issparse(mat):
        mat = sp.csr_matrix(mat)
    else:
        mat = mat.tocsr()
    # Filter columns to matched Geneformer genes
    mat_sub = mat[:, keep_col_idx].tocsr()
    indptr, indices, data = mat_sub.indptr, mat_sub.indices, mat_sub.data
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    for local_i in range(end - start):
        orig_pos = order[start + local_i]
        p0, p1 = indptr[local_i], indptr[local_i + 1]
        if p1 == p0 or row_sums[local_i] <= 0:
            seq = np.array([CLS_ID, EOS_ID], dtype=np.int32)
            all_tokens[orig_pos] = seq
            all_lens[orig_pos] = 2
            continue
        cols = indices[p0:p1]
        cnts = data[p0:p1].astype(np.float32)
        # Geneformer Rank-Value Encoding: normalize to 10,000 / median
        norm = (cnts / float(row_sums[local_i]) * 10000.0) / keep_medians[cols]
        rank_ord = np.argsort(-norm, kind="mergesort")
        ranked_toks = keep_tok_ids[cols[rank_ord]]
        if len(ranked_toks) > MAX_LEN - 2:
            ranked_toks = ranked_toks[: MAX_LEN - 2]
        seq = np.empty(len(ranked_toks) + 2, dtype=np.int32)
        seq[0] = CLS_ID
        seq[1:-1] = ranked_toks
        seq[-1] = EOS_ID
        all_tokens[orig_pos] = seq
        all_lens[orig_pos] = len(seq)

        # Compute per-cell biological covariates from ranked genes
        n_g = len(ranked_toks)
        top50 = ranked_toks[:50]
        top200 = ranked_toks[:200]
        gene_top200_freq[top200] += 1
        ribo_top50[orig_pos] = sum(1 for t in top50 if t in RIBO_TOKS) / max(len(top50), 1)
        mito_top50[orig_pos] = sum(1 for t in top50 if t in MITO_TOKS) / max(len(top50), 1)
        ifn_count[orig_pos] = sum(1 for t in top200 if t in IFN_TOKS)
        fib_count[orig_pos] = sum(1 for t in top200 if t in FIB_TOKS)
        for r_i, t in enumerate(ranked_toks):
            if t in B2M_TOKS:
                b2m_rank[orig_pos] = r_i / max(n_g, 1)
                break
    if (start // chunk_sz) % 3 == 0:
        print(f"  tokenized {end}/{len(sorted_idx)} ({time.time()-t_start:.1f}s)", flush=True)

eval_df["seq_len"] = all_lens
eval_df["b2m_rank"] = b2m_rank
eval_df["ribo_top50"] = ribo_top50
eval_df["mito_top50"] = mito_top50
eval_df["ifn_count"] = ifn_count
eval_df["fib_count"] = fib_count

# Save tokenized eval panel for reuse in H3
eval_df.to_parquet(f"{OUT_DIR}/hlca_eval_30k_meta.parquet", index=False)
with open(f"{OUT_DIR}/hlca_eval_30k_tokens.pkl", "wb") as f:
    pickle.dump(all_tokens, f)
print(f"[H1] Tokenization complete in {time.time()-t_start:.1f}s. Median seq_len={np.median(all_lens):.0f}", flush=True)

# ===================== H2: Geneformer-V2-316M on HLCA =====================
device = torch.device("cuda")
print("[H2] Loading Geneformer-V2-316M in BF16 on RTX 5090...", flush=True)
model = BertForMaskedLM.from_pretrained(GF_DIR, torch_dtype=torch.bfloat16).to(device).eval()

def make_batch(seqs):
    maxlen = max(len(s) for s in seqs)
    ids = np.full((len(seqs), maxlen), PAD_ID, dtype=np.int64)
    mask = np.zeros((len(seqs), maxlen), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
        mask[i, : len(s)] = 1
    return torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)

# ---- H2.1: 18-layer FC2 scan on 1,024 diverse HLCA lung cells ----
print("[H2.1] Scanning all 18 layers FC2 input activations on 1,024 HLCA lung cells...", flush=True)
scan_n = 1024
layer_cls_acts = {l: [] for l in range(18)}
layer_noncls_abs = {l: [] for l in range(18)}
hooks = []
def make_scan_hook(l_idx):
    def hook(mod, inp, out):
        x = inp[0].detach().float()  # (B, L, 4608)
        layer_cls_acts[l_idx].append(x[:, 0, :].cpu().numpy())
        if l_idx == 16:  # L17 (0-indexed 16)
            # Check #1785 on non-CLS tokens
            layer_noncls_abs[l_idx].append(x[:, 1:, 1785].abs().mean().item())
    return hook

for l in range(18):
    hooks.append(model.bert.encoder.layer[l].output.dense.register_forward_hook(make_scan_hook(l)))

with torch.no_grad():
    for i in range(0, scan_n, 32):
        ids, mask = make_batch(all_tokens[i : i + 32])
        _ = model(input_ids=ids, attention_mask=mask)
for h in hooks:
    h.remove()

layer_scan = []
for l in range(18):
    arr = np.concatenate(layer_cls_acts[l], axis=0)  # (1024, 4608)
    abs_mean = np.abs(arr).mean(axis=0)
    top2_idx = np.argsort(-abs_mean)[:2]
    t1, t2 = int(top2_idx[0]), int(top2_idx[1])
    mu1 = float(arr[:, t1].mean())
    sd1 = float(arr[:, t1].std())
    cv1 = sd1 / max(abs(mu1), 1e-8)
    layer_scan.append({
        "layer": l + 1,
        "top1_ch": t1,
        "top1_abs": float(abs_mean[t1]),
        "top1_cv": float(cv1),
        "top1_over_mean": float(abs_mean[t1] / max(abs_mean.mean(), 1e-8)),
        "top1_over_top2": float(abs_mean[t1] / max(abs_mean[t2], 1e-8)),
        "frac_zero": float((arr == 0).mean()),
    })

l17_arr = np.concatenate(layer_cls_acts[16], axis=0)
mu_1785 = float(l17_arr[:, 1785].mean())
sd_1785 = float(l17_arr[:, 1785].std())
cv_1785 = sd_1785 / max(abs(mu_1785), 1e-8)
noncls_1785 = float(np.mean(layer_noncls_abs[16]))
cls_selectivity_1785 = abs(mu_1785) / max(noncls_1785, 1e-8)
print(f"[H2.1] HLCA L17 #1785: mean={mu_1785:.3f}, std={sd_1785:.3f}, CV={cv_1785:.4f}, CLS_selectivity={cls_selectivity_1785:.1f}x", flush=True)
print(f"[H2.1] HLCA L18 peak: {layer_scan[17]}", flush=True)

# ---- H2.2: End-to-end gene causal clamping on 256 HLCA lung cells ----
print("[H2.2] Running end-to-end L17 #1785 clamping (2x vs 0x) on 256 HLCA lung cells...", flush=True)
clamp_n = 256
diff_cls_logits = np.zeros(len(tok_dict), dtype=np.float64)
clamp_val = [0.0]

def clamp_hook(mod, inp):
    x = inp[0].clone()
    x[:, 0, 1785] = clamp_val[0]
    return (x,)

h_clamp = model.bert.encoder.layer[16].output.dense.register_forward_pre_hook(clamp_hook)
with torch.no_grad():
    for i in range(0, clamp_n, 16):
        ids, mask = make_batch(all_tokens[i : i + 16])
        clamp_val[0] = 2.0 * mu_1785
        out2 = model(input_ids=ids, attention_mask=mask).logits[:, 0, :].float()
        clamp_val[0] = 0.0
        out0 = model(input_ids=ids, attention_mask=mask).logits[:, 0, :].float()
        diff_cls_logits += (out2 - out0).sum(dim=0).cpu().numpy()
h_clamp.remove()
diff_cls_logits /= clamp_n

# Correlate with HLCA lung Top-200 gene frequency across all valid genes
valid_gene_ids = np.array(sorted(set(keep_tok_ids)))
rho_freq, p_freq = stats.spearmanr(diff_cls_logits[valid_gene_ids], gene_top200_freq[valid_gene_ids])
ribo_ids = np.array(sorted(RIBO_TOKS))
mito_ids = np.array(sorted(MITO_TOKS))
all_ranks = stats.rankdata(diff_cls_logits[valid_gene_ids]) / len(valid_gene_ids)
id2rank = dict(zip(valid_gene_ids, all_ranks))
ribo_pct = float(np.mean([id2rank[g] for g in ribo_ids if g in id2rank]))
mito_pct = float(np.mean([id2rank[g] for g in mito_ids if g in id2rank]))

# Top suppressed & boosted genes
ord_sup = valid_gene_ids[np.argsort(diff_cls_logits[valid_gene_ids])[:20]]
ord_bst = valid_gene_ids[np.argsort(-diff_cls_logits[valid_gene_ids])[:15]]
top_sup = [(ens2sym.get(id2ens.get(int(g), ""), str(g)), round(float(diff_cls_logits[g]), 2)) for g in ord_sup]
top_bst = [(ens2sym.get(id2ens.get(int(g), ""), str(g)), round(float(diff_cls_logits[g]), 2)) for g in ord_bst]
print(f"[H2.2] HLCA Genome-wide clamp vs lung freq: rho={rho_freq:.4f}, p={p_freq:.2e} | ribo_pct={ribo_pct*100:.2f}%, mito_pct={mito_pct*100:.2f}%", flush=True)
print(f"[H2.2] Top suppressed: {top_sup[:12]}", flush=True)

# ---- H2.3: Full ~30k HLCA extraction of L16 & L17 CLS activations + Donor-level Deconfounding ----
print(f"[H2.3] Extracting L15 #1319, full L16 (4608) & full L17 (4608) CLS acts on all {len(eval_df)} HLCA cells...", flush=True)
donors_cat = eval_df["donor_id"].astype("category")
donor_codes = donors_cat.cat.codes.values
donor_names = list(donors_cat.cat.categories)
n_donors = len(donor_names)
donor_counts = np.bincount(donor_codes, minlength=n_donors).astype(np.float64)

donor_l16_sum = np.zeros((n_donors, 4608), dtype=np.float64)
donor_l17_sum = np.zeros((n_donors, 4608), dtype=np.float64)
cell_1319 = np.zeros(len(eval_df), dtype=np.float32)
cell_4222 = np.zeros(len(eval_df), dtype=np.float32)
cell_1785 = np.zeros(len(eval_df), dtype=np.float32)
cell_3841 = np.zeros(len(eval_df), dtype=np.float32)
cell_435 = np.zeros(len(eval_df), dtype=np.float32)

buf = {}
def h_l15(mod, inp, out):
    buf["l15_1319"] = inp[0][:, 0, 1319].detach().float().cpu().numpy()
def h_l16(mod, inp, out):
    buf["l16"] = inp[0][:, 0, :].detach().float().cpu().numpy()
def h_l17(mod, inp, out):
    buf["l17"] = inp[0][:, 0, :].detach().float().cpu().numpy()

hs = [
    model.bert.encoder.layer[14].output.dense.register_forward_hook(h_l15),
    model.bert.encoder.layer[15].output.dense.register_forward_hook(h_l16),
    model.bert.encoder.layer[16].output.dense.register_forward_hook(h_l17),
]

bs = 64
with torch.no_grad():
    for i in range(0, len(eval_df), bs):
        j = min(i + bs, len(eval_df))
        ids, mask = make_batch(all_tokens[i:j])
        _ = model(input_ids=ids, attention_mask=mask)
        dc = donor_codes[i:j]
        l16_b = buf["l16"]
        l17_b = buf["l17"]
        cell_1319[i:j] = buf["l15_1319"]
        cell_4222[i:j] = l16_b[:, 4222]
        cell_1785[i:j] = l17_b[:, 1785]
        cell_3841[i:j] = l16_b[:, 3841]
        cell_435[i:j] = l17_b[:, 435]
        np.add.at(donor_l16_sum, dc, l16_b)
        np.add.at(donor_l17_sum, dc, l17_b)
        if (i // bs) % 100 == 0:
            print(f"  extracted {j}/{len(eval_df)} ({time.time()-t_start:.1f}s)", flush=True)
for h in hs:
    h.remove()

donor_l16_mean = donor_l16_sum / donor_counts[:, None]
donor_l17_mean = donor_l17_sum / donor_counts[:, None]

# Build donor-level metadata table
eval_df["act_L15_1319"] = cell_1319
eval_df["act_L16_4222"] = cell_4222
eval_df["act_L17_1785"] = cell_1785
eval_df["act_L16_3841"] = cell_3841
eval_df["act_L17_435"] = cell_435

for lin in ["Immune", "Epithelial", "Stroma", "Endothelial"]:
    eval_df[f"is_{lin}"] = (eval_df["ann_level_1"].astype(str) == lin).astype(np.float32)
eval_df["is_Macro"] = (eval_df["ann_level_3"].astype(str) == "Macrophages").astype(np.float32)

donor_df = eval_df.groupby("donor_id", observed=True).agg(
    n_cells=("seq_len", "size"),
    disease=("disease", "first"),
    study=("study", "first"),
    assay=("assay", "first"),
    sex=("sex", "first"),
    age=("age_or_mean_of_age_range", "first"),
    smoking=("smoking_status", "first"),
    seq_len=("seq_len", "mean"),
    b2m_rank=("b2m_rank", "mean"),
    ribo_top50=("ribo_top50", "mean"),
    mito_top50=("mito_top50", "mean"),
    ifn_count=("ifn_count", "mean"),
    fib_count=("fib_count", "mean"),
    frac_Immune=("is_Immune", "mean"),
    frac_Epithelial=("is_Epithelial", "mean"),
    frac_Stroma=("is_Stroma", "mean"),
    frac_Macro=("is_Macro", "mean"),
    act_L15_1319=("act_L15_1319", "mean"),
    act_L16_4222=("act_L16_4222", "mean"),
    act_L17_1785=("act_L17_1785", "mean"),
    act_L16_3841=("act_L16_3841", "mean"),
    act_L17_435=("act_L17_435", "mean"),
).reindex(donor_names).reset_index()

def run_ols_deconfound(sub_df, y_vec, disease_name, include_study=True):
    df = sub_df.copy().reset_index(drop=True)
    y = np.asarray(y_vec, dtype=np.float64)
    y_std = (y - y.mean()) / max(y.std(), 1e-12)
    is_dis = (df["disease"].astype(str) == disease_name).astype(np.float64).values
    num_cols = ["seq_len", "b2m_rank", "ribo_top50", "mito_top50", "ifn_count", "fib_count", "frac_Immune", "frac_Epithelial", "frac_Stroma", "frac_Macro"]
    X_parts = [np.ones((len(df), 1)), ((is_dis - is_dis.mean()) / max(is_dis.std(), 1e-12))[:, None]]
    col_names = ["intercept", "is_disease"]
    for c in num_cols:
        v = df[c].astype(np.float64).values
        X_parts.append(((v - v.mean()) / max(v.std(), 1e-12))[:, None])
        col_names.append(c)
    # Add assay dummies (drop_first)
    a_dum = pd.get_dummies(df["assay"].astype(str), prefix="assay", drop_first=True, dtype=float)
    if a_dum.shape[1] > 0:
        X_parts.append(a_dum.values)
        col_names.extend(list(a_dum.columns))
    if include_study:
        # Include study dummies for studies with >= 3 donors in subset
        st_counts = df["study"].astype(str).value_counts()
        keep_st = set(st_counts[st_counts >= 3].index)
        st_clean = df["study"].astype(str).where(df["study"].astype(str).isin(keep_st), "OTHER_STUDY")
        s_dum = pd.get_dummies(st_clean, prefix="study", drop_first=True, dtype=float)
        if s_dum.shape[1] > 0:
            X_parts.append(s_dum.values)
            col_names.extend(list(s_dum.columns))
    X = np.hstack(X_parts)
    # Use pinv for numerical stability with collinearity
    beta, _, rank, _ = np.linalg.lstsq(X, y_std, rcond=None)
    yhat = X @ beta
    resid = y_std - yhat
    dof = max(len(df) - rank, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tvals = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=dof)
    r2 = float(1.0 - np.sum(resid ** 2) / max(np.sum((y_std - y_std.mean()) ** 2), 1e-12))
    out = {"n": int(len(df)), "r2": r2, "dof": int(dof), "rank": int(rank), "coefs": {}}
    for cname, b, p in zip(col_names, beta, pvals):
        if not cname.startswith("study_") and not cname.startswith("assay_") and cname != "intercept":
            out["coefs"][cname] = {"beta": round(float(b), 4), "p": float(p)}
    return out

results_dis = {}
for dis_name in ["COVID-19", "pulmonary fibrosis"]:
    sub_mask = donor_df["disease"].astype(str).isin(["normal", dis_name]).values
    sub_df = donor_df[sub_mask].copy().reset_index(drop=True)
    is_dis = (sub_df["disease"].astype(str) == dis_name).values
    n_norm, n_dis = int((~is_dis).sum()), int(is_dis.sum())
    print(f"\n[H2.3] === {dis_name} (n={n_dis}) vs normal (n={n_norm}) ===", flush=True)

    # Check #1785 univariate & deconfounded (with & without study)
    y1785 = sub_df["act_L17_1785"].values
    u_stat, p_u = stats.mannwhitneyu(y1785[is_dis], y1785[~is_dis], alternative="two-sided")
    rho_b2m, p_b2m = stats.spearmanr(y1785, sub_df["b2m_rank"].values)
    rho_ifn, p_ifn = stats.spearmanr(y1785, sub_df["ifn_count"].values)
    rho_fib, p_fib = stats.spearmanr(y1785, sub_df["fib_count"].values)
    rho_seq, p_seq = stats.spearmanr(y1785, sub_df["seq_len"].values)
    ols_nostudy = run_ols_deconfound(sub_df, y1785, dis_name, include_study=False)
    ols_study = run_ols_deconfound(sub_df, y1785, dis_name, include_study=True)
    print(f"  L17 #1785: univ p={p_u:.3e} | rho(B2M)={rho_b2m:.3f}, rho(IFN)={rho_ifn:.3f}, rho(FIB)={rho_fib:.3f}, rho(seq)={rho_seq:.3f}", flush=True)
    print(f"  L17 #1785 OLS(no_study): R2={ols_nostudy['r2']:.3f}, dis_beta={ols_nostudy['coefs']['is_disease']}", flush=True)
    print(f"  L17 #1785 OLS(+study):   R2={ols_study['r2']:.3f}, dis_beta={ols_study['coefs']['is_disease']}", flush=True)

    # Scan all 4,608 neurons in L16 and L17 for independent disease neurons (controlling no_study covariates + assay)
    # Vectorized OLS across all 4608 neurons!
    X_parts = [np.ones((len(sub_df), 1))]
    is_dis_f = is_dis.astype(np.float64)
    X_parts.append(((is_dis_f - is_dis_f.mean()) / max(is_dis_f.std(), 1e-12))[:, None])
    for c in ["seq_len", "b2m_rank", "ribo_top50", "mito_top50", "ifn_count", "fib_count", "frac_Immune", "frac_Epithelial", "frac_Stroma", "frac_Macro"]:
        v = sub_df[c].astype(np.float64).values
        X_parts.append(((v - v.mean()) / max(v.std(), 1e-12))[:, None])
    a_dum = pd.get_dummies(sub_df["assay"].astype(str), prefix="assay", drop_first=True, dtype=float)
    if a_dum.shape[1] > 0:
        X_parts.append(a_dum.values)
    X = np.hstack(X_parts)
    pinv_X = np.linalg.pinv(X)
    XtX_inv_diag1 = float(np.linalg.pinv(X.T @ X)[1, 1])
    dof = len(sub_df) - np.linalg.matrix_rank(X)

    top_hits = {}
    for lname, mat_all in [("L16", donor_l16_mean[sub_mask]), ("L17", donor_l17_mean[sub_mask])]:
        mu = mat_all.mean(axis=0, keepdims=True)
        sd = mat_all.std(axis=0, keepdims=True)
        active = (sd.ravel() > 1e-6)
        Y = np.zeros_like(mat_all)
        Y[:, active] = (mat_all[:, active] - mu[:, active]) / sd[:, active]
        B = pinv_X @ Y  # (p, 4608)
        resid = Y - X @ B
        s2 = np.sum(resid ** 2, axis=0) / max(dof, 1)
        se1 = np.sqrt(np.maximum(s2 * XtX_inv_diag1, 1e-18))
        t1 = B[1] / se1
        p1 = 2.0 * stats.t.sf(np.abs(t1), df=max(dof, 1))
        p1[~active] = 1.0
        # BH-FDR
        order_p = np.argsort(p1)
        fdr = np.empty_like(p1)
        n_m = len(p1)
        fdr[order_p] = np.minimum.accumulate((p1[order_p] * n_m / np.arange(1, n_m + 1))[::-1])[::-1]
        fdr = np.clip(fdr, 0.0, 1.0)
        n_fdr05 = int((fdr < 0.05).sum())
        best_idx = order_p[:5]
        hits = []
        for ch in best_idx:
            y_ch = mat_all[:, ch]
            _, pu_ch = stats.mannwhitneyu(y_ch[is_dis], y_ch[~is_dis], alternative="two-sided")
            # Also check with study dummies
            ols_st = run_ols_deconfound(sub_df, y_ch, dis_name, include_study=True)
            hits.append({
                "ch": int(ch),
                "univ_p": float(pu_ch),
                "deconf_beta": round(float(B[1, ch]), 4),
                "deconf_p": float(p1[ch]),
                "deconf_fdr": float(fdr[ch]),
                "with_study_beta": ols_st["coefs"]["is_disease"]["beta"],
                "with_study_p": ols_st["coefs"]["is_disease"]["p"],
                "rho_ifn": round(float(stats.spearmanr(y_ch, sub_df["ifn_count"].values)[0]), 3),
                "rho_fib": round(float(stats.spearmanr(y_ch, sub_df["fib_count"].values)[0]), 3),
                "rho_b2m": round(float(stats.spearmanr(y_ch, sub_df["b2m_rank"].values)[0]), 3),
            })
        top_hits[lname] = {"n_fdr05_indep": n_fdr05, "top5": hits}
        print(f"  {lname} independent {dis_name} neurons (FDR<0.05): {n_fdr05} | best={hits[0]}", flush=True)

    results_dis[dis_name] = {
        "n_normal": n_norm,
        "n_disease": n_dis,
        "L17_1785": {
            "univ_p": float(p_u),
            "rho_b2m": round(float(rho_b2m), 4),
            "rho_ifn": round(float(rho_ifn), 4),
            "rho_fib": round(float(rho_fib), 4),
            "rho_seq": round(float(rho_seq), 4),
            "ols_no_study": ols_nostudy,
            "ols_with_study": ols_study,
        },
        "layer_scan_indep": top_hits,
    }

# Save everything
final_summary = {
    "eval_n_cells": int(len(eval_df)),
    "eval_n_donors": int(n_donors),
    "h2_1_layer_scan": layer_scan,
    "h2_1_L17_1785": {
        "mean": mu_1785,
        "std": sd_1785,
        "cv": cv_1785,
        "cls_selectivity": cls_selectivity_1785,
    },
    "h2_2_causal_clamp": {
        "rho_lung_freq": float(rho_freq),
        "p_lung_freq": float(p_freq),
        "ribo_percentile": ribo_pct,
        "mito_percentile": mito_pct,
        "top20_suppressed": top_sup,
        "top15_boosted": top_bst,
    },
    "h2_3_disease_deconfounding": results_dis,
    "elapsed_sec": round(time.time() - t_start, 1),
}

for p in [f"{OUT_DIR}/h1_h2_summary.json", f"{LOCAL_OUT}/h1_h2_summary.json"]:
    with open(p, "w") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)
donor_df.to_csv(f"{LOCAL_OUT}/hlca_donor_summary.csv", index=False)
print(f"[H1+H2 ALL DONE] Elapsed {time.time()-t_start:.1f}s -> {LOCAL_OUT}/h1_h2_summary.json", flush=True)
