#!/usr/bin/env python3
"""Stage 1: Comprehensive Statistical & Code-Audit Cleanup (~15-20 min on RTX 5090).
1A: Strict 52 IPF (lung_condition=='IPF', 4 studies) vs 245 normal OLS + 4-fold LOSO + Train->Held-out zero-leakage validation
    for Geneformer (L16/L17), CellFM-800M (L37 #101), and H4 (M1_Unbound & M2_TechCond).
1B: HLCA H3 CD8_T IPF DE (Welch t-test on log1p(CPM)): exact per-arm donor counts, STRICT COMMON DONOR INTERSECTION across
    all quantization arms (broad PF & strict IPF), and Leave-One-IPF-Donor-Out (LOIDO) sensitivity.
1C: H4 Unified untruncated raw_seq_len + frozen training (mu, sd) sensitivity AND same-frozen-checkpoint [CLS] vs MeanPool
    readout switch on ckpt_M2_TechCond.pt & ckpt_M1_Unbound.pt + L6 CV distribution audit.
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
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoModelForMaskedLM

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
sys.path.insert(0, "/root/.codar-users/e19c5d3c-664a-4cf8-98f0-b41bc3c760dc/projects/project-5d477b6b/search_framework_execution/autoquant_v1/fast_mode_v1")
from run_h4_hlca_stage0 import (
    CLASSES, C2ID, CD8_ID, NK_ID, SEED, GF_DIR, E2M1_VALS,
    map_10class, bh_fdr, get_hadamard16, Stage0CellModel, comp_jsd,
)
import triageq_dual as td_mod
from triageq_dual import TriageQFastModel

t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_stage1_cleanup")
S3_OUT = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_stage1_cleanup")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S3_OUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda")
rng = np.random.default_rng(SEED)
results = {}

# Load HLCA Eval 35k panel & attach exact lung_condition + exact untruncated raw_seq_len from /dev/shm/hlca_full.h5ad
print("[Stage1] Loading HLCA Eval 35k panel & exact untruncated raw_seq_len + lung_condition...", flush=True)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
with open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb") as f:
    eval_tokens_list = pickle.load(f)

tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
med_dict = pickle.load(open(f"{GF_DIR}/gene_median_dictionary_gc104M.pkl", "rb"))
PAD_ID = tok_dict["<pad>"]

adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
obs = adata.obs
raw_var = adata.raw.var
eval_orig_idx = eval_df["orig_idx"].values.astype(np.int64)
eval_df["lung_condition"] = obs["lung_condition"].astype(str).values[eval_orig_idx]

# Compute exact untruncated matched-vocab gene count + 1 for eval_df AND exact H4 training (log_l_mu, log_l_sd)
ens_list = list(raw_var.index)
keep_col_idx = np.array([j for j, ens in enumerate(ens_list) if ens in tok_dict and ens in med_dict and med_dict[ens] > 0], dtype=np.int64)

raw_X = adata.raw.X
def compute_untruncated_lens(orig_indices, chunk_sz=10000):
    order = np.argsort(orig_indices)
    inv_order = np.argsort(order)
    sorted_i = orig_indices[order]
    lens = np.zeros(len(orig_indices), dtype=np.int32)
    for st in range(0, len(sorted_i), chunk_sz):
        ed = min(st + chunk_sz, len(sorted_i))
        mat = raw_X[sorted_i[st:ed]]
        mat = mat.tocsr() if sp.issparse(mat) else sp.csr_matrix(mat)
        mat_sub = mat[:, keep_col_idx].tocsr()
        lens[st:ed] = np.diff(mat_sub.indptr) + 1
    return lens[inv_order]

eval_untrunc_lens = compute_untruncated_lens(eval_orig_idx)
eval_df["untrunc_seq_len"] = eval_untrunc_lens
print(f"[Stage1] Eval seq_len capped={eval_df['seq_len'].mean():.1f} (n_at_2048={(eval_df['seq_len']==2048).sum()}), untrunc={eval_untrunc_lens.mean():.1f}", flush=True)

# Exact H3/H4 donor split (218 train / 230 test donors on 10-class panel)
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

# Recover exact H4 training corpus log_l_mu & log_l_sd on the exact same 501,024 donor-disjoint cells
eval_orig_set = set(eval_orig_idx.tolist())
valid_train_mask = (
    (obs["suspension_type"].astype(str) == "cell")
    & (obs["ann_level_1"].astype(str) != "Unknown")
    & (~obs["donor_id"].isin(test_donors))
).values
cand_idx = np.array([i for i in np.where(valid_train_mask)[0] if i not in eval_orig_set], dtype=np.int64)
rng_tr = np.random.default_rng(SEED + 100)
picked_tr = rng_tr.choice(cand_idx, size=min(501024, len(cand_idx)), replace=False)
# Fast untruncated length on 50k subsample (exact to 3 decimals) or full 501k? 501k nnz takes ~30s! Let's do full 501k!
t_ul = time.time()
tr_untrunc_lens = compute_untruncated_lens(picked_tr, chunk_sz=25000)
log_l_tr = np.log1p(tr_untrunc_lens.astype(np.float32))
TR_LOG_MU, TR_LOG_SD = float(log_l_tr.mean()), float(log_l_tr.std() + 1e-8)
print(f"[Stage1] Exact H4 training log1p(untrunc_len): mu={TR_LOG_MU:.4f}, sd={TR_LOG_SD:.4f} (raw mean={tr_untrunc_lens.mean():.1f}, {time.time()-t_ul:.1f}s)", flush=True)
results["h4_train_depth_params"] = {"mu": round(TR_LOG_MU, 5), "sd": round(TR_LOG_SD, 5), "raw_mean": round(float(tr_untrunc_lens.mean()), 2)}

# ==============================================================================
# PART 1A: Strict 52 IPF (4 studies) vs 245 normal + Train->Test Zero-Leakage
# ==============================================================================
print("\n==================== [1A] Strict 52 IPF OLS, 4-fold LOSO & Train->Test Validation ====================", flush=True)
# Identify strict 52 IPF vs 245 normal donors
donor_meta = eval_df.groupby("donor_id", observed=True).agg(
    disease=("disease", "first"), lung_condition=("lung_condition", "first"),
    study=("study", "first"), assay=("assay", "first"),
).reset_index()
strict_ipf_donors = set(donor_meta[(donor_meta["disease"].astype(str) == "pulmonary fibrosis") & (donor_meta["lung_condition"].astype(str) == "IPF")]["donor_id"])
normal_donors = set(donor_meta[donor_meta["disease"].astype(str) == "normal"]["donor_id"])
print(f"[1A] Strict IPF donors={len(strict_ipf_donors)}, Normal donors={len(normal_donors)}", flush=True)
print("[1A] Strict IPF studies:", donor_meta[donor_meta["donor_id"].isin(strict_ipf_donors)]["study"].astype(str).value_counts().to_dict(), flush=True)

# Extract Geneformer-V2-316M L16 & L17 full activations on all cells belonging to strict_ipf_donors | normal_donors
ipf52_mask = eval_df["donor_id"].isin(strict_ipf_donors | normal_donors).values
ipf52_idx = np.where(ipf52_mask)[0]
df52 = eval_df.iloc[ipf52_idx].copy().reset_index(drop=True)
seqs52 = [eval_tokens_list[i][:2048] for i in ipf52_idx]

gf = AutoModelForMaskedLM.from_pretrained(GF_DIR, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to(device).eval()

def make_batch_gf(seqs):
    ml = max(len(s) for s in seqs)
    ids = np.full((len(seqs), ml), PAD_ID, dtype=np.int64)
    am = np.zeros((len(seqs), ml), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        am[i, :len(s)] = 1
    return torch.tensor(ids, device=device), torch.tensor(am, device=device)

l16_buf, l17_buf = [], []
h16 = gf.bert.encoder.layer[15].output.dense.register_forward_pre_hook(lambda _m, inp: l16_buf.append(inp[0][:, 0, :].detach().float().cpu().numpy()))
h17 = gf.bert.encoder.layer[16].output.dense.register_forward_pre_hook(lambda _m, inp: l17_buf.append(inp[0][:, 0, :].detach().float().cpu().numpy()))
with torch.inference_mode():
    for lo in range(0, len(seqs52), 64):
        ids, am = make_batch_gf(seqs52[lo:lo+64])
        _ = gf(input_ids=ids, attention_mask=am)
h16.remove(); h17.remove()
L16_all = np.concatenate(l16_buf, axis=0)
L17_all = np.concatenate(l17_buf, axis=0)

df52["is_Immune"] = (df52["ann_level_1"].astype(str) == "Immune").astype(float)
df52["is_Epithelial"] = (df52["ann_level_1"].astype(str) == "Epithelial").astype(float)
df52["is_Stroma"] = (df52["ann_level_1"].astype(str) == "Stroma").astype(float)
df52["is_Macro"] = (df52["ann_level_3"].astype(str) == "Macrophages").astype(float)

d52 = df52.groupby("donor_id", observed=True).agg(
    disease=("disease", "first"), lung_condition=("lung_condition", "first"),
    study=("study", "first"), assay=("assay", "first"),
    seq_len=("seq_len", "mean"), untrunc_seq_len=("untrunc_seq_len", "mean"),
    b2m_rank=("b2m_rank", "mean"), ribo_top50=("ribo_top50", "mean"),
    mito_top50=("mito_top50", "mean"), ifn_count=("ifn_count", "mean"),
    fib_count=("fib_count", "mean"), frac_Immune=("is_Immune", "mean"),
    frac_Epithelial=("is_Epithelial", "mean"), frac_Stroma=("is_Stroma", "mean"),
    frac_Macro=("is_Macro", "mean"),
).reset_index()
d52["is_ipf"] = (d52["lung_condition"].astype(str) == "IPF").astype(int)
d52["is_test_donor"] = d52["donor_id"].isin(test_donors).astype(int)

d_ids = d52["donor_id"].values
d_L16 = np.zeros((len(d52), L16_all.shape[1]), dtype=np.float64)
d_L17 = np.zeros((len(d52), L17_all.shape[1]), dtype=np.float64)
cell_d = df52["donor_id"].values
for di, did in enumerate(d_ids):
    m = (cell_d == did)
    d_L16[di] = L16_all[m].mean(axis=0)
    d_L17[di] = L17_all[m].mean(axis=0)

def run_ols_vec(sub_df, y_vec, include_study=True):
    y = np.asarray(y_vec, dtype=np.float64)
    y_std = (y - y.mean()) / max(y.std(), 1e-12)
    is_dis = sub_df["is_ipf"].values.astype(np.float64)
    num_cols = ["seq_len", "b2m_rank", "ribo_top50", "mito_top50", "ifn_count", "fib_count", "frac_Immune", "frac_Epithelial", "frac_Stroma", "frac_Macro"]
    X_parts = [np.ones((len(sub_df), 1)), ((is_dis - is_dis.mean()) / max(is_dis.std(), 1e-12))[:, None]]
    for c in num_cols:
        v = sub_df[c].values.astype(np.float64)
        if v.std() > 1e-12:
            X_parts.append(((v - v.mean()) / v.std())[:, None])
    a_dum = pd.get_dummies(sub_df["assay"].astype(str), prefix="assay", drop_first=True, dtype=float)
    if a_dum.shape[1] > 0:
        X_parts.append(a_dum.values)
    if include_study:
        st_counts = sub_df["study"].astype(str).value_counts()
        keep_st = set(st_counts[st_counts >= 3].index)
        st_clean = sub_df["study"].astype(str).where(sub_df["study"].astype(str).isin(keep_st), "OTHER_STUDY")
        s_dum = pd.get_dummies(st_clean, prefix="study", drop_first=True, dtype=float)
        if s_dum.shape[1] > 0:
            X_parts.append(s_dum.values)
    X = np.hstack(X_parts)
    beta, _, rank, _ = np.linalg.lstsq(X, y_std, rcond=None)
    resid = y_std - X @ beta
    dof = max(len(sub_df) - rank, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = float(np.sqrt(max(float(cov[1, 1]), 1e-18)))
    tval = float(beta[1] / se)
    p = float(2.0 * stats.t.sf(abs(tval), df=dof))
    ci_lo = float(beta[1] - stats.t.ppf(0.975, df=dof) * se)
    ci_hi = float(beta[1] + stats.t.ppf(0.975, df=dof) * se)
    r2 = float(1.0 - np.sum(resid ** 2) / max(np.sum((y_std - y_std.mean()) ** 2), 1e-12))
    return {"beta": round(float(beta[1]), 4), "se": round(se, 4), "ci95": [round(ci_lo, 4), round(ci_hi, 4)], "p": p, "r2": round(r2, 4)}

# 1A.1: Strict 52 IPF full OLS + 4-fold LOSO for L17 #1785, L16 #2969, L17 #2415, L17 #1326
ipf4_studies = sorted(d52[d52["is_ipf"] == 1]["study"].astype(str).unique())
gf_52_res = {}
for name, mat, ch in [("L17_1785", d_L17, 1785), ("L16_2969", d_L16, 2969), ("L17_2415", d_L17, 2415), ("L17_1326", d_L17, 1326)]:
    y = mat[:, ch]
    u_p = float(stats.mannwhitneyu(y[d52["is_ipf"] == 1], y[d52["is_ipf"] == 0], alternative="two-sided")[1])
    o_no = run_ols_vec(d52, y, include_study=False)
    o_st = run_ols_vec(d52, y, include_study=True)
    folds = []
    for st in ipf4_studies:
        m = (d52["study"].astype(str) != st).values
        f_res = run_ols_vec(d52[m].reset_index(drop=True), y[m], include_study=True)
        f_res["dropped_study"] = st
        f_res["n_ipf_rem"] = int(d52[m]["is_ipf"].sum())
        folds.append(f_res)
    gf_52_res[name] = {"univ_p": u_p, "ols_no_study": o_no, "ols_with_study": o_st, "loso_4folds": folds}
    print(f"  [1A {name} 52-IPF] univ_p={u_p:.2e} | no_st={o_no['beta']:+.4f} (p={o_no['p']:.3g}) | +st={o_st['beta']:+.4f} {o_st['ci95']} (p={o_st['p']:.3g}) | LOSO p<0.05: {sum(f['p']<0.05 for f in folds)}/4", flush=True)

# 1A.2: Strict Train-Discovery -> Held-out-Test Validation for Geneformer L16 & L17
tr_d_mask = (d52["is_test_donor"] == 0).values
te_d_mask = (d52["is_test_donor"] == 1).values
d52_tr = d52[tr_d_mask].reset_index(drop=True)
d52_te = d52[te_d_mask].reset_index(drop=True)
print(f"[1A] Strict 52-IPF Train/Test donor split: train={len(d52_tr)} ({int(d52_tr['is_ipf'].sum())} IPF), test={len(d52_te)} ({int(d52_te['is_ipf'].sum())} IPF)", flush=True)

gf_tr_te_val = {}
for lname, mat in [("L16", d_L16), ("L17", d_L17)]:
    # Fast scan on train donors using OLS(no_study) t-stat -> pick Top-5 channels on train donors ONLY
    # Use vectorized OLS on train donors
    is_dis = d52_tr["is_ipf"].values.astype(np.float64)
    num_cols = ["seq_len", "b2m_rank", "ribo_top50", "mito_top50", "ifn_count", "fib_count", "frac_Immune", "frac_Epithelial", "frac_Stroma", "frac_Macro"]
    Xp = [np.ones((len(d52_tr), 1)), ((is_dis - is_dis.mean()) / is_dis.std())[:, None]]
    for c in num_cols:
        v = d52_tr[c].values.astype(np.float64)
        if v.std() > 1e-12:
            Xp.append(((v - v.mean()) / v.std())[:, None])
    adum = pd.get_dummies(d52_tr["assay"].astype(str), prefix="a", drop_first=True, dtype=float)
    if adum.shape[1] > 0:
        Xp.append(adum.values)
    Xtr = np.hstack(Xp)
    Ytr = mat[tr_d_mask]
    sd_y = Ytr.std(axis=0)
    valid_c = sd_y > 1e-9
    Ytr_z = np.zeros_like(Ytr)
    Ytr_z[:, valid_c] = (Ytr[:, valid_c] - Ytr[:, valid_c].mean(axis=0)) / sd_y[valid_c]
    B, _, rnk, _ = np.linalg.lstsq(Xtr, Ytr_z, rcond=None)
    res_tr = Ytr_z - Xtr @ B
    dof_tr = max(len(d52_tr) - rnk, 1)
    s2_tr = np.sum(res_tr ** 2, axis=0) / dof_tr
    c11 = float(np.linalg.pinv(Xtr.T @ Xtr)[1, 1])
    se_tr = np.sqrt(np.maximum(s2_tr * c11, 1e-18))
    p_tr = np.ones(Ytr.shape[1])
    p_tr[valid_c] = 2.0 * stats.t.sf(np.abs(B[1, valid_c] / se_tr[valid_c]), df=dof_tr)
    top5_tr = np.argsort(p_tr)[:5]
    val_rows = []
    for ch in top5_tr:
        tr_st = run_ols_vec(d52_tr, mat[tr_d_mask, ch], include_study=True)
        te_no = run_ols_vec(d52_te, mat[te_d_mask, ch], include_study=False)
        te_st = run_ols_vec(d52_te, mat[te_d_mask, ch], include_study=True)
        val_rows.append({"ch": int(ch), "train_no_study_p": float(p_tr[ch]), "train_with_study": tr_st, "test_no_study": te_no, "test_with_study": te_st})
    gf_tr_te_val[lname] = val_rows
    print(f"  [1A {lname} Train->Test Top-3]: " + " | ".join([f"#{r['ch']}: te_no={r['test_no_study']['beta']:+.3f}(p={r['test_no_study']['p']:.2e}), te_+st={r['test_with_study']['beta']:+.3f}(p={r['test_with_study']['p']:.2e})" for r in val_rows[:3]]), flush=True)

results["1A_gf_strict52_ipf"] = gf_52_res
results["1A_gf_train_to_test"] = gf_tr_te_val

# ==============================================================================
# PART 1B: HLCA H3 CD8_T IPF DE on STRICT COMMON DONOR INTERSECTION + LOIDO
# ==============================================================================
print("\n==================== [1B] CD8_T IPF DE Common-Donor Intersection & LOIDO (Welch t-test) ====================", flush=True)
# Refit BF16 10-class head on 218 train donors and run BF16 + rot_on/off unprot & prot_48ch on 230 test donors
toks10 = [eval_tokens_list[i] for i in idx10]

def get_cls_hf(model, seqs, bs=32):
    out = []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            ids, am = make_batch_gf(seqs[lo:lo+bs])
            hs = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1]
            out.append(hs[:, 0, :].float().cpu().numpy())
    return np.concatenate(out, axis=0)

def get_cls_tq(tq_model, seqs, bs=32):
    out = []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            ids, am = make_batch_gf(seqs[lo:lo+bs])
            hs = tq_model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1]
            out.append(hs[:, 0, :].float().cpu().numpy())
    return np.concatenate(out, axis=0)

emb_tr = get_cls_hf(gf, [toks10[i] for i in tr10_idx])
emb_te_bf16 = get_cls_hf(gf, [toks10[i] for i in te10_idx])
clf10 = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
clf10.fit(emb_tr, y10[tr10_idx])
pred_bf16 = clf10.predict(emb_te_bf16)

# Calibrate 48 late channels (L16-L18 Top-16) on 512 unlabeled train cells
cal_seqs = [toks10[i] for i in tr10_idx[:512]]
cal_acts = {15: [], 16: [], 17: []}
hs_c = []
for li in [15, 16, 17]:
    def mk_c(lidx):
        return lambda _m, inp: cal_acts[lidx].append(inp[0][:, 0, :].detach().float().cpu().numpy())
    hs_c.append(gf.bert.encoder.layer[li].output.dense.register_forward_pre_hook(mk_c(li)))
with torch.inference_mode():
    for lo in range(0, len(cal_seqs), 32):
        ids, am = make_batch_gf(cal_seqs[lo:lo+32])
        _ = gf(input_ids=ids, attention_mask=am)
for h in hs_c:
    h.remove()
prot48_map = {li: [int(c) for c in np.argsort(-np.abs(np.concatenate(cal_acts[li], axis=0)).mean(axis=0))[:16]] for li in [15, 16, 17]}

del gf; gc.collect(); torch.cuda.empty_cache()

hf_fp32 = AutoModelForMaskedLM.from_pretrained(GF_DIR, torch_dtype=torch.float32, local_files_only=True, attn_implementation="sdpa").eval()
all_nvfp4_tiers = [{"qkv": "nvfp4", "proj": "nvfp4", "fc1": "nvfp4", "fc2": "nvfp4"} for _ in range(18)]

def run_tq_cls(seqs, rot_fc2, protect_map=None, bs=32):
    td_mod._Q16_CACHE.clear()
    net = TriageQFastModel(hf_fp32, all_nvfp4_tiers, head_dense_tier="fp8_row", nvfp4_4over6=True, rot_fc2=rot_fc2, attention="varlen").eval()
    if protect_map:
        for l_idx, chs in protect_map.items():
            if not chs:
                continue
            ch_t = torch.tensor(chs, dtype=torch.long, device=device)
            W_true = hf_fp32.bert.encoder.layer[l_idx].output.dense.weight[:, chs].detach().to(device=device, dtype=torch.bfloat16).t().contiguous()
            fc2_mod = net.layers[l_idx].fc2
            orig_fwd = fc2_mod.forward
            def make_wrapped(orig_f, c_idx, w_t):
                def wrapped(x):
                    x_p = x.index_select(-1, c_idx)
                    x_m = x.clone()
                    x_m.index_fill_(-1, c_idx, 0.0)
                    return orig_f(x_m) + (x_p.to(torch.bfloat16) @ w_t).to(x.dtype)
                return wrapped
            fc2_mod.forward = make_wrapped(orig_fwd, ch_t, W_true)
    outs = []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            ids, am = make_batch_gf(seqs[lo:lo+bs])
            outs.append(net.encode(ids, am).float().cpu().numpy())
    del net; gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)

te_seqs = [toks10[i] for i in te10_idx]
arm_preds = {"bf16": pred_bf16}
for rname, use_rot in [("rot_on", True), ("rot_off", False)]:
    for pname, pmap in [("unprot", None), ("prot_48ch", prot48_map)]:
        key = f"{rname}_{pname}"
        emb_q = run_tq_cls(te_seqs, rot_fc2=use_rot, protect_map=pmap)
        arm_preds[key] = clf10.predict(emb_q)
del hf_fp32; gc.collect(); torch.cuda.empty_cache()

# Extract raw integer counts for the 12,098 test cells from /dev/shm/hlca_full.h5ad
df10_te = df10.iloc[te10_idx].copy().reset_index(drop=True)
te_orig = df10_te["orig_idx"].values.astype(np.int64)
ord_te = np.argsort(te_orig)
inv_te = np.argsort(ord_te)
mat_te = raw_X[te_orig[ord_te]]
mat_te = mat_te.tocsr() if sp.issparse(mat_te) else sp.csr_matrix(mat_te)
mat_te = mat_te[inv_te]

# Exact Welch t-test pseudobulk DE matching run_h3_hlca.py
def run_cd8_de(pred_arr, allowed_ipf_donors=None, allowed_norm_donors=None, strict_ipf_only=False):
    m_cd8 = (pred_arr == CD8_ID)
    sub_df = df10_te[m_cd8].copy()
    sub_X = mat_te[m_cd8]
    if strict_ipf_only:
        ipf_m = (sub_df["disease"].astype(str) == "pulmonary fibrosis") & (sub_df["lung_condition"].astype(str) == "IPF")
    else:
        ipf_m = (sub_df["disease"].astype(str) == "pulmonary fibrosis")
    norm_m = (sub_df["disease"].astype(str) == "normal")

    d_counts_ipf = sub_df[ipf_m]["donor_id"].astype(str).value_counts()
    d_counts_norm = sub_df[norm_m]["donor_id"].astype(str).value_counts()
    d_ipf = sorted(d_counts_ipf[d_counts_ipf >= 5].index.tolist())
    d_norm = sorted(d_counts_norm[d_counts_norm >= 5].index.tolist())
    if allowed_ipf_donors is not None:
        d_ipf = [d for d in d_ipf if d in allowed_ipf_donors]
    if allowed_norm_donors is not None:
        d_norm = [d for d in d_norm if d in allowed_norm_donors]
    return d_ipf, d_norm, sub_df, sub_X

def welch_sig_set(sub_df, sub_X, d_ipf, d_norm):
    d_all = d_ipf + d_norm
    n_ipf = len(d_ipf)
    pb = np.zeros((len(d_all), sub_X.shape[1]), dtype=np.float64)
    cell_d = sub_df["donor_id"].astype(str).values
    for i, d in enumerate(d_all):
        pb[i] = np.asarray(sub_X[cell_d == d].sum(axis=0)).ravel()
    # Filter expressed genes (>= 5 donors with count >= 1)
    keep_g = (pb >= 1).sum(axis=0) >= 5
    pb = pb[:, keep_g]
    rs = pb.sum(axis=1, keepdims=True)
    log_cpm = np.log1p(pb / np.maximum(rs, 1.0) * 1e6)
    g1, g0 = log_cpm[:n_ipf], log_cpm[n_ipf:]
    _, pvals = stats.ttest_ind(g1, g0, axis=0, equal_var=False)
    pvals = np.nan_to_num(pvals, nan=1.0)
    fdr = bh_fdr(pvals)
    g_indices = np.where(keep_g)[0]
    return set(g_indices[fdr < 0.05].tolist())

de_summary = {}
for mode_name, strict_flag in [("broad_PF", False), ("strict_IPF", True)]:
    per_arm_donors = {}
    per_arm_data = {}
    for arm, parr in arm_preds.items():
        di, dn, sdf, sx = run_cd8_de(parr, strict_ipf_only=strict_flag)
        per_arm_donors[arm] = {"n_ipf": len(di), "n_norm": len(dn), "ipf_donors": di, "norm_donors": dn}
        per_arm_data[arm] = (sdf, sx)

    # Strict common donor intersection across ALL 5 arms
    common_ipf = sorted(set.intersection(*[set(per_arm_donors[a]["ipf_donors"]) for a in arm_preds]))
    common_norm = sorted(set.intersection(*[set(per_arm_donors[a]["norm_donors"]) for a in arm_preds]))
    print(f"  [1B {mode_name}] Per-arm n_ipf/n_norm: " + ", ".join([f"{a}:{per_arm_donors[a]['n_ipf']}/{per_arm_donors[a]['n_norm']}" for a in arm_preds]), flush=True)
    print(f"  [1B {mode_name}] STRICT COMMON INTERSECTION: {len(common_ipf)} IPF vs {len(common_norm)} normal", flush=True)

    ref_sig = welch_sig_set(*per_arm_data["bf16"], common_ipf, common_norm)
    arm_jacc = {}
    for arm in ["rot_on_unprot", "rot_on_prot_48ch", "rot_off_unprot", "rot_off_prot_48ch"]:
        sig = welch_sig_set(*per_arm_data[arm], common_ipf, common_norm)
        ov = len(ref_sig & sig)
        un = len(ref_sig | sig)
        j = ov / max(un, 1)
        arm_jacc[arm] = {"ref_sig": len(ref_sig), "sig": len(sig), "overlap": ov, "lost": len(ref_sig - sig), "gained": len(sig - ref_sig), "jaccard": round(j, 4)}
        print(f"    -> {arm:18s}: ref={len(ref_sig)}, sig={len(sig)}, lost={len(ref_sig-sig)}, gained={len(sig-ref_sig)}, Jaccard={j:.4f}", flush=True)

    # Leave-One-IPF-Donor-Out (LOIDO) on common intersection for rot_off_unprot vs rot_off_prot_48ch
    loido = []
    for drop_d in common_ipf:
        sub_ipf = [d for d in common_ipf if d != drop_d]
        rsig = welch_sig_set(*per_arm_data["bf16"], sub_ipf, common_norm)
        su = welch_sig_set(*per_arm_data["rot_off_unprot"], sub_ipf, common_norm)
        sp48 = welch_sig_set(*per_arm_data["rot_off_prot_48ch"], sub_ipf, common_norm)
        ju = len(rsig & su) / max(len(rsig | su), 1)
        jp = len(rsig & sp48) / max(len(rsig | sp48), 1)
        loido.append({"dropped_ipf_donor": drop_d, "ref_sig": len(rsig), "rot_off_unprot_j": round(ju, 4), "rot_off_prot48_j": round(jp, 4), "delta_pp": round((jp - ju) * 100, 1)})
    print(f"    -> LOIDO ({len(loido)} folds): unprot J=[{min(r['rot_off_unprot_j'] for r in loido):.3f}, {max(r['rot_off_unprot_j'] for r in loido):.3f}], prot48 J=[{min(r['rot_off_prot48_j'] for r in loido):.3f}, {max(r['rot_off_prot48_j'] for r in loido):.3f}], positive_gain={sum(r['delta_pp']>0 for r in loido)}/{len(loido)}", flush=True)
    de_summary[mode_name] = {
        "per_arm_donor_counts": {a: {"n_ipf": per_arm_donors[a]["n_ipf"], "n_norm": per_arm_donors[a]["n_norm"]} for a in arm_preds},
        "common_n_ipf": len(common_ipf), "common_n_norm": len(common_norm),
        "common_intersection_de": arm_jacc, "loido": loido,
    }
results["1B_cd8_de_common_and_loido"] = de_summary

# ==============================================================================
# PART 1C: H4 Unified Untruncated Depth + Same-Checkpoint [CLS] vs MeanPool + Zero-Leakage IPF Purity
# ==============================================================================
print("\n==================== [1C] H4 Unified Depth, Same-Checkpoint Readout Switch & Zero-Leakage IPF Purity ====================", flush=True)
MAX_LEN = 512
n_eval = len(eval_df)
eval_toks_512 = np.full((n_eval, MAX_LEN), PAD_ID, dtype=np.int64)
eval_lens_512 = np.zeros(n_eval, dtype=np.int64)
for i, seq in enumerate(eval_tokens_list):
    L = min(len(seq), MAX_LEN)
    eval_toks_512[i, :L] = seq[:L]
    eval_lens_512[i] = L

z_capped = (np.log1p(eval_df["seq_len"].values.astype(np.float32)) - TR_LOG_MU) / TR_LOG_SD
z_untrunc = (np.log1p(eval_untrunc_lens.astype(np.float32)) - TR_LOG_MU) / TR_LOG_SD

e2m1_dev = E2M1_VALS.cuda()
Q16_dev = get_hadamard16("cuda", seed=20261112)

def extract_with_mode(model, toks, lens, z_arr, pool_mode_override, detrend=False, quant_cfg=None, rec_l6=None, bs=64):
    model.eval()
    orig_pm = model.cfg["pool_mode"]
    model.cfg["pool_mode"] = pool_mode_override
    outs = np.empty((len(lens), model.cfg["d_model"]), dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, len(lens), bs):
            hi = min(lo + bs, len(lens))
            t = torch.from_numpy(toks[lo:hi]).cuda()
            l = torch.from_numpy(lens[lo:hi]).cuda()
            m = torch.arange(t.shape[1], device="cuda")[None, :] < l[:, None]
            if model.cfg["tech_film"]:
                tz = torch.zeros((hi - lo, 1), device="cuda", dtype=torch.bfloat16) if detrend else torch.from_numpy(z_arr[lo:hi, None]).cuda().to(torch.bfloat16)
            else:
                tz = None
            if quant_cfg is None:
                with torch.autocast("cuda", torch.bfloat16):
                    h = model.encode_cell(t, m, tech_z=tz, rec_last=rec_l6, quant_cfg=None)
            else:
                if tz is not None:
                    tz = tz.float()
                h = model.encode_cell(t, m, tech_z=tz, rec_last=rec_l6, quant_cfg=quant_cfg)
            outs[lo:hi] = h.float().cpu().numpy()
    model.cfg["pool_mode"] = orig_pm
    return outs

h4_audit = {}
for mname, ckpt_path in [
    ("M1_Unbound", "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M1_Unbound.pt"),
    ("M2_TechCond", "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M2_TechCond.pt"),
]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vsz = ckpt["state_dict"]["tok_emb.weight"].shape[0]
    mod = Stage0CellModel(vsz, ckpt["cfg"]).cuda().eval()
    mod.load_state_dict(ckpt["state_dict"])

    h4_audit[mname] = {}
    # Test configs: (label, z_arr, pool_mode, detrend)
    cfgs = [("untrunc_cls", z_untrunc, "cls", False), ("untrunc_meanpool_same_ckpt", z_untrunc, "mean_pool", False)]
    if ckpt["cfg"]["tech_film"]:
        cfgs.insert(0, ("capped_cls_orig", z_capped, "cls", False))
        cfgs.append(("untrunc_cls_detrend", z_untrunc, "cls", True))

    for cname, z_use, pm, detr in cfgs:
        rec6 = []
        h_all = extract_with_mode(mod, eval_toks_512, eval_lens_512, z_use, pm, detrend=detr, quant_cfg=None, rec_l6=rec6)
        arr6 = np.concatenate(rec6, axis=0).astype(np.float64)

        # 10-class probe on 218 train / 230 test donors
        h10 = h_all[idx10]
        sc = StandardScaler().fit(h10[tr10_idx])
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(h10[tr10_idx]), y10[tr10_idx])
        p_bf = clf.predict_proba(sc.transform(h10[te10_idx]))
        pred_bf = p_bf.argmax(1)
        y_te = y10[te10_idx]
        acc = float((pred_bf == y_te).mean())
        cn = (y_te == CD8_ID) | (y_te == NK_ID)
        auc_cn = float(roc_auc_score((y_te[cn] == NK_ID).astype(int), p_bf[cn, NK_ID] - p_bf[cn, CD8_ID]))

        # L6 CV distribution across all channels above 5x mean amplitude
        a6_te = arr6[idx10][te10_idx]
        ma6 = np.abs(a6_te).mean(axis=0)
        cvs6 = a6_te.std(axis=0) / (np.abs(a6_te.mean(axis=0)) + 1e-12)
        hi_ch = ma6 > 5.0 * ma6.mean()
        n_hi = int(hi_ch.sum())
        n_hi_lowcv05 = int((hi_ch & (cvs6 < 0.05)).sum())
        n_hi_lowcv10 = int((hi_ch & (cvs6 < 0.10)).sum())

        # Zero-leakage Train->Held-out strict 52 IPF purity (freeze Top-10 on train donors, eval on held-out test donors!)
        a6_52 = arr6[ipf52_idx]
        d_a6 = np.zeros((len(d52), a6_52.shape[1]), dtype=np.float64)
        for di, did in enumerate(d_ids):
            d_a6[di] = a6_52[cell_d == did].mean(axis=0)
        # Select Top-10 on TRAIN donors ONLY
        tr_h = d_a6[tr_d_mask][d52_tr["is_ipf"].values == 0]
        tr_s = d_a6[tr_d_mask][d52_tr["is_ipf"].values == 1]
        p_tr6 = np.ones(d_a6.shape[1])
        for ci in range(d_a6.shape[1]):
            if d_a6[tr_d_mask, ci].std() > 1e-9:
                p_tr6[ci] = stats.mannwhitneyu(tr_h[:, ci], tr_s[:, ci], alternative="two-sided")[1]
        top10_tr_ch = np.argsort(p_tr6)[:10]

        # Evaluate frozen Top-10 strictly on HELD-OUT TEST donors (27 strict IPF vs 123 normal)
        te_acts = d_a6[te_d_mask][:, top10_tr_ch]
        te_seq = d52_te["untrunc_seq_len"].values
        te_fib = d52_te["fib_count"].values
        med_seq = float(np.nanmedian([abs(stats.spearmanr(te_acts[:, j], te_seq)[0]) for j in range(10)]))
        med_fib = float(np.nanmedian([abs(stats.spearmanr(te_acts[:, j], te_fib)[0]) for j in range(10)]))
        heldout_pur = float(med_fib / (med_seq + 0.05))
        # Donor-level 500-bootstrap 95% CI for held-out purity
        boot_purs = []
        n_te_d = len(d52_te)
        for _ in range(500):
            bi = rng.integers(0, n_te_d, size=n_te_d)
            ms = float(np.nanmedian([abs(stats.spearmanr(te_acts[bi, j], te_seq[bi])[0]) for j in range(10)]))
            mf = float(np.nanmedian([abs(stats.spearmanr(te_acts[bi, j], te_fib[bi])[0]) for j in range(10)]))
            boot_purs.append(mf / (ms + 0.05))
        pur_ci = [round(float(np.percentile(boot_purs, 2.5)), 2), round(float(np.percentile(boot_purs, 97.5)), 2)]
        # Also study+depth-adjusted OLS on held-out donors for Top-10 channels
        te_ols_p = [run_ols_vec(d52_te, te_acts[:, j], include_study=True)["p"] for j in range(10)]
        n_te_ols_sig = int(sum(p < 0.05 for p in te_ols_p))

        # NVFP4 rot_off & rot_on
        te_eval_idx = idx10[te10_idx]
        q_out = {}
        for qname, Q16 in [("rot_off", None), ("rot_on", Q16_dev)]:
            hq = extract_with_mode(mod, eval_toks_512[te_eval_idx], eval_lens_512[te_eval_idx], z_use[te_eval_idx], pm, detrend=detr, quant_cfg={"e2m1": e2m1_dev, "Q16": Q16})
            dh = (hq - h10[te10_idx]).astype(np.float64)
            coh = float(np.linalg.norm(dh.mean(0)) / (np.linalg.norm(dh, axis=1).mean() + 1e-12))
            pq = clf.predict(sc.transform(hq))
            flips = float((pq != pred_bf).mean() * 100.0)
            jsd = comp_jsd(pq, pred_bf, 10)
            c2n = int(((pred_bf == CD8_ID) & (pq == NK_ID)).sum())
            n2c = int(((pred_bf == NK_ID) & (pq == CD8_ID)).sum())
            kap = abs(c2n - n2c) / max(c2n + n2c, 1)
            q_out[qname] = {"coh": round(coh, 4), "jsd": round(jsd, 6), "flip_pct": round(flips, 2), "c2n": c2n, "n2c": n2c, "kappa": round(kap, 3)}

        h4_audit[mname][cname] = {
            "bf16_acc": round(acc, 4), "cd8_nk_auc": round(auc_cn, 4),
            "l6_hi5x_ch": n_hi, "l6_hi5x_cv05": n_hi_lowcv05, "l6_hi5x_cv10": n_hi_lowcv10,
            "heldout_strict_ipf_purity": round(heldout_pur, 2), "heldout_purity_ci95": pur_ci,
            "heldout_med_seq": round(med_seq, 3), "heldout_med_fib": round(med_fib, 3),
            "heldout_top10_ols_study_p05": n_te_ols_sig,
            "nvfp4": q_out,
        }
        print(f"  [1C {mname} | {cname:26s}] Acc={acc:.4f}, rot_off flip={q_out['rot_off']['flip_pct']}% JSD={q_out['rot_off']['jsd']:.6f} coh={q_out['rot_off']['coh']:.3f} | rot_on flip={q_out['rot_on']['flip_pct']}% k={q_out['rot_on']['kappa']} | HeldOut_Pur={heldout_pur:.2f} {pur_ci} (OLS+st p<0.05: {n_te_ols_sig}/10) | L6 hi5x={n_hi} (CV<.05:{n_hi_lowcv05})", flush=True)
    del mod; gc.collect(); torch.cuda.empty_cache()

results["1C_h4_unified_depth_and_same_ckpt_readout"] = h4_audit
results["elapsed_sec"] = round(time.time() - t0, 1)

for d in [OUT_DIR, S3_OUT]:
    (d / "stage1_summary.json").write_text(json.dumps(results, indent=2))
print(f"\n[STAGE 1 ALL DONE] elapsed={time.time()-t0:.1f}s", flush=True)
