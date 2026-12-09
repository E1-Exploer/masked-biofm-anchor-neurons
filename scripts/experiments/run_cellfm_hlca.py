import json
import os
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
OUT_DIR = "/cloud/cloud-s3fs/zye/paper2_hlca/results_cellfm"
LOCAL_OUT = "/cloud/cloud-ssd1/paper2_cross_model_validation/results_hlca_cellfm"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOCAL_OUT, exist_ok=True)

SEED = 20261205
rng = np.random.default_rng(SEED)
device = torch.device("cuda")

# 1. Load HLCA_Eval_35k metadata (exact same 35,649 cells & 449 donors as H1)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
print(f"[CellFM-HLCA] Loaded eval_df: {len(eval_df)} cells, {eval_df['donor_id'].nunique()} donors", flush=True)

# 2. Load CellFM-800M (2025 RetNet, Pre-LN, continuous expression)
deps = ROOT / "deps/expansion"
sys.path.insert(0, str(deps / "PerturbLab-main/perturblab/models/cellfm/_modeling"))
from components.finetune import FinetuneModel

w = next((ROOT / "staging/perturblab__cellfm-800m").iterdir())
cfg = SimpleNamespace(**json.loads((w / "config.json").read_text()), enc_dropout=0.0)
sd = torch.load(w / "model.pt", weights_only=True, mmap=True, map_location="cpu")["base_model"]
with torch.device("meta"):
    model = FinetuneModel(cfg.n_genes, cfg)
model.load_state_dict(sd, assign=True)
model = model.bfloat16().cuda().eval()

# Expose clean o_proj input hook point exactly as official adapter
def ffn_clean(self, x):
    return self.o_proj(self.u_proj(x) * self.v_proj(x))
for l in model.encoder:
    l.ffn.forward = types.MethodType(ffn_clean, l.ffn)

n_layers = len(model.encoder)
d_ff = model.encoder[0].ffn.o_proj.in_features
d_model = model.encoder[0].ffn.o_proj.out_features
print(f"[CellFM-HLCA] Loaded CellFM-800M: {n_layers} layers, d_model={d_model}, d_ff={d_ff}", flush=True)

# 3. Map HLCA raw counts -> CellFM continuous expression tokens (Top-254 genes per cell)
vocab_df = pd.read_csv(deps / "CellFM-main/csv/gene_info.csv")
vocab = {str(g).upper(): i for i, g in enumerate(vocab_df.iloc[:, 0], 1)}

adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
raw_var = adata.raw.var.copy()
sym_col = "feature_name" if "feature_name" in raw_var.columns else "original_gene_symbols"
syms = [str(s).upper() for s in raw_var[sym_col]]

keep_cols = []
keep_vids = []
for j, s in enumerate(syms):
    if s in vocab:
        keep_cols.append(j)
        keep_vids.append(vocab[s])
keep_cols = np.array(keep_cols, dtype=np.int64)
keep_vids = np.array(keep_vids, dtype=np.int32)
print(f"[CellFM-HLCA] Matched {len(keep_cols)} genes to CellFM vocab.", flush=True)

orig_idx = eval_df["orig_idx"].values
order = np.argsort(orig_idx)
sorted_idx = orig_idx[order]

MAX_G = 254
cell_ids = np.zeros((len(eval_df), MAX_G), dtype=np.int32)
cell_vals = np.zeros((len(eval_df), MAX_G), dtype=np.float32)
cell_masks = np.zeros((len(eval_df), MAX_G), dtype=np.float32)

raw_X = adata.raw.X
chunk_sz = 4000
for start in range(0, len(sorted_idx), chunk_sz):
    end = min(start + chunk_sz, len(sorted_idx))
    mat = raw_X[sorted_idx[start:end]]
    mat = mat.tocsr() if sp.issparse(mat) else sp.csr_matrix(mat)
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    mat_sub = mat[:, keep_cols].tocsr()
    indptr, indices, data = mat_sub.indptr, mat_sub.indices, mat_sub.data
    for li in range(end - start):
        pos = order[start + li]
        p0, p1 = indptr[li], indptr[li + 1]
        if p1 == p0 or row_sums[li] <= 0:
            continue
        cols = indices[p0:p1]
        cnts = data[p0:p1].astype(np.float32)
        ord_c = np.argsort(-cnts)[:MAX_G]
        sel_c = cols[ord_c]
        sel_v = np.log1p(cnts[ord_c] / float(row_sums[li]) * 1e4)
        k = len(sel_c)
        cell_ids[pos, :k] = keep_vids[sel_c]
        cell_vals[pos, :k] = sel_v
        cell_masks[pos, :k] = 1.0
print(f"[CellFM-HLCA] Encoded {len(eval_df)} HLCA cells into CellFM continuous inputs ({time.time()-t0:.1f}s)", flush=True)

def forward_cellfm(idx_arr, bs=64):
    outs = []
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(idx_arr), bs):
            sl = idx_arr[i : i + bs]
            ids = torch.from_numpy(cell_ids[sl]).to(device=device, dtype=torch.long)
            vals = torch.from_numpy(cell_vals[sl]).to(device=device, dtype=torch.bfloat16)
            msk = torch.from_numpy(cell_masks[sl]).to(device=device, dtype=torch.bfloat16)
            emb = model.embedding_infer(vals, ids, None, msk)[0][:, 0]
            outs.append(emb.float().cpu().numpy())
    return np.concatenate(outs, axis=0)

# ---- C1: 40-layer FC2 (o_proj) scan on 1,024 HLCA lung cells ----
print("[C1] Scanning all 40 layers of CellFM-800M on 1,024 HLCA lung cells...", flush=True)
scan_idx = np.arange(1024)
layer_cls = {l: [] for l in range(n_layers)}
layer_noncls = {l: [] for l in range(n_layers)}
hs = []
for l in range(n_layers):
    def mk(li):
        def fn(mod, inp, out):
            x = inp[0].detach().float()
            layer_cls[li].append(x[:, 0, :].cpu().numpy())
            if li >= n_layers - 6:
                layer_noncls[li].append(x[:, 1:, :].abs().mean(dim=(0, 1)).cpu().numpy())
        return fn
    hs.append(model.encoder[l].ffn.o_proj.register_forward_hook(mk(l)))
_ = forward_cellfm(scan_idx, bs=32)
for h in hs:
    h.remove()

scan_table = []
for l in range(n_layers):
    arr = np.concatenate(layer_cls[l], axis=0)
    abs_m = np.abs(arr).mean(axis=0)
    t2 = np.argsort(-abs_m)[:2]
    c1, c2 = int(t2[0]), int(t2[1])
    mu1, sd1 = float(arr[:, c1].mean()), float(arr[:, c1].std())
    cv1 = sd1 / max(abs(mu1), 1e-8)
    rec = {
        "layer": l + 1, "top1_ch": c1, "top1_abs": float(abs_m[c1]),
        "top1_cv": float(cv1), "top1_over_mean": float(abs_m[c1] / max(abs_m.mean(), 1e-8)),
        "top1_over_top2": float(abs_m[c1] / max(abs_m[c2], 1e-8)),
    }
    if l >= n_layers - 6:
        nc = np.mean(layer_noncls[l], axis=0)[c1]
        rec["cls_selectivity"] = float(abs_m[c1] / max(nc, 1e-8))
    scan_table.append(rec)

# Peak layer in late 20% (L33-L40) with lowest CV / highest abs
late_recs = scan_table[32:]
peak_rec = max(late_recs, key=lambda r: r["top1_abs"])
lowcv_rec = min(late_recs, key=lambda r: r["top1_cv"])
print("[C1] Late layers (L35-L40):", [(r["layer"], r["top1_ch"], round(r["top1_abs"], 2), round(r["top1_cv"], 4), round(r.get("cls_selectivity", 0), 1)) for r in scan_table[34:]], flush=True)
peak_l = peak_rec["layer"] - 1
peak_ch = peak_rec["top1_ch"]
print(f"[C1] Peak late anchor: L{peak_l+1} #{peak_ch} (abs={peak_rec['top1_abs']:.3f}, CV={peak_rec['top1_cv']:.4f}, sel={peak_rec.get('cls_selectivity', 0):.1f}x)", flush=True)

# ---- C2: Extract full 35,649 HLCA cells on peak layer & L37..L40 + IPF 300-donor deconfounding ----
print(f"[C2] Extracting CellFM-800M embeddings & peak layer L{peak_l+1} ({d_ff} ch) on all {len(eval_df)} HLCA cells...", flush=True)
donors_cat = eval_df["donor_id"].astype("category")
donor_codes = donors_cat.cat.codes.values
donor_names = list(donors_cat.cat.categories)
n_donors = len(donor_names)
donor_counts = np.bincount(donor_codes, minlength=n_donors).astype(np.float64)

donor_peak_sum = np.zeros((n_donors, d_ff), dtype=np.float64)
all_embs = np.zeros((len(eval_df), d_model), dtype=np.float32)
buf = {}
h_pk = model.encoder[peak_l].ffn.o_proj.register_forward_hook(
    lambda m, i, o: buf.__setitem__("pk", i[0][:, 0, :].detach().float().cpu().numpy())
)
with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
    for i in range(0, len(eval_df), 64):
        j = min(i + 64, len(eval_df))
        ids = torch.from_numpy(cell_ids[i:j]).to(device=device, dtype=torch.long)
        vals = torch.from_numpy(cell_vals[i:j]).to(device=device, dtype=torch.bfloat16)
        msk = torch.from_numpy(cell_masks[i:j]).to(device=device, dtype=torch.bfloat16)
        emb = model.embedding_infer(vals, ids, None, msk)[0][:, 0]
        all_embs[i:j] = emb.float().cpu().numpy()
        np.add.at(donor_peak_sum, donor_codes[i:j], buf["pk"])
h_pk.remove()
donor_peak_mean = donor_peak_sum / np.maximum(donor_counts[:, None], 1.0)
print(f"[C2] Extraction complete ({time.time()-t0:.1f}s)", flush=True)

# Donor-level IPF (n=55) vs normal (n=245) deconfounding
for lin in ["Immune", "Epithelial", "Stroma", "Endothelial"]:
    eval_df[f"is_{lin}"] = (eval_df["ann_level_1"].astype(str) == lin).astype(np.float32)
eval_df["is_Macro"] = (eval_df["ann_level_3"].astype(str) == "Macrophages").astype(np.float32)

donor_df = eval_df.groupby("donor_id", observed=True).agg(
    n_cells=("seq_len", "size"),
    disease=("disease", "first"),
    study=("study", "first"),
    assay=("assay", "first"),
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
).reindex(donor_names).reset_index()

sub_mask = donor_df["disease"].astype(str).isin(["normal", "pulmonary fibrosis"]).values
sub_df = donor_df[sub_mask].copy().reset_index(drop=True)
is_ipf = (sub_df["disease"].astype(str) == "pulmonary fibrosis").values

def run_ols(df, y_vec, include_study=False):
    y = np.asarray(y_vec, dtype=np.float64)
    y_std = (y - y.mean()) / max(y.std(), 1e-12)
    is_d = (df["disease"].astype(str) == "pulmonary fibrosis").astype(np.float64).values
    num_cols = ["seq_len", "b2m_rank", "ribo_top50", "mito_top50", "ifn_count", "fib_count", "frac_Immune", "frac_Epithelial", "frac_Stroma", "frac_Macro"]
    X_parts = [np.ones((len(df), 1)), ((is_d - is_d.mean()) / max(is_d.std(), 1e-12))[:, None]]
    names = ["intercept", "is_ipf"]
    for c in num_cols:
        v = df[c].astype(np.float64).values
        X_parts.append(((v - v.mean()) / max(v.std(), 1e-12))[:, None])
        names.append(c)
    a_dum = pd.get_dummies(df["assay"].astype(str), prefix="assay", drop_first=True, dtype=float)
    if a_dum.shape[1] > 0:
        X_parts.append(a_dum.values)
        names.extend(list(a_dum.columns))
    if include_study:
        stc = df["study"].astype(str).value_counts()
        ks = set(stc[stc >= 3].index)
        st_c = df["study"].astype(str).where(df["study"].astype(str).isin(ks), "OTHER")
        s_dum = pd.get_dummies(st_c, prefix="study", drop_first=True, dtype=float)
        if s_dum.shape[1] > 0:
            X_parts.append(s_dum.values)
            names.extend(list(s_dum.columns))
    X = np.hstack(X_parts)
    beta, _, rank, _ = np.linalg.lstsq(X, y_std, rcond=None)
    resid = y_std - X @ beta
    dof = max(len(df) - rank, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    se = np.sqrt(np.maximum(np.diag(s2 * np.linalg.pinv(X.T @ X)), 1e-18))
    pvals = 2.0 * stats.t.sf(np.abs(beta / se), df=dof)
    r2 = float(1.0 - np.sum(resid ** 2) / max(np.sum((y_std - y_std.mean()) ** 2), 1e-12))
    return {"r2": round(r2, 4), "coefs": {n: {"beta": round(float(b), 4), "p": float(p)} for n, b, p in zip(names, beta, pvals) if not n.startswith(("study_", "assay_", "intercept"))}}

y_pk = donor_peak_mean[sub_mask, peak_ch]
_, pu_pk = stats.mannwhitneyu(y_pk[is_ipf], y_pk[~is_ipf], alternative="two-sided")
ols_pk_ns = run_ols(sub_df, y_pk, include_study=False)
ols_pk_st = run_ols(sub_df, y_pk, include_study=True)
print(f"[C2] CellFM Peak L{peak_l+1} #{peak_ch} IPF: univ_p={pu_pk:.3e} | OLS(no_study) R2={ols_pk_ns['r2']}, ipf={ols_pk_ns['coefs']['is_ipf']} | OLS(+study) R2={ols_pk_st['r2']}, ipf={ols_pk_st['coefs']['is_ipf']}", flush=True)

# Vectorized scan across all d_ff channels in peak_l for independent IPF neurons
X_parts = [np.ones((len(sub_df), 1))]
id_f = is_ipf.astype(np.float64)
X_parts.append(((id_f - id_f.mean()) / max(id_f.std(), 1e-12))[:, None])
for c in ["seq_len", "b2m_rank", "ribo_top50", "mito_top50", "ifn_count", "fib_count", "frac_Immune", "frac_Epithelial", "frac_Stroma", "frac_Macro"]:
    v = sub_df[c].astype(np.float64).values
    X_parts.append(((v - v.mean()) / max(v.std(), 1e-12))[:, None])
a_dum = pd.get_dummies(sub_df["assay"].astype(str), prefix="assay", drop_first=True, dtype=float)
if a_dum.shape[1] > 0:
    X_parts.append(a_dum.values)
X = np.hstack(X_parts)
pinv_X = np.linalg.pinv(X)
XtX_inv1 = float(np.linalg.pinv(X.T @ X)[1, 1])
dof = len(sub_df) - np.linalg.matrix_rank(X)

M_all = donor_peak_mean[sub_mask]
mu_a, sd_a = M_all.mean(axis=0, keepdims=True), M_all.std(axis=0, keepdims=True)
act = sd_a.ravel() > 1e-6
Y = np.zeros_like(M_all)
Y[:, act] = (M_all[:, act] - mu_a[:, act]) / sd_a[:, act]
B = pinv_X @ Y
s2 = np.sum((Y - X @ B) ** 2, axis=0) / max(dof, 1)
p1 = 2.0 * stats.t.sf(np.abs(B[1] / np.sqrt(np.maximum(s2 * XtX_inv1, 1e-18))), df=max(dof, 1))
p1[~act] = 1.0
ord_p = np.argsort(p1)
fdr = np.empty_like(p1)
fdr[ord_p] = np.minimum.accumulate((p1[ord_p] * len(p1) / np.arange(1, len(p1) + 1))[::-1])[::-1]
n_fdr05 = int((fdr < 0.05).sum())
top5_ipf = []
for ch in ord_p[:5]:
    yc = M_all[:, ch]
    _, puc = stats.mannwhitneyu(yc[is_ipf], yc[~is_ipf], alternative="two-sided")
    ost = run_ols(sub_df, yc, include_study=True)
    top5_ipf.append({
        "ch": int(ch), "univ_p": float(puc), "deconf_beta": round(float(B[1, ch]), 4),
        "deconf_p": float(p1[ch]), "deconf_fdr": float(fdr[ch]),
        "with_study_beta": ost["coefs"]["is_ipf"]["beta"], "with_study_p": ost["coefs"]["is_ipf"]["p"],
        "rho_fib": round(float(stats.spearmanr(yc, sub_df["fib_count"].values)[0]), 3),
        "rho_seq": round(float(stats.spearmanr(yc, sub_df["seq_len"].values)[0]), 3),
    })
print(f"[C2] CellFM L{peak_l+1} independent IPF neurons (FDR<0.05): {n_fdr05} | best={top5_ipf[0]}", flush=True)

# ---- C3: 10-class Donor-held-out Classification + W4A4 NVFP4 Block-16 Quantization & Sparse Protection ----
def map_10class(row):
    ct, l3 = str(row["cell_type"]), str(row["ann_level_3"])
    if ct == "CD8-positive, alpha-beta T cell": return "CD8_T"
    if ct == "CD4-positive, alpha-beta T cell": return "CD4_T"
    if ct == "natural killer cell" or l3 == "Innate lymphoid cell NK": return "NK"
    if l3 == "Macrophages": return "Macrophage"
    if l3 == "AT2": return "AT2"
    if l3 == "Basal": return "Basal"
    if l3 == "Multiciliated lineage": return "Multiciliated"
    if l3 == "Fibroblasts": return "Fibroblast"
    if l3 == "EC capillary": return "EC_capillary"
    if l3 == "Monocytes": return "Monocyte"
    return "OTHER"

eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
CLASSES = ["Macrophage", "AT2", "Basal", "Multiciliated", "Fibroblast", "EC_capillary", "Monocyte", "CD8_T", "CD4_T", "NK"]
c2id = {c: i for i, c in enumerate(CLASSES)}
sub10_idx = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[sub10_idx].copy().reset_index(drop=True)
y10 = np.array([c2id[c] for c in df10["cls10"]], dtype=np.int64)

unique_donors = df10.groupby("donor_id", observed=True)["disease"].first().reset_index()
train_d, test_d = set(), set()
for dis, grp in unique_donors.groupby("disease", observed=True):
    ds = list(grp["donor_id"].values)
    rng.shuffle(ds)
    half = len(ds) // 2
    train_d.update(ds[:half])
    test_d.update(ds[half:])

tr_mask = df10["donor_id"].isin(train_d).values
te_mask = df10["donor_id"].isin(test_d).values
tr_orig = sub10_idx[tr_mask]
te_orig = sub10_idx[te_mask]

clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
clf.fit(all_embs[tr_orig], y10[tr_mask])
pred_bf16 = clf.predict(all_embs[te_orig])
acc_bf16 = float((pred_bf16 == y10[te_mask]).mean())
print(f"[C3] CellFM-800M donor-held-out BF16 10-class accuracy = {acc_bf16*100:.2f}% (test={len(te_orig)} cells)", flush=True)

# Exact GPU NVFP4 block-16 fake-quantization for CellFM-800M (all 40 layers FFN o_proj & u_proj/v_proj)
E2M1_T = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)
def nvfp4_block16_q(x):
    # x: (..., K) with K divisible by 16
    orig_shape = x.shape
    xf = x.float().reshape(-1, orig_shape[-1] // 16, 16)
    s = xf.abs().amax(dim=-1, keepdim=True) / 6.0
    s = torch.clamp(s, min=1e-12)
    s_fp8 = s.to(torch.float8_e4m3fn).float()
    norm = xf / torch.clamp(s_fp8, min=1e-12)
    sgn = torch.sign(norm)
    mag = norm.abs()
    idx = (mag.unsqueeze(-1) - E2M1_T).abs().argmin(dim=-1)
    q = sgn * E2M1_T[idx] * s_fp8
    return q.reshape(orig_shape).to(x.dtype)

# Build Hadamard-16 orthogonal matrix
H2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device) / np.sqrt(2.0)
H4 = torch.kron(H2, H2)
H16 = torch.kron(H4, H4).to(torch.bfloat16)

# Pre-save original o_proj weights (BF16) and select unsupervised Top-K per layer on last 6 layers (L35-L40)
late_layers = list(range(34, 40))
top_late = {}
for l in late_layers:
    arr = np.concatenate(layer_cls[l], axis=0)
    top_late[l] = [int(c) for c in np.argsort(-np.abs(arr).mean(axis=0))[:32]]

# Subsample 4,096 test cells for fast full 40-layer NVFP4 sweep (still huge statistical power)
te_sub = te_orig[:4096]
pred_ref_sub = pred_bf16[:4096]
y_sub = y10[te_mask][:4096]
p_ref = np.bincount(pred_ref_sub, minlength=len(CLASSES)).astype(np.float64)
p_ref /= p_ref.sum()

orig_o_fwds = [model.encoder[l].ffn.o_proj.forward for l in range(n_layers)]
orig_u_fwds = [model.encoder[l].ffn.u_proj.forward for l in range(n_layers)]

def run_cellfm_nvfp4(rot_flag=False, protect_map=None):
    # Pre-quantize weights for all 40 layers (u_proj & o_proj)
    for l in range(n_layers):
        for mod, orig_f, is_o in [(model.encoder[l].ffn.u_proj, orig_u_fwds[l], False), (model.encoder[l].ffn.o_proj, orig_o_fwds[l], True)]:
            W = mod.weight.detach()
            b = mod.bias.detach() if mod.bias is not None else None
            if is_o and rot_flag:
                Wr = (W.reshape(W.shape[0], -1, 16) @ H16).reshape(W.shape)
                Wq = nvfp4_block16_q(Wr)
            else:
                Wq = nvfp4_block16_q(W)
            p_chs = protect_map.get(l, []) if (is_o and protect_map) else []
            p_idx = torch.tensor(p_chs, dtype=torch.long, device=device) if p_chs else None
            Wp = W[:, p_chs].t().contiguous() if p_chs else None
            def mk_fwd(wq, bias, rot_on, pidx, wp):
                def fwd(x):
                    if pidx is not None:
                        xp = x.index_select(-1, pidx)
                        xm = x.clone()
                        xm.index_fill_(-1, pidx, 0.0)
                    else:
                        xm = x
                    if rot_on:
                        xr = (xm.reshape(*xm.shape[:-1], -1, 16) @ H16).reshape(xm.shape)
                        xq = nvfp4_block16_q(xr)
                    else:
                        xq = nvfp4_block16_q(xm)
                    out = torch.nn.functional.linear(xq, wq, bias)
                    if pidx is not None:
                        out = out + (xp @ wp)
                    return out
                return fwd
            mod.forward = mk_fwd(Wq, b, (is_o and rot_flag), p_idx, Wp)
    embs_q = forward_cellfm(te_sub, bs=64)
    # Restore
    for l in range(n_layers):
        model.encoder[l].ffn.o_proj.forward = orig_o_fwds[l]
        model.encoder[l].ffn.u_proj.forward = orig_u_fwds[l]
    pq = clf.predict(embs_q)
    p_q = np.bincount(pq, minlength=len(CLASSES)).astype(np.float64)
    p_q /= p_q.sum()
    jsd = float(jensenshannon(p_q, p_ref, base=2.0) ** 2)
    flip = float((pq != pred_ref_sub).mean())
    cos = float(np.mean(np.sum(embs_q * all_embs[te_sub], axis=1) / (np.linalg.norm(embs_q, axis=1) * np.linalg.norm(all_embs[te_sub], axis=1) + 1e-12)))
    diff_pp = (p_q - p_ref) * 100.0
    m_idx = int(np.argmax(np.abs(diff_pp)))
    return {"jsd": jsd, "flip_pct": round(flip * 100, 2), "cos_sim": round(cos, 5), "max_cls": CLASSES[m_idx], "max_pp": round(float(diff_pp[m_idx]), 2)}

c3_res = {"bf16_acc_pct": round(acc_bf16 * 100, 2), "rot_off": {}, "rot_on": {}}
for rf in [False, True]:
    rk = "rot_on" if rf else "rot_off"
    print(f"\n[C3] CellFM-800M W4A4 NVFP4 ({rk}) on {len(te_sub)} HLCA lung cells...", flush=True)
    arms = [
        ("unprot", None),
        ("prot_6ch", {l: top_late[l][:1] for l in late_layers}),
        ("prot_24ch", {l: top_late[l][:4] for l in late_layers}),
        ("prot_96ch", {l: top_late[l][:16] for l in late_layers}),
        ("rand_96ch", {l: [int(x) for x in rng.choice(d_ff, size=16, replace=False)] for l in late_layers}),
    ]
    b_jsd = None
    for aname, pmap in arms:
        r = run_cellfm_nvfp4(rot_flag=rf, protect_map=pmap)
        if aname == "unprot":
            b_jsd = r["jsd"]
        r["jsd_red_pct"] = round(100.0 * (1.0 - r["jsd"] / max(b_jsd, 1e-12)), 2)
        c3_res[rk][aname] = r
        print(f"  [{rk} | {aname:9s}] JSD={r['jsd']:.6f} ({r['jsd_red_pct']:+6.2f}%) | flip={r['flip_pct']:.2f}% | max={r['max_cls']} {r['max_pp']:+.2f}pp | cos={r['cos_sim']}", flush=True)

out = {
    "model": "CellFM-800M (2025 RetNet, Pre-LN, continuous expression)",
    "c1_late_scan": scan_table[32:],
    "c1_peak": peak_rec,
    "c2_ipf_peak_anchor": {"univ_p": float(pu_pk), "ols_no_study": ols_pk_ns, "ols_with_study": ols_pk_st},
    "c2_ipf_indep_fdr05": n_fdr05,
    "c2_ipf_top5": top5_ipf,
    "c3_quant_protection": c3_res,
    "elapsed_sec": round(time.time() - t0, 1),
}
for p in [f"{OUT_DIR}/cellfm_hlca_summary.json", f"{LOCAL_OUT}/cellfm_hlca_summary.json"]:
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
print(f"[CellFM-HLCA ALL DONE] Elapsed {time.time()-t0:.1f}s", flush=True)
