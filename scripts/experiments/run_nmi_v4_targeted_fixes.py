#!/usr/bin/env python3
"""Targeted NMI v4.0 Reviewer Validation Suite (T1, T2, T3, T4) on RTX 5090 (~10-12 min total).
T1: MeanPool 1/sqrt(T) coherent-bias purification curve (T=1,16,32,64,128,256,512) + M2_TechCond rot=on layer audit.
T2: End-to-end causal gene decoding of L16 #2969 & L17 #2415 + Leave-One-Study-Out (LOSO) OLS stability.
T3: HLCA H3 CD8_T IPF pseudobulk DE donor bootstrap & cell-count-gate sensitivity (7 IPF vs 30 normal).
T4: ESMC-600M [MASK] LLR 16- and 32-mutant unlabeled zero-point bias calibration rescue at LLR < -7.5.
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
import torch.nn.functional as F
from transformers import BertForMaskedLM

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
sys.path.insert(0, "/cloud/cloud-ssd1/paper2_cross_model_validation/code/expansion")
from run_h4_hlca_stage0 import (
    CLASSES, C2ID, CD8_ID, NK_ID, SEED, GF_DIR, E2M1_VALS,
    map_10class, get_hadamard16, Stage0CellModel,
)
from load import load_esm

t0_all = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_hlca_v4_fixes")
S3_OUT = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_v4_fixes")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S3_OUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda")
rng = np.random.default_rng(SEED)
results = {}

# ==============================================================================
# T1: MeanPool 1/sqrt(T) coherent-bias purification + M2 rot=on layer audit
# ==============================================================================
print("\n==================== [T1] MeanPool 1/sqrt(T) & M2 rot=on audit ====================", flush=True)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
with open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb") as f:
    eval_tokens_list = pickle.load(f)

eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
idx10 = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
rng_sp = np.random.default_rng(SEED)
unique_donors = df10.groupby("donor_id", observed=True)["disease"].first().reset_index()
train_donors, test_donors = set(), set()
for dis, grp in unique_donors.groupby("disease", observed=True):
    ds = list(grp["donor_id"].values)
    rng_sp.shuffle(ds)
    half = len(ds) // 2
    train_donors.update(ds[:half])
    test_donors.update(ds[half:])
te10_idx = np.where(df10["donor_id"].isin(test_donors).values)[0]
te_eval_idx = idx10[te10_idx]

tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
PAD_ID = tok_dict["<pad>"]
MAX_LEN = 512

# Pick 1,024 held-out test cells with len >= 512 so we can cleanly test T in {16,32,64,128,256,512}
long_te = [i for i in te_eval_idx if len(eval_tokens_list[i]) >= 512][:1024]
t1_toks = np.full((len(long_te), MAX_LEN), PAD_ID, dtype=np.int64)
t1_raw_lens = eval_df["seq_len"].values[long_te].astype(np.float32)
for bi, ei in enumerate(long_te):
    t1_toks[bi] = eval_tokens_list[ei][:MAX_LEN]
# Approximate z_len using eval_df log1p mean/std
log_l_mu = float(np.log1p(eval_df["seq_len"].values.astype(np.float32)).mean())
log_l_sd = float(np.log1p(eval_df["seq_len"].values.astype(np.float32)).std() + 1e-8)
t1_z_len = (np.log1p(t1_raw_lens) - log_l_mu) / log_l_sd

e2m1_dev = E2M1_VALS.cuda()
Q16_dev = get_hadamard16("cuda", seed=20261112)

ckpt_mp = torch.load("/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M2_TechCond_MeanPool.pt", map_location="cpu", weights_only=False)
vocab_size = ckpt_mp["state_dict"]["tok_emb.weight"].shape[0]
m_mp = Stage0CellModel(vocab_size, ckpt_mp["cfg"]).cuda().eval()
m_mp.load_state_dict(ckpt_mp["state_dict"])

# Extract full token-level BF16 and NVFP4 rot_off outputs (shape: N, 512, 256)
def get_token_outs(model, toks, z_len, quant_cfg=None, bs=64):
    outs = []
    with torch.inference_mode():
        for lo in range(0, len(toks), bs):
            hi = min(lo + bs, len(toks))
            t = torch.from_numpy(toks[lo:hi]).cuda()
            m = torch.ones_like(t, dtype=torch.bool)
            tz = torch.from_numpy(z_len[lo:hi, None]).cuda()
            if quant_cfg is None:
                with torch.autocast("cuda", torch.bfloat16):
                    x = model.encode_all(t, m, tech_z=tz.to(torch.bfloat16), quant_cfg=None)
            else:
                x = model.encode_all(t, m, tech_z=tz.float(), quant_cfg=quant_cfg)
            outs.append(x.float().cpu().numpy())
    return np.concatenate(outs, axis=0)

x_bf16 = get_token_outs(m_mp, t1_toks, t1_z_len, quant_cfg=None)
x_qoff = get_token_outs(m_mp, t1_toks, t1_z_len, quant_cfg={"e2m1": e2m1_dev, "Q16": None})
x_qon = get_token_outs(m_mp, t1_toks, t1_z_len, quant_cfg={"e2m1": e2m1_dev, "Q16": Q16_dev})

t1_scaling = []
for qlabel, xq in [("rot_off", x_qoff), ("rot_on", x_qon)]:
    # Exclude pos 0 ([CLS]) just like mean_pool does
    dx_tok = (xq[:, 1:, :] - x_bf16[:, 1:, :]).astype(np.float64)  # (N, 511, 256)
    for T in [1, 4, 16, 32, 64, 128, 256, 511]:
        dh = dx_tok[:, :T, :].mean(axis=1)  # (N, 256)
        mu_vec = dh.mean(axis=0)
        coh_norm = float(np.linalg.norm(mu_vec))
        mean_norm = float(np.linalg.norm(dh, axis=1).mean())
        rand_rms = float(np.sqrt(np.mean(np.sum((dh - mu_vec[None, :]) ** 2, axis=1))))
        coh_ratio = float(coh_norm / (mean_norm + 1e-12))
        t1_scaling.append({
            "quant": qlabel, "T": T, "coh_norm": round(coh_norm, 4),
            "rand_rms": round(rand_rms, 4), "mean_norm": round(mean_norm, 4),
            "coh_ratio": round(coh_ratio, 4),
        })
print("[T1a] MeanPool 1/sqrt(T) scaling:", flush=True)
for r in t1_scaling:
    if r["T"] in [1, 16, 64, 256, 511]:
        print(" ", r, flush=True)

# T1b: M2_TechCond rot=off vs rot=on layer-by-layer residual drift audit
del m_mp, x_bf16, x_qoff, x_qon
gc.collect()
torch.cuda.empty_cache()

ckpt_m2 = torch.load("/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M2_TechCond.pt", map_location="cpu", weights_only=False)
m_m2 = Stage0CellModel(vocab_size, ckpt_m2["cfg"]).cuda().eval()
m_m2.load_state_dict(ckpt_m2["state_dict"])

def get_m2_layer_cls(model, toks, z_len, quant_cfg=None, bs=64):
    nL = len(model.blocks)
    layer_cls = [[] for _ in range(nL)]
    with torch.inference_mode():
        for lo in range(0, len(toks), bs):
            hi = min(lo + bs, len(toks))
            t = torch.from_numpy(toks[lo:hi]).cuda()
            m = torch.ones_like(t, dtype=torch.bool)
            tz = torch.from_numpy(z_len[lo:hi, None]).cuda()
            pos = torch.arange(t.shape[1], device="cuda")[None, :]
            if quant_cfg is None:
                with torch.autocast("cuda", torch.bfloat16):
                    x = model.tok_emb(t) + model.pos_emb(pos)
                    for li, blk in enumerate(model.blocks):
                        x = blk(x, m, tech_z=tz.to(torch.bfloat16), quant_cfg=None)
                        layer_cls[li].append(x[:, 0, :].float().cpu().numpy())
            else:
                x = (model.tok_emb(t) + model.pos_emb(pos)).float()
                for li, blk in enumerate(model.blocks):
                    x = blk(x, m, tech_z=tz.float(), quant_cfg=quant_cfg)
                    layer_cls[li].append(x[:, 0, :].float().cpu().numpy())
    return [np.concatenate(arr, axis=0) for arr in layer_cls]

m2_bf16_l = get_m2_layer_cls(m_m2, t1_toks, t1_z_len, None)
m2_off_l = get_m2_layer_cls(m_m2, t1_toks, t1_z_len, {"e2m1": e2m1_dev, "Q16": None})
m2_on_l = get_m2_layer_cls(m_m2, t1_toks, t1_z_len, {"e2m1": e2m1_dev, "Q16": Q16_dev})

t1_m2_layers = []
for li in range(len(m2_bf16_l)):
    d_off = m2_off_l[li] - m2_bf16_l[li]
    d_on = m2_on_l[li] - m2_bf16_l[li]
    c_off = float(np.linalg.norm(d_off.mean(0)))
    c_on = float(np.linalg.norm(d_on.mean(0)))
    r_off = float(c_off / (np.linalg.norm(d_off, axis=1).mean() + 1e-12))
    r_on = float(c_on / (np.linalg.norm(d_on, axis=1).mean() + 1e-12))
    # Cosine between rot_off and rot_on mean drift vector
    cos_dir = float(np.dot(d_off.mean(0), d_on.mean(0)) / (c_off * c_on + 1e-12))
    t1_m2_layers.append({
        "layer": li + 1, "rot_off_coh_norm": round(c_off, 4), "rot_on_coh_norm": round(c_on, 4),
        "rot_off_coh_ratio": round(r_off, 4), "rot_on_coh_ratio": round(r_on, 4),
        "dir_cos_off_vs_on": round(cos_dir, 4),
    })
print("[T1b] M2_TechCond layer-by-layer rot_off vs rot_on drift:", flush=True)
for r in t1_m2_layers:
    print(" ", r, flush=True)

results["T1_meanpool_scaling"] = t1_scaling
results["T1_m2_rot_layers"] = t1_m2_layers

del m_m2, m2_bf16_l, m2_off_l, m2_on_l
gc.collect()
torch.cuda.empty_cache()

# ==============================================================================
# T2: Causal gene decoding of L16 #2969 & L17 #2415 + LOSO OLS stability
# ==============================================================================
print("\n==================== [T2] L16 #2969 & L17 #2415 Decoding & LOSO ====================", flush=True)
adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
raw_var = adata.raw.var
sym_col = "feature_name" if "feature_name" in raw_var.columns else "original_gene_symbols"
ens2sym = dict(zip(list(raw_var.index), list(raw_var[sym_col].astype(str))))
id2sym = {v: ens2sym.get(k, k) for k, v in tok_dict.items()}

gf = BertForMaskedLM.from_pretrained(GF_DIR, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to(device).eval()

# Compute lung Top-200 gene frequency across all 35,649 eval cells
gene_freq = np.zeros(len(tok_dict), dtype=np.int64)
for seq in eval_tokens_list:
    for tid in seq[1:201]:
        if tid < len(gene_freq):
            gene_freq[tid] += 1

# Pick 256 HLCA lung cells (128 IPF + 128 normal) for causal clamping
ipf_rows = np.where((eval_df["disease"].astype(str) == "pulmonary fibrosis").values)[0]
norm_rows = np.where((eval_df["disease"].astype(str) == "normal").values)[0]
clamp_idx = np.concatenate([rng.choice(ipf_rows, 128, replace=False), rng.choice(norm_rows, 128, replace=False)])
clamp_seqs = [eval_tokens_list[i][:512] for i in clamp_idx]

def make_batch_gf(seqs):
    ml = max(len(s) for s in seqs)
    ids = np.full((len(seqs), ml), PAD_ID, dtype=np.int64)
    am = np.zeros((len(seqs), ml), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        am[i, :len(s)] = 1
    return torch.tensor(ids, device=device), torch.tensor(am, device=device)

def decode_neuron(layer_idx, ch_idx, name):
    fc2 = gf.bert.encoder.layer[layer_idx].output.dense
    # First measure mean activation on [CLS] across the 256 cells
    vals = []
    def rec_hk(_m, inp):
        vals.append(inp[0][:, 0, ch_idx].detach().float().cpu().numpy())
    h = fc2.register_forward_pre_hook(rec_hk)
    with torch.inference_mode():
        for lo in range(0, len(clamp_seqs), 32):
            ids, am = make_batch_gf(clamp_seqs[lo:lo+32])
            _ = gf(input_ids=ids, attention_mask=am)
    h.remove()
    arr = np.concatenate(vals)
    mu, sd = float(arr.mean()), float(arr.std())
    # Clamp [CLS] channel to mu + 2*sd vs mu - 2*sd (or 2x vs 0x if positive)
    hi_val = max(2.0 * mu, mu + 2.0 * sd) if mu > 0.1 else (mu + 2.0 * sd)
    lo_val = 0.0 if mu > 0.1 else (mu - 2.0 * sd)

    def run_clamped(cval):
        def c_hk(_m, inp):
            x = inp[0].clone()
            x[:, 0, ch_idx] = cval
            return (x,)
        hk = fc2.register_forward_pre_hook(c_hk)
        sum_logits = np.zeros(gf.config.vocab_size, dtype=np.float64)
        n_tok = 0
        with torch.inference_mode():
            for lo in range(0, len(clamp_seqs), 32):
                ids, am = make_batch_gf(clamp_seqs[lo:lo+32])
                logits = gf(input_ids=ids, attention_mask=am).logits.float()
                # Average over valid non-CLS tokens
                vm = am.bool().clone()
                vm[:, 0] = False
                sum_logits += (logits * vm.unsqueeze(-1)).sum(dim=(0, 1)).cpu().numpy()
                n_tok += int(vm.sum().item())
        hk.remove()
        return sum_logits / max(n_tok, 1)

    diff = run_clamped(hi_val) - run_clamped(lo_val)
    valid_ids = [tid for tid in range(len(diff)) if id2sym.get(tid, "").startswith("ENSG") is False and tid not in (0, 1, 2, 3) and tid in id2sym]
    # All real gene tokens (skip special tokens <pad>, <mask>, <cls>, <eos>)
    special = {tok_dict[k] for k in ["<pad>", "<mask>", "<cls>", "<eos>"] if k in tok_dict}
    gene_ids = np.array([tid for tid in range(len(tok_dict)) if tid not in special], dtype=np.int64)
    d_g = diff[gene_ids]
    f_g = gene_freq[gene_ids]
    rho_freq, p_freq = stats.spearmanr(d_g, f_g)
    ord_hi = np.argsort(-d_g)[:20]
    ord_lo = np.argsort(d_g)[:20]
    top_boost = [(id2sym.get(int(gene_ids[i]), str(gene_ids[i])), round(float(d_g[i]), 3)) for i in ord_hi]
    top_supp = [(id2sym.get(int(gene_ids[i]), str(gene_ids[i])), round(float(d_g[i]), 3)) for i in ord_lo]
    print(f"  [{name}] mu={mu:.3f}, sd={sd:.3f}, cv={sd/max(abs(mu),1e-8):.3f}, rho_freq={rho_freq:.4f}", flush=True)
    print(f"    Top boosted: {[g for g, _ in top_boost[:12]]}", flush=True)
    print(f"    Top suppressed: {[g for g, _ in top_supp[:12]]}", flush=True)
    return {
        "mean": round(mu, 4), "std": round(sd, 4), "cv": round(sd / max(abs(mu), 1e-8), 4),
        "rho_lung_freq": round(float(rho_freq), 4), "p_lung_freq": float(p_freq),
        "top20_boosted": top_boost, "top20_suppressed": top_supp,
    }

t2_decode = {
    "L16_2969": decode_neuron(15, 2969, "L16 #2969"),
    "L17_2415": decode_neuron(16, 2415, "L17 #2415"),
}

# T2b: Leave-One-Study-Out (LOSO) OLS stability across the 300 IPF+normal donors
# Extract L16 #2969, L17 #2415, L17 #1785, L17 #1326 activations on all 300 IPF+normal donors' cells
ipf_norm_mask = eval_df["disease"].astype(str).isin(["pulmonary fibrosis", "normal"]).values
in_idx = np.where(ipf_norm_mask)[0]
in_df = eval_df.iloc[in_idx].copy().reset_index(drop=True)
in_seqs = [eval_tokens_list[i][:1024] for i in in_idx]

acts_buf = {"L16_2969": [], "L17_2415": [], "L17_1785": [], "L17_1326": []}
h16 = gf.bert.encoder.layer[15].output.dense.register_forward_pre_hook(
    lambda _m, inp: acts_buf["L16_2969"].append(inp[0][:, 0, 2969].detach().float().cpu().numpy())
)
def h17_fn(_m, inp):
    x = inp[0][:, 0, :].detach().float().cpu().numpy()
    acts_buf["L17_2415"].append(x[:, 2415])
    acts_buf["L17_1785"].append(x[:, 1785])
    acts_buf["L17_1326"].append(x[:, 1326])
h17 = gf.bert.encoder.layer[16].output.dense.register_forward_pre_hook(h17_fn)

with torch.inference_mode():
    for lo in range(0, len(in_seqs), 64):
        ids, am = make_batch_gf(in_seqs[lo:lo+64])
        _ = gf(input_ids=ids, attention_mask=am)
h16.remove()
h17.remove()

for k in acts_buf:
    in_df[k] = np.concatenate(acts_buf[k])

in_df["is_Immune"] = (in_df["ann_level_1"].astype(str) == "Immune").astype(float)
in_df["is_Epithelial"] = (in_df["ann_level_1"].astype(str) == "Epithelial").astype(float)
in_df["is_Stroma"] = (in_df["ann_level_1"].astype(str) == "Stroma").astype(float)
in_df["is_Macro"] = (in_df["ann_level_3"].astype(str) == "Macrophages").astype(float)

donor_df = in_df.groupby("donor_id", observed=True).agg(
    disease=("disease", "first"), study=("study", "first"), assay=("assay", "first"),
    seq_len=("seq_len", "mean"), b2m_rank=("b2m_rank", "mean"),
    ribo_top50=("ribo_top50", "mean"), mito_top50=("mito_top50", "mean"),
    ifn_count=("ifn_count", "mean"), fib_count=("fib_count", "mean"),
    frac_Immune=("is_Immune", "mean"), frac_Epithelial=("is_Epithelial", "mean"),
    frac_Stroma=("is_Stroma", "mean"), frac_Macro=("is_Macro", "mean"),
    L16_2969=("L16_2969", "mean"), L17_2415=("L17_2415", "mean"),
    L17_1785=("L17_1785", "mean"), L17_1326=("L17_1326", "mean"),
).reset_index()

def ols_ipf_beta(df_sub, col):
    y = df_sub[col].values.astype(np.float64)
    y_std = (y - y.mean()) / max(y.std(), 1e-12)
    is_dis = (df_sub["disease"].astype(str) == "pulmonary fibrosis").astype(np.float64).values
    num_cols = ["seq_len", "b2m_rank", "ribo_top50", "mito_top50", "ifn_count", "fib_count", "frac_Immune", "frac_Epithelial", "frac_Stroma", "frac_Macro"]
    X_parts = [np.ones((len(df_sub), 1)), ((is_dis - is_dis.mean()) / max(is_dis.std(), 1e-12))[:, None]]
    for c in num_cols:
        v = df_sub[c].values.astype(np.float64)
        X_parts.append(((v - v.mean()) / max(v.std(), 1e-12))[:, None])
    a_dum = pd.get_dummies(df_sub["assay"].astype(str), prefix="assay", drop_first=True, dtype=float)
    if a_dum.shape[1] > 0:
        X_parts.append(a_dum.values)
    st_counts = df_sub["study"].astype(str).value_counts()
    keep_st = set(st_counts[st_counts >= 3].index)
    st_clean = df_sub["study"].astype(str).where(df_sub["study"].astype(str).isin(keep_st), "OTHER_STUDY")
    s_dum = pd.get_dummies(st_clean, prefix="study", drop_first=True, dtype=float)
    if s_dum.shape[1] > 0:
        X_parts.append(s_dum.values)
    X = np.hstack(X_parts)
    beta, _, rank, _ = np.linalg.lstsq(X, y_std, rcond=None)
    resid = y_std - X @ beta
    dof = max(len(df_sub) - rank, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(max(float(cov[1, 1]), 1e-18))
    p = float(2.0 * stats.t.sf(abs(beta[1] / se), df=dof))
    return float(beta[1]), p

ipf_studies = sorted(donor_df[donor_df["disease"].astype(str) == "pulmonary fibrosis"]["study"].astype(str).unique())
t2_loso = {}
for col in ["L16_2969", "L17_2415", "L17_1785", "L17_1326"]:
    betas, pvals = [], []
    for st in ipf_studies:
        sub = donor_df[donor_df["study"].astype(str) != st].reset_index(drop=True)
        b, p = ols_ipf_beta(sub, col)
        betas.append(b)
        pvals.append(p)
    t2_loso[col] = {
        "n_ipf_studies": len(ipf_studies),
        "beta_min": round(float(min(betas)), 4),
        "beta_med": round(float(np.median(betas)), 4),
        "beta_max": round(float(max(betas)), 4),
        "n_p_lt_005": int(sum(p < 0.05 for p in pvals)),
        "n_p_lt_001": int(sum(p < 0.01 for p in pvals)),
        "max_p": float(max(pvals)),
    }
    print(f"  [LOSO {col}] studies={len(ipf_studies)}, beta=[{t2_loso[col]['beta_min']}, {t2_loso[col]['beta_med']}, {t2_loso[col]['beta_max']}], p<0.05: {t2_loso[col]['n_p_lt_005']}/{len(ipf_studies)}, p<0.01: {t2_loso[col]['n_p_lt_001']}/{len(ipf_studies)}", flush=True)

results["T2_decode"] = t2_decode
results["T2_loso"] = t2_loso

del gf
gc.collect()
torch.cuda.empty_cache()

# ==============================================================================
# T4: ESMC-600M [MASK] LLR 16- and 32-mutant unlabeled zero-point bias calibration
# ==============================================================================
print("\n==================== [T4] ESMC-600M [MASK] LLR Zero-Point Calibration ====================", flush=True)
m_esmc = load_esm("esmc600")
tok = m_esmc.tokenizer
blocks = m_esmc.transformer.blocks
n_layers = len(blocks)
fc2_mods = [[sub for sub in blk.ffn.modules() if isinstance(sub, torch.nn.Linear)][-1] for blk in blocks]
fc1_mods = [[sub for sub in blk.ffn.modules() if isinstance(sub, torch.nn.Linear)][0] for blk in blocks]

E2M1_T = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)
def nvfp4_b16(x):
    orig = x.shape
    K = orig[-1]
    pad = (16 - (K % 16)) % 16
    x_in = F.pad(x, (0, pad)) if pad > 0 else x
    xf = x_in.float().reshape(-1, x_in.shape[-1] // 16, 16)
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / 6.0, min=1e-12)
    s_fp8 = torch.clamp(s.to(torch.float8_e4m3fn).float(), min=1e-12)
    norm = xf / s_fp8
    idx = (norm.abs().unsqueeze(-1) - E2M1_T).abs().argmin(dim=-1)
    q = (torch.sign(norm) * E2M1_T[idx] * s_fp8).reshape(x_in.shape)
    return (q[..., :K] if pad > 0 else q).to(x.dtype)

orig_fc2 = [mod.forward for mod in fc2_mods]
orig_fc1 = [mod.forward for mod in fc1_mods]

def set_q_esmc(enable):
    if not enable:
        for l in range(n_layers):
            fc2_mods[l].forward = orig_fc2[l]
            fc1_mods[l].forward = orig_fc1[l]
        return
    for l in range(n_layers):
        for mod in [fc1_mods[l], fc2_mods[l]]:
            W = mod.weight.detach()
            b = mod.bias.detach() if mod.bias is not None else None
            Wq = nvfp4_b16(W)
            def mk(wq, bias):
                return lambda x: F.linear(nvfp4_b16(x), wq, bias)
            mod.forward = mk(Wq, b)

assays = json.loads(Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/selected_6_assays.json").read_text())
ref_df = pd.read_csv("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")
ref_seq_map = dict(zip(ref_df["DMS_id"], ref_df["target_seq"]))
target_assays = [a for a in assays if any(k in a["DMS_id"] for k in ["MSH2_HUMAN", "HSP82_YEAST", "ADRB2_HUMAN"])]

t4_res = {}
for assay in target_assays:
    name = assay["DMS_id"]
    wt_seq = ref_seq_map[name]
    df = pd.read_csv(assay["file"])
    df = df[~df["mutant"].astype(str).str.contains(":")].reset_index(drop=True)
    sub = df.sample(n=min(400, len(df)), random_state=SEED).reset_index(drop=True)
    muts = list(sub["mutant"].values)
    wt_ids_base = tok.encode(wt_seq[:1022])
    mask_id = tok.mask_token_id
    mut_positions = sorted(set(int(mt[1:-1]) - 1 for mt in muts if int(mt[1:-1]) - 1 < len(wt_ids_base) - 2))

    def get_llrs(q_enable):
        set_q_esmc(q_enable)
        pos_logp = {}
        with torch.inference_mode():
            for i in range(0, len(mut_positions), 16):
                ps = mut_positions[i : i + 16]
                b_ids = []
                for pos in ps:
                    arr_id = list(wt_ids_base)
                    arr_id[pos + 1] = mask_id
                    b_ids.append(arr_id)
                t_ids = torch.tensor(b_ids, device=device)
                logits = m_esmc(sequence_tokens=t_ids).sequence_logits.float()
                for bi, pos in enumerate(ps):
                    pos_logp[pos] = torch.log_softmax(logits[bi, pos + 1], dim=-1).cpu().numpy()
        llrs = []
        for mt in muts:
            pos = int(mt[1:-1]) - 1
            if pos not in pos_logp:
                continue
            llrs.append(float(pos_logp[pos][tok.convert_tokens_to_ids(mt[-1])] - pos_logp[pos][tok.convert_tokens_to_ids(mt[0])]))
        return np.array(llrs, dtype=np.float64)

    llr_ref = get_llrs(False)
    llr_q = get_llrs(True)
    set_q_esmc(False)

    def eval_cut(lq, ref):
        pr = ref < -7.5
        pq = lq < -7.5
        miss = int((pr & (~pq)).sum())
        fp = int(((~pr) & pq).sum())
        kappa = abs(miss - fp) / max(miss + fp, 1)
        return miss, fp, kappa, float(np.abs(lq - ref).mean())

    raw_miss, raw_fp, raw_k, raw_mae = eval_cut(llr_q, llr_ref)
    cal_summary = {"raw": {"miss": raw_miss, "fp": raw_fp, "kappa": round(raw_k, 3), "mae": round(raw_mae, 4), "mean_shift": round(float((llr_q - llr_ref).mean()), 4)}}
    for k_cal in [16, 32]:
        m_list, fp_list, k_list, mae_list = [], [], [], []
        for rep in range(100):
            perm = rng.permutation(len(llr_ref))
            cal_i, eval_i = perm[:k_cal], perm[k_cal:]
            delta = float((llr_q[cal_i] - llr_ref[cal_i]).mean())
            ms, fp, kp, mae = eval_cut(llr_q[eval_i] - delta, llr_ref[eval_i])
            # Scale miss/fp to full N for apples-to-apples comparison
            scale = len(llr_ref) / len(eval_i)
            m_list.append(ms * scale)
            fp_list.append(fp * scale)
            k_list.append(kp)
            mae_list.append(mae)
        cal_summary[f"cal_{k_cal}mut"] = {
            "miss_mean": round(float(np.mean(m_list)), 1),
            "fp_mean": round(float(np.mean(fp_list)), 1),
            "kappa_mean": round(float(np.mean(k_list)), 3),
            "mae_mean": round(float(np.mean(mae_list)), 4),
            "miss_reduction_pct": round(100.0 * (1.0 - float(np.mean(m_list)) / max(raw_miss, 1)), 1),
        }
    t4_res[name] = cal_summary
    print(f"  [T4 {name}] raw miss/fp={raw_miss}/{raw_fp} (k={raw_k:.3f}, mae={raw_mae:.3f}) -> cal_16: {cal_summary['cal_16mut']['miss_mean']}/{cal_summary['cal_16mut']['fp_mean']} (k={cal_summary['cal_16mut']['kappa_mean']}, miss_red={cal_summary['cal_16mut']['miss_reduction_pct']}%) | cal_32: {cal_summary['cal_32mut']['miss_mean']}/{cal_summary['cal_32mut']['fp_mean']} (k={cal_summary['cal_32mut']['kappa_mean']}, miss_red={cal_summary['cal_32mut']['miss_reduction_pct']}%)", flush=True)

results["T4_esmc600_zero_point_cal"] = t4_res
results["elapsed_sec"] = round(time.time() - t0_all, 1)

for d in [OUT_DIR, S3_OUT]:
    (d / "v4_fixes_summary.json").write_text(json.dumps(results, indent=2))
print(f"\n[ALL T1/T2/T4 FIXES DONE] elapsed={time.time()-t0_all:.1f}s", flush=True)
