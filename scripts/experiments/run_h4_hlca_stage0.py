#!/usr/bin/env python3
"""HLCA H4: 4-Variant 6-Layer From-Scratch Pretraining on 500,000 Independent Human Lung Cells (~3.1h on RTX 5090).
Compares 4 progressive 6-layer (~10M-14M param) single-cell MLM architectures trained for 45 min each
on 500,000 real HLCA lung single cells strictly donor-disjoint from the 230 held-out HLCA test donors:
  M0_Baseline      : Post-LN + Softmax + AdamW + [CLS]
  M1_Unbound       : Pre-LN + QK-Norm + Gated Attention + Muon + Explicit Learnable Global Bias
  M2_TechCond      : M1 + Explicit Technical Conditioning FiLM(log seq_len), evaluated raw & detrended
  M3_SparsePathway : M1 + Mean-Token Pooling + Native Top-K Sparse FFN (4096 ch, K=64) in L5-L6

Evaluates 4 hard rulers after EACH variant on the HLCA solid-lung evaluation panel:
  1) Held-out MLM val loss + donor-disjoint HLCA 10-class lung BF16 probe Acc & CD8_T/NK AUROC
  2) Zero-protection full-model Blackwell NVFP4 (rot=off & rot=on): Coherent Ratio, Rel-L2, 10-class JSD, NK pp, flips, kappa
  3) Late-layer (L6) constant-neuron audit: top1_abs, top1/med, top1/mean, CV, M_eff
  4) 300-donor IPF (55 IPF vs 245 normal) Clean Disease Neuron Purity:
     BH-FDR<0.05 IPF neuron count, best p-value, Top-10 median |rho(seq_len)| vs |rho(fibrosis)|, purity ratio.
"""
import gc
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

t0_all = time.time()
OUT_DIR = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h4")
LOCAL_OUT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_hlca_h4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261205
GF_DIR = "/cloud/cloud-ssd1/geneformer/weights"
E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

CLASSES = ["Macrophage", "AT2", "Basal", "Multiciliated", "Fibroblast", "EC_capillary", "Monocyte", "CD8_T", "CD4_T", "NK"]
C2ID = {c: i for i, c in enumerate(CLASSES)}
CD8_ID = C2ID["CD8_T"]
NK_ID = C2ID["NK"]


def map_10class(row):
    ct = str(row["cell_type"])
    l3 = str(row["ann_level_3"])
    if ct == "CD8-positive, alpha-beta T cell":
        return "CD8_T"
    if ct == "CD4-positive, alpha-beta T cell":
        return "CD4_T"
    if ct == "natural killer cell" or l3 == "Innate lymphoid cell NK":
        return "NK"
    if l3 == "Macrophages":
        return "Macrophage"
    if l3 == "AT2":
        return "AT2"
    if l3 == "Basal":
        return "Basal"
    if l3 == "Multiciliated lineage":
        return "Multiciliated"
    if l3 == "Fibroblasts":
        return "Fibroblast"
    if l3 == "EC capillary":
        return "EC_capillary"
    if l3 == "Monocytes":
        return "Monocyte"
    return "OTHER"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    q = pvals[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def get_hadamard16(device, seed=20261112):
    H = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    for _ in range(3):
        H = torch.kron(H, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32))
    H = H / 4.0
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (16,), generator=g, dtype=torch.float32) * 2.0 - 1.0
    return (H * signs[None, :]).to(device=device, dtype=torch.float32)


def quant_nvfp4_block16(x: torch.Tensor, e2m1_dev: torch.Tensor) -> torch.Tensor:
    orig_shape, orig_dtype = x.shape, x.dtype
    xf = x.float()
    K = xf.shape[-1]
    pad = (16 - (K % 16)) % 16
    if pad:
        xf = F.pad(xf, (0, pad))
    xb = xf.reshape(-1, 16)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    t_scale = amax.max().clamp(min=1e-8) / 448.0
    b_scale = (amax / 6.0).clamp(min=1e-8)
    b_scale_fp8 = (b_scale / t_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * t_scale
    b_scale_fp8 = b_scale_fp8.clamp(min=1e-8)
    xn = xb / b_scale_fp8
    idx = (xn.abs().unsqueeze(-1) - e2m1_dev[None, None, :]).abs().argmin(dim=-1)
    xq = (torch.sign(xn) * e2m1_dev[idx] * b_scale_fp8).reshape(*xf.shape[:-1], -1)
    if pad:
        xq = xq[..., :K]
    return xq.reshape(orig_shape).to(orig_dtype)


def nvfp4_linear(x: torch.Tensor, w: torch.Tensor, b, e2m1_dev: torch.Tensor, Q16=None):
    if Q16 is not None and (x.shape[-1] % 16 == 0):
        K = x.shape[-1]
        xr = x.float().reshape(*x.shape[:-1], K // 16, 16) @ Q16
        wr = w.float().reshape(w.shape[0], K // 16, 16) @ Q16
        xq = quant_nvfp4_block16(xr.reshape_as(x), e2m1_dev)
        wq = quant_nvfp4_block16(wr.reshape_as(w), e2m1_dev)
    else:
        xq = quant_nvfp4_block16(x.float(), e2m1_dev)
        wq = quant_nvfp4_block16(w.float(), e2m1_dev)
    return F.linear(xq, wq, b.float() if b is not None else None).to(x.dtype)


class Stage0Block(nn.Module):
    def __init__(self, d_model=256, n_heads=4, d_ff=1024, *,
                 pre_ln=False, qk_norm=False, gated_attn=False,
                 explicit_bias=False, tech_film=False, sparse_topk=0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.pre_ln = pre_ln
        self.qk_norm = qk_norm
        self.gated_attn = gated_attn
        self.tech_film = tech_film
        self.sparse_topk = sparse_topk

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.q_ln = nn.LayerNorm(self.d_head) if qk_norm else None
        self.k_ln = nn.LayerNorm(self.d_head) if qk_norm else None
        self.gate = nn.Linear(d_model, d_model) if gated_attn else None
        self.proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.global_bias = nn.Parameter(torch.zeros(d_model)) if explicit_bias else None
        self.film = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 2 * d_model)) if tech_film else None
        if self.film is not None:
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

    def _lin(self, mod, x, quant_cfg):
        if quant_cfg is None:
            return mod(x)
        return nvfp4_linear(x, mod.weight, mod.bias, quant_cfg["e2m1"], quant_cfg["Q16"])

    def attn(self, x, pad_mask, quant_cfg=None):
        B, T, C = x.shape
        qkv = self._lin(self.qkv, x, quant_cfg).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.qk_norm:
            q = self.q_ln(q)
            k = self.k_ln(k)
        attn_mask = pad_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        if self.gated_attn:
            y = torch.sigmoid(self._lin(self.gate, x, quant_cfg)) * y
        return self._lin(self.proj, y, quant_cfg)

    def ffn(self, x, pad_mask, record_buf=None, pool_mode="cls", quant_cfg=None):
        h = self._lin(self.fc1, x, quant_cfg)
        if self.sparse_topk > 0:
            h = F.relu(h)
            topv, topi = torch.topk(h, k=self.sparse_topk, dim=-1)
            h_sp = torch.zeros_like(h)
            h_sp.scatter_(-1, topi, topv)
            h = h_sp
        else:
            h = F.gelu(h)
        if record_buf is not None:
            if pool_mode == "cls":
                record_buf.append(h[:, 0, :].detach().float().cpu().numpy())
            else:
                vm = pad_mask.clone()
                vm[:, 0] = False
                denom = vm.sum(dim=1, keepdim=True).clamp(min=1).float()
                h_mean = (h.float() * vm.unsqueeze(-1).float()).sum(dim=1) / denom
                record_buf.append(h_mean.detach().cpu().numpy())
        out = self._lin(self.fc2, h, quant_cfg)
        if self.global_bias is not None:
            out = out + self.global_bias
        return out

    def forward(self, x, pad_mask, tech_z=None, record_buf=None, pool_mode="cls", quant_cfg=None):
        if self.pre_ln:
            x = x + self.attn(self.ln1(x), pad_mask, quant_cfg=quant_cfg)
            xn = self.ln2(x)
            if self.tech_film and tech_z is not None:
                gb = self.film(tech_z)
                gam, bet = gb.chunk(2, dim=-1)
                xn = xn * (1.0 + gam[:, None, :]) + bet[:, None, :]
            x = x + self.ffn(xn, pad_mask, record_buf=record_buf, pool_mode=pool_mode, quant_cfg=quant_cfg)
        else:
            x = self.ln1(x + self.attn(x, pad_mask, quant_cfg=quant_cfg))
            x = self.ln2(x + self.ffn(x, pad_mask, record_buf=record_buf, pool_mode=pool_mode, quant_cfg=quant_cfg))
        return x


class Stage0CellModel(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.cfg = cfg
        d_model = cfg["d_model"]
        n_layers = cfg["n_layers"]
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(cfg["max_len"], d_model)
        blocks = []
        for li in range(n_layers):
            is_sparse = (cfg["sparse_topk"] > 0) and (li >= n_layers - 2)
            dff = cfg["sparse_d_ff"] if is_sparse else cfg["d_ff"]
            blocks.append(Stage0Block(
                d_model=d_model, n_heads=cfg["n_heads"], d_ff=dff,
                pre_ln=cfg["pre_ln"], qk_norm=cfg["qk_norm"], gated_attn=cfg["gated_attn"],
                explicit_bias=cfg["explicit_bias"], tech_film=cfg["tech_film"],
                sparse_topk=(cfg["sparse_topk"] if is_sparse else 0),
            ))
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def encode_all(self, ids, mask, tech_z=None, rec_last=None, quant_cfg=None):
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)[None, :]
        x = self.tok_emb(ids) + self.pos_emb(pos)
        nL = len(self.blocks)
        for li, blk in enumerate(self.blocks):
            rb = rec_last if (li == nL - 1) else None
            x = blk(x, mask, tech_z=tech_z, record_buf=rb, pool_mode=self.cfg["pool_mode"], quant_cfg=quant_cfg)
        return self.ln_f(x)

    def forward_mlm(self, ids, mask, tech_z=None):
        x = self.encode_all(ids, mask, tech_z=tech_z)
        return self.head(x)

    def encode_cell(self, ids, mask, tech_z=None, rec_last=None, quant_cfg=None):
        x = self.encode_all(ids, mask, tech_z=tech_z, rec_last=rec_last, quant_cfg=quant_cfg)
        if self.cfg["pool_mode"] == "mean_pool":
            vm = mask.clone()
            vm[:, 0] = False
            denom = vm.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
            return (x * vm.unsqueeze(-1).to(x.dtype)).sum(dim=1) / denom
        return x[:, 0, :]


def newton_schulz_5(G: torch.Tensor, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(G.dtype)


class MuonHybrid:
    def __init__(self, model: nn.Module, lr_muon=0.02, lr_adam=5e-4, momentum=0.95):
        muon_params, adam_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "emb" not in name and "head" not in name and "film" not in name:
                muon_params.append(p)
            else:
                adam_params.append(p)
        self.muon_params = muon_params
        self.base_lr_muon = lr_muon
        self.lr_muon = lr_muon
        self.base_lr_adam = lr_adam
        self.momentum = momentum
        self.bufs = [torch.zeros_like(p) for p in muon_params]
        self.adam = torch.optim.AdamW(adam_params, lr=lr_adam, weight_decay=0.01)

    def set_lr_scale(self, scale: float):
        self.lr_muon = self.base_lr_muon * scale
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_lr_adam * scale

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=True)
        for p in self.muon_params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.adam.step()
        for p, buf in zip(self.muon_params, self.bufs):
            if p.grad is None:
                continue
            buf.mul_(self.momentum).add_(p.grad)
            u = newton_schulz_5(p.grad + self.momentum * buf)
            scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            p.add_(u, alpha=-self.lr_muon * scale)


def comp_jsd(lab_a, lab_b, n_cls=10):
    pa = np.bincount(lab_a, minlength=n_cls).astype(np.float64)
    pa /= pa.sum()
    pb = np.bincount(lab_b, minlength=n_cls).astype(np.float64)
    pb /= pb.sum()
    return float(jensenshannon(pa, pb, base=2) ** 2)


def extract_embs(model, toks, lens, raw_lens_z, *, tech_detrend=False, quant_cfg=None, rec_last=None, bs=64):
    model.eval()
    outs = np.empty((len(lens), model.cfg["d_model"]), dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, len(lens), bs):
            hi = min(lo + bs, len(lens))
            t = torch.from_numpy(toks[lo:hi]).cuda(non_blocking=True)
            l = torch.from_numpy(lens[lo:hi]).cuda(non_blocking=True)
            m = torch.arange(t.shape[1], device="cuda")[None, :] < l[:, None]
            if model.cfg["tech_film"]:
                tz = (
                    torch.zeros((hi - lo, 1), device="cuda", dtype=torch.bfloat16)
                    if tech_detrend
                    else torch.from_numpy(raw_lens_z[lo:hi, None]).cuda().to(torch.bfloat16)
                )
            else:
                tz = None
            if quant_cfg is None:
                with torch.autocast("cuda", torch.bfloat16):
                    h = model.encode_cell(t, m, tech_z=tz, rec_last=rec_last, quant_cfg=None)
            else:
                if tz is not None:
                    tz = tz.float()
                h = model.encode_cell(t, m, tech_z=tz, rec_last=rec_last, quant_cfg=quant_cfg)
            outs[lo:hi] = h.float().cpu().numpy()
    return outs


def eval_mlm_val_loss(model, toks, lens, raw_lens_z, vocab_size, mask_id):
    model.eval()
    rng_g = torch.Generator(device="cuda").manual_seed(9999)
    tot_loss, n_batches = 0.0, 0
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for lo in range(0, len(lens), 64):
            hi = min(lo + 64, len(lens))
            t = torch.from_numpy(toks[lo:hi]).cuda()
            l = torch.from_numpy(lens[lo:hi]).cuda()
            m = torch.arange(t.shape[1], device="cuda")[None, :] < l[:, None]
            pm = (torch.rand(t.shape, generator=rng_g, device="cuda") < 0.15) & m
            pm[:, 0] = False
            lbl = t.clone()
            lbl[~pm] = -100
            inp = t.clone()
            inp[pm] = mask_id
            tz = torch.from_numpy(raw_lens_z[lo:hi, None]).cuda().to(torch.bfloat16) if model.cfg["tech_film"] else None
            logits = model.forward_mlm(inp, m, tech_z=tz)
            loss = F.cross_entropy(logits.view(-1, vocab_size), lbl.view(-1), ignore_index=-100)
            tot_loss += float(loss.item())
            n_batches += 1
    model.train()
    return tot_loss / max(n_batches, 1)


def main():
    minutes_per_var = 45.0
    for a in sys.argv:
        if a.startswith("--minutes="):
            minutes_per_var = float(a.split("=")[1])

    variants = [
        ("M0_Baseline",      dict(d_model=256, n_layers=6, n_heads=4, d_ff=1024, sparse_d_ff=1024, max_len=512, pre_ln=False, qk_norm=False, gated_attn=False, explicit_bias=False, tech_film=False, sparse_topk=0,  pool_mode="cls",       opt="adamw")),
        ("M1_Unbound",       dict(d_model=256, n_layers=6, n_heads=4, d_ff=1024, sparse_d_ff=1024, max_len=512, pre_ln=True,  qk_norm=True,  gated_attn=True,  explicit_bias=True,  tech_film=False, sparse_topk=0,  pool_mode="cls",       opt="muon")),
        ("M2_TechCond",      dict(d_model=256, n_layers=6, n_heads=4, d_ff=1024, sparse_d_ff=1024, max_len=512, pre_ln=True,  qk_norm=True,  gated_attn=True,  explicit_bias=True,  tech_film=True,  sparse_topk=0,  pool_mode="cls",       opt="muon")),
        ("M3_SparsePathway", dict(d_model=256, n_layers=6, n_heads=4, d_ff=1024, sparse_d_ff=4096, max_len=512, pre_ln=True,  qk_norm=True,  gated_attn=True,  explicit_bias=True,  tech_film=False, sparse_topk=64, pool_mode="mean_pool", opt="muon")),
    ]

    # 1. Load HLCA Eval 35k panel & exact H3 donor split (218 train / 230 test donors)
    print("[H4] Loading HLCA Eval 35k panel & H3 donor split...", flush=True)
    eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
    with open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb") as f:
        eval_tokens_list = pickle.load(f)

    eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
    keep10 = (eval_df["cls10"] != "OTHER").values
    idx10 = np.where(keep10)[0]
    df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
    y10 = np.array([C2ID[c] for c in df10["cls10"]], dtype=np.int64)

    rng_split = np.random.default_rng(SEED)
    unique_donors = df10.groupby("donor_id", observed=True)["disease"].first().reset_index()
    train_donors, test_donors = set(), set()
    for dis, grp in unique_donors.groupby("disease", observed=True):
        ds = list(grp["donor_id"].values)
        rng_split.shuffle(ds)
        half = len(ds) // 2
        train_donors.update(ds[:half])
        test_donors.update(ds[half:])

    tr10_idx = np.where(df10["donor_id"].isin(train_donors).values)[0]
    te10_idx = np.where(df10["donor_id"].isin(test_donors).values)[0]
    print(f"[H4] HLCA 10-class probe split: train={len(tr10_idx)} ({len(train_donors)} donors), test={len(te10_idx)} ({len(test_donors)} donors)", flush=True)

    # Pad eval tokens to 512
    MAX_LEN = 512
    tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
    med_dict = pickle.load(open(f"{GF_DIR}/gene_median_dictionary_gc104M.pkl", "rb"))
    CLS_ID = tok_dict["<cls>"]
    PAD_ID = tok_dict["<pad>"]

    n_eval = len(eval_df)
    eval_toks_512 = np.full((n_eval, MAX_LEN), PAD_ID, dtype=np.int64)
    eval_lens_512 = np.zeros(n_eval, dtype=np.int64)
    eval_raw_lens = eval_df["seq_len"].values.astype(np.int32)
    for i, seq in enumerate(eval_tokens_list):
        L = min(len(seq), MAX_LEN)
        eval_toks_512[i, :L] = seq[:L]
        eval_lens_512[i] = L

    # 2. Extract 501,024 strictly donor-disjoint HLCA lung cells from /dev/shm/hlca_full.h5ad
    print("[H4] Extracting 501,024 strictly donor-disjoint HLCA lung cells from /dev/shm/hlca_full.h5ad...", flush=True)
    adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
    obs = adata.obs
    raw_var = adata.raw.var

    ens_list = list(raw_var.index)
    keep_col_idx, keep_tok_ids, keep_medians = [], [], []
    for j, ens in enumerate(ens_list):
        if ens in tok_dict and ens in med_dict and med_dict[ens] > 0:
            keep_col_idx.append(j)
            keep_tok_ids.append(tok_dict[ens])
            keep_medians.append(float(med_dict[ens]))
    keep_col_idx = np.array(keep_col_idx, dtype=np.int64)
    keep_tok_ids = np.array(keep_tok_ids, dtype=np.int32)
    keep_medians = np.array(keep_medians, dtype=np.float32)

    eval_orig_set = set(eval_df["orig_idx"].values.tolist())
    valid_train_mask = (
        (obs["suspension_type"].astype(str) == "cell")
        & (obs["ann_level_1"].astype(str) != "Unknown")
        & (~obs["donor_id"].isin(test_donors))
    ).values
    cand_idx = np.where(valid_train_mask)[0]
    cand_idx = np.array([i for i in cand_idx if i not in eval_orig_set], dtype=np.int64)
    print(f"[H4] Candidate donor-disjoint non-eval lung cells: {len(cand_idx):,}", flush=True)

    N_TOTAL = min(501024, len(cand_idx))
    rng_tr = np.random.default_rng(SEED + 100)
    picked = rng_tr.choice(cand_idx, size=N_TOTAL, replace=False)
    picked_sorted = np.sort(picked)

    all_toks = np.full((N_TOTAL, MAX_LEN), PAD_ID, dtype=np.uint16)
    all_lens = np.zeros(N_TOTAL, dtype=np.uint16)
    all_raw_lens = np.zeros(N_TOTAL, dtype=np.int32)

    raw_X = adata.raw.X
    chunk_sz = 10000
    t_tok = time.time()
    for start in range(0, N_TOTAL, chunk_sz):
        end = min(start + chunk_sz, N_TOTAL)
        mat = raw_X[picked_sorted[start:end]]
        mat = mat.tocsr() if sp.issparse(mat) else sp.csr_matrix(mat)
        row_sums = np.asarray(mat.sum(axis=1)).ravel()
        mat_sub = mat[:, keep_col_idx].tocsr()
        indptr, indices, data = mat_sub.indptr, mat_sub.indices, mat_sub.data
        for bi in range(end - start):
            rs, re_ = indptr[bi], indptr[bi + 1]
            tot = float(row_sums[bi])
            gi = start + bi
            if rs == re_ or tot <= 0:
                all_toks[gi, 0] = CLS_ID
                all_lens[gi] = 1
                all_raw_lens[gi] = 1
                continue
            cols = indices[rs:re_]
            vals = data[rs:re_].astype(np.float32)
            norm_vals = (vals / tot) * 10000.0 / keep_medians[cols]
            ord_g = np.argsort(-norm_vals)
            raw_n = len(ord_g) + 1
            take = min(len(ord_g), MAX_LEN - 1)
            all_toks[gi, 0] = CLS_ID
            all_toks[gi, 1 : 1 + take] = keep_tok_ids[cols[ord_g[:take]]]
            all_lens[gi] = 1 + take
            all_raw_lens[gi] = raw_n
        if (start // chunk_sz) % 10 == 0:
            print(f"  [H4 Tokenize] {end:,}/{N_TOTAL:,} ({time.time() - t_tok:.1f}s)", flush=True)

    # Shuffle tokenized training corpus
    perm = rng_tr.permutation(N_TOTAL)
    all_toks = all_toks[perm]
    all_lens = all_lens[perm]
    all_raw_lens = all_raw_lens[perm]
    print(f"[H4] Tokenization complete in {time.time() - t_tok:.1f}s! Mean raw len={all_raw_lens.mean():.1f}", flush=True)

    log_l_all = np.log1p(all_raw_lens.astype(np.float32))
    log_l_mu, log_l_sd = float(log_l_all.mean()), float(log_l_all.std() + 1e-8)
    all_z_len = (log_l_all - log_l_mu) / log_l_sd

    val_toks = all_toks[:1024].astype(np.int64)
    val_lens = all_lens[:1024].astype(np.int64)
    val_z_len = all_z_len[:1024]
    train_toks = all_toks[1024:]
    train_lens = all_lens[1024:]
    train_z_len = all_z_len[1024:]
    n_train = len(train_lens)

    eval_z_len = (np.log1p(eval_raw_lens.astype(np.float32)) - log_l_mu) / log_l_sd

    # IPF vs normal donor mask in eval_df (300 donors: 55 pulmonary fibrosis vs 245 normal)
    ipf_mask = eval_df["disease"].astype(str).isin(["pulmonary fibrosis", "normal"]).values
    ipf_df = eval_df[ipf_mask].copy().reset_index(drop=True)
    ipf_eval_idx = np.where(ipf_mask)[0]
    ipf_donors = ipf_df["donor_id"].astype(str).values
    ipf_is_dis = (ipf_df["disease"].astype(str).values == "pulmonary fibrosis").astype(int)
    ipf_seq = ipf_df["seq_len"].values.astype(np.float64)
    ipf_fib = ipf_df["fib_count"].values.astype(np.float64)
    uniq_ipf_d = np.unique(ipf_donors)
    d_is_ipf = np.array([ipf_is_dis[ipf_donors == d][0] for d in uniq_ipf_d])
    d_seq = np.array([ipf_seq[ipf_donors == d].mean() for d in uniq_ipf_d])
    d_fib = np.array([ipf_fib[ipf_donors == d].mean() for d in uniq_ipf_d])
    print(f"[H4] IPF donor panel: {len(uniq_ipf_d)} donors ({int(d_is_ipf.sum())} IPF vs {int((d_is_ipf==0).sum())} normal)", flush=True)

    vocab_size = max(int(all_toks.max()), int(eval_toks_512.max())) + 2
    mask_id = vocab_size - 1
    e2m1_dev = E2M1_VALS.cuda()
    Q16_dev = get_hadamard16("cuda", seed=20261112)

    all_rows = []
    traj_rows = []

    for vi, (vname, cfg) in enumerate(variants):
        print(f"\n==================== [{vi+1}/{len(variants)}] {vname} ({minutes_per_var:.0f} min) ====================", flush=True)
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = Stage0CellModel(vocab_size, cfg).cuda()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[{vname}] params={n_params/1e6:.2f}M, cfg={cfg}", flush=True)

        if cfg["opt"] == "adamw":
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        else:
            opt = MuonHybrid(model, lr_muon=0.02, lr_adam=5e-4)

        t_var = time.time()
        budget_s = minutes_per_var * 60.0
        next_log = 180.0
        step = 0
        bs = 64
        losses = []

        while (time.time() - t_var) < budget_s:
            elapsed = time.time() - t_var
            if step < 500:
                lr_scale = (step + 1) / 500.0
            else:
                prog = min(1.0, elapsed / budget_s)
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            if cfg["opt"] == "adamw":
                for pg in opt.param_groups:
                    pg["lr"] = 5e-4 * lr_scale
            else:
                opt.set_lr_scale(lr_scale)

            idx = np.random.randint(0, n_train, size=bs)
            t = torch.from_numpy(train_toks[idx].astype(np.int64)).cuda(non_blocking=True)
            l = torch.from_numpy(train_lens[idx].astype(np.int64)).cuda(non_blocking=True)
            pad_mask = torch.arange(MAX_LEN, device="cuda")[None, :] < l[:, None]
            prob_mask = (torch.rand_like(t.float()) < 0.15) & pad_mask
            prob_mask[:, 0] = False
            labels = t.clone()
            labels[~prob_mask] = -100
            inp = t.clone()
            inp[prob_mask] = mask_id
            tz = torch.from_numpy(train_z_len[idx, None]).cuda(non_blocking=True).to(torch.bfloat16) if cfg["tech_film"] else None

            opt.zero_grad()
            with torch.autocast("cuda", torch.bfloat16):
                logits = model.forward_mlm(inp, pad_mask, tech_z=tz)
                loss = F.cross_entropy(logits.view(-1, vocab_size), labels.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            step += 1

            if elapsed >= next_log:
                vloss = eval_mlm_val_loss(model, val_toks, val_lens, val_z_len, vocab_size, mask_id)
                tloss = float(np.mean(losses[-200:]))
                traj_rows.append({"variant": vname, "elapsed_m": round(elapsed / 60, 1), "step": step, "train_loss": tloss, "val_loss": vloss})
                pd.DataFrame(traj_rows).to_csv(LOCAL_OUT / "h4_trajectories.csv", index=False)
                print(f"  [{vname:16s}] {elapsed/60:4.1f}m | step={step:6d} | train_loss={tloss:.4f} | val_loss={vloss:.4f}", flush=True)
                next_log += 180.0

        val_loss = eval_mlm_val_loss(model, val_toks, val_lens, val_z_len, vocab_size, mask_id)
        train_loss = float(np.mean(losses[-200:]))
        torch.save({"cfg": cfg, "state_dict": model.state_dict(), "step": step, "val_loss": val_loss}, OUT_DIR / f"ckpt_{vname}.pt")
        print(f"[{vname}] Finished training: steps={step:,}, train_loss={train_loss:.4f}, val_loss={val_loss:.4f}", flush=True)

        eval_modes = [("raw", False)] if not cfg["tech_film"] else [("raw", False), ("detrended", True)]
        for emode, detrend in eval_modes:
            rec_l6 = []
            h_bf16_all = extract_embs(model, eval_toks_512, eval_lens_512, eval_z_len, tech_detrend=detrend, quant_cfg=None, rec_last=rec_l6)
            arr6_all = np.concatenate(rec_l6, axis=0).astype(np.float64)

            # Ruler 1: Donor-disjoint HLCA 10-class lung linear probe
            h10 = h_bf16_all[idx10]
            arr6_10 = arr6_all[idx10]
            scaler = StandardScaler().fit(h10[tr10_idx])
            clf = LogisticRegression(max_iter=1000, C=1.0).fit(scaler.transform(h10[tr10_idx]), y10[tr10_idx])
            prob_bf16 = clf.predict_proba(scaler.transform(h10[te10_idx]))
            pred_bf16 = prob_bf16.argmax(1)
            y_te = y10[te10_idx]
            bf16_acc = float((pred_bf16 == y_te).mean())
            cn_mask = (y_te == CD8_ID) | (y_te == NK_ID)
            bf16_cd8_nk_auc = float(roc_auc_score((y_te[cn_mask] == NK_ID).astype(int), prob_bf16[cn_mask, NK_ID] - prob_bf16[cn_mask, CD8_ID]))

            # Ruler 3: L6 constant-neuron stats & M_eff
            arr6_te = arr6_10[te10_idx]
            ma6 = np.abs(arr6_te).mean(axis=0)
            c0 = int(np.argmax(ma6))
            top1_abs = float(ma6[c0])
            top1_med = float(top1_abs / (np.median(ma6) + 1e-12))
            top1_mean = float(top1_abs / (ma6.mean() + 1e-12))
            top1_cv = float(arr6_te[:, c0].std() / (abs(arr6_te[:, c0].mean()) + 1e-12))
            w_fc2_l6 = model.blocks[-1].fc2.weight.detach().float().cpu().numpy()
            u_nk = (clf.coef_[NK_ID] - clf.coef_[CD8_ID]) / (scaler.scale_ + 1e-12)
            alpha6 = np.abs(u_nk @ w_fc2_l6)
            b6 = alpha6 * np.abs(arr6_te.mean(axis=0))
            m_eff_l6 = float((b6.sum() ** 2) / (np.sum(b6 ** 2) + 1e-12))

            # Ruler 4: 300-donor IPF Clean Disease Neuron Purity
            arr6_ipf = arr6_all[ipf_eval_idx]
            d_acts = np.zeros((len(uniq_ipf_d), arr6_ipf.shape[1]), dtype=np.float64)
            for di, d in enumerate(uniq_ipf_d):
                d_acts[di] = arr6_ipf[ipf_donors == d].mean(axis=0)
            h_idx = (d_is_ipf == 0)
            s_idx = (d_is_ipf == 1)
            pvals = np.ones(arr6_ipf.shape[1], dtype=np.float64)
            for ci in range(arr6_ipf.shape[1]):
                if d_acts[:, ci].std() > 1e-9:
                    _, pvals[ci] = mannwhitneyu(d_acts[h_idx, ci], d_acts[s_idx, ci], alternative="two-sided")
            fdr = bh_fdr(pvals)
            n_fdr05 = int((fdr < 0.05).sum())
            top10_ch = np.argsort(pvals)[:10]
            best_p = float(pvals[top10_ch[0]])
            top10_seq_rhos = [abs(float(spearmanr(d_acts[:, c], d_seq)[0])) for c in top10_ch]
            top10_fib_rhos = [abs(float(spearmanr(d_acts[:, c], d_fib)[0])) for c in top10_ch]
            med_seq_rho = float(np.nanmedian(top10_seq_rhos))
            med_fib_rho = float(np.nanmedian(top10_fib_rhos))
            purity_ratio = med_fib_rho / (med_seq_rho + 0.05)

            print(
                f"  [{vname}:{emode}] BF16_acc={bf16_acc:.4f}, CD8/NK_AUC={bf16_cd8_nk_auc:.4f}, L6_CV={top1_cv:.3f}, M_eff={m_eff_l6:.1f} | "
                f"IPF_Donors({len(uniq_ipf_d)}): FDR<0.05={n_fdr05}, best_p={best_p:.2e}, top10 |rho_seq|={med_seq_rho:.3f}, |rho_fib|={med_fib_rho:.3f}, purity={purity_ratio:.2f}",
                flush=True,
            )

            # Ruler 2: Zero-protection full-model NVFP4 (rot=off & rot=on) on held-out 230 test donors
            te_eval_idx = idx10[te10_idx]
            for qname, Q16 in [("nvfp4_rot_off", None), ("nvfp4_rot_on", Q16_dev)]:
                qcfg = {"e2m1": e2m1_dev, "Q16": Q16}
                h_q = extract_embs(model, eval_toks_512[te_eval_idx], eval_lens_512[te_eval_idx], eval_z_len[te_eval_idx], tech_detrend=detrend, quant_cfg=qcfg)
                dh = (h_q - h10[te10_idx]).astype(np.float64)
                coh_ratio = float(np.linalg.norm(dh.mean(0)) / (np.linalg.norm(dh, axis=1).mean() + 1e-12))
                rel_l2 = float(np.linalg.norm(dh, axis=1).mean() / (np.linalg.norm(h10[te10_idx].astype(np.float64), axis=1).mean() + 1e-12))
                pred_q = clf.predict(scaler.transform(h_q))
                flips = float((pred_q != pred_bf16).mean() * 100.0)
                jsd = comp_jsd(pred_q, pred_bf16, 10)
                nk_pp = float(((pred_q == NK_ID).mean() - (pred_bf16 == NK_ID).mean()) * 100.0)
                c2n = int(((pred_bf16 == CD8_ID) & (pred_q == NK_ID)).sum())
                n2c = int(((pred_bf16 == NK_ID) & (pred_q == CD8_ID)).sum())
                kappa = abs(c2n - n2c) / (c2n + n2c) if (c2n + n2c) > 0 else 0.0
                row = {
                    "variant": f"{vname}_{emode}" if cfg["tech_film"] else vname,
                    "quant_mode": qname, "params_m": round(n_params / 1e6, 2), "steps": step,
                    "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4),
                    "bf16_acc": round(bf16_acc, 4), "bf16_cd8_nk_auc": round(bf16_cd8_nk_auc, 4),
                    "l6_top1_abs": round(top1_abs, 4), "l6_top1_over_med": round(top1_med, 2),
                    "l6_top1_over_mean": round(top1_mean, 2), "l6_top1_cv": round(top1_cv, 4),
                    "l6_M_eff": round(m_eff_l6, 1),
                    "coherent_ratio": round(coh_ratio, 4), "rel_l2": round(rel_l2, 4), "jsd": round(jsd, 6),
                    "nk_net_pp": round(nk_pp, 2), "flip_pct": round(flips, 2),
                    "cd8_to_nk": c2n, "nk_to_cd8": n2c, "kappa": round(kappa, 3),
                    "n_donors": len(uniq_ipf_d), "donor_fdr05_neurons": n_fdr05, "best_disease_p": best_p,
                    "top10_med_abs_rho_seqlen": round(med_seq_rho, 4),
                    "top10_med_abs_rho_fib": round(med_fib_rho, 4),
                    "disease_purity_ratio": round(purity_ratio, 2),
                }
                all_rows.append(row)
                print(
                    f"    -> {qname:13s}: coh={coh_ratio:.3f}, relL2={rel_l2:.4f}, JSD={jsd:.6f}, NK={nk_pp:+.2f}pp, flips={flips:.2f}%, kappa={kappa:.3f} ({c2n}/{n2c})",
                    flush=True,
                )

            pd.DataFrame(all_rows).to_csv(LOCAL_OUT / "h4_results.csv", index=False)
            pd.DataFrame(all_rows).to_csv(OUT_DIR / "h4_results.csv", index=False)

        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

    summary = {"elapsed_sec": round(time.time() - t0_all, 1), "rows": all_rows}
    for d in [LOCAL_OUT, OUT_DIR]:
        (d / "h4_summary.json").write_text(json.dumps(summary, indent=2))
        (d / "COMPLETE").write_text(f"DONE in {round(time.time()-t0_all, 1)}s\n")
    print(f"\n[HLCA H4 COMPLETE] total_elapsed_s={round(time.time()-t0_all, 1)}s", flush=True)


if __name__ == "__main__":
    main()
