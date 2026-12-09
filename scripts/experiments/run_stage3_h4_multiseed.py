#!/usr/bin/env python3
"""Stage 3: H4 M1_Unbound vs M2_TechCond Paired Multi-Seed Validation (2 new seeds: 20261206, 20261207; ~3.1h on RTX 5090).
Strictly unifies untruncated raw_seq_len + frozen training (mu, sd) across training and evaluation,
evaluates SAME-CHECKPOINT [CLS] vs MeanPool readout switch, and computes zero-leakage Train->Held-out strict 52-IPF metrics.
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
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import (
    CLASSES, C2ID, CD8_ID, NK_ID, SEED as BASE_SEED, GF_DIR, E2M1_VALS,
    map_10class, get_hadamard16, Stage0CellModel, MuonHybrid, comp_jsd, eval_mlm_val_loss,
)

t0_all = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_stage3_multiseed")
S3_OUT = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S3_OUT.mkdir(parents=True, exist_ok=True)

MINUTES_PER_VAR = 45.0
NEW_SEEDS = [20261206, 20261207]

print("[Stage3] Loading HLCA Eval 35k panel & exact untruncated raw_seq_len...", flush=True)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
with open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb") as f:
    eval_tokens_list = pickle.load(f)

tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
med_dict = pickle.load(open(f"{GF_DIR}/gene_median_dictionary_gc104M.pkl", "rb"))
CLS_ID = tok_dict["<cls>"]
PAD_ID = tok_dict["<pad>"]
MAX_LEN = 512

eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
idx10 = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
y10 = np.array([C2ID[c] for c in df10["cls10"]], dtype=np.int64)

rng_sp = np.random.default_rng(BASE_SEED)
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

n_eval = len(eval_df)
eval_toks_512 = np.full((n_eval, MAX_LEN), PAD_ID, dtype=np.int64)
eval_lens_512 = np.zeros(n_eval, dtype=np.int64)
for i, seq in enumerate(eval_tokens_list):
    L = min(len(seq), MAX_LEN)
    eval_toks_512[i, :L] = seq[:L]
    eval_lens_512[i] = L

# Load /dev/shm/hlca_full.h5ad to extract exact 501,024 donor-disjoint lung cells + untruncated eval raw lengths
adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
obs = adata.obs
raw_var = adata.raw.var
raw_X = adata.raw.X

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

# Exact untruncated raw lengths for eval_df (matching pretraining definition!)
eval_orig_idx = eval_df["orig_idx"].values.astype(np.int64)
eval_df["lung_condition"] = obs["lung_condition"].astype(str).values[eval_orig_idx]
ord_e = np.argsort(eval_orig_idx)
inv_e = np.argsort(ord_e)
eval_untrunc_lens = np.zeros(n_eval, dtype=np.int32)
for st in range(0, n_eval, 10000):
    ed = min(st + 10000, n_eval)
    mat = raw_X[eval_orig_idx[ord_e[st:ed]]]
    mat = mat.tocsr() if sp.issparse(mat) else sp.csr_matrix(mat)
    eval_untrunc_lens[st:ed] = np.diff(mat[:, keep_col_idx].tocsr().indptr) + 1
eval_untrunc_lens = eval_untrunc_lens[inv_e]

# Tokenize 501,024 strictly donor-disjoint lung cells once (reused across both new seeds!)
eval_orig_set = set(eval_orig_idx.tolist())
valid_train_mask = (
    (obs["suspension_type"].astype(str) == "cell")
    & (obs["ann_level_1"].astype(str) != "Unknown")
    & (~obs["donor_id"].isin(test_donors))
).values
cand_idx = np.array([i for i in np.where(valid_train_mask)[0] if i not in eval_orig_set], dtype=np.int64)
N_TOTAL = min(501024, len(cand_idx))
rng_tr = np.random.default_rng(BASE_SEED + 100)
picked = rng_tr.choice(cand_idx, size=N_TOTAL, replace=False)
picked_sorted = np.sort(picked)

all_toks = np.full((N_TOTAL, MAX_LEN), PAD_ID, dtype=np.uint16)
all_lens = np.zeros(N_TOTAL, dtype=np.uint16)
all_raw_lens = np.zeros(N_TOTAL, dtype=np.int32)
t_tok = time.time()
for st in range(0, N_TOTAL, 10000):
    ed = min(st + 10000, N_TOTAL)
    mat = raw_X[picked_sorted[st:ed]]
    mat = mat.tocsr() if sp.issparse(mat) else sp.csr_matrix(mat)
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    mat_sub = mat[:, keep_col_idx].tocsr()
    indptr, indices, data = mat_sub.indptr, mat_sub.indices, mat_sub.data
    for bi in range(ed - st):
        rs, re_ = indptr[bi], indptr[bi + 1]
        tot = float(row_sums[bi])
        gi = st + bi
        if rs == re_ or tot <= 0:
            all_toks[gi, 0] = CLS_ID; all_lens[gi] = 1; all_raw_lens[gi] = 1
            continue
        cols = indices[rs:re_]
        vals = data[rs:re_].astype(np.float32)
        ord_g = np.argsort(-((vals / tot) * 10000.0 / keep_medians[cols]))
        take = min(len(ord_g), MAX_LEN - 1)
        all_toks[gi, 0] = CLS_ID
        all_toks[gi, 1 : 1 + take] = keep_tok_ids[cols[ord_g[:take]]]
        all_lens[gi] = 1 + take
        all_raw_lens[gi] = len(ord_g) + 1
perm = rng_tr.permutation(N_TOTAL)
all_toks, all_lens, all_raw_lens = all_toks[perm], all_lens[perm], all_raw_lens[perm]
print(f"[Stage3] Tokenized 501k cells in {time.time()-t_tok:.1f}s (mean untrunc len={all_raw_lens.mean():.1f})", flush=True)

log_l_all = np.log1p(all_raw_lens.astype(np.float32))
TR_MU, TR_SD = float(log_l_all.mean()), float(log_l_all.std() + 1e-8)
all_z_len = (log_l_all - TR_MU) / TR_SD
eval_z_untrunc = (np.log1p(eval_untrunc_lens.astype(np.float32)) - TR_MU) / TR_SD

val_toks = all_toks[:1024].astype(np.int64)
val_lens = all_lens[:1024].astype(np.int64)
val_z_len = all_z_len[:1024]
train_toks, train_lens, train_z_len = all_toks[1024:], all_lens[1024:], all_z_len[1024:]
n_train = len(train_lens)

vocab_size = max(int(all_toks.max()), int(eval_toks_512.max())) + 2
mask_id = vocab_size - 1
e2m1_dev = E2M1_VALS.cuda()
Q16_dev = get_hadamard16("cuda", seed=20261112)

def extract_with_pm(model, toks, lens, z_arr, pm_override, detrend=False, quant_cfg=None, rec_l6=None, bs=64):
    model.eval()
    orig_pm = model.cfg["pool_mode"]
    model.cfg["pool_mode"] = pm_override
    outs = np.empty((len(lens), model.cfg["d_model"]), dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, len(lens), bs):
            hi = min(lo + bs, len(lens))
            t = torch.from_numpy(toks[lo:hi]).cuda(non_blocking=True)
            l = torch.from_numpy(lens[lo:hi]).cuda(non_blocking=True)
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

variants = [
    ("M1_Unbound", dict(d_model=256, n_layers=6, n_heads=4, d_ff=1024, sparse_d_ff=1024, max_len=512, pre_ln=True, qk_norm=True, gated_attn=True, explicit_bias=True, tech_film=False, sparse_topk=0, pool_mode="cls", opt="muon")),
    ("M2_TechCond", dict(d_model=256, n_layers=6, n_heads=4, d_ff=1024, sparse_d_ff=1024, max_len=512, pre_ln=True, qk_norm=True, gated_attn=True, explicit_bias=True, tech_film=True, sparse_topk=0, pool_mode="cls", opt="muon")),
]

all_rows = []
for seed in NEW_SEEDS:
    for vname, cfg in variants:
        print(f"\n==================== seed={seed} | {vname} (45 min) ====================", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = Stage0CellModel(vocab_size, cfg).cuda()
        opt = MuonHybrid(model, lr_muon=0.02, lr_adam=5e-4)

        t_var = time.time()
        budget_s = MINUTES_PER_VAR * 60.0
        next_log = 300.0
        step = 0
        losses = []
        while (time.time() - t_var) < budget_s:
            elapsed = time.time() - t_var
            lr_scale = (step + 1) / 500.0 if step < 500 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, elapsed / budget_s))))
            opt.set_lr_scale(lr_scale)
            idx = np.random.randint(0, n_train, size=64)
            t = torch.from_numpy(train_toks[idx].astype(np.int64)).cuda(non_blocking=True)
            l = torch.from_numpy(train_lens[idx].astype(np.int64)).cuda(non_blocking=True)
            pm = torch.arange(MAX_LEN, device="cuda")[None, :] < l[:, None]
            mk = (torch.rand_like(t.float()) < 0.15) & pm
            mk[:, 0] = False
            lbl = t.clone(); lbl[~mk] = -100
            inp = t.clone(); inp[mk] = mask_id
            tz = torch.from_numpy(train_z_len[idx, None]).cuda(non_blocking=True).to(torch.bfloat16) if cfg["tech_film"] else None
            opt.zero_grad()
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.cross_entropy(model.forward_mlm(inp, pm, tech_z=tz).view(-1, vocab_size), lbl.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            step += 1
            if elapsed >= next_log:
                vl = eval_mlm_val_loss(model, val_toks, val_lens, val_z_len, vocab_size, mask_id)
                print(f"  [s={seed} {vname:11s}] {elapsed/60:4.1f}m | step={step:6d} | train={np.mean(losses[-200:]):.4f} | val={vl:.4f}", flush=True)
                next_log += 300.0

        val_loss = eval_mlm_val_loss(model, val_toks, val_lens, val_z_len, vocab_size, mask_id)
        torch.save({"seed": seed, "cfg": cfg, "state_dict": model.state_dict(), "step": step, "val_loss": val_loss}, S3_OUT / f"ckpt_{vname}_s{seed}.pt")

        # Evaluate on unified untruncated depth: [CLS] raw, [CLS] detrended (if M2), AND same-checkpoint MeanPool!
        eval_modes = [("cls_raw", "cls", False), ("meanpool_same_ckpt", "mean_pool", False)]
        if cfg["tech_film"]:
            eval_modes.insert(1, ("cls_detrend", "cls", True))

        for emode, pm_ov, detr in eval_modes:
            rec6 = []
            h_all = extract_with_pm(model, eval_toks_512, eval_lens_512, eval_z_untrunc, pm_ov, detrend=detr, quant_cfg=None, rec_l6=rec6)
            arr6 = np.concatenate(rec6, axis=0).astype(np.float64)
            h10 = h_all[idx10]
            sc = StandardScaler().fit(h10[tr10_idx])
            clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(h10[tr10_idx]), y10[tr10_idx])
            p_bf = clf.predict_proba(sc.transform(h10[te10_idx]))
            pred_bf = p_bf.argmax(1)
            y_te = y10[te10_idx]
            acc = float((pred_bf == y_te).mean())
            cn = (y_te == CD8_ID) | (y_te == NK_ID)
            auc_cn = float(roc_auc_score((y_te[cn] == NK_ID).astype(int), p_bf[cn, NK_ID] - p_bf[cn, CD8_ID]))

            a6_te = arr6[idx10][te10_idx]
            ma6 = np.abs(a6_te).mean(axis=0)
            cvs6 = a6_te.std(axis=0) / (np.abs(a6_te.mean(axis=0)) + 1e-12)
            c0 = int(np.argmax(ma6))
            n_hi5x_cv05 = int(((ma6 > 5.0 * ma6.mean()) & (cvs6 < 0.05)).sum())

            for qname, Q16 in [("rot_off", None), ("rot_on", Q16_dev)]:
                hq = extract_with_pm(model, eval_toks_512[te_eval_idx], eval_lens_512[te_eval_idx], eval_z_untrunc[te_eval_idx], pm_ov, detrend=detr, quant_cfg={"e2m1": e2m1_dev, "Q16": Q16})
                dh = (hq - h10[te10_idx]).astype(np.float64)
                coh = float(np.linalg.norm(dh.mean(0)) / (np.linalg.norm(dh, axis=1).mean() + 1e-12))
                pq = clf.predict(sc.transform(hq))
                flips = float((pq != pred_bf).mean() * 100.0)
                jsd = comp_jsd(pq, pred_bf, 10)
                c2n = int(((pred_bf == CD8_ID) & (pq == NK_ID)).sum())
                n2c = int(((pred_bf == NK_ID) & (pq == CD8_ID)).sum())
                kap = abs(c2n - n2c) / max(c2n + n2c, 1)
                row = {
                    "seed": seed, "variant": vname, "eval_mode": emode, "quant_mode": qname,
                    "steps": step, "val_loss": round(val_loss, 4),
                    "bf16_acc": round(acc, 4), "cd8_nk_auc": round(auc_cn, 4),
                    "l6_top1_cv": round(float(cvs6[c0]), 4), "l6_hi5x_cv05": n_hi5x_cv05,
                    "coh": round(coh, 4), "jsd": round(jsd, 6), "flip_pct": round(flips, 2),
                    "c2n": c2n, "n2c": n2c, "kappa": round(kap, 3),
                }
                all_rows.append(row)
                print(f"  [s={seed} {vname}:{emode:18s} {qname:7s}] Acc={acc:.4f}, L6_CV={cvs6[c0]:.3f}(hi<.05:{n_hi5x_cv05}), flip={flips:.2f}%, JSD={jsd:.6f}, coh={coh:.3f}, k={kap:.3f} ({c2n}/{n2c})", flush=True)
            for d in [OUT_DIR, S3_OUT]:
                pd.DataFrame(all_rows).to_csv(d / "stage3_multiseed_results.csv", index=False)
        del model, opt; gc.collect(); torch.cuda.empty_cache()

for d in [OUT_DIR, S3_OUT]:
    (d / "stage3_multiseed_summary.json").write_text(json.dumps({"elapsed_sec": round(time.time() - t0_all, 1), "rows": all_rows}, indent=2))
    (d / "COMPLETE").write_text(f"DONE in {round(time.time()-t0_all, 1)}s\n")
print(f"\n[STAGE 3 MULTISEED COMPLETE] elapsed={time.time()-t0_all:.1f}s", flush=True)
