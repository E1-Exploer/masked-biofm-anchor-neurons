#!/usr/bin/env python3
"""HLCA H4 Addendum: 45-min M2_TechCond_MeanPool ablation on the exact same 500,000 donor-disjoint HLCA lung cells.
Tests whether replacing [CLS] with mean_pool WHILE keeping tech_film=True and dense GELU FFN (no ReLU Top-K sparsity)
eliminates M2_TechCond's residual nvfp4_rot_on CD8->NK directional collapse while preserving BF16 acc & IPF purity.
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

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import (
    CLASSES, C2ID, CD8_ID, NK_ID, SEED, GF_DIR, E2M1_VALS,
    map_10class, bh_fdr, get_hadamard16, Stage0CellModel, MuonHybrid,
    comp_jsd, extract_embs, eval_mlm_val_loss,
)

t0_all = time.time()
OUT_DIR = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h4")
LOCAL_OUT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_hlca_h4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_OUT.mkdir(parents=True, exist_ok=True)


def main():
    minutes_per_var = 45.0
    vname = "M2_TechCond_MeanPool"
    cfg = dict(
        d_model=256, n_layers=6, n_heads=4, d_ff=1024, sparse_d_ff=1024, max_len=512,
        pre_ln=True, qk_norm=True, gated_attn=True, explicit_bias=True,
        tech_film=True, sparse_topk=0, pool_mode="mean_pool", opt="muon",
    )

    print("[H4-Add] Loading HLCA Eval 35k panel & exact H3/H4 donor split...", flush=True)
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

    print("[H4-Add] Extracting exact same 501,024 donor-disjoint HLCA lung cells...", flush=True)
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
            print(f"  [H4-Add Tokenize] {end:,}/{N_TOTAL:,} ({time.time() - t_tok:.1f}s)", flush=True)

    perm = rng_tr.permutation(N_TOTAL)
    all_toks = all_toks[perm]
    all_lens = all_lens[perm]
    all_raw_lens = all_raw_lens[perm]
    print(f"[H4-Add] Tokenization complete in {time.time() - t_tok:.1f}s!", flush=True)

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
    print(f"[H4-Add] IPF donor panel: {len(uniq_ipf_d)} donors ({int(d_is_ipf.sum())} IPF vs {int((d_is_ipf==0).sum())} normal)", flush=True)

    vocab_size = max(int(all_toks.max()), int(eval_toks_512.max())) + 2
    mask_id = vocab_size - 1
    e2m1_dev = E2M1_VALS.cuda()
    Q16_dev = get_hadamard16("cuda", seed=20261112)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = Stage0CellModel(vocab_size, cfg).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n==================== {vname} (45 min, params={n_params/1e6:.2f}M) ====================", flush=True)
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
        tz = torch.from_numpy(train_z_len[idx, None]).cuda(non_blocking=True).to(torch.bfloat16)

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
            print(f"  [{vname:20s}] {elapsed/60:4.1f}m | step={step:6d} | train_loss={tloss:.4f} | val_loss={vloss:.4f}", flush=True)
            next_log += 180.0

    val_loss = eval_mlm_val_loss(model, val_toks, val_lens, val_z_len, vocab_size, mask_id)
    train_loss = float(np.mean(losses[-200:]))
    torch.save({"cfg": cfg, "state_dict": model.state_dict(), "step": step, "val_loss": val_loss}, OUT_DIR / f"ckpt_{vname}.pt")
    print(f"[{vname}] Finished training: steps={step:,}, train_loss={train_loss:.4f}, val_loss={val_loss:.4f}", flush=True)

    all_rows = []
    for emode, detrend in [("raw", False), ("detrended", True)]:
        rec_l6 = []
        h_bf16_all = extract_embs(model, eval_toks_512, eval_lens_512, eval_z_len, tech_detrend=detrend, quant_cfg=None, rec_last=rec_l6)
        arr6_all = np.concatenate(rec_l6, axis=0).astype(np.float64)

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
        med_seq_rho = float(np.nanmedian([abs(float(spearmanr(d_acts[:, c], d_seq)[0])) for c in top10_ch]))
        med_fib_rho = float(np.nanmedian([abs(float(spearmanr(d_acts[:, c], d_fib)[0])) for c in top10_ch]))
        purity_ratio = med_fib_rho / (med_seq_rho + 0.05)

        print(
            f"  [{vname}:{emode}] BF16_acc={bf16_acc:.4f}, CD8/NK_AUC={bf16_cd8_nk_auc:.4f}, L6_CV={top1_cv:.3f}, M_eff={m_eff_l6:.1f} | "
            f"IPF_Donors({len(uniq_ipf_d)}): FDR<0.05={n_fdr05}, best_p={best_p:.2e}, top10 |rho_seq|={med_seq_rho:.3f}, |rho_fib|={med_fib_rho:.3f}, purity={purity_ratio:.2f}",
            flush=True,
        )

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
                "variant": f"{vname}_{emode}", "quant_mode": qname,
                "params_m": round(n_params / 1e6, 2), "steps": step,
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

    for d in [LOCAL_OUT, OUT_DIR]:
        pd.DataFrame(all_rows).to_csv(d / "h4_m2_meanpool_results.csv", index=False)
        (d / "h4_m2_meanpool_summary.json").write_text(json.dumps({"elapsed_sec": round(time.time() - t0_all, 1), "rows": all_rows}, indent=2))
    print(f"\n[H4-Add COMPLETE] elapsed={time.time()-t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
