#!/usr/bin/env python3
"""Comprehensive Benchmark: Impact of 8 Canonical Published Quantization Schemes
on Real Downstream Biology & Clinical Data across Two Modalities (~10 min on RTX 5090).

Published quantization schemes tested head-to-head against BF16:
  1. w8a8_rtn       : Standard per-channel/per-token W8A8 INT8 RTN
  2. smoothquant    : SmoothQuant W8A8 (alpha=0.5, Xiao et al., ICML 2023)
  3. llm_int8       : LLM.int8() W8A8 mixed-precision (1% outlier BF16, Dettmers et al., NeurIPS 2022)
  4. w4a16_g128     : Standard W4A16 Group-128 INT4 weight-only RTN
  5. awq_w4a16      : AWQ W4A16 Group-128 activation-aware (alpha=0.5, Lin et al., MLSys 2024)
  6. quarot_w4a4    : QuaRot W4A4 INT4 Hadamard-rotated (Ashkboos et al., NeurIPS 2024)
  7. nvfp4_off      : NVFP4 W4A4 block-16 (no rotation, Rouhani et al., 2023)
  8. nvfp4_on       : NVFP4 W4A4 block-16 (Hadamard-rotated)

Suite A: Pretrained Geneformer-V2-316M on HLCA 230 held-out donors (12,098 test cells, 10 lung classes),
         evaluating BOTH [CLS] AND Geneformer's official default MeanPool readout:
         - Standard metrics: 10-class Acc, cosine similarity, global JSD
         - Lung boundaries: Macrophage <-> Monocyte & Basal <-> Multiciliated flips & |kappa|
         - Strict common-donor IPF pseudobulk Welch DE (log1p(CPM), BH-FDR<0.05):
           Macrophage/Monocyte proportion shifts, DE Jaccard, DE gene counts, and
           false-positive induction of 9 canonical profibrotic hallmarks (SPP1, FN1, MMP7, CHI3L1, LGMN, GPNMB, APOE, MARCO, FABP4).

Suite B: Pretrained 2025 ESMC-600M on ProteinGym clinical/functional assays (MSH2_HUMAN, HSP82_YEAST, ADRB2_HUMAN, n=400 each):
         - Standard rank metric: Spearman rho
         - Clinical cutoff impact at BF16 LLR < -7.5: mean LLR shift, missed pathogenic (FN), false pathogenic (FP), total flips, |kappa|.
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
from run_h4_hlca_stage0 import CLASSES, C2ID, SEED, GF_DIR, map_10class, comp_jsd, bh_fdr, get_hadamard16
from load import load_esm

t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_published_quant_downstream")
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

MAC_ID, MONO_ID = C2ID["Macrophage"], C2ID["Monocyte"]
BAS_ID, CIL_ID = C2ID["Basal"], C2ID["Multiciliated"]
HALLMARK_GENES = ["SPP1", "FN1", "MMP7", "CHI3L1", "LGMN", "GPNMB", "APOE", "MARCO", "FABP4"]

E2M1_T = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)
Q16 = get_hadamard16(device, seed=20261112).float()

# ==============================================================================
# CANONICAL QUANTIZATION OPERATORS
# ==============================================================================
def q_int_per_row(x: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    xf = x.float()
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-12)
    return (torch.clamp(torch.round(xf / s), -qmax, qmax) * s).to(x.dtype)


def q_int_group(x: torch.Tensor, bits: int, gsize: int = 128) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    orig = x.shape
    K = orig[-1]
    pad = (gsize - (K % gsize)) % gsize
    xin = F.pad(x, (0, pad)) if pad > 0 else x
    xf = xin.float().reshape(-1, xin.shape[-1] // gsize, gsize)
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-12)
    q = (torch.clamp(torch.round(xf / s), -qmax, qmax) * s).reshape(xin.shape)
    return (q[..., :K] if pad > 0 else q).to(x.dtype)


def rot_block16(x: torch.Tensor) -> torch.Tensor:
    K = x.shape[-1]
    pad = (16 - (K % 16)) % 16
    xin = F.pad(x, (0, pad)) if pad > 0 else x
    xf = xin.float().reshape(*xin.shape[:-1], xin.shape[-1] // 16, 16)
    xr = (xf @ Q16).reshape(xin.shape)
    return (xr[..., :K] if pad > 0 else xr).to(x.dtype)


def nvfp4_b16(x: torch.Tensor) -> torch.Tensor:
    K = x.shape[-1]
    pad = (16 - (K % 16)) % 16
    xin = F.pad(x, (0, pad)) if pad > 0 else x
    xf = xin.float().reshape(-1, xin.shape[-1] // 16, 16)
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / 6.0, min=1e-12)
    s_fp8 = torch.clamp(s.to(torch.float8_e4m3fn).float(), min=1e-12)
    norm = xf / s_fp8
    idx = (norm.abs().unsqueeze(-1) - E2M1_T).abs().argmin(dim=-1)
    q = (torch.sign(norm) * E2M1_T[idx] * s_fp8).reshape(xin.shape)
    return (q[..., :K] if pad > 0 else q).to(x.dtype)


def collect_act_stats(linears, run_cal_fn):
    """Collect per-channel max|x| and mean|x| for SmoothQuant & AWQ calibration."""
    max_abs = {id(m): None for m in linears}
    sum_abs = {id(m): None for m in linears}
    cnt = {id(m): 0 for m in linears}
    hooks = []
    for m in linears:
        def mk(mid):
            def hk(_mod, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).abs()
                cur_max = x.amax(dim=0)
                cur_sum = x.sum(dim=0)
                if max_abs[mid] is None:
                    max_abs[mid] = cur_max
                    sum_abs[mid] = cur_sum
                else:
                    max_abs[mid] = torch.maximum(max_abs[mid], cur_max)
                    sum_abs[mid] = sum_abs[mid] + cur_sum
                cnt[mid] += x.shape[0]
            return hk
        hooks.append(m.register_forward_pre_hook(mk(id(m))))
    run_cal_fn()
    for h in hooks:
        h.remove()
    return {mid: (max_abs[mid], sum_abs[mid] / max(cnt[mid], 1)) for mid in max_abs}


def apply_scheme(linears, scheme: str, act_stats=None):
    saved = []
    if scheme == "bf16":
        return saved
    for mod in linears:
        saved.append((mod, mod.forward))
        W = mod.weight.detach()
        b = mod.bias.detach() if mod.bias is not None else None
        if scheme == "w8a8_rtn":
            Wq = q_int_per_row(W, 8)
            def mk(wq, bias):
                return lambda x: F.linear(q_int_per_row(x, 8), wq, bias)
            mod.forward = mk(Wq, b)
        elif scheme == "smoothquant":
            amax, _ = act_stats[id(mod)]
            wmax = W.float().abs().amax(dim=0)
            s = torch.clamp((amax.clamp(min=1e-5).pow(0.5)) / (wmax.clamp(min=1e-5).pow(0.5)), 1e-3, 1e3).to(W.dtype)
            Wq = q_int_per_row(W * s[None, :], 8)
            inv_s = (1.0 / s)
            def mk(wq, bias, isc):
                return lambda x: F.linear(q_int_per_row(x * isc, 8), wq, bias)
            mod.forward = mk(Wq, b, inv_s)
        elif scheme == "llm_int8":
            amax, _ = act_stats[id(mod)]
            k_out = max(1, int(round(0.01 * W.shape[1])))
            out_idx = torch.topk(amax, k_out).indices
            mask = torch.ones(W.shape[1], dtype=torch.bool, device=device)
            mask[out_idx] = False
            Wq_in = q_int_per_row(W[:, mask], 8)
            W_out = W[:, out_idx]
            def mk(wq_in, w_out, bias, msk, oidx):
                def fwd(x):
                    x_in = q_int_per_row(x[..., msk], 8)
                    x_out = x.index_select(-1, oidx)
                    return F.linear(x_in, wq_in, bias) + F.linear(x_out, w_out, None)
                return fwd
            mod.forward = mk(Wq_in, W_out, b, mask, out_idx)
        elif scheme == "w4a16_g128":
            Wq = q_int_group(W, 4, 128)
            def mk(wq, bias):
                return lambda x: F.linear(x, wq, bias)
            mod.forward = mk(Wq, b)
        elif scheme == "awq_w4a16":
            _, amean = act_stats[id(mod)]
            s = amean.clamp(min=1e-5).pow(0.5)
            s = torch.clamp(s / (s.log().mean().exp().clamp(min=1e-5)), 1e-2, 1e2).to(W.dtype)
            Wq = q_int_group(W * s[None, :], 4, 128)
            inv_s = (1.0 / s)
            def mk(wq, bias, isc):
                return lambda x: F.linear(x * isc, wq, bias)
            mod.forward = mk(Wq, b, inv_s)
        elif scheme == "quarot_w4a4":
            Wr = rot_block16(W)
            Wq = q_int_per_row(Wr, 4)
            def mk(wq, bias):
                return lambda x: F.linear(q_int_per_row(rot_block16(x), 4), wq, bias)
            mod.forward = mk(Wq, b)
        elif scheme == "nvfp4_off":
            Wq = nvfp4_b16(W)
            def mk(wq, bias):
                return lambda x: F.linear(nvfp4_b16(x), wq, bias)
            mod.forward = mk(Wq, b)
        elif scheme == "nvfp4_on":
            Wr = rot_block16(W)
            Wq = nvfp4_b16(Wr)
            def mk(wq, bias):
                return lambda x: F.linear(nvfp4_b16(rot_block16(x)), wq, bias)
            mod.forward = mk(Wq, b)
        else:
            raise ValueError(scheme)
    return saved


def restore_scheme(saved):
    for mod, orig in saved:
        mod.forward = orig


SCHEMES = ["bf16", "w8a8_rtn", "smoothquant", "llm_int8", "w4a16_g128", "awq_w4a16", "quarot_w4a4", "nvfp4_off", "nvfp4_on"]


# ==============================================================================
# SUITE A: Pretrained Geneformer-V2-316M on HLCA 230 held-out donors ([CLS] + MeanPool)
# ==============================================================================
print("\n==================== [Suite A] Geneformer-V2-316M x 8 Published Quant Schemes (HLCA 230 Donors) ====================", flush=True)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
with open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb") as f:
    eval_tokens_list = pickle.load(f)

tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
PAD_ID = tok_dict["<pad>"]

adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
raw_var = adata.raw.var
sym_col = "feature_name" if "feature_name" in raw_var.columns else "original_gene_symbols"
var_syms = list(raw_var[sym_col].astype(str))
hallmark_col_idx = {g: var_syms.index(g) for g in HALLMARK_GENES if g in var_syms}

eval_orig_idx = eval_df["orig_idx"].values.astype(np.int64)
eval_df["lung_condition"] = adata.obs["lung_condition"].astype(str).values[eval_orig_idx]
eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
idx10 = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
toks10 = [eval_tokens_list[i][:1024] for i in idx10]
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
df10_te = df10.iloc[te10_idx].copy().reset_index(drop=True)

# Load raw integer counts for the 12,098 test cells ONCE
te_orig = df10_te["orig_idx"].values.astype(np.int64)
ord_te = np.argsort(te_orig)
inv_te = np.argsort(ord_te)
mat_te = adata.raw.X[te_orig[ord_te]]
mat_te = mat_te.tocsr() if sp.issparse(mat_te) else sp.csr_matrix(mat_te)
mat_te = mat_te[inv_te]

donors_te = df10_te["donor_id"].astype(str).values
cond_te = df10_te["lung_condition"].astype(str).values
is_ipf_te = (cond_te == "IPF")
is_norm_te = (df10_te["disease"].astype(str).values == "normal")

def run_pseudobulk_de(pred_ref, pred_q, target_id):
    """Strict common-donor Welch t-test on log1p(CPM), BH-FDR<0.05."""
    def get_donors(pred):
        m = (pred == target_id)
        ipf_d, norm_d = {}, {}
        for d in np.unique(donors_te[m]):
            idx = np.where(m & (donors_te == d))[0]
            if len(idx) < 5:
                continue
            if is_ipf_te[idx[0]]:
                ipf_d[d] = idx
            elif is_norm_te[idx[0]]:
                norm_d[d] = idx
        return ipf_d, norm_d

    ipf_r, norm_r = get_donors(pred_ref)
    ipf_q, norm_q = get_donors(pred_q)
    c_ipf = sorted(set(ipf_r.keys()) & set(ipf_q.keys()))
    c_norm = sorted(set(norm_r.keys()) & set(norm_q.keys()))
    if len(c_ipf) < 3 or len(c_norm) < 3:
        return {"n_ipf": len(c_ipf), "n_norm": len(c_norm), "jaccard": None, "n_ref": None, "n_q": None, "hm_fp": None}

    def pb_mat(dmap, dlist):
        rows = []
        for d in dlist:
            v = np.asarray(mat_te[dmap[d]].sum(axis=0)).ravel().astype(np.float64)
            tot = v.sum()
            if tot > 0:
                v = np.log1p(v * (1e6 / tot))
            rows.append(v)
        return np.vstack(rows)

    def sig_set(im, nm):
        all_m = np.vstack([im, nm])
        keep = np.where((all_m > 0).sum(axis=0) >= 5)[0]
        _, pvals = stats.ttest_ind(im[:, keep], nm[:, keep], axis=0, equal_var=False)
        pvals = np.nan_to_num(pvals, nan=1.0)
        qvals = bh_fdr(pvals)
        return set(int(keep[i]) for i in range(len(keep)) if qvals[i] < 0.05)

    sr = sig_set(pb_mat(ipf_r, c_ipf), pb_mat(norm_r, c_norm))
    sq = sig_set(pb_mat(ipf_q, c_ipf), pb_mat(norm_q, c_norm))
    inter = len(sr & sq)
    union = len(sr | sq)
    jac = float(inter / union) if union > 0 else 1.0
    hm_fp = [g for g, ci in hallmark_col_idx.items() if (ci in sq) and (ci not in sr)]
    return {"n_ipf": len(c_ipf), "n_norm": len(c_norm), "jaccard": round(jac, 4), "n_ref": len(sr), "n_q": len(sq), "hm_fp": hm_fp}


gf = BertForMaskedLM.from_pretrained(GF_DIR, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to(device).eval()
gf_linears = []
for blk in gf.bert.encoder.layer:
    gf_linears.extend([
        blk.attention.self.query, blk.attention.self.key, blk.attention.self.value,
        blk.attention.output.dense, blk.intermediate.dense, blk.output.dense,
    ])


def gf_extract_both(seqs, bs=64):
    """Return both [CLS] and non-[CLS] valid-token MeanPool embeddings in one forward pass."""
    cls_out, mp_out = [], []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            sub = seqs[lo:lo+bs]
            ml = max(len(s) for s in sub)
            ids = np.full((len(sub), ml), PAD_ID, dtype=np.int64)
            am = np.zeros((len(sub), ml), dtype=np.int64)
            for i, s in enumerate(sub):
                ids[i, :len(s)] = s
                am[i, :len(s)] = 1
            t_ids = torch.tensor(ids, device=device)
            t_am = torch.tensor(am, device=device)
            hs = gf(input_ids=t_ids, attention_mask=t_am, output_hidden_states=True).hidden_states[-1].float()
            cls_out.append(hs[:, 0, :].cpu().numpy())
            # Official Geneformer mean_pool: mean over non-CLS valid gene tokens (positions >= 1)
            mp_mask = t_am.clone().float()
            mp_mask[:, 0] = 0.0
            denom = mp_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            mp = (hs * mp_mask.unsqueeze(-1)).sum(dim=1) / denom
            mp_out.append(mp.cpu().numpy())
    return np.concatenate(cls_out, axis=0), np.concatenate(mp_out, axis=0)


tr_seqs = [toks10[i] for i in tr10_idx]
te_seqs = [toks10[i] for i in te10_idx]
cal_seqs_gf = tr_seqs[:256]

print("[Suite A] Extracting BF16 train embeddings ([CLS] & MeanPool) & fitting probes...", flush=True)
tr_cls_bf16, tr_mp_bf16 = gf_extract_both(tr_seqs)
sc_cls = StandardScaler().fit(tr_cls_bf16)
clf_cls = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_cls.transform(tr_cls_bf16), y10[tr10_idx])
sc_mp = StandardScaler().fit(tr_mp_bf16)
clf_mp = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_mp.transform(tr_mp_bf16), y10[tr10_idx])

print("[Suite A] Collecting SmoothQuant/AWQ/LLM.int8 calibration stats on 256 train cells...", flush=True)
gf_act_stats = collect_act_stats(gf_linears, lambda: gf_extract_both(cal_seqs_gf, bs=32))

suite_a = {"cls": {}, "mean_pool": {}}
ref_cache = {}

for sch in SCHEMES:
    ts = time.time()
    saved = apply_scheme(gf_linears, sch, gf_act_stats)
    te_cls, te_mp = gf_extract_both(te_seqs)
    restore_scheme(saved)
    for mode_name, emb, sc, clf in [("cls", te_cls, sc_cls, clf_cls), ("mean_pool", te_mp, sc_mp, clf_mp)]:
        pred = clf.predict(sc.transform(emb))
        acc = float((pred == y10[te10_idx]).mean())
        mac_pct = float((pred == MAC_ID).mean() * 100.0)
        mono_pct = float((pred == MONO_ID).mean() * 100.0)
        if sch == "bf16":
            ref_cache[mode_name] = (emb, pred)
            suite_a[mode_name][sch] = {"acc": round(acc, 4), "mac_pct": round(mac_pct, 2), "mono_pct": round(mono_pct, 2)}
            print(f"  [GF-316M {mode_name:9s} bf16        ] Acc={acc:.4f} Mac%={mac_pct:.2f} Mono%={mono_pct:.2f}", flush=True)
            continue
        emb_ref, pred_ref = ref_cache[mode_name]
        dh = emb - emb_ref
        coh = float(np.linalg.norm(dh.mean(axis=0)) / max(np.linalg.norm(dh, axis=1).mean(), 1e-12))
        cos = float(np.mean(np.sum(emb * emb_ref, axis=1) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(emb_ref, axis=1) + 1e-12)))
        flip_pct = float((pred != pred_ref).mean() * 100.0)
        jsd = comp_jsd(pred, pred_ref, 10)
        m2n = int(((pred_ref == MAC_ID) & (pred == MONO_ID)).sum())
        n2m = int(((pred_ref == MONO_ID) & (pred == MAC_ID)).sum())
        mm_k = round(abs(m2n - n2m) / max(m2n + n2m, 1), 3)
        b2c = int(((pred_ref == BAS_ID) & (pred == CIL_ID)).sum())
        c2b = int(((pred_ref == CIL_ID) & (pred == BAS_ID)).sum())
        mac_de = run_pseudobulk_de(pred_ref, pred, MAC_ID)
        mono_de = run_pseudobulk_de(pred_ref, pred, MONO_ID)
        row = {
            "acc": round(acc, 4), "cos": round(cos, 5), "coh_ratio": round(coh, 4),
            "flip_pct": round(flip_pct, 2), "jsd": round(jsd, 6),
            "mac_pct": round(mac_pct, 2), "mono_pct": round(mono_pct, 2),
            "mac_to_mono": m2n, "mono_to_mac": n2m, "mm_kappa": mm_k,
            "bas_to_cil": b2c, "cil_to_bas": c2b,
            "mac_de": mac_de, "mono_de": mono_de,
        }
        suite_a[mode_name][sch] = row
        print(f"  [GF-316M {mode_name:9s} {sch:11s}] Acc={acc:.4f} cos={cos:.4f} coh={coh:.3f} flip={flip_pct:5.2f}% JSD={jsd:.5f} "
              f"Mac%={mac_pct:5.2f} Mono%={mono_pct:5.2f} M<>Mo={m2n}/{n2m}(k={mm_k:.2f}) "
              f"MacJ={mac_de['jaccard']} MonoJ={mono_de['jaccard']} hm_fp={mono_de['hm_fp']}", flush=True)
    print(f"    (scheme {sch} done in {time.time()-ts:.1f}s)", flush=True)

del gf, gf_linears, gf_act_stats, tr_cls_bf16, tr_mp_bf16, ref_cache
gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# SUITE B: Pretrained 2025 ESMC-600M x 8 Published Quant Schemes (ProteinGym 3 assays)
# ==============================================================================
print("\n==================== [Suite B] 2025 ESMC-600M x 8 Published Quant Schemes (ProteinGym) ====================", flush=True)
esmc = load_esm("esmc600")
etok = esmc.tokenizer
esmc_linears = []
for blk in esmc.transformer.blocks:
    for sub in blk.ffn.modules():
        if isinstance(sub, torch.nn.Linear):
            esmc_linears.append(sub)
    for sub in blk.attn.modules():
        if isinstance(sub, torch.nn.Linear):
            esmc_linears.append(sub)

assays_meta = json.loads(Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/selected_6_assays.json").read_text())
ref_df = pd.read_csv("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")
ref_seq_map = dict(zip(ref_df["DMS_id"], ref_df["target_seq"]))
target_assays = [a for a in assays_meta if any(k in a["DMS_id"] for k in ["MSH2_HUMAN", "HSP82_YEAST", "ADRB2_HUMAN"])]

# Preload 400 single mutants per assay
assay_data = {}
for a in target_assays:
    dms_id = a["DMS_id"]
    wt_seq = ref_seq_map[dms_id]
    df_a = pd.read_csv(a["file"])
    df_a = df_a[~df_a["mutant"].astype(str).str.contains(":")].reset_index(drop=True)
    df_a = df_a.sample(n=min(400, len(df_a)), random_state=SEED).reset_index(drop=True)
    # Parse positions (1-indexed -> +1 for BOS token)
    muts = []
    for mt, sc_val in zip(df_a["mutant"].values, df_a["DMS_score"].values):
        pos = int(mt[1:-1]) - 1
        if 0 <= pos < min(len(wt_seq), 1020):
            muts.append((pos, mt[0], mt[-1], float(sc_val)))
    wt_ids = etok.encode(wt_seq[:1022])
    assay_data[dms_id] = (wt_seq[:1022], wt_ids, muts)

# Calibrate SmoothQuant/AWQ/LLM.int8 on 32 masked sequences from MSH2
first_dms = list(assay_data.keys())[0]
cal_wt_ids = assay_data[first_dms][1]
cal_positions = sorted(set(m[0] for m in assay_data[first_dms][2]))[:32]
MASK_ID = etok.mask_token_id


def run_esmc_cal():
    with torch.inference_mode():
        for lo in range(0, len(cal_positions), 8):
            batch = []
            for p in cal_positions[lo:lo+8]:
                seq = list(cal_wt_ids)
                seq[p + 1] = MASK_ID
                batch.append(seq)
            t = torch.tensor(batch, device=device)
            _ = esmc(sequence_tokens=t)


print("[Suite B] Collecting ESMC-600M SmoothQuant/AWQ/LLM.int8 calibration stats...", flush=True)
esmc_act_stats = collect_act_stats(esmc_linears, run_esmc_cal)


def eval_esmc_assay(wt_ids, muts, bs=16):
    """Compute exact masked-marginal LLR for each mutant by batching unique mutated positions."""
    uniq_pos = sorted(set(m[0] for m in muts))
    pos_logprobs = {}
    with torch.inference_mode():
        for lo in range(0, len(uniq_pos), bs):
            sub_p = uniq_pos[lo:lo+bs]
            batch = []
            for p in sub_p:
                seq = list(wt_ids)
                seq[p + 1] = MASK_ID
                batch.append(seq)
            t = torch.tensor(batch, device=device)
            logits = esmc(sequence_tokens=t).sequence_logits.float()
            for bi, p in enumerate(sub_p):
                pos_logprobs[p] = F.log_softmax(logits[bi, p + 1], dim=-1).cpu().numpy()
    llrs = []
    dms_scores = []
    for pos, wt_aa, mt_aa, dms_val in muts:
        wt_tid = etok.encode(wt_aa, add_special_tokens=False)[0]
        mt_tid = etok.encode(mt_aa, add_special_tokens=False)[0]
        lp = pos_logprobs[pos]
        llrs.append(float(lp[mt_tid] - lp[wt_tid]))
        dms_scores.append(dms_val)
    return np.array(llrs, dtype=np.float64), np.array(dms_scores, dtype=np.float64)


suite_b = {dms: {} for dms in assay_data}
esmc_ref = {}

for sch in SCHEMES:
    ts = time.time()
    saved = apply_scheme(esmc_linears, sch, esmc_act_stats)
    for dms_id, (_wt, wt_ids, muts) in assay_data.items():
        llrs, dms_sc = eval_esmc_assay(wt_ids, muts, bs=16)
        rho = float(stats.spearmanr(llrs, dms_sc).statistic)
        if sch == "bf16":
            esmc_ref[dms_id] = (llrs, rho)
            n_path = int((llrs < -7.5).sum())
            suite_b[dms_id][sch] = {"spearman": round(rho, 4), "n_path_bf16": n_path, "n_muts": len(llrs)}
            print(f"  [ESMC-600M {dms_id[:11]:11s} bf16       ] rho={rho:.4f} n_path(<-7.5)={n_path}/{len(llrs)}", flush=True)
            continue
        ref_llrs, ref_rho = esmc_ref[dms_id]
        shift = float((llrs - ref_llrs).mean())
        mae = float(np.abs(llrs - ref_llrs).mean())
        ref_p = (ref_llrs < -7.5)
        q_p = (llrs < -7.5)
        fn = int((ref_p & (~q_p)).sum())
        fp = int(((~ref_p) & q_p).sum())
        tot = fn + fp
        kap = round(abs(fn - fp) / max(tot, 1), 3)
        suite_b[dms_id][sch] = {
            "spearman": round(rho, 4), "mean_shift": round(shift, 4), "mae": round(mae, 4),
            "fn": fn, "fp": fp, "total_flips": tot, "kappa": kap,
        }
        print(f"  [ESMC-600M {dms_id[:11]:11s} {sch:11s}] rho={rho:.4f} (ref {ref_rho:.4f}) shift={shift:+.3f} FN={fn:2d} FP={fp:2d} tot={tot:2d} k={kap:.3f}", flush=True)
    restore_scheme(saved)
    print(f"    (ESMC scheme {sch} done in {time.time()-ts:.1f}s)", flush=True)

summary = {
    "suite_a_gf316m_hlca": suite_a,
    "suite_b_esmc600_proteingym": suite_b,
    "elapsed_sec": round(time.time() - t0, 1),
}
(OUT_DIR / "published_quant_downstream_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\n[PUBLISHED QUANT DOWNSTREAM BENCHMARK COMPLETE] total elapsed={summary['elapsed_sec']}s", flush=True)
