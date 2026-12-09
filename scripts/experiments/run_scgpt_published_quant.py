#!/usr/bin/env python3
"""Evaluate scGPT-whole-human across ALL 9 Canonical Published Quantization Schemes
on the EXACT same HLCA 230 held-out donors (12,098 test cells) as Geneformer-V2-316M:
  - Both [CLS] and MeanPool readouts
  - 10-class Acc, coh_ratio, Macrophage <-> Monocyte directional flips & |kappa|
  - Strict common-donor IPF vs Normal myeloid Welch DE (MacJ, MonoJ, hm_fp)
"""
import gc, json, sys, time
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
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, SequentialSampler

SCGPT_ROOT = Path("/cloud/cloud-ssd1/scgpt-quant-matrix")
sys.path.insert(0, str(SCGPT_ROOT / "third_party" / "scGPT"))
sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")

from scgpt.data_collator import DataCollator
from scgpt.model import TransformerModel
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import load_pretrained
from run_h4_hlca_stage0 import C2ID, SEED, map_10class, bh_fdr, get_hadamard16

torch.backends.mha.set_fastpath_enabled(False)
t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_published_quant_downstream")
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

E2M1_T = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)
Q16 = get_hadamard16(device, seed=20261112).float()
NF4_LEVELS = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
], device=device, dtype=torch.float32)


def q_int_per_row(x, bits):
    qmax = (1 << (bits - 1)) - 1
    xf = x.float()
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-12)
    return (torch.clamp(torch.round(xf / s), -qmax, qmax) * s).to(x.dtype)


def q_int_group(x, bits, gsize=128):
    qmax = (1 << (bits - 1)) - 1
    K = x.shape[-1]; pad = (gsize - (K % gsize)) % gsize
    xin = F.pad(x, (0, pad)) if pad > 0 else x
    xf = xin.float().reshape(-1, xin.shape[-1] // gsize, gsize)
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-12)
    q = (torch.clamp(torch.round(xf / s), -qmax, qmax) * s).reshape(xin.shape)
    return (q[..., :K] if pad > 0 else q).to(x.dtype)


def q_nf4_b64(w):
    K = w.shape[-1]; pad = (64 - (K % 64)) % 64
    win = F.pad(w, (0, pad)) if pad > 0 else w
    wf = win.float().reshape(-1, win.shape[-1] // 64, 64)
    absmax = torch.clamp(wf.abs().amax(dim=-1, keepdim=True), min=1e-12)
    idx = ((wf / absmax).unsqueeze(-1) - NF4_LEVELS).abs().argmin(dim=-1)
    q = (NF4_LEVELS[idx] * absmax).reshape(win.shape)
    return (q[..., :K] if pad > 0 else q).to(w.dtype)


def rot_block16(x):
    K = x.shape[-1]; pad = (16 - (K % 16)) % 16
    xin = F.pad(x, (0, pad)) if pad > 0 else x
    xf = xin.float().reshape(*xin.shape[:-1], xin.shape[-1] // 16, 16)
    xr = (xf @ Q16).reshape(xin.shape)
    return (xr[..., :K] if pad > 0 else xr).to(x.dtype)


def nvfp4_b16(x):
    K = x.shape[-1]; pad = (16 - (K % 16)) % 16
    xin = F.pad(x, (0, pad)) if pad > 0 else x
    xf = xin.float().reshape(-1, xin.shape[-1] // 16, 16)
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / 6.0, min=1e-12)
    s_fp8 = torch.clamp(s.to(torch.float8_e4m3fn).float(), min=1e-12)
    norm = xf / s_fp8
    idx = (norm.abs().unsqueeze(-1) - E2M1_T).abs().argmin(dim=-1)
    q = (torch.sign(norm) * E2M1_T[idx] * s_fp8).reshape(xin.shape)
    return (q[..., :K] if pad > 0 else q).to(x.dtype)


def collect_act_stats(linears, run_cal_fn):
    max_abs = {id(m): None for m in linears}
    sum_abs = {id(m): None for m in linears}
    cnt = {id(m): 0 for m in linears}
    hooks = []
    for m in linears:
        def mk(mid):
            def hk(_mod, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).abs()
                cm, cs = x.amax(dim=0), x.sum(dim=0)
                if max_abs[mid] is None:
                    max_abs[mid], sum_abs[mid] = cm, cs
                else:
                    max_abs[mid] = torch.maximum(max_abs[mid], cm)
                    sum_abs[mid] = sum_abs[mid] + cs
                cnt[mid] += x.shape[0]
            return hk
        hooks.append(m.register_forward_pre_hook(mk(id(m))))
    run_cal_fn()
    for h in hooks: h.remove()
    assert all(cnt[mid] > 0 for mid in max_abs), f"Some linears not hit: {sum(cnt[mid]==0 for mid in max_abs)}/{len(max_abs)}"
    return {mid: (max_abs[mid], sum_abs[mid] / max(cnt[mid], 1)) for mid in max_abs}


def apply_scheme(linears, scheme, act_stats=None):
    saved = []
    if scheme == "bf16": return saved
    for mod in linears:
        saved.append((mod, mod.forward))
        W = mod.weight.detach()
        b = mod.bias.detach() if mod.bias is not None else None
        if scheme == "w8a8_rtn":
            Wq = q_int_per_row(W, 8)
            mod.forward = (lambda wq, bias: (lambda x: F.linear(q_int_per_row(x, 8), wq, bias)))(Wq, b)
        elif scheme == "smoothquant":
            amax, _ = act_stats[id(mod)]
            wmax = W.float().abs().amax(dim=0)
            s = torch.clamp(amax.clamp(min=1e-5).pow(0.5) / wmax.clamp(min=1e-5).pow(0.5), 1e-3, 1e3).to(W.dtype)
            Wq = q_int_per_row(W * s[None, :], 8); isc = 1.0 / s
            mod.forward = (lambda wq, bias, sc: (lambda x: F.linear(q_int_per_row(x * sc, 8), wq, bias)))(Wq, b, isc)
        elif scheme == "llm_int8":
            amax, _ = act_stats[id(mod)]
            k_out = max(1, int(round(0.01 * W.shape[1])))
            out_idx = torch.topk(amax, k_out).indices
            mask = torch.ones(W.shape[1], dtype=torch.bool, device=device); mask[out_idx] = False
            Wq_in = q_int_per_row(W[:, mask], 8); W_out = W[:, out_idx]
            def mk(wi, wo, bias, msk, oidx):
                return lambda x: F.linear(q_int_per_row(x[..., msk], 8), wi, bias) + F.linear(x.index_select(-1, oidx), wo, None)
            mod.forward = mk(Wq_in, W_out, b, mask, out_idx)
        elif scheme == "nf4_b64":
            Wq = q_nf4_b64(W)
            mod.forward = (lambda wq, bias: (lambda x: F.linear(x, wq, bias)))(Wq, b)
        elif scheme == "w4a16_g128":
            Wq = q_int_group(W, 4, 128)
            mod.forward = (lambda wq, bias: (lambda x: F.linear(x, wq, bias)))(Wq, b)
        elif scheme == "awq_w4a16":
            _, amean = act_stats[id(mod)]
            s = amean.clamp(min=1e-5).pow(0.5)
            s = torch.clamp(s / s.log().mean().exp().clamp(min=1e-5), 1e-2, 1e2).to(W.dtype)
            Wq = q_int_group(W * s[None, :], 4, 128); isc = 1.0 / s
            mod.forward = (lambda wq, bias, sc: (lambda x: F.linear(x * sc, wq, bias)))(Wq, b, isc)
        elif scheme == "quarot_w4a4":
            Wq = q_int_per_row(rot_block16(W), 4)
            mod.forward = (lambda wq, bias: (lambda x: F.linear(q_int_per_row(rot_block16(x), 4), wq, bias)))(Wq, b)
        elif scheme == "nvfp4_off":
            Wq = nvfp4_b16(W)
            mod.forward = (lambda wq, bias: (lambda x: F.linear(nvfp4_b16(x), wq, bias)))(Wq, b)
        elif scheme == "nvfp4_on":
            Wq = nvfp4_b16(rot_block16(W))
            mod.forward = (lambda wq, bias: (lambda x: F.linear(nvfp4_b16(rot_block16(x)), wq, bias)))(Wq, b)
    return saved


def restore_scheme(saved):
    for m, orig in saved: m.forward = orig


SCHEMES = ["bf16", "w8a8_rtn", "smoothquant", "llm_int8", "nf4_b64", "awq_w4a16", "w4a16_g128", "nvfp4_off", "nvfp4_on", "quarot_w4a4"]

# 1. Load scGPT-whole-human
MODEL_DIR = SCGPT_ROOT / "weights" / "scgpt-whole-human"
configs = json.loads((MODEL_DIR / "args.json").read_text())
vocab = GeneVocab.from_file(MODEL_DIR / "vocab.json")
for s in [configs["pad_token"], "<cls>", "<eoc>"]:
    if s not in vocab:
        vocab.append_token(s)
vocab.set_default_index(vocab[configs["pad_token"]])

model = TransformerModel(
    ntoken=len(vocab),
    d_model=configs["embsize"],
    nhead=configs["nheads"],
    d_hid=configs["d_hid"],
    nlayers=configs["nlayers"],
    nlayers_cls=configs["n_layers_cls"],
    n_cls=1,
    vocab=vocab,
    dropout=configs["dropout"],
    pad_token=configs["pad_token"],
    pad_value=configs["pad_value"],
    do_mvc=True,
    do_dab=False,
    use_batch_labels=False,
    domain_spec_batchnorm=False,
    explicit_zero_prob=False,
    use_fast_transformer=False,
    fast_transformer_backend="flash",
    pre_norm=False,
)
load_pretrained(model, torch.load(MODEL_DIR / "best_model.pt", map_location="cpu", weights_only=False), verbose=False)
model = model.to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)

linears = [m for l in model.transformer_encoder.layers for m in (l.linear1, l.linear2)]
print(f"[scGPT] Loaded whole-human: {len(linears)} encoder FFN Linear modules (fastpath disabled)", flush=True)

# 2. Load HLCA 230 held-out donors (EXACT same split as Geneformer-V2-316M)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
idx10 = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
y10 = np.array([C2ID[c] for c in df10["cls10"]], dtype=np.int64)
rng_sp = np.random.default_rng(SEED)
ud = df10.groupby("donor_id", observed=True)["disease"].first().reset_index()
tr_d, te_d = set(), set()
for _, grp in ud.groupby("disease", observed=True):
    ds = list(grp["donor_id"].values); rng_sp.shuffle(ds); h = len(ds) // 2
    tr_d.update(ds[:h]); te_d.update(ds[h:])
tr_i = np.where(df10["donor_id"].isin(tr_d).values)[0]
te_i = np.where(df10["donor_id"].isin(te_d).values)[0]
print(f"[HLCA] Train={len(tr_i)} ({len(tr_d)} donors) Test={len(te_i)} ({len(te_d)} donors)", flush=True)

adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
sym_col = "feature_name" if "feature_name" in adata.raw.var.columns else "original_gene_symbols"
syms = [str(s) for s in adata.raw.var[sym_col]]
kc, kv = [], []
for j, s in enumerate(syms):
    if s in vocab:
        kc.append(j); kv.append(vocab[s])
    elif s.upper() in vocab:
        kc.append(j); kv.append(vocab[s.upper()])
kc = np.array(kc, dtype=np.int64); kv = np.array(kv, dtype=np.int64)
print(f"[HLCA] Matched {len(kc)} genes to scGPT vocab", flush=True)

orig_all = df10["orig_idx"].values.astype(np.int64)
ord_a = np.argsort(orig_all); inv_a = np.argsort(ord_a)
mat_all = adata.raw.X[orig_all[ord_a]]
mat_all = (mat_all.tocsr() if sp.issparse(mat_all) else sp.csr_matrix(mat_all))[inv_a][:, kc].tocsr()

pad_id = vocab[configs["pad_token"]]
cls_id = vocab["<cls>"]
pad_val = configs["pad_value"]
MAX_LEN = 512  # fast & faithful to official scGPT gene-binning

class HLCADataset(torch.utils.data.Dataset):
    def __init__(self, row_indices):
        self.rows = row_indices
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows[idx]
        st, ed = mat_all.indptr[r], mat_all.indptr[r + 1]
        cols = mat_all.indices[st:ed]; vals = mat_all.data[st:ed].astype(np.float32)
        genes = np.insert(kv[cols], 0, cls_id)
        values = np.insert(vals, 0, pad_val)
        return {"id": idx, "genes": torch.from_numpy(genes).long(), "expressions": torch.from_numpy(values).float()}

collator = DataCollator(
    do_padding=True, pad_token_id=pad_id, pad_value=pad_val,
    do_mlm=False, do_binning=True, max_length=MAX_LEN,
    sampling=True, keep_first_n_tokens=1,
)

def materialize(row_indices, bs=64):
    torch.manual_seed(0); np.random.seed(0)
    ds = HLCADataset(row_indices)
    loader = DataLoader(ds, batch_size=bs, sampler=SequentialSampler(ds), collate_fn=collator, num_workers=0)
    gs, es = [], []
    for b in loader:
        gs.append(b["gene"].cpu()); es.append(b["expr"].cpu())
    return gs, es

print("[scGPT] Materializing tokenized batches...", flush=True)
tr_gs, tr_es = materialize(tr_i)
te_gs, te_es = materialize(te_i)

def extract(gs, es, max_batches=None):
    co, mo = [], []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            for bi, (g, e) in enumerate(zip(gs, es)):
                if max_batches is not None and bi >= max_batches: break
                g = g.to(device, non_blocking=True)
                e = e.to(device, non_blocking=True)
                mask = g.eq(pad_id)
                h = model._encode(g, e, src_key_padding_mask=mask).float()
                co.append(h[:, 0, :].cpu().numpy())
                valid = (~mask).float(); valid[:, 0] = 0.0
                mo.append(((h * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1.0)).cpu().numpy())
    return np.concatenate(co, 0), np.concatenate(mo, 0)

tr_c, tr_m = extract(tr_gs, tr_es)
sc_c = StandardScaler().fit(tr_c); clf_c = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_c.transform(tr_c), y10[tr_i])
sc_m = StandardScaler().fit(tr_m); clf_m = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_m.transform(tr_m), y10[tr_i])
act_stats = collect_act_stats(linears, lambda: extract(tr_gs, tr_es, max_batches=4))

# Prepare strict common-donor IPF vs Normal myeloid DE matrix (top 2000 HVG)
te_df = df10.iloc[te_i].reset_index(drop=True)
te_orig = te_df["orig_idx"].values.astype(np.int64)
ord_t = np.argsort(te_orig); inv_t = np.argsort(ord_t)
X_te_raw = adata.raw.X[te_orig[ord_t]]
X_te_raw = (X_te_raw.tocsr() if sp.issparse(X_te_raw) else sp.csr_matrix(X_te_raw))[inv_t].tocsr()
rs = np.asarray(X_te_raw.sum(axis=1)).ravel(); rs[rs == 0] = 1.0
X_te_norm = sp.diags(1e4 / rs) @ X_te_raw; X_te_norm.data = np.log1p(X_te_norm.data)
g_mean = np.asarray(X_te_norm.mean(axis=0)).ravel()
X2 = X_te_norm.copy(); X2.data **= 2
g_var = np.asarray(X2.mean(axis=0)).ravel() - g_mean ** 2
hvg_idx = np.argsort(-g_var)[:2000]
X_hvg = X_te_norm[:, hvg_idx].toarray().astype(np.float32)
gene_names_hvg = np.array(syms)[hvg_idx]
HALLMARKS = {"SPP1", "MMP7", "POSTN", "COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "CCL18", "CHIT1", "LGMN", "GPNMB", "TREM2", "FABP4", "MARCO", "S100A8", "S100A9", "VCAN", "FCN1", "CD14", "LYZ", "IL1B", "CXCL8"}

te_donors = te_df["donor_id"].astype(str).values
te_dis = te_df["disease"].astype(str).values
MAC_ID, MONO_ID = C2ID["Macrophage"], C2ID["Monocyte"]

def run_pb_de(pred, target_id, common_donors=None):
    mask = (pred == target_id) & np.isin(te_dis, ["normal", "pulmonary fibrosis"])
    d_list, y_list, x_list = [], [], []
    for d in np.unique(te_donors[mask]):
        if common_donors is not None and d not in common_donors: continue
        m = mask & (te_donors == d)
        if m.sum() < 3: continue
        d_list.append(d); y_list.append(1 if te_dis[m][0] == "pulmonary fibrosis" else 0); x_list.append(X_hvg[m].mean(0))
    if sum(y_list) < 3 or (len(y_list) - sum(y_list)) < 3: return set(), set(d_list)
    Xpb = np.vstack(x_list); ypb = np.array(y_list)
    _, pvals = stats.ttest_ind(Xpb[ypb == 1], Xpb[ypb == 0], axis=0, equal_var=False)
    pvals = np.nan_to_num(pvals, nan=1.0)
    fdr = bh_fdr(pvals)
    lfc = Xpb[ypb == 1].mean(0) - Xpb[ypb == 0].mean(0)
    degs = set(gene_names_hvg[(fdr < 0.05) & (np.abs(lfc) > 0.25)])
    return degs, set(d_list)

print("\n==================== [scGPT-whole-human] x 9 Published Quant Schemes (HLCA 230 Donors) ====================", flush=True)
res = {"cls": {}, "mean_pool": {}}; ref = {}
for sch in SCHEMES:
    saved = apply_scheme(linears, sch, act_stats)
    tc, tm = extract(te_gs, te_es)
    restore_scheme(saved)
    for ro, emb, sc, clf in [("cls", tc, sc_c, clf_c), ("mean_pool", tm, sc_m, clf_m)]:
        pred = clf.predict(sc.transform(emb))
        acc = float((pred == y10[te_i]).mean())
        if sch == "bf16":
            mac_ref, mac_d = run_pb_de(pred, MAC_ID)
            mono_ref, mono_d = run_pb_de(pred, MONO_ID)
            ref[ro] = (emb, pred, mac_ref, mac_d, mono_ref, mono_d)
            res[ro][sch] = {"acc": round(acc, 4), "n_mac_deg": len(mac_ref), "n_mono_deg": len(mono_ref)}
            print(f"  [scGPT-53M    {ro:9s} bf16       ] Acc={acc:.4f} MacDEG={len(mac_ref)} MonoDEG={len(mono_ref)}", flush=True)
            continue
        re_, rp, mac_ref, mac_d, mono_ref, mono_d = ref[ro]
        dh = emb - re_
        coh = float(np.linalg.norm(dh.mean(0)) / max(np.linalg.norm(dh, axis=1).mean(), 1e-12))
        m2n = int(((rp == MAC_ID) & (pred == MONO_ID)).sum())
        n2m = int(((rp == MONO_ID) & (pred == MAC_ID)).sum())
        flips = m2n + n2m
        kap = round(abs(m2n - n2m) / max(flips, 1), 3)
        mac_q, mac_dq = run_pb_de(pred, MAC_ID); com_mac = mac_d & mac_dq
        mac_ref_c, _ = run_pb_de(rp, MAC_ID, com_mac); mac_q_c, _ = run_pb_de(pred, MAC_ID, com_mac)
        mac_j = len(mac_ref_c & mac_q_c) / max(len(mac_ref_c | mac_q_c), 1)
        mono_q, mono_dq = run_pb_de(pred, MONO_ID); com_mono = mono_d & mono_dq
        mono_ref_c, _ = run_pb_de(rp, MONO_ID, com_mono); mono_q_c, _ = run_pb_de(pred, MONO_ID, com_mono)
        mono_j = len(mono_ref_c & mono_q_c) / max(len(mono_ref_c | mono_q_c), 1)
        hm_fp = sorted(((mac_q_c - mac_ref_c) | (mono_q_c - mono_ref_c)) & HALLMARKS)
        res[ro][sch] = {
            "acc": round(acc, 4), "coh": round(coh, 4),
            "m2n": m2n, "n2m": n2m, "kappa": kap,
            "mac_jaccard": round(mac_j, 4), "mono_jaccard": round(mono_j, 4),
            "hm_fp": hm_fp,
        }
        print(f"  [scGPT-53M    {ro:9s} {sch:11s}] Acc={acc:.4f} coh={coh:.3f} Mac<->Mono={m2n}:{n2m} (k={kap:.3f}) MacJ={mac_j:.3f} MonoJ={mono_j:.3f} hm_fp={hm_fp}", flush=True)

(OUT_DIR / "scgpt_published_quant_summary.json").write_text(json.dumps(res, indent=2))
print(f"\n[scGPT COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
