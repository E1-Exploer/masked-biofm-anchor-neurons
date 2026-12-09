#!/usr/bin/env python3
"""Prospective 1B-parameter scLong (Performer + continuous MSE expression regression) anatomy & causal scan:
1. Load DualEncoderSCFM (1B params) in bfloat16 on RTX 5090.
2. Hook EVERY FFN down-projection Linear layer (in_features > out_features) across mini_encoder, large_encoder, decoder.
3. Run 64 log1p-normalized real human PBMC cells (Kang_IFNB mapped to selected_genes_27k.txt Ensembl IDs).
4. Compute exact 22-model census metrics per layer: top1_abs, top1/mean, top1/top2, top1_cv, and rho(seq_len).
5. Zero-clamp the global peak channel and test causal correlation with gene expression frequency & RPL/RPS genes.
"""
import gc, json, pickle, sys, time
from pathlib import Path
import anndata as ad
import numpy as np
from scipy import sparse, stats
import torch
import torch.nn as nn
torch.qr = lambda a, some=True: torch.linalg.qr(a, mode="reduced" if some else "complete")

t0 = time.time()
sys.path.insert(0, "/cloud/cloud-s3fs/fengzc/scLong-main")
from performer_pytorch_cont.ding_models import DualEncoderSCFM

DATA_DIR = Path("/cloud/cloud-s3fs/fengzc/scLong-data/scLong")
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
OUT_DIR = ROOT / "results_published_quant_downstream"
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

# 1. Load scLong hyperparameters & model
with (DATA_DIR / "gocont_4096_48m_pretrain_1b_mix.pkl").open("rb") as f:
    hp = pickle.load(f)
hp["gene2vec_file"] = str(DATA_DIR / "selected_gene2vec_27k.npy")
print("[scLong] Hyperparams:", {k: v for k, v in hp.items() if k != "gene2vec_file"}, flush=True)

model = DualEncoderSCFM(**hp)
ckpt_path = DATA_DIR / "release_cells/gocont_4096_48m_pretrain_1b_mix_2024-02-05_16-23-37.pth"
print(f"[scLong] Loading 12GB checkpoint {ckpt_path.name}...", flush=True)
ckpt = torch.load(str(ckpt_path), map_location="cpu")
state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"[scLong] Loaded state_dict (missing={len(missing)}, unexpected={len(unexpected)}) in {time.time()-t0:.1f}s", flush=True)
del ckpt, state
gc.collect()

n_params = sum(p.numel() for p in model.parameters())
model = model.to(device=device, dtype=torch.bfloat16).eval()
for p in model.parameters():
    p.requires_grad_(False)
print(f"[scLong] Model ready on GPU in bfloat16: {n_params/1e9:.3f}B params ({time.time()-t0:.1f}s)", flush=True)

# 2. Identify all FFN down-projection Linear layers (in_features > out_features, in_features >= 512)
ffn_layers = []
for name, mod in model.named_modules():
    if isinstance(mod, nn.Linear) and mod.in_features > mod.out_features and mod.in_features >= 512:
        ffn_layers.append((name, mod))
print(f"[scLong] Found {len(ffn_layers)} FFN down-projection layers:", flush=True)
for nm, m in ffn_layers[:6]:
    print(f"  {nm}: {m.in_features} -> {m.out_features}", flush=True)
if len(ffn_layers) > 6:
    print(f"  ... ({len(ffn_layers)-6} more) ... last: {ffn_layers[-1][0]}: {ffn_layers[-1][1].in_features} -> {ffn_layers[-1][1].out_features}", flush=True)

# 3. Prepare 64 real human PBMC cells (Kang_IFNB) mapped to selected_genes_27k.txt Ensembl IDs
with (DATA_DIR / "selected_genes_27k.txt").open("r") as f:
    scfm_genes = [line.strip() for line in f if line.strip()]
scfm_genes_pad = scfm_genes + ["PAD"]
scfm_n = len(scfm_genes_pad)

gf_pkg = next((ROOT / "staging").glob("ctheodoris*/*/geneformer"))
with (gf_pkg / "gene_name_id_dict_gc104M.pkl").open("rb") as f:
    name2ens = pickle.load(f)
sym2ens = {k.upper(): v for k, v in name2ens.items()}
ens2sym = {v: k.upper() for k, v in name2ens.items()}

adata = ad.read_h5ad(str(ROOT / "staging/independent_studies_v1/single_cell/Kang_IFNB/counts.h5ad"))
rng = np.random.default_rng(42)
sel_cells = sorted(rng.choice(adata.n_obs, size=64, replace=False).tolist())
X_sub = adata.X[sel_cells]
if sparse.issparse(X_sub):
    X_sub = X_sub.toarray()
X_sub = X_sub.astype(np.float32)
# Standard log1p(CP10K)
totals = X_sub.sum(axis=1, keepdims=True)
X_log = np.log1p(X_sub / np.maximum(totals, 1.0) * 10000.0)
seq_depths = (X_sub > 0).sum(axis=1).astype(np.float64)

# Map to scfm_genes_pad
ens_to_col = {}
for j, g in enumerate(adata.var_names):
    ens = sym2ens.get(g.upper())
    if ens is not None:
        ens_to_col[ens] = j
X_scfm = np.zeros((64, scfm_n), dtype=np.float32)
matched_idx = []
for k, ens in enumerate(scfm_genes):
    if ens in ens_to_col:
        X_scfm[:, k] = X_log[:, ens_to_col[ens]]
        matched_idx.append(k)
print(f"[DATA] Mapped {len(matched_idx)}/{len(scfm_genes)} scLong genes across 64 PBMC cells", flush=True)

# 4. Hook all FFN down-proj layers: track per-cell mean across sequence tokens (and max across tokens!)
# Memory-safe: for each batch (BS=4), compute mean over seq dim (B, d_ff) and absmax over seq dim (B, d_ff)
layer_cell_means = {nm: [] for nm, _ in ffn_layers}
layer_cell_absmax = {nm: [] for nm, _ in ffn_layers}
hooks = []

for nm, mod in ffn_layers:
    def make_hk(layer_name):
        def hk(_m, inp):
            x = inp[0].detach().float()  # (B, L, d_ff) or (B, d_ff)
            if x.ndim == 3:
                layer_cell_means[layer_name].append(x.mean(dim=1).cpu().numpy())
                layer_cell_absmax[layer_name].append(x.abs().amax(dim=1).cpu().numpy())
            elif x.ndim == 2:
                layer_cell_means[layer_name].append(x.cpu().numpy())
                layer_cell_absmax[layer_name].append(x.abs().cpu().numpy())
        return hk
    hooks.append(mod.register_forward_pre_hook(make_hk(nm)))

BS = 4
with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    for lo in range(0, 64, BS):
        xb = torch.tensor(X_scfm[lo:lo+BS], dtype=torch.bfloat16, device=device)
        out = model(xb, return_encodings=True)
        if lo == 0:
            print("[scLong] Forward output keys:", list(out.keys()) if isinstance(out, dict) else type(out), flush=True)
            if isinstance(out, dict):
                for k, v in out.items():
                    if torch.is_tensor(v):
                        print(f"  out[{k}]: shape={tuple(v.shape)}, dtype={v.dtype}", flush=True)

for h in hooks:
    h.remove()

# 5. Summarize every layer
layer_summaries = []
print("\n=== [PART 1] scLong-1B All-Layer FFN Down-Projection Scan (64 PBMC cells) ===", flush=True)
for idx_l, (nm, mod) in enumerate(ffn_layers):
    if not layer_cell_means[nm]:
        continue
    M = np.concatenate(layer_cell_means[nm], axis=0)      # (64, d_ff)
    A = np.concatenate(layer_cell_absmax[nm], axis=0)     # (64, d_ff)
    mu = M.mean(axis=0)
    sd = M.std(axis=0)
    abs_mu = np.abs(mu)
    order = np.argsort(-abs_mu)
    top1_ch = int(order[0])
    top1_abs = float(abs_mu[top1_ch])
    top2_abs = float(abs_mu[order[1]])
    mean_abs = float(abs_mu.mean())
    iso = top1_abs / max(mean_abs, 1e-12)
    t1_t2 = top1_abs / max(top2_abs, 1e-12)
    cv = float(sd[top1_ch] / max(top1_abs, 1e-12))
    rho_dep, p_dep = stats.spearmanr(M[:, top1_ch], seq_depths)
    # Also check token-level absmax peak
    amax_mean = A.mean(axis=0)
    am_ch = int(np.argmax(amax_mean))
    am_val = float(amax_mean[am_ch])
    am_iso = am_val / max(float(amax_mean.mean()), 1e-12)
    entry = {
        "idx": idx_l, "name": nm, "d_ff": int(mod.in_features),
        "top1_ch": top1_ch, "top1_abs": top1_abs, "top1_mean_ratio": iso,
        "top1_top2": t1_t2, "top1_cv": cv,
        "rho_depth": float(rho_dep) if np.isfinite(rho_dep) else 0.0,
        "p_depth": float(p_dep) if np.isfinite(p_dep) else 1.0,
        "tok_absmax_ch": am_ch, "tok_absmax": am_val, "tok_absmax_iso": am_iso,
    }
    layer_summaries.append(entry)
    print(f"  [{idx_l:02d}] {nm:42s} | ch=#{top1_ch:4d} | abs={top1_abs:7.2f} | iso={iso:6.1f}x | CV={cv:.4f} | rho_dep={entry['rho_depth']:+.3f} | tok_max={am_val:7.2f} ({am_iso:5.1f}x)", flush=True)

# Pick global peak by top1_abs
peak = max(layer_summaries, key=lambda r: r["top1_abs"])
print(f"\n[GLOBAL PEAK by top1_abs] {peak['name']} #{peak['top1_ch']} | abs={peak['top1_abs']:.2f} | iso={peak['top1_mean_ratio']:.1f}x | CV={peak['top1_cv']:.4f} | rho_dep={peak['rho_depth']:+.3f} (p={peak['p_depth']:.2e})", flush=True)

# 6. Causal zero-clamping on the global peak channel (on 16 cells, measuring continuous expression output shift)
# Check if model(xb) without return_encodings returns predicted expression (B, seq_len)
peak_mod = dict(ffn_layers)[peak["name"]]
peak_ch = peak["top1_ch"]

def run_pred(clamp=False):
    preds = []
    hk = None
    if clamp:
        def clamp_hk(_m, inp):
            x = inp[0].clone()
            x[..., peak_ch] = 0.0
            return (x,) + inp[1:]
        hk = peak_mod.register_forward_pre_hook(clamp_hk)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for lo in range(0, 16, BS):
            xb = torch.tensor(X_scfm[lo:lo+BS], dtype=torch.bfloat16, device=device)
            o = model(xb, return_encodings=False)
            if isinstance(o, dict):
                # pick 2D/3D prediction tensor
                t = next((v for v in o.values() if torch.is_tensor(v)), None)
            else:
                t = o
            preds.append(t.detach().float().cpu().numpy())
    if hk is not None:
        hk.remove()
    return np.concatenate(preds, axis=0)

base_p = run_pred(clamp=False)
clamp_p = run_pred(clamp=True)
if base_p.ndim == 3 and base_p.shape[-1] == 1:
    base_p = base_p[..., 0]
    clamp_p = clamp_p[..., 0]
print(f"\n[CAUSAL CLAMP] Output pred shape={base_p.shape}", flush=True)

causal_res = {}
if base_p.ndim == 2 and base_p.shape[1] >= len(scfm_genes):
    delta = (base_p[:, :len(scfm_genes)] - clamp_p[:, :len(scfm_genes)]).mean(axis=0)  # active minus zeroed
    # Empirical detection rate & mean expression across 64 cells
    det_rate = (X_scfm[:, :len(scfm_genes)] > 0).mean(axis=0)
    mean_exp = X_scfm[:, :len(scfm_genes)].mean(axis=0)
    expr_mask = det_rate > 0
    rho_det, p_det = stats.spearmanr(delta[expr_mask], det_rate[expr_mask])
    rho_exp, p_exp = stats.spearmanr(delta[expr_mask], mean_exp[expr_mask])
    # RPL/RPS test
    is_ribo = np.array([ens2sym.get(g, "").startswith(("RPL", "RPS")) for g in scfm_genes])
    ribo_d = delta[is_ribo & expr_mask]
    non_d = delta[(~is_ribo) & expr_mask]
    u_r, p_r = stats.mannwhitneyu(ribo_d, non_d, alternative="two-sided") if len(ribo_d) > 5 else (0, 1.0)
    causal_res = {
        "n_expr_genes": int(expr_mask.sum()),
        "rho_det_rate": float(rho_det), "p_det_rate": float(p_det),
        "rho_mean_expr": float(rho_exp), "p_mean_expr": float(p_exp),
        "mean_abs_delta": float(np.abs(delta[expr_mask]).mean()),
        "ribo_n": int(len(ribo_d)), "ribo_med_delta": float(np.median(ribo_d)),
        "non_ribo_med_delta": float(np.median(non_d)), "ribo_mwu_p": float(p_r),
    }
    print(f"  Active-minus-Zeroed vs detection_rate: rho={rho_det:+.4f} (p={p_det:.2e})", flush=True)
    print(f"  Active-minus-Zeroed vs mean_expr     : rho={rho_exp:+.4f} (p={p_exp:.2e})", flush=True)
    print(f"  RPL/RPS (n={len(ribo_d)}) med={np.median(ribo_d):+.5f} vs non-ribo={np.median(non_d):+.5f} (MWU p={p_r:.2e})", flush=True)

res = {
    "model": "scLong-1B",
    "n_params": n_params,
    "n_ffn_layers": len(ffn_layers),
    "global_peak": peak,
    "layers": layer_summaries,
    "causal_clamp": causal_res,
    "elapsed_sec": time.time() - t0,
}
out_path = OUT_DIR / "sclong_1b_anatomy_scan_summary.json"
out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(f"\n[COMPLETE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
