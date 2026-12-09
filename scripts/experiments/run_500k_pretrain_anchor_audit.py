#!/usr/bin/env python3
"""~25-second audit of emergent anchor neurons across ALL 7 from-scratch 500k-cell pretrained checkpoints:
  - M0_Baseline (seed 1)
  - M1_Unbound (seeds 20261205, 20261206, 20261207)
  - M2_TechCond (seeds 20261205, 20261206, 20261207)
For each checkpoint on 256 real HLCA lung cells:
  1. Scan all 6 layers' FFN down-projection inputs at [CLS]: top1_abs, top1/mean, top1_cv, rho(seq_len).
  2. Zero-clamp the peak channel at [CLS] (and all tokens) through forward_mlm -> correlate vocabulary logit
     shifts across all 20,272 genes against empirical lung Top-200 gene frequency (rho_freq, p_freq)
     and test RPL/RPS ribosomal suppression (mwu_p) + 10 same-layer random controls!
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import Stage0CellModel

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
HLCA_RES = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
OUT_DIR = ROOT / "results" / "expansion"
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

# 1. Load HLCA panel tokens & gene dictionaries
meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
with (HLCA_RES / "hlca_eval_30k_tokens.pkl").open("rb") as f:
    td = pickle.load(f)
tokens = td["tokens"] if isinstance(td, dict) else td

GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
with (GF_DIR / "token_dictionary_gc104M.pkl").open("rb") as f:
    ens2tok = pickle.load(f)
gf_pkg = next((ROOT / "staging").glob("ctheodoris*/*/geneformer"))
with (gf_pkg / "gene_name_id_dict_gc104M.pkl").open("rb") as f:
    name2ens = pickle.load(f)

vocab_size = max(ens2tok.values()) + 1
pad_id = ens2tok["<pad>"]
mask_id = ens2tok["<mask>"]
special = {tid for k, tid in ens2tok.items() if k.startswith("<") and k.endswith(">")}
valid_gene_ids = np.array(sorted(tid for tid in ens2tok.values() if tid not in special))
ribo_ids = np.array(sorted({ens2tok[ens] for sym, ens in name2ens.items() if ens in ens2tok and sym.upper().startswith(("RPL", "RPS"))}))

# Empirical lung Top-200 frequency across all 35,649 cells
top200_freq = np.zeros(vocab_size, dtype=np.float64)
for seq in tokens:
    g = [t for t in seq[:512] if t not in special][:200]
    for t in set(g):
        top200_freq[t] += 1.0
top200_freq /= len(tokens)

# Select 256 deterministic lung cells
rng = np.random.default_rng(2026)
sel = sorted(rng.choice(len(tokens), size=256, replace=False).tolist())
MAX_L = 512
seqs = [tokens[i][:MAX_L] for i in sel]
seq_lens = np.array([len(tokens[i]) for i in sel], dtype=np.float64)
# Frozen standardization from Methods (log_l_mu=7.2573, log_l_sd=0.7237)
tech_z_all = ((np.log1p(seq_lens) - 7.2573) / 0.7237).astype(np.float32)

ids = np.full((256, MAX_L), pad_id, dtype=np.int64)
msk = np.zeros((256, MAX_L), dtype=bool)
for r, s in enumerate(seqs):
    ids[r, :len(s)] = s
    msk[r, :len(s)] = True
ids_t = torch.from_numpy(ids).to(device)
msk_t = torch.from_numpy(msk).to(device)
tz_t = torch.from_numpy(tech_z_all[:, None]).to(device)

# Also create masked copy (1 masked position per cell at position 5) for @[MASK] check
ids_m = ids_t.clone()
ids_m[:, 5] = mask_id

ckpts = [
    ("M0_Baseline_s05", "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M0_Baseline.pt"),
    ("M1_Unbound_s05",  "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M1_Unbound.pt"),
    ("M1_Unbound_s06",  "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M1_Unbound_s20261206.pt"),
    ("M1_Unbound_s07",  "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M1_Unbound_s20261207.pt"),
    ("M2_TechCond_s05", "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M2_TechCond.pt"),
    ("M2_TechCond_s06", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M2_TechCond_s20261206.pt"),
    ("M2_TechCond_s07", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M2_TechCond_s20261207.pt"),
]

results = {}
print("=== 500k-Cell From-Scratch Pretrained Checkpoints: Emergent Anchor Neuron Audit ===", flush=True)
for cname, cpath in ckpts:
    ck = torch.load(cpath, map_location="cpu")
    cfg = ck["cfg"]
    sd = ck["state_dict"]
    vs = sd["tok_emb.weight"].shape[0]
    model = Stage0CellModel(vs, cfg).to(device=device, dtype=torch.float32).eval()
    model.load_state_dict(sd)
    for p in model.parameters():
        p.requires_grad_(False)

    # Find FFN down-proj linear in each block
    ffn_downs = []
    for li, blk in enumerate(model.blocks):
        cand = [m for m in blk.modules() if isinstance(m, nn.Linear) and m.in_features > m.out_features]
        ffn_downs.append((li, cand[-1]))

    # Hook all 6 layers at [CLS]
    layer_acts = {li: [] for li, _ in ffn_downs}
    hooks = []
    for li, mod in ffn_downs:
        def make_hk(idx_l):
            def hk(_m, inp):
                layer_acts[idx_l].append(inp[0][:, 0, :].detach().float().cpu().numpy())
            return hk
        hooks.append(mod.register_forward_pre_hook(make_hk(li)))

    BS = 64
    use_tz = bool(cfg.get("tech_film", False))
    with torch.inference_mode():
        for lo in range(0, 256, BS):
            tz = tz_t[lo:lo+BS] if use_tz else None
            _ = model.forward_mlm(ids_t[lo:lo+BS], msk_t[lo:lo+BS], tech_z=tz)
    for h in hooks:
        h.remove()

    # Find peak layer by top1_abs
    layer_info = []
    for li, mod in ffn_downs:
        M = np.concatenate(layer_acts[li], axis=0)  # (256, d_ff)
        abs_mu = np.abs(M.mean(axis=0))
        ch = int(np.argmax(abs_mu))
        t1 = float(abs_mu[ch])
        iso = t1 / max(float(abs_mu.mean()), 1e-12)
        cv = float(M[:, ch].std() / max(t1, 1e-12))
        rho_d = float(stats.spearmanr(M[:, ch], seq_lens).statistic)
        layer_info.append({"layer": li + 1, "ch": ch, "top1_abs": t1, "iso": iso, "cv": cv, "rho_depth": rho_d, "mod": mod})

    peak = max(layer_info, key=lambda r: r["top1_abs"])
    p_mod, p_ch = peak["mod"], peak["ch"]

    # Causal zero-clamping of peak channel -> measure @[CLS] (clamp pos 0) & @[MASK] (clamp all pos) logit shift vs top200_freq
    def get_mean_logits(in_ids, pos_idx, clamp_ch=None, clamp_all=False):
        hk = None
        if clamp_ch is not None:
            def chk(_m, inp):
                x = inp[0].clone()
                if clamp_all:
                    x[:, :, clamp_ch] = 0.0
                else:
                    x[:, 0, clamp_ch] = 0.0
                return (x,) + inp[1:]
            hk = p_mod.register_forward_pre_hook(chk)
        acc = np.zeros(vs, dtype=np.float64)
        with torch.inference_mode():
            for lo in range(0, 256, BS):
                tz = tz_t[lo:lo+BS] if use_tz else None
                lg = model.forward_mlm(in_ids[lo:lo+BS], msk_t[lo:lo+BS], tech_z=tz)[:, pos_idx, :].float().cpu().numpy()
                acc += lg.sum(axis=0)
        if hk is not None:
            hk.remove()
        return acc / 256.0

    vg = valid_gene_ids[valid_gene_ids < vs]
    rb = ribo_ids[ribo_ids < vs]
    non_rb = np.setdiff1d(vg, rb)

    base_cls = get_mean_logits(ids_t, 0, None)
    zero_cls = get_mean_logits(ids_t, 0, p_ch, clamp_all=False)
    diff_cls = base_cls - zero_cls
    rho_cls, p_cls = stats.spearmanr(diff_cls[vg], top200_freq[vg])

    base_msk = get_mean_logits(ids_m, 5, None)
    zero_msk = get_mean_logits(ids_m, 5, p_ch, clamp_all=True)
    diff_msk = base_msk - zero_msk
    rho_msk, p_msk = stats.spearmanr(diff_msk[vg], top200_freq[vg])
    _, p_ribo_cls = stats.mannwhitneyu(diff_cls[rb], diff_cls[non_rb], alternative="two-sided")
    _, p_ribo_msk = stats.mannwhitneyu(diff_msk[rb], diff_msk[non_rb], alternative="two-sided")

    # 10 random channels in the same layer
    d_ff = p_mod.in_features
    r_chs = rng.choice([c for c in range(d_ff) if c != p_ch], size=10, replace=False)
    r_rhos_cls, r_rhos_msk = [], []
    for rc in r_chs:
        zc = get_mean_logits(ids_t, 0, int(rc), clamp_all=False)
        r_rhos_cls.append(float(stats.spearmanr((base_cls - zc)[vg], top200_freq[vg]).statistic))
        zm = get_mean_logits(ids_m, 5, int(rc), clamp_all=True)
        r_rhos_msk.append(float(stats.spearmanr((base_msk - zm)[vg], top200_freq[vg]).statistic))

    entry = {
        "cfg_summary": {k: cfg.get(k) for k in ["name", "pool_mode", "tech_film", "act_cap", "n_layers", "d_model", "d_ff"] if k in cfg},
        "peak_layer": f"L{peak['layer']}/6", "peak_ch": p_ch,
        "top1_abs": round(peak["top1_abs"], 3), "iso": round(peak["iso"], 1),
        "cv": round(peak["cv"], 4), "rho_depth": round(peak["rho_depth"], 3),
        "cls_rho_freq": round(float(rho_cls), 4), "cls_p_freq": float(p_cls),
        "msk_rho_freq": round(float(rho_msk), 4), "msk_p_freq": float(p_msk),
        "ribo_cls_med_diff": float(np.median(diff_cls[rb]) - np.median(diff_cls[non_rb])),
        "ribo_cls_p": float(p_ribo_cls),
        "ribo_msk_med_diff": float(np.median(diff_msk[rb]) - np.median(diff_msk[non_rb])),
        "ribo_msk_p": float(p_ribo_msk),
        "rand10_cls_rho_mean": round(float(np.nanmean(r_rhos_cls)), 4),
        "rand10_msk_rho_mean": round(float(np.nanmean(r_rhos_msk)), 4),
        "all_layers": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "mod"} for r in layer_info],
    }
    results[cname] = entry
    print(f"  {cname:16s} | {entry['peak_layer']} #{p_ch:4d} | abs={entry['top1_abs']:6.2f} | iso={entry['iso']:5.1f}x | CV={entry['cv']:.4f} | rho_dep={entry['rho_depth']:+.3f} | @[CLS] rho={entry['cls_rho_freq']:+.3f}(r={entry['rand10_cls_rho_mean']:+.3f}) | @[MSK] rho={entry['msk_rho_freq']:+.3f}(r={entry['rand10_msk_rho_mean']:+.3f}) | ribo_msk={entry['ribo_msk_med_diff']:+.3f}({entry['ribo_msk_p']:.1e})", flush=True)

out_path = OUT_DIR / "pretrain_500k_anchor_audit_summary.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"\n[COMPLETE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
