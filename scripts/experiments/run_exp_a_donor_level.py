#!/usr/bin/env python3
"""~35-second donor-level aggregation (n=207 held-out donors, 512 cells, 38,001 masked tokens)
for Experiment A on Geneformer-V2-316M:
- Exact same seed=2026, identical held-out donors & masked positions as run_exp_ab_functional_and_downsampling.py.
- Computes donor-level mean ΔCE (arm - Original) + 2,000-bootstrap 95% CI + donor-level paired Wilcoxon p.
- Direct donor-level trade-off contrast: T = ΔCE(Low_or_Mid) - ΔCE(High) comparing
  2a_Zero_1785_CLS vs 4_MagMatched_Top5_Ctrl_CLS AND exact fraction preserved by 3b_MeanClamp_1785_CLS (95% CI).
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch
from transformers import BertForMaskedLM

sys.path.insert(0, "/cloud/cloud-ssd1/paper2_cross_model_validation")
import run_exp_ab_functional_and_downsampling as exp_ab

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
HLCA_RES = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
OUT_DIR = ROOT / "results_published_quant_downstream"
device = torch.device("cuda")

# Load model, meta, tokens, vocab exactly as exp_ab
torch.manual_seed(exp_ab.SEED)
model = BertForMaskedLM.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)

meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
with (HLCA_RES / "hlca_eval_30k_tokens.pkl").open("rb") as f:
    td = pickle.load(f)
tokens = td["tokens"] if isinstance(td, dict) else td
with (GF_DIR / "token_dictionary_gc104M.pkl").open("rb") as f:
    vocab = pickle.load(f)
gf_pkg = next((ROOT / "staging").glob("ctheodoris*/*/geneformer"))
with (gf_pkg / "gene_name_id_dict_gc104M.pkl").open("rb") as f:
    name2ens = pickle.load(f)

ids, genes, special = exp_ab.vocab_info(model, vocab)
counts, _ = exp_ab.panel_frequencies(tokens, ids, genes, special)
prev = counts / float(len(tokens))

# Reproduce EXACT 512 cells & masked batches from exp_ab
donors_sorted = sorted(meta["donor_id"].astype(str).unique())
held_out = set(donors_sorted[len(donors_sorted) // 2:])
eligible = [i for i in range(len(meta)) if str(meta.at[i, "donor_id"]) in held_out and len(tokens[i]) >= 64]
rng = np.random.default_rng(exp_ab.SEED)
selected = sorted(rng.choice(eligible, size=512, replace=False).tolist())
cell_donors = np.array([str(meta.at[i, "donor_id"]) for i in selected])
uniq_donors = sorted(set(cell_donors))
print(f"[DONORS] {len(selected)} cells across {len(uniq_donors)} held-out donors", flush=True)

batches = exp_ab.masked_batches(tokens, selected, ids, genes, np.random.default_rng(exp_ab.SEED + 1))

# Collect all masked target tokens & their strata
all_targets = np.concatenate([b.targets for b in batches])
p_t = prev[all_targets]
q90 = float(np.quantile(p_t, 0.90))
q50 = float(np.quantile(p_t, 0.50))

# Baseline pass to get mu_1785_cls and top-5 magnitude-matched controls in L17
l17_dense = model.bert.encoder.layer[16].output.dense
cls_acts = []
def collect_hk(_m, inp):
    cls_acts.append(inp[0][:, 0, :].detach().float().cpu().numpy())
h = l17_dense.register_forward_pre_hook(collect_hk)
with torch.inference_mode():
    for b in batches:
        _ = model(input_ids=b.ids.to(device), attention_mask=b.attention.to(device))
h.remove()
cls_mat = np.concatenate(cls_acts, axis=0)
mu_1785 = float(cls_mat[:, 1785].mean())
mean_abs = np.abs(cls_mat).mean(axis=0)
mean_abs[1785] = -1.0
ctrl_chs = np.argsort(-mean_abs)[:5].tolist()
print(f"[CTRL] mu_1785={mu_1785:.4f}, top-5 mag-matched L17 controls={ctrl_chs}", flush=True)

# Evaluate per-cell stratum CE loss for each arm
def eval_per_cell_ce(hook_fn=None):
    hk = l17_dense.register_forward_pre_hook(hook_fn) if hook_fn is not None else None
    cell_ce = {s: np.full(len(selected), np.nan, dtype=np.float64) for s in ["Overall", "High_freq", "Mid_freq", "Low_freq", "MidLow_freq"]}
    offset = 0
    with torch.inference_mode():
        for b in batches:
            logits = model(input_ids=b.ids.to(device), attention_mask=b.attention.to(device)).logits.float()
            sel_logits = logits[b.rows, b.cols, :]  # (M, V)
            tgt = torch.from_numpy(b.targets).to(device)
            ce = torch.nn.functional.cross_entropy(sel_logits, tgt, reduction="none").cpu().numpy()
            pr = prev[b.targets]
            for local_r in range(len(b.ids)):
                m_cell = (b.rows == local_r)
                if not np.any(m_cell): continue
                c_ce = ce[m_cell]
                c_pr = pr[m_cell]
                g_idx = offset + local_r
                cell_ce["Overall"][g_idx] = float(c_ce.mean())
                m_hi = c_pr >= q90
                m_md = (c_pr >= q50) & (c_pr < q90)
                m_lo = c_pr < q50
                m_ml = c_pr < q90
                if np.any(m_hi): cell_ce["High_freq"][g_idx] = float(c_ce[m_hi].mean())
                if np.any(m_md): cell_ce["Mid_freq"][g_idx] = float(c_ce[m_md].mean())
                if np.any(m_lo): cell_ce["Low_freq"][g_idx] = float(c_ce[m_lo].mean())
                if np.any(m_ml): cell_ce["MidLow_freq"][g_idx] = float(c_ce[m_ml].mean())
            offset += len(b.ids)
    if hk is not None:
        hk.remove()
    return cell_ce

def make_zero_cls(ch):
    def hk(_m, inp):
        x = inp[0].clone()
        x[:, 0, ch] = 0.0
        return (x,) + inp[1:]
    return hk

def make_mean_cls(ch, val):
    def hk(_m, inp):
        x = inp[0].clone()
        x[:, 0, ch] = val
        return (x,) + inp[1:]
    return hk

base_ce = eval_per_cell_ce(None)
zero_ce = eval_per_cell_ce(make_zero_cls(1785))
mean_ce = eval_per_cell_ce(make_mean_cls(1785, mu_1785))
ctrl_list = [eval_per_cell_ce(make_zero_cls(c)) for c in ctrl_chs]
ctrl_ce = {s: np.nanmean(np.stack([c[s] for c in ctrl_list], axis=0), axis=0) for s in base_ce}

# Aggregate deltas (arm - base) to DONOR level (n=207 donors!)
def to_donor_deltas(arm_ce):
    out = {}
    for s in ["Overall", "High_freq", "Mid_freq", "Low_freq", "MidLow_freq"]:
        diff = arm_ce[s] - base_ce[s]
        df = pd.DataFrame({"donor": cell_donors, "d": diff}).dropna()
        out[s] = df.groupby("donor")["d"].mean()
    return out

d_zero = to_donor_deltas(zero_ce)
d_mean = to_donor_deltas(mean_ce)
d_ctrl = to_donor_deltas(ctrl_ce)

boot_rng = np.random.default_rng(2026)
B = 2000
def summarize_vec(arr):
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    bs_means = np.array([arr[boot_rng.integers(0, len(arr), len(arr))].mean() for _ in range(B)])
    p_w = float(stats.wilcoxon(arr, alternative="two-sided").pvalue) if np.any(arr != 0) else 1.0
    return {
        "n_donors": int(len(arr)),
        "mean": float(arr.mean()),
        "ci95": [float(np.percentile(bs_means, 2.5)), float(np.percentile(bs_means, 97.5))],
        "wilcoxon_p": p_w,
    }

summary = {"n_held_out_donors": len(uniq_donors), "n_cells": len(selected), "n_masked_tokens": int(len(all_targets)),
           "ctrl_channels": ctrl_chs, "arms": {}, "contrasts": {}}

print(f"\n=== Donor-Level ΔCE Summary (n={len(uniq_donors)} held-out donors, B={B} bootstrap) ===", flush=True)
for aname, dd in [("Zero_1785_CLS", d_zero), ("MeanClamp_1785_CLS", d_mean), ("MagMatched_Top5_Ctrl", d_ctrl)]:
    summary["arms"][aname] = {}
    print(f"\n[{aname}]", flush=True)
    for s in ["Overall", "High_freq", "Mid_freq", "Low_freq", "MidLow_freq"]:
        st = summarize_vec(dd[s].values)
        summary["arms"][aname][s] = st
        print(f"  {s:12s} (n={st['n_donors']:3d}): mean={st['mean']:+.5f}  95% CI [{st['ci95'][0]:+.5f}, {st['ci95'][1]:+.5f}]  p={st['wilcoxon_p']:.2e}", flush=True)

# Direct donor-level High-vs-Low/Mid trade-off: T = ΔCE(MidLow_freq) - ΔCE(High_freq)
common = d_zero["High_freq"].index.intersection(d_zero["MidLow_freq"].index).intersection(d_ctrl["High_freq"].index).intersection(d_mean["High_freq"].index)
T_zero = (d_zero["MidLow_freq"].loc[common] - d_zero["High_freq"].loc[common]).values
T_mean = (d_mean["MidLow_freq"].loc[common] - d_mean["High_freq"].loc[common]).values
T_ctrl = (d_ctrl["MidLow_freq"].loc[common] - d_ctrl["High_freq"].loc[common]).values

# Also High vs Low_freq specifically
T_zero_lo = (d_zero["Low_freq"].loc[common] - d_zero["High_freq"].loc[common]).values
T_ctrl_lo = (d_ctrl["Low_freq"].loc[common] - d_ctrl["High_freq"].loc[common]).values

st_Tz = summarize_vec(T_zero)
st_Tm = summarize_vec(T_mean)
st_Tc = summarize_vec(T_ctrl)
st_diff_zc = summarize_vec(T_zero - T_ctrl)
st_diff_zc_lo = summarize_vec(T_zero_lo - T_ctrl_lo)

# Bootstrap 95% CI for fraction of #1785 trade-off preserved by MeanClamp: 1 - mean(T_mean)/mean(T_zero)
pres_boot = []
n_c = len(common)
for _ in range(B):
    idx = boot_rng.integers(0, n_c, n_c)
    tz_m = T_zero[idx].mean()
    tm_m = T_mean[idx].mean()
    if abs(tz_m) > 1e-8:
        pres_boot.append(1.0 - tm_m / tz_m)
pres_pt = float(1.0 - T_mean.mean() / T_zero.mean())
pres_ci = [float(np.percentile(pres_boot, 2.5)), float(np.percentile(pres_boot, 97.5))]

summary["contrasts"] = {
    "n_common_donors": int(n_c),
    "T_zero_MidLow_minus_High": st_Tz,
    "T_mean_MidLow_minus_High": st_Tm,
    "T_ctrl_MidLow_minus_High": st_Tc,
    "Target_minus_Ctrl_MidLow_vs_High": st_diff_zc,
    "Target_minus_Ctrl_Low_vs_High": st_diff_zc_lo,
    "MeanClamp_preserved_fraction": {"point": pres_pt, "ci95": pres_ci},
}
print(f"\n=== Direct Donor-Level Trade-Off Contrasts (n={n_c} donors) ===", flush=True)
print(f"  T(Zero_1785) [MidLow - High] : {st_Tz['mean']:+.5f}  95% CI [{st_Tz['ci95'][0]:+.5f}, {st_Tz['ci95'][1]:+.5f}]  p={st_Tz['wilcoxon_p']:.2e}", flush=True)
print(f"  T(MeanClamp) [MidLow - High] : {st_Tm['mean']:+.5f}  95% CI [{st_Tm['ci95'][0]:+.5f}, {st_Tm['ci95'][1]:+.5f}]  p={st_Tm['wilcoxon_p']:.2e}", flush=True)
print(f"  T(Top5_Ctrl) [MidLow - High] : {st_Tc['mean']:+.5f}  95% CI [{st_Tc['ci95'][0]:+.5f}, {st_Tc['ci95'][1]:+.5f}]  p={st_Tc['wilcoxon_p']:.2e}", flush=True)
print(f"  Zero_1785 - Top5_Ctrl (MidLow-High): {st_diff_zc['mean']:+.5f}  95% CI [{st_diff_zc['ci95'][0]:+.5f}, {st_diff_zc['ci95'][1]:+.5f}]  p={st_diff_zc['wilcoxon_p']:.2e}", flush=True)
print(f"  Zero_1785 - Top5_Ctrl (Low-High)   : {st_diff_zc_lo['mean']:+.5f}  95% CI [{st_diff_zc_lo['ci95'][0]:+.5f}, {st_diff_zc_lo['ci95'][1]:+.5f}]  p={st_diff_zc_lo['wilcoxon_p']:.2e}", flush=True)
print(f"  MeanClamp preserved fraction       : {pres_pt*100:.1f}%  95% CI [{pres_ci[0]*100:.1f}%, {pres_ci[1]*100:.1f}%]", flush=True)

out_path = OUT_DIR / "exp_a_donor_level_summary.json"
out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Export per-donor, per-stratum Source Data CSV for Fig 2d reproducibility
rows_csv = []
for donor in uniq_donors:
    row = {"donor_id": donor}
    for aname, dd in [("Zero_1785_CLS", d_zero), ("MeanClamp_1785_CLS", d_mean), ("MagMatched_Top5_Ctrl", d_ctrl)]:
        for s in ["Overall", "High_freq", "Mid_freq", "Low_freq", "MidLow_freq"]:
            row[f"{aname}_{s}_dCE"] = float(dd[s].loc[donor]) if donor in dd[s].index else np.nan
    rows_csv.append(row)
csv_path = OUT_DIR / "SourceData_Fig2d_donor_masked_loss.csv"
pd.DataFrame(rows_csv).to_csv(csv_path, index=False)
print(f"\n[COMPLETE] Saved {out_path} & {csv_path} ({len(rows_csv)} donors) in {time.time()-t0:.1f}s", flush=True)
