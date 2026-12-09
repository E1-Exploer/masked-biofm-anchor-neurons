#!/usr/bin/env python3
"""T5: Cross-modal real masked cross-entropy trade-off & ESM-2-150M exception diagnosis.
1. NT-v2-500M (L29 #1558): 256 held-out HepG2 DNA sequences, 15% real masked 6-mers.
2. ESM-2-650M (L28 #315): 128 distinct ProteinGym wild-type proteins, 15% real masked AAs.
3. ESM-2-150M (L29 #632): same 128 proteins — physicochemical & positional diagnosis + masked CE.
"""
import gc, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
OUT_DIR = ROOT / "results_published_quant_downstream"
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

SWISSPROT_FREQ = {
    "A": 8.25, "R": 5.53, "N": 4.06, "D": 5.45, "C": 1.38,
    "Q": 3.93, "E": 6.75, "G": 7.07, "H": 2.27, "I": 5.96,
    "L": 9.66, "K": 5.84, "M": 2.42, "F": 3.86, "P": 4.70,
    "S": 6.56, "T": 5.34, "W": 1.09, "Y": 2.92, "V": 6.87,
}
KD_HYDRO = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
MW = {
    "A": 89.1, "R": 174.2, "N": 132.1, "D": 133.1, "C": 121.2,
    "Q": 146.2, "E": 147.1, "G": 75.1, "H": 155.2, "I": 131.2,
    "L": 131.2, "K": 146.2, "M": 149.2, "F": 165.2, "P": 115.1,
    "S": 105.1, "T": 119.1, "W": 204.2, "Y": 181.2, "V": 117.1,
}
AROM = {a: (1.0 if a in {"F", "W", "Y"} else 0.0) for a in SWISSPROT_FREQ}
CHARGE = {a: (1.0 if a in {"K", "R"} else (-1.0 if a in {"D", "E"} else 0.0)) for a in SWISSPROT_FREQ}
AA20 = list(SWISSPROT_FREQ.keys())
SP_VEC = np.array([SWISSPROT_FREQ[a] for a in AA20], dtype=np.float64)

HIGH_AA = {"L", "A", "G", "V", "E"}
LOW_AA = {"W", "C", "H", "M", "Y"}

def boot_ci(arr, n_boot=20000, seed=42):
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    rng_b = np.random.default_rng(seed)
    idx = rng_b.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.mean(arr)), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

def safe_wilcoxon(diff):
    diff = np.asarray(diff, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 5 or np.allclose(diff, 0.0):
        return 1.0
    return float(stats.wilcoxon(diff, alternative="two-sided").pvalue)

def summarize_paired_ce(nat_df, arm_df, label):
    res = {"label": label}
    for col in ["high", "mid", "low", "all"]:
        d = (arm_df[col] - nat_df[col]).to_numpy(dtype=np.float64)
        m, lo, hi = boot_ci(d)
        p = safe_wilcoxon(d)
        res[col] = {"mean": round(m, 6), "ci95": [round(lo, 6), round(hi, 6)], "wilcoxon_p": p, "n": int(np.isfinite(d).sum())}
    valid = np.isfinite(arm_df["low"] - nat_df["low"]) & np.isfinite(arm_df["high"] - nat_df["high"])
    T = ((arm_df["low"] - nat_df["low"]) - (arm_df["high"] - nat_df["high"])).to_numpy(dtype=np.float64)[valid]
    tm, tlo, thi = boot_ci(T)
    res["T_low_minus_high"] = {"mean": round(tm, 6), "ci95": [round(tlo, 6), round(thi, 6)], "wilcoxon_p": safe_wilcoxon(T), "n_paired": int(valid.sum())}
    return res, T, valid

results = {}

# ==============================================================================
# PART 1: NT-v2-500M (L29 #1558) on 256 held-out HepG2 regulatory DNA sequences
# ==============================================================================
print("=== PART 1: NT-v2-500M L29 #1558 Real 15% Masked DNA 6-mer CE ===", flush=True)
mpra = pd.read_parquet(ROOT / "staging/independent_studies_v1/genome/Agarwal_HepG2/lentimpra-hepg2.parquet", columns=["sequence"])
all_dna = [str(s).upper() for s in mpra["sequence"].dropna() if set(str(s).upper()).issubset({"A", "C", "G", "T"}) and len(str(s)) >= 180]
ref_dna = all_dna[:2000]
held_dna = all_dna[2000:2256]

nt_dir = str(next(Path("/root/.cache/huggingface/hub/models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species/snapshots").iterdir()))
nt_m = AutoModelForMaskedLM.from_pretrained(nt_dir, trust_remote_code=True, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
nt_t = AutoTokenizer.from_pretrained(nt_dir, trust_remote_code=True, local_files_only=True)
vocab = nt_t.get_vocab()
id2tok = {i: t for t, i in vocab.items()}
kmer_ids = set(i for t, i in vocab.items() if len(t) == 6 and set(t).issubset({"A", "C", "G", "T"}))

cnt = Counter()
for s in ref_dna:
    for i in range(0, len(s) - 5, 6):
        cnt[s[i:i+6]] += 1
kmer_list = sorted(list(kmer_ids))
kfreq_arr = np.array([cnt[id2tok[i]] for i in kmer_list], dtype=np.float64)
q90 = np.quantile(kfreq_arr, 0.90)
q50 = np.quantile(kfreq_arr, 0.50)
id_to_bin = {}
for i, f in zip(kmer_list, kfreq_arr):
    if f >= q90: id_to_bin[i] = "high"
    elif f >= q50: id_to_bin[i] = "mid"
    else: id_to_bin[i] = "low"

# Pre-tokenize and mask 15% of 6-mer tokens per held-out sequence
rng = np.random.default_rng(20261209)
nt_batches = []
total_masked_nt = 0
for seq in held_dna:
    enc = nt_t(seq, return_tensors="pt", truncation=True, max_length=64)
    ids = enc["input_ids"][0].clone()
    valid_pos = [p for p in range(1, len(ids)) if int(ids[p]) in kmer_ids]
    n_mask = max(2, int(round(0.15 * len(valid_pos))))
    mpos = sorted(rng.choice(valid_pos, size=min(n_mask, len(valid_pos)), replace=False).tolist())
    orig_toks = [int(ids[p]) for p in mpos]
    ids_masked = ids.clone()
    for p in mpos:
        ids_masked[p] = nt_t.mask_token_id
    nt_batches.append((ids_masked, enc["attention_mask"][0], mpos, orig_toks))
    total_masked_nt += len(mpos)

# First pass: collect Layer-29 FC2 input stats to find top-5 magnitude-matched controls and channel #1558 mean
fc2_nt = nt_m.esm.encoder.layer[28].output.dense
abs_sum = torch.zeros(fc2_nt.in_features, device=device)
val_sum_1558 = 0.0
cls_val_sum_1558 = 0.0
tok_cnt = 0
seq_cnt = 0
def stat_hk(_m, inp):
    global val_sum_1558, cls_val_sum_1558, tok_cnt, seq_cnt
    x = inp[0].detach().float()
    abs_sum.add_(x.abs().sum(dim=(0, 1)))
    val_sum_1558 += float(x[:, :, 1558].sum())
    cls_val_sum_1558 += float(x[:, 0, 1558].sum())
    tok_cnt += x.shape[0] * x.shape[1]
    seq_cnt += x.shape[0]
hk = fc2_nt.register_forward_pre_hook(stat_hk)
with torch.inference_mode():
    for lo in range(0, len(nt_batches), 32):
        sub = nt_batches[lo:lo+32]
        inp_ids = torch.stack([b[0] for b in sub]).to(device)
        attn = torch.stack([b[1] for b in sub]).to(device)
        _ = nt_m(input_ids=inp_ids, attention_mask=attn)
hk.remove()
mean_abs = (abs_sum / tok_cnt).cpu().numpy()
mean_1558_all = val_sum_1558 / tok_cnt
mean_1558_cls = cls_val_sum_1558 / seq_cnt
order = np.argsort(-mean_abs)
top5_nt = [int(c) for c in order if int(c) != 1558][:5]
print(f"  NT-v2-500M held-out={len(nt_batches)} seqs, masked={total_masked_nt} 6-mers, #1558 mean_all={mean_1558_all:.3f}, mean_cls={mean_1558_cls:.3f}, top5_ctrl={top5_nt}", flush=True)

def eval_nt_arm(mode="native", ch=1558, val=0.0):
    hk = None
    if mode == "clamp_all":
        def pre(_m, inp):
            x = inp[0].clone(); x[:, :, ch] = val; return (x,)
        hk = fc2_nt.register_forward_pre_hook(pre)
    elif mode == "clamp_cls":
        def pre(_m, inp):
            x = inp[0].clone(); x[:, 0, ch] = val; return (x,)
        hk = fc2_nt.register_forward_pre_hook(pre)
    rows = []
    with torch.inference_mode():
        for lo in range(0, len(nt_batches), 32):
            sub = nt_batches[lo:lo+32]
            inp_ids = torch.stack([b[0] for b in sub]).to(device)
            attn = torch.stack([b[1] for b in sub]).to(device)
            logits = nt_m(input_ids=inp_ids, attention_mask=attn).logits.float()
            for bi, (_, _, mpos, orig_toks) in enumerate(sub):
                pos_t = torch.tensor(mpos, device=device)
                tgt_t = torch.tensor(orig_toks, device=device)
                ce = F.cross_entropy(logits[bi, pos_t], tgt_t, reduction="none").cpu().numpy()
                bins = [id_to_bin[t] for t in orig_toks]
                row = {"all": float(np.mean(ce))}
                for bn in ["high", "mid", "low"]:
                    vals = [ce[k] for k, b in enumerate(bins) if b == bn]
                    row[bn] = float(np.mean(vals)) if vals else np.nan
                rows.append(row)
    if hk: hk.remove()
    return pd.DataFrame(rows)

nt_nat = eval_nt_arm("native")
nt_zero_all = eval_nt_arm("clamp_all", 1558, 0.0)
nt_zero_cls = eval_nt_arm("clamp_cls", 1558, 0.0)
nt_mean_all = eval_nt_arm("clamp_all", 1558, mean_1558_all)
nt_ctrls = [eval_nt_arm("clamp_all", c, 0.0) for c in top5_nt]
nt_ctrl_mean = sum(nt_ctrls) / len(nt_ctrls)

res_za, T_za, v_za = summarize_paired_ce(nt_nat, nt_zero_all, "zero_all")
res_zc, T_zc, v_zc = summarize_paired_ce(nt_nat, nt_zero_cls, "zero_cls_only")
res_ma, T_ma, v_ma = summarize_paired_ce(nt_nat, nt_mean_all, "mean_all")
res_ct, T_ct, v_ct = summarize_paired_ce(nt_nat, nt_ctrl_mean, "top5_ctrl_mean")
diff_vs_ctrl = T_za - T_ct
dm, dlo, dhi = boot_ci(diff_vs_ctrl)
dp = safe_wilcoxon(diff_vs_ctrl)
rec_mean = 1.0 - (res_ma["T_low_minus_high"]["mean"] / res_za["T_low_minus_high"]["mean"]) if abs(res_za["T_low_minus_high"]["mean"]) > 1e-9 else np.nan

print(f"  [NT-v2-500M zero_all] High={res_za['high']['mean']:+.5f} (p={res_za['high']['wilcoxon_p']:.3g}) | Mid={res_za['mid']['mean']:+.5f} | Low={res_za['low']['mean']:+.5f} (p={res_za['low']['wilcoxon_p']:.3g}) | All={res_za['all']['mean']:+.5f} | T(Low-High)={res_za['T_low_minus_high']['mean']:+.5f} (p={res_za['T_low_minus_high']['wilcoxon_p']:.3g})", flush=True)
print(f"  [NT-v2-500M zero_cls] T(Low-High)={res_zc['T_low_minus_high']['mean']:+.5f} (p={res_zc['T_low_minus_high']['wilcoxon_p']:.3g}) | All={res_zc['all']['mean']:+.5f}", flush=True)
print(f"  [NT-v2-500M top5_ctrl] T(Low-High)={res_ct['T_low_minus_high']['mean']:+.5f} (p={res_ct['T_low_minus_high']['wilcoxon_p']:.3g}) | Target-Ctrl={dm:+.5f} (p={dp:.3g}) | MeanClamp recovery={rec_mean*100:.1f}%", flush=True)

results["nt_v2_500m"] = {
    "n_seqs": len(nt_batches), "n_masked_tokens": total_masked_nt, "top5_ctrl": top5_nt,
    "mean_1558_all": round(mean_1558_all, 4), "mean_1558_cls": round(mean_1558_cls, 4),
    "zero_all": res_za, "zero_cls_only": res_zc, "mean_all": res_ma, "top5_ctrl_arm": res_ct,
    "target_minus_top5_ctrl": {"mean": round(dm, 6), "ci95": [round(dlo, 6), round(dhi, 6)], "wilcoxon_p": dp},
    "mean_clamp_recovery_frac": round(float(rec_mean), 4) if np.isfinite(rec_mean) else None,
}
del nt_m; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# PART 2 & 3: ESM-2-650M (L28 #315) & ESM-2-150M (L29 #632) on 128 distinct proteins
# ==============================================================================
ref_df = pd.read_csv(ROOT / "staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")
uniq_prots = []
seen = set()
for _, r in ref_df.iterrows():
    seq = str(r["target_seq"]).strip().upper()
    if seq in seen: continue
    if 60 <= len(seq) <= 510 and set(seq).issubset(set(AA20)):
        seen.add(seq)
        uniq_prots.append((str(r["DMS_id"]), seq))
    if len(uniq_prots) >= 128:
        break
print(f"\n=== Loaded {len(uniq_prots)} distinct ProteinGym wild-type proteins ===", flush=True)

def run_esm_audit(tag, model_dir, layer_idx, target_ch, run_phys_diag=False):
    print(f"\n=== [{tag}] L{layer_idx+1} #{target_ch} Real 15% Masked AA CE ===", flush=True)
    m = AutoModelForMaskedLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    aa_ids = [tok.convert_tokens_to_ids(a) for a in AA20]
    id_to_aa = {tok.convert_tokens_to_ids(a): a for a in AA20}
    fc2 = m.esm.encoder.layer[layer_idx].output.dense

    rng_p = np.random.default_rng(20261209)
    p_batches = []
    total_m = 0
    for pid, seq in uniq_prots:
        enc = tok(seq, return_tensors="pt", truncation=True, max_length=512)
        ids = enc["input_ids"][0].clone()
        # Exclude position 0 (<cls>), position 1 (start Met), and last (<eos>)
        valid_pos = [p for p in range(2, len(ids) - 1) if int(ids[p]) in id_to_aa]
        n_mask = max(5, int(round(0.15 * len(valid_pos))))
        mpos = sorted(rng_p.choice(valid_pos, size=min(n_mask, len(valid_pos)), replace=False).tolist())
        orig_toks = [int(ids[p]) for p in mpos]
        ids_m = ids.clone()
        for p in mpos:
            ids_m[p] = tok.mask_token_id
        p_batches.append((ids_m, enc["attention_mask"][0], mpos, orig_toks))
        total_m += len(mpos)

    # Stats pass
    abs_sum = torch.zeros(fc2.in_features, device=device)
    cls_abs_sum = torch.zeros(fc2.in_features, device=device)
    cls_vals = []
    body_vals = []
    tok_cnt = 0
    def s_hk(_m, inp):
        nonlocal tok_cnt
        x = inp[0].detach().float()
        abs_sum.add_(x.abs().sum(dim=(0, 1)))
        cls_abs_sum.add_(x[:, 0, :].abs().sum(dim=0))
        cls_vals.append(float(x[0, 0, target_ch]))
        body_vals.append(float(x[0, 1:, target_ch].mean()))
        tok_cnt += x.shape[0] * x.shape[1]
    hk = fc2.register_forward_pre_hook(s_hk)
    with torch.inference_mode():
        for ids_m, attn, _, _ in p_batches:
            _ = m(input_ids=ids_m.unsqueeze(0).to(device), attention_mask=attn.unsqueeze(0).to(device))
    hk.remove()
    cls_mean_abs = (cls_abs_sum / len(p_batches)).cpu().numpy()
    top5 = [int(c) for c in np.argsort(-cls_mean_abs) if int(c) != target_ch][:5]
    c_arr = np.array(cls_vals)
    b_arr = np.array(body_vals)
    cls_mean = float(c_arr.mean())
    cls_cv = float(c_arr.std() / max(abs(cls_mean), 1e-8))
    body_mean = float(b_arr.mean())
    sel_ratio = abs(cls_mean) / max(abs(body_mean), 1e-8)
    print(f"  {tag}: n_prots={len(p_batches)}, masked={total_m}, cls_mean={cls_mean:.3f} (CV={cls_cv:.4f}), body_mean={body_mean:.4f}, CLS/body={sel_ratio:.1f}x, top5_ctrl={top5}", flush=True)

    def eval_p_arm(mode="native", ch=target_ch, val=0.0):
        hk = None
        if mode == "clamp_all":
            def pre(_m, inp):
                x = inp[0].clone(); x[:, :, ch] = val; return (x,)
            hk = fc2.register_forward_pre_hook(pre)
        elif mode == "clamp_cls":
            def pre(_m, inp):
                x = inp[0].clone(); x[:, 0, ch] = val; return (x,)
            hk = fc2.register_forward_pre_hook(pre)
        rows = []
        cls_lgs = []
        mask_lgs = []
        with torch.inference_mode():
            for ids_m, attn, mpos, orig_toks in p_batches:
                logits = m(input_ids=ids_m.unsqueeze(0).to(device), attention_mask=attn.unsqueeze(0).to(device)).logits[0].float()
                cls_lgs.append(logits[0, aa_ids].cpu().numpy())
                pos_t = torch.tensor(mpos, device=device)
                mask_lgs.append(logits[pos_t][:, aa_ids].mean(dim=0).cpu().numpy())
                tgt_t = torch.tensor(orig_toks, device=device)
                ce = F.cross_entropy(logits[pos_t], tgt_t, reduction="none").cpu().numpy()
                aas = [id_to_aa[t] for t in orig_toks]
                row = {"all": float(np.mean(ce))}
                for bn, filt in [("high", lambda a: a in HIGH_AA), ("low", lambda a: a in LOW_AA), ("mid", lambda a: a not in HIGH_AA and a not in LOW_AA)]:
                    vals = [ce[k] for k, a in enumerate(aas) if filt(a)]
                    row[bn] = float(np.mean(vals)) if vals else np.nan
                rows.append(row)
        if hk: hk.remove()
        return pd.DataFrame(rows), np.mean(cls_lgs, axis=0), np.mean(mask_lgs, axis=0)

    p_nat, nat_cls_lg, nat_mask_lg = eval_p_arm("native")
    p_za, za_cls_lg, za_mask_lg = eval_p_arm("clamp_all", target_ch, 0.0)
    p_zc, zc_cls_lg, zc_mask_lg = eval_p_arm("clamp_cls", target_ch, 0.0)
    p_mc, _, _ = eval_p_arm("clamp_cls", target_ch, cls_mean)
    p_ctrls = [eval_p_arm("clamp_all", c, 0.0)[0] for c in top5]
    p_ctrl_mean = sum(p_ctrls) / len(p_ctrls)

    res_za, T_za, _ = summarize_paired_ce(p_nat, p_za, "zero_all")
    res_zc, T_zc, _ = summarize_paired_ce(p_nat, p_zc, "zero_cls_only")
    res_mc, T_mc, _ = summarize_paired_ce(p_nat, p_mc, "mean_cls")
    res_ct, T_ct, _ = summarize_paired_ce(p_nat, p_ctrl_mean, "top5_ctrl_mean")
    diff_c = T_za - T_ct
    dm, dlo, dhi = boot_ci(diff_c)
    dp = safe_wilcoxon(diff_c)

    print(f"  [{tag} zero_all] High={res_za['high']['mean']:+.5f} (p={res_za['high']['wilcoxon_p']:.3g}) | Mid={res_za['mid']['mean']:+.5f} | Low={res_za['low']['mean']:+.5f} (p={res_za['low']['wilcoxon_p']:.3g}) | All={res_za['all']['mean']:+.5f} (p={res_za['all']['wilcoxon_p']:.3g}) | T={res_za['T_low_minus_high']['mean']:+.5f} (p={res_za['T_low_minus_high']['wilcoxon_p']:.3g})", flush=True)
    print(f"  [{tag} zero_cls] T={res_zc['T_low_minus_high']['mean']:+.5f} (p={res_zc['T_low_minus_high']['wilcoxon_p']:.3g}) | All={res_zc['all']['mean']:+.5f} (p={res_zc['all']['wilcoxon_p']:.3g})", flush=True)
    print(f"  [{tag} top5_ctrl] T={res_ct['T_low_minus_high']['mean']:+.5f} | Target-Ctrl={dm:+.5f} (p={dp:.3g})", flush=True)

    out_d = {
        "n_prots": len(p_batches), "n_masked_tokens": total_m, "top5_ctrl": top5,
        "cls_mean": round(cls_mean, 4), "cls_cv": round(cls_cv, 4), "body_mean": round(body_mean, 4), "cls_body_ratio": round(sel_ratio, 2),
        "zero_all": res_za, "zero_cls_only": res_zc, "mean_cls": res_mc, "top5_ctrl_arm": res_ct,
        "target_minus_top5_ctrl": {"mean": round(dm, 6), "ci95": [round(dlo, 6), round(dhi, 6)], "wilcoxon_p": dp},
    }

    # Physicochemical diagnosis of active - zero logit shift at @CLS and @MASK
    dc = nat_cls_lg - za_cls_lg
    dm_lg = nat_mask_lg - za_mask_lg
    props = {
        "swissprot_freq": SP_VEC,
        "hydrophobicity_KD": np.array([KD_HYDRO[a] for a in AA20]),
        "molecular_weight": np.array([MW[a] for a in AA20]),
        "aromaticity": np.array([AROM[a] for a in AA20]),
        "net_charge": np.array([CHARGE[a] for a in AA20]),
    }
    diag = {"cls_corr": {}, "mask_corr": {}}
    for pname, pvec in props.items():
        rc, pc = stats.spearmanr(dc, pvec)
        rm, pm = stats.spearmanr(dm_lg, pvec)
        diag["cls_corr"][pname] = {"rho": round(float(rc), 4), "p": float(pc)}
        diag["mask_corr"][pname] = {"rho": round(float(rm), 4), "p": float(pm)}
    ord_c = np.argsort(dc)
    diag["cls_top5_suppressed"] = [(AA20[i], round(float(dc[i]), 4)) for i in ord_c[:5]]
    diag["cls_top5_boosted"] = [(AA20[i], round(float(dc[i]), 4)) for i in ord_c[-5:][::-1]]
    out_d["physicochemical_diag"] = diag
    if run_phys_diag:
        print(f"  [{tag} PHYS DIAG @CLS]", diag["cls_corr"], flush=True)
        print(f"  [{tag} @CLS suppressed]:", diag["cls_top5_suppressed"], "boosted:", diag["cls_top5_boosted"], flush=True)
        print(f"  [{tag} PHYS DIAG @MASK]", diag["mask_corr"], flush=True)

    del m; gc.collect(); torch.cuda.empty_cache()
    return out_d

e650_dir = str(next(Path("/root/.cache/huggingface/hub/models--facebook--esm2_t33_650M_UR50D/snapshots").iterdir()))
e150_dir = str(next((ROOT / "staging/facebook__esm2_t30_150M_UR50D").iterdir()))

results["esm2_650m"] = run_esm_audit("esm2_650m", e650_dir, 27, 315, run_phys_diag=True)
results["esm2_150m"] = run_esm_audit("esm2_150m", e150_dir, 28, 632, run_phys_diag=True)

out_path = OUT_DIR / "t5_cross_modal_masked_loss_summary.json"
out_path.write_text(json.dumps(results, indent=2))
print(f"\n[T5 COMPLETE] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
