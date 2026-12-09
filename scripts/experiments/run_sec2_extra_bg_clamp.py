#!/usr/bin/env python3
"""45-second cross-scale & cross-modal background-subtraction check:
  1. ESM-2-150M (L29 #632, CV=0.049) -> 20-AA frequency Spearman rho + rand10 ctrl
  2. NT-v2-500M (L29 #1558, DNA 6-mer MLM) -> 4,096 6-mer frequency Spearman rho on HepG2 DNA + rand10 ctrl
"""
import gc, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
OUT_DIR = ROOT / "results_published_quant_downstream"
device = torch.device("cuda")

SWISSPROT_FREQ = {
    "A": 8.25, "R": 5.53, "N": 4.06, "D": 5.45, "C": 1.38,
    "Q": 3.93, "E": 6.75, "G": 7.07, "H": 2.27, "I": 5.96,
    "L": 9.66, "K": 5.84, "M": 2.42, "F": 3.86, "P": 4.70,
    "S": 6.56, "T": 5.34, "W": 1.09, "Y": 2.92, "V": 6.87,
}
AA20 = list(SWISSPROT_FREQ.keys())
SP_VEC = np.array([SWISSPROT_FREQ[a] for a in AA20], dtype=np.float64)
out = {}

# 1. ESM-2-150M: Layer 29 (idx 28), channel #632
print("==================== [ESM-2-150M] Causal Clamping L29 #632 ====================", flush=True)
ref_df = pd.read_csv(ROOT / "staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")
rng = np.random.default_rng(42)
probe_items = []
for prefix in ["MSH2_HUMAN", "HSP82_YEAST", "ADRB2_HUMAN"]:
    wt = str(ref_df[ref_df["DMS_id"].str.startswith(prefix)]["target_seq"].iloc[0])
    for pos in rng.choice(np.arange(1, min(len(wt) - 1, 500)), size=32, replace=False):
        probe_items.append((prefix, wt, int(pos)))

e150_dir = str(next((ROOT / "staging/facebook__esm2_t30_150M_UR50D").iterdir()))
e150 = AutoModelForMaskedLM.from_pretrained(e150_dir, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
t150 = AutoTokenizer.from_pretrained(e150_dir, local_files_only=True)
aa_ids = [t150.convert_tokens_to_ids(a) for a in AA20]
fc2 = e150.esm.encoder.layer[28].output.dense

def run_e150(ch=None):
    co, mo = [], []
    hk = None
    if ch is not None:
        def pre(_m, inp):
            x = inp[0].clone(); x[:, :, ch] = 0.0; return (x,)
        hk = fc2.register_forward_pre_hook(pre)
    with torch.inference_mode():
        for _, wt, pos in probe_items:
            enc = t150(wt, return_tensors="pt", truncation=True, max_length=512).to(device)
            enc["input_ids"][0, pos + 1] = t150.mask_token_id
            lg = e150(**enc).logits[0].float()
            co.append(lg[0, aa_ids].cpu().numpy()); mo.append(lg[pos + 1, aa_ids].cpu().numpy())
    if hk: hk.remove()
    return np.mean(co, 0), np.mean(mo, 0)

bc, bm = run_e150(None)
cc, cm = run_e150(632)
dc, dm = bc - cc, bm - cm
rc, pc = stats.spearmanr(dc, SP_VEC); rm, pm = stats.spearmanr(dm, SP_VEC)
ord_c = np.argsort(dc)
sup_c = [(AA20[i], round(float(dc[i]), 4), SWISSPROT_FREQ[AA20[i]]) for i in ord_c[:5]]
bst_c = [(AA20[i], round(float(dc[i]), 4), SWISSPROT_FREQ[AA20[i]]) for i in ord_c[-5:][::-1]]
rand_r = []
for rch in rng.choice([i for i in range(fc2.in_features) if i != 632], size=10, replace=False):
    xc, _ = run_e150(int(rch))
    rand_r.append(float(stats.spearmanr(bc - xc, SP_VEC)[0]))
print(f"  [ESM-2-150M L29#632 @CLS]  rho(SP)={rc:+.4f} (p={pc:.4g}) | rand10 mean={np.mean(rand_r):+.4f} (|rho|={np.mean(np.abs(rand_r)):.4f})", flush=True)
print(f"     Suppressed: {sup_c}", flush=True)
print(f"     Boosted:    {bst_c}", flush=True)
print(f"  [ESM-2-150M L29#632 @MASK] rho(SP)={rm:+.4f} (p={pm:.4g})", flush=True)
out["esm2_150m"] = {
    "cls_rho_sp": round(float(rc), 4), "cls_p_sp": float(pc),
    "mask_rho_sp": round(float(rm), 4), "mask_p_sp": float(pm),
    "rand10_cls_mean_rho": round(float(np.mean(rand_r)), 4),
    "top5_suppressed": sup_c, "top5_boosted": bst_c,
}
del e150; gc.collect(); torch.cuda.empty_cache()

# 2. NT-v2-500M: Layer 29 (idx 28), channel #1558 on HepG2 DNA 6-mers
print("\n==================== [NT-v2-500M] Causal Clamping L29 #1558 (DNA 6-mers) ====================", flush=True)
mpra = pd.read_parquet(ROOT / "staging/independent_studies_v1/genome/Agarwal_HepG2/lentimpra-hepg2.parquet", columns=["sequence"])
dna_seqs = [str(s).upper() for s in mpra["sequence"].dropna().iloc[:2000] if set(str(s).upper()).issubset({"A", "C", "G", "T"})]
nt_dir = str(next(Path("/root/.cache/huggingface/hub/models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species/snapshots").iterdir()))
nt_m = AutoModelForMaskedLM.from_pretrained(nt_dir, trust_remote_code=True, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
nt_t = AutoTokenizer.from_pretrained(nt_dir, trust_remote_code=True, local_files_only=True)
vocab = nt_t.get_vocab()
kmer_ids = sorted([idx for tok, idx in vocab.items() if len(tok) == 6 and set(tok).issubset({"A", "C", "G", "T"})])
id2tok = {idx: tok for tok, idx in vocab.items()}

# Count empirical 6-mer frequencies across 2,000 human HepG2 sequences
cnt = Counter()
for s in dna_seqs:
    for i in range(0, len(s) - 5, 6):
        cnt[s[i:i+6]] += 1
kmer_freq = np.array([cnt[id2tok[i]] for i in kmer_ids], dtype=np.float64)

fc2_nt = nt_m.esm.encoder.layer[28].output.dense
probe_dna = dna_seqs[:64]

def run_nt(ch=None):
    co, mo = [], []
    hk = None
    if ch is not None:
        def pre(_m, inp):
            x = inp[0].clone(); x[:, :, ch] = 0.0; return (x,)
        hk = fc2_nt.register_forward_pre_hook(pre)
    with torch.inference_mode():
        for lo in range(0, len(probe_dna), 16):
            enc = nt_t(probe_dna[lo:lo+16], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
            enc["input_ids"][:, 10] = nt_t.mask_token_id
            lg = nt_m(**enc).logits.float()
            co.append(lg[:, 0, kmer_ids].cpu().numpy()); mo.append(lg[:, 10, kmer_ids].cpu().numpy())
    if hk: hk.remove()
    return np.concatenate(co, 0).mean(0), np.concatenate(mo, 0).mean(0)

bc, bm = run_nt(None)
cc, cm = run_nt(1558)
dc, dm = bc - cc, bm - cm
rc, pc = stats.spearmanr(dc, kmer_freq); rm, pm = stats.spearmanr(dm, kmer_freq)
rand_r = []
for rch in rng.choice([i for i in range(fc2_nt.in_features) if i != 1558], size=10, replace=False):
    xc, _ = run_nt(int(rch))
    rand_r.append(float(stats.spearmanr(bc - xc, kmer_freq)[0]))
print(f"  [NT-v2-500M L29#1558 @CLS]  rho(6-mer freq, n={len(kmer_ids)})={rc:+.4f} (p={pc:.3e}) | rand10 mean={np.mean(rand_r):+.4f} (|rho|={np.mean(np.abs(rand_r)):.4f})", flush=True)
print(f"  [NT-v2-500M L29#1558 @MASK] rho(6-mer freq)={rm:+.4f} (p={pm:.3e})", flush=True)
out["nt_v2_500m"] = {
    "n_6mers": len(kmer_ids),
    "cls_rho_freq": round(float(rc), 4), "cls_p_freq": float(pc),
    "mask_rho_freq": round(float(rm), 4), "mask_p_freq": float(pm),
    "rand10_cls_mean_rho": round(float(np.mean(rand_r)), 4),
}

(OUT_DIR / "sec2_extra_bg_clamp_summary.json").write_text(json.dumps(out, indent=2))
print(f"\n[EXTRA BG CLAMP COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
