#!/usr/bin/env python3
"""End-to-end causal clamping of late-layer constant channels in Protein FMs:
  1. ESM-2-650M (L28 #315, CV=0.042)
  2. ESMC-600M (L35 #402, single-protein CV=0.0052)
Tests whether turning the constant channel ON (baseline - clamped_to_0) suppresses
high-frequency background amino acids across the 20 standard amino acids, with
10-random-channel control in the same layer.
"""
import gc, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
sys.path.insert(0, str(ROOT / "code/expansion"))
from load import load_esm

OUT_DIR = ROOT / "results_published_quant_downstream"
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

# Standard Swiss-Prot / UniProtKB natural amino acid frequencies (%)
SWISSPROT_FREQ = {
    "A": 8.25, "R": 5.53, "N": 4.06, "D": 5.45, "C": 1.38,
    "Q": 3.93, "E": 6.75, "G": 7.07, "H": 2.27, "I": 5.96,
    "L": 9.66, "K": 5.84, "M": 2.42, "F": 3.86, "P": 4.70,
    "S": 6.56, "T": 5.34, "W": 1.09, "Y": 2.92, "V": 6.87,
}
AA20 = list(SWISSPROT_FREQ.keys())
SP_VEC = np.array([SWISSPROT_FREQ[a] for a in AA20], dtype=np.float64)

# Collect wild-type protein sequences from ProteinGym reference table
ref_csv = ROOT / "staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv"
ref_df = pd.read_csv(ref_csv)
seqs = [(str(r["DMS_id"]), str(r["target_seq"])) for _, r in ref_df.head(30).iterrows() if 50 <= len(str(r["target_seq"])) <= 1000]
print(f"[DATA] Loaded {len(seqs)} distinct ProteinGym wild-type proteins", flush=True)
rng = np.random.default_rng(42)
probe_items = []
for prefix in ["MSH2_HUMAN", "HSP82_YEAST", "ADRB2_HUMAN"]:
    sub = ref_df[ref_df["DMS_id"].str.startswith(prefix)]
    if len(sub) == 0: continue
    wt = str(sub["target_seq"].iloc[0])
    pos_list = rng.choice(np.arange(1, min(len(wt) - 1, 500)), size=32, replace=False)
    for pos in pos_list:
        probe_items.append((prefix, wt, int(pos)))
print(f"[DATA] Built {len(probe_items)} masked-residue probe items across 3 proteins", flush=True)

# Empirical AA frequency across the 3 proteins
concat_wt = "".join(s for _, s in seqs)
emp_counts = np.array([concat_wt.count(a) for a in AA20], dtype=np.float64)
EMP_VEC = emp_counts / max(emp_counts.sum(), 1.0) * 100.0


def analyze_delta(delta_20, label):
    r_sp, p_sp = stats.spearmanr(delta_20, SP_VEC)
    r_emp, p_emp = stats.spearmanr(delta_20, EMP_VEC)
    order = np.argsort(delta_20)
    suppressed = [(AA20[i], round(float(delta_20[i]), 4), SWISSPROT_FREQ[AA20[i]]) for i in order[:5]]
    boosted = [(AA20[i], round(float(delta_20[i]), 4), SWISSPROT_FREQ[AA20[i]]) for i in order[-5:][::-1]]
    print(f"  [{label}] rho(SwissProt)={r_sp:+.4f} (p={p_sp:.4g}) | rho(Emp)={r_emp:+.4f} (p={p_emp:.4g})", flush=True)
    print(f"     Most suppressed (channel ON lowers logit): {suppressed}", flush=True)
    print(f"     Most boosted    (channel ON raises logit): {boosted}", flush=True)
    return {
        "rho_swissprot": round(float(r_sp), 4), "p_swissprot": float(p_sp),
        "rho_emp": round(float(r_emp), 4), "p_emp": float(p_emp),
        "delta_20": {AA20[i]: round(float(delta_20[i]), 5) for i in range(20)},
        "top5_suppressed": suppressed, "top5_boosted": boosted,
    }


out = {}

# ==============================================================================
# 1. ESM-2-650M: Layer 28 (1-indexed -> idx 27), channel #315 (FC2 = output.dense)
# ==============================================================================
print("\n==================== [ESM-2-650M] Causal Clamping L28 #315 ====================", flush=True)
esm2_dir = str(next(Path("/root/.cache/huggingface/hub/models--facebook--esm2_t33_650M_UR50D/snapshots").iterdir()))
esm2 = AutoModelForMaskedLM.from_pretrained(esm2_dir, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
tok2 = AutoTokenizer.from_pretrained(esm2_dir, local_files_only=True)
aa_ids2 = [tok2.convert_tokens_to_ids(a) for a in AA20]
fc2_28 = esm2.esm.encoder.layer[27].output.dense

def run_esm2_logits(clamp_ch=None, clamp_scope="all"):
    cls_deltas, msk_deltas = [], []
    hk = None
    if clamp_ch is not None:
        def pre_hk(_m, inp):
            x = inp[0].clone()
            if clamp_scope == "cls":
                x[:, 0, clamp_ch] = 0.0
            else:
                x[:, :, clamp_ch] = 0.0
            return (x,)
        hk = fc2_28.register_forward_pre_hook(pre_hk)
    with torch.inference_mode():
        for name, wt, pos in probe_items:
            enc = tok2(wt, return_tensors="pt", truncation=True, max_length=512).to(device)
            enc["input_ids"][0, pos + 1] = tok2.mask_token_id
            logits = esm2(**enc).logits[0].float()
            cls_deltas.append(logits[0, aa_ids2].cpu().numpy())
            msk_deltas.append(logits[pos + 1, aa_ids2].cpu().numpy())
    if hk is not None: hk.remove()
    return np.mean(cls_deltas, axis=0), np.mean(msk_deltas, axis=0)

base_cls, base_msk = run_esm2_logits(None)
cl_all_cls, cl_all_msk = run_esm2_logits(315, "all")
cl_cls_cls, cl_cls_msk = run_esm2_logits(315, "cls")

# Contribution of turning L28 #315 ON = baseline - clamped_to_0
out["esm2_650m"] = {
    "peak_channel": "L28 #315",
    "clamp_all_at_CLS": analyze_delta(base_cls - cl_all_cls, "ESM-2 L28#315 clamp=all @ [CLS]"),
    "clamp_all_at_MASK": analyze_delta(base_msk - cl_all_msk, "ESM-2 L28#315 clamp=all @ [MASK]"),
    "clamp_cls_at_MASK": analyze_delta(base_msk - cl_cls_msk, "ESM-2 L28#315 clamp=cls @ [MASK]"),
}
# 10-random-channel control in L28
rand_chs = [int(c) for c in rng.choice([i for i in range(fc2_28.in_features) if i != 315], size=10, replace=False)]
rand_rhos_cls, rand_rhos_msk = [], []
for rc in rand_chs:
    rc_cls, rc_msk = run_esm2_logits(rc, "all")
    rand_rhos_cls.append(float(stats.spearmanr(base_cls - rc_cls, SP_VEC)[0]))
    rand_rhos_msk.append(float(stats.spearmanr(base_msk - rc_msk, SP_VEC)[0]))
out["esm2_650m"]["rand10_ctrl"] = {
    "mean_abs_rho_cls": round(float(np.mean(np.abs(rand_rhos_cls))), 4),
    "mean_rho_cls": round(float(np.mean(rand_rhos_cls)), 4),
    "mean_abs_rho_msk": round(float(np.mean(np.abs(rand_rhos_msk))), 4),
    "mean_rho_msk": round(float(np.mean(rand_rhos_msk)), 4),
}
print(f"  [ESM-2 L28 rand10 ctrl] mean rho(SP) @CLS={np.mean(rand_rhos_cls):+.4f} (|rho|={np.mean(np.abs(rand_rhos_cls)):.4f}) | @MASK={np.mean(rand_rhos_msk):+.4f} (|rho|={np.mean(np.abs(rand_rhos_msk)):.4f})", flush=True)
del esm2; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# 2. ESMC-600M: Layer 35 (1-indexed -> idx 34), channel #402 (ffn.3 = down_proj)
# ==============================================================================
print("\n==================== [ESMC-600M] Causal Clamping L35 #402 ====================", flush=True)
esmc = load_esm("esmc600")
tokc = esmc.tokenizer
aa_idsc = [tokc.convert_tokens_to_ids(a) for a in AA20]
fc2_35 = esmc.transformer.blocks[34].ffn[3]

def run_esmc_logits(clamp_ch=None, clamp_scope="all"):
    cls_deltas, msk_deltas = [], []
    hk = None
    if clamp_ch is not None:
        def pre_hk(_m, inp):
            x = inp[0].clone()
            if clamp_scope == "cls":
                x[:, 0, clamp_ch] = 0.0
            else:
                x[:, :, clamp_ch] = 0.0
            return (x,)
        hk = fc2_35.register_forward_pre_hook(pre_hk)
    with torch.inference_mode():
        for name, wt, pos in probe_items:
            ids = torch.tensor([tokc.encode(wt[:510])], device=device)
            ids[0, pos + 1] = tokc.mask_token_id
            logits = esmc(sequence_tokens=ids).sequence_logits[0].float()
            cls_deltas.append(logits[0, aa_idsc].cpu().numpy())
            msk_deltas.append(logits[pos + 1, aa_idsc].cpu().numpy())
    if hk is not None: hk.remove()
    return np.mean(cls_deltas, axis=0), np.mean(msk_deltas, axis=0)

base_cls, base_msk = run_esmc_logits(None)
cl_all_cls, cl_all_msk = run_esmc_logits(402, "all")
cl_cls_cls, cl_cls_msk = run_esmc_logits(402, "cls")

out["esmc_600m"] = {
    "peak_channel": "L35 #402",
    "clamp_all_at_CLS": analyze_delta(base_cls - cl_all_cls, "ESMC-600M L35#402 clamp=all @ [CLS]"),
    "clamp_all_at_MASK": analyze_delta(base_msk - cl_all_msk, "ESMC-600M L35#402 clamp=all @ [MASK]"),
    "clamp_cls_at_MASK": analyze_delta(base_msk - cl_cls_msk, "ESMC-600M L35#402 clamp=cls @ [MASK]"),
}
rand_chs = [int(c) for c in rng.choice([i for i in range(fc2_35.in_features) if i != 402], size=10, replace=False)]
rand_rhos_cls, rand_rhos_msk = [], []
for rc in rand_chs:
    rc_cls, rc_msk = run_esmc_logits(rc, "all")
    rand_rhos_cls.append(float(stats.spearmanr(base_cls - rc_cls, SP_VEC)[0]))
    rand_rhos_msk.append(float(stats.spearmanr(base_msk - rc_msk, SP_VEC)[0]))
out["esmc_600m"]["rand10_ctrl"] = {
    "mean_abs_rho_cls": round(float(np.mean(np.abs(rand_rhos_cls))), 4),
    "mean_rho_cls": round(float(np.mean(rand_rhos_cls)), 4),
    "mean_abs_rho_msk": round(float(np.mean(np.abs(rand_rhos_msk))), 4),
    "mean_rho_msk": round(float(np.mean(rand_rhos_msk)), 4),
}
print(f"  [ESMC-600M L35 rand10 ctrl] mean rho(SP) @CLS={np.mean(rand_rhos_cls):+.4f} (|rho|={np.mean(np.abs(rand_rhos_cls)):.4f}) | @MASK={np.mean(rand_rhos_msk):+.4f} (|rho|={np.mean(np.abs(rand_rhos_msk)):.4f})", flush=True)

(OUT_DIR / "protein_causal_clamp_summary.json").write_text(json.dumps(out, indent=2))
print(f"\n[PROTEIN CAUSAL CLAMP COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
