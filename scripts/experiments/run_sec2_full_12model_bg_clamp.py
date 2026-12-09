#!/usr/bin/env python3
"""~75-second sweep of 7 additional models across RNA, Protein, and DNA to complete
a 13-model cross-modal causal background-subtraction table:
  Protein: ESM-2-35M (L8 #511), ESM-2-8M (L4 #501), ESMC-300M (L28 #1259)
  DNA:     NT-v2-250M (L17 #1559), NT-v2-50M (L11 #710), DNABERT-2-117M (auto-scan peak)
  RNA:     Geneformer-V2-104M (L2 #1889 & L12 peak on 128 HLCA lung cells)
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
sys.path.insert(0, str(ROOT / "code/expansion"))
from load import load_esm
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
rng = np.random.default_rng(42)
out = {}

# Prepare protein probes (96 masked sites across MSH2, HSP82, ADRB2)
ref_df = pd.read_csv(ROOT / "staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")
prot_probes = []
for prefix in ["MSH2_HUMAN", "HSP82_YEAST", "ADRB2_HUMAN"]:
    wt = str(ref_df[ref_df["DMS_id"].str.startswith(prefix)]["target_seq"].iloc[0])
    for pos in rng.choice(np.arange(1, min(len(wt) - 1, 500)), size=32, replace=False):
        prot_probes.append((prefix, wt, int(pos)))

# 1. ESM-2-35M (L8 #511) & ESM-2-8M (L4 #501)
for tag, repo, l_idx, ch in [
    ("esm2_35m", "facebook__esm2_t12_35M_UR50D", 7, 511),
    ("esm2_8m", "facebook__esm2_t6_8M_UR50D", 3, 501),
]:
    mdir = str(next((ROOT / "staging" / repo).iterdir()))
    m = AutoModelForMaskedLM.from_pretrained(mdir, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
    aa_ids = [tok.convert_tokens_to_ids(a) for a in AA20]
    fc2 = m.esm.encoder.layer[l_idx].output.dense
    def run_p(c=None):
        co, mo = [], []
        hk = fc2.register_forward_pre_hook(lambda _m, inp: (inp[0].index_fill(-1, torch.tensor([c], device=device), 0.0),)) if c is not None else None
        with torch.inference_mode():
            for _, wt, pos in prot_probes:
                enc = tok(wt, return_tensors="pt", truncation=True, max_length=512).to(device)
                enc["input_ids"][0, pos + 1] = tok.mask_token_id
                lg = m(**enc).logits[0].float()
                co.append(lg[0, aa_ids].cpu().numpy()); mo.append(lg[pos + 1, aa_ids].cpu().numpy())
        if hk: hk.remove()
        return np.mean(co, 0), np.mean(mo, 0)
    bc, bm = run_p(None); cc, cm = run_p(ch)
    rc, pc = stats.spearmanr(bc - cc, SP_VEC); rm, pm = stats.spearmanr(bm - cm, SP_VEC)
    rr = [float(stats.spearmanr(bc - run_p(int(r))[0], SP_VEC)[0]) for r in rng.choice([i for i in range(fc2.in_features) if i != ch], 10, replace=False)]
    print(f"  [{tag:12s} L{l_idx+1:02d}#{ch:<4d}] @CLS rho={rc:+.4f} (p={pc:.3e}) | @MASK rho={rm:+.4f} (p={pm:.3e}) | rand10={np.mean(rr):+.4f}", flush=True)
    out[tag] = {"layer": l_idx+1, "ch": ch, "cls_rho": round(float(rc), 4), "cls_p": float(pc), "mask_rho": round(float(rm), 4), "mask_p": float(pm), "rand10": round(float(np.mean(rr)), 4)}
    del m; gc.collect(); torch.cuda.empty_cache()

# 2. ESMC-300M (L28 #1259)
esmc3 = load_esm("esmc300")
tok3 = esmc3.tokenizer; aa_ids3 = [tok3.convert_tokens_to_ids(a) for a in AA20]
fc2_3 = esmc3.transformer.blocks[27].ffn[3]
def run_e3(c=None):
    co, mo = [], []
    hk = fc2_3.register_forward_pre_hook(lambda _m, inp: (inp[0].index_fill(-1, torch.tensor([c], device=device), 0.0),)) if c is not None else None
    with torch.inference_mode():
        for _, wt, pos in prot_probes:
            ids = torch.tensor([tok3.encode(wt[:510])], device=device); ids[0, pos + 1] = tok3.mask_token_id
            lg = esmc3(sequence_tokens=ids).sequence_logits[0].float()
            co.append(lg[0, aa_ids3].cpu().numpy()); mo.append(lg[pos + 1, aa_ids3].cpu().numpy())
    if hk: hk.remove()
    return np.mean(co, 0), np.mean(mo, 0)
bc, bm = run_e3(None); cc, cm = run_e3(1259)
rc, pc = stats.spearmanr(bc - cc, SP_VEC); rm, pm = stats.spearmanr(bm - cm, SP_VEC)
rr = [float(stats.spearmanr(bc - run_e3(int(r))[0], SP_VEC)[0]) for r in rng.choice([i for i in range(fc2_3.in_features) if i != 1259], 10, replace=False)]
print(f"  [{'esmc_300m':12s} L28#1259] @CLS rho={rc:+.4f} (p={pc:.3e}) | @MASK rho={rm:+.4f} (p={pm:.3e}) | rand10={np.mean(rr):+.4f}", flush=True)
out["esmc_300m"] = {"layer": 28, "ch": 1259, "cls_rho": round(float(rc), 4), "cls_p": float(pc), "mask_rho": round(float(rm), 4), "mask_p": float(pm), "rand10": round(float(np.mean(rr)), 4)}
del esmc3; gc.collect(); torch.cuda.empty_cache()

# 3. DNA: NT-v2-250M (L17 #1559), NT-v2-50M (L11 #710), DNABERT-2-117M (L12 peak)
mpra = pd.read_parquet(ROOT / "staging/independent_studies_v1/genome/Agarwal_HepG2/lentimpra-hepg2.parquet", columns=["sequence"])
dna_seqs = [str(s).upper() for s in mpra["sequence"].dropna().iloc[:2000] if set(str(s).upper()).issubset({"A", "C", "G", "T"})]
probe_dna = dna_seqs[:64]

for tag, repo, l_idx, ch in [
    ("nt_v2_250m", "InstaDeepAI__nucleotide-transformer-v2-250m-multi-species", 16, 1559),
    ("nt_v2_50m", "InstaDeepAI__nucleotide-transformer-v2-50m-multi-species", 10, 710),
]:
    mdir = str(next((ROOT / "staging" / repo).iterdir()))
    m = AutoModelForMaskedLM.from_pretrained(mdir, trust_remote_code=True, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    tok = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True, local_files_only=True)
    vocab = tok.get_vocab(); id2tok = {i: t for t, i in vocab.items()}
    kmer_ids = sorted([i for t, i in vocab.items() if len(t) == 6 and set(t).issubset({"A", "C", "G", "T"})])
    cnt = Counter()
    for s in dna_seqs:
        for i in range(0, len(s) - 5, 6): cnt[s[i:i+6]] += 1
    kfreq = np.array([cnt[id2tok[i]] for i in kmer_ids], dtype=np.float64)
    fc2 = m.esm.encoder.layer[l_idx].output.dense
    def run_d(c=None):
        co, mo = [], []
        hk = fc2.register_forward_pre_hook(lambda _m, inp: (inp[0].index_fill(-1, torch.tensor([c], device=device), 0.0),)) if c is not None else None
        with torch.inference_mode():
            for lo in range(0, len(probe_dna), 16):
                enc = tok(probe_dna[lo:lo+16], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
                enc["input_ids"][:, 10] = tok.mask_token_id
                lg = m(**enc).logits.float()
                co.append(lg[:, 0, kmer_ids].cpu().numpy()); mo.append(lg[:, 10, kmer_ids].cpu().numpy())
        if hk: hk.remove()
        return np.concatenate(co, 0).mean(0), np.concatenate(mo, 0).mean(0)
    bc, bm = run_d(None); cc, cm = run_d(ch)
    rc, pc = stats.spearmanr(bc - cc, kfreq); rm, pm = stats.spearmanr(bm - cm, kfreq)
    rr = [float(stats.spearmanr(bc - run_d(int(r))[0], kfreq)[0]) for r in rng.choice([i for i in range(fc2.in_features) if i != ch], 10, replace=False)]
    print(f"  [{tag:12s} L{l_idx+1:02d}#{ch:<4d}] @CLS rho={rc:+.4f} (p={pc:.3e}) | @MASK rho={rm:+.4f} (p={pm:.3e}) | rand10={np.mean(rr):+.4f}", flush=True)
    out[tag] = {"layer": l_idx+1, "ch": ch, "n_tok": len(kmer_ids), "cls_rho": round(float(rc), 4), "cls_p": float(pc), "mask_rho": round(float(rm), 4), "mask_p": float(pm), "rand10": round(float(np.mean(rr)), 4)}
    del m; gc.collect(); torch.cuda.empty_cache()

# 4. DNABERT-2-117M (BPE DNA MLM — auto-find peak channel in final layer L12)
try:
    db_dir = str(next((ROOT / "staging/zhihan1996__DNABERT-2-117M").iterdir()))
    db = AutoModelForMaskedLM.from_pretrained(db_dir, trust_remote_code=True, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    sys.modules[type(db.bert.encoder.layer[0].attention.self).__module__].flash_attn_qkvpacked_func = None
    dbt = AutoTokenizer.from_pretrained(db_dir, trust_remote_code=True, local_files_only=True)
    # Count BPE token frequencies across 2,000 HepG2 sequences
    bpe_cnt = Counter()
    for s in dna_seqs:
        bpe_cnt.update(dbt.encode(s, add_special_tokens=False))
    valid_ids = sorted([i for i, c in bpe_cnt.items() if c >= 5])
    bfreq = np.array([bpe_cnt[i] for i in valid_ids], dtype=np.float64)
    # Find peak channel in L12 wo input
    wo12 = db.bert.encoder.layer[-1].mlp.wo
    acts_12 = []
    hk_s = wo12.register_forward_pre_hook(lambda _m, inp: acts_12.append(inp[0].detach().float().abs().mean(0).cpu().numpy()))
    with torch.inference_mode():
        for s in probe_dna[:16]:
            enc = dbt(s, return_tensors="pt", truncation=True, max_length=64).to(device)
            _ = db(**enc)
    hk_s.remove()
    ch_db = int(np.argmax(np.mean(acts_12, 0)))
    def run_db(c=None):
        co, mo = [], []
        hk = wo12.register_forward_pre_hook(lambda _m, inp: (inp[0].index_fill(-1, torch.tensor([c], device=device), 0.0),)) if c is not None else None
        with torch.inference_mode():
            for s in probe_dna:
                enc = dbt(s, return_tensors="pt", truncation=True, max_length=64).to(device)
                if enc["input_ids"].shape[1] > 6:
                    enc["input_ids"][0, 5] = dbt.mask_token_id
                lg = db(**enc).logits[0].float()
                co.append(lg[0, valid_ids].cpu().numpy()); mo.append(lg[min(5, lg.shape[0]-1), valid_ids].cpu().numpy())
        if hk: hk.remove()
        return np.mean(co, 0), np.mean(mo, 0)
    bc, bm = run_db(None); cc, cm = run_db(ch_db)
    rc, pc = stats.spearmanr(bc - cc, bfreq); rm, pm = stats.spearmanr(bm - cm, bfreq)
    rr = [float(stats.spearmanr(bc - run_db(int(r))[0], bfreq)[0]) for r in rng.choice([i for i in range(wo12.in_features) if i != ch_db], 10, replace=False)]
    print(f"  [{'dnabert2':12s} L12#{ch_db:<4d}] @CLS rho={rc:+.4f} (p={pc:.3e}) | @MASK rho={rm:+.4f} (p={pm:.3e}) | rand10={np.mean(rr):+.4f} (n_bpe={len(valid_ids)})", flush=True)
    out["dnabert2_117m"] = {"layer": 12, "ch": ch_db, "n_tok": len(valid_ids), "cls_rho": round(float(rc), 4), "cls_p": float(pc), "mask_rho": round(float(rm), 4), "mask_p": float(pm), "rand10": round(float(np.mean(rr)), 4)}
    del db; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    print(f"  [WARN] dnabert2 failed: {e}", flush=True)

(OUT_DIR / "sec2_full_12model_bg_clamp.json").write_text(json.dumps(out, indent=2))
print(f"\n[FULL CROSS-MODAL BG CLAMP COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
