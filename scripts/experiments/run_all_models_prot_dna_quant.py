#!/usr/bin/env python3
"""Batch 1: 9 Canonical Published Quantization Schemes across 4 Additional Flagship Models (~8 min on RTX 5090):
  1. ESM-2-650M (ProteinGym MSH2, HSP82, ADRB2, n=400 each — LLR < -7.5 cutoff & Spearman rho)
  2. Nucleotide Transformer v2-500M (human_nontata_promoters — [CLS] & MeanPool)
  3. Caduceus-16L (human_nontata_promoters — MeanPool)
  4. DNABERT-2-117M (human_nontata_promoters — [CLS] & MeanPool)
"""
import gc, gzip, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import SEED, get_hadamard16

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
all_out = {}

# ==============================================================================
# 1. ESM-2-650M on ProteinGym (MSH2, HSP82, ADRB2)
# ==============================================================================
print("\n==================== [1/4] ESM-2-650M x 9 Published Quant Schemes (ProteinGym) ====================", flush=True)
esm2_dir = str(next(Path("/root/.cache/huggingface/hub/models--facebook--esm2_t33_650M_UR50D/snapshots").iterdir()))
esm2 = AutoModelForMaskedLM.from_pretrained(esm2_dir, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
etok = AutoTokenizer.from_pretrained(esm2_dir, local_files_only=True)
esm2_lins = [m for n, m in esm2.esm.encoder.named_modules() if isinstance(m, torch.nn.Linear)]
MASK_ID = etok.mask_token_id

assays_meta = json.loads(Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/selected_6_assays.json").read_text())
ref_seq_map = dict(zip(*pd.read_csv("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")[["DMS_id", "target_seq"]].values.T))
target_assays = [a for a in assays_meta if any(k in a["DMS_id"] for k in ["MSH2_HUMAN", "HSP82_YEAST", "ADRB2_HUMAN"])]

adata_e = {}
for a in target_assays:
    did = a["DMS_id"]; wt = ref_seq_map[did][:1022]; df_a = pd.read_csv(a["file"])
    df_a = df_a[~df_a["mutant"].astype(str).str.contains(":")].sample(n=400, random_state=SEED)
    muts = [(int(mt[1:-1]) - 1, mt[0], mt[-1], float(dv)) for mt, dv in zip(df_a["mutant"], df_a["DMS_score"]) if 0 <= int(mt[1:-1]) - 1 < len(wt) - 2]
    adata_e[did] = (etok.encode(wt), muts)


def run_esm2_cal():
    wids, muts = adata_e[list(adata_e.keys())[0]]
    up = sorted(set(m[0] for m in muts))[:32]
    with torch.inference_mode():
        for lo in range(0, len(up), 8):
            batch = []
            for p in up[lo:lo+8]:
                s = list(wids); s[p + 1] = MASK_ID; batch.append(s)
            _ = esm2(input_ids=torch.tensor(batch, device=device))


esm2_stats = collect_act_stats(esm2_lins, run_esm2_cal)


def eval_esm2(wids, muts, bs=16):
    up = sorted(set(m[0] for m in muts)); lp_map = {}
    with torch.inference_mode():
        for lo in range(0, len(up), bs):
            sp_ = up[lo:lo+bs]; batch = []
            for p in sp_:
                s = list(wids); s[p + 1] = MASK_ID; batch.append(s)
            lg = esm2(input_ids=torch.tensor(batch, device=device)).logits.float()
            for bi, p in enumerate(sp_): lp_map[p] = F.log_softmax(lg[bi, p + 1], dim=-1).cpu().numpy()
    llrs, ds = [], []
    for p, w, m_, dv in muts:
        wt_id = etok.convert_tokens_to_ids(w); mt_id = etok.convert_tokens_to_ids(m_)
        llrs.append(float(lp_map[p][mt_id] - lp_map[p][wt_id])); ds.append(dv)
    return np.array(llrs), np.array(ds)


esm2_out = {did: {} for did in adata_e}; esm2_ref = {}
for sch in SCHEMES:
    saved = apply_scheme(esm2_lins, sch, esm2_stats)
    for did, (wids, muts) in adata_e.items():
        llrs, ds = eval_esm2(wids, muts)
        rho = float(stats.spearmanr(llrs, ds).statistic)
        if sch == "bf16":
            esm2_ref[did] = (llrs, rho)
            esm2_out[did][sch] = {"spearman": round(rho, 4), "n_path": int((llrs < -7.5).sum()), "n_muts": len(llrs)}
            print(f"  [ESM2-650M {did[:11]:11s} bf16       ] rho={rho:.4f} n_path={int((llrs<-7.5).sum())}/{len(llrs)}", flush=True)
            continue
        rllrs, rrho = esm2_ref[did]
        sh = float((llrs - rllrs).mean())
        rp, qp = (rllrs < -7.5), (llrs < -7.5)
        fn, fp = int((rp & (~qp)).sum()), int(((~rp) & qp).sum())
        kap = round(abs(fn - fp) / max(fn + fp, 1), 3)
        esm2_out[did][sch] = {"spearman": round(rho, 4), "mean_shift": round(sh, 4), "fn": fn, "fp": fp, "tot": fn + fp, "kappa": kap}
        print(f"  [ESM2-650M {did[:11]:11s} {sch:11s}] rho={rho:.4f} (ref {rrho:.4f}) shift={sh:+.3f} FN={fn:2d} FP={fp:2d} k={kap:.3f}", flush=True)
    restore_scheme(saved)
all_out["esm2_650m"] = esm2_out
del esm2, esm2_lins, esm2_stats; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# DNA benchmark dataset (human_nontata_promoters: 1000 train / 1000 test)
# ==============================================================================
gb_dir = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/katielink__genomic-benchmarks/37c8b9e9da6c7690180e47fcb87ba741001d1338/human_nontata_promoters/test")
pos_df = pd.read_csv(gb_dir / "positive.csv.gz")
neg_df = pd.read_csv(gb_dir / "negative.csv.gz")
seq_col = [c for c in pos_df.columns if "seq" in c.lower()][0] if any("seq" in c.lower() for c in pos_df.columns) else pos_df.columns[0]
rng = np.random.default_rng(SEED)
pos_seqs = pos_df[seq_col].astype(str).tolist(); neg_seqs = neg_df[seq_col].astype(str).tolist()
rng.shuffle(pos_seqs); rng.shuffle(neg_seqs)
n_tr_p = min(500, len(pos_seqs) // 2); n_tr_n = min(500, len(neg_seqs) // 2)
dna_tr_seqs = pos_seqs[:n_tr_p] + neg_seqs[:n_tr_n]
dna_tr_y = np.array([1] * n_tr_p + [0] * n_tr_n)
dna_te_seqs = pos_seqs[n_tr_p:n_tr_p+500] + neg_seqs[n_tr_n:n_tr_n+500]
dna_te_y = np.array([1] * len(pos_seqs[n_tr_p:n_tr_p+500]) + [0] * len(neg_seqs[n_tr_n:n_tr_n+500]))
print(f"\n[DNA] human_nontata_promoters train={len(dna_tr_seqs)}, test={len(dna_te_seqs)}", flush=True)


def run_dna_model(name, model, tok, linears, readouts=("cls", "mean_pool"), bs=32):
    print(f"\n==================== [{name}] x 9 Published Quant Schemes (DNA Promoters) ====================", flush=True)
    def ext(seqs):
        co, mo = [], []
        with torch.inference_mode():
            for lo in range(0, len(seqs), bs):
                enc = tok(seqs[lo:lo+bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
                out = model(**enc, output_hidden_states=True)
                hs = out.hidden_states[-1].float() if hasattr(out, "hidden_states") and out.hidden_states is not None else out[0].float()
                co.append(hs[:, 0, :].cpu().numpy())
                am = enc["attention_mask"].float() if "attention_mask" in enc else torch.ones(hs.shape[:2], device=device)
                mo.append(((hs * am.unsqueeze(-1)).sum(1) / am.sum(1, keepdim=True).clamp(min=1.0)).cpu().numpy())
        return np.concatenate(co, 0), np.concatenate(mo, 0)

    tr_c, tr_m = ext(dna_tr_seqs)
    probes = {}
    for ro, tr_e in [("cls", tr_c), ("mean_pool", tr_m)]:
        if ro not in readouts: continue
        sc = StandardScaler().fit(tr_e)
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc.transform(tr_e), dna_tr_y)
        probes[ro] = (sc, clf)

    stats_m = collect_act_stats(linears, lambda: ext(dna_tr_seqs[:128]))
    res = {ro: {} for ro in readouts}; ref = {}
    for sch in SCHEMES:
        saved = apply_scheme(linears, sch, stats_m)
        te_c, te_m = ext(dna_te_seqs)
        restore_scheme(saved)
        for ro, emb in [("cls", te_c), ("mean_pool", te_m)]:
            if ro not in readouts: continue
            sc, clf = probes[ro]
            pred = clf.predict(sc.transform(emb))
            acc = float((pred == dna_te_y).mean())
            if sch == "bf16":
                ref[ro] = (emb, pred)
                res[ro][sch] = {"acc": round(acc, 4)}
                print(f"  [{name:12s} {ro:9s} bf16       ] Acc={acc:.4f}", flush=True)
                continue
            re_, rp = ref[ro]
            dh = emb - re_
            coh = float(np.linalg.norm(dh.mean(0)) / max(np.linalg.norm(dh, axis=1).mean(), 1e-12))
            p01 = int(((rp == 0) & (pred == 1)).sum()); p10 = int(((rp == 1) & (pred == 0)).sum())
            flips = p01 + p10
            kap = round(abs(p01 - p10) / max(flips, 1), 3)
            res[ro][sch] = {"acc": round(acc, 4), "coh": round(coh, 4), "flip_pct": round(flips / len(rp) * 100, 2), "p01": p01, "p10": p10, "kappa": kap}
            print(f"  [{name:12s} {ro:9s} {sch:11s}] Acc={acc:.4f} coh={coh:.3f} flip={flips/len(rp)*100:5.2f}% ({p01}:{p10}, k={kap:.3f})", flush=True)
    return res


# 2. NT-v2-500M
nt_dir = str(next(Path("/root/.cache/huggingface/hub/models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species/snapshots").iterdir()))
nt = AutoModelForMaskedLM.from_pretrained(nt_dir, trust_remote_code=True, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
nt_tok = AutoTokenizer.from_pretrained(nt_dir, trust_remote_code=True, local_files_only=True)
nt_lins = [m for n, m in nt.esm.encoder.named_modules() if isinstance(m, torch.nn.Linear)]
all_out["nt_v2_500m"] = run_dna_model("NT-v2-500M", nt, nt_tok, nt_lins, ("cls", "mean_pool"))
del nt, nt_lins; gc.collect(); torch.cuda.empty_cache()

# 3. Caduceus-16L
cad_dir = next(Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/kuleshov-group__caduceus-ph_seqlen-131k_d_model-256_n_layer-16").iterdir())
cad = AutoModel.from_pretrained(str(cad_dir), trust_remote_code=True, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
cad_tok = AutoTokenizer.from_pretrained(str(cad_dir), trust_remote_code=True, local_files_only=True)
cad_lins = [m for n, m in cad.named_modules() if isinstance(m, torch.nn.Linear)]
all_out["caduceus_16l"] = run_dna_model("Caduceus-16L", cad, cad_tok, cad_lins, ("mean_pool",))
del cad, cad_lins; gc.collect(); torch.cuda.empty_cache()

# 4. DNABERT-2-117M
dna2_dir = next(Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/zhihan1996__DNABERT-2-117M").iterdir())
dna2 = AutoModel.from_pretrained(str(dna2_dir), trust_remote_code=True, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
dna2_tok = AutoTokenizer.from_pretrained(str(dna2_dir), trust_remote_code=True, local_files_only=True)
dna2_lins = [m for n, m in dna2.encoder.named_modules() if isinstance(m, torch.nn.Linear)]
all_out["dnabert2_117m"] = run_dna_model("DNABERT-2", dna2, dna2_tok, dna2_lins, ("cls", "mean_pool"))
del dna2, dna2_lins; gc.collect(); torch.cuda.empty_cache()

all_out["elapsed_sec"] = round(time.time() - t0, 1)
(OUT_DIR / "all_models_prot_dna_quant_summary.json").write_text(json.dumps(all_out, indent=2))
print(f"\n[BATCH 1 PROT+DNA COMPLETE] elapsed={all_out['elapsed_sec']}s", flush=True)
