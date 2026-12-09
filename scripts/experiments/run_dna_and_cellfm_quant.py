#!/usr/bin/env python3
"""Complete remaining 4 flagship models across ALL 9 Canonical Published Quantization Schemes (~8-10 min on RTX 5090):
  1. NT-v2-500M (DNA human_nontata_promoters — [CLS] & MeanPool, fp32 base)
  2. Caduceus-16L (DNA SSM — MeanPool, fp32 base)
  3. DNABERT-2-117M (DNA — [CLS] & MeanPool, fp32 base)
  4. CellFM-800M (2025 RetNet RNA on HLCA 230 held-out donors — [CLS] & MeanPool + IPF myeloid DE)
"""
import gc, json, sys, time, types
from pathlib import Path
from types import SimpleNamespace
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import C2ID, SEED, map_10class, comp_jsd, bh_fdr, get_hadamard16

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
OUT_DIR = ROOT / "results_published_quant_downstream"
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
# PART 1: DNA (Agarwal et al. Nature 2025 HepG2 LentiMPRA Enhancer Activity)
#   Top 35% active vs Bottom 35% inactive enhancers: 1000 train / 1000 test
# ==============================================================================
mpra_path = ROOT / "staging/independent_studies_v1/genome/Agarwal_HepG2/lentimpra-hepg2.parquet"
mpra_df = pd.read_parquet(mpra_path)
print(f"[DNA] Loaded {mpra_path.name}: shape={mpra_df.shape}, cols={mpra_df.columns.tolist()}", flush=True)
mpra_df = mpra_df[["sequence", "active", "mean_log2_rna_dna"]].dropna().reset_index(drop=True)
pos_seqs = mpra_df.loc[mpra_df["active"].astype(bool), "sequence"].astype(str).str.upper().tolist()
neg_seqs = mpra_df.loc[~mpra_df["active"].astype(bool), "sequence"].astype(str).str.upper().tolist()
# Keep only clean A/C/G/T sequences (for Caduceus compatibility)
pos_seqs = [s for s in pos_seqs if set(s).issubset({"A", "C", "G", "T"})]
neg_seqs = [s for s in neg_seqs if set(s).issubset({"A", "C", "G", "T"})]
rng = np.random.default_rng(SEED)
rng.shuffle(pos_seqs); rng.shuffle(neg_seqs)
n_tr_p = min(500, len(pos_seqs) // 2); n_tr_n = min(500, len(neg_seqs) // 2)
dna_tr_seqs = pos_seqs[:n_tr_p] + neg_seqs[:n_tr_n]
dna_tr_y = np.array([1] * n_tr_p + [0] * n_tr_n)
dna_te_seqs = pos_seqs[n_tr_p:n_tr_p+500] + neg_seqs[n_tr_n:n_tr_n+500]
dna_te_y = np.array([1] * len(pos_seqs[n_tr_p:n_tr_p+500]) + [0] * len(neg_seqs[n_tr_n:n_tr_n+500]))
print(f"[DNA] Train={len(dna_tr_seqs)} Test={len(dna_te_seqs)} seq_len={len(dna_tr_seqs[0])} (active={len(pos_seqs)}, inactive={len(neg_seqs)})", flush=True)


def run_dna_model(name, model, tok, linears, readouts=("cls", "mean_pool"), bs=32):
    print(f"\n==================== [{name}] x 9 Published Quant Schemes (DNA Promoters) ====================", flush=True)
    def ext(seqs):
        co, mo = [], []
        with torch.inference_mode():
            for lo in range(0, len(seqs), bs):
                enc = tok(seqs[lo:lo+bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
                if "token_type_ids" in enc and name == "Caduceus-16L":
                    del enc["token_type_ids"]
                try:
                    out = model(**enc, output_hidden_states=True)
                    hs = out.hidden_states[-1].float() if hasattr(out, "hidden_states") and out.hidden_states is not None else out[0].float()
                except TypeError:
                    out = model(enc["input_ids"])
                    hs = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).float()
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
                print(f"  [{name:12s} {ro:9s} fp32_ref   ] Acc={acc:.4f}", flush=True)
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


def _load_caduceus():
    sys.path.insert(0, str(ROOT / "code/expansion"))
    from caduceus_probe import Backbone
    from safetensors.torch import load_file
    w = next((ROOT / "staging/kuleshov-group__caduceus-ph_seqlen-131k_d_model-256_n_layer-16").iterdir())
    with torch.device("meta"):
        m = Backbone()
    weights = load_file(str(w / "model.safetensors"))
    sd = {}
    for k in m.state_dict():
        src = "caduceus.backbone." + k
        if src not in weights:
            src = src.replace("mamba_rev", "mamba_fwd")
        sd[k] = weights[src]
    m.load_state_dict(sd, assign=True)
    m = m.cuda().bfloat16().eval()
    return m

def _load_dnabert2():
    w = next((ROOT / "staging/zhihan1996__DNABERT-2-117M").iterdir())
    m = AutoModel.from_pretrained(str(w), trust_remote_code=True, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    sys.modules[type(m.encoder.layer[0].attention.self).__module__].flash_attn_qkvpacked_func = None
    return m, AutoTokenizer.from_pretrained(str(w), trust_remote_code=True, local_files_only=True)

# 1a. NT-v2-500M
try:
    nt_dir = str(next(Path("/root/.cache/huggingface/hub/models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species/snapshots").iterdir()))
    nt_m = AutoModelForMaskedLM.from_pretrained(nt_dir, trust_remote_code=True, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    nt_t = AutoTokenizer.from_pretrained(nt_dir, trust_remote_code=True, local_files_only=True)
    nt_l = [x for _, x in nt_m.esm.encoder.named_modules() if isinstance(x, torch.nn.Linear)]
    all_out["nt_v2_500m"] = run_dna_model("NT-v2-500M", nt_m, nt_t, nt_l, ("cls", "mean_pool"))
    del nt_m; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    print(f"[WARN] nt_v2_500m failed: {e}", flush=True); all_out["nt_v2_500m"] = {"error": str(e)}

# 1b. Caduceus-16L (custom Triton Backbone, mean_pool)
try:
    cad_m = _load_caduceus()
    cad_l = [x for _, x in cad_m.layers.named_modules() if isinstance(x, torch.nn.Linear)]
    table = {a: i for i, a in enumerate("ACGT", 7)}
    def cad_ext(seqs, bs=32):
        mo = []
        with torch.inference_mode():
            for lo in range(0, len(seqs), bs):
                batch = seqs[lo:lo+bs]
                L = max(len(s) for s in batch) + 1
                ids = torch.full((len(batch), L), 4, dtype=torch.long, device=device)
                for j, s in enumerate(batch):
                    ids[j, :len(s)] = torch.tensor([table[a] for a in s], device=device)
                    ids[j, len(s)] = 1
                h = cad_m(ids)[:, :-1].float().mean(dim=1)
                mo.append(h.cpu().numpy())
        return np.concatenate(mo, 0)
    print("\n==================== [Caduceus-16L] x 9 Published Quant Schemes (HepG2 LentiMPRA) ====================", flush=True)
    tr_m = cad_ext(dna_tr_seqs)
    sc_m = StandardScaler().fit(tr_m); clf_m = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_m.transform(tr_m), dna_tr_y)
    stats_m = collect_act_stats(cad_l, lambda: cad_ext(dna_tr_seqs[:128]))
    res_cad = {"mean_pool": {}}; ref_cad = None
    for sch in SCHEMES:
        saved = apply_scheme(cad_l, sch, stats_m)
        emb = cad_ext(dna_te_seqs)
        restore_scheme(saved)
        pred = clf_m.predict(sc_m.transform(emb))
        acc = float((pred == dna_te_y).mean())
        if sch == "bf16":
            ref_cad = (emb, pred); res_cad["mean_pool"][sch] = {"acc": round(acc, 4)}
            print(f"  [Caduceus-16L mean_pool bf16       ] Acc={acc:.4f}", flush=True)
            continue
        re_, rp = ref_cad; dh = emb - re_
        coh = float(np.linalg.norm(dh.mean(0)) / max(np.linalg.norm(dh, axis=1).mean(), 1e-12))
        p01 = int(((rp == 0) & (pred == 1)).sum()); p10 = int(((rp == 1) & (pred == 0)).sum()); flips = p01 + p10
        kap = round(abs(p01 - p10) / max(flips, 1), 3)
        res_cad["mean_pool"][sch] = {"acc": round(acc, 4), "coh": round(coh, 4), "flip_pct": round(flips / len(rp) * 100, 2), "p01": p01, "p10": p10, "kappa": kap}
        print(f"  [Caduceus-16L mean_pool {sch:11s}] Acc={acc:.4f} coh={coh:.3f} flip={flips/len(rp)*100:5.2f}% ({p01}:{p10}, k={kap:.3f})", flush=True)
    all_out["caduceus_16l"] = res_cad
    del cad_m; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    print(f"[WARN] caduceus_16l failed: {e}", flush=True); all_out["caduceus_16l"] = {"error": str(e)}

# 1c. DNABERT-2-117M (eager attention with ALiBi, flash_attn_qkvpacked_func=None)
try:
    db_m, db_t = _load_dnabert2()
    db_l = [x for _, x in db_m.encoder.named_modules() if isinstance(x, torch.nn.Linear)]
    all_out["dnabert2_117m"] = run_dna_model("DNABERT-2", db_m, db_t, db_l, ("cls", "mean_pool"))
    del db_m; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    print(f"[WARN] dnabert2_117m failed: {e}", flush=True); all_out["dnabert2_117m"] = {"error": str(e)}

# ==============================================================================
# PART 2: CellFM-800M (2025 RetNet) on HLCA 230 held-out donors (subsampled 4000 test cells for speed)
# ==============================================================================
print("\n==================== [CellFM-800M] x 9 Published Quant Schemes (HLCA 230 Donors) ====================", flush=True)
try:
    deps = ROOT / "deps/expansion"
    sys.path.insert(0, str(deps / "PerturbLab-main/perturblab/models/cellfm/_modeling"))
    from components.finetune import FinetuneModel
    w = next((ROOT / "staging/perturblab__cellfm-800m").iterdir())
    cfg = SimpleNamespace(**json.loads((w / "config.json").read_text()), enc_dropout=0.0)
    sd = torch.load(w / "model.pt", weights_only=True, mmap=True, map_location="cpu")["base_model"]
    with torch.device("meta"):
        cfm = FinetuneModel(cfg.n_genes, cfg)
    cfm.load_state_dict(sd, assign=True)
    cfm = cfm.bfloat16().cuda().eval()
    def ffn_clean(self, x): return self.o_proj(self.u_proj(x) * self.v_proj(x))
    for l in cfm.encoder: l.ffn.forward = types.MethodType(ffn_clean, l.ffn)
    cfm_lins = [m for l in cfm.encoder for m in l.modules() if isinstance(m, torch.nn.Linear)]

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
    # Subsample 2500 train + 2500 test cells (balanced, includes all Mac/Mono up to 1500) for ~5 min runtime on 40L 800M model
    tr_sub = rng_sp.choice(tr_i, min(2500, len(tr_i)), replace=False)
    te_sub = rng_sp.choice(te_i, min(2500, len(te_i)), replace=False)
    sel_all = np.unique(np.concatenate([tr_sub, te_sub]))

    vocab_df = pd.read_csv(deps / "CellFM-main/csv/gene_info.csv")
    vocab = {str(g).upper(): i for i, g in enumerate(vocab_df.iloc[:, 0], 1)}
    adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
    sym_col = "feature_name" if "feature_name" in adata.raw.var.columns else "original_gene_symbols"
    syms = [str(s).upper() for s in adata.raw.var[sym_col]]
    kc, kv = [], []
    for j, s in enumerate(syms):
        if s in vocab: kc.append(j); kv.append(vocab[s])
    kc = np.array(kc, dtype=np.int64); kv = np.array(kv, dtype=np.int32)

    MAX_G = 254
    orig_sel = df10["orig_idx"].values[sel_all].astype(np.int64)
    ord_s = np.argsort(orig_sel); inv_s = np.argsort(ord_s)
    mat_s = adata.raw.X[orig_sel[ord_s]]
    mat_s = (mat_s.tocsr() if sp.issparse(mat_s) else sp.csr_matrix(mat_s))[inv_s][:, kc].tocsr()

    gids = np.zeros((len(sel_all), MAX_G + 2), dtype=np.int64)
    exprs = np.zeros((len(sel_all), MAX_G + 2), dtype=np.float32)
    zmsk = np.zeros((len(sel_all), MAX_G + 2), dtype=np.float32)
    for row_i in range(len(sel_all)):
        st, ed = mat_s.indptr[row_i], mat_s.indptr[row_i + 1]
        cols = mat_s.indices[st:ed]; vals = mat_s.data[st:ed].astype(np.float32)
        tot = vals.sum()
        if tot > 0: vals = np.log1p(vals * (1e4 / tot))
        if len(vals) > MAX_G:
            top = np.argpartition(-vals, MAX_G)[:MAX_G]
            cols, vals = cols[top], vals[top]
        L = len(vals)
        gids[row_i, 0] = 0; zmsk[row_i, 0] = 1.0
        gids[row_i, 1:1+L] = kv[cols]; exprs[row_i, 1:1+L] = vals; zmsk[row_i, 1:1+L] = 1.0
    pos_map = {int(v): idx for idx, v in enumerate(sel_all)}
    tr_p = np.array([pos_map[int(v)] for v in tr_sub])
    te_p = np.array([pos_map[int(v)] for v in te_sub])

    def cfm_ext(pidx, bs=32):
        co, mo = [], []
        with torch.inference_mode():
            for lo in range(0, len(pidx), bs):
                b = pidx[lo:lo+bs]
                eg = torch.from_numpy(gids[b]).cuda()
                ee = torch.from_numpy(exprs[b]).bfloat16().cuda()
                zm = torch.from_numpy(zmsk[b]).bfloat16().cuda()
                # CellFM official embedding_infer (matches code/expansion/other_adapters.py)
                with torch.autocast("cuda", torch.bfloat16):
                    xf = cfm.embedding_infer(ee[:, 1:].contiguous(), eg[:, 1:].contiguous(), None, zm[:, 1:].contiguous())[0].float()
                co.append(xf[:, 0, :].cpu().numpy())
                mm = zm[:, 1:].float()
                mo.append(((xf[:, 1:, :] * mm.unsqueeze(-1)).sum(1) / mm.sum(1, keepdim=True).clamp(min=1.0)).cpu().numpy())
        return np.concatenate(co, 0), np.concatenate(mo, 0)

    tr_c, tr_m = cfm_ext(tr_p)
    sc_c = StandardScaler().fit(tr_c); clf_c = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_c.transform(tr_c), y10[tr_sub])
    sc_m = StandardScaler().fit(tr_m); clf_m = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_m.transform(tr_m), y10[tr_sub])
    cfm_stats = collect_act_stats(cfm_lins, lambda: cfm_ext(tr_p[:128]))

    MAC_ID, MONO_ID = C2ID["Macrophage"], C2ID["Monocyte"]
    cfm_res = {"cls": {}, "mean_pool": {}}; cfm_ref = {}
    for sch in SCHEMES:
        saved = apply_scheme(cfm_lins, sch, cfm_stats)
        tc, tm = cfm_ext(te_p)
        restore_scheme(saved)
        for ro, emb, sc, clf in [("cls", tc, sc_c, clf_c), ("mean_pool", tm, sc_m, clf_m)]:
            pred = clf.predict(sc.transform(emb))
            acc = float((pred == y10[te_sub]).mean())
            if sch == "bf16":
                cfm_ref[ro] = (emb, pred)
                cfm_res[ro][sch] = {"acc": round(acc, 4)}
                print(f"  [CellFM-800M  {ro:9s} bf16       ] Acc={acc:.4f}", flush=True)
                continue
            re_, rp = cfm_ref[ro]
            dh = emb - re_
            coh = float(np.linalg.norm(dh.mean(0)) / max(np.linalg.norm(dh, axis=1).mean(), 1e-12))
            fl = float((pred != rp).mean() * 100)
            jsd = comp_jsd(pred, rp, 10)
            m2n = int(((rp == MAC_ID) & (pred == MONO_ID)).sum()); n2m = int(((rp == MONO_ID) & (pred == MAC_ID)).sum())
            kap = round(abs(m2n - n2m) / max(m2n + n2m, 1), 3)
            cfm_res[ro][sch] = {"acc": round(acc, 4), "coh": round(coh, 4), "flip_pct": round(fl, 2), "jsd": round(jsd, 5), "m2n": m2n, "n2m": n2m, "kappa": kap}
            print(f"  [CellFM-800M  {ro:9s} {sch:11s}] Acc={acc:.4f} coh={coh:.3f} flip={fl:5.2f}% JSD={jsd:.4f} M<>Mo={m2n}/{n2m}(k={kap:.2f})", flush=True)
    all_out["cellfm_800m"] = cfm_res
except Exception as e:
    import traceback; traceback.print_exc()
    all_out["cellfm_800m"] = {"error": str(e)}

all_out["elapsed_sec"] = round(time.time() - t0, 1)
(OUT_DIR / "dna_and_cellfm_quant_summary.json").write_text(json.dumps(all_out, indent=2))
print(f"\n[DNA + CELLFM COMPLETE] elapsed={all_out['elapsed_sec']}s", flush=True)
