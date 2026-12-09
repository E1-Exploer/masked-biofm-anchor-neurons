#!/usr/bin/env python3
"""~2-min Addendum: Exact 4-bit NormalFloat (NF4, blocksize=64, W4A16 — Chen et al., Nat. Comput. Sci. 2026 / QLoRA)
on Geneformer-V2-316M (HLCA 230 held-out donors, [CLS] & MeanPool) and 2025 ESMC-600M (ProteinGym 3 assays).
"""
import gc, json, pickle, sys, time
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
from transformers import BertForMaskedLM

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
sys.path.insert(0, "/cloud/cloud-ssd1/paper2_cross_model_validation/code/expansion")
from run_h4_hlca_stage0 import C2ID, SEED, GF_DIR, map_10class, comp_jsd, bh_fdr
from load import load_esm

t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_published_quant_downstream")
device = torch.device("cuda")
MAC_ID, MONO_ID = C2ID["Macrophage"], C2ID["Monocyte"]
HALLMARK_GENES = ["SPP1", "FN1", "MMP7", "CHI3L1", "LGMN", "GPNMB", "APOE", "MARCO", "FABP4"]

# Exact bitsandbytes NF4 16-level codebook (Dettmers et al., NeurIPS 2023 QLoRA)
NF4_LEVELS = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
], device=device, dtype=torch.float32)


def q_nf4_b64(w: torch.Tensor) -> torch.Tensor:
    K = w.shape[-1]
    pad = (64 - (K % 64)) % 64
    win = F.pad(w, (0, pad)) if pad > 0 else w
    wf = win.float().reshape(-1, win.shape[-1] // 64, 64)
    absmax = torch.clamp(wf.abs().amax(dim=-1, keepdim=True), min=1e-12)
    norm = wf / absmax
    idx = (norm.unsqueeze(-1) - NF4_LEVELS).abs().argmin(dim=-1)
    q = (NF4_LEVELS[idx] * absmax).reshape(win.shape)
    return (q[..., :K] if pad > 0 else q).to(w.dtype)


# --- Suite A: Geneformer-V2-316M ---
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
eval_tokens_list = pickle.load(open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb"))
tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
PAD_ID = tok_dict["<pad>"]

adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
raw_var = adata.raw.var
sym_col = "feature_name" if "feature_name" in raw_var.columns else "original_gene_symbols"
var_syms = list(raw_var[sym_col].astype(str))
hallmark_col_idx = {g: var_syms.index(g) for g in HALLMARK_GENES if g in var_syms}

eval_orig_idx = eval_df["orig_idx"].values.astype(np.int64)
eval_df["lung_condition"] = adata.obs["lung_condition"].astype(str).values[eval_orig_idx]
eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
idx10 = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
toks10 = [eval_tokens_list[i][:1024] for i in idx10]
y10 = np.array([C2ID[c] for c in df10["cls10"]], dtype=np.int64)

rng_sp = np.random.default_rng(SEED)
unique_donors = df10.groupby("donor_id", observed=True)["disease"].first().reset_index()
train_donors, test_donors = set(), set()
for dis, grp in unique_donors.groupby("disease", observed=True):
    ds = list(grp["donor_id"].values); rng_sp.shuffle(ds); half = len(ds) // 2
    train_donors.update(ds[:half]); test_donors.update(ds[half:])
tr10_idx = np.where(df10["donor_id"].isin(train_donors).values)[0]
te10_idx = np.where(df10["donor_id"].isin(test_donors).values)[0]
df10_te = df10.iloc[te10_idx].copy().reset_index(drop=True)

te_orig = df10_te["orig_idx"].values.astype(np.int64)
ord_te = np.argsort(te_orig); inv_te = np.argsort(ord_te)
mat_te = adata.raw.X[te_orig[ord_te]]
mat_te = (mat_te.tocsr() if sp.issparse(mat_te) else sp.csr_matrix(mat_te))[inv_te]
donors_te = df10_te["donor_id"].astype(str).values
is_ipf_te = (df10_te["lung_condition"].astype(str).values == "IPF")
is_norm_te = (df10_te["disease"].astype(str).values == "normal")


def run_de(pred_ref, pred_q, target_id):
    def gd(pred):
        m = (pred == target_id); ipf_d, norm_d = {}, {}
        for d in np.unique(donors_te[m]):
            idx = np.where(m & (donors_te == d))[0]
            if len(idx) < 5: continue
            (ipf_d if is_ipf_te[idx[0]] else norm_d)[d] = idx if (is_ipf_te[idx[0]] or is_norm_te[idx[0]]) else None
        return {k: v for k, v in ipf_d.items() if v is not None}, {k: v for k, v in norm_d.items() if v is not None}
    ir, nr = gd(pred_ref); iq, nq = gd(pred_q)
    ci = sorted(set(ir) & set(iq)); cn = sorted(set(nr) & set(nq))
    if len(ci) < 3 or len(cn) < 3:
        return {"n_ipf": len(ci), "n_norm": len(cn), "jaccard": None, "hm_fp": None}
    def pb(dm, dl):
        rows = []
        for d in dl:
            v = np.asarray(mat_te[dm[d]].sum(axis=0)).ravel().astype(np.float64)
            tot = v.sum()
            rows.append(np.log1p(v * (1e6 / tot)) if tot > 0 else v)
        return np.vstack(rows)
    def ss(im, nm):
        keep = np.where((np.vstack([im, nm]) > 0).sum(axis=0) >= 5)[0]
        _, pv = stats.ttest_ind(im[:, keep], nm[:, keep], axis=0, equal_var=False)
        qv = bh_fdr(np.nan_to_num(pv, nan=1.0))
        return set(int(keep[i]) for i in range(len(keep)) if qv[i] < 0.05)
    sr = ss(pb(ir, ci), pb(nr, cn)); sq = ss(pb(iq, ci), pb(nq, cn))
    return {"n_ipf": len(ci), "n_norm": len(cn), "jaccard": round(len(sr & sq) / max(len(sr | sq), 1), 4),
            "n_ref": len(sr), "n_q": len(sq), "hm_fp": [g for g, c in hallmark_col_idx.items() if (c in sq) and (c not in sr)]}


gf = BertForMaskedLM.from_pretrained(GF_DIR, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to(device).eval()
gf_lins = [sub for blk in gf.bert.encoder.layer for sub in [
    blk.attention.self.query, blk.attention.self.key, blk.attention.self.value,
    blk.attention.output.dense, blk.intermediate.dense, blk.output.dense]]


def gf_ext(seqs, bs=64):
    co, mo = [], []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            sub = seqs[lo:lo+bs]; ml = max(len(s) for s in sub)
            ids = np.full((len(sub), ml), PAD_ID, dtype=np.int64); am = np.zeros((len(sub), ml), dtype=np.int64)
            for i, s in enumerate(sub): ids[i, :len(s)] = s; am[i, :len(s)] = 1
            ti = torch.tensor(ids, device=device); ta = torch.tensor(am, device=device)
            hs = gf(input_ids=ti, attention_mask=ta, output_hidden_states=True).hidden_states[-1].float()
            co.append(hs[:, 0, :].cpu().numpy())
            mm = ta.clone().float(); mm[:, 0] = 0.0
            mo.append(((hs * mm.unsqueeze(-1)).sum(dim=1) / mm.sum(dim=1, keepdim=True).clamp(min=1.0)).cpu().numpy())
    return np.concatenate(co, 0), np.concatenate(mo, 0)


tr_c, tr_m = gf_ext([toks10[i] for i in tr10_idx])
sc_c = StandardScaler().fit(tr_c); clf_c = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_c.transform(tr_c), y10[tr10_idx])
sc_m = StandardScaler().fit(tr_m); clf_m = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_m.transform(tr_m), y10[tr10_idx])
te_seqs = [toks10[i] for i in te10_idx]
ref_c, ref_m = gf_ext(te_seqs)
pr_c = clf_c.predict(sc_c.transform(ref_c)); pr_m = clf_m.predict(sc_m.transform(ref_m))

saved = []
for mod in gf_lins:
    saved.append((mod, mod.forward))
    Wq = q_nf4_b64(mod.weight.detach()); b = mod.bias.detach() if mod.bias is not None else None
    mod.forward = (lambda wq, bias: (lambda x: F.linear(x, wq, bias)))(Wq, b)
qc, qm = gf_ext(te_seqs)
for mod, orig in saved: mod.forward = orig

nf4_a = {}
for name, emb, ref_e, pred_r, sc, clf in [("cls", qc, ref_c, pr_c, sc_c, clf_c), ("mean_pool", qm, ref_m, pr_m, sc_m, clf_m)]:
    pred = clf.predict(sc.transform(emb))
    dh = emb - ref_e
    coh = float(np.linalg.norm(dh.mean(0)) / max(np.linalg.norm(dh, axis=1).mean(), 1e-12))
    cos = float(np.mean(np.sum(emb * ref_e, 1) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(ref_e, axis=1) + 1e-12)))
    m2n = int(((pred_r == MAC_ID) & (pred == MONO_ID)).sum()); n2m = int(((pred_r == MONO_ID) & (pred == MAC_ID)).sum())
    mac_de = run_de(pred_r, pred, MAC_ID); mono_de = run_de(pred_r, pred, MONO_ID)
    nf4_a[name] = {
        "acc": round(float((pred == y10[te10_idx]).mean()), 4), "cos": round(cos, 5), "coh_ratio": round(coh, 4),
        "flip_pct": round(float((pred != pred_r).mean() * 100), 2), "jsd": round(comp_jsd(pred, pred_r, 10), 6),
        "mac_pct": round(float((pred == MAC_ID).mean() * 100), 2), "mono_pct": round(float((pred == MONO_ID).mean() * 100), 2),
        "mac_to_mono": m2n, "mono_to_mac": n2m, "mm_kappa": round(abs(m2n - n2m) / max(m2n + n2m, 1), 3),
        "mac_de": mac_de, "mono_de": mono_de,
    }
    print(f"  [GF-316M {name:9s} nf4_b64    ] Acc={nf4_a[name]['acc']:.4f} cos={cos:.4f} coh={coh:.3f} flip={nf4_a[name]['flip_pct']:5.2f}% "
          f"M<>Mo={m2n}/{n2m}(k={nf4_a[name]['mm_kappa']:.2f}) MacJ={mac_de['jaccard']} MonoJ={mono_de['jaccard']} hm_fp={mono_de['hm_fp']}", flush=True)

del gf, gf_lins; gc.collect(); torch.cuda.empty_cache()

# --- Suite B: ESMC-600M ---
esmc = load_esm("esmc600"); etok = esmc.tokenizer; MASK_ID = etok.mask_token_id
esmc_lins = [sub for blk in esmc.transformer.blocks for sub in list(blk.ffn.modules()) + list(blk.attn.modules()) if isinstance(sub, torch.nn.Linear)]
assays_meta = json.loads(Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/selected_6_assays.json").read_text())
ref_seq_map = dict(zip(*pd.read_csv("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")[["DMS_id", "target_seq"]].values.T))
target_assays = [a for a in assays_meta if any(k in a["DMS_id"] for k in ["MSH2_HUMAN", "HSP82_YEAST", "ADRB2_HUMAN"])]


def eval_esmc(wt_ids, muts, bs=16):
    up = sorted(set(m[0] for m in muts)); lp_map = {}
    with torch.inference_mode():
        for lo in range(0, len(up), bs):
            sp_ = up[lo:lo+bs]; batch = []
            for p in sp_:
                s = list(wt_ids); s[p + 1] = MASK_ID; batch.append(s)
            lg = esmc(sequence_tokens=torch.tensor(batch, device=device)).sequence_logits.float()
            for bi, p in enumerate(sp_): lp_map[p] = F.log_softmax(lg[bi, p + 1], dim=-1).cpu().numpy()
    llrs, ds = [], []
    for p, w, m_, dv in muts:
        llrs.append(float(lp_map[p][etok.encode(m_, add_special_tokens=False)[0]] - lp_map[p][etok.encode(w, add_special_tokens=False)[0]]))
        ds.append(dv)
    return np.array(llrs), np.array(ds)


adata_e = {}
for a in target_assays:
    did = a["DMS_id"]; wt = ref_seq_map[did][:1022]; df_a = pd.read_csv(a["file"])
    df_a = df_a[~df_a["mutant"].astype(str).str.contains(":")].sample(n=400, random_state=SEED)
    muts = [(int(mt[1:-1]) - 1, mt[0], mt[-1], float(dv)) for mt, dv in zip(df_a["mutant"], df_a["DMS_score"]) if 0 <= int(mt[1:-1]) - 1 < len(wt) - 2]
    adata_e[did] = (etok.encode(wt), muts)

ref_e_map = {did: eval_esmc(wids, muts) for did, (wids, muts) in adata_e.items()}
saved = []
for mod in esmc_lins:
    saved.append((mod, mod.forward))
    Wq = q_nf4_b64(mod.weight.detach()); b = mod.bias.detach() if mod.bias is not None else None
    mod.forward = (lambda wq, bias: (lambda x: F.linear(x, wq, bias)))(Wq, b)

nf4_b = {}
for did, (wids, muts) in adata_e.items():
    llrs, ds = eval_esmc(wids, muts)
    rllrs, _ = ref_e_map[did]
    rho = float(stats.spearmanr(llrs, ds).statistic)
    sh = float((llrs - rllrs).mean())
    rp, qp = (rllrs < -7.5), (llrs < -7.5)
    fn, fp = int((rp & (~qp)).sum()), int(((~rp) & qp).sum())
    nf4_b[did] = {"spearman": round(rho, 4), "mean_shift": round(sh, 4), "fn": fn, "fp": fp, "total_flips": fn + fp, "kappa": round(abs(fn - fp) / max(fn + fp, 1), 3)}
    print(f"  [ESMC-600M {did[:11]:11s} nf4_b64    ] rho={rho:.4f} shift={sh:+.3f} FN={fn:2d} FP={fp:2d} tot={fn+fp:2d} k={nf4_b[did]['kappa']:.3f}", flush=True)

# Merge into summary JSON
sp_path = OUT_DIR / "published_quant_downstream_summary.json"
summ = json.loads(sp_path.read_text())
summ["suite_a_gf316m_hlca"]["cls"]["nf4_b64"] = nf4_a["cls"]
summ["suite_a_gf316m_hlca"]["mean_pool"]["nf4_b64"] = nf4_a["mean_pool"]
for did in nf4_b:
    summ["suite_b_esmc600_proteingym"][did]["nf4_b64"] = nf4_b[did]
sp_path.write_text(json.dumps(summ, indent=2))
print(f"[NF4 ADDENDUM COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
