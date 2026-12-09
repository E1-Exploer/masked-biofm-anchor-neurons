#!/usr/bin/env python3
"""Cross-model replication of Section 2 (Background-gene subtractor & strict 52-IPF deconfounding)
on scGPT-whole-human (53M, 12-layer continuous binned-expression single-cell Transformer):
  Part A: 12-layer FC2 (linear2) input activation scan on HLCA 297 donors (52 strict IPF vs 245 normal)
  Part B: Strict 52-IPF vs 245-normal donor OLS deconfounding (+study FE, BH-FDR, 4-fold LOSO)
  Part C: End-to-end causal clamping through scGPT MVC gene decoder -> lung gene prevalence Spearman rho & RPL/RPS test
"""
import json, sys, time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
import statsmodels.api as sm
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, SequentialSampler

SCGPT_ROOT = Path("/cloud/cloud-ssd1/scgpt-quant-matrix")
sys.path.insert(0, str(SCGPT_ROOT / "third_party" / "scGPT"))
sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")

from scgpt.data_collator import DataCollator
from scgpt.model import TransformerModel
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import load_pretrained
from run_h4_hlca_stage0 import bh_fdr

torch.backends.mha.set_fastpath_enabled(False)
t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_published_quant_downstream")
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

# 1. Load scGPT-whole-human
MODEL_DIR = SCGPT_ROOT / "weights" / "scgpt-whole-human"
configs = json.loads((MODEL_DIR / "args.json").read_text())
vocab = GeneVocab.from_file(MODEL_DIR / "vocab.json")
for s in [configs["pad_token"], "<cls>", "<eoc>"]:
    if s not in vocab:
        vocab.append_token(s)
vocab.set_default_index(vocab[configs["pad_token"]])

model = TransformerModel(
    ntoken=len(vocab), d_model=configs["embsize"], nhead=configs["nheads"],
    d_hid=configs["d_hid"], nlayers=configs["nlayers"], nlayers_cls=configs["n_layers_cls"],
    n_cls=1, vocab=vocab, dropout=configs["dropout"],
    pad_token=configs["pad_token"], pad_value=configs["pad_value"],
    do_mvc=True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
    explicit_zero_prob=False, use_fast_transformer=False, fast_transformer_backend="flash", pre_norm=False,
)
load_pretrained(model, torch.load(MODEL_DIR / "best_model.pt", map_location="cpu", weights_only=False), verbose=False)
model = model.to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)
print("[scGPT] Loaded whole-human (12 layers, d_model=512, d_hid=512, do_mvc=True)", flush=True)

# 2. Load strict 52-IPF vs 245-Normal HLCA panel (297 donors, up to 20 cells/donor for fast slicing)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
# Identify strict IPF (4 studies, excluding Schiller_2020 uncharacterized fibrosis) vs normal
is_norm = eval_df["disease"].astype(str).str.lower() == "normal"
is_pf = eval_df["disease"].astype(str).str.lower() == "pulmonary fibrosis"
if "lung_condition" in eval_df.columns:
    is_strict_ipf = eval_df["lung_condition"].astype(str) == "IPF"
else:
    is_strict_ipf = is_pf & (~eval_df["study"].astype(str).str.contains("Schiller", case=False, na=False))
sub_df = eval_df[is_norm | is_strict_ipf].copy().reset_index(drop=True)
sub_df["is_ipf"] = is_strict_ipf[is_norm | is_strict_ipf].astype(int).values
print(f"[HLCA] Filtered strict IPF + Normal: {len(sub_df)} cells, {sub_df['donor_id'].nunique()} donors (IPF={sub_df.loc[sub_df['is_ipf']==1, 'donor_id'].nunique()}, Normal={sub_df.loc[sub_df['is_ipf']==0, 'donor_id'].nunique()})", flush=True)

# Sample up to 20 cells per donor deterministically (~5,500 cells)
rng = np.random.default_rng(42)
keep_rows = []
for d, grp in sub_df.groupby("donor_id", observed=True):
    idx = grp.index.values
    if len(idx) > 20:
        idx = rng.choice(idx, size=20, replace=False)
    keep_rows.extend(sorted(idx))
df_run = sub_df.iloc[keep_rows].copy().reset_index(drop=True)
print(f"[HLCA] Sampled {len(df_run)} cells across {df_run['donor_id'].nunique()} donors", flush=True)

adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
sym_col = "feature_name" if "feature_name" in adata.raw.var.columns else "original_gene_symbols"
syms = [str(s) for s in adata.raw.var[sym_col]]
kc, kv, k_sym = [], [], []
for j, s in enumerate(syms):
    if s in vocab:
        kc.append(j); kv.append(vocab[s]); k_sym.append(s)
    elif s.upper() in vocab:
        kc.append(j); kv.append(vocab[s.upper()]); k_sym.append(s.upper())
kc = np.array(kc, dtype=np.int64); kv = np.array(kv, dtype=np.int64)
k_sym = np.array(k_sym)

orig_sel = df_run["orig_idx"].values.astype(np.int64)
ord_a = np.argsort(orig_sel); inv_a = np.argsort(ord_a)
mat_all = adata.raw.X[orig_sel[ord_a]]
mat_all = (mat_all.tocsr() if sp.issparse(mat_all) else sp.csr_matrix(mat_all))[inv_a][:, kc].tocsr()
print(f"[HLCA] Sliced raw matrix {mat_all.shape}", flush=True)

# Compute cell-level covariates (seq_len, ribo_frac, mito_frac, b2m_expr)
is_ribo = np.array([s.startswith(("RPL", "RPS")) for s in k_sym])
is_mito = np.array([s.startswith("MT-") for s in k_sym])
b2m_pos = np.where(k_sym == "B2M")[0]
cell_seq_len = np.diff(mat_all.indptr).astype(np.float64)
cell_tot = np.asarray(mat_all.sum(axis=1)).ravel().astype(np.float64)
cell_tot_safe = np.maximum(cell_tot, 1.0)
cell_ribo = np.asarray(mat_all[:, is_ribo].sum(axis=1)).ravel() / cell_tot_safe
cell_mito = np.asarray(mat_all[:, is_mito].sum(axis=1)).ravel() / cell_tot_safe
cell_b2m = np.log1p(np.asarray(mat_all[:, b2m_pos[0]].toarray()).ravel() / cell_tot_safe * 1e4) if len(b2m_pos) > 0 else np.zeros(len(df_run))
df_run["seq_len"] = cell_seq_len
df_run["ribo_frac"] = cell_ribo
df_run["mito_frac"] = cell_mito
df_run["b2m_expr"] = cell_b2m

# Lung gene prevalence across these cells (for causal decoding!)
gene_prev = np.asarray((mat_all > 0).mean(axis=0)).ravel()

pad_id = vocab[configs["pad_token"]]
cls_id = vocab["<cls>"]
pad_val = configs["pad_value"]
MAX_LEN = 512

class HLCADataset(torch.utils.data.Dataset):
    def __init__(self, n_rows): self.n = n_rows
    def __len__(self): return self.n
    def __getitem__(self, idx):
        st, ed = mat_all.indptr[idx], mat_all.indptr[idx + 1]
        cols = mat_all.indices[st:ed]; vals = mat_all.data[st:ed].astype(np.float32)
        genes = np.insert(kv[cols], 0, cls_id)
        values = np.insert(vals, 0, pad_val)
        return {"id": idx, "genes": torch.from_numpy(genes).long(), "expressions": torch.from_numpy(values).float()}

collator = DataCollator(
    do_padding=True, pad_token_id=pad_id, pad_value=pad_val,
    do_mlm=False, do_binning=True, max_length=MAX_LEN,
    sampling=True, keep_first_n_tokens=1,
)
torch.manual_seed(0); np.random.seed(0)
ds = HLCADataset(len(df_run))
loader = DataLoader(ds, batch_size=64, sampler=SequentialSampler(ds), collate_fn=collator, num_workers=0)
gs, es = [], []
for b in loader:
    gs.append(b["gene"].cpu()); es.append(b["expr"].cpu())

# ==============================================================================
# PART A: 12-Layer FC2 (linear2) input scan on HLCA lung cells
# ==============================================================================
print("\n==================== [Part A] scGPT 12-Layer FC2 Scan on HLCA ====================", flush=True)
n_layers = len(model.transformer_encoder.layers)
d_hid = model.transformer_encoder.layers[0].linear2.in_features
cls_acts = [np.zeros((len(df_run), d_hid), dtype=np.float32) for _ in range(n_layers)]
tok_abs_sum = [np.zeros(d_hid, dtype=np.float64) for _ in range(n_layers)]
tok_cnt = [0 for _ in range(n_layers)]

hooks = []
cur_slice = [0, 0]
cur_mask = [None]
for li, layer in enumerate(model.transformer_encoder.layers):
    def mk_hk(idx):
        def hk(_m, inp):
            x = inp[0].detach().float()  # (B, L, d_hid)
            lo, hi = cur_slice
            cls_acts[idx][lo:hi] = x[:, 0, :].cpu().numpy()
            valid = (~cur_mask[0])
            valid[:, 0] = False
            if valid.any():
                tok_abs_sum[idx] += x[valid].abs().sum(0).cpu().numpy()
                tok_cnt[idx] += int(valid.sum().item())
        return hk
    hooks.append(layer.linear2.register_forward_pre_hook(mk_hk(li)))

with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        pos = 0
        for g, e in zip(gs, es):
            bs = g.shape[0]
            g = g.to(device, non_blocking=True); e = e.to(device, non_blocking=True)
            mask = g.eq(pad_id)
            cur_slice[0], cur_slice[1] = pos, pos + bs
            cur_mask[0] = mask
            _ = model._encode(g, e, src_key_padding_mask=mask)
            pos += bs
for h in hooks: h.remove()

scan_rows = []
for li in range(n_layers):
    A = cls_acts[li]
    mean_abs = np.abs(A).mean(0)
    mu = A.mean(0); sd = A.std(0)
    cv = sd / np.maximum(np.abs(mu), 1e-12)
    top1 = int(np.argmax(mean_abs))
    top2 = int(np.argsort(-mean_abs)[1])
    tok_m = tok_abs_sum[li][top1] / max(tok_cnt[li], 1)
    row = {
        "layer": li + 1, "top1_ch": top1,
        "top1_abs": round(float(mean_abs[top1]), 4),
        "top1_mu": round(float(mu[top1]), 4),
        "top1_cv": round(float(cv[top1]), 4),
        "top1_over_mean": round(float(mean_abs[top1] / max(mean_abs.mean(), 1e-12)), 2),
        "top1_over_top2": round(float(mean_abs[top1] / max(mean_abs[top2], 1e-12)), 2),
        "cls_selectivity": round(float(mean_abs[top1] / max(tok_m, 1e-12)), 2),
        "min_cv_ch": int(np.argmin(cv)),
        "min_cv": round(float(cv.min()), 4),
        "min_cv_abs": round(float(mean_abs[int(np.argmin(cv))]), 4),
    }
    scan_rows.append(row)
    print(f"  L{li+1:02d} top1=#{top1:3d} abs={row['top1_abs']:6.3f} cv={row['top1_cv']:.4f} iso={row['top1_over_mean']:6.1f}x sel={row['cls_selectivity']:5.2f}x | minCV=#{row['min_cv_ch']:3d} cv={row['min_cv']:.4f} abs={row['min_cv_abs']:.3f}", flush=True)

# Pick late-layer peak (last 3 layers L10-L12 by top1_abs, and also check global peak by top1_abs)
peak_row = max(scan_rows, key=lambda r: r["top1_abs"])
late_peak = max(scan_rows[-3:], key=lambda r: r["top1_abs"])
print(f"[Peak] Global: L{peak_row['layer']} #{peak_row['top1_ch']} (abs={peak_row['top1_abs']}, cv={peak_row['top1_cv']}) | Late(L10-12): L{late_peak['layer']} #{late_peak['top1_ch']} (abs={late_peak['top1_abs']}, cv={late_peak['top1_cv']})", flush=True)

# ==============================================================================
# PART B: Strict 52-IPF vs 245-Normal Donor Deconfounding OLS
# ==============================================================================
print("\n==================== [Part B] Strict 52-IPF Donor Deconfounding ====================", flush=True)
# Build donor-level metadata table
ann3 = df_run["ann_level_3"].astype(str) if "ann_level_3" in df_run.columns else df_run["cell_type"].astype(str)
df_run["is_epi"] = ann3.str.contains("Epithel|AT1|AT2|Basal|Cilia|Secretory|Club", case=False, na=False).astype(float)
df_run["is_imm"] = ann3.str.contains("Macro|Mono|T cell|B cell|NK|Dendritic|Mast|Plasma|Lymph|Myeloid|Immune", case=False, na=False).astype(float)
df_run["is_endo"] = ann3.str.contains("Endothel|EC ", case=False, na=False).astype(float)
df_run["is_stroma"] = ann3.str.contains("Fibro|Myofibro|Smooth|Stroma|Pericyte|Mesench", case=False, na=False).astype(float)

donor_meta = df_run.groupby("donor_id", observed=True).agg(
    is_ipf=("is_ipf", "first"),
    study=("study", "first"),
    assay=("assay", "first") if "assay" in df_run.columns else ("study", "first"),
    seq_len=("seq_len", "mean"),
    ribo_frac=("ribo_frac", "mean"),
    mito_frac=("mito_frac", "mean"),
    b2m_expr=("b2m_expr", "mean"),
    frac_epi=("is_epi", "mean"),
    frac_imm=("is_imm", "mean"),
    frac_endo=("is_endo", "mean"),
    frac_stroma=("is_stroma", "mean"),
).reset_index()

def zscore(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(v.std(), 1e-12)

def run_donor_ols(layer_idx, ch_idx):
    df_run["_act"] = cls_acts[layer_idx][:, ch_idx]
    d_act = df_run.groupby("donor_id", observed=True)["_act"].mean().reindex(donor_meta["donor_id"]).values
    y = zscore(d_act)
    ipf = donor_meta["is_ipf"].values.astype(float)
    _, univ_p = stats.mannwhitneyu(d_act[ipf == 1], d_act[ipf == 0], alternative="two-sided")
    rho_seq, p_seq = stats.spearmanr(d_act, donor_meta["seq_len"].values)
    # Full OLS without study
    X_base = pd.DataFrame({
        "is_ipf": ipf,
        "seq_len": zscore(donor_meta["seq_len"].values),
        "ribo_frac": zscore(donor_meta["ribo_frac"].values),
        "mito_frac": zscore(donor_meta["mito_frac"].values),
        "b2m_expr": zscore(donor_meta["b2m_expr"].values),
        "frac_epi": zscore(donor_meta["frac_epi"].values),
        "frac_imm": zscore(donor_meta["frac_imm"].values),
        "frac_endo": zscore(donor_meta["frac_endo"].values),
    })
    if "assay" in df_run.columns:
        ac = donor_meta["assay"].astype(str)
        top_a = ac.value_counts()[lambda s: s >= 5].index.tolist()[1:]
        for a in top_a:
            X_base[f"assay_{a}"] = (ac == a).astype(float).values
    m0 = sm.OLS(y, sm.add_constant(X_base)).fit()
    # +study fixed effects (studies with >= 3 donors)
    X_st = X_base.copy()
    sc = donor_meta["study"].astype(str)
    st_keep = sc.value_counts()[lambda s: s >= 3].index.tolist()[1:]
    for st in st_keep:
        X_st[f"st_{st}"] = (sc == st).astype(float).values
    m1 = sm.OLS(y, sm.add_constant(X_st)).fit()
    ci = m1.conf_int().loc["is_ipf"].values
    # 4-fold LOSO across IPF studies
    ipf_studies = sorted(donor_meta.loc[donor_meta["is_ipf"] == 1, "study"].astype(str).unique())
    loso_pass = 0
    for held in ipf_studies:
        keep = (sc != held).values
        X_l = X_st.loc[keep].copy()
        X_l = X_l.loc[:, X_l.std() > 0]
        ml = sm.OLS(y[keep], sm.add_constant(X_l)).fit()
        if ml.pvalues["is_ipf"] < 0.05 and np.sign(ml.params["is_ipf"]) == np.sign(m1.params["is_ipf"]):
            loso_pass += 1
    res = {
        "layer": layer_idx + 1, "ch": ch_idx,
        "univ_p": float(univ_p), "rho_seq": round(float(rho_seq), 4),
        "no_study_beta": round(float(m0.params["is_ipf"]), 4), "no_study_p": float(m0.pvalues["is_ipf"]), "no_study_r2": round(float(m0.rsquared), 4),
        "with_study_beta": round(float(m1.params["is_ipf"]), 4), "with_study_ci": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
        "with_study_p": float(m1.pvalues["is_ipf"]), "with_study_r2": round(float(m1.rsquared), 4),
        "loso_pass": f"{loso_pass}/{len(ipf_studies)}",
    }
    print(f"  L{layer_idx+1:02d} #{ch_idx:3d}: univ_p={univ_p:.3e} rho_seq={rho_seq:+.3f} | no_st beta={res['no_study_beta']:+.3f} (p={res['no_study_p']:.3e}, R2={res['no_study_r2']:.3f}) | +st beta={res['with_study_beta']:+.3f} (p={res['with_study_p']:.3e}, R2={res['with_study_r2']:.3f}) LOSO={res['loso_pass']}", flush=True)
    return res

deconf_out = {}
for tag, r in [("global_peak", peak_row), ("late_peak", late_peak), ("L12_top1", scan_rows[-1])]:
    key = f"L{r['layer']}_{r['top1_ch']}"
    if key not in deconf_out:
        deconf_out[key] = run_donor_ols(r["layer"] - 1, r["top1_ch"])
    # Also check min_cv channel in late_peak layer
    k2 = f"L{r['layer']}_mincv_{r['min_cv_ch']}"
    if tag == "late_peak" and k2 not in deconf_out:
        deconf_out[k2] = run_donor_ols(r["layer"] - 1, r["min_cv_ch"])

# ==============================================================================
# PART C: End-to-End Causal Gene Decoding in scGPT (via mvc_decoder)
# ==============================================================================
print("\n==================== [Part C] scGPT End-to-End Causal Gene Decoding ====================", flush=True)
# Evaluate on first 256 lung cells, mapping cell_emb -> all 10,000 most prevalent matched genes via mvc_decoder
top_gene_idx = np.argsort(-gene_prev)[:5000]  # top 5000 expressed genes in lung (covers all housekeeping + lineage genes)
eval_kv = torch.tensor(kv[top_gene_idx], dtype=torch.long, device=device)
eval_prev = gene_prev[top_gene_idx]
eval_syms = k_sym[top_gene_idx]
eval_is_ribo = np.array([s.startswith(("RPL", "RPS")) for s in eval_syms])

def scgpt_mvc_decode(layer_idx=None, ch_idx=None, n_batches=4):
    hk = None
    if layer_idx is not None:
        def pre_hk(_m, inp):
            x = inp[0].clone()
            x[:, 0, ch_idx] = 0.0
            return (x,)
        hk = model.transformer_encoder.layers[layer_idx].linear2.register_forward_pre_hook(pre_hk)
    preds = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            gene_embs = model.encoder(eval_kv)  # (G, D)
            for g, e in zip(gs[:n_batches], es[:n_batches]):
                g = g.to(device, non_blocking=True); e = e.to(device, non_blocking=True)
                mask = g.eq(pad_id)
                h = model._encode(g, e, src_key_padding_mask=mask)
                cell_emb = h[:, 0, :]  # (B, D)
                # MVC decoder: cell_emb (B, D) x gene_embs (G, D) -> (B, G)
                ge_exp = gene_embs.unsqueeze(0).expand(cell_emb.shape[0], -1, -1)
                mvc_out = model.mvc_decoder(cell_emb, ge_exp)["pred"].float()
                preds.append(mvc_out.cpu().numpy())
    if hk is not None: hk.remove()
    return np.concatenate(preds, 0).mean(0)  # (G,)

base_pred = scgpt_mvc_decode(None)
causal_out = {}
for label, l_idx, c_idx in [
    (f"L{late_peak['layer']}_#{late_peak['top1_ch']}", late_peak["layer"] - 1, late_peak["top1_ch"]),
    (f"L{peak_row['layer']}_#{peak_row['top1_ch']}", peak_row["layer"] - 1, peak_row["top1_ch"]),
]:
    if label in causal_out: continue
    cl_pred = scgpt_mvc_decode(l_idx, c_idx)
    delta = base_pred - cl_pred  # effect of turning channel ON
    rho_prev, p_prev = stats.spearmanr(delta, eval_prev)
    _, p_ribo = stats.mannwhitneyu(delta[eval_is_ribo], delta[~eval_is_ribo], alternative="two-sided")
    med_ribo = float(np.median(delta[eval_is_ribo])); med_rest = float(np.median(delta[~eval_is_ribo]))
    order = np.argsort(delta)
    sup = [(str(eval_syms[i]), round(float(delta[i]), 4), round(float(eval_prev[i]), 3)) for i in order[:10]]
    bst = [(str(eval_syms[i]), round(float(delta[i]), 4), round(float(eval_prev[i]), 3)) for i in order[-10:][::-1]]
    print(f"  [scGPT {label}] rho(lung_prev)={rho_prev:+.4f} (p={p_prev:.3e}) | RPL/RPS med={med_ribo:+.4f} vs rest={med_rest:+.4f} (MWU p={p_ribo:.3e})", flush=True)
    print(f"     Top suppressed: {sup[:6]}", flush=True)
    print(f"     Top boosted:    {bst[:6]}", flush=True)
    causal_out[label] = {
        "rho_lung_prev": round(float(rho_prev), 4), "p_lung_prev": float(p_prev),
        "ribo_med": round(med_ribo, 4), "rest_med": round(med_rest, 4), "ribo_mwu_p": float(p_ribo),
        "top10_suppressed": sup, "top10_boosted": bst,
    }

summary = {"scan_12layers": scan_rows, "deconfounding_52ipf": deconf_out, "causal_decoding": causal_out}
(OUT_DIR / "scgpt_hlca_deconf_clamp_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\n[scGPT HLCA DECONF + CLAMP COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
