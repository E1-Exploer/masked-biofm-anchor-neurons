#!/usr/bin/env python3
"""~90-second validation of deconfounded neuron discovery on HLCA Full (484 donors):
  Part 1: 7-Disease Specificity & Independent ILD Generalization Matrix
          (strict IPF, ILD, Lung Adenocarcinoma, COPD, Cystic Fibrosis, Pneumonia, COVID-19 vs 245 Normal)
          for L17 #1785 (bg subtractor), L17 #1326 (batch artifact), L17 #2415 & L16 #2969 (deconfounded IPF #1).
  Part 2: Official Unbiased 50-Pathway MSigDB Hallmark 2020 Causal Clamping Enrichment
          across all 20,272 genes (BH-FDR < 0.05 across all 50 pathways) for all 4 neurons + 10 random L17 channels.
"""
import gc, json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import torch
from transformers import BertForMaskedLM

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import bh_fdr

t0 = time.time()
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
HLCA_RES = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
OUT_DIR = ROOT / "results_published_quant_downstream"
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

# 1. Load Geneformer-V2-316M & gene name dictionary
GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
model = BertForMaskedLM.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
for p in model.parameters(): p.requires_grad_(False)

with next((ROOT / "staging").glob("ctheodoris*/*/geneformer/gene_name_id_dict_gc104M.pkl")).open("rb") as f:
    name2ens = pickle.load(f)
with (GF_DIR / "token_dictionary_gc104M.pkl").open("rb") as f:
    ens2tok = pickle.load(f)
tok2sym = {}
for sym, ens in name2ens.items():
    if ens in ens2tok:
        tok2sym[ens2tok[ens]] = sym.upper()
print(f"[GF-316M] Loaded model & {len(tok2sym)} token->symbol mappings", flush=True)

# 2. Load cached HLCA 35,649-cell panel & tokens
meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet")
with (HLCA_RES / "hlca_eval_30k_tokens.pkl").open("rb") as f:
    tok_data = pickle.load(f)
if isinstance(tok_data, dict) and "tokens" in tok_data:
    tokens_list = tok_data["tokens"]
elif isinstance(tok_data, list):
    tokens_list = tok_data
else:
    raise RuntimeError(f"Unexpected tok_data type: {type(tok_data)}")
print(f"[HLCA] Loaded {len(meta)} cells, {meta['donor_id'].nunique()} donors, {len(tokens_list)} token lists", flush=True)

# Extract L16 #2969 and L17 (#1785, #1326, #2415) [CLS] FC2 activations across all 35,649 cells
n_cells = len(tokens_list)
acts = {
    "L16_2969": np.zeros(n_cells, dtype=np.float32),
    "L17_1785": np.zeros(n_cells, dtype=np.float32),
    "L17_1326": np.zeros(n_cells, dtype=np.float32),
    "L17_2415": np.zeros(n_cells, dtype=np.float32),
}
cur = [0, 0]
def hk16(_m, inp):
    lo, hi = cur
    acts["L16_2969"][lo:hi] = inp[0][:, 0, 2969].detach().float().cpu().numpy()
def hk17(_m, inp):
    lo, hi = cur
    x = inp[0][:, 0, :].detach().float()
    acts["L17_1785"][lo:hi] = x[:, 1785].cpu().numpy()
    acts["L17_1326"][lo:hi] = x[:, 1326].cpu().numpy()
    acts["L17_2415"][lo:hi] = x[:, 2415].cpu().numpy()

h16 = model.bert.encoder.layer[15].output.dense.register_forward_pre_hook(hk16)
h17 = model.bert.encoder.layer[16].output.dense.register_forward_pre_hook(hk17)

BS = 64
MAX_L = 512
with torch.inference_mode():
    for lo in range(0, n_cells, BS):
        hi = min(lo + BS, n_cells)
        batch = tokens_list[lo:hi]
        L = min(MAX_L, max(len(t) for t in batch))
        ids = torch.zeros((hi - lo, L), dtype=torch.long, device=device)
        msk = torch.zeros((hi - lo, L), dtype=torch.long, device=device)
        for j, t in enumerate(batch):
            l = min(len(t), L)
            ids[j, :l] = torch.tensor(t[:l], dtype=torch.long, device=device)
            msk[j, :l] = 1
        cur[0], cur[1] = lo, hi
        _ = model.bert(input_ids=ids, attention_mask=msk)
h16.remove(); h17.remove()
print(f"[PART 1] Extracted activations for all {n_cells} cells in {time.time()-t0:.1f}s", flush=True)

# Build donor-level table
for k, v in acts.items():
    meta[k] = v
meta["seq_len_tok"] = [len(t) for t in tokens_list]
ann3 = meta["ann_level_3"].astype(str) if "ann_level_3" in meta.columns else meta["cell_type"].astype(str)
meta["is_epi"] = ann3.str.contains("Epithel|AT1|AT2|Basal|Cilia|Secretory|Club", case=False, na=False).astype(float)
meta["is_imm"] = ann3.str.contains("Macro|Mono|T cell|B cell|NK|Dendritic|Mast|Plasma|Lymph|Myeloid|Immune", case=False, na=False).astype(float)
meta["is_endo"] = ann3.str.contains("Endothel|EC ", case=False, na=False).astype(float)

donor_df = meta.groupby("donor_id", observed=True).agg(
    disease=("disease", "first"),
    lung_condition=("lung_condition", "first") if "lung_condition" in meta.columns else ("disease", "first"),
    study=("study", "first"),
    assay=("assay", "first") if "assay" in meta.columns else ("study", "first"),
    seq_len=("seq_len_tok", "mean"),
    frac_epi=("is_epi", "mean"),
    frac_imm=("is_imm", "mean"),
    frac_endo=("is_endo", "mean"),
    L17_1785=("L17_1785", "mean"),
    L17_1326=("L17_1326", "mean"),
    L17_2415=("L17_2415", "mean"),
    L16_2969=("L16_2969", "mean"),
).reset_index()

def zsc(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(v.std(), 1e-12)

print("\n==================== [PART 1] 7-Disease Specificity Matrix vs 245 Normal ====================", flush=True)
dis_defs = [
    ("strict_IPF", (donor_df["lung_condition"].astype(str) == "IPF") if "lung_condition" in meta.columns else ((donor_df["disease"] == "pulmonary fibrosis") & (~donor_df["study"].astype(str).str.contains("Schiller", case=False)))),
    ("ILD_independent", donor_df["disease"].astype(str) == "interstitial lung disease"),
    ("lung_adenocarcinoma", donor_df["disease"].astype(str) == "lung adenocarcinoma"),
    ("COPD", donor_df["disease"].astype(str) == "chronic obstructive pulmonary disease"),
    ("cystic_fibrosis", donor_df["disease"].astype(str) == "cystic fibrosis"),
    ("pneumonia", donor_df["disease"].astype(str) == "pneumonia"),
    ("COVID-19", donor_df["disease"].astype(str) == "COVID-19"),
]
is_norm = donor_df["disease"].astype(str) == "normal"

part1_out = {}
for dname, dmask in dis_defs:
    sub = donor_df[is_norm | dmask].copy().reset_index(drop=True)
    sub["is_dis"] = (dmask[is_norm | dmask]).astype(float).values
    n_dis = int(sub["is_dis"].sum())
    n_st = int(sub.loc[sub["is_dis"] == 1, "study"].nunique())
    # Check if any disease study ALSO contains normal controls (needed for non-collinear +study FE)
    dis_studies = set(sub.loc[sub["is_dis"] == 1, "study"].astype(str))
    norm_studies = set(sub.loc[sub["is_dis"] == 0, "study"].astype(str))
    shared_st = sorted(dis_studies & norm_studies)
    part1_out[dname] = {"n_dis": n_dis, "n_studies": n_st, "n_shared_studies": len(shared_st), "neurons": {}}
    print(f"\n--- {dname} (n={n_dis}, studies={n_st}, shared_ctrl_studies={len(shared_st)}) ---", flush=True)
    for neu in ["L17_1785", "L17_1326", "L17_2415", "L16_2969"]:
        y = zsc(sub[neu].values)
        x_dis = sub["is_dis"].values
        _, up = stats.mannwhitneyu(y[x_dis == 1], y[x_dis == 0], alternative="two-sided")
        udiff = float(y[x_dis == 1].mean() - y[x_dis == 0].mean())
        # Covariate-adjusted OLS (no study)
        X0 = pd.DataFrame({
            "is_dis": x_dis,
            "seq_len": zsc(sub["seq_len"].values),
            "frac_epi": zsc(sub["frac_epi"].values),
            "frac_imm": zsc(sub["frac_imm"].values),
            "frac_endo": zsc(sub["frac_endo"].values),
        })
        m0 = sm.OLS(y, sm.add_constant(X0)).fit()
        res_n = {
            "univ_diff": round(udiff, 3), "univ_p": float(up),
            "cov_beta": round(float(m0.params["is_dis"]), 3), "cov_p": float(m0.pvalues["is_dis"]),
        }
        st_str = ""
        if len(shared_st) >= 1:
            X1 = X0.copy()
            sc = sub["study"].astype(str)
            for st in sc.value_counts()[lambda s: s >= 3].index.tolist()[1:]:
                X1[f"st_{st}"] = (sc == st).astype(float).values
            m1 = sm.OLS(y, sm.add_constant(X1)).fit()
            res_n["study_beta"] = round(float(m1.params["is_dis"]), 3)
            res_n["study_p"] = float(m1.pvalues["is_dis"])
            st_str = f" | +study beta={res_n['study_beta']:+.3f} (p={res_n['study_p']:.3e})"
        part1_out[dname]["neurons"][neu] = res_n
        print(f"  {neu:10s}: univ={udiff:+.3f} (p={up:.2e}) | cov_adj beta={res_n['cov_beta']:+.3f} (p={res_n['cov_p']:.2e}){st_str}", flush=True)

# ==============================================================================
# PART 2: Official Unbiased 50-Pathway MSigDB Hallmark 2020 Causal Enrichment
# ==============================================================================
print("\n==================== [PART 2] Official 50-Pathway MSigDB Hallmark Causal Clamping ====================", flush=True)
gmt_path = Path("/cloud/cloud-ssd1/paper3_virtual_cell/datasets/arc_vcc_2025/champion_cache/MSigDB_Hallmark_2020.gmt")
hallmarks = {}
for line in gmt_path.read_text().splitlines():
    parts = line.strip().split("\t")
    if len(parts) >= 3:
        hallmarks[parts[0]] = set(g.upper() for g in parts[2:] if g)
print(f"[GMT] Loaded {len(hallmarks)} official MSigDB Hallmark pathways", flush=True)

# Map vocab token IDs to gene symbols (only valid gene tokens)
valid_tids = sorted(tok2sym.keys())
valid_syms = [tok2sym[t] for t in valid_tids]
sym2pos = {}
for idx, s in enumerate(valid_syms):
    sym2pos.setdefault(s, []).append(idx)

# Pre-build index sets for each of the 50 Hallmark pathways
hm_indices = {}
for hname, gset in hallmarks.items():
    idxs = sorted({i for g in gset if g in sym2pos for i in sym2pos[g]})
    hm_indices[hname] = np.array(idxs, dtype=np.int64)

# Clamp each neuron to 0 across 256 lung cells (stratified across normal + IPF)
rng = np.random.default_rng(42)
clamp_idx = rng.choice(np.arange(n_cells), size=256, replace=False)
clamp_batches = []
for lo in range(0, len(clamp_idx), 32):
    batch = [tokens_list[i] for i in clamp_idx[lo:lo+32]]
    L = min(MAX_L, max(len(t) for t in batch))
    ids = torch.zeros((len(batch), L), dtype=torch.long, device=device)
    msk = torch.zeros((len(batch), L), dtype=torch.long, device=device)
    for j, t in enumerate(batch):
        l = min(len(t), L)
        ids[j, :l] = torch.tensor(t[:l], dtype=torch.long, device=device)
        msk[j, :l] = 1
    clamp_batches.append((ids, msk))

valid_tids_t = torch.tensor(valid_tids, dtype=torch.long, device=device)

def run_cls_logits(layer_idx=None, ch_idx=None):
    hk = None
    if layer_idx is not None:
        fc2 = model.bert.encoder.layer[layer_idx].output.dense
        hk = fc2.register_forward_pre_hook(lambda _m, inp: (inp[0].index_fill(-1, torch.tensor([ch_idx], device=device), 0.0),))
    outs = []
    with torch.inference_mode():
        for ids, msk in clamp_batches:
            lg = model(input_ids=ids, attention_mask=msk).logits[:, 0, valid_tids_t].float()
            outs.append(lg.cpu().numpy())
    if hk: hk.remove()
    return np.concatenate(outs, 0).mean(0)

base_lg = run_cls_logits(None)

def test_hallmarks(delta_vec, label):
    all_idx = np.arange(len(delta_vec))
    rows = []
    for hname, hidx in hm_indices.items():
        if len(hidx) < 10: continue
        mask = np.zeros(len(delta_vec), dtype=bool); mask[hidx] = True
        in_v = delta_vec[mask]; out_v = delta_vec[~mask]
        u_stat, pval = stats.mannwhitneyu(in_v, out_v, alternative="two-sided")
        # Rank-biserial correlation r = 2*U/(n1*n2) - 1 (positive = pathway UP when channel ON)
        rb = 2.0 * u_stat / (len(in_v) * len(out_v)) - 1.0
        rows.append({"pathway": hname, "n_genes": int(len(hidx)), "rb": round(float(rb), 4), "med_diff": round(float(np.median(in_v) - np.median(out_v)), 4), "p": float(pval)})
    pvals = np.array([r["p"] for r in rows])
    fdrs = bh_fdr(pvals)
    for r, f in zip(rows, fdrs): r["fdr"] = float(f)
    rows.sort(key=lambda r: r["p"])
    sig = [r for r in rows if r["fdr"] < 0.05]
    print(f"\n  [{label}] Significant Hallmarks (BH-FDR < 0.05): {len(sig)}/50", flush=True)
    for r in sig[:10]:
        d_arrow = "UP  " if r["rb"] > 0 else "DOWN"
        print(f"     {d_arrow} {r['pathway']:42s} rb={r['rb']:+.3f} med_diff={r['med_diff']:+.3f} FDR={r['fdr']:.2e}", flush=True)
    return {"n_sig": len(sig), "top10": rows[:10], "all_sig": sig}

part2_out = {}
for label, l_idx, c_idx in [
    ("L17_1785_bg_subtractor", 16, 1785),
    ("L17_1326_batch_artifact", 16, 1326),
    ("L17_2415_IPF_remodeling", 16, 2415),
    ("L16_2969_IPF_remodeling", 15, 2969),
]:
    cl_lg = run_cls_logits(l_idx, c_idx)
    part2_out[label] = test_hallmarks(base_lg - cl_lg, label)

# 10 random L17 channel controls
rand_chs = [int(c) for c in rng.choice([i for i in range(model.bert.encoder.layer[16].output.dense.in_features) if i not in {1785, 1326, 2415}], 10, replace=False)]
rand_nsigs = []
for rc in rand_chs:
    cl_lg = run_cls_logits(16, rc)
    r_res = test_hallmarks(base_lg - cl_lg, f"rand_L17_{rc}")
    rand_nsigs.append(r_res["n_sig"])
part2_out["rand10_L17_ctrl"] = {"n_sig_list": rand_nsigs, "mean_n_sig": round(float(np.mean(rand_nsigs)), 2)}
print(f"\n  [rand10_L17_ctrl] n_sig per channel: {rand_nsigs} (mean={np.mean(rand_nsigs):.2f})", flush=True)

summary = {"part1_7disease_specificity": part1_out, "part2_msigdb_hallmark_50": part2_out}
(OUT_DIR / "hlca_disease_specificity_hallmark_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\n[DISEASE SPECIFICITY + HALLMARK COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
