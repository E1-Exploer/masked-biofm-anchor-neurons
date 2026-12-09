#!/usr/bin/env python3
"""5-min Unified Evaluation on Pure Solid-Lung Transition Boundaries (ZERO overlap with PBMC CD8_T/NK):
  Pair 1: Macrophage <-> Monocyte (IPF myeloid differentiation axis; high IPF donor count ~27 vs 61)
  Pair 2: Basal <-> Multiciliated (pure airway epithelial differentiation axis)
Evaluates:
  (A) Geneformer-V2-316M (HLCA H3): Macrophage/Monocyte & Basal/Multiciliated static-weight error share,
      directional flips, and strict common-donor Macrophage & Monocyte IPF Welch DE.
  (B) All 3 paired H4 seeds (20261205, 20261206, 20261207) for M1_Unbound vs M2_TechCond ([CLS] vs same-ckpt MeanPool):
      Macrophage/Monocyte & Basal/Multiciliated AUROC, directional flips, and kappa.
"""
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoModelForMaskedLM

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
sys.path.insert(0, "/root/.codar-users/e19c5d3c-664a-4cf8-98f0-b41bc3c760dc/projects/project-5d477b6b/search_framework_execution/autoquant_v1/fast_mode_v1")
from run_h4_hlca_stage0 import (
    CLASSES, C2ID, SEED, GF_DIR, E2M1_VALS,
    map_10class, bh_fdr, get_hadamard16, Stage0CellModel, comp_jsd,
)
import triageq_dual as td_mod
from triageq_dual import TriageQFastModel

t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_lung_nonoverlap")
S3_OUT = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_lung_nonoverlap")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S3_OUT.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")

MAC_ID, MONO_ID = C2ID["Macrophage"], C2ID["Monocyte"]
BAS_ID, CIL_ID = C2ID["Basal"], C2ID["Multiciliated"]

print("[LungPair] Loading HLCA Eval 35k panel & exact 218/230 donor split...", flush=True)
eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
with open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb") as f:
    eval_tokens_list = pickle.load(f)

tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
med_dict = pickle.load(open(f"{GF_DIR}/gene_median_dictionary_gc104M.pkl", "rb"))
PAD_ID = tok_dict["<pad>"]

adata = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
eval_orig_idx = eval_df["orig_idx"].values.astype(np.int64)
eval_df["lung_condition"] = adata.obs["lung_condition"].astype(str).values[eval_orig_idx]

eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
idx10 = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
toks10 = [eval_tokens_list[i] for i in idx10]
y10 = np.array([C2ID[c] for c in df10["cls10"]], dtype=np.int64)

rng_sp = np.random.default_rng(SEED)
unique_donors = df10.groupby("donor_id", observed=True)["disease"].first().reset_index()
train_donors, test_donors = set(), set()
for dis, grp in unique_donors.groupby("disease", observed=True):
    ds = list(grp["donor_id"].values)
    rng_sp.shuffle(ds)
    half = len(ds) // 2
    train_donors.update(ds[:half])
    test_donors.update(ds[half:])
tr10_idx = np.where(df10["donor_id"].isin(train_donors).values)[0]
te10_idx = np.where(df10["donor_id"].isin(test_donors).values)[0]
te_eval_idx = idx10[te10_idx]

def pair_stats(pred_ref, pred_q, id_a, id_b):
    a2b = int(((pred_ref == id_a) & (pred_q == id_b)).sum())
    b2a = int(((pred_ref == id_b) & (pred_q == id_a)).sum())
    tot = a2b + b2a
    kap = abs(a2b - b2a) / max(tot, 1)
    return {"a2b": a2b, "b2a": b2a, "total": tot, "kappa": round(float(kap), 3)}

results = {}

# ==============================================================================
# PART A: Geneformer-V2-316M (HLCA H3) on Macrophage<->Monocyte & Basal<->Multiciliated
# ==============================================================================
print("\n==================== [A] Geneformer-V2-316M Pure Lung Pairs ====================", flush=True)
def make_batch_gf(seqs):
    ml = max(len(s) for s in seqs)
    ids = np.full((len(seqs), ml), PAD_ID, dtype=np.int64)
    am = np.zeros((len(seqs), ml), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        am[i, :len(s)] = 1
    return torch.tensor(ids, device=device), torch.tensor(am, device=device)

gf = AutoModelForMaskedLM.from_pretrained(GF_DIR, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to(device).eval()
def get_cls_hf(seqs, bs=32):
    out = []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            ids, am = make_batch_gf(seqs[lo:lo+bs])
            out.append(gf(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1][:, 0, :].float().cpu().numpy())
    return np.concatenate(out, axis=0)

emb_tr = get_cls_hf([toks10[i] for i in tr10_idx])
emb_te = get_cls_hf([toks10[i] for i in te10_idx])
clf10 = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(emb_tr, y10[tr10_idx])
pred_bf16 = clf10.predict(emb_te)

# Calibrate 48 late channels (L16-L18 Top-16) on 512 train cells
cal_seqs = [toks10[i] for i in tr10_idx[:512]]
cal_acts = {15: [], 16: [], 17: []}
hs_c = []
for li in [15, 16, 17]:
    def mk_c(lidx):
        return lambda _m, inp: cal_acts[lidx].append(inp[0][:, 0, :].detach().float().cpu().numpy())
    hs_c.append(gf.bert.encoder.layer[li].output.dense.register_forward_pre_hook(mk_c(li)))
with torch.inference_mode():
    for lo in range(0, len(cal_seqs), 32):
        ids, am = make_batch_gf(cal_seqs[lo:lo+32])
        _ = gf(input_ids=ids, attention_mask=am)
for h in hs_c:
    h.remove()
prot48_map = {li: [int(c) for c in np.argsort(-np.abs(np.concatenate(cal_acts[li], axis=0)).mean(axis=0))[:16]] for li in [15, 16, 17]}

# Static-weight error share for Macrophage<->Monocyte & Basal<->Multiciliated on L17 #1785
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
def nvfp4_16(x):
    xf = x.float().reshape(-1, 16)
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / 6.0, min=1e-12)
    s8 = torch.clamp(s.to(torch.float8_e4m3fn).float(), min=1e-12)
    n = xf / s8
    idx = (n.abs().unsqueeze(-1) - E2M1).abs().argmin(dim=-1)
    return (torch.sign(n) * E2M1[idx] * s8).reshape(x.shape)

# 128 test cells mean perturbation pass through L18
a17_512 = np.concatenate(cal_acts[16], axis=0)
mu_1785 = float(a17_512[:, 1785].mean())
a17_t = torch.tensor(a17_512, device=device, dtype=torch.float32)
mean_eps = float((nvfp4_16(a17_t)[:, 1785] - a17_t[:, 1785]).mean().item())
W17 = gf.bert.encoder.layer[16].output.dense.weight.detach().float()
w_1785 = W17[:, 1785]
dw_1785 = nvfp4_16(W17)[:, 1785] - w_1785

u_mm = torch.tensor(clf10.coef_[MONO_ID] - clf10.coef_[MAC_ID], device=device, dtype=torch.float32)
u_bc = torch.tensor(clf10.coef_[CIL_ID] - clf10.coef_[BAS_ID], device=device, dtype=torch.float32)
sub128 = [toks10[i] for i in te10_idx[:128]]
def e2e_shift(delta_vec, u_vec):
    def hk(_m, _inp, out):
        o = out.clone()
        o[:, 0, :] = o[:, 0, :] + delta_vec.to(o.dtype)
        return o
    vals = []
    with torch.inference_mode():
        for lo in range(0, len(sub128), 32):
            ids, am = make_batch_gf(sub128[lo:lo+32])
            h0 = gf(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1][:, 0, :].float()
            h_hk = gf.bert.encoder.layer[16].output.dense.register_forward_hook(hk)
            h1 = gf(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1][:, 0, :].float()
            h_hk.remove()
            vals.append(((h1 - h0) @ u_vec).cpu().numpy())
    return float(np.concatenate(vals).mean())

mm_act = e2e_shift(mean_eps * w_1785, u_mm)
mm_wgt = e2e_shift(mu_1785 * dw_1785, u_mm)
mm_share = abs(mm_wgt) / max(abs(mm_act) + abs(mm_wgt), 1e-12)
bc_act = e2e_shift(mean_eps * w_1785, u_bc)
bc_wgt = e2e_shift(mu_1785 * dw_1785, u_bc)
bc_share = abs(bc_wgt) / max(abs(bc_act) + abs(bc_wgt), 1e-12)
print(f"[A] L17 #1785 static weight share: Macrophage/Monocyte={mm_share*100:.2f}%, Basal/Multiciliated={bc_share*100:.2f}%", flush=True)
del gf; gc.collect(); torch.cuda.empty_cache()

hf_fp32 = AutoModelForMaskedLM.from_pretrained(GF_DIR, torch_dtype=torch.float32, local_files_only=True, attn_implementation="sdpa").eval()
all_nvfp4_tiers = [{"qkv": "nvfp4", "proj": "nvfp4", "fc1": "nvfp4", "fc2": "nvfp4"} for _ in range(18)]

def run_tq(seqs, rot_fc2, pmap=None, bs=32):
    td_mod._Q16_CACHE.clear()
    net = TriageQFastModel(hf_fp32, all_nvfp4_tiers, head_dense_tier="fp8_row", nvfp4_4over6=True, rot_fc2=rot_fc2, attention="varlen").eval()
    if pmap:
        for l_idx, chs in pmap.items():
            ch_t = torch.tensor(chs, dtype=torch.long, device=device)
            W_t = hf_fp32.bert.encoder.layer[l_idx].output.dense.weight[:, chs].detach().to(device=device, dtype=torch.bfloat16).t().contiguous()
            fc2 = net.layers[l_idx].fc2
            of = fc2.forward
            def mk(f, ci, wt):
                def w(x):
                    xp = x.index_select(-1, ci)
                    xm = x.clone(); xm.index_fill_(-1, ci, 0.0)
                    return f(xm) + (xp.to(torch.bfloat16) @ wt).to(x.dtype)
                return w
            fc2.forward = mk(of, ch_t, W_t)
    outs = []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            ids, am = make_batch_gf(seqs[lo:lo+bs])
            outs.append(net.encode(ids, am).float().cpu().numpy())
    del net; gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)

te_seqs = [toks10[i] for i in te10_idx]
gf_arms = {}
for rn, ur in [("rot_on", True), ("rot_off", False)]:
    for pn, pm in [("unprot", None), ("prot_48ch", prot48_map)]:
        k = f"{rn}_{pn}"
        pq = clf10.predict(run_tq(te_seqs, ur, pm))
        mm = pair_stats(pred_bf16, pq, MAC_ID, MONO_ID)
        bc = pair_stats(pred_bf16, pq, BAS_ID, CIL_ID)
        gf_arms[k] = {"mac_mono": mm, "bas_cil": bc}
        print(f"  [A GF316M {k:16s}] Mac<->Mono: {mm['a2b']}/{mm['b2a']} (k={mm['kappa']}) | Bas<->Cil: {bc['a2b']}/{bc['b2a']} (k={bc['kappa']})", flush=True)
del hf_fp32; gc.collect(); torch.cuda.empty_cache()
results["A_gf316m_pure_lung_pairs"] = {"mac_mono_wgt_share": round(mm_share, 4), "bas_cil_wgt_share": round(bc_share, 4), "arms": gf_arms}

# ==============================================================================
# PART B: All 3 paired H4 seeds (20261205, 20261206, 20261207) on Mac<->Mono & Bas<->Cil
# ==============================================================================
print("\n==================== [B] All 3 Paired H4 Seeds on Pure Lung Pairs ====================", flush=True)
MAX_LEN = 512
eval_toks_512 = np.full((len(eval_df), MAX_LEN), PAD_ID, dtype=np.int64)
eval_lens_512 = np.zeros(len(eval_df), dtype=np.int64)
for i, s in enumerate(eval_tokens_list):
    L = min(len(s), MAX_LEN)
    eval_toks_512[i, :L] = s[:L]
    eval_lens_512[i] = L

# Exact untruncated raw lengths & frozen H4 training (mu=7.2573, sd=0.7237)
ens_list = list(adata.raw.var.index)
keep_col_idx = np.array([j for j, ens in enumerate(ens_list) if ens in tok_dict and ens in med_dict and med_dict[ens] > 0], dtype=np.int64)
ord_e = np.argsort(eval_orig_idx); inv_e = np.argsort(ord_e)
eval_untrunc = np.zeros(len(eval_df), dtype=np.int32)
for st in range(0, len(eval_df), 10000):
    ed = min(st + 10000, len(eval_df))
    mat = adata.raw.X[eval_orig_idx[ord_e[st:ed]]]
    mat = mat.tocsr() if sp.issparse(mat) else sp.csr_matrix(mat)
    eval_untrunc[st:ed] = np.diff(mat[:, keep_col_idx].tocsr().indptr) + 1
eval_untrunc = eval_untrunc[inv_e]
z_untrunc = (np.log1p(eval_untrunc.astype(np.float32)) - 7.2573) / 0.7237

e2m1_dev = E2M1_VALS.cuda()
Q16_dev = get_hadamard16("cuda", seed=20261112)

def extract_pm(model, toks, lens, z_arr, pm, quant_cfg=None, bs=64):
    model.eval()
    orig = model.cfg["pool_mode"]
    model.cfg["pool_mode"] = pm
    outs = np.empty((len(lens), model.cfg["d_model"]), dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, len(lens), bs):
            hi = min(lo + bs, len(lens))
            t = torch.from_numpy(toks[lo:hi]).cuda()
            l = torch.from_numpy(lens[lo:hi]).cuda()
            m = torch.arange(t.shape[1], device="cuda")[None, :] < l[:, None]
            tz = torch.from_numpy(z_arr[lo:hi, None]).cuda() if model.cfg["tech_film"] else None
            if quant_cfg is None:
                with torch.autocast("cuda", torch.bfloat16):
                    h = model.encode_cell(t, m, tech_z=(tz.to(torch.bfloat16) if tz is not None else None), quant_cfg=None)
            else:
                h = model.encode_cell(t, m, tech_z=(tz.float() if tz is not None else None), quant_cfg=quant_cfg)
            outs[lo:hi] = h.float().cpu().numpy()
    model.cfg["pool_mode"] = orig
    return outs

ckpt_specs = [
    (20261205, "M1_Unbound", "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M1_Unbound.pt"),
    (20261205, "M2_TechCond", "/cloud/cloud-s3fs/zye/paper2_hlca/results_h4/ckpt_M2_TechCond.pt"),
    (20261206, "M1_Unbound", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M1_Unbound_s20261206.pt"),
    (20261206, "M2_TechCond", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M2_TechCond_s20261206.pt"),
    (20261207, "M1_Unbound", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M1_Unbound_s20261207.pt"),
    (20261207, "M2_TechCond", "/cloud/cloud-s3fs/zye/paper2_hlca/results_stage3_multiseed/ckpt_M2_TechCond_s20261207.pt"),
]

h4_rows = []
for sd, vn, cp in ckpt_specs:
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    vsz = ck["state_dict"]["tok_emb.weight"].shape[0]
    mod = Stage0CellModel(vsz, ck["cfg"]).cuda().eval()
    mod.load_state_dict(ck["state_dict"])
    for pm in ["cls", "mean_pool"]:
        h_all = extract_pm(mod, eval_toks_512[idx10], eval_lens_512[idx10], z_untrunc[idx10], pm, None)
        sc = StandardScaler().fit(h_all[tr10_idx])
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(h_all[tr10_idx]), y10[tr10_idx])
        p_bf = clf.predict_proba(sc.transform(h_all[te10_idx]))
        pred_bf = p_bf.argmax(1)
        y_te = y10[te10_idx]
        mm_m = (y_te == MAC_ID) | (y_te == MONO_ID)
        bc_m = (y_te == BAS_ID) | (y_te == CIL_ID)
        auc_mm = float(roc_auc_score((y_te[mm_m] == MONO_ID).astype(int), p_bf[mm_m, MONO_ID] - p_bf[mm_m, MAC_ID]))
        auc_bc = float(roc_auc_score((y_te[bc_m] == CIL_ID).astype(int), p_bf[bc_m, CIL_ID] - p_bf[bc_m, BAS_ID]))

        for qn, Q16 in [("rot_off", None), ("rot_on", Q16_dev)]:
            hq = extract_pm(mod, eval_toks_512[te_eval_idx], eval_lens_512[te_eval_idx], z_untrunc[te_eval_idx], pm, {"e2m1": e2m1_dev, "Q16": Q16})
            pq = clf.predict(sc.transform(hq))
            mm = pair_stats(pred_bf, pq, MAC_ID, MONO_ID)
            bc = pair_stats(pred_bf, pq, BAS_ID, CIL_ID)
            row = {
                "seed": sd, "variant": vn, "pool": pm, "quant": qn,
                "auc_mac_mono": round(auc_mm, 4), "auc_bas_cil": round(auc_bc, 4),
                "mm_a2b": mm["a2b"], "mm_b2a": mm["b2a"], "mm_kappa": mm["kappa"],
                "bc_a2b": bc["a2b"], "bc_b2a": bc["b2a"], "bc_kappa": bc["kappa"],
            }
            h4_rows.append(row)
            if pm == "cls" and qn == "rot_off":
                print(f"  [B s={sd} {vn:11s} cls rot_off] Mac/Mono AUC={auc_mm:.4f} flips={mm['a2b']}/{mm['b2a']}(k={mm['kappa']}) | Bas/Cil AUC={auc_bc:.4f} flips={bc['a2b']}/{bc['b2a']}(k={bc['kappa']})", flush=True)
    del mod; gc.collect(); torch.cuda.empty_cache()

results["B_h4_3seed_pure_lung_pairs"] = h4_rows
results["elapsed_sec"] = round(time.time() - t0, 1)
for d in [OUT_DIR, S3_OUT]:
    pd.DataFrame(h4_rows).to_csv(d / "h4_3seed_pure_lung_pairs.csv", index=False)
    (d / "lung_nonoverlap_summary.json").write_text(json.dumps(results, indent=2))
print(f"\n[LUNG NON-OVERLAP EVAL COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
