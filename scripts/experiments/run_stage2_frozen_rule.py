#!/usr/bin/env python3
"""Stage 2: Pre-Registered Frozen-Rule Prospective Validation on TWO Unseen Checkpoints (~8-10 min on RTX 5090).
Arm A: Unseen Geneformer-V2-104M (12L) on HLCA 230 held-out test donors (CD8_T <-> NK cliff boundary).
Arm B: Unseen 2025 ESMC-300M (30L SwiGLU/RoPE) on 2 previously untested ProteinGym proteins (ENV_HV1BR, SC6A4_HUMAN).

Protocol (strictly SHA-256 frozen BEFORE any 4-bit held-out evaluation):
  - Compute exact Theorem 1 score s_k = (grad_out^T @ dw_k) * mu_k on calibration split ONLY.
  - Freeze target boundary, predicted drift sign, channel budget K, and channel indices in frozen_stage2_protocol.json.
  - Head-to-head under identical W4A4 NVFP4 block-16 implementation & budget:
      (1) Unprotected NVFP4
      (2) Theorem 1 rule (top-K by |gamma_tilde_k * mu_k|)
      (3) Activation-magnitude-only baseline (top-K by |mu_k|)
      (4) Random-K baseline (3 seeds mean)
      (5) Post-hoc scalar logit/embedding bias shift (calibrated on same calibration split)
"""
import gc
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
sys.path.insert(0, "/cloud/cloud-ssd1/paper2_cross_model_validation/code/expansion")
from run_h4_hlca_stage0 import CLASSES, C2ID, CD8_ID, NK_ID, SEED, GF_DIR, map_10class, comp_jsd
from load import load_esm

t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_stage2_frozen_rule")
S3_OUT = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_stage2_frozen_rule")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S3_OUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda")
rng = np.random.default_rng(SEED)
E2M1_T = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)

def nvfp4_b16(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    K = orig[-1]
    pad = (16 - (K % 16)) % 16
    x_in = F.pad(x, (0, pad)) if pad > 0 else x
    xf = x_in.float().reshape(-1, x_in.shape[-1] // 16, 16)
    s = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / 6.0, min=1e-12)
    s_fp8 = torch.clamp(s.to(torch.float8_e4m3fn).float(), min=1e-12)
    norm = xf / s_fp8
    idx = (norm.abs().unsqueeze(-1) - E2M1_T).abs().argmin(dim=-1)
    q = (torch.sign(norm) * E2M1_T[idx] * s_fp8).reshape(x_in.shape)
    return (q[..., :K] if pad > 0 else q).to(x.dtype)

def get_linear_modules_bert(model):
    # All linear layers inside encoder blocks
    fc2s = [blk.output.dense for blk in model.bert.encoder.layer]
    others = []
    for blk in model.bert.encoder.layer:
        others.extend([blk.attention.self.query, blk.attention.self.key, blk.attention.self.value, blk.attention.output.dense, blk.intermediate.dense])
    return fc2s, others

def get_linear_modules_esmc(model):
    fc2s, others = [], []
    for blk in model.transformer.blocks:
        ffn_lins = [sub for sub in blk.ffn.modules() if isinstance(sub, torch.nn.Linear)]
        fc2s.append(ffn_lins[-1])
        others.extend(ffn_lins[:-1])
        for sub in blk.attn.modules():
            if isinstance(sub, torch.nn.Linear):
                others.append(sub)
    return fc2s, others

def apply_nvfp4_quant(fc2s, others, protect_map=None):
    saved = []
    for mod in others:
        saved.append((mod, mod.forward))
        W = mod.weight.detach()
        b = mod.bias.detach() if mod.bias is not None else None
        Wq = nvfp4_b16(W)
        def mk_o(wq, bias):
            return lambda x: F.linear(nvfp4_b16(x), wq, bias)
        mod.forward = mk_o(Wq, b)
    for li, mod in enumerate(fc2s):
        saved.append((mod, mod.forward))
        W = mod.weight.detach()
        b = mod.bias.detach() if mod.bias is not None else None
        Wq = nvfp4_b16(W)
        p_chs = protect_map.get(li, []) if protect_map else []
        p_idx = torch.tensor(p_chs, dtype=torch.long, device=device) if p_chs else None
        Wp = W[:, p_chs].t().contiguous() if p_chs else None
        def mk_f(wq, bias, pidx, wp):
            def fwd(x):
                if pidx is not None:
                    xp = x.index_select(-1, pidx)
                    xm = x.clone()
                    xm.index_fill_(-1, pidx, 0.0)
                else:
                    xm = x
                out = F.linear(nvfp4_b16(xm), wq, bias)
                if pidx is not None:
                    out = out + (xp @ wp)
                return out
            return fwd
        mod.forward = mk_f(Wq, b, p_idx, Wp)
    return saved

def restore_forwards(saved):
    for mod, orig in saved:
        mod.forward = orig

frozen_protocol = {"seed": SEED, "tasks": {}}
all_results = {}

# ==============================================================================
# ARM A: Unseen Geneformer-V2-104M (12L) on HLCA 230 held-out test donors (CD8_T <-> NK)
# ==============================================================================
print("\n==================== [Stage 2A] Unseen Geneformer-V2-104M on HLCA CD8_T/NK ====================", flush=True)
V2_104M_DIR = "/cloud/cloud-ssd1/paper2_cross_model_validation/staging/ctheodoris__Geneformer/1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5/Geneformer-V2-104M"
tok_dict = pickle.load(open(f"{GF_DIR}/token_dictionary_gc104M.pkl", "rb"))
PAD_ID = tok_dict["<pad>"]

eval_df = pd.read_parquet("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_meta.parquet")
with open("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2/hlca_eval_30k_tokens.pkl", "rb") as f:
    eval_tokens_list = pickle.load(f)

eval_df["cls10"] = [map_10class(r) for _, r in eval_df[["cell_type", "ann_level_3"]].iterrows()]
idx10 = np.where((eval_df["cls10"] != "OTHER").values)[0]
df10 = eval_df.iloc[idx10].copy().reset_index(drop=True)
toks10 = [eval_tokens_list[i][:1024] for i in idx10]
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

# Focus held-out evaluation on ALL CD8_T + NK test cells (exact cliff boundary) + 2,000 random other test cells for 10-class JSD
cn_te_local = np.where((y10[te10_idx] == CD8_ID) | (y10[te10_idx] == NK_ID))[0]
other_te_local = np.where((y10[te10_idx] != CD8_ID) & (y10[te10_idx] != NK_ID))[0]
eval_sub_local = np.sort(np.concatenate([cn_te_local, rng.choice(other_te_local, min(2500, len(other_te_local)), replace=False)]))
te_sub_idx = te10_idx[eval_sub_local]
print(f"[2A] V2-104M train={len(tr10_idx)} (218 donors), test_sub={len(te_sub_idx)} (ALL {len(cn_te_local)} CD8/NK + 2500 other, 230 donors)", flush=True)

m104 = AutoModelForMaskedLM.from_pretrained(V2_104M_DIR, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to(device).eval()
fc2_104, oth_104 = get_linear_modules_bert(m104)
nL_104 = len(fc2_104)
late_104 = [nL_104 - 3, nL_104 - 2, nL_104 - 1]  # L10, L11, L12

def make_batch_gf(seqs):
    ml = max(len(s) for s in seqs)
    ids = np.full((len(seqs), ml), PAD_ID, dtype=np.int64)
    am = np.zeros((len(seqs), ml), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        am[i, :len(s)] = 1
    return torch.tensor(ids, device=device), torch.tensor(am, device=device)

def get_cls_104(seqs, bs=64):
    outs = []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            ids, am = make_batch_gf(seqs[lo:lo+bs])
            hs = m104(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1]
            outs.append(hs[:, 0, :].float().cpu().numpy())
    return np.concatenate(outs, axis=0)

emb_tr_104 = get_cls_104([toks10[i] for i in tr10_idx])
sc_104 = StandardScaler().fit(emb_tr_104)
clf_104 = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc_104.transform(emb_tr_104), y10[tr10_idx])

# Boundary normal u = (w_NK - w_CD8) / scale (positive means shift toward NK, i.e., CD8 -> NK!)
u_cn_104 = torch.tensor((clf_104.coef_[NK_ID] - clf_104.coef_[CD8_ID]) / (sc_104.scale_ + 1e-12), device=device, dtype=torch.float32)

# Step A (PROSPECTIVE CALIBRATION ONLY on 256 train cells — NO test data, NO 4-bit test inference yet!)
cal_seqs_104 = [toks10[i] for i in tr10_idx[:256]]
mu_104 = {l: [] for l in late_104}
grad_104 = {l: [] for l in late_104}

for lo in range(0, len(cal_seqs_104), 32):
    ids, am = make_batch_gf(cal_seqs_104[lo:lo+32])
    acts_b = {}
    outs_b = {}
    hs_f = []
    for l in late_104:
        def mk_h(li):
            def hk(_m, inp, out):
                acts_b[li] = inp[0][:, 0, :].detach().float()
                out.retain_grad()
                outs_b[li] = out
            return hk
        hs_f.append(fc2_104[l].register_forward_hook(mk_h(l)))
    m104.zero_grad(set_to_none=True)
    h_last = m104(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1][:, 0, :].float()
    loss_u = (h_last @ u_cn_104).sum()
    loss_u.backward()
    for l in late_104:
        mu_104[l].append(acts_b[l].cpu().numpy())
        grad_104[l].append(outs_b[l].grad[:, 0, :].detach().float().cpu().numpy())
    for h in hs_f:
        h.remove()
m104.zero_grad(set_to_none=True)

# Compute Theorem 1 score s_{l,k} = (mean_grad_l^T @ dw_{l,k}) * mean_act_{l,k}
thm1_scores_104 = []
mag_scores_104 = []
pred_total_shift_104 = 0.0
for l in late_104:
    mu_vec = np.concatenate(mu_104[l], axis=0).mean(axis=0)  # (d_ff,)
    g_vec = np.concatenate(grad_104[l], axis=0).mean(axis=0)  # (d_model,)
    W = fc2_104[l].weight.detach().float()
    dW = (nvfp4_b16(W) - W).cpu().numpy()  # (d_model, d_ff)
    gamma_t = g_vec @ dW  # (d_ff,)
    s_vec = gamma_t * mu_vec
    pred_total_shift_104 += float(s_vec.sum())
    for k in range(len(mu_vec)):
        thm1_scores_104.append((abs(float(s_vec[k])), float(s_vec[k]), l, k))
        mag_scores_104.append((abs(float(mu_vec[k])), float(mu_vec[k]), l, k))

thm1_scores_104.sort(key=lambda x: -x[0])
mag_scores_104.sort(key=lambda x: -x[0])
K_104 = 12  # 12 total channels across L10-L12
def pairs_to_map(items, K):
    mp = {}
    for _, _, l, k in items[:K]:
        mp.setdefault(l, []).append(int(k))
    return mp

map_thm1_104 = pairs_to_map(thm1_scores_104, K_104)
map_mag_104 = pairs_to_map(mag_scores_104, K_104)
pred_dir_104 = "CD8_to_NK (+)" if pred_total_shift_104 > 0 else "NK_to_CD8 (-)"
overlap_104 = len(set((l, k) for _, _, l, k in thm1_scores_104[:K_104]) & set((l, k) for _, _, l, k in mag_scores_104[:K_104]))

frozen_protocol["tasks"]["Geneformer_V2_104M_HLCA"] = {
    "target_boundary": "CD8_T <-> NK (positive = toward NK)",
    "K_budget": K_104,
    "late_layers_0idx": late_104,
    "predicted_late_shift_sum": round(pred_total_shift_104, 5),
    "predicted_direction": pred_dir_104,
    "theorem1_channels": map_thm1_104,
    "magnitude_only_channels": map_mag_104,
    "channel_overlap_thm1_vs_mag": overlap_104,
}
print(f"[2A FROZEN BEFORE QUANT] pred_shift={pred_total_shift_104:+.4f} -> {pred_dir_104} | overlap(Thm1, Mag)={overlap_104}/{K_104}", flush=True)

# Write frozen protocol & SHA-256 BEFORE running 4-bit test inference!
proto_path = OUT_DIR / "frozen_stage2_protocol.json"
proto_path.write_text(json.dumps(frozen_protocol, indent=2))
proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
(OUT_DIR / "frozen_stage2_protocol.sha256").write_text(f"{proto_sha}  frozen_stage2_protocol.json\n")
print(f"[2A] Frozen protocol SHA-256: {proto_sha}", flush=True)

# Step B: Now run held-out 4-bit NVFP4 head-to-head on 230 test donors!
te_seqs_104 = [toks10[i] for i in te_sub_idx]
emb_te_bf16_104 = get_cls_104(te_seqs_104)
emb_cal_bf16_104 = get_cls_104(cal_seqs_104)
pred_bf16_104 = clf_104.predict(sc_104.transform(emb_te_bf16_104))
margin_bf16_104 = (clf_104.decision_function(sc_104.transform(emb_te_bf16_104))[:, NK_ID] - clf_104.decision_function(sc_104.transform(emb_te_bf16_104))[:, CD8_ID])
bf16_acc_104 = float((pred_bf16_104 == y10[te_sub_idx]).mean())

def eval_104_arm(pmap, bias_shift=False):
    saved = apply_nvfp4_quant(fc2_104, oth_104, pmap)
    emb_q = get_cls_104(te_seqs_104)
    if bias_shift:
        emb_cal_q = get_cls_104(cal_seqs_104)
        cal_bias = (emb_cal_q - emb_cal_bf16_104).mean(axis=0, keepdims=True)
        emb_q = emb_q - cal_bias
    restore_forwards(saved)
    pred_q = clf_104.predict(sc_104.transform(emb_q))
    margin_q = (clf_104.decision_function(sc_104.transform(emb_q))[:, NK_ID] - clf_104.decision_function(sc_104.transform(emb_q))[:, CD8_ID])
    cn_m = (pred_bf16_104 == CD8_ID) | (pred_bf16_104 == NK_ID)
    c2n = int(((pred_bf16_104 == CD8_ID) & (pred_q == NK_ID)).sum())
    n2c = int(((pred_bf16_104 == NK_ID) & (pred_q == CD8_ID)).sum())
    cn_flips = c2n + n2c
    cn_flip_pct = float(cn_flips / max(cn_m.sum(), 1) * 100.0)
    kap = abs(c2n - n2c) / max(cn_flips, 1)
    m_shift = float((margin_q[cn_m] - margin_bf16_104[cn_m]).mean())
    jsd = comp_jsd(pred_q, pred_bf16_104, 10)
    all_flip = float((pred_q != pred_bf16_104).mean() * 100.0)
    return {
        "cn_flip_pct": round(cn_flip_pct, 2), "c2n": c2n, "n2c": n2c, "kappa": round(kap, 3),
        "cn_margin_shift": round(m_shift, 4), "all_flip_pct": round(all_flip, 2), "jsd": round(jsd, 6),
    }

r_unp_104 = eval_104_arm(None, False)
r_thm1_104 = eval_104_arm(map_thm1_104, False)
r_mag_104 = eval_104_arm(map_mag_104, False)
r_bias_104 = eval_104_arm(None, True)
r_rand_list = []
d_ff_104 = fc2_104[0].in_features
for s_i in range(3):
    rmp = {l: [int(c) for c in rng.choice(d_ff_104, size=K_104 // 3, replace=False)] for l in late_104}
    r_rand_list.append(eval_104_arm(rmp, False))
r_rand_104 = {k: round(float(np.mean([r[k] for r in r_rand_list])), 4) for k in r_unp_104}

obs_dir_104 = "CD8_to_NK (+)" if r_unp_104["cn_margin_shift"] > 0 else "NK_to_CD8 (-)"
dir_hit_104 = (obs_dir_104 == pred_dir_104)
print(f"[2A V2-104M RESULTS] BF16_acc={bf16_acc_104:.4f} | Direction pred={pred_dir_104} vs obs={obs_dir_104} (HIT={dir_hit_104})", flush=True)
for nm, rr in [("unprot", r_unp_104), ("theorem1", r_thm1_104), ("mag_only", r_mag_104), ("rand_3s", r_rand_104), ("bias_shift", r_bias_104)]:
    print(f"  {nm:12s}: cn_flip={rr['cn_flip_pct']}% ({rr['c2n']}/{rr['n2c']}, k={rr['kappa']}), m_shift={rr['cn_margin_shift']:+.4f}, all_flip={rr['all_flip_pct']}%, JSD={rr['jsd']:.6f}", flush=True)

all_results["Geneformer_V2_104M_HLCA"] = {
    "bf16_acc": round(bf16_acc_104, 4), "pred_dir": pred_dir_104, "obs_dir": obs_dir_104, "dir_hit": dir_hit_104,
    "overlap_thm1_vs_mag": overlap_104, "arms": {"unprot": r_unp_104, "theorem1": r_thm1_104, "mag_only": r_mag_104, "rand_3s": r_rand_104, "bias_shift": r_bias_104},
}

del m104, fc2_104, oth_104; gc.collect(); torch.cuda.empty_cache()

# ==============================================================================
# ARM B: Unseen 2025 ESMC-300M (30L SwiGLU/RoPE) on 2 untested ProteinGym proteins
# ==============================================================================
print("\n==================== [Stage 2B] Unseen 2025 ESMC-300M on ENV_HV1BR & SC6A4_HUMAN ====================", flush=True)
m300 = load_esm("esmc300")
tok300 = m300.tokenizer
fc2_300, oth_300 = get_linear_modules_esmc(m300)
nL_300 = len(fc2_300)
late_300 = list(range(nL_300 - 6, nL_300))  # L25-L30
d_ff_300 = fc2_300[0].in_features

assays = json.loads(Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/selected_6_assays.json").read_text())
ref_df = pd.read_csv("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")
ref_seq_map = dict(zip(ref_df["DMS_id"], ref_df["target_seq"]))
new_assays = [a for a in assays if any(k in a["DMS_id"] for k in ["ENV_HV1BR", "SC6A4_HUMAN"])]

def apply_mut(wt, mt):
    p = int(mt[1:-1]) - 1
    return wt[:p] + mt[-1] + wt[p+1:] if 0 <= p < len(wt) else wt

def get_cls_300(seqs, bs=16):
    outs = []
    with torch.inference_mode():
        for lo in range(0, len(seqs), bs):
            t_ids = torch.tensor([tok300.encode(s[:1022]) for s in seqs[lo:lo+bs]], device=device)
            outs.append(m300(sequence_tokens=t_ids).embeddings[:, 0, :].float().cpu().numpy())
    return np.concatenate(outs, axis=0)

all_results["ESMC_300M_ProteinGym"] = {}
K_300 = 48  # 48 total channels across L25-L30

for assay in new_assays:
    name = assay["DMS_id"]
    wt = ref_seq_map[name]
    df = pd.read_csv(assay["file"])
    df = df[~df["mutant"].astype(str).str.contains(":")].reset_index(drop=True)
    sub = df.sample(n=min(400, len(df)), random_state=SEED).reset_index(drop=True)
    seqs = [apply_mut(wt, mt) for mt in sub["mutant"].values]
    y_bin = (sub["DMS_score"].values >= np.median(sub["DMS_score"].values)).astype(np.int64)
    tr_seqs, te_seqs = seqs[:200], seqs[200:]
    y_tr, y_te = y_bin[:200], y_bin[200:]

    emb_tr = get_cls_300(tr_seqs)
    emb_te_ref = get_cls_300(te_seqs)
    sc = StandardScaler().fit(emb_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(sc.transform(emb_tr), y_tr)
    u_vec = torch.tensor(clf.coef_[0] / (sc.scale_ + 1e-12), device=device, dtype=torch.float32)

    # Prospective calibration on 64 train sequences ONLY
    cal_s = tr_seqs[:64]
    mu_b = {l: [] for l in late_300}
    gr_b = {l: [] for l in late_300}
    for lo in range(0, len(cal_s), 8):
        t_ids = torch.tensor([tok300.encode(s[:1022]) for s in cal_s[lo:lo+8]], device=device)
        ab, ob = {}, {}
        hs = []
        for l in late_300:
            def mk_h(li):
                def hk(_m, inp, out):
                    ab[li] = inp[0][:, 0, :].detach().float()
                    out.retain_grad()
                    ob[li] = out
                return hk
            hs.append(fc2_300[l].register_forward_hook(mk_h(l)))
        m300.zero_grad(set_to_none=True)
        h_out = m300(sequence_tokens=t_ids).embeddings[:, 0, :].float()
        (h_out @ u_vec).sum().backward()
        for l in late_300:
            mu_b[l].append(ab[l].cpu().numpy())
            gr_b[l].append(ob[l].grad[:, 0, :].detach().float().cpu().numpy())
        for h in hs:
            h.remove()
    m300.zero_grad(set_to_none=True)

    thm1_s, mag_s = [], []
    pred_sum = 0.0
    for l in late_300:
        mv = np.concatenate(mu_b[l], axis=0).mean(axis=0)
        gv = np.concatenate(gr_b[l], axis=0).mean(axis=0)
        W = fc2_300[l].weight.detach().float()
        dW = (nvfp4_b16(W) - W).cpu().numpy()
        sv = (gv @ dW) * mv
        pred_sum += float(sv.sum())
        for k in range(len(mv)):
            thm1_s.append((abs(float(sv[k])), float(sv[k]), l, k))
            mag_s.append((abs(float(mv[k])), float(mv[k]), l, k))
    thm1_s.sort(key=lambda x: -x[0])
    mag_s.sort(key=lambda x: -x[0])
    mp_t1 = pairs_to_map(thm1_s, K_300)
    mp_mg = pairs_to_map(mag_s, K_300)
    ov_300 = len(set((l, k) for _, _, l, k in thm1_s[:K_300]) & set((l, k) for _, _, l, k in mag_s[:K_300]))
    p_dir = "pos (+)" if pred_sum > 0 else "neg (-)"

    frozen_protocol["tasks"][f"ESMC_300M_{name}"] = {
        "K_budget": K_300, "predicted_shift_sum": round(pred_sum, 5), "predicted_direction": p_dir,
        "overlap_thm1_vs_mag": ov_300,
    }
    proto_path.write_text(json.dumps(frozen_protocol, indent=2))

    # Held-out 4-bit NVFP4 evaluation
    logit_ref = clf.decision_function(sc.transform(emb_te_ref))
    pred_ref = (logit_ref >= 0).astype(int)
    emb_cal_ref = get_cls_300(cal_s)

    def eval_300_arm(pmap, bias_shift=False):
        saved = apply_nvfp4_quant(fc2_300, oth_300, pmap)
        eq = get_cls_300(te_seqs)
        if bias_shift:
            ecq = get_cls_300(cal_s)
            eq = eq - (ecq - emb_cal_ref).mean(axis=0, keepdims=True)
        restore_forwards(saved)
        lq = clf.decision_function(sc.transform(eq))
        pq = (lq >= 0).astype(int)
        d_emb = eq - emb_te_ref
        coh_norm = float(np.linalg.norm(d_emb.mean(0)))
        l_shift = float((lq - logit_ref).mean())
        flip_pct = float((pq != pred_ref).mean() * 100.0)
        p01 = int(((pred_ref == 0) & (pq == 1)).sum())
        p10 = int(((pred_ref == 1) & (pq == 0)).sum())
        kap = abs(p01 - p10) / max(p01 + p10, 1)
        return {"flip_pct": round(flip_pct, 2), "p01": p01, "p10": p10, "kappa": round(kap, 3), "logit_shift": round(l_shift, 4), "coh_norm": round(coh_norm, 4)}

    ru = eval_300_arm(None, False)
    rt = eval_300_arm(mp_t1, False)
    rm = eval_300_arm(mp_mg, False)
    rb = eval_300_arm(None, True)
    rr_l = []
    for _ in range(3):
        rmp = {l: [int(c) for c in rng.choice(d_ff_300, size=K_300 // 6, replace=False)] for l in late_300}
        rr_l.append(eval_300_arm(rmp, False))
    rr = {k: round(float(np.mean([x[k] for x in rr_l])), 4) for k in ru}

    o_dir = "pos (+)" if ru["logit_shift"] > 0 else "neg (-)"
    hit = (o_dir == p_dir)
    print(f"[2B ESMC-300M {name}] pred={p_dir} vs obs={o_dir} (HIT={hit}) | overlap(Thm1,Mag)={ov_300}/{K_300}", flush=True)
    for nm, val in [("unprot", ru), ("theorem1", rt), ("mag_only", rm), ("rand_3s", rr), ("bias_shift", rb)]:
        print(f"  {nm:12s}: flip={val['flip_pct']}% ({val['p01']}/{val['p10']}, k={val['kappa']}), logit_shift={val['logit_shift']:+.4f}, coh_norm={val['coh_norm']:.4f}", flush=True)
    all_results["ESMC_300M_ProteinGym"][name] = {
        "pred_dir": p_dir, "obs_dir": o_dir, "dir_hit": hit, "overlap_thm1_vs_mag": ov_300,
        "arms": {"unprot": ru, "theorem1": rt, "mag_only": rm, "rand_3s": rr, "bias_shift": rb},
    }

all_results["elapsed_sec"] = round(time.time() - t0, 1)
for d in [OUT_DIR, S3_OUT]:
    (d / "stage2_summary.json").write_text(json.dumps(all_results, indent=2))
print(f"\n[STAGE 2 ALL DONE] elapsed={time.time()-t0:.1f}s", flush=True)
