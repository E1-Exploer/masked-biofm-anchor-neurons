#!/usr/bin/env python3
"""Pre-Registered Frozen-Rule Prospective Validation: Arm A (Pure Solid-Lung Macrophage <-> Monocyte).
Unseen Geneformer-V2-104M (12L) on HLCA 230 held-out test donors — ZERO CD8_T/NK overlap.

Protocol (strictly SHA-256 frozen BEFORE any 4-bit held-out evaluation):
  - Target boundary: Macrophage <-> Monocyte (positive = toward Monocyte, i.e., Macrophage -> Monocyte).
  - Compute exact Theorem 1 score s_k = (grad_out^T @ dw_k) * mu_k on 256 calibration train cells ONLY.
  - Freeze target boundary, predicted drift sign, channel budget K=12, and channel indices in
    frozen_stage2_mac_mono_protocol.json + .sha256 BEFORE 4-bit evaluation.
  - Head-to-head under identical W4A4 NVFP4 block-16 implementation & budget:
      (1) Unprotected NVFP4
      (2) Theorem 1 rule (top-12 by |gamma_tilde_k * mu_k|)
      (3) Activation-magnitude-only baseline (top-12 by |mu_k|)
      (4) Random-12 baseline (3 seeds mean)
      (5) Post-hoc embedding bias shift (calibrated on same 256 train cells)
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM

sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
from run_h4_hlca_stage0 import CLASSES, C2ID, SEED, GF_DIR, map_10class, comp_jsd

t0 = time.time()
OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results_stage2_frozen_rule")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAC_ID = C2ID["Macrophage"]
MONO_ID = C2ID["Monocyte"]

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
    fc2s = [blk.output.dense for blk in model.bert.encoder.layer]
    others = []
    for blk in model.bert.encoder.layer:
        others.extend([
            blk.attention.self.query,
            blk.attention.self.key,
            blk.attention.self.value,
            blk.attention.output.dense,
            blk.intermediate.dense,
        ])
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


print("==================== [Stage 2A-Lung] Unseen Geneformer-V2-104M on HLCA Macrophage <-> Monocyte ====================", flush=True)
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

# Evaluate on ALL Macrophage + Monocyte test cells + 2,500 random other test cells for 10-class JSD
mm_te_local = np.where((y10[te10_idx] == MAC_ID) | (y10[te10_idx] == MONO_ID))[0]
other_te_local = np.where((y10[te10_idx] != MAC_ID) & (y10[te10_idx] != MONO_ID))[0]
eval_sub_local = np.sort(np.concatenate([mm_te_local, rng.choice(other_te_local, min(2500, len(other_te_local)), replace=False)]))
te_sub_idx = te10_idx[eval_sub_local]
print(f"[2A-Lung] V2-104M train={len(tr10_idx)} (218 donors), test_sub={len(te_sub_idx)} (ALL {len(mm_te_local)} Mac/Mono + 2500 other, 230 donors)", flush=True)

m104 = AutoModelForMaskedLM.from_pretrained(
    V2_104M_DIR, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
).to(device).eval()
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

# Boundary normal u = (w_Monocyte - w_Macrophage) / scale (positive = shift toward Monocyte, i.e., Mac -> Mono)
u_mm_104 = torch.tensor(
    (clf_104.coef_[MONO_ID] - clf_104.coef_[MAC_ID]) / (sc_104.scale_ + 1e-12),
    device=device, dtype=torch.float32
)

# Step A (PROSPECTIVE CALIBRATION ONLY on 256 train cells — NO test data, NO 4-bit test inference yet!)
cal_seqs_104 = [toks10[i] for i in tr10_idx[:256]]
mu_104 = {l: [] for l in late_104}
grad_104 = {l: [] for l in late_104}

for lo in range(0, len(cal_seqs_104), 32):
    ids, am = make_batch_gf(cal_seqs_104[lo:lo+32])
    acts_b, outs_b, hs_f = {}, {}, []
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
    loss_u = (h_last @ u_mm_104).sum()
    loss_u.backward()
    for l in late_104:
        mu_104[l].append(acts_b[l].cpu().numpy())
        grad_104[l].append(outs_b[l].grad[:, 0, :].detach().float().cpu().numpy())
    for h in hs_f:
        h.remove()
m104.zero_grad(set_to_none=True)

thm1_scores, mag_scores = [], []
pred_total_shift = 0.0
for l in late_104:
    mu_vec = np.concatenate(mu_104[l], axis=0).mean(axis=0)
    g_vec = np.concatenate(grad_104[l], axis=0).mean(axis=0)
    W = fc2_104[l].weight.detach().float()
    dW = (nvfp4_b16(W) - W).cpu().numpy()
    gamma_t = g_vec @ dW
    s_vec = gamma_t * mu_vec
    pred_total_shift += float(s_vec.sum())
    for k in range(len(mu_vec)):
        thm1_scores.append((abs(float(s_vec[k])), float(s_vec[k]), l, k))
        mag_scores.append((abs(float(mu_vec[k])), float(mu_vec[k]), l, k))

thm1_scores.sort(key=lambda x: -x[0])
mag_scores.sort(key=lambda x: -x[0])
K_104 = 12


def pairs_to_map(items, K):
    mp = {}
    for _, _, l, k in items[:K]:
        mp.setdefault(l, []).append(int(k))
    return mp


map_thm1 = pairs_to_map(thm1_scores, K_104)
map_mag = pairs_to_map(mag_scores, K_104)
pred_dir = "Mac_to_Mono (+)" if pred_total_shift > 0 else "Mono_to_Mac (-)"
overlap = len(set((l, k) for _, _, l, k in thm1_scores[:K_104]) & set((l, k) for _, _, l, k in mag_scores[:K_104]))

frozen_protocol = {
    "seed": SEED,
    "model": "Geneformer-V2-104M",
    "target_boundary": "Macrophage <-> Monocyte (positive = toward Monocyte)",
    "K_budget": K_104,
    "late_layers_0idx": late_104,
    "predicted_late_shift_sum": round(pred_total_shift, 5),
    "predicted_direction": pred_dir,
    "theorem1_channels": map_thm1,
    "magnitude_only_channels": map_mag,
    "channel_overlap_thm1_vs_mag": overlap,
}
proto_path = OUT_DIR / "frozen_stage2_mac_mono_protocol.json"
proto_path.write_text(json.dumps(frozen_protocol, indent=2))
proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
(OUT_DIR / "frozen_stage2_mac_mono_protocol.sha256").write_text(f"{proto_sha}  frozen_stage2_mac_mono_protocol.json\n")
print(f"[2A-Lung FROZEN BEFORE QUANT] pred_shift={pred_total_shift:+.4f} -> {pred_dir} | overlap={overlap}/{K_104} | SHA={proto_sha}", flush=True)

# Step B: Held-out 4-bit NVFP4 head-to-head on 230 test donors
te_seqs = [toks10[i] for i in te_sub_idx]
emb_te_bf16 = get_cls_104(te_seqs)
emb_cal_bf16 = get_cls_104(cal_seqs_104)
pred_bf16 = clf_104.predict(sc_104.transform(emb_te_bf16))
df_bf16 = clf_104.decision_function(sc_104.transform(emb_te_bf16))
margin_bf16 = df_bf16[:, MONO_ID] - df_bf16[:, MAC_ID]
bf16_acc = float((pred_bf16 == y10[te_sub_idx]).mean())


def eval_arm(pmap, bias_shift=False):
    saved = apply_nvfp4_quant(fc2_104, oth_104, pmap)
    emb_q = get_cls_104(te_seqs)
    if bias_shift:
        emb_cal_q = get_cls_104(cal_seqs_104)
        cal_bias = (emb_cal_q - emb_cal_bf16).mean(axis=0, keepdims=True)
        emb_q = emb_q - cal_bias
    restore_forwards(saved)
    pred_q = clf_104.predict(sc_104.transform(emb_q))
    df_q = clf_104.decision_function(sc_104.transform(emb_q))
    margin_q = df_q[:, MONO_ID] - df_q[:, MAC_ID]
    mm_m = (pred_bf16 == MAC_ID) | (pred_bf16 == MONO_ID)
    m2n = int(((pred_bf16 == MAC_ID) & (pred_q == MONO_ID)).sum())
    n2m = int(((pred_bf16 == MONO_ID) & (pred_q == MAC_ID)).sum())
    flips = m2n + n2m
    flip_pct = float(flips / max(mm_m.sum(), 1) * 100.0)
    kap = abs(m2n - n2m) / max(flips, 1)
    m_shift = float((margin_q[mm_m] - margin_bf16[mm_m]).mean())
    jsd = comp_jsd(pred_q, pred_bf16, 10)
    all_flip = float((pred_q != pred_bf16).mean() * 100.0)
    return {
        "mm_flip_pct": round(flip_pct, 2),
        "mac_to_mono": m2n,
        "mono_to_mac": n2m,
        "kappa": round(kap, 3),
        "mm_margin_shift": round(m_shift, 4),
        "all_flip_pct": round(all_flip, 2),
        "jsd": round(jsd, 6),
    }


r_unp = eval_arm(None, False)
r_thm1 = eval_arm(map_thm1, False)
r_mag = eval_arm(map_mag, False)
r_bias = eval_arm(None, True)

rand_runs = []
d_ff = fc2_104[late_104[0]].weight.shape[1]
for rs in [101, 202, 303]:
    rr = np.random.default_rng(rs)
    choices = rr.choice(len(late_104) * d_ff, K_104, replace=False)
    rmap = {}
    for c in choices:
        rmap.setdefault(late_104[c // d_ff], []).append(int(c % d_ff))
    rand_runs.append(eval_arm(rmap, False))

r_rand = {k: round(float(np.mean([r[k] for r in rand_runs])), 4) for k in rand_runs[0]}

obs_dir = "Mac_to_Mono (+)" if r_unp["mm_margin_shift"] > 0 else "Mono_to_Mac (-)"
dir_hit = (pred_dir == obs_dir)

out = {
    "sha256": proto_sha,
    "bf16_acc": round(bf16_acc, 4),
    "n_mm_test": int(len(mm_te_local)),
    "n_total_test": int(len(te_sub_idx)),
    "pred_shift": round(pred_total_shift, 5),
    "pred_dir": pred_dir,
    "obs_dir": obs_dir,
    "dir_hit": dir_hit,
    "overlap_thm1_vs_mag": overlap,
    "arms": {
        "unprot": r_unp,
        "theorem1": r_thm1,
        "mag_only": r_mag,
        "rand_3s": r_rand,
        "bias_shift": r_bias,
    },
    "elapsed_sec": round(time.time() - t0, 1),
}
(OUT_DIR / "stage2_mac_mono_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2), flush=True)
