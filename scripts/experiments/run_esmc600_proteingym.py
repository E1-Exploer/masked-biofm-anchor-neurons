import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
import torch

sys.path.insert(0, "/cloud/cloud-ssd1/paper2_cross_model_validation/code/expansion")
from load import load_esm

t0 = time.time()
OUT_DIR = "/cloud/cloud-s3fs/zye/paper2_hlca/results_esmc600"
LOCAL_OUT = "/cloud/cloud-ssd1/paper2_cross_model_validation/results_hlca_esmc600"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOCAL_OUT, exist_ok=True)

SEED = 20261205
rng = np.random.default_rng(SEED)
device = torch.device("cuda")

print("[ESMC-600M] Loading 2025 ESMC-600M (36 layers, SwiGLU/RoPE)...", flush=True)
m = load_esm("esmc600")
tok = m.tokenizer
blocks = m.transformer.blocks
n_layers = len(blocks)
fc2_mods = [[sub for sub in blk.ffn.modules() if isinstance(sub, torch.nn.Linear)][-1] for blk in blocks]
fc1_mods = [[sub for sub in blk.ffn.modules() if isinstance(sub, torch.nn.Linear)][0] for blk in blocks]
d_ff = fc2_mods[0].in_features
print(f"[ESMC-600M] Loaded: {n_layers} layers, d_ff={d_ff}", flush=True)

# Load ProteinGym assays + reference target_seq
assays = json.loads(Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/selected_6_assays.json").read_text())
ref_df = pd.read_csv("/cloud/cloud-ssd1/paper2_cross_model_validation/staging/paper2_v2_downloads/D1_ProteinGym/ProteinGym_reference_file_substitutions.csv")
ref_seq_map = dict(zip(ref_df["DMS_id"], ref_df["target_seq"]))
# Use 4 diverse proteins including clinical MSH2_HUMAN, A4D664_9INFA, ADRB2_HUMAN, HSP82_YEAST
target_assays = [a for a in assays if any(k in a["DMS_id"] for k in ["MSH2_HUMAN", "A4D664_9INFA", "ADRB2_HUMAN", "HSP82_YEAST"])]

def apply_single_mut(wt_seq, mt):
    pos = int(mt[1:-1]) - 1
    if 0 <= pos < len(wt_seq):
        return wt_seq[:pos] + mt[-1] + wt_seq[pos + 1 :]
    return wt_seq

E2M1_T = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)
def nvfp4_block16_q(x):
    orig_shape = x.shape
    K = orig_shape[-1]
    pad = (16 - (K % 16)) % 16
    if pad > 0:
        x_in = torch.nn.functional.pad(x, (0, pad))
    else:
        x_in = x
    xf = x_in.float().reshape(-1, x_in.shape[-1] // 16, 16)
    s = xf.abs().amax(dim=-1, keepdim=True) / 6.0
    s = torch.clamp(s, min=1e-12)
    s_fp8 = s.to(torch.float8_e4m3fn).float()
    norm = xf / torch.clamp(s_fp8, min=1e-12)
    sgn = torch.sign(norm)
    mag = norm.abs()
    idx = (mag.unsqueeze(-1) - E2M1_T).abs().argmin(dim=-1)
    q = (sgn * E2M1_T[idx] * s_fp8).reshape(x_in.shape)
    if pad > 0:
        q = q[..., :K]
    return q.to(x.dtype)

# Unsupervised calibration on 64 WT+mutant sequences from MSH2 to pick late-layer Top-K channels (L31-L36)
late_layers = list(range(n_layers - 6, n_layers))
cal_wt = ref_seq_map[target_assays[0]["DMS_id"]]
cal_df = pd.read_csv(target_assays[0]["file"])
cal_df = cal_df[~cal_df["mutant"].astype(str).str.contains(":")].sample(n=64, random_state=SEED)
cal_seqs = [apply_single_mut(cal_wt, mt) for mt in cal_df["mutant"].values]
cal_acts = {l: [] for l in late_layers}
cal_noncls = {l: [] for l in late_layers}
hs = []
for l in late_layers:
    def mk(li):
        def hk(_m, inp):
            x = inp[0].detach().float()
            cal_acts[li].append(x[:, 0, :].cpu().numpy())
            cal_noncls[li].append(x[:, 1:, :].abs().mean(dim=(0, 1)).cpu().numpy())
        return hk
    hs.append(fc2_mods[l].register_forward_pre_hook(mk(l)))
with torch.inference_mode():
    for s in cal_seqs:
        ids = torch.tensor([tok.encode(s[:1022])], device=device)
        _ = m(sequence_tokens=ids)
for h in hs:
    h.remove()

top_late = {}
late_stats = []
for l in late_layers:
    arr = np.concatenate(cal_acts[l], axis=0)
    abs_m = np.abs(arr).mean(axis=0)
    ord_c = np.argsort(-abs_m)
    c1, c2 = int(ord_c[0]), int(ord_c[1])
    mu1, sd1 = float(arr[:, c1].mean()), float(arr[:, c1].std())
    nc1 = float(np.mean(cal_noncls[l], axis=0)[c1])
    late_stats.append({
        "layer": l + 1, "top1_ch": c1, "top1_abs": round(float(abs_m[c1]), 2),
        "cv": round(sd1 / max(abs(mu1), 1e-8), 4),
        "top1_over_mean": round(float(abs_m[c1] / max(abs_m.mean(), 1e-8)), 1),
        "cls_sel": round(float(abs_m[c1] / max(nc1, 1e-8)), 2),
    })
    top_late[l] = [int(c) for c in ord_c[:32]]
print("[ESMC-600M] Late layers L31-L36 stats:", late_stats, flush=True)

orig_fc2 = [mod.forward for mod in fc2_mods]
orig_fc1 = [mod.forward for mod in fc1_mods]

def set_quant(enable=True, protect_map=None):
    if not enable:
        for l in range(n_layers):
            fc2_mods[l].forward = orig_fc2[l]
            fc1_mods[l].forward = orig_fc1[l]
        return
    for l in range(n_layers):
        for mod, is_fc2 in [(fc1_mods[l], False), (fc2_mods[l], True)]:
            W = mod.weight.detach()
            b = mod.bias.detach() if mod.bias is not None else None
            Wq = nvfp4_block16_q(W)
            p_chs = protect_map.get(l, []) if (is_fc2 and protect_map) else []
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
                    xq = nvfp4_block16_q(xm)
                    out = torch.nn.functional.linear(xq, wq, bias)
                    if pidx is not None:
                        out = out + (xp @ wp)
                    return out
                return fwd
            mod.forward = mk_f(Wq, b, p_idx, Wp)

prot_96 = {l: top_late[l][:16] for l in late_layers}
rand_96 = {l: [int(x) for x in rng.choice(d_ff, size=16, replace=False)] for l in late_layers}

results = {"late_stats": late_stats, "assays": {}}

for assay in target_assays:
    name = assay["DMS_id"]
    wt_seq = ref_seq_map[name]
    df = pd.read_csv(assay["file"])
    # Single mutants only
    df = df[~df["mutant"].astype(str).str.contains(":")].reset_index(drop=True)
    sub = df.sample(n=min(400, len(df)), random_state=SEED).reset_index(drop=True)
    muts = list(sub["mutant"].values)
    seqs = [apply_single_mut(wt_seq, mt) for mt in muts]
    scores = sub["DMS_score"].values.astype(np.float64)
    y_bin = (scores >= np.median(scores)).astype(np.int64)

    wt_ids_base = tok.encode(wt_seq[:1022])
    mask_id = tok.mask_token_id
    mut_positions = sorted(set(int(mt[1:-1]) - 1 for mt in muts if int(mt[1:-1]) - 1 < len(wt_ids_base) - 2))

    def eval_mode(q_enable, pmap):
        set_quant(q_enable, pmap)
        # 1. [CLS] embeddings for all 400 mutant sequences
        cls_embs = []
        with torch.inference_mode():
            for i in range(0, len(seqs), 16):
                batch_ids = [tok.encode(s[:1022]) for s in seqs[i : i + 16]]
                t_ids = torch.tensor(batch_ids, device=device)
                out = m(sequence_tokens=t_ids)
                cls_embs.append(out.embeddings[:, 0, :].float().cpu().numpy())
        cls_embs = np.concatenate(cls_embs, axis=0)

        # 2. Masked-position LLR for all mutants at unique positions
        pos_logp = {}
        with torch.inference_mode():
            for i in range(0, len(mut_positions), 16):
                ps = mut_positions[i : i + 16]
                b_ids = []
                for pos in ps:
                    arr_id = list(wt_ids_base)
                    arr_id[pos + 1] = mask_id
                    b_ids.append(arr_id)
                t_ids = torch.tensor(b_ids, device=device)
                logits = m(sequence_tokens=t_ids).sequence_logits.float()
                for bi, pos in enumerate(ps):
                    lp = torch.log_softmax(logits[bi, pos + 1], dim=-1).cpu().numpy()
                    pos_logp[pos] = lp
        llrs = []
        valid_i = []
        for idx_m, mt in enumerate(muts):
            pos = int(mt[1:-1]) - 1
            if pos not in pos_logp:
                continue
            wt_t = tok.convert_tokens_to_ids(mt[0])
            mu_t = tok.convert_tokens_to_ids(mt[-1])
            llrs.append(float(pos_logp[pos][mu_t] - pos_logp[pos][wt_t]))
            valid_i.append(idx_m)
        return cls_embs, np.array(llrs, dtype=np.float64), np.array(valid_i, dtype=np.int64)

    print(f"\n[ESMC-600M] === Evaluating {name} (n={len(seqs)}, unique_pos={len(mut_positions)}) ===", flush=True)
    cls_ref, llr_ref, vidx = eval_mode(False, None)
    cls_unp, llr_unp, _ = eval_mode(True, None)
    cls_p96, llr_p96, _ = eval_mode(True, prot_96)
    cls_r96, llr_r96, _ = eval_mode(True, rand_96)
    set_quant(False, None)

    # [CLS] binary classification head (50/50 split on BF16 ref)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
    clf.fit(cls_ref[:200], y_bin[:200])
    p_ref = clf.predict_proba(cls_ref[200:])[:, 1]
    p_unp = clf.predict_proba(cls_unp[200:])[:, 1]
    p_p96 = clf.predict_proba(cls_p96[200:])[:, 1]
    p_r96 = clf.predict_proba(cls_r96[200:])[:, 1]

    def cls_metrics(emb_q, pq):
        diff_e = emb_q[200:] - cls_ref[200:]
        coh_norm = float(np.linalg.norm(diff_e.mean(axis=0)))
        mean_norm = float(np.mean(np.linalg.norm(diff_e, axis=1)))
        prob_drift = float(abs(np.mean(pq - p_ref)))
        flip = float(((pq >= 0.5) != (p_ref >= 0.5)).mean())
        return {"coh_norm": round(coh_norm, 4), "coh_ratio": round(coh_norm / max(mean_norm, 1e-12), 4), "prob_drift": round(prob_drift, 4), "flip_pct": round(flip * 100, 2)}

    cm_unp = cls_metrics(cls_unp, p_unp)
    cm_p96 = cls_metrics(cls_p96, p_p96)
    cm_r96 = cls_metrics(cls_r96, p_r96)
    cls_prob_red = round(100.0 * (1.0 - cm_p96["prob_drift"] / max(cm_unp["prob_drift"], 1e-12)), 2)
    cls_coh_red = round(100.0 * (1.0 - cm_p96["coh_norm"] / max(cm_unp["coh_norm"], 1e-12)), 2)
    rand_coh_red = round(100.0 * (1.0 - cm_r96["coh_norm"] / max(cm_unp["coh_norm"], 1e-12)), 2)

    # Masked LLR metrics + hard cutoff LLR < -7.5 directional miss-calling
    def llr_metrics(lq):
        d = lq - llr_ref
        rho_r = float(stats.spearmanr(llr_ref, scores[vidx])[0])
        rho_q = float(stats.spearmanr(lq, scores[vidx])[0])
        # Clinical cutoff -7.5
        path_r = llr_ref < -7.5
        path_q = lq < -7.5
        miss = int((path_r & (~path_q)).sum())
        false_pos = int(((~path_r) & path_q).sum())
        kappa = abs(miss - false_pos) / max(miss + false_pos, 1)
        return {
            "mean_shift": round(float(d.mean()), 4), "mae": round(float(np.abs(d).mean()), 4),
            "spearman_ref": round(rho_r, 4), "spearman_q": round(rho_q, 4),
            "cutoff_miss": miss, "cutoff_fp": false_pos, "cutoff_kappa": round(float(kappa), 3),
        }

    lm_unp = llr_metrics(llr_unp)
    lm_p96 = llr_metrics(llr_p96)
    lm_r96 = llr_metrics(llr_r96)
    llr_shift_red = round(100.0 * (1.0 - abs(lm_p96["mean_shift"]) / max(abs(lm_unp["mean_shift"]), 1e-12)), 2)

    results["assays"][name] = {
        "cls_unprot": cm_unp, "cls_prot96": cm_p96, "cls_rand96": cm_r96,
        "cls_prob_red_pct": cls_prob_red, "cls_coh_red_pct": cls_coh_red, "cls_rand_coh_red_pct": rand_coh_red,
        "llr_unprot": lm_unp, "llr_prot96": lm_p96, "llr_rand96": lm_r96, "llr_shift_red_pct": llr_shift_red,
    }
    print(f"  [CLS] unprot flip={cm_unp['flip_pct']}% (coh={cm_unp['coh_ratio']}) -> prot96 flip={cm_p96['flip_pct']}% (prob_red={cls_prob_red:+.1f}%, coh_red={cls_coh_red:+.1f}% vs rand {rand_coh_red:+.1f}%)", flush=True)
    print(f"  [LLR] unprot shift={lm_unp['mean_shift']:+.3f} (rho {lm_unp['spearman_ref']}->{lm_unp['spearman_q']}, cut-7.5 miss/fp={lm_unp['cutoff_miss']}/{lm_unp['cutoff_fp']}, k={lm_unp['cutoff_kappa']}) -> prot96 shift_red={llr_shift_red:+.1f}%", flush=True)

results["elapsed_sec"] = round(time.time() - t0, 1)
for p in [f"{OUT_DIR}/esmc600_summary.json", f"{LOCAL_OUT}/esmc600_summary.json"]:
    with open(p, "w") as f:
        json.dump(results, f, indent=2)
print(f"[ESMC-600M ALL DONE] Elapsed {time.time()-t0:.1f}s", flush=True)
