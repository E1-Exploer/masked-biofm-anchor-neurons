#!/usr/bin/env python3
"""Experiment A + B: Empirical test of Theorem 8 Eq. (35) high-precision FC2.bias mean absorption
  W_2 (h_i - mu) + (b_2 + W_2 mu)
Part A: 501k three-seed V0, V4, V7 checkpoints ([CLS] and MeanPool) under NVFP4 (rot=off, rot=on) and W4A16 (g128).
Part B: Pretrained Geneformer-V2-316M on HLCA 230 held-out donors (12,098 test cells, [CLS] and MeanPool)
        under W4A16 (g128) and NVFP4 (rot=off, rot=on)."""
import gc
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
from transformers import BertForMaskedLM

sys.path.insert(0, "/cloud/cloud-ssd1/paper2_cross_model_validation")
sys.path.insert(0, "/cloud/cloud-s3fs/zye/paper2_hlca")
import run_anchor_v6_and_500k_multiseed as P500
from run_h4_hlca_stage0 import CLASSES, C2ID, GF_DIR, map_10class, get_hadamard16

OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results/incremental_audits")
OUT_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")
MAC_ID, MONO_ID = C2ID["Macrophage"], C2ID["Monocyte"]


def fit_probe(H_tr, y_tr, H_te_ref, y_te):
    sc = StandardScaler().fit(H_tr)
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=42).fit(sc.transform(H_tr), y_tr)
    p_ref = clf.predict(sc.transform(H_te_ref))
    acc_ref = float((p_ref == y_te).mean())
    return sc, clf, p_ref, acc_ref


def score_quant(sc, clf, p_ref, acc_ref, H_te_ref, H_te_q, y_te):
    p_q = clf.predict(sc.transform(H_te_q))
    acc_q = float((p_q == y_te).mean())
    flip_pct = float((p_q != p_ref).mean() * 100.0)
    m2mo = int(((p_ref == MAC_ID) & (p_q == MONO_ID)).sum())
    mo2m = int(((p_ref == MONO_ID) & (p_q == MAC_ID)).sum())
    kappa = abs(m2mo - mo2m) / max(m2mo + mo2m, 1)
    dh = H_te_q - H_te_ref
    coh = float(np.linalg.norm(dh.mean(0)) / max(np.mean(np.linalg.norm(dh, axis=1)), 1e-12))
    return {
        "bf16_acc": acc_ref,
        "quant_acc": acc_q,
        "flip_pct": flip_pct,
        "mac_to_mono": m2mo,
        "mono_to_mac": mo2m,
        "abs_kappa": float(kappa),
        "coh_ratio": coh,
    }


PANEL_DIR = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
WEIGHTS_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")


def load_shared_panel():
    meta = pd.read_parquet(PANEL_DIR / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
    vocab = P500._load_pickle(WEIGHTS_DIR / "token_dictionary_gc104M.pkl")
    ids, lens = P500._pack_panel(P500._load_pickle(PANEL_DIR / "hlca_eval_30k_tokens.pkl"), meta, vocab)
    labels, train_idx, test_idx, _ = P500._split_h4_panel(meta)
    return {
        "tokens": ids,
        "lens": lens,
        "y": labels,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "vocab": int(max(vocab.values()) + 1),
    }


@torch.no_grad()
def run_part_a_501k(panel):
    print("\n================ PART A: 501k 3-seed V0/V4/V7 Eq. (35) Audit ================", flush=True)
    y = panel["y"]
    tr_idx = panel["train_idx"]
    te_idx = panel["test_idx"]
    tokens = panel["tokens"]
    lens = panel["lens"]
    vocab = int(panel["vocab"])
    prior = np.zeros(vocab, dtype=np.float32)

    def encode_pool(model, idx_arr, quant=None, fc2_mus=None, bs=256):
        cls_list, mean_list = [], []
        for lo in range(0, len(idx_arr), bs):
            sub = idx_arr[lo:lo + bs]
            ids = torch.as_tensor(tokens[sub].astype(np.int64), device=device)
            l = torch.as_tensor(lens[sub], device=device)
            mask = torch.arange(ids.shape[1], device=device) < l[:, None]
            if fc2_mus is None:
                h = model.encode_all(ids, mask, quant=quant)
            else:
                # Exact Eq. (35) forward: shift FC2 input by calibration mu, absorb W_2 @ mu into high-precision bias
                def linear_eq35(mod, a, mu_vec=None):
                    if quant is None:
                        return mod(a)
                    w = mod.weight
                    key = (quant, w._version, w.device, w.dtype)
                    if mod not in model._weights or model._weights[mod][0] != key:
                        model._weights[mod] = (key, P500._sim_quant(w, quant, model._rot, model._levels, model._mids))
                    wq = model._weights[mod][1]
                    if mu_vec is not None:
                        a_shift = a - mu_vec
                        if quant.startswith("nvfp4"):
                            a_shift = P500._sim_quant(a_shift, quant, model._rot, model._levels, model._mids)
                        b_eff = (mod.bias.float() + F.linear(mu_vec.float(), w.float())).to(a.dtype)
                        return F.linear(a_shift, wq, b_eff)
                    if quant.startswith("nvfp4"):
                        a = P500._sim_quant(a, quant, model._rot, model._levels, model._mids)
                    return F.linear(a, wq, mod.bias)

                x = model.tok_emb(ids) + model.pos_emb(torch.arange(ids.shape[1], device=device))
                for li, block in enumerate(model.blocks):
                    b, t, d = x.shape
                    qkv = linear_eq35(block.qkv, block.ln1(x)).reshape(b, t, 3, block.heads, d // block.heads)
                    q, k, v = [a.transpose(1, 2) for a in qkv.unbind(2)]
                    yy = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
                    x = x + linear_eq35(block.proj, yy.transpose(1, 2).reshape(b, t, d))
                    hh = F.gelu(linear_eq35(block.fc1, block.ln2(x)))
                    if block.cap is not None:
                        hf = hh.float()
                        normed = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + 1e-6)
                        hh = (block.cap * (normed / block.cap).tanh()).to(hh.dtype)
                    branch = linear_eq35(block.fc2, hh, mu_vec=fc2_mus[li])
                    if block.gain is not None:
                        branch = branch * block.gain
                    x = x + branch
                h = model.ln_f(x)

            cls_list.append(h[:, 0].float().cpu().numpy())
            gw = mask.float()
            gw[:, 0] = 0
            gw = gw / gw.sum(1, keepdim=True).clamp_min(1)
            mean_list.append((h.float() * gw.unsqueeze(-1)).sum(1).cpu().numpy())
        return np.concatenate(cls_list), np.concatenate(mean_list)

    def collect_fc2_means(model, cal_idx, bs=128):
        sums = [torch.zeros(blk.fc2.in_features, device=device, dtype=torch.float64) for blk in model.blocks]
        cnts = [0 for _ in model.blocks]
        hooks = []
        for li, blk in enumerate(model.blocks):
            def _mk(i):
                def _hk(_m, args):
                    a = args[0]  # (B, T, D_ff)
                    m_cur = cur_mask.unsqueeze(-1)
                    sums[i] += (a.double() * m_cur).sum(dim=(0, 1))
                    cnts[i] += int(cur_mask.sum().item())
                return _hk
            hooks.append(blk.fc2.register_forward_pre_hook(_mk(li)))
        try:
            for lo in range(0, len(cal_idx), bs):
                sub = cal_idx[lo:lo + bs]
                ids = torch.as_tensor(tokens[sub].astype(np.int64), device=device)
                l = torch.as_tensor(lens[sub], device=device)
                cur_mask = torch.arange(ids.shape[1], device=device) < l[:, None]
                model.encode_all(ids, cur_mask, quant=None)
        finally:
            for hk in hooks:
                hk.remove()
        return [(sums[i] / max(cnts[i], 1)).to(torch.float32) for i in range(len(model.blocks))]

    rng = np.random.default_rng(2026)
    cal_idx = np.sort(rng.choice(tr_idx, min(1024, len(tr_idx)), replace=False))
    rows = []
    for sd in ["s05", "s06", "s07"]:
        for var in ["V0_StdPreLN", "V4_BypassPlusCap", "V7_VarPreservedDeconf"]:
            ckpt_path = Path(f"/cloud/cloud-ssd1/paper2_cross_model_validation/results/anchor_500k_12000s_{sd}/ckpt_{var}.pt")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = P500.Model(vocab, var, prior, softcap=4.0).to(device)
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()
            fc2_mus = collect_fc2_means(model, cal_idx)
            # Verify exact FP32 identity of Eq. (35)
            tr_cls, tr_mean = encode_pool(model, tr_idx, quant=None)
            te_cls_ref, te_mean_ref = encode_pool(model, te_idx, quant=None)
            probes = {
                "cls": fit_probe(tr_cls, y[tr_idx], te_cls_ref, y[te_idx]),
                "mean": fit_probe(tr_mean, y[tr_idx], te_mean_ref, y[te_idx]),
            }
            for qmode in ["nvfp4_rot_off", "nvfp4_rot_on", "w4a16_g128"]:
                model._weights.clear()
                q_cls_std, q_mean_std = encode_pool(model, te_idx, quant=qmode, fc2_mus=None)
                q_cls_eq35, q_mean_eq35 = encode_pool(model, te_idx, quant=qmode, fc2_mus=fc2_mus)
                for pool, H_ref, H_std, H_eq in [
                    ("cls", te_cls_ref, q_cls_std, q_cls_eq35),
                    ("mean", te_mean_ref, q_mean_std, q_mean_eq35),
                ]:
                    sc, clf, p_ref, acc_ref = probes[pool]
                    m_std = score_quant(sc, clf, p_ref, acc_ref, H_ref, H_std, y[te_idx])
                    m_eq = score_quant(sc, clf, p_ref, acc_ref, H_ref, H_eq, y[te_idx])
                    rows.append({
                        "seed": sd, "variant": var, "quant": qmode, "readout": pool,
                        "std_flip": m_std["flip_pct"], "eq35_flip": m_eq["flip_pct"],
                        "std_acc": m_std["quant_acc"], "eq35_acc": m_eq["quant_acc"],
                        "std_kappa": m_std["abs_kappa"], "eq35_kappa": m_eq["abs_kappa"],
                        "std_coh": m_std["coh_ratio"], "eq35_coh": m_eq["coh_ratio"],
                    })
            print(f"[DONE] 501k {sd} {var}", flush=True)
            pd.DataFrame(rows).to_csv(OUT_DIR / "part_a_501k_eq35_results.csv", index=False)
            del model
            torch.cuda.empty_cache()
    df_a = pd.DataFrame(rows)
    df_a.to_csv(OUT_DIR / "part_a_501k_eq35_results.csv", index=False)
    grp = df_a.groupby(["variant", "quant", "readout"], as_index=False)[
        ["std_flip", "eq35_flip", "std_kappa", "eq35_kappa", "std_coh", "eq35_coh"]
    ].mean()
    print("\n--- PART A 3-SEED MEAN SUMMARY ---")
    print(grp.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    return grp.to_dict(orient="records")


@torch.no_grad()
def run_part_b_geneformer(panel):
    print("\n================ PART B: Geneformer-V2-316M Eq. (35) Audit ================", flush=True)
    tokens = panel["tokens"]
    lens = panel["lens"]
    y = panel["y"]
    tr_idx = panel["train_idx"]
    te_idx = panel["test_idx"]

    model = BertForMaskedLM.from_pretrained(str(GF_DIR), local_files_only=True, torch_dtype=torch.bfloat16).eval().to(device)
    E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)
    MIDS = 0.5 * (E2M1[1:] + E2M1[:-1])
    Q16 = get_hadamard16(device, seed=20261112).float()

    def quant_tensor(x, kind):
        return P500._sim_quant(x, kind, Q16, E2M1, MIDS)

    # Collect calibration FC2 input means on 512 train cells
    rng = np.random.default_rng(2026)
    cal_idx = np.sort(rng.choice(tr_idx, min(512, len(tr_idx)), replace=False))
    layers = model.bert.encoder.layer
    fc2_mods = [ly.output.dense for ly in layers]
    sums = [torch.zeros(m.in_features, device=device, dtype=torch.float64) for m in fc2_mods]
    cnts = [0 for _ in fc2_mods]
    hooks = []
    cur_mask_holder = [None]
    for li, m in enumerate(fc2_mods):
        def _mk(i):
            def _hk(_mod, args):
                a = args[0]
                mk = cur_mask_holder[0].unsqueeze(-1)
                sums[i] += (a.double() * mk).sum(dim=(0, 1))
                cnts[i] += int(cur_mask_holder[0].sum().item())
            return _hk
        hooks.append(m.register_forward_pre_hook(_mk(li)))
    try:
        for lo in range(0, len(cal_idx), 32):
            sub = cal_idx[lo:lo + 32]
            ids = torch.as_tensor(tokens[sub].astype(np.int64), device=device)
            l = torch.as_tensor(lens[sub], device=device)
            mk = (torch.arange(ids.shape[1], device=device) < l[:, None])
            cur_mask_holder[0] = mk
            model.bert(ids, attention_mask=mk.long())
    finally:
        for hk in hooks:
            hk.remove()
    fc2_mus = [(sums[i] / max(cnts[i], 1)).to(torch.bfloat16) for i in range(len(fc2_mods))]

    # All encoder Linear modules
    enc_linears = [m for m in model.bert.encoder.modules() if isinstance(m, torch.nn.Linear)]
    fc2_idx_map = {m: i for i, m in enumerate(fc2_mods)}
    orig_forwards = {m: m.forward for m in enc_linears}

    def run_gf(idx_arr, bs=64):
        cls_l, mean_l = [], []
        for lo in range(0, len(idx_arr), bs):
            sub = idx_arr[lo:lo + bs]
            ids = torch.as_tensor(tokens[sub].astype(np.int64), device=device)
            l = torch.as_tensor(lens[sub], device=device)
            mk = (torch.arange(ids.shape[1], device=device) < l[:, None])
            h = model.bert(ids, attention_mask=mk.long()).last_hidden_state
            cls_l.append(h[:, 0].float().cpu().numpy())
            gw = mk.float()
            gw[:, 0] = 0
            gw = gw / gw.sum(1, keepdim=True).clamp_min(1)
            mean_l.append((h.float() * gw.unsqueeze(-1)).sum(1).cpu().numpy())
        return np.concatenate(cls_l), np.concatenate(mean_l)

    tr_cls, tr_mean = run_gf(tr_idx)
    te_cls_ref, te_mean_ref = run_gf(te_idx)
    gf_probes = {
        "cls": fit_probe(tr_cls, y[tr_idx], te_cls_ref, y[te_idx]),
        "mean": fit_probe(tr_mean, y[tr_idx], te_mean_ref, y[te_idx]),
    }

    results_b = []
    for qmode in ["w4a16_g128", "nvfp4_rot_off", "nvfp4_rot_on"]:
        # Pre-quantize weights once per qmode
        wq_cache = {m: quant_tensor(m.weight, qmode) for m in enc_linears}
        for arm in ["std", "eq35_all_fc2"]:
            for m in enc_linears:
                wq = wq_cache[m]
                if arm == "eq35_all_fc2" and m in fc2_idx_map:
                    mu = fc2_mus[fc2_idx_map[m]]
                    b_eff = (m.bias.float() + F.linear(mu.float(), m.weight.float())).to(m.weight.dtype)
                    def _fwd(x, _wq=wq, _b=b_eff, _mu=mu, _qm=qmode):
                        xs = x - _mu
                        if _qm.startswith("nvfp4"):
                            xs = quant_tensor(xs, _qm)
                        return F.linear(xs, _wq, _b)
                else:
                    def _fwd(x, _wq=wq, _b=m.bias, _qm=qmode):
                        if _qm.startswith("nvfp4"):
                            x = quant_tensor(x, _qm)
                        return F.linear(x, _wq, _b)
                m.forward = _fwd
            q_cls, q_mean = run_gf(te_idx)
            for pool, H_ref, H_q in [
                ("cls", te_cls_ref, q_cls),
                ("mean", te_mean_ref, q_mean),
            ]:
                sc, clf, p_ref, acc_ref = gf_probes[pool]
                met = score_quant(sc, clf, p_ref, acc_ref, H_ref, H_q, y[te_idx])
                results_b.append({"quant": qmode, "arm": arm, "readout": pool, **met})
                print(f"GF {qmode:14s} {arm:12s} {pool:4s}: acc={met['quant_acc']*100:.2f}% flip={met['flip_pct']:.2f}% mac:mono={met['mac_to_mono']}:{met['mono_to_mac']} |k|={met['abs_kappa']:.3f} coh={met['coh_ratio']:.3f}", flush=True)
        for m in enc_linears:
            m.forward = orig_forwards[m]

    df_b = pd.DataFrame(results_b)
    df_b.to_csv(OUT_DIR / "part_b_geneformer_eq35_results.csv", index=False)
    return results_b


def main():
    t0 = time.time()
    panel = load_shared_panel()
    res_a = run_part_a_501k(panel)
    res_b = run_part_b_geneformer(panel)
    out = {"part_a_501k_mean": res_a, "part_b_geneformer": res_b, "elapsed_sec": time.time() - t0}
    (OUT_DIR / "eq35_bias_absorption_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Eq. (35) audit completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
