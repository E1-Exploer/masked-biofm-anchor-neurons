#!/usr/bin/env python3
"""Extract canonical 297-donor (SHA256 5fd328b5..., 23,596 cells) donor-mean representation CSVs for:
1. scGPT-whole-human (53M): canonical 297-donor L12_497, L11_180, plus full 512-d [CLS] embedding & L12 FC2 input means!
2. Trained V0-V5 checkpoints from a given pilot/evolution directory (e.g. Round-1 and Round-2):
   256-d [CLS] and MeanPool donor-mean embeddings!
Outputs CSVs directly consumable by check_unified_theory_v2.py (--scgpt-donors / --round1-donors).
"""
import argparse, hashlib, json, pickle, sys
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, SequentialSampler

CANONICAL_SHA256 = "5fd328b506c2e83cb6f262cef5d2db74040b073fb4a1b77f6a70ac542eb68f76"


def get_canonical_297_cells(meta_path: Path):
    meta = pd.read_parquet(meta_path).reset_index(drop=True)
    meta["donor_id_str"] = meta["donor_id"].astype(str)
    grouped = meta.groupby("donor_id_str", observed=True, sort=True)
    first = grouped[["disease", "lung_condition", "study"]].first()
    case = first["lung_condition"].astype(str).eq("IPF")
    ctrl = first["disease"].astype(str).eq("normal")
    donors = first[case | ctrl]
    d = case.loc[donors.index].to_numpy(dtype=np.int64)
    payload = json.dumps([(str(i), int(v)) for i, v in zip(donors.index, d)],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    assert digest == CANONICAL_SHA256, f"SHA256 mismatch: {digest}"
    donor_idx = donors.index.get_indexer(meta["donor_id_str"])
    kept = np.flatnonzero(donor_idx >= 0)
    assert len(donors) == 297 and int(d.sum()) == 52 and len(kept) == 23596
    return meta, donors.index.to_numpy(), donor_idx[kept], kept


def save_donor_csv(donor_ids, cell_donor_codes, cell_feats, col_prefix, out_path: Path, extra_cols=None):
    n_d = len(donor_ids)
    sums = np.zeros((n_d, cell_feats.shape[1]), dtype=np.float64)
    np.add.at(sums, cell_donor_codes, cell_feats.astype(np.float64))
    counts = np.bincount(cell_donor_codes, minlength=n_d)[:, None]
    means = sums / counts
    df = pd.DataFrame(means, index=pd.Index(donor_ids, name="donor_id"),
                      columns=[f"{col_prefix}_{j}" for j in range(cell_feats.shape[1])])
    if extra_cols:
        for k, arr in extra_cols.items():
            s1 = np.zeros(n_d, dtype=np.float64)
            np.add.at(s1, cell_donor_codes, arr.astype(np.float64))
            df[k] = s1 / counts[:, 0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index().to_csv(out_path, index=False)
    print(f"[SAVED] {out_path} shape={df.shape}", flush=True)


def extract_scgpt_297(meta, donor_ids, d_codes, kept, h5ad_path: Path, out_dir: Path):
    SCGPT_ROOT = Path("/cloud/cloud-ssd1/scgpt-quant-matrix")
    sys.path.insert(0, str(SCGPT_ROOT / "third_party" / "scGPT"))
    from scgpt.data_collator import DataCollator
    from scgpt.model import TransformerModel
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    from scgpt.utils import load_pretrained

    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device("cuda")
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

    adata = ad.read_h5ad(h5ad_path, backed="r")
    sym_col = "feature_name" if "feature_name" in adata.raw.var.columns else "original_gene_symbols"
    syms = [str(s) for s in adata.raw.var[sym_col]]
    kc, kv = [], []
    for j, s in enumerate(syms):
        if s in vocab:
            kc.append(j); kv.append(vocab[s])
        elif s.upper() in vocab:
            kc.append(j); kv.append(vocab[s.upper()])
    kc = np.array(kc, dtype=np.int64); kv = np.array(kv, dtype=np.int64)

    orig_sel = meta["orig_idx"].to_numpy(dtype=np.int64)[kept]
    ord_a = np.argsort(orig_sel); inv_a = np.argsort(ord_a)
    # Chunked sorted read of at most 2048 atlas rows per HDF5 slab from /dev/shm
    sorted_orig = orig_sel[ord_a]
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_orig // 2048)) + 1, len(sorted_orig)]
    chunks = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        part = sorted_orig[lo:hi]
        slab = adata.raw.X[int(part[0]):int(part[-1]) + 1]
        c_mat = sp.csr_matrix(slab[part - part[0]])[:, kc].tocsr()
        chunks.append(c_mat)
    mat_all = sp.vstack(chunks, format="csr")[inv_a].tocsr()
    adata.file.close()

    pad_id = vocab[configs["pad_token"]]
    cls_id = vocab["<cls>"]
    pad_val = configs["pad_value"]

    class DS(torch.utils.data.Dataset):
        def __len__(self): return mat_all.shape[0]
        def __getitem__(self, idx):
            st, ed = mat_all.indptr[idx], mat_all.indptr[idx + 1]
            cols = mat_all.indices[st:ed]; vals = mat_all.data[st:ed].astype(np.float32)
            return {"id": idx,
                    "genes": torch.from_numpy(np.insert(kv[cols], 0, cls_id)).long(),
                    "expressions": torch.from_numpy(np.insert(vals, 0, pad_val)).float()}

    collator = DataCollator(do_padding=True, pad_token_id=pad_id, pad_value=pad_val,
                            do_mlm=False, do_binning=True, max_length=512,
                            sampling=True, keep_first_n_tokens=1)
    torch.manual_seed(0); np.random.seed(0)
    loader = DataLoader(DS(), batch_size=128, sampler=SequentialSampler(DS()), collate_fn=collator, num_workers=0)

    n_cells = mat_all.shape[0]
    cls_embs = np.empty((n_cells, configs["embsize"]), dtype=np.float32)
    l12_497 = np.empty(n_cells, dtype=np.float32)
    l11_180 = np.empty(n_cells, dtype=np.float32)
    cur = [0, 0]

    def hk11(_m, inp):
        l11_180[cur[0]:cur[1]] = inp[0][:, 0, 180].detach().float().cpu().numpy()

    def hk12(_m, inp):
        l12_497[cur[0]:cur[1]] = inp[0][:, 0, 497].detach().float().cpu().numpy()

    h1 = model.transformer_encoder.layers[10].linear2.register_forward_pre_hook(hk11)
    h2 = model.transformer_encoder.layers[11].linear2.register_forward_pre_hook(hk12)
    try:
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                pos = 0
                for b in loader:
                    g = b["gene"].to(device, non_blocking=True)
                    e = b["expr"].to(device, non_blocking=True)
                    bs = g.shape[0]
                    cur[0], cur[1] = pos, pos + bs
                    enc = model._encode(g, e, src_key_padding_mask=g.eq(pad_id))
                    cls_embs[pos:pos + bs] = enc[:, 0, :].float().cpu().numpy()
                    pos += bs
    finally:
        h1.remove(); h2.remove()

    # Save 2-channel key endpoints CSV AND full 512-d embedding CSV!
    df_2ch = pd.DataFrame({"scgpt_L12_497": np.zeros(len(donor_ids)), "scgpt_L11_180": np.zeros(len(donor_ids))},
                          index=pd.Index(donor_ids, name="donor_id"))
    cnts = np.bincount(d_codes, minlength=len(donor_ids))
    s497 = np.zeros(len(donor_ids)); np.add.at(s497, d_codes, l12_497.astype(np.float64))
    s180 = np.zeros(len(donor_ids)); np.add.at(s180, d_codes, l11_180.astype(np.float64))
    df_2ch["scgpt_L12_497"] = s497 / cnts
    df_2ch["scgpt_L11_180"] = s180 / cnts
    df_2ch.reset_index().to_csv(out_dir / "scgpt_297donors_2peaks.csv", index=False)
    save_donor_csv(donor_ids, d_codes, cls_embs, "scgpt_cls", out_dir / "scgpt_297donors_cls512.csv")


def extract_pilot_ckpts_297(meta, donor_ids, d_codes, kept, ckpt_dirs, panel_dir: Path, weights_dir: Path, out_dir: Path):
    sys.path.insert(0, "/cloud/cloud-ssd1/paper2_cross_model_validation/code/expansion")
    import run_anchor_v6_and_500k_multiseed as eng

    vocab = pickle.load((weights_dir / "token_dictionary_gc104M.pkl").open("rb"))
    seqs = pickle.load((panel_dir / "hlca_eval_30k_tokens.pkl").open("rb"))
    ids_all, lens_all = eng._pack_panel(seqs, meta, vocab)
    ids_k = ids_all[kept]
    lens_k = lens_all[kept]
    vocab_size = max(vocab.values()) + 1
    device = torch.device("cuda")

    for tag, cdir in ckpt_dirs:
        cdir = Path(cdir)
        if not cdir.exists():
            continue
        for vname in eng.VARIANTS:
            cpath = cdir / f"ckpt_{vname}.pt"
            if not cpath.exists():
                continue
            ck = torch.load(cpath, map_location="cpu", weights_only=True)
            cfg = ck["config"]
            model = eng.Model(vocab_size, vname, np.zeros(vocab_size, dtype=np.float32),
                              float(cfg["softcap"]), d=int(cfg["d"]), ff=int(cfg["ff"]),
                              layers=int(cfg["layers"]), heads=int(cfg["heads"]),
                              max_len=int(cfg["max_len"])).to(device).eval()
            model.load_state_dict(ck["state_dict"], strict=True)
            w_rms = float(model.ln_f.weight.detach().float().pow(2).mean().sqrt())
            b_rms = float(model.ln_f.bias.detach().float().pow(2).mean().sqrt())
            print(f"[CKPT {tag}/{vname}] ln_f.weight_rms={w_rms:.5f} ln_f.bias_rms={b_rms:.5f}", flush=True)
            n_c = len(kept)
            e_cls = np.empty((n_c, int(cfg["d"])), dtype=np.float32)
            e_mean = np.empty((n_c, int(cfg["d"])), dtype=np.float32)
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                for lo in range(0, n_c, 128):
                    hi = min(lo + 128, n_c)
                    t = torch.as_tensor(ids_k[lo:hi].astype(np.int64), device=device)
                    l = torch.as_tensor(lens_k[lo:hi], device=device)
                    m = torch.arange(t.shape[1], device=device)[None, :] < l[:, None]
                    z = model.encode_cell(t, m)
                    e_cls[lo:hi] = z["cls"].float().cpu().numpy()
                    e_mean[lo:hi] = z["mean"].float().cpu().numpy()
            save_donor_csv(donor_ids, d_codes, e_cls, "cls", out_dir / f"{tag}_{vname}_297donors_cls.csv")
            save_donor_csv(donor_ids, d_codes, e_mean, "mean", out_dir / f"{tag}_{vname}_297donors_mean.csv")
            del model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-dir", type=Path, default=Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2"))
    ap.add_argument("--h5ad", type=Path, default=Path("/dev/shm/hlca_full.h5ad"))
    ap.add_argument("--weights-dir", type=Path, default=Path("/cloud/cloud-ssd1/geneformer/weights"))
    ap.add_argument("--out-dir", type=Path, default=Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results/donor297_subspace_matrices"))
    ap.add_argument("--skip-scgpt", action="store_true")
    ap.add_argument("--only-scgpt", action="store_true")
    ap.add_argument("--only-extra", action="store_true")
    ap.add_argument("--extra-ckpt-dir", action="append", default=[],
                    help="Repeatable tag=path pairs for additional checkpoint directories")
    args = ap.parse_args()

    meta, donor_ids, d_codes, kept = get_canonical_297_cells(args.panel_dir / "hlca_eval_30k_meta.parquet")
    if not args.skip_scgpt and not args.only_extra:
        extract_scgpt_297(meta, donor_ids, d_codes, kept, args.h5ad, args.out_dir)
    if args.only_scgpt:
        print("[SCGPT 297-DONOR MATRICES EXTRACTED]", flush=True)
        return
    ckpt_dirs = [] if args.only_extra else [
        ("r1_40k", "/cloud/cloud-ssd1/paper2_cross_model_validation/results/anchor_pilot_40k_3500s"),
        ("r2_150k", "/cloud/cloud-ssd1/paper2_cross_model_validation/results/anchor_evol_150k_12000s"),
    ]
    for item in args.extra_ckpt_dir:
        tag, p_str = item.split("=", 1)
        ckpt_dirs.append((tag.strip(), p_str.strip()))
    extract_pilot_ckpts_297(meta, donor_ids, d_codes, kept, ckpt_dirs, args.panel_dir, args.weights_dir, args.out_dir)
    print("[ALL 297-DONOR MATRICES EXTRACTED]", flush=True)


if __name__ == "__main__":
    main()
