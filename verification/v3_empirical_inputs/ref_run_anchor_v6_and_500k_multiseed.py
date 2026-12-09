#!/usr/bin/env python3
"""Step- and corruption-matched HLCA anchor pilot. Run --self-test on CPU.

Production uses the H4 cached panel and donor split. All six variants start
from the same backbone. A cell is one training example and a masked gene is
one cross-entropy observation. The depth bypass is a decoder-only nuisance
model. Correlation penalties use both pooled outputs of the corrupted training
forward; frozen probes use clean inputs. Quantization is simulated.
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import tempfile
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import torch.nn.functional as F

VARIANTS = ("V0_StdPreLN", "V1_VocabPrior", "V2_LogitDepthBypass",
            "V3_MidFFNCap", "V4_BypassPlusCap", "V5_AnchorFree",
            "V6_PairedThinning", "V7_VarPreservedDeconf")
QUANT_MODES = ("nvfp4_rot_off", "nvfp4_rot_on", "w4a16_g128")
POOLS = ("cls", "mean")
PROBE_CLASSES = ("Macrophage", "AT2", "Basal", "Multiciliated", "Fibroblast",
                 "EC_capillary", "Monocyte", "CD8_T", "CD4_T", "NK")


def _sim_quant(x, kind, rotation, levels, midpoints):
    # Tiled temporaries, but one global FP8 scale per entire NVFP4 operand.
    k = x.shape[-1]
    rows = x.reshape(-1, k)
    nv = kind.startswith("nvfp4")
    group = 16 if nv else 128
    tile = max(1, 262144 // k)
    rotate = kind == "nvfp4_rot_on" and k % 16 == 0

    def blocks(a):
        v = a.float()
        if rotate:
            v = (v.reshape(-1, 16) @ rotation).reshape(-1, k)
        if k % group:
            v = F.pad(v, (0, -k % group))
        return v.reshape(v.shape[0], -1, group)

    with torch.autocast(x.device.type, enabled=False):
        if nv:
            if rotate:
                peak = torch.stack([blocks(a).abs().amax() for a in rows.split(tile)]).amax()
            else:
                peak = torch.maximum(rows.amax().float(), -rows.amin().float())
            tensor_scale = peak.clamp_min(1e-8) / 448.
        out = torch.empty_like(rows)
        for i in range(0, len(rows), tile):
            a = blocks(rows[i:i + tile])
            peak = a.abs().amax(-1, keepdim=True)
            if nv:
                scale = (peak.clamp_min(1e-8) / 6.).clamp_min(1e-8)
                scale = ((scale / tensor_scale).clamp_max(448.).to(torch.float8_e4m3fn).float()
                         * tensor_scale).clamp_min(1e-8)
                norm = a / scale
                idx = torch.bucketize(norm.abs().contiguous(), midpoints)
                q = norm.sign() * levels[idx] * scale
            else:
                scale = (peak / 7.).clamp_min(1e-12)
                q = (a / scale).round().clamp(-7, 7) * scale
            out[i:i + tile] = q.flatten(1)[:, :k]
    return out.reshape_as(x)


class _PilotBlock(nn.Module):
    def __init__(self, d, ff, heads, cap):
        super().__init__()
        self.heads = heads
        self.cap = cap
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)
        self.gain = nn.Parameter(torch.tensor(0.5)) if cap is not None else None

    def forward(self, x, mask, linear):
        b, t, d = x.shape
        qkv = linear(self.qkv, self.ln1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = [a.transpose(1, 2) for a in qkv.unbind(2)]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + linear(self.proj, y.transpose(1, 2).reshape(b, t, d))
        h = F.gelu(linear(self.fc1, self.ln2(x)))
        if self.cap is not None:
            hf = h.float()
            normalized = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + 1e-6)
            h = (self.cap * (normalized / self.cap).tanh()).to(h.dtype)
        branch = linear(self.fc2, h)
        if self.gain is not None:
            branch = branch * self.gain
        return x + branch


class Model(nn.Module):
    def __init__(self, vocab, name, prior, softcap, d=256, ff=1024, layers=6, heads=4, max_len=512):
        super().__init__()
        variant = int(name.split("_")[0][1:])
        if variant not in range(8) or softcap <= 0 or d % heads:
            raise ValueError("Invalid architecture configuration")
        self.name = name
        cap = softcap if variant in (3, 4, 5, 6, 7) else None
        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(_PilotBlock(d, ff, heads, cap) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok_emb.weight
        # Initialize shared backbone BEFORE any variant-specific modules so all 6 backbones are bit-identical!
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        res_std = 0.02 / math.sqrt(2.0 * layers)
        for blk in self.blocks:
            nn.init.normal_(blk.qkv.weight, mean=0.0, std=0.02)
            nn.init.zeros_(blk.qkv.bias)
            nn.init.normal_(blk.fc1.weight, mean=0.0, std=0.02)
            nn.init.zeros_(blk.fc1.bias)
            nn.init.normal_(blk.proj.weight, mean=0.0, std=res_std)
            nn.init.zeros_(blk.proj.bias)
            nn.init.normal_(blk.fc2.weight, mean=0.0, std=res_std)
            nn.init.zeros_(blk.fc2.bias)
        self.b_vocab = (nn.Parameter(torch.as_tensor(prior, dtype=torch.float32).detach().clone())
                        if variant in (1, 2, 4, 5, 6, 7) else None)
        # A bias on the last linear cancels identically in phi(z) - phi(0).
        self.phi = (nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 4, bias=False))
                    if variant in (2, 4, 5, 6, 7) else None)
        self.W_depth = nn.Parameter(torch.zeros(4, vocab)) if self.phi is not None else None
        if self.phi is not None:
            nn.init.normal_(self.phi[0].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.phi[0].bias)
            nn.init.normal_(self.phi[2].weight, mean=0.0, std=0.02)
        pair = torch.tensor([[1., 1.], [1., -1.]])
        had = torch.kron(torch.kron(torch.kron(pair, pair), pair), pair) / 4.
        signs = torch.randint(0, 2, (16,), generator=torch.Generator().manual_seed(20261112),
                              dtype=torch.float32) * 2 - 1
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        self.register_buffer("_rot", had * signs, persistent=False)
        self.register_buffer("_levels", levels, persistent=False)
        self.register_buffer("_mids", .5 * (levels[1:] + levels[:-1]), persistent=False)
        self._weights = {}

    def encode_all(self, ids, mask, quant=None):
        if quant not in (None, "nvfp4_rot_off", "nvfp4_rot_on", "w4a16_g128"):
            raise ValueError(f"Unknown quantization {quant}")
        if quant and (self.training or torch.is_grad_enabled()):
            raise ValueError("Quantization simulation requires eval and no_grad")
        def linear(mod, a):
            if quant is None:
                return mod(a)
            w = mod.weight
            key = (quant, w._version, w.device, w.dtype)
            if mod not in self._weights or self._weights[mod][0] != key:
                self._weights[mod] = (key, _sim_quant(w, quant, self._rot, self._levels, self._mids))
            if quant.startswith("nvfp4"):
                a = _sim_quant(a, quant, self._rot, self._levels, self._mids)
            return F.linear(a, self._weights[mod][1], mod.bias)

        x = self.tok_emb(ids) + self.pos_emb(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x, mask, linear)
        return self.ln_f(x)

    @staticmethod
    def pool(x, mask):
        valid = mask[:, 1:, None]
        mean = (x[:, 1:] * valid).sum(1) / valid.sum(1).clamp_min(1)
        return {"cls": x[:, 0], "mean": mean}

    def encode_cell(self, ids, mask, quant=None):
        return self.pool(self.encode_all(ids, mask, quant), mask)

    def decode(self, x, selected, depth):
        batch, pos = selected.nonzero(as_tuple=True)
        logits = self.head(x[batch, pos])
        if self.b_vocab is not None:
            logits = logits + self.b_vocab.to(logits.dtype)
        if self.phi is not None:
            feat, origin = self.phi(torch.cat((depth, torch.zeros_like(depth)), 0)).chunk(2, 0)
            logits = logits + ((feat - origin) @ self.W_depth)[batch]
        return logits

    def forward_mlm(self, ids, mask, selected, depth):
        x = self.encode_all(ids, mask)
        return self.decode(x, selected, depth), self.pool(x, mask)


_PANEL_SPLIT_SEED = 20261205
_PANEL_SPLIT_DIGEST = "f8790a70347a92153029a20168302252a29eed35e4f48d7bb63fe8b0462f4518"


def _load_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def _split_h4_panel(meta):
    """Reproduce H4's categorical grouping order and first disease on labeled cells."""
    ct, l3 = meta["cell_type"], meta["ann_level_3"]
    labels = np.select(
        [ct.eq("CD8-positive, alpha-beta T cell"), ct.eq("CD4-positive, alpha-beta T cell"),
         ct.eq("natural killer cell") | l3.eq("Innate lymphoid cell NK"),
         *(l3.eq(value) for value in ("Macrophages", "AT2", "Basal", "Multiciliated lineage",
                                      "Fibroblasts", "EC capillary", "Monocytes"))],
        [7, 8, 9, 0, 1, 2, 3, 4, 5, 6], default=-1)
    labeled = meta.loc[labels >= 0]
    first = labeled.groupby("donor_id", observed=True)["disease"].first().reset_index()
    rng = np.random.default_rng(_PANEL_SPLIT_SEED)
    train, test = set(), set()
    for _, group in first.groupby("disease", observed=True):
        donors = list(group["donor_id"].values)
        rng.shuffle(donors)
        cut = len(donors) // 2
        train.update(donors[:cut])
        test.update(donors[cut:])
    tr = np.flatnonzero((labels >= 0) & meta["donor_id"].isin(train))
    te = np.flatnonzero((labels >= 0) & meta["donor_id"].isin(test))
    if train & test or (len(train), len(test), len(tr), len(te)) != (218, 230, 11414, 12098):
        raise ValueError("Input panel does not reproduce the H3/H4 donor split and cell counts")
    members = sorted((str(d), "test" if d in test else "train") for d in train | test)
    identity = json.dumps(members, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(identity).hexdigest() != _PANEL_SPLIT_DIGEST:
        raise ValueError("H3/H4 donor split membership differs from the frozen panel")
    return labels, tr, te, test


def _geneformer_symbols(args, vocab):
    filename = "gene_name_id_dict_gc104M.pkl"
    override = getattr(args, "gene_symbols", None)
    if override is not None:
        path = Path(override)
    elif (args.weights_dir / filename).is_file():
        path = args.weights_dir / filename
    else:
        staging = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/staging")
        paths = sorted(staging.glob(f"ctheodoris*/*/geneformer/{filename}"))
        if not paths:
            raise FileNotFoundError(f"Missing Geneformer {filename} in {args.weights_dir} and {staging}")
        path = paths[0]
    name_to_ens = _load_pickle(path)
    gene_ids = {int(t) for ens, t in vocab.items() if not str(ens).startswith("<")}
    special = {int(t) for ens, t in vocab.items() if str(ens).startswith("<")}
    if gene_ids & special:
        raise ValueError("Gene and special token IDs overlap")
    symbols, ribo = {}, set()
    for symbol, ens in name_to_ens.items():
        if ens in vocab and vocab[ens] in gene_ids:
            token = int(vocab[ens])
            symbols.setdefault(token, str(symbol))
            if str(symbol).upper().startswith(("RPL", "RPS")):
                ribo.add(token)
                symbols[token] = str(symbol)
    if not ribo or not gene_ids - ribo:
        raise ValueError("Geneformer name-to-Ensembl map failed the ribosomal gene check")
    return symbols, np.array(sorted(gene_ids)), np.array(sorted(ribo)), np.array(sorted(special))


def _pack_panel(sequences, meta, vocab):
    if isinstance(sequences, dict):
        sequences = sequences["tokens"]
    seq_len = meta["seq_len"].to_numpy()
    if len(sequences) != len(meta) or not np.array_equal([len(s) for s in sequences], seq_len):
        raise ValueError("Panel token file and metadata have different sequence lengths or order")
    size = max(vocab.values()) + 1
    valid = np.zeros(size, dtype=bool)
    valid[list(vocab.values())] = True
    ids = np.full((len(meta), 512), vocab["<pad>"], dtype=np.int32)
    for i, seq in enumerate(sequences):
        seq = np.asarray(seq)
        if (seq.ndim != 1 or seq.dtype.kind not in "iu" or len(seq) < 2 or seq[0] != vocab["<cls>"]
                or seq[-1] != vocab["<eos>"] or seq.min() < 0 or seq.max() >= size
                or not valid[seq].all()):
            raise ValueError(f"Invalid Geneformer panel sequence at row {i}")
        ids[i, :min(len(seq), 512)] = seq[:512]
    return ids, np.minimum(seq_len, 512).astype(np.int64)


def _tokenize_hlca(rows, raw_matrix, columns, token_ids, medians, cls_id, pad_id, eos_id, *, depth_only=False):
    from scipy.sparse import csr_matrix

    depth = np.empty(len(rows), dtype=np.int32)
    dtype = np.uint16 if max(int(token_ids.max()), cls_id, pad_id, eos_id) <= 65535 else np.int32
    tokens = None if depth_only else np.full((len(rows), 512), pad_id, dtype=dtype)
    if tokens is not None:
        tokens[:, 0] = cls_id
    # Read sequential slabs of at most 2048 atlas rows to avoid one HDF5 read per sampled cell.
    boundaries = np.r_[0, np.flatnonzero(np.diff(rows // 2048)) + 1, len(rows)]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        part = rows[lo:hi]
        slab = raw_matrix[int(part[0]):int(part[-1]) + 1]
        counts = csr_matrix(slab[part - part[0]])
        # Exclude sparse explicit zeros from detected-gene counts.
        counts.eliminate_zeros()
        selected = counts[:, columns].tocsr()
        if not np.isfinite(selected.data).all() or (selected.data < 0).any():
            raise ValueError("Raw matched counts must be finite and nonnegative")
        depth[lo:lo + len(part)] = np.diff(selected.indptr) + 1
        if tokens is None:
            continue
        append_eos = np.flatnonzero(depth[lo:hi] < 512)
        tokens[lo + append_eos, depth[lo + append_eos]] = eos_id
        totals = np.asarray(counts.sum(axis=1)).ravel()
        for j, total in enumerate(totals):
            start, end = selected.indptr[j:j + 2]
            if end == start:
                continue
            cols = selected.indices[start:end]
            ranks = (selected.data[start:end].astype(np.float32) / float(total)) * 10000.0 / medians[cols]
            # Match the frozen H1 panel's tie rule, including ties at rank 511.
            order = np.argsort(-ranks, kind="mergesort")[:511]
            tokens[lo + j, 1:1 + len(order)] = token_ids[cols[order]]
    return tokens, depth


def _file_identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def _read_or_tokenize(args, adata, panel_rows, panel_tokens, test_donors, vocabulary, medians, source_paths):
    obs = adata.obs
    allowed = (obs["suspension_type"].eq("cell") & obs["ann_level_1"].notna()
               & obs["ann_level_1"].ne("Unknown") & obs["donor_id"].notna()
               & ~obs["donor_id"].isin(test_donors)).to_numpy(dtype=bool, copy=True)
    allowed[panel_rows] = False
    eligible = np.flatnonzero(allowed)
    if not 1024 < args.n_cells <= len(eligible):
        raise ValueError(f"--n-cells must exceed 1024 and fit the {len(eligible):,} eligible cells")
    rng = np.random.default_rng(args.seed + 100)
    sorted_rows = np.sort(rng.choice(eligible, args.n_cells, replace=False))
    permutation = rng.permutation(args.n_cells)
    chosen = sorted_rows[permutation]
    signature = json.dumps({
        "version": 3, "format": "H1 stable gene ranks; CLS + ranked genes + EOS when it fits",
        "sources": [_file_identity(p) for p in source_paths],
        "probe_split_seed": _PANEL_SPLIT_SEED, "seed": args.seed, "n_cells": args.n_cells,
        "sample_sha256": hashlib.sha256(chosen.astype("<i8").tobytes()).hexdigest(),
        "panel_order_sha256": hashlib.sha256(panel_rows.astype("<i8").tobytes()).hexdigest(),
    }, sort_keys=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir / f"hlca_seed{args.seed}_n{args.n_cells}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["signature"].item()) == signature:
                tokens, raw, panel_raw = (data[k] for k in ("tokens", "raw", "panel_raw"))
                if (tokens.shape != (args.n_cells, 512) or raw.shape != (args.n_cells,)
                        or panel_raw.shape != panel_rows.shape or (raw < 1).any()
                        or (panel_raw < 1).any() or not np.all(tokens[:, 0] == vocabulary["<cls>"])):
                    raise ValueError(f"Invalid arrays in token cache {cache}")
                print(f"Reused {cache}", flush=True)
                return {"tokens": tokens, "raw": raw, "lens": np.minimum(raw + 1, 512)}, panel_raw
    matched = [(j, vocabulary[ens], float(medians[ens]))
               for j, ens in enumerate(adata.raw.var_names)
               if ens in vocabulary and ens in medians and np.isfinite(medians[ens]) and medians[ens] > 0]
    if not matched:
        raise ValueError("No raw HLCA genes match the Geneformer vocabulary and median dictionary")
    cols, ids, scales = zip(*matched)
    shared = (adata.raw.X, np.asarray(cols), np.asarray(ids), np.array(scales, np.float32),
              vocabulary["<cls>"], vocabulary["<pad>"], vocabulary["<eos>"])
    # Test the entire rank/median/vocabulary convention before tokenizing a corpus.
    sample = np.random.default_rng(2026).choice(len(panel_rows), min(32, len(panel_rows)), replace=False)
    sample = sample[np.argsort(panel_rows[sample])]
    reconstructed, _ = _tokenize_hlca(panel_rows[sample], *shared)
    disagree = np.any(reconstructed != panel_tokens[sample], axis=1)
    if disagree.any():
        raise ValueError(f"Frozen panel token replay failed at orig_idx {panel_rows[sample[disagree]].tolist()}")
    print(f"Tokenizing {args.n_cells:,} donor-filtered lung cells", flush=True)
    token_matrix, raw = _tokenize_hlca(sorted_rows, *shared)
    tokens, raw = token_matrix[permutation], raw[permutation]
    del token_matrix
    panel_order = np.argsort(panel_rows)
    _, sorted_depths = _tokenize_hlca(panel_rows[panel_order], *shared, depth_only=True)
    panel_raw = np.empty_like(sorted_depths)
    panel_raw[panel_order] = sorted_depths
    handle = tempfile.NamedTemporaryFile(suffix=".npz", dir=args.cache_dir, delete=False)
    try:
        with handle:
            np.savez(handle, signature=signature, tokens=tokens, raw=raw, panel_raw=panel_raw)
        os.replace(handle.name, cache)
    finally:
        Path(handle.name).unlink(missing_ok=True)
    return {"tokens": tokens, "raw": raw, "lens": np.minimum(raw + 1, 512)}, panel_raw


def load_real(args):
    """Both the training corpus and the frozen panel preserve a trailing EOS whenever it fits."""
    import anndata as ad

    meta_path = args.panel_dir / "hlca_eval_30k_meta.parquet"
    sequences_path = args.panel_dir / "hlca_eval_30k_tokens.pkl"
    vocab_path = args.weights_dir / "token_dictionary_gc104M.pkl"
    medians_path = args.weights_dir / "gene_median_dictionary_gc104M.pkl"
    meta = pd.read_parquet(meta_path).reset_index(drop=True)
    vocab = _load_pickle(vocab_path)
    medians = _load_pickle(medians_path)
    if len(meta) != 35649 or not meta["orig_idx"].is_unique or meta["orig_idx"].dtype.kind not in "iu":
        raise ValueError("Expected 35,649 unique integer original panel rows")
    ids, lens = _pack_panel(_load_pickle(sequences_path), meta, vocab)
    symbols, genes, ribo, special = _geneformer_symbols(args, vocab)
    orig = meta["orig_idx"].to_numpy(dtype=np.int64)
    adata = ad.read_h5ad(args.h5ad, backed="r")
    try:
        if adata.raw is None or orig.min() < 0 or orig.max() >= adata.n_obs:
            raise ValueError("H5AD raw count layer or panel indices are incompatible")
        rows = adata.obs.iloc[orig].reset_index(drop=True)
        for field in ("donor_id", "study", "disease", "lung_condition", "cell_type", "ann_level_3"):
            if field not in meta:
                meta[field] = rows[field]
            elif field in rows:
                lhs = meta[field].astype(object).where(meta[field].notna(), "<NA>").astype(str).to_numpy()
                rhs = rows[field].astype(object).where(rows[field].notna(), "<NA>").astype(str).to_numpy()
                if not np.array_equal(lhs, rhs):
                    raise ValueError(f"Metadata/H5AD row mismatch in {field}")
        if meta[["donor_id", "study", "disease", "lung_condition"]].isna().any().any():
            raise ValueError("Missing donor identity, study, disease or lung_condition")
        if not np.isfinite(meta[["seq_len", "fib_count"]].to_numpy(dtype=float)).all():
            raise ValueError("Missing or nonfinite panel covariates")
        labels, train, test, test_donors = _split_h4_panel(meta)
        sources = [args.h5ad, meta_path, sequences_path, vocab_path, medians_path]
        corpus, raw = _read_or_tokenize(args, adata, orig, ids, test_donors, vocab, medians, sources)
    finally:
        adata.file.close()
    # H1 cache uses CLS + genes (up to 2046) + EOS. True depth uses CLS + all matched genes.
    if not np.array_equal(np.minimum(raw + 1, 2048), meta["seq_len"].to_numpy()):
        raise ValueError("Raw H5AD detected-gene counts disagree with the frozen panel sequence lengths")
    panel = dict(tokens=ids, lens=lens, raw=raw, meta=meta, train_idx=train, test_idx=test,
                 labels=labels, cls_id=int(vocab["<cls>"]), pad_id=int(vocab["<pad>"]),
                 mask_id=int(vocab["<mask>"]), vocab_size=int(max(vocab.values()) + 1),
                 symbols=symbols, gene_ids=genes, ribo_ids=ribo, special_ids=special)
    return corpus, panel


def _defined(x):
    return float(x) if np.isfinite(x) else None


def _finite_median(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else None


def _channel_spearman(values, target):
    """One rank correlation per column; tied ranks averaged, constants undefined."""
    x = stats.rankdata(values, axis=0).astype(np.float64)
    y = stats.rankdata(target).astype(np.float64)
    x -= x.mean(axis=0)
    y -= y.mean()
    denom = np.sqrt((x * x).sum(axis=0) * np.dot(y, y))
    return np.divide(y @ x, denom, out=np.full_like(denom, np.nan), where=denom > 0)


def _anchor_layer(values, block, layer, probe_direction, seq_len, raw_depth):
    # The 500k audit uses |mean(h)|, not mean(|h|). This measures a persistent
    # offset; the sign of a fluctuating channel may cancel across cells.
    values = values.astype(np.float64)
    magnitude = np.abs(values.mean(axis=0))
    top = np.argsort(-magnitude, kind="stable")[:10]
    peak = int(top[0])
    maximum = float(magnitude[peak])
    med, avg = float(np.median(magnitude)), float(magnitude.mean())
    weight = block.fc2.weight.detach().float().cpu().numpy()
    gain = float(block.gain.detach()) if block.gain is not None else 1.0
    contribution = np.abs(probe_direction @ weight * gain) * magnitude
    energy = np.dot(contribution, contribution)
    result = {
        "layer": layer, "channel": peak, "top1_abs": maximum,
        "iso": maximum / avg if avg > 0 else None,
        "top1_over_med": maximum / med if med > 0 else None,
        "cv": float(values[:, peak].std() / maximum) if maximum > 0 else None,
        "M_eff": float(contribution.sum() ** 2 / energy) if energy > 0 else None,
        "top10_channels": top.tolist(), "gain": gain,
    }
    for name, target in (("depth", seq_len), ("raw_depth", raw_depth)):
        rho = _channel_spearman(values, target)
        finite = np.flatnonzero(np.isfinite(rho))
        best = int(finite[np.argmax(np.abs(rho[finite]))]) if len(finite) else None
        result[f"rho_{name}"] = _defined(rho[peak])
        result[f"abs_rho_{name}"] = _defined(abs(rho[peak]))
        result[f"top10_median_abs_rho_{name}"] = _finite_median(np.abs(rho[top]))
        result[f"max_abs_rho_{name}"] = float(abs(rho[best])) if best is not None else None
        result[f"max_abs_rho_{name}_channel"] = best
        result[f"n_estimable_rho_{name}"] = len(finite)
    return result


def _gene_panel_frequency(panel, vocab):
    genes = np.unique(np.asarray(panel["gene_ids"], dtype=np.int64))
    ribo = np.unique(np.asarray(panel["ribo_ids"], dtype=np.int64))
    if not len(genes) or genes[0] < 0 or genes[-1] >= vocab or not np.isin(ribo, genes).all():
        raise ValueError("Invalid gene/ribosomal token IDs in audit vocabulary.")
    is_gene = np.zeros(vocab, dtype=bool)
    is_gene[genes] = True
    freq = np.zeros(vocab, dtype=np.float64)
    for seq, length in zip(panel["tokens"], panel["lens"]):
        seq = seq[:min(int(length), 512)]
        freq[np.unique(seq[is_gene[seq]][:200])] += 1
    return freq / len(panel["tokens"]), is_gene, genes, ribo


@torch.inference_mode()
def anchor_audit(model, panel, probe_dirs, device, batch_size, *, synthetic=False):
    """FP32 reference audit with cell-weighted signed offsets at each fc2 input."""
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("The FP32 anchor audit requires FP32 master parameters.")
    model.eval()
    tokens = panel["tokens"]
    if not synthetic and len(tokens) < 256:
        raise ValueError("The reference audit needs 256 distinct panel cells.")
    rng = np.random.default_rng(2026)
    chosen = np.sort(rng.choice(len(tokens), min(256, len(tokens)), replace=False))
    ids = torch.as_tensor(tokens[chosen].astype(np.int64), device=device)
    lengths = np.asarray(panel["lens"])[chosen]
    mask = torch.arange(ids.shape[1], device=device) < torch.as_tensor(lengths, device=device)[:, None]
    depth = panel["meta"]["seq_len"].to_numpy()[chosen]
    raw = np.asarray(panel["raw"])[chosen]
    layers = {readout: [[] for _ in model.blocks] for readout in ("cls", "mean")}
    batch_size = min(batch_size, 32)

    def capture(i):
        def hook(_mod, args):
            h = args[0]
            mean = torch.bmm(gene_weights[:, None, :], h)[:, 0]
            layers["cls"][i].append(h[:, 0].detach().cpu().numpy())
            layers["mean"][i].append(mean.detach().cpu().numpy())
        return hook

    with torch.autocast(torch.device(device).type, enabled=False), ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            stack.enter_context(block.fc2.register_forward_pre_hook(capture(i)))
        for lo in range(0, len(ids), batch_size):
            valid = mask[lo:lo + batch_size]
            gene_weights = valid.float()
            gene_weights[:, 0] = 0
            gene_weights /= gene_weights.sum(dim=1, keepdim=True).clamp_min(1)
            model.encode_all(ids[lo:lo + batch_size], valid)

    info = {}
    for readout, by_layer in layers.items():
        info[readout] = [
            _anchor_layer(np.concatenate(rows), block, i + 1, probe_dirs[readout], depth, raw)
            for i, (rows, block) in enumerate(zip(by_layer, model.blocks))
        ]

    peak = max(info["cls"], key=lambda row: row["top1_abs"])
    peak_module = model.blocks[peak["layer"] - 1].fc2
    peak_channel = peak["channel"]
    freq, is_gene, genes, ribo = _gene_panel_frequency(panel, model.head.out_features)
    nonribo = np.setdiff1d(genes, ribo)

    # The reference uses gene position 5. For very short cells, mask the last
    # available gene before position 5, or the first later gene. CLS-only
    # cells still contribute to the CLS audit.
    positions = []
    for seq, length in zip(tokens[chosen], lengths):
        valid_positions = np.flatnonzero(is_gene[seq[:length]])
        before = valid_positions[valid_positions <= 5]
        positions.append(before[-1] if len(before) else (valid_positions[0] if len(valid_positions) else -1))
    positions = torch.tensor(positions, dtype=torch.long, device=device)
    has_gene = positions >= 0
    masked_ids = ids[has_gene].clone()
    m_pos = positions[has_gene]
    masked_ids[torch.arange(len(m_pos), device=device), m_pos] = panel["mask_id"]

    def mean_logits(cell_ids, valid, pos, ch=None, all_tokens=False):
        if len(cell_ids) == 0:
            return None
        def clamp(_mod, args):
            h = args[0].clone()
            if all_tokens:
                h[:, :, ch] = 0
            else:
                h[:, 0, ch] = 0
            return (h, *args[1:])
        total = np.zeros(model.head.out_features, dtype=np.float64)
        with torch.autocast(torch.device(device).type, enabled=False), ExitStack() as stack:
            if ch is not None:
                stack.enter_context(peak_module.register_forward_pre_hook(clamp))
            for lo in range(0, len(cell_ids), batch_size):
                h = model.encode_all(cell_ids[lo:lo + batch_size], valid[lo:lo + batch_size])
                selected = h[torch.arange(len(h), device=device), pos[lo:lo + len(h)]]
                total += model.head(selected).cpu().numpy().sum(0, dtype=np.float64)
        return total / len(cell_ids)

    control_ids = rng.choice(np.delete(np.arange(peak_module.in_features), peak_channel),
                             size=min(10, peak_module.in_features - 1), replace=False)
    causal = {"peak_layer": peak["layer"], "peak_channel": peak_channel,
              "n_genes": len(genes), "n_ribosomal_genes": len(ribo),
              "n_mask_cells": len(m_pos), "n_mask_at_position_5": int((m_pos == 5).sum()),
              "random_control_channels": control_ids.tolist()}
    def corr_freq(delta):
        if np.ptp(delta[genes]) == 0 or np.ptp(freq[genes]) == 0:
            return None, None
        test = stats.spearmanr(delta[genes], freq[genes])
        return _defined(test.statistic), _defined(test.pvalue)
    for key, src, valid, pos, all_tokens in (
        ("cls", ids, mask, torch.zeros_like(positions), False),
        ("msk", masked_ids, mask[has_gene], m_pos, True),
    ):
        base = mean_logits(src, valid, pos)
        rho, p, med, rp = None, None, None, None
        controls = []
        if base is not None:
            delta = base - mean_logits(src, valid, pos, peak_channel, all_tokens)
            rho, p = corr_freq(delta)
            if len(ribo) and len(nonribo):
                med = float(np.median(delta[ribo]) - np.median(delta[nonribo]))
                rp = float(stats.mannwhitneyu(delta[ribo], delta[nonribo], alternative="two-sided").pvalue)
            for ch in control_ids:
                shifted = base - mean_logits(src, valid, pos, int(ch), all_tokens)
                controls.append(corr_freq(shifted)[0])
        causal.update({f"{key}_rho_freq": rho, f"{key}_p_freq": p,
                       f"ribo_{key}_med_diff": med, f"ribo_{key}_p": rp,
                       f"rand10_{key}_rho": controls})
    return {
        "n_cells": len(chosen), "selection_seed": 2026, "panel_positions": chosen.tolist(),
        "amplitude": "abs(mean signed fc2 input across cells)",
        "depth": "rho_depth uses panel seq_len; rho_raw_depth uses matched untruncated length",
        "M_eff_definition": "Participation ratio of abs((probe_direction @ gain*W2) * mean_h); direct residual projection",
        "frequency": "Fraction of panel cells with gene in first 200 gene positions among first 512 tokens",
        "causal_delta": "pure tied-head logits, original minus clamped; CLS-only and all-token MASK interventions",
        "all_layers": info["cls"], "peak": peak, "l6": info["cls"][-1],
        "mean_pool_layers": info["mean"], "mean_pool_peak": max(info["mean"], key=lambda r: r["top1_abs"]),
        "mean_pool_l6": info["mean"][-1], "causal": causal,
    }


def _adjusted_disease_fit(disease, log_depth, study, y):
    """Classical two-sided partial t test; rank-deficient nuisance columns allowed."""
    n = len(y)
    factors = pd.get_dummies(pd.Series(study), dtype=float, drop_first=True).to_numpy()
    nuisance = np.column_stack([np.ones(n), log_depth, factors])
    design = np.column_stack([nuisance, disease])
    rank = np.linalg.matrix_rank(design) if n else 0
    df = n - rank
    pvals = np.full(y.shape[1], np.nan)
    betas = np.full_like(pvals, np.nan)
    if df > 0 and rank > np.linalg.matrix_rank(nuisance):
        # Frisch-Waugh-Lovell; use the full model residual df, not n-2.
        d_res = disease - nuisance @ np.linalg.lstsq(nuisance, disease, rcond=None)[0]
        ss_d = np.dot(d_res, d_res)
        betas = d_res @ y / ss_d
        residuals = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        se = np.sqrt((residuals ** 2).sum(0) / (df * ss_d))
        good = (np.ptp(y, axis=0) > 0) & (se > 0)
        pvals[good] = 2 * stats.t.sf(np.abs(betas[good] / se[good]), df)
        betas[~good] = np.nan
    return {"n_donors": n, "n_ipf": int(disease.sum()), "rank": int(rank), "df_resid": int(df),
            "p": [_defined(p) for p in pvals], "beta": [_defined(b) for b in betas]}


def clinical_audit(meta, activations, *, synthetic=False):
    """One donor, one vote; select top channels once before the four study deletions."""
    fields = ["donor_id", "disease", "lung_condition", "study", "seq_len", "fib_count"]
    if not set(fields).issubset(meta.columns) or meta[fields].isna().any().any():
        raise ValueError(f"Strict IPF audit requires complete panel columns {fields}")
    if len(meta) != len(activations) or activations.ndim != 2:
        raise ValueError("One L6 activation vector required for each panel row in original order.")
    frame = meta[fields].copy().reset_index(drop=True)
    frame["donor_id"] = frame["donor_id"].astype(str)
    frame["study"] = frame["study"].astype(str)
    grouped = frame.groupby("donor_id", observed=True, sort=True)
    # Select first metadata before filtering either donors or cells.
    first = grouped[["disease", "lung_condition", "study"]].first()
    case, control = first.lung_condition.eq("IPF"), first.disease.eq("normal")
    if (case & control).any():
        raise ValueError("A donor's first metadata labels it both strict IPF and normal.")
    donors = first[case | control]
    d = case.loc[donors.index].to_numpy(dtype=np.float64)
    studies = donors.study.to_numpy()
    ipf_studies = sorted(set(studies[d == 1]))
    payload = json.dumps([(str(i), int(v)) for i, v in zip(donors.index, d)],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    counts = (int(d.sum()), int((d == 0).sum()), len(ipf_studies))
    if not synthetic and (counts != (52, 245, 4) or
                          digest != "5fd328b506c2e83cb6f262cef5d2db74040b073fb4a1b77f6a70ac542eb68f76"):
        raise ValueError(f"Canonical IPF cohort mismatch: counts={counts}, membership SHA256={digest}")
    if min(counts) < 1:
        raise ValueError("The cohort must contain both IPF and normal donors.")
    donor_indices = donors.index.get_indexer(frame.donor_id)
    kept = donor_indices >= 0
    if not synthetic and kept.sum() != 23596:
        raise ValueError(f"Canonical IPF donor cell count mismatch: {kept.sum()}")
    if not np.isfinite(activations).all() or not np.isfinite(frame[["seq_len", "fib_count"]]).all().all():
        raise ValueError("Nonfinite donor input.")
    means = np.zeros((len(donors), activations.shape[1]), dtype=np.float64)
    np.add.at(means, donor_indices[kept], activations[kept])
    means /= np.bincount(donor_indices[kept], minlength=len(donors))[:, None]
    cov = grouped[["seq_len", "fib_count"]].mean().loc[donors.index]
    log_depth = np.log1p(cov.seq_len.to_numpy())
    p = stats.mannwhitneyu(means[d == 1], means[d == 0], axis=0,
                           alternative="two-sided", method="asymptotic").pvalue
    order = np.argsort(p, kind="stable")
    # BH discoveries at q<0.05 including every measured L6 channel.
    ranked_q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    top = order[:10]
    y = means[:, top]
    seq_rho = _channel_spearman(y, cov.seq_len.to_numpy())
    fib_rho = _channel_spearman(y, cov.fib_count.to_numpy())
    med_seq, med_fib = _finite_median(abs(seq_rho)), _finite_median(abs(fib_rho))
    full = _adjusted_disease_fit(d, log_depth, studies, y)
    folds = {}
    for held in ipf_studies:
        excluded = frame.loc[frame.study.eq(held), "donor_id"].unique()
        keep = ~donors.index.isin(excluded)
        folds[held] = _adjusted_disease_fit(d[keep], log_depth[keep], studies[keep], y[keep])
    channels = []
    for j, ch in enumerate(top):
        ps = [fold["p"][j] for fold in folds.values()]
        n_pass = sum(v is not None and v < 0.05 for v in ps)
        n_unknown = ps.count(None)
        passed_full = full["p"][j] < 0.05 if full["p"][j] is not None else None
        if passed_full is False or n_pass + n_unknown < 3:
            joint = False
        elif passed_full is True and n_pass >= 3:
            joint = True
        else:
            joint = None
        same_sign = sum(f["p"][j] is not None and f["p"][j] < .05 and
                        np.sign(f["beta"][j]) == np.sign(full["beta"][j])
                        for f in folds.values()) if passed_full is True else 0
        channels.append({"channel": int(ch), "univariate_p": float(p[ch]),
                         "univariate_q": min(1.0, float(ranked_q[j])),
                         "rho_seqlen": _defined(seq_rho[j]), "rho_fib": _defined(fib_rho[j]),
                         "full_ols_p": full["p"][j], "full_ols_beta": full["beta"][j],
                         "loso_p_lt_05": n_pass, "loso_estimable": len(ps) - n_unknown,
                         "survives_ols": passed_full, "survives_ols_and_loso": joint,
                         "n_sign_concordant_loso_hits_if_full_significant": int(same_sign)
                         if passed_full is not None else None})
    def count_survivors(key):
        values = [c[key] for c in channels]
        return sum(values) if None not in values else None
    return {
        "n_donors": len(donors), "n_ipf": counts[0], "n_normal": counts[1], "n_cells": int(kept.sum()),
        "membership_sha256": digest, "ipf_studies": ipf_studies,
        "fdr05_neurons": int((ranked_q < 0.05).sum()), "best_p": float(p[top[0]]),
        "top10_median_abs_rho_seqlen": med_seq, "top10_median_abs_rho_fib": med_fib,
        "purity_ratio": med_fib / (med_seq + 0.05) if None not in (med_seq, med_fib) else None,
        "ols_survivors": count_survivors("survives_ols"),
        "loso_survivors": count_survivors("survives_ols_and_loso"),
        "analysis": "L6 donor-mean activation ~ IPF + log1p(donor mean panel seq_len) + first study fixed effects",
        "survival_rule": "Full two-sided p<0.05 and p<0.05 in at least three of four strict IPF study deletions",
        "top10_channels": channels, "full_fit": full, "loso_fits": folds,
    }


def prepare_corpus(corpus, panel, n_val):
    tokens, lens = corpus["tokens"], corpus["lens"]
    if len(tokens) <= n_val or n_val < 1:
        raise ValueError("Training and validation both require cells")
    raw = np.log1p(np.column_stack([corpus["raw"], lens]).astype(np.float64))
    mu, sd = raw[n_val:].mean(0), raw[n_val:].std(0)
    sd = np.where(sd > 1e-6, sd, 1.)
    corpus["depth"] = ((raw - mu) / sd).astype(np.float32)
    # Count eligible, visible training targets only. No panel or validation
    # gene counts enter the prior. Chunk to bound host working memory.
    counts = np.zeros(panel["vocab_size"], dtype=np.int64)
    positions = np.arange(tokens.shape[1])
    for lo in range(n_val, len(tokens), 4096):
        chunk = tokens[lo:lo + 4096]
        valid = positions < lens[lo:lo + len(chunk), None]
        counts += np.bincount(chunk[valid].astype(np.int64), minlength=len(counts))
    counts[panel["special_ids"]] = 0
    if counts.sum() == 0:
        raise ValueError("Corpus has no eligible masked genes")
    logp = np.log(counts / counts.sum() + 1e-8)
    return torch.from_numpy((logp - logp.mean()).astype(np.float32)), {
        "n_val": n_val, "n_train": len(tokens) - n_val, "depth_mean": mu.tolist(),
        "depth_scale": sd.tolist(), "n_train_gene_tokens": int(counts.sum())}


def subspace_ridge_r2(z, depth, alpha=0.1):
    """Differentiable dual-kernel Ridge R^2 measuring joint linear predictability of depth from full representation subspace."""
    zf = z.float()
    zf = (zf - zf.mean(0, keepdim=True)) / (zf.std(0, unbiased=False, keepdim=True) + 1e-5)
    df = depth.float()
    df = df - df.mean(0, keepdim=True)
    d_norm = df.norm(dim=0, keepdim=True).clamp_min(1e-6)
    u = df / d_norm  # (B, M), unit-norm centered columns
    b, p = zf.shape
    k_mat = (zf @ zf.T) / float(p)
    eye = torch.eye(b, device=zf.device, dtype=torch.float32)
    sol = torch.linalg.solve(k_mat + alpha * eye, u)
    # Trace(u^T K (K + alpha I)^{-1} u) / M in [0, 1)
    r2 = (u * (k_mat @ sol)).sum(dim=0).mean()
    return r2


def paired_rank_thinning(ids, valid, special, pad_id, generator, keep_low=0.35, keep_high=0.75):
    """Vectorized order-preserving rank subsampling simulating shallow library depth on the SAME cell."""
    b, t = ids.shape
    is_cls = torch.zeros_like(valid)
    is_cls[:, 0] = valid[:, 0]
    is_gene = valid & (~special[ids])
    is_other_spec = valid & special[ids] & (~is_cls)
    rates = torch.empty((b, 1), device=ids.device, dtype=torch.float32).uniform_(keep_low, keep_high, generator=generator)
    keep_gene = is_gene & (torch.rand((b, t), device=ids.device, generator=generator) < rates)
    first_pos = is_gene.float().argmax(dim=1, keepdim=True)
    fallback = torch.zeros_like(is_gene).scatter_(1, first_pos, True) & is_gene
    keep_gene = torch.where(keep_gene.any(dim=1, keepdim=True), keep_gene, fallback)
    keep = is_cls | keep_gene | is_other_spec
    pos_idx = torch.arange(t, device=ids.device)[None, :].expand(b, t)
    sort_key = torch.where(keep, pos_idx, pos_idx + t + 100)
    perm = torch.argsort(sort_key, dim=1)
    valid_thin = torch.gather(keep, 1, perm)
    ids_thin = torch.where(valid_thin, torch.gather(ids, 1, perm), torch.full_like(ids, pad_id))
    return ids_thin, valid_thin


def paired_thinning_loss(clean_readouts, thin_readouts, clean_h6=None, thin_h6=None):
    """Self-supervised same-cell thinning invariance: preserves inter-lineage size biology while nulling technical depth drift."""
    terms = []
    for p in POOLS:
        zc = F.normalize(clean_readouts[p].float(), dim=-1, eps=1e-6)
        zt = F.normalize(thin_readouts[p].float(), dim=-1, eps=1e-6)
        terms.append((1.0 - (zc * zt).sum(dim=-1)).mean())
    if clean_h6 is not None and thin_h6 is not None:
        for p in POOLS:
            hc, ht = clean_h6[p].float(), thin_h6[p].float()
            denom = 0.5 * (hc.pow(2).mean() + ht.pow(2).mean()).detach() + 1e-4
            terms.append(0.25 * (hc - ht).pow(2).mean() / denom)
    return torch.stack(terms).mean()


def var_preserved_deconf_loss(clean_readouts, thin_readouts, depth_clean, ffn_clean_layers):
    """Theorem-8 remedy (V7): prevents LayerNorm constant-offset collapse via VICReg variance floor + centering,
    suppresses CV<1 constant FFN anchor channels losslessly (fc2.bias absorbs constant offsets), and penalizes
    only leave-one-out cell-neighborhood-residualized depth predictability + centered thinning drift."""
    ro_center_terms, ro_var_terms, depth_terms, thin_terms = [], [], [], []
    b = depth_clean.shape[0]
    eye_mask = torch.eye(b, device=depth_clean.device, dtype=torch.bool)
    df = depth_clean.float()
    for p in POOLS:
        z = clean_readouts[p].float()
        zt = thin_readouts[p].float()
        z_mean = z.mean(0, keepdim=True)
        zc = z - z_mean
        ztc = zt - zt.mean(0, keepdim=True)
        # 1. Zero readout constant-offset fraction ||E[z]||^2 / E||z||^2
        ro_center_terms.append(z_mean.pow(2).sum() / (z.pow(2).sum(dim=-1).mean() + 1e-5))
        # 2. VICReg per-coordinate across-cell std floor >= 1.0 (blocks variance-collapse shortcut!)
        sd = torch.sqrt(zc.pow(2).mean(0) + 1e-6)
        ro_var_terms.append(F.relu(1.0 - sd).mean())
        # 3. Leave-one-out local transcriptional neighborhood depth residualization D_perp = D - W D
        z_det = F.normalize(zc.detach(), dim=-1, eps=1e-6)
        sim = (z_det @ z_det.T) / 0.15
        sim = sim.masked_fill(eye_mask, -1e9)
        w_nb = torch.softmax(sim, dim=-1)
        d_perp = df - (w_nb @ df)
        depth_terms.append(subspace_ridge_r2(zc, d_perp, alpha=0.2))
        # 4. Batch-centered same-cell thinning cosine alignment
        zc_n = F.normalize(zc, dim=-1, eps=1e-6)
        zt_n = F.normalize(ztc, dim=-1, eps=1e-6)
        thin_terms.append((1.0 - (zc_n * zt_n).sum(dim=-1)).mean())
    ffn_terms = []
    for h_dict in ffn_clean_layers:
        for p in POOLS:
            hl = h_dict[p].float()
            mu2 = hl.mean(0).pow(2)
            e2 = hl.pow(2).mean(0)
            c_frac = mu2 / (e2 + 1e-5)  # 1 / (1 + CV^2); > 0.50 iff CV < 1.0
            ffn_terms.append((mu2 * F.relu(c_frac - 0.50)).mean() / (e2.mean().detach() + 1e-5))
    return (0.50 * torch.stack(ro_center_terms).mean()
            + 0.50 * torch.stack(ro_var_terms).mean()
            + 0.50 * torch.stack(ffn_terms).mean()
            + 0.30 * torch.stack(depth_terms).mean()
            + 0.15 * torch.stack(thin_terms).mean())


def depth_orthogonality(readouts, depth, extra_acts=None):
    """Joint subspace Ridge-R^2 penalty across both readouts (and optional clean L6 FFN activations)."""
    terms = [subspace_ridge_r2(z, depth, alpha=0.1) for z in readouts.values()]
    if extra_acts is not None:
        for a in extra_acts.values():
            terms.append(subspace_ridge_r2(a, depth, alpha=0.2))
    return torch.stack(terms).mean()


@torch.inference_mode()
def trajectory_snapshot(model, step, corpus, panel, setup, special, device, batch_size):
    """Fast (~1.5s) milestone audit capturing emergence order of loss, probe Acc, anchor spike, and Theorem-1 low-vs-high gain."""
    was_training = model.training
    model.eval()
    vinfo = validation(model, corpus, panel, setup, special, device, batch_size, 0.0)
    # Deterministic 256-cell FP32 anchor + Theorem-1 decomposition
    tokens = panel["tokens"]
    rng = np.random.default_rng(2026)
    chosen = np.sort(rng.choice(len(tokens), min(256, len(tokens)), replace=False))
    ids = torch.as_tensor(tokens[chosen].astype(np.int64), device=device)
    lengths = np.asarray(panel["lens"])[chosen]
    mask = torch.arange(ids.shape[1], device=device) < torch.as_tensor(lengths, device=device)[:, None]
    raw_d = np.asarray(panel["raw"])[chosen]
    raw_log2 = np.log1p(np.column_stack([raw_d, lengths]).astype(np.float64))
    dep_256 = torch.as_tensor(((raw_log2 - setup["depth_mean"]) / setup["depth_scale"]).astype(np.float32), device=device)

    # Collect clean L6 fc2 inputs and final embeddings on the 256 cells in FP32
    l_acts = [[] for _ in model.blocks]
    embs_cls, embs_mean = [], []
    bs_e = min(batch_size, 32)
    with torch.autocast(torch.device(device).type, enabled=False), ExitStack() as stack:
        for li, blk in enumerate(model.blocks):
            def make_hk(idx):
                def hk(_m, inp):
                    l_acts[idx].append(inp[0][:, 0].detach().float().cpu().numpy())
                return hk
            stack.enter_context(blk.fc2.register_forward_pre_hook(make_hk(li)))
        for lo in range(0, len(ids), bs_e):
            v_m = mask[lo:lo + bs_e]
            out_x = model.encode_all(ids[lo:lo + bs_e], v_m)
            pl = model.pool(out_x, v_m)
            embs_cls.append(pl["cls"].float().cpu().numpy())
            embs_mean.append(pl["mean"].float().cpu().numpy())

    layer_peaks = []
    for li in range(len(model.blocks)):
        arr = np.concatenate(l_acts[li], axis=0).astype(np.float64)
        mag = np.abs(arr.mean(axis=0))
        pk = int(np.argmax(mag))
        mx = float(mag[pk])
        avg = float(mag.mean())
        cv = float(arr[:, pk].std() / mx) if mx > 0 else None
        rhos = _channel_spearman(arr, raw_d)
        fin = np.flatnonzero(np.isfinite(rhos))
        max_rho = float(np.max(np.abs(rhos[fin]))) if len(fin) else None
        pk_rho = _defined(abs(rhos[pk]))
        layer_peaks.append({"layer": li + 1, "ch": pk, "top1_abs": mx,
                            "iso": mx / avg if avg > 0 else None, "cv": cv,
                            "peak_abs_rho_raw_depth": pk_rho, "max_abs_rho_raw_depth": max_rho})

    g_peak = max(layer_peaks, key=lambda r: r["top1_abs"])
    l6_peak = layer_peaks[-1]
    pk_mod = model.blocks[g_peak["layer"] - 1].fc2
    pk_ch = g_peak["ch"]

    # Theorem 1 real masked-gene decomposition on deterministic 15% masked targets of these 256 cells
    freq, is_gene, genes, _ = _gene_panel_frequency(panel, model.head.out_features)
    is_gene_t = torch.zeros(model.head.out_features, dtype=torch.bool, device=device)
    is_gene_t[torch.as_tensor(genes, dtype=torch.long, device=device)] = True
    gen_m = torch.Generator(device=device).manual_seed(2027)
    elig = mask & is_gene_t[ids]
    sel_m = (torch.rand(ids.shape, device=device, generator=gen_m) < 0.15) & elig
    if not sel_m.any():
        sel_m = elig.clone()
    inp_m = ids.masked_fill(sel_m, panel["mask_id"])

    def eval_masked_logits(clamp_zero=False):
        def chk(_m, inp):
            h = inp[0].clone()
            h[:, :, pk_ch] = 0
            return (h, *inp[1:])
        logits_list, targ_list = [], []
        with torch.autocast(torch.device(device).type, enabled=False), ExitStack() as st:
            if clamp_zero:
                st.enter_context(pk_mod.register_forward_pre_hook(chk))
            for lo in range(0, len(inp_m), bs_e):
                sl_m = sel_m[lo:lo + bs_e]
                if not sl_m.any():
                    continue
                hx = model.encode_all(inp_m[lo:lo + bs_e], mask[lo:lo + bs_e])
                lg = model.decode(hx, sl_m, dep_256[lo:lo + bs_e])
                b_i, p_i = sl_m.nonzero(as_tuple=True)
                logits_list.append(lg.float().cpu().numpy())
                targ_list.append(ids[lo:lo + bs_e][b_i, p_i].cpu().numpy())
        return (np.concatenate(logits_list, axis=0).astype(np.float64),
                np.concatenate(targ_list, axis=0).astype(np.int64))

    thm1 = {"T_low_minus_high": None, "target_gain_low_minus_high": None,
            "kl_cost_low_minus_high": None, "fisher_var_mean": None, "msk_rho_freq": None}
    if sel_m.any():
        z1, y_t = eval_masked_logits(False)
        z0, _ = eval_masked_logits(True)
        d_mat = z1 - z0  # (M_tok, V)
        # Log-sum-exp stable softmax in float64
        z0_s = z0 - z0.max(axis=1, keepdims=True)
        z1_s = z1 - z1.max(axis=1, keepdims=True)
        lse0 = np.log(np.exp(z0_s).sum(axis=1, keepdims=True))
        lse1 = np.log(np.exp(z1_s).sum(axis=1, keepdims=True))
        logp0 = z0_s - lse0
        logp1 = z1_s - lse1
        p0 = np.exp(logp0)
        ed0 = (p0 * d_mat).sum(axis=1)
        var_d = (p0 * ((d_mat - ed0[:, None]) ** 2)).sum(axis=1)
        idx_tok = np.arange(len(y_t))
        centered_target = d_mat[idx_tok, y_t] - ed0
        kl_01 = (p0 * (logp0 - logp1)).sum(axis=1)
        g_tot = centered_target - kl_01  # exact Theorem 1: ell_0 - ell_1
        tf = freq[y_t]
        q50, q90 = np.quantile(tf, 0.50), np.quantile(tf, 0.90)
        low_m = tf <= q50 if q50 == 0 else tf < q50
        high_m = tf >= q90
        if low_m.any() and high_m.any():
            thm1["T_low_minus_high"] = float(g_tot[low_m].mean() - g_tot[high_m].mean())
            thm1["target_gain_low_minus_high"] = float(centered_target[low_m].mean() - centered_target[high_m].mean())
            thm1["kl_cost_low_minus_high"] = float(kl_01[low_m].mean() - kl_01[high_m].mean())
        thm1["fisher_var_mean"] = float(var_d.mean())
        d_mean = d_mat.mean(axis=0)
        if np.ptp(d_mean[genes]) > 0 and np.ptp(freq[genes]) > 0:
            thm1["msk_rho_freq"] = _defined(stats.spearmanr(d_mean[genes], freq[genes]).statistic)

    # Fast 2,048-cell stratified donor-disjoint linear probe & clean depth R^2
    tr_sub = panel["train_idx"][::max(1, len(panel["train_idx"]) // 1024)]
    te_sub = panel["test_idx"][::max(1, len(panel["test_idx"]) // 1024)]
    sub_all = np.concatenate([tr_sub, te_sub])
    sub_embs = {p: [] for p in POOLS}
    with torch.autocast(torch.device(device).type, torch.bfloat16):
        for lo in range(0, len(sub_all), batch_size):
            s_idx = sub_all[lo:lo + batch_size]
            s_ids, s_msk = token_batch(panel, s_idx, device)
            zp = model.encode_cell(s_ids, s_msk)
            for p in POOLS:
                sub_embs[p].append(zp[p].float().cpu().numpy())
    probe_snap = {}
    n_tr = len(tr_sub)
    y_tr = panel["labels"][tr_sub]
    y_te = panel["labels"][te_sub]
    d_targ = (np.log1p(np.asarray(panel["raw"], np.float64)) - setup["depth_mean"][0]) / setup["depth_scale"][0]
    for p in POOLS:
        mat = np.concatenate(sub_embs[p], axis=0)
        sc = StandardScaler().fit(mat[:n_tr])
        xtr, xte = sc.transform(mat[:n_tr]), sc.transform(mat[n_tr:])
        acc_p = None
        if len(np.unique(y_tr)) >= 2:
            clf_s = LogisticRegression(C=1.0, max_iter=1000).fit(xtr, y_tr)
            acc_p = float(np.mean(clf_s.predict(xte) == y_te))
        rg = Ridge(alpha=1.0, solver="svd").fit(xtr, d_targ[tr_sub])
        r2_p = float(r2_score(d_targ[te_sub], rg.predict(xte)))
        probe_snap[f"{p}_acc"] = acc_p
        probe_snap[f"{p}_depth_r2"] = r2_p

    if was_training:
        model.train()
    return {
        "step": int(step),
        "val_loss_mlm": vinfo["val_loss_mlm"],
        "val_loss_zero_depth": vinfo["val_loss_zero_depth"],
        **probe_snap,
        "global_peak_layer": g_peak["layer"],
        "global_peak_top1_abs": g_peak["top1_abs"],
        "global_peak_iso": g_peak["iso"],
        "global_peak_cv": g_peak["cv"],
        "l6_top1_abs": l6_peak["top1_abs"],
        "l6_iso": l6_peak["iso"],
        "l6_cv": l6_peak["cv"],
        "l6_peak_abs_rho_raw_depth": l6_peak["peak_abs_rho_raw_depth"],
        "l6_max_abs_rho_raw_depth": l6_peak["max_abs_rho_raw_depth"],
        **thm1,
    }


def token_batch(data, indices, device):
    ids = torch.as_tensor(data["tokens"][indices].astype(np.int64), device=device)
    lengths = torch.as_tensor(data["lens"][indices].astype(np.int64), device=device)
    valid = torch.arange(ids.shape[1], device=device) < lengths[:, None]
    return ids, valid


def mask_genes(ids, valid, special_lookup, mask_id, generator):
    eligible = valid & ~special_lookup[ids]
    selected = (torch.rand(ids.shape, device=ids.device, generator=generator) < .15) & eligible
    return ids.masked_fill(selected, mask_id), selected


def learning_rate(step, steps):
    warmup = min(1000, steps // 10)
    if step < warmup:
        return 5e-4 * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup - 1)
    return 5e-4 * (.1 + .45 * (1 + math.cos(math.pi * progress)))


def train_variant(model, corpus, panel, args, setup, special, device):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
    batches = np.random.default_rng(args.seed + 1)
    masking = torch.Generator(device=device).manual_seed(args.seed + 2)
    thin_gen = torch.Generator(device=device).manual_seed(args.seed + 3)
    use_orth = model.name == VARIANTS[5]
    use_thin = model.name == VARIANTS[6]
    use_v7 = model.name == VARIANTS[7]
    recent = deque(maxlen=200)
    trace = hashlib.sha256() if args.self_test else None
    started = time.perf_counter()
    targets_seen = 0
    traj_set = set(args.traj_steps)
    trajectory = []
    if 0 in traj_set:
        trajectory.append(trajectory_snapshot(model, 0, corpus, panel, setup, special, device, args.batch_size))
    for step in range(args.steps):
        # Entirely empty selections can occur with the miniature fixture.
        # Redraw identically in every variant; each optimizer step has targets.
        for attempt in range(100):
            rows = batches.integers(setup["n_val"], len(corpus["lens"]), args.batch_size)
            ids, valid = token_batch(corpus, rows, device)
            inp, selected = mask_genes(ids, valid, special, panel["mask_id"], masking)
            labels = ids[selected]
            if len(labels):
                break
        else:
            raise ValueError("No eligible MLM targets in 100 sampled batches")
        if trace is not None:
            trace.update(rows.astype("<i8").tobytes())
            trace.update(selected.cpu().numpy().tobytes())
        depth = torch.as_tensor(corpus["depth"][rows], device=device)
        opt.param_groups[0]["lr"] = learning_rate(step, args.steps)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16):
            logits, _ = model.forward_mlm(inp, valid, selected, depth)
            mlm = F.cross_entropy(logits, labels)
        if use_orth:
            # Evaluate subspace Ridge-R^2 penalty on CLEAN unmasked half-batch (prevents <mask>-count shortcut!)
            b_clean = max(4, min(64, len(ids) // 2))
            c_acts = {}
            def cap_l6(_m, inputs):
                c_acts["h6"] = model.pool(inputs[0].float(), valid[:b_clean])
            hk = model.blocks[-1].fc2.register_forward_pre_hook(cap_l6)
            try:
                with torch.autocast(device.type, torch.bfloat16):
                    clean_readouts = model.encode_cell(ids[:b_clean], valid[:b_clean])
            finally:
                hk.remove()
            orth = depth_orthogonality(clean_readouts, depth[:b_clean], extra_acts=c_acts.get("h6"))
            loss = mlm + args.lambda_orth * orth
        elif use_thin:
            b_clean = max(4, min(64, len(ids) // 2))
            ids_c, val_c = ids[:b_clean], valid[:b_clean]
            ids_th, val_th = paired_rank_thinning(ids_c, val_c, special, panel["pad_id"], thin_gen, 0.35, 0.75)
            ids_cat = torch.cat([ids_c, ids_th], dim=0)
            val_cat = torch.cat([val_c, val_th], dim=0)
            h6_buf = {}
            def cap_both(_m, inputs):
                h_raw = inputs[0].float()
                h6_buf["clean"] = model.pool(h_raw[:b_clean], val_c)
                h6_buf["thin"] = model.pool(h_raw[b_clean:], val_th)
            hk = model.blocks[-1].fc2.register_forward_pre_hook(cap_both)
            try:
                with torch.autocast(device.type, torch.bfloat16):
                    both_out = model.encode_cell(ids_cat, val_cat)
            finally:
                hk.remove()
            c_out = {p: both_out[p][:b_clean] for p in POOLS}
            t_out = {p: both_out[p][b_clean:] for p in POOLS}
            orth = paired_thinning_loss(c_out, t_out, h6_buf.get("clean"), h6_buf.get("thin"))
            loss = mlm + args.lambda_thin * orth
        elif use_v7:
            b_clean = max(4, min(48, len(ids) // 2))
            ids_c, val_c = ids[:b_clean], valid[:b_clean]
            ids_th, val_th = paired_rank_thinning(ids_c, val_c, special, panel["pad_id"], thin_gen, 0.35, 0.75)
            ids_cat = torch.cat([ids_c, ids_th], dim=0)
            val_cat = torch.cat([val_c, val_th], dim=0)
            ffn_layers = [None] * len(model.blocks)
            with ExitStack() as hstack:
                for li, blk in enumerate(model.blocks):
                    def make_cap(idx):
                        def _cap(_m, inputs):
                            ffn_layers[idx] = model.pool(inputs[0][:b_clean].float(), val_c)
                        return _cap
                    hstack.enter_context(blk.fc2.register_forward_pre_hook(make_cap(li)))
                with torch.autocast(device.type, torch.bfloat16):
                    both_out = model.encode_cell(ids_cat, val_cat)
            c_out = {p: both_out[p][:b_clean] for p in POOLS}
            t_out = {p: both_out[p][b_clean:] for p in POOLS}
            orth = var_preserved_deconf_loss(c_out, t_out, depth[:b_clean], ffn_layers)
            loss = mlm + orth
        else:
            orth = mlm.new_zeros(())
            loss = mlm
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if args.self_test:
            for name, p in model.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), name
        opt.step()
        recent.append((mlm.item(), orth.item(), loss.item()))
        targets_seen += len(labels)
        if (step + 1) in traj_set:
            snap = trajectory_snapshot(model, step + 1, corpus, panel, setup, special, device, args.batch_size)
            trajectory.append(snap)
            print(f"  [TRAJ {model.name} @{step+1}] val={snap['val_loss_mlm']:.4f} clsAcc={snap['cls_acc']} "
                  f"meanAcc={snap['mean_acc']} L6_abs={snap['l6_top1_abs']:.2f} iso={snap['l6_iso']:.2f} "
                  f"T_L-H={snap['T_low_minus_high']} depthR2(cls/mean)={snap['cls_depth_r2']:.3f}/{snap['mean_depth_r2']:.3f}",
                  flush=True)
        if (step + 1) % 500 == 0:
            elapsed = time.perf_counter() - started
            print(f"{model.name}  {step + 1}/{args.steps}  MLM {mlm.item():.4f}  orth {orth.item():.4f}  "
                  f"{elapsed / (step + 1):.3f} s/step", flush=True)
    mlm, orth, total = np.mean(recent, axis=0).tolist()
    return {"steps": args.steps, "masked_targets_seen": targets_seen,
            "mean_last_200_mlm": mlm, "mean_last_200_orth": orth,
            "mean_last_200_objective": total, "seconds": time.perf_counter() - started,
            "batch_mask_sha256": trace.hexdigest() if trace else None,
            "gains": [float(b.gain.detach()) for b in model.blocks if b.gain is not None],
            "trajectory": trajectory}


@torch.inference_mode()
def validation(model, corpus, panel, setup, special, device, batch_size, lambda_orth):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(9999)
    total = total_zero = total_orth = 0.
    targets = cells = 0
    for lo in range(0, setup["n_val"], batch_size):
        sl = slice(lo, min(lo + batch_size, setup["n_val"]))
        ids, valid = token_batch(corpus, sl, device)
        inp, selected = mask_genes(ids, valid, special, panel["mask_id"], gen)
        labels = ids[selected]
        if not len(labels):
            continue
        depth = torch.as_tensor(corpus["depth"][sl], device=device)
        with torch.autocast(device.type, torch.bfloat16):
            x = model.encode_all(inp, valid)
            def loss_sum(z):
                return F.cross_entropy(model.decode(x, selected, z), labels, reduction="sum").item()
            total += loss_sum(depth)
            if model.phi is not None:
                total_zero += loss_sum(torch.zeros_like(depth))
        if model.name == VARIANTS[5]:
            x_clean = model.encode_all(ids, valid)
            total_orth += len(depth) * depth_orthogonality(model.pool(x_clean, valid), depth).item()
        cells += len(depth)
        targets += len(labels)
    if not targets:
        raise ValueError("Validation mask contains zero gene targets")
    return {"val_loss_mlm": total / targets, "n_val_targets": targets,
            "val_orth": total_orth / cells if model.name == VARIANTS[5] else None,
            "val_objective": total / targets + lambda_orth * total_orth / cells,
            "val_loss_zero_depth": total_zero / targets if model.phi is not None else None}


@torch.inference_mode()
def collect_embeddings(model, panel, device, batch_size, *, quant=None):
    """Full panel BF16, held-out labeled cells only for quantized encoders."""
    model.eval()
    test = panel["test_idx"]
    n = len(panel["lens"])
    if quant:
        groups, n_out = [(test, np.arange(len(test)))], len(test)
    else:
        others = np.setdiff1d(np.arange(n), test)
        groups, n_out = [(others, others), (test, test)], n
    embeds = {p: np.empty((n_out, model.head.in_features), np.float32) for p in POOLS}
    acts = {} if quant else {p: np.empty((n, model.blocks[-1].fc2.in_features), np.float32)
                             for p in POOLS}
    with ExitStack() as stack:
        if acts:
            def capture(_module, inputs):
                pooled = model.pool(inputs[0].float(), mask)
                for p in POOLS:
                    acts[p][destination] = pooled[p].cpu().numpy()
            stack.callback(model.blocks[-1].fc2.register_forward_pre_hook(capture).remove)
        for sources, dests in groups:
            for lo in range(0, len(sources), batch_size):
                source = sources[lo:lo + batch_size]
                destination = dests[lo:lo + batch_size]
                ids, mask = token_batch(panel, source, device)
                with torch.autocast(device.type, torch.bfloat16):
                    z = model.encode_cell(ids, mask, quant=quant)
                for p in POOLS:
                    embeds[p][destination] = z[p].float().cpu().numpy()
    return embeds, acts


def fit_probe(panel, embeddings, setup):
    train, test, labels = panel["train_idx"], panel["test_idx"], panel["labels"]
    if not all(np.array_equal(np.unique(labels[ix]), np.arange(10)) for ix in (train, test)):
        raise ValueError("Both donor splits must contain all ten probe labels")
    scaler = StandardScaler().fit(embeddings[train])
    train_x, test_x = scaler.transform(embeddings[train]), scaler.transform(embeddings[test])
    probe = LogisticRegression(C=1., max_iter=3000).fit(train_x, labels[train])
    prob = probe.predict_proba(test_x)
    pred = probe.classes_[prob.argmax(1)]
    cd8, nk = PROBE_CLASSES.index("CD8_T"), PROBE_CLASSES.index("NK")
    pair = np.isin(labels[test], (cd8, nk))
    result = {"bf16_acc": float(np.mean(pred == labels[test])),
              "bf16_cd8_nk_auc": float(roc_auc_score(labels[test][pair] == nk,
                                                      (prob[:, nk] - prob[:, cd8])[pair]))}
    for name, lengths in [("raw", panel["raw"]), ("panel_seq_len", panel["meta"]["seq_len"])]:
        target = (np.log1p(np.asarray(lengths, np.float64)) - setup["depth_mean"][0]) / setup["depth_scale"][0]
        ridge = Ridge(alpha=1., solver="svd").fit(train_x, target[train])
        result[f"depth_r2_{name}"] = float(r2_score(target[test], ridge.predict(test_x)))
        # Theorem 8 decomposition: biological cell-type size share eta_C^2 vs within-cell-type technical depth R^2!
        te_y = labels[test]
        tr_y = labels[train]
        cls_means_te = np.array([target[test][te_y == c].mean() for c in range(10)])
        bio_te = cls_means_te[te_y]
        tot_var_te = float(np.var(target[test]))
        result[f"bio_eta2_{name}"] = float(np.var(bio_te) / tot_var_te) if tot_var_te > 0 else 0.0
        cls_means_tr = np.array([target[train][tr_y == c].mean() for c in range(10)])
        res_tr = target[train] - cls_means_tr[tr_y]
        res_te = target[test] - bio_te
        xtr_dm = train_x.copy()
        xte_dm = test_x.copy()
        for c in range(10):
            xtr_dm[tr_y == c] -= xtr_dm[tr_y == c].mean(axis=0, keepdims=True)
            xte_dm[te_y == c] -= xte_dm[te_y == c].mean(axis=0, keepdims=True)
        rg_w = Ridge(alpha=1., solver="svd").fit(xtr_dm, res_tr)
        result[f"within_class_depth_r2_{name}"] = float(r2_score(res_te, rg_w.predict(xte_dm)))
    direction = (probe.coef_[nk] - probe.coef_[cd8]) / scaler.scale_
    return result, (scaler, probe, pred), direction


def quant_metrics(ref, quantized, estimator):
    scaler, probe, pred = estimator
    pred_q = probe.predict(scaler.transform(quantized))
    delta = quantized.astype(np.float64) - ref
    norm = np.linalg.norm(delta, axis=1).mean()
    p, q = (np.bincount(v, minlength=10) / len(v) for v in (pred, pred_q))
    ref_norm = np.linalg.norm(ref.astype(np.float64), axis=1).mean()
    result = {"coh_ratio": float(np.linalg.norm(delta.mean(0)) / norm) if norm else None,
              "rel_l2": float(norm / ref_norm) if ref_norm else None,
              "flip_pct": float(100 * np.mean(pred_q != pred)),
              "jsd": float(jensenshannon(p, q, base=2.) ** 2)}
    for label, a, b in [("mac_mono", 0, 6), ("cd8_nk", 7, 9)]:
        forward = int(np.sum((pred == a) & (pred_q == b)))
        reverse = int(np.sum((pred == b) & (pred_q == a)))
        result[label] = {"a_to_b": forward, "b_to_a": reverse, "n_flips": forward + reverse,
                         "abs_kappa": abs(forward - reverse) / (forward + reverse)
                         if forward + reverse else None}
    return result


def evaluate(model, corpus, panel, setup, special, device, bs, args):
    synthetic = args.self_test
    result = validation(model, corpus, panel, setup, special, device, args.batch_size, args.lambda_orth)
    embeddings, acts = collect_embeddings(model, panel, device, bs)
    probes, dirs, readouts = {}, {}, {}
    with threadpool_limits(limits=1 if synthetic else 4):
        for p in POOLS:
            readouts[p], probes[p], dirs[p] = fit_probe(panel, embeddings[p], setup)
            readouts[p]["clinical"] = clinical_audit(panel["meta"], acts.pop(p), synthetic=synthetic)
            readouts[p]["quant"] = {}
    for mode in QUANT_MODES:
        quantized, _ = collect_embeddings(model, panel, device, bs, quant=mode)
        for p in POOLS:
            ref = embeddings[p][panel["test_idx"]]
            readouts[p]["quant"][mode] = quant_metrics(ref, quantized[p], probes[p])
    with threadpool_limits(limits=1 if synthetic else 4):
        result["anchor"] = anchor_audit(model, panel, dirs, device, bs, synthetic=synthetic)
    # Paired deterministic 40% rank-thinning stability test on held-out test cells (up to 1,024 cells)
    te_idx = panel["test_idx"]
    te_sub = te_idx[::max(1, len(te_idx) // 1024)]
    ids_c, val_c = token_batch(panel, te_sub, device)
    gen_th = torch.Generator(device=device).manual_seed(202604)
    ids_th, val_th = paired_rank_thinning(ids_c, val_c, special, panel["pad_id"], gen_th, 0.40, 0.40)
    th_embs = {p: [] for p in POOLS}
    l6_c_cls, l6_t_cls = [], []
    with torch.inference_mode():
        for tag_m, src_i, src_v, buf_l6 in [("c", ids_c, val_c, l6_c_cls), ("t", ids_th, val_th, l6_t_cls)]:
            def cap6(_m, inp):
                buf_l6.append(inp[0][:, 0].detach().float().cpu().numpy())
            hk6 = model.blocks[-1].fc2.register_forward_pre_hook(cap6)
            try:
                with torch.autocast(device.type, torch.bfloat16):
                    for lo in range(0, len(src_i), bs):
                        zo = model.encode_cell(src_i[lo:lo + bs], src_v[lo:lo + bs])
                        if tag_m == "t":
                            for p in POOLS:
                                th_embs[p].append(zo[p].detach().float().cpu().numpy())
            finally:
                hk6.remove()
    arr_l6_c = np.concatenate(l6_c_cls, axis=0)
    arr_l6_t = np.concatenate(l6_t_cls, axis=0)
    l6_pk_ch = int(result["anchor"]["l6"]["channel"])
    l6_shift = float(np.mean(arr_l6_t[:, l6_pk_ch] - arr_l6_c[:, l6_pk_ch]))
    sub_pos_in_test = np.searchsorted(te_idx, te_sub)
    for p in POOLS:
        ref_sub = embeddings[p][te_sub]
        th_mat = np.concatenate(th_embs[p], axis=0)
        c_n = ref_sub / (np.linalg.norm(ref_sub, axis=1, keepdims=True) + 1e-8)
        t_n = th_mat / (np.linalg.norm(th_mat, axis=1, keepdims=True) + 1e-8)
        cos_sim = float(np.mean(np.sum(c_n * t_n, axis=1)))
        sc_p, clf_p, pred_full = probes[p]
        pred_th = clf_p.predict(sc_p.transform(th_mat))
        agree = float(np.mean(pred_th == pred_full[sub_pos_in_test]))
        readouts[p]["thin_embed_cos"] = cos_sim
        readouts[p]["thin_pred_agree"] = agree
        readouts[p]["thin_l6_peak_shift"] = l6_shift
    result["readouts"] = readouts
    return result


@torch.inference_mode()
def initial_geometry(model, corpus, n_val, device):
    """Fixed train sample, FP32, just before any parameter update."""
    ids, valid = token_batch(corpus, slice(n_val, n_val + 4), device)
    result = [{} for _ in model.blocks]
    def after_fc1(i):
        def capture(_module, _inputs, output):
            h = F.gelu(output[valid]).float()
            result[i]["gelu_rms"] = h.square().mean().sqrt().item()
        return capture
    def before_fc2(i):
        def capture(_module, inputs):
            h = inputs[0][valid].float()
            result[i].update(fc2_input_rms=h.square().mean().sqrt().item(),
                             fc2_input_max_abs=h.abs().max().item())
        return capture
    def after_fc2(i, gain):
        def capture(_module, _inputs, output):
            branch = output[valid].float()
            if gain is not None:
                branch = branch * gain
            result[i]["ffn_residual_rms"] = branch.square().mean().sqrt().item()
        return capture
    with ExitStack() as hooks:
        for i, block in enumerate(model.blocks):
            hooks.enter_context(block.fc1.register_forward_hook(after_fc1(i)))
            hooks.enter_context(block.fc2.register_forward_pre_hook(before_fc2(i)))
            hooks.enter_context(block.fc2.register_forward_hook(after_fc2(i, block.gain)))
        model.encode_all(ids, valid)
    return result


def synthetic_data():
    rng = np.random.default_rng(2026)
    vocab, width = 64, 12
    def make_data(n, labels):
        raw = rng.integers(3, 20, n, dtype=np.int64)
        lens = np.minimum(raw + 1, width)
        tokens = np.zeros((n, width), np.int32)
        for i, length in enumerate(raw):
            genes = rng.choice(np.arange(14, vocab), length - 2, replace=False)
            sequence = [1, int(labels[i] + 4), *genes, 3]
            tokens[i, :lens[i]] = sequence[:width]
        return dict(tokens=tokens, lens=lens, raw=raw)
    corpus = make_data(96, np.arange(96) % 10)
    donors = np.repeat(np.arange(40), 2)
    y = np.arange(len(donors)) % 10
    panel = make_data(len(y), y)
    study = donors % 4
    case = (donors // 4) % 2 == 0
    panel["meta"] = pd.DataFrame({"donor_id": donors.astype(str), "study": study.astype(str),
                                  "lung_condition": np.where(case, "IPF", "healthy"),
                                  "disease": np.where(case, "pulmonary fibrosis", "normal"),
                                  "seq_len": np.minimum(panel["raw"] + 1, 16),
                                  "fib_count": rng.poisson(1 + case, len(y))})
    panel.update(labels=y, train_idx=np.flatnonzero(donors < 20),
                 test_idx=np.flatnonzero(donors >= 20), cls_id=1, pad_id=0, mask_id=2,
                 vocab_size=vocab, gene_ids=np.arange(4, vocab), special_ids=np.arange(4),
                 ribo_ids=np.array([4, 5, 6]), symbols={4: "RPL1", 5: "RPS1", 6: "RPL2"})
    return corpus, panel


def check_tokenizer_and_penalty():
    from scipy.sparse import csr_matrix

    # The H1 stable sort preserves storage order even for ties across rank 511.
    n_genes = 522
    storage_order = np.random.default_rng(42).permutation(n_genes)
    counts = csr_matrix((np.ones(n_genes + 1, np.float32), np.r_[storage_order, 10],
                         np.array([0, n_genes, n_genes + 1])), shape=(2, n_genes))
    packed, raw = _tokenize_hlca(np.arange(2), counts, np.arange(n_genes),
                                 4 + np.arange(n_genes), np.ones(n_genes, np.float32), 1, 0, 3)
    np.testing.assert_array_equal(packed[0], np.r_[1, 4 + storage_order[:511]])
    np.testing.assert_array_equal(packed[1, :4], [1, 14, 3, 0])
    np.testing.assert_array_equal(raw, [523, 2])

    # One perfectly correlated pair out of two targets; Ridge R^2 with alpha=0.1 -> ~0.5 / (1 + 0.1/2)
    v = torch.arange(8, dtype=torch.float32)
    z = torch.stack((v, torch.randn(8, generator=torch.Generator().manual_seed(7))), dim=1)
    t_dep = torch.stack((v, torch.zeros_like(v)), dim=1)
    h = z.clone().requires_grad_()
    penalty = depth_orthogonality(dict(cls=h, mean=h), t_dep)
    assert 0.2 < float(penalty.item()) < 0.6
    penalty.backward()
    assert torch.isfinite(h.grad).all()


def _atomic_output(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        writer(name)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def metric_rows(results):
    rows = []
    for name, r in results.items():
        anchor, training = r["anchor"], r["training"]
        for p in POOLS:
            readout = r["readouts"][p]
            prefix = "mean_pool_" if p == "mean" else ""
            for mode in QUANT_MODES:
                q = readout["quant"][mode]
                row = {"variant": name, "readout": p, "quant_mode": mode,
                       "steps": training["steps"], "val_loss_mlm": r["val_loss_mlm"],
                       "val_loss_zero_depth": r["val_loss_zero_depth"],
                       "val_orth": r["val_orth"], "val_objective": r["val_objective"]}
                for key in ("bf16_acc", "bf16_cd8_nk_auc", "depth_r2_raw", "depth_r2_panel_seq_len",
                            "bio_eta2_raw", "within_class_depth_r2_raw",
                            "thin_embed_cos", "thin_pred_agree", "thin_l6_peak_shift"):
                    row[key] = readout.get(key)
                for part in ("peak", "l6"):
                    for k, value in anchor[prefix + part].items():
                        if not isinstance(value, (list, dict)):
                            row[f"{part}_{k}"] = value
                for k in ("cls_rho_freq", "msk_rho_freq", "ribo_msk_med_diff", "ribo_msk_p"):
                    row[k] = anchor["causal"][k]
                for k in ("n_donors", "fdr05_neurons", "top10_median_abs_rho_seqlen",
                          "top10_median_abs_rho_fib", "purity_ratio", "ols_survivors", "loso_survivors"):
                    row[k] = readout["clinical"][k]
                for k, value in q.items():
                    if isinstance(value, dict):
                        row.update({f"{k}_{sub}": v for sub, v in value.items()})
                    else:
                        row[k] = value
                rows.append(row)
    return rows


def save_results(directory, report):
    _atomic_output(directory / "pilot_summary.json", lambda path: path.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"))
    df = pd.DataFrame(metric_rows(report["results"]))
    _atomic_output(directory / "pilot_metrics.csv", lambda path: df.to_csv(path, index=False))
    traj_rows = []
    for name, r in report["results"].items():
        for snap in r["training"].get("trajectory", []):
            traj_rows.append({"variant": name, **snap})
    if traj_rows:
        tdf = pd.DataFrame(traj_rows)
        _atomic_output(directory / "pilot_trajectory.csv", lambda path: tdf.to_csv(path, index=False))
    return df


def check_variant(model, corpus, special, panel, result, device):
    i = VARIANTS.index(model.name)
    assert model.head.weight is model.tok_emb.weight and model.head.bias is None
    assert (model.b_vocab is not None) == (i in (1, 2, 4, 5, 6, 7))
    assert (model.phi is not None) == (i in (2, 4, 5, 6, 7))
    assert (result["val_loss_zero_depth"] is not None) == (model.phi is not None)
    assert result["n_val_targets"] and np.isfinite(result["val_loss_mlm"])
    assert all((b.gain is not None) == (i in (3, 4, 5, 6, 7)) for b in model.blocks)
    assert result["training"]["steps"] == 4 and len(result["anchor"]["all_layers"]) == 6
    if i in (5, 6, 7):
        assert result["training"]["mean_last_200_orth"] >= 0
    for p in POOLS:
        r = result["readouts"][p]
        assert 0 <= r["bf16_acc"] <= 1 and 0 <= r["bf16_cd8_nk_auc"] <= 1
        assert np.isfinite(r["depth_r2_raw"]) and np.isfinite(r["depth_r2_panel_seq_len"])
        assert len(r["clinical"]["loso_fits"]) == 4 and len(r["clinical"]["top10_channels"]) == 10
        for q in r["quant"].values():
            assert q["rel_l2"] > 0 and 0 <= q["coh_ratio"] <= 1 + 1e-6
            assert 0 <= q["flip_pct"] <= 100 and 0 <= q["jsd"] <= 1 + 1e-12
            for pair in ("mac_mono", "cd8_nk"):
                assert q[pair]["n_flips"] == q[pair]["a_to_b"] + q[pair]["b_to_a"]
    for row in result["anchor"]["all_layers"]:
        assert row["n_estimable_rho_raw_depth"] > 0
        if i >= 3:
            assert row["top1_abs"] <= model.blocks[0].cap + 1e-6
    assert result["anchor"]["causal"]["ribo_msk_p"] is not None
    assert not any(b.fc2._forward_pre_hooks for b in model.blocks)
    with torch.no_grad():
        ids, valid = token_batch(corpus, slice(0, 4), device)
        selected = valid & ~special[ids]
        x = model.encode_all(ids, valid)
        expected = model.head(x[selected])
        if model.b_vocab is not None:
            expected += model.b_vocab
        z0 = torch.zeros((len(ids), 2), device=device)
        torch.testing.assert_close(model.decode(x, selected, z0), expected, rtol=0, atol=0)
        if model.phi is not None:
            assert torch.count_nonzero(model.W_depth).item() > 0
            actual = model.decode(x, selected, torch.ones_like(z0))
            assert not torch.equal(actual, expected)
        # A padded token never affects the embeddings of valid queries.
        other = model.encode_cell(ids.masked_fill(~valid, panel["mask_id"]), valid)
        for p, value in model.pool(x, valid).items():
            torch.testing.assert_close(other[p], value)


def run(args, corpus, panel, directory, device):
    n_val = 16 if args.self_test else 1024
    bs = 32 if args.self_test else args.eval_batch_size
    shape = dict(d=16, ff=32, layers=6, heads=4, max_len=12) if args.self_test else dict(
        d=256, ff=1024, layers=6, heads=4, max_len=512)
    prior, setup = prepare_corpus(corpus, panel, n_val)
    special = torch.zeros(panel["vocab_size"], dtype=torch.bool, device=device)
    special[torch.as_tensor(panel["special_ids"], dtype=torch.long, device=device)] = True
    report = {"config": {**shape, "variants": list(args.variants), "seed": args.seed,
                         "softcap": args.softcap, "lambda_orth": args.lambda_orth,
                         "steps": args.steps, "batch_size": args.batch_size, "eval_batch_size": bs,
                         "optimizer": "AdamW", "lr": 5e-4, "weight_decay": .01,
                         "warmup_steps": min(1000, args.steps // 10),
                         "probe_classes": PROBE_CLASSES, "probe_split_seed": 20261205,
                         "corpus": setup, "synthetic": args.self_test, "torch": str(torch.__version__),
                         "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                         "vocab_size": panel["vocab_size"], "mask_id": panel["mask_id"],
                         "depth_definition": "raw = 1 + matched detected genes; trunc = number of valid input tokens",
                         "mean_pool": "all valid tokens after CLS, including EOS where retained",
                         "validation": "fixed 15% gene mask, cross-entropy per masked token",
                         "quantization": "all backbone linears; simulated operand rounding with BF16 autocast",
                         "probe_train_donors": panel["meta"].iloc[panel["train_idx"]]["donor_id"].nunique(),
                         "probe_test_donors": panel["meta"].iloc[panel["test_idx"]]["donor_id"].nunique()},
              "results": {}}
    directory.mkdir(parents=True, exist_ok=True)
    reused_summary = {}
    if getattr(args, "reuse_ckpts_dir", None) is not None and (args.reuse_ckpts_dir / "pilot_summary.json").exists():
        reused_summary = json.loads((args.reuse_ckpts_dir / "pilot_summary.json").read_text(encoding="utf-8")).get("results", {})
    started = time.perf_counter()
    traces, backbones = set(), set()
    for name in args.variants:
        torch.manual_seed(args.seed)
        model = Model(panel["vocab_size"], name, prior, args.softcap, **shape).to(device)
        if args.self_test:
            shared = [p.detach().numpy().tobytes() for k, p in model.named_parameters()
                      if not (k == "b_vocab" or k == "W_depth" or k.startswith("phi.") or k.endswith(".gain"))]
            backbones.add(hashlib.sha256(b"".join(shared)).digest())
            if model.b_vocab is not None:
                torch.testing.assert_close(model.b_vocab, prior, rtol=0, atol=0)
        geometry = initial_geometry(model, corpus, n_val, device)
        reuse_path = args.reuse_ckpts_dir / f"ckpt_{name}.pt" if getattr(args, "reuse_ckpts_dir", None) is not None else None
        if reuse_path is not None and reuse_path.exists():
            print(f"Reusing saved checkpoint for {name}: {reuse_path}", flush=True)
            ck_prev = torch.load(reuse_path, map_location=device, weights_only=True)
            model.load_state_dict(ck_prev["state_dict"], strict=True)
            training = reused_summary.get(name, {}).get("training", {"steps": int(ck_prev.get("step", args.steps)), "trajectory": []})
        else:
            print(f"Training {name}", flush=True)
            training = train_variant(model, corpus, panel, args, setup, special, device)
        result = evaluate(model, corpus, panel, setup, special, device, bs, args)
        result.update(training=training, initial_geometry=geometry, n_parameters=sum(p.numel() for p in model.parameters()))
        report["results"][name] = result
        report["elapsed_seconds"] = time.perf_counter() - started
        if args.self_test:
            check_variant(model, corpus, special, panel, result, device)
            traces.add(training["batch_mask_sha256"])
        if args.save_ckpts:
            ckpt = {"state_dict": model.state_dict(), "variant": name, "config": report["config"],
                    "step": args.steps, "val_loss_mlm": result["val_loss_mlm"]}
            _atomic_output(directory / f"ckpt_{name}.pt", lambda path: torch.save(ckpt, path))
        df = save_results(directory, report)
        print(f"{name} validation MLM {result['val_loss_mlm']:.4f}", flush=True)
        del model
    if args.self_test:
        assert len(traces) == len(backbones) == 1
        assert len({r["n_val_targets"] for r in report["results"].values()}) == 1
        assert len(pd.read_csv(directory / "pilot_metrics.csv")) == len(VARIANTS) * 6
        persisted = json.loads((directory / "pilot_summary.json").read_text(encoding="utf-8"))
        assert list(persisted["results"]) == list(VARIANTS)
        ckpt = torch.load(directory / f"ckpt_{VARIANTS[-1]}.pt", map_location="cpu", weights_only=True)
        restored = Model(panel["vocab_size"], VARIANTS[-1], prior, args.softcap, **shape)
        restored.load_state_dict(ckpt["state_dict"], strict=True)
    print("\nNVFP4 rotation off (full results in JSON and CSV)")
    print(df.loc[df.quant_mode == QUANT_MODES[0], ["variant", "readout", "val_loss_mlm",
          "bf16_acc", "depth_r2_raw", "within_class_depth_r2_raw", "thin_embed_cos", "thin_pred_agree",
          "l6_top1_abs", "l6_iso", "coh_ratio", "ols_survivors", "loso_survivors"]].round(4).to_string(index=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--n-cells", type=int, default=100000, help="Total sampled cells including 1024 MLM validation cells")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--softcap", type=float, default=4.)
    parser.add_argument("--lambda-orth", type=float, default=.5)
    parser.add_argument("--lambda-thin", type=float, default=.5)
    parser.add_argument("--traj-steps", default="0,100,250,500,1000,2000,4000,7000,10000",
                        help="Comma-separated step milestones for evolution trajectory snapshots")
    parser.add_argument("--variants", default="all", help="Comma-separated full names or V0 through V6")
    parser.add_argument("--reuse-ckpts-dir", type=Path, default=None,
                        help="Optional directory of saved ckpt_V*.pt to reuse & re-evaluate without retraining")
    parser.add_argument("--cache-dir", type=Path, default=Path("/dev/shm/anchor_pilot_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results/anchor_elimination_pilot"))
    parser.add_argument("--panel-dir", type=Path, default=Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2"))
    parser.add_argument("--h5ad", type=Path, default=Path("/dev/shm/hlca_full.h5ad"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/cloud/cloud-ssd1/geneformer/weights"))
    parser.add_argument("--gene-symbols", type=Path, help="Override the Geneformer name-to-Ensembl pickle")
    parser.add_argument("--save-ckpts", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="CPU only; four steps per variant and all audits in a temporary directory")
    args = parser.parse_args()
    args.traj_steps = sorted({int(x.strip()) for x in args.traj_steps.split(",") if x.strip()}) if args.traj_steps else []
    if (min(args.steps, args.batch_size, args.eval_batch_size) <= 0 or args.seed < 0 or
            not math.isfinite(args.softcap) or args.softcap <= 0 or
            not math.isfinite(args.lambda_orth) or args.lambda_orth < 0):
        parser.error("Expected positive sizes and softcap, nonnegative seed and finite nonnegative lambda")
    if args.self_test:
        args.steps, args.batch_size, args.variants, args.save_ckpts = 4, 8, VARIANTS, True
        args.traj_steps = [0, 2, 4]
        torch.set_num_threads(1)
        check_tokenizer_and_penalty()
        with tempfile.TemporaryDirectory(prefix="anchor_pilot_") as temp:
            report = run(args, *synthetic_data(), Path(temp), torch.device("cpu"))
        print(f"SELF-TEST PASSED: {len(VARIANTS)} variants, {len(VARIANTS)*4} optimizer steps, {len(VARIANTS)*6} quantization rows, "
              f"both readouts, clinical and causal audits ({report['elapsed_seconds']:.2f}s)")
        return
    available = {s: name for name in VARIANTS for s in (name.casefold(), name.split("_")[0].casefold())}
    try:
        selected = (VARIANTS if args.variants.casefold() == "all" else
                    tuple(available[v.strip().casefold()] for v in args.variants.split(",")))
    except KeyError as err:
        parser.error(f"Unknown variant {err}")
    if len(set(selected)) != len(selected):
        parser.error("Duplicate variants")
    args.variants = selected
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Production requires a BF16 CUDA device; --self-test uses CPU")
    run(args, *load_real(args), args.out_dir, torch.device("cuda"))


if __name__ == "__main__":
    main()
