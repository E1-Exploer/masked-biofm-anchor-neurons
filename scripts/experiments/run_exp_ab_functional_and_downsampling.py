#!/usr/bin/env python3
"""Paired masked-gene interventions and raw UMI thinning on the cached HLCA lung panel."""
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import tempfile
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import torch
from transformers import BertForMaskedLM


ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
HLCA_RES = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
OUT_DIR = ROOT / "results_published_quant_downstream"
SEED, MAX_L, BS = 2026, 512, 32
METRICS = ("ce_loss", "true_prob", "true_logit", "top10_acc", "top50_acc")


def batch_inputs(seqs, pad_id, device):
    """Truncate the already-delimited cached sequences exactly as in the panel analysis."""
    lengths = [min(len(seq), MAX_L) for seq in seqs]
    ids = np.full((len(seqs), max(lengths)), pad_id, dtype=np.int64)
    mask = np.zeros_like(ids)
    for row, (seq, length) in enumerate(zip(seqs, lengths)):
        ids[row, :length] = seq[:length]
        mask[row, :length] = 1
    return torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)


def paired_wilcoxon(differences):
    """Two-sided paired signed-rank test, dropping zero differences."""
    differences = np.asarray(differences, dtype=np.float64)
    if not np.isfinite(differences).all():
        raise ValueError("Nonfinite paired differences")
    if not len(differences):
        return None
    if not np.any(differences):
        return 1.0
    return float(stats.wilcoxon(differences, zero_method="wilcox",
                                alternative="two-sided", method="auto").pvalue)


def vocab_info(model, vocab):
    """Use the dictionary as the authority for MLM target and special-token identity."""
    size = model.config.vocab_size
    mask_id = vocab.get("<mask>", getattr(model.config, "mask_token_id", None))
    if "<mask>" not in vocab:
        raise ValueError(f"Cannot verify the mask token from the token dictionary (config={mask_id})")
    ids = {"cls": int(vocab.get("<cls>", 2)), "eos": int(vocab.get("<eos>", 3)),
           "pad": int(vocab["<pad>"]), "mask": int(mask_id)}
    if len(set(ids.values())) != 4:
        raise ValueError(f"Overlapping special token IDs: {ids}")
    genes = np.zeros(size, dtype=bool)
    special = set(ids.values())
    for key, tid in vocab.items():
        if not isinstance(tid, (int, np.integer)) or not 0 <= tid < size:
            raise ValueError(f"Out-of-vocabulary dictionary entry {key}={tid}")
        if key.startswith("<") and key.endswith(">"):
            special.add(tid)
        else:
            genes[tid] = True
    if any(not 0 <= tid < size or genes[tid] for tid in special):
        raise ValueError("Special token ID is outside the model vocabulary or aliases a gene")
    return ids, genes, special


def panel_frequencies(tokens, ids, genes, special):
    counts = np.zeros(len(genes), dtype=np.int64)
    top200 = np.zeros_like(counts)
    known = genes.copy()
    known[list(special)] = True
    for i, seq in enumerate(tokens):
        seq = np.asarray(seq)
        if (seq.ndim != 1 or seq.size < 2 or seq.dtype.kind not in "iu"
                or seq[0] != ids["cls"] or seq[-1] != ids["eos"]):
            raise ValueError(f"Invalid cached gene sequence or special-token boundaries at row {i}")
        prefix = seq[:MAX_L]
        if (prefix < 0).any() or (prefix >= len(genes)).any() or not known[prefix].all():
            raise ValueError(f"Unknown token in cached input at row {i}")
        gene_ids = prefix[genes[prefix]]
        counts[np.unique(gene_ids)] += 1
        top200[np.unique(gene_ids[:200])] += 1
    return counts, top200


@dataclass
class MaskedBatch:
    ids: torch.Tensor       # CPU, reused verbatim for every arm
    attention: torch.Tensor
    rows: np.ndarray
    cols: np.ndarray
    targets: np.ndarray


def masked_batches(tokens, selected, ids, genes, rng):
    batches = []
    for start in range(0, len(selected), BS):
        seqs = [tokens[i][:MAX_L] for i in selected[start:start + BS]]
        masked, attention = batch_inputs(seqs, ids["pad"], "cpu")
        rows, cols = [], []
        for row, seq in enumerate(seqs):
            eligible = np.flatnonzero(genes[np.asarray(seq)[1:-1]]) + 1
            if not len(eligible):
                raise ValueError(f"No eligible gene at selected panel index {selected[start + row]}")
            n = max(1, int(np.floor(0.15 * len(eligible) + 0.5)))
            positions = np.sort(rng.choice(eligible, size=n, replace=False))
            rows.extend([row] * n)
            cols.extend(positions)
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        targets = masked[rows, cols].numpy().copy()
        masked[rows, cols] = ids["mask"]
        batches.append(MaskedBatch(masked, attention, rows, cols, targets))
    return batches


def score_masked(model, batch, device):
    """Only materialize FP32 vocabulary scores for a small block of target positions."""
    logits = model(input_ids=batch.ids.to(device), attention_mask=batch.attention.to(device)).logits
    vocab_index = torch.arange(logits.size(-1), device=device)
    parts = []
    for start in range(0, len(batch.targets), 256):
        sl = slice(start, start + 256)
        rows = torch.as_tensor(batch.rows[sl], device=device)
        cols = torch.as_tensor(batch.cols[sl], device=device)
        targets = torch.as_tensor(batch.targets[sl], device=device)
        scores = logits[rows, cols].float()
        true = scores.gather(1, targets[:, None])
        ce = torch.nn.functional.cross_entropy(scores, targets, reduction="none")
        # BF16 ties are common. Make top-k deterministic by putting lower IDs first.
        rank = 1 + (scores > true).sum(dim=1) + (
            (scores == true) & (vocab_index < targets[:, None])
        ).sum(dim=1)
        metrics = torch.stack((ce, (-ce).exp(), true[:, 0], rank <= 10, rank <= 50), dim=1)
        parts.append(metrics.cpu().numpy())
    result = np.concatenate(parts)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite masked-token metric")
    return result


def summarize_a(values, baseline, cell, strata, n_cells):
    summaries = {}
    for name, use in strata.items():
        c = cell[use]
        n = np.bincount(c, minlength=n_cells)
        present = n > 0
        # Paired inference weights each contributing cell once, regardless of mask count.
        delta = values[use, 0].astype(np.float64) - baseline[use, 0]
        d = np.bincount(c, weights=delta, minlength=n_cells)[present] / n[present]
        means = values[use].mean(axis=0, dtype=np.float64).tolist() if len(c) else [None] * 5
        summaries[name] = dict(zip(METRICS, means))
        summaries[name].update(
            n_masked_tokens=int(len(c)), n_paired_cells=int(present.sum()),
            mean_paired_cell_ce_delta=float(d.mean()) if len(d) else None,
            paired_wilcoxon_p=paired_wilcoxon(d),
        )
    return summaries


@torch.inference_mode()
def run_a(model, meta, tokens, vocab, name2ens):
    if len(tokens) != len(meta) or len(meta) != 35649 or meta["donor_id"].nunique() != 449:
        raise ValueError("Expected aligned cached inputs for the 35,649-cell, 449-donor HLCA panel")
    if meta["donor_id"].isna().any():
        raise ValueError("Missing donor ID in the cached panel")
    ids, genes, special = vocab_info(model, vocab)
    counts, top200 = panel_frequencies(tokens, ids, genes, special)
    rng = np.random.default_rng(SEED)
    donors = np.sort(meta["donor_id"].astype(str).unique())
    held_out = donors[len(donors) // 2:]
    eligible = np.flatnonzero(meta["donor_id"].astype(str).isin(held_out)
                              & (np.fromiter(map(len, tokens), dtype=int) >= 64))
    if len(eligible) < 512:
        raise ValueError(f"Only {len(eligible)} eligible cells on held-out donors")
    selected = rng.choice(eligible, 512, replace=False)
    batches = masked_batches(tokens, selected, ids, genes, rng)
    targets = np.concatenate([b.targets for b in batches])
    cell = np.concatenate([i * BS + b.rows for i, b in enumerate(batches)])
    prevalence = counts / len(meta)
    q50, q90 = np.quantile(prevalence[targets], [0.5, 0.9])
    high = prevalence[targets] >= q90
    low = (prevalence[targets] <= q50) & ~high
    ribo_ids = {vocab[ens] for sym, ens in name2ens.items()
                if str(sym).upper().startswith(("RPL", "RPS")) and ens in vocab}
    if not ribo_ids:
        raise ValueError("No RPL/RPS token mappings in the supplied Geneformer dictionaries")
    ribo = np.isin(targets, list(ribo_ids))
    strata = {"Overall": np.ones(len(cell), dtype=bool), "High_freq": high,
              "Mid_freq": ~(low | high), "Low_freq": low,
              "Ribosomal_RPL_RPS": ribo, "Non_ribosomal": ~ribo}

    device = next(model.parameters()).device
    dense = model.bert.encoder.layer[16].output.dense
    if dense.in_features != 4608:
        raise ValueError(f"Expected 4,608 L17 FC2 input channels, found {dense.in_features}")
    originals, cls_acts, saved = [], [], []

    def capture(_module, args):
        x = args[0]
        cls_acts.append(x[:, 0, :].float().cpu().numpy())
        saved.append(x[:, :, 1785].contiguous().cpu().clone())

    with dense.register_forward_pre_hook(capture):
        for batch in batches:
            originals.append(score_masked(model, batch, device))
    if len(saved) != len(batches):
        raise RuntimeError("Unexpected L17 hook call count during the original forward pass")
    baseline = np.concatenate(originals)
    cls_acts = np.concatenate(cls_acts)
    cls_means = cls_acts.mean(axis=0, dtype=np.float64)
    magnitudes = np.abs(cls_acts).mean(axis=0, dtype=np.float64)
    mu = float(cls_means[1785])
    sd_cls = float(cls_acts[:, 1785].std(dtype=np.float64))
    by_magnitude = np.argsort(-magnitudes, kind="stable")
    controls = by_magnitude[by_magnitude != 1785][:5].tolist()
    all_values = np.concatenate([orig.float().numpy()[b.attention.numpy().astype(bool)]
                                 for orig, b in zip(saved, batches)])

    def evaluate(mode, channel=1785):
        print(f"[A] {mode}, L17 #{channel}", flush=True)
        parts = []
        for batch, original in zip(batches, saved):
            def intervene(_module, args):
                x = args[0].clone()
                if mode == "restore":
                    x[:, :, channel] = 0
                    x[:, :, channel].copy_(original.to(device))
                elif mode == "mean_cls":
                    x[:, 0, channel] = mu
                elif mode == "zero_cls":
                    x[:, 0, channel] = 0
                elif mode == "zero_all":
                    x[:, :, channel] = 0
                else:
                    raise ValueError(f"Unknown intervention {mode}")
                return (x, *args[1:])

            with dense.register_forward_pre_hook(intervene):
                parts.append(score_masked(model, batch, device))
        return np.concatenate(parts)

    def summary(values):
        return summarize_a(values, baseline, cell, strata, len(selected))

    arms = {"1_Original": summary(baseline)}
    restore_loss_diff = None
    for arm, mode in (("2a_Zero_1785_CLS", "zero_cls"), ("2b_Zero_1785_ALL", "zero_all"),
                      ("3a_Restore_1785_exact", "restore"), ("3b_MeanClamp_1785_CLS", "mean_cls")):
        values = evaluate(mode)
        if mode == "restore":
            restore_loss_diff = float(np.max(np.abs(values[:, 0] - baseline[:, 0])))
            if not np.array_equal(values, baseline):
                raise RuntimeError(f"Exact restore changed baseline metrics; max |NLL diff|={restore_loss_diff}")
        arms[arm] = summary(values)
    for arm, mode in (("4_MagMatched_Top5_Ctrl_CLS", "zero_cls"),
                      ("4b_MagMatched_Top5_Ctrl_ALL", "zero_all")):
        control_sum = np.zeros(baseline.shape, dtype=np.float64)
        for ch in controls:
            control_sum += evaluate(mode, ch)
        arms[arm] = summary(control_sum / len(controls))

    observed = np.flatnonzero(counts)
    top_genes = observed[np.argsort(-counts[observed], kind="stable")[:200]]
    mask_hash = hashlib.sha256()
    for b in batches:
        for arr in (b.ids.numpy(), b.attention.numpy(), b.rows, b.cols, b.targets):
            mask_hash.update(arr.astype("<i8", copy=False).tobytes())
    return {
        "seed": SEED, "n_panel": len(meta), "n_held_out_donors": len(held_out),
        "n_eligible": len(eligible), "n_cells": len(selected), "n_masked_tokens": len(cell),
        "selected_panel_rows": selected.tolist(),
        "n_sampled_donors": int(meta.iloc[selected]["donor_id"].nunique()),
        "special_token_ids": ids, "model_config_mask_id": getattr(model.config, "mask_token_id", None),
        "masking": "Without replacement from gene positions 1..L-2 after slicing to 512; nearest 15% half-up, minimum one.",
        "masked_inputs_positions_targets_sha256": mask_hash.hexdigest(),
        "frequency_binning": "Quantiles over masked target occurrences; >=p90 high, <=p50 low, remainder mid. High takes precedence at equal thresholds.",
        "prevalence_thresholds": {"p50": float(q50), "p90": float(q90)},
        "frac_cells_present_by_token": {str(t): float(prevalence[t]) for t in observed},
        "top200_freq": {str(t): int(top200[t]) for t in observed},
        "frequency_definitions": "Panel prevalence counts cells with each gene in t[:512]. top200_freq counts cells with it in their first 200 gene positions. Omitted tokens have zero counts.",
        "top200_ids_by_prevalence": top_genes.tolist(),
        "ribosomal_token_ids": sorted(map(int, ribo_ids)),
        "mu_1785_cls": mu, "sd_1785_cls": sd_cls,
        "cv_1785_cls": sd_cls / abs(mu) if mu else None,
        "mu_1785_all_valid_tokens": float(all_values.mean(dtype=np.float64)),
        "cls_channel_mean": cls_means.tolist(), "cls_channel_mean_abs": magnitudes.tolist(),
        "control_channels": controls, "restore_max_abs_ce_diff": restore_loss_diff,
        "protocol": "Activation statistics from masked baseline inputs. Control metrics average five individual interventions before cell-wise testing. Tied logits rank by ascending vocabulary ID. Reported p-values are two-sided and unadjusted.",
        "arms": arms,
    }


# The HLCA panel uses these exact level-3 annotations.
B_TYPES = {
    "Macrophage": "Macrophages",
    "Monocyte": "Monocytes",
    "AT2": "AT2",
    "Multiciliated": "Multiciliated lineage",
    "T_cell": "T cell lineage",
}
DEPTHS = (1.0, 0.75, 0.50, 0.25)
B_CHANNELS = ("L17_1785", "L16_2969", "L17_2415")
RAW_H5AD = Path("/dev/shm/hlca_full.h5ad")


def count_problem(values):
    """Exact integer check even for large floats where allclose's default rtol is unsafe."""
    if values.dtype.kind not in "iuf":
        return f"unsupported count dtype {values.dtype}"
    if not np.isfinite(values).all() or (values < 0).any():
        return "negative or nonfinite values"
    if (values >= 2**63).any():
        return "value outside int64 range"
    if values.dtype.kind == "f" and not np.allclose(values, np.rint(values), rtol=0, atol=0):
        return "fractional counts"
    return None


def raw_rows(matrix, sorted_orig):
    if len(sorted_orig) == 0 or np.any(np.diff(sorted_orig) <= 0):
        raise ValueError("Backed reads require nonempty unique sorted orig_idx")
    block = matrix[sorted_orig, :]
    return sparse.csr_matrix(block)


def map_features(var, vocab, medians):
    """Map columns to a unique token axis, retaining original feature order for rank ties."""
    candidates = [("var_names", var.index)]
    for col in var:
        s = var[col]
        if (pd.api.types.is_string_dtype(s.dtype) or s.dtype == object
                or isinstance(s.dtype, pd.CategoricalDtype)):
            candidates.append((str(col), s))
    best_count, best_ids, best_field = 0, None, None
    for field, items in candidates:
        ids = [str(v).strip().split(".", 1)[0] for v in items]
        n = sum(e.startswith("ENSG") and e in vocab and e in medians for e in ids)
        if n > best_count:
            best_count, best_ids, best_field = n, ids, field
    if best_ids is None:
        return None
    col_to_group = np.full(len(var), -1, dtype=np.int64)
    tok_to_group, token_ids, scales = {}, [], []
    for col, ens in enumerate(best_ids):
        if not ens.startswith("ENSG") or ens not in vocab or ens not in medians:
            continue
        median = float(medians[ens])
        if not np.isfinite(median) or median <= 0:
            continue  # Geneformer ranks only genes with a positive reference median.
        tok = int(vocab[ens])
        if tok not in tok_to_group:
            tok_to_group[tok] = len(token_ids)
            token_ids.append(tok)
            scales.append(median)
        group = tok_to_group[tok]
        if scales[group] != median:
            raise ValueError(f"Ambiguous reference median for token {tok} ({ens})")
        col_to_group[col] = group
    if not token_ids:
        return None
    audit = {"ensembl_field": best_field, "n_features": len(var),
             "n_mapped_features": int((col_to_group >= 0).sum()), "n_unique_tokens": len(token_ids)}
    return (col_to_group, np.asarray(token_ids), np.asarray(scales, dtype=np.float32)), audit


def choose_counts(adata, probe_rows, vocab, medians):
    """Probe bounded slices, preferring raw; integer validation is repeated on every read."""
    reasons = {}
    for source, frame in (("raw.X", adata.raw), ("X", adata)):
        if frame is None:
            reasons[source] = "not present"
            continue
        matrix = frame.X
        if matrix is None:
            reasons[source] = "not present"
            continue
        probe = raw_rows(matrix, probe_rows)
        reason = count_problem(probe.data)
        if reason or not np.any(probe.data > 0):
            reasons[source] = reason or "no positive counts in probe"
            continue
        mapped = map_features(frame.var, vocab, medians)
        if mapped is None:
            reasons[source] = "no usable Ensembl IDs with positive reference medians"
            continue
        axes, audit = mapped
        return matrix, axes, {**audit, "selected_matrix": source, "probe_orig_idx": probe_rows.tolist(),
                              "probe_nonzeros": int(probe.count_nonzero()), "rejected_sources": reasons}
    raise ValueError(f"No suitable raw integer count matrix: {reasons}")


def rank_counts(counts, groups, axes, cls_id, eos_id):
    _, token_ids, medians = axes
    total = int(counts.sum())
    use = (counts > 0) & (groups >= 0)
    # Repeated versioned Ensembl features contribute to the same gene.
    active, inverse = np.unique(groups[use], return_inverse=True)
    grouped = np.zeros(len(active), dtype=np.int64)
    np.add.at(grouped, inverse, counts[use])
    if len(active):
        scores = (grouped.astype(np.float32) / np.float32(total) * 10000) / medians[active]
        order = np.argsort(-scores, kind="stable")[:2046]
        genes = token_ids[active[order]].tolist()
    else:
        genes = []
    full = [cls_id, *genes, eos_id]
    return full[:MAX_L], {"umi_count": total, "detected_mapped_genes": int(len(active)),
                          "seq_len_before_512": len(full), "seq_len": min(len(full), MAX_L)}


def select_depth_cells(adata, matrix, meta, candidates, rng):
    """Select the first eligible cells in seeded random order within each stratum."""
    selected = []
    for group_idx, (cell_type, hlca_label) in enumerate(B_TYPES.items()):
        pool = candidates[meta.iloc[candidates]["ann_level_3"].eq(hlca_label).to_numpy()]
        shuffled = rng.permutation(pool)
        need = 256 // len(B_TYPES) + int(group_idx < 256 % len(B_TYPES))
        found = 0
        for lo in range(0, len(shuffled), 64):
            panel_rows = shuffled[lo:lo + 64]
            orig = meta.iloc[panel_rows]["orig_idx"].to_numpy(dtype=np.int64)
            order = np.argsort(orig)
            block = raw_rows(matrix, orig[order])
            problem = count_problem(block.data)
            if problem:
                raise ValueError(f"Invalid counts ({problem}) in {cell_type} chunk: {orig.tolist()}")
            # Cross-check the row mapping against independent H5AD annotations.
            for field in ("donor_id", "observation_joinid"):
                if field in meta and field in adata.obs:
                    expected = meta.iloc[panel_rows][field].astype("string").to_numpy()
                    actual = adata.obs.iloc[orig][field].astype("string").to_numpy()
                    if not np.array_equal(expected, actual):
                        raise ValueError(f"orig_idx mismatch between panel and h5ad for {field}")
            block = block.astype(np.int64)
            block.sum_duplicates()
            block.sort_indices()
            inverse_order = np.argsort(order)
            for pos, panel_row in enumerate(panel_rows):
                row = block.getrow(int(inverse_order[pos]))
                if int(row.sum()) >= 2000:
                    selected.append((int(panel_row), cell_type, row.indices.copy(), row.data.copy()))
                    found += 1
                    if found == need:
                        break
            if found == need:
                break
        if found != need:
            raise ValueError(f"{cell_type}: {found} eligible raw-count cells, need {need}")
    return selected


@torch.inference_mode()
def encode_sequences(model, sequences, pad_id, capture=False):
    """Frozen BF16 encoder; transfer only final CLS and the three specified FC2 inputs."""
    device = next(model.parameters()).device
    cls = []
    acts = {name: [] for name in B_CHANNELS}

    def hook17(_mod, args):
        x = args[0][:, 0, [1785, 2415]].float().cpu().numpy()
        acts["L17_1785"].append(x[:, 0])
        acts["L17_2415"].append(x[:, 1])

    def hook16(_mod, args):
        acts["L16_2969"].append(args[0][:, 0, 2969].float().cpu().numpy())

    with ExitStack() as stack:
        if capture:
            for layer, hook in ((15, hook16), (16, hook17)):
                mod = model.bert.encoder.layer[layer].output.dense
                stack.enter_context(mod.register_forward_pre_hook(hook))
        for lo in range(0, len(sequences), BS):
            seq = [s[:MAX_L] for s in sequences[lo:lo + BS]]
            ids, att = batch_inputs(seq, pad_id, device)
            out = model.bert(input_ids=ids, attention_mask=att)
            cls.append(out.last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(cls), {k: np.concatenate(v) for k, v in acts.items() if v}


def summarize_depth(values):
    """Rows are cells; columns follow DEPTHS from highest to lowest depth."""
    values = np.asarray(values, dtype=np.float64)
    changes = np.diff(values, axis=1)
    within_rhos = [float(stats.spearmanr(DEPTHS, row).statistic)
                   for row in values if np.ptp(row) > 0]
    paired = {}
    for col in (2, 3):
        diff = values[:, col] - values[:, 0]
        paired[str(DEPTHS[col])] = {
            "mean_change_from_full": float(diff.mean()), "median_change_from_full": float(np.median(diff)),
            "fraction_lower_than_full": float((diff < 0).mean()), "wilcoxon_p": paired_wilcoxon(diff),
        }
    return {
        "n_cells": len(values), "paired_vs_full": paired, "means_in_depth_order": values.mean(0).tolist(),
        "fraction_strictly_decreasing": float((changes < 0).all(axis=1).mean()),
        "fraction_nonincreasing": float((changes <= 0).all(axis=1).mean()),
        "fraction_strictly_increasing": float((changes > 0).all(axis=1).mean()),
        "pooled_depth_spearman_rho": (
            float(stats.spearmanr(np.tile(DEPTHS, len(values)), values.ravel()).statistic)
            if np.ptp(values) > 0 else None
        ),
        "mean_within_cell_spearman_rho": float(np.mean(within_rhos)) if within_rhos else None,
        "n_cells_with_defined_rho": len(within_rhos),
    }


def summarize_probe(prob, labels):
    """Inference is restricted to true macrophages and monocytes in the paired test set."""
    out = {}
    for name in ("Myeloid", "Macrophage", "Monocyte"):
        use = np.isin(labels, ["Macrophage", "Monocyte"]) if name == "Myeloid" else labels == name
        p_mac = prob[use]
        # sklearn resolves the p=0.5 tie to class 0 (Monocyte).
        mac = p_mac > 0.5
        comparisons = {}
        for i, j in ((0, 1), (0, 2), (0, 3), (2, 3)):
            delta = p_mac[:, j] - p_mac[:, i]
            m2n = int((mac[:, i] & ~mac[:, j]).sum())
            n2m = int((~mac[:, i] & mac[:, j]).sum())
            discordant = m2n + n2m
            comparisons[f"{DEPTHS[i]}_to_{DEPTHS[j]}"] = {
                "mean_delta_p_mac": float(delta.mean()), "median_delta_p_mac": float(np.median(delta)),
                "wilcoxon_p": paired_wilcoxon(delta), "flip_rate": discordant / len(delta),
                "mac_to_mono_n": m2n, "mono_to_mac_n": n2m,
                "mac_to_mono_rate_of_all_pairs": m2n / len(delta),
                "mono_to_mac_rate_of_all_pairs": n2m / len(delta),
                "n_initially_predicted_mac": int(mac[:, i].sum()),
                "n_initially_predicted_mono": int((~mac[:, i]).sum()),
                "directional_flip_exact_two_sided_p": (
                    float(stats.binomtest(m2n, discordant).pvalue) if discordant else 1.0
                ),
            }
        out[name] = {
            "n_cells": int(use.sum()), "prob_mac_mean_in_depth_order": p_mac.mean(0).tolist(),
            "accuracy_in_depth_order": (mac == (labels[use] == "Macrophage")[:, None]).mean(0).tolist(),
            "comparisons": comparisons,
        }
    return out


def run_b(model, meta, tokens, vocab, medians):
    ids, _, _ = vocab_info(model, vocab)
    donor_ids = meta["donor_id"].astype(str)
    donors = np.sort(donor_ids.unique())
    held = donor_ids.isin(donors[len(donors) // 2:]).to_numpy()
    draw, thin, train = [np.random.default_rng(seed) for seed in np.random.SeedSequence(SEED).spawn(3)]
    possible = held & meta["ann_level_3"].isin(B_TYPES.values()).to_numpy()
    if "total_counts" in meta:
        possible &= pd.to_numeric(meta["total_counts"], errors="raise").ge(2000).to_numpy()
    candidates = np.flatnonzero(possible)
    if not len(candidates):
        raise ValueError("No eligible test cells in the held-out half of donors")

    adata = ad.read_h5ad(RAW_H5AD, backed="r")
    try:
        orig = meta["orig_idx"].to_numpy()
        if (orig.dtype.kind not in "iu" or orig.min() < 0 or orig.max() >= adata.n_obs
                or len(np.unique(orig)) != len(orig)):
            raise ValueError("Invalid or duplicate orig_idx in HLCA metadata")
        orig_pool = np.sort(orig[candidates])
        probe_rows = orig_pool[np.linspace(0, len(orig_pool) - 1, min(16, len(orig_pool)), dtype=int)]
        matrix, axes, source_audit = choose_counts(adata, probe_rows, vocab, medians)
        selected = select_depth_cells(adata, matrix, meta, candidates, draw)
    finally:
        adata.file.close()

    sequences, records, labels = [], [], []
    for panel_id, cell_type, cols, raw_counts in selected:
        labels.append(cell_type)
        groups = axes[0][cols]
        cached = np.asarray(tokens[panel_id][:MAX_L])
        for depth in DEPTHS:
            counts = raw_counts if depth == 1.0 else thin.binomial(raw_counts, depth)
            seq, lengths = rank_counts(counts, groups, axes, ids["cls"], ids["eos"])
            item = {"panel_idx": panel_id, "orig_idx": int(meta.at[panel_id, "orig_idx"]),
                    "donor_id": str(donor_ids.iloc[panel_id]), "cell_type": cell_type, "depth": depth,
                    **lengths}
            if depth == 1.0:
                if not lengths["detected_mapped_genes"]:
                    raise ValueError(f"No mapped counts in full-depth cell {panel_id}")
                item["matches_cached_512_exactly"] = bool(np.array_equal(seq, cached))
                a, b = set(seq) - set(ids.values()), set(cached) - set(ids.values())
                item["cached_gene_set_jaccard"] = len(a & b) / len(a | b)
            records.append(item)
            sequences.append(seq)
    print("[B] Encoding 256 cells at four paired depths", flush=True)
    test_emb, activations = encode_sequences(model, sequences, ids["pad"], capture=True)

    # The cached first half supplies exactly 1,000 cells per class and no test donor.
    train_rows = []
    train_y = []
    for cell_type, y in (("Macrophage", 1), ("Monocyte", 0)):
        pool = np.flatnonzero(~held & meta["ann_level_3"].eq(B_TYPES[cell_type]).to_numpy())
        if len(pool) < 1000:
            raise ValueError(f"Only {len(pool)} distinct training cells for {cell_type}, need 1000")
        train_rows.extend(train.choice(pool, 1000, replace=False).tolist())
        train_y.extend([y] * 1000)
    train_emb, _ = encode_sequences(model, [tokens[i] for i in train_rows], ids["pad"])
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(train_emb, train_y)
    prob = clf.predict_proba(test_emb)[:, clf.classes_.tolist().index(1)]
    for i, record in enumerate(records):
        record.update({key: float(vals[i]) for key, vals in activations.items()})
        record["p_macrophage"] = float(prob[i])
        record["predicted_class"] = "Macrophage" if prob[i] > 0.5 else "Monocyte"
    labels = np.asarray(labels)
    if len(labels) != 256 or len(records) != len(labels) * len(DEPTHS):
        raise RuntimeError("Paired test panel size mismatch")
    full = [r for r in records if r["depth"] == 1.0]
    return {
        "seed": SEED, "depth_order": list(DEPTHS), "raw_input": str(RAW_H5AD), "source_audit": source_audit,
        "design": "Stratified random cells from the second half of sorted donors; raw UMI sums >=2000 "
                  "and metadata total_counts >=2000 when available. Each lower depth is an independent "
                  "binomial draw from the same original UMI vector. Normalize by all retained UMIs.",
        "sequence_definition": "Rank positive mapped genes by normalized count/reference median; stable "
                               "ties in var order. [CLS]+top 2046 genes+[EOS], then prefix of length 512.",
        "n_cells": len(labels), "n_pairs_by_type": {k: int((labels == k).sum()) for k in B_TYPES},
        "full_depth_exact_cache_matches": sum(r["matches_cached_512_exactly"] for r in full),
        "full_depth_mean_cache_gene_jaccard": float(np.mean([r["cached_gene_set_jaccard"] for r in full])),
        "activation_summary": {k: summarize_depth(v.reshape(-1, len(DEPTHS))) for k, v in activations.items()},
        "probe": {
            "features": "Final hidden [CLS] from frozen BF16 encoder; sklearn logistic regression on FP32 features.",
            "train_panel_rows": train_rows, "n_train_cells": len(train_rows),
            "n_train_donors": int(donor_ids.iloc[train_rows].nunique()),
            "n_test_donors": len({r["donor_id"] for r in full}), "train_per_class": 1000,
            "test_summary": summarize_probe(prob.reshape(-1, len(DEPTHS)), labels),
        },
        "paired_observations": records,
    }


def load_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The verification requires a CUDA device with BF16 support")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    package = next((ROOT / "staging").glob("ctheodoris*/*/geneformer"))
    median_path = next(package.glob("gene_median_dictionary*gc104M*.pkl"))
    name2ens = load_pickle(package / "gene_name_id_dict_gc104M.pkl")
    vocab = load_pickle(GF_DIR / "token_dictionary_gc104M.pkl")
    medians = load_pickle(median_path)
    meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
    cached = load_pickle(HLCA_RES / "hlca_eval_30k_tokens.pkl")
    tokens = cached["tokens"] if isinstance(cached, dict) else cached
    if not np.array_equal(np.fromiter(map(len, tokens), dtype=int), meta["seq_len"].to_numpy()):
        raise ValueError("Metadata seq_len does not align with cached token sequences")
    model = BertForMaskedLM.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16,
                                            local_files_only=True).to("cuda").eval()
    model.requires_grad_(False)
    result = {
        "model": "Geneformer-V2-316M", "weights": str(GF_DIR), "panel_dir": str(HLCA_RES),
        "gene_package_dir": str(package), "gene_medians": str(median_path), "max_length": MAX_L,
        "batch_size": BS, "torch_version": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
        "experiment_a": run_a(model, meta, tokens, vocab, name2ens),
        "experiment_b": run_b(model, meta, tokens, vocab, medians),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "gpt_review_exp_ab_summary.json"
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=OUT_DIR, encoding="utf-8", delete=False) as stream:
            temp = Path(stream.name)
            json.dump(result, stream, allow_nan=False, indent=2)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
