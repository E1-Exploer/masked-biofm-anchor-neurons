#!/usr/bin/env python3
"""Fit the two specified Table 2 designs and strict study deletions on one HLCA panel.

Run: python run_exp_c_unified_table2_audit.py
The output includes the donor table, design specifications, and unrounded results.
"""

import hashlib
import json
import os
import pickle
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu


SEED = 2026
ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation")
HLCA_RES = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_h1_h2")
OUT_DIR = ROOT / "results_published_quant_downstream"
GF_DIR = Path("/cloud/cloud-ssd1/geneformer/weights")
CELLFM_DIR = Path("/cloud/cloud-s3fs/zye/paper2_hlca/results_cellfm")
MAX_L, BS = 512, 32
CHANNELS = {16: [2969], 17: [1785, 1326, 2415]}  # one-based layers
TECH = ["seq_len", "b2m_rank", "ribo_top50", "mito_top50", "ifn_count", "fib_count"]
# Match the published 7-disease script's case-insensitive ann_level_3 indicators.
COMPOSITION = {
    "frac_epi": "Epithel|AT1|AT2|Basal|Cilia|Secretory|Club",
    "frac_imm": "Macro|Mono|T cell|B cell|NK|Dendritic|Mast|Plasma|Lymph|Myeloid|Immune",
    "frac_endo": "Endothel|EC ",
}
FORMULAS = {
    "full_table2": TECH + list(COMPOSITION),
    "seven_disease": ["seq_len", *COMPOSITION],
}
# Computed from the workspace copy of the specified published parquet. This pins
# membership and group jointly, so a different set with the same counts fails.
COHORT_SHA256 = "5fd328b506c2e83cb6f262cef5d2db74040b073fb4a1b77f6a70ac542eb68f76"


def cohort_digest(labels):
    pairs = sorted((str(d), int(label)) for d, label in labels.items())
    payload = json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonical_cohort(meta):
    fields = ["disease", "lung_condition", "study", "assay"]
    cols = ["donor_id", *fields]
    if meta[cols + ["orig_idx"]].isna().any().any() or not meta.orig_idx.is_unique:
        raise ValueError("Missing donor metadata or non-unique original cell indices.")
    groups = meta.groupby("donor_id", observed=True, sort=True)
    if (len(meta), groups.ngroups) != (35649, 449):
        raise ValueError(f"Unexpected panel size: {len(meta)} cells, {groups.ngroups} donors.")
    # Both published donor analyses use the first label in the cached row order.
    # Do this before any filtering, including filtering cells with normal labels.
    labels = groups[fields].first().astype(str)
    labels.index = labels.index.astype(str)
    ipf = labels.lung_condition.eq("IPF")
    normal = labels.disease.eq("normal")
    donors = labels.loc[ipf | normal].copy()
    donors["is_ipf"] = ipf.loc[donors.index].astype(int)
    any_normal = set(meta.loc[meta.disease.eq("normal"), "donor_id"].astype(str))
    any_ipf = set(meta.loc[meta.lung_condition.eq("IPF"), "donor_id"].astype(str))
    mixed = groups[fields].nunique().gt(1).any(axis=1)
    mixed_cells = meta.loc[meta.donor_id.isin(mixed[mixed].index), cols].astype(str)
    mixed_counts = mixed_cells.value_counts(sort=False).rename("n_cells").reset_index()
    diagnostics = {
        "any_normal_cell_n_donors": len(any_normal),
        "any_ipf_cell_n_donors": len(any_ipf),
        "any_normal_but_not_donor_normal": sorted(any_normal - set(labels.index[normal])),
        "mixed_label_cell_counts": mixed_counts.to_dict("records"),
        "first_labels_of_mixed_donors": labels.loc[mixed[mixed].index].reset_index().to_dict("records"),
        "membership_sha256": cohort_digest(donors.is_ipf),
    }
    studies = sorted(donors.loc[donors.is_ipf.eq(1), "study"].unique())
    counts = (int(ipf.sum()), int(normal.sum()), len(donors), len(studies))
    if (ipf & normal).any() or counts != (52, 245, 297, 4) or diagnostics["membership_sha256"] != COHORT_SHA256:
        raise ValueError(f"Canonical donor audit failed. IPF/normal/union/IPF studies={counts}, "
                         f"details={json.dumps(diagnostics)}")

    # Preserve positional indices into the token cache; include ALL rows of each donor.
    cells = meta.loc[meta.donor_id.isin(donors.index)].copy()
    cells["donor_id"] = cells.donor_id.astype(str)
    if not np.isfinite(cells[TECH].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite cell-level technical covariate.")
    for col, pattern in COMPOSITION.items():
        cells[col] = cells.ann_level_3.str.contains(pattern, case=False, na=False).astype(float)
    grouped = cells.groupby("donor_id", sort=False)
    donors = donors.join(grouped[TECH + list(COMPOSITION)].mean())
    donors["n_cells"] = grouped.size()
    donors["cell_studies"] = grouped.study.agg(lambda x: sorted(set(x.astype(str))))
    if donors.n_cells.sum() != len(cells) or donors.isna().any().any():
        raise ValueError("Incomplete donor aggregation.")
    return cells, donors, studies, diagnostics


def geneformer_activations(meta, cells):
    import torch
    from transformers import BertForMaskedLM

    with (HLCA_RES / "hlca_eval_30k_tokens.pkl").open("rb") as f:
        cache = pickle.load(f)
    tokens = cache["tokens"] if isinstance(cache, dict) else cache
    if len(tokens) != len(meta) or not np.array_equal([len(t) for t in tokens], meta.seq_len):
        raise ValueError("Length mismatch between token cache and metadata in saved row order.")
    with (GF_DIR / "token_dictionary_gc104M.pkl").open("rb") as f:
        vocab = pickle.load(f)
    pad, cls, eos = vocab["<pad>"], vocab.get("<cls>", 2), vocab.get("<eos>", 3)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Geneformer inference requires a BF16-capable CUDA GPU.")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    model = BertForMaskedLM.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16,
                                            local_files_only=True).to("cuda").eval()
    model.requires_grad_(False)
    out, captured = {}, {}
    for layer, channels in CHANNELS.items():
        for ch in channels:
            out[f"L{layer}_{ch}"] = []

    def hook_for(layer, channels):
        def capture(_module, args):
            captured[layer] = args[0][:, 0, channels].float().cpu().numpy()
        return capture

    with torch.inference_mode(), ExitStack() as stack:
        for layer, channels in CHANNELS.items():
            module = model.bert.encoder.layer[layer - 1].output.dense
            stack.enter_context(module.register_forward_pre_hook(hook_for(layer, channels)))
        for start in range(0, len(cells), BS):
            indices = cells.index[start:start + BS]
            seqs = [np.asarray(tokens[i]) for i in indices]
            length = min(MAX_L, max(map(len, seqs)))
            ids = np.full((len(seqs), length), pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for j, seq in enumerate(seqs):
                if (seq.ndim != 1 or seq.dtype.kind not in "iu" or seq.size < 2 or
                        seq[0] != cls or seq[-1] != eos or
                        np.any(seq < 0) or np.any(seq >= model.config.vocab_size)):
                    raise ValueError(f"Invalid Geneformer sequence at cache index {indices[j]}.")
                n = min(length, len(seq))
                ids[j, :n] = seq[:n]
                mask[j, :n] = 1
            captured.clear()
            model.bert(input_ids=torch.from_numpy(ids).cuda(), attention_mask=torch.from_numpy(mask).cuda())
            for layer, channels in CHANNELS.items():
                for j, ch in enumerate(channels):
                    out[f"L{layer}_{ch}"].append(captured[layer][:, j])
    cell_acts = pd.DataFrame({name: np.concatenate(parts) for name, parts in out.items()},
                             index=cells.index, dtype=np.float64)
    if not np.isfinite(cell_acts.to_numpy()).all():
        raise ValueError("Nonfinite Geneformer FC2 input.")
    return cell_acts.groupby(cells.donor_id, sort=False).mean(), {
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
        "dtype": "bfloat16", "max_context_tokens": MAX_L, "batch_size": BS,
    }


def make_design(donors, formula):
    design = pd.DataFrame({"intercept": 1., "is_ipf": donors.is_ipf.astype(float)}, index=donors.index)
    constants = []
    for col in FORMULAS[formula]:
        v = donors[col].astype(float)
        sd = v.std(ddof=0)
        if sd == 0:
            constants.append(col)
        else:
            design[col] = (v - v.mean()) / sd
    study = donors.study
    if formula == "full_table2":
        study = study.where(study.map(study.value_counts()) >= 3, "OTHER_STUDY")
        factors = {"assay": donors.assay, "study": study}
    else:
        factors = {"study": study}
    levels = {}
    for factor, v in factors.items():
        levels[factor] = sorted(v.unique())
        for level in levels[factor][1:]:
            design[f"{factor}={level}"] = (v == level).astype(float)
    rank = int(np.linalg.matrix_rank(design))
    nuisance_rank = int(np.linalg.matrix_rank(design.drop(columns="is_ipf")))
    if rank == nuisance_rank or rank >= len(donors):
        raise ValueError(f"IPF contrast or residual variance not estimable for {formula}.")
    return design, {"columns": design.columns.tolist(), "rank": rank, "factor_levels": levels,
                    "df_resid": len(donors) - rank, "constant_terms_omitted": constants}


def designs_for_folds(donors, studies):
    designs, info = {}, {}
    for held in [None, *studies]:
        fold = donors if held is None else donors.loc[~donors.cell_studies.map(lambda ss: held in ss)]
        key = "all" if held is None else held
        designs[key], info[key] = {}, {
            "n_ipf": int(fold.is_ipf.sum()), "n_normal": int(fold.is_ipf.eq(0).sum()),
            "membership_sha256": cohort_digest(fold.is_ipf),
            "excluded_donor_ids": sorted(set(donors.index) - set(fold.index)),
        }
        for formula in FORMULAS:
            designs[key][formula], info[key][formula] = make_design(fold, formula)
    return designs, info


def fit_contrast(outcome, design):
    y = outcome.loc[design.index].to_numpy(dtype=np.float64)
    sd = float(y.std())
    if sd == 0:
        return {"status": "constant_outcome", "p": None}
    fit = sm.OLS((y - y.mean()) / sd, design, missing="raise").fit()
    beta, se, p = (float(series["is_ipf"]) for series in (fit.params, fit.bse, fit.pvalues))
    ci = fit.conf_int().loc["is_ipf"].to_numpy()
    if not np.isfinite([beta, se, *ci, p, fit.rsquared]).all():
        raise ValueError("Nonfinite OLS result for a nonconstant outcome.")
    return {"status": "ok", "beta": beta, "se": se, "ci95": ci.tolist(),
            "raw_beta": beta * sd, "raw_ci95": (ci * sd).tolist(), "p": p,
            "r_squared": float(fit.rsquared), "n_donors": int(fit.nobs)}


def analyze_outcome(outcome, donors, studies, designs):
    if not outcome.index.equals(donors.index) or not np.isfinite(outcome.to_numpy(dtype=float)).all():
        raise ValueError("Endpoint must have one finite value for each canonical donor in order.")
    ipf = donors.is_ipf.eq(1)
    u, p = mannwhitneyu(outcome[ipf], outcome[~ipf], alternative="two-sided")
    result = {"mann_whitney": {"u_ipf": float(u), "p_two_sided": float(p),
                               "mean_ipf": float(outcome[ipf].mean()),
                               "mean_normal": float(outcome[~ipf].mean())}}
    for formula in FORMULAS:
        folds = {st: fit_contrast(outcome, designs[st][formula]) for st in studies}
        ps = [f["p"] for f in folds.values() if f["p"] is not None]
        result[formula] = {"all": fit_contrast(outcome, designs["all"][formula]), "loso": folds,
                           "n_loso_p_lt_0_05": sum(p < 0.05 for p in ps),
                           "n_loso_estimable": len(ps), "n_loso_total": len(studies)}
    return result


def table_references(obj):
    """Find explicitly named CSV/parquet resources inside a summary."""
    if isinstance(obj, dict):
        for value in obj.values():
            yield from table_references(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from table_references(value)
    elif isinstance(obj, str) and obj.lower().endswith((".csv", ".parquet")):
        yield Path(obj)


ACT_NAMES = ("activation", "mean_activation", "activation_mean", "act", "mean_act",
             "act_mean", "donor_mean", "cls_activation", "cls_act", "mean_cls_activation")
ACT_LABEL = re.compile(r"(?:^|[^a-z0-9])(?:act|activation)(?:$|[^a-z0-9])", re.I)
CHANNEL_NAME = re.compile(r"(?:^|[^a-z0-9])(?:l|layer)[ _-]*\d+[ _:#.\-/]+"
                          r"(?:(?:ch(?:annel)?|mincv|neuron)[ _:#.\-/]*)?\d+(?:$|[^0-9])", re.I)


def donor_endpoints(table, model_name, attributed, donor_index):
    """Read wide channel columns or long donor/layer/channel/activation tables."""
    if table.index.name == "donor_id" and "donor_id" not in table:
        table = table.reset_index()
    table = table.rename(columns=lambda c: str(c).strip())
    lookup = {c.lower(): c for c in table}
    model = model_name.lower()
    if "model" in lookup:
        table = table.loc[table[lookup["model"]].astype(str).str.contains(model, case=False, regex=False)]
        if table.empty:
            return {}, "no rows with this model label"
        attributed = True
    id_col = lookup.get("donor_id", lookup.get("donor"))
    if id_col is None and "unnamed: 0" in lookup:
        first = lookup["unnamed: 0"]
        if table[first].isin(donor_index).any():
            id_col = first
    if id_col is None:
        return {}, "no donor_id column or named index"
    table = table.copy()
    table[id_col] = table[id_col].astype(str)
    if any(c in lookup for c in ("orig_idx", "cell_id", "observation_joinid")) and table[id_col].duplicated().any():
        return {}, "cell-level rows"
    value = next((lookup[k] for k in (*ACT_NAMES, "value", "mean") if k in lookup), None)
    channel = next((lookup[k] for k in ("channel", "ch", "channel_id", "neuron", "neuron_id", "feature")
                    if k in lookup), None)
    if attributed and value and channel:
        feature_keys = ([lookup["layer"]] if "layer" in lookup else []) + [channel]
        if table[feature_keys].isna().any().any():
            return {}, "missing channel or layer identifier"
        endpoints = {}
        for key, rows in table.groupby(feature_keys, observed=True, sort=True):
            parts = key if isinstance(key, tuple) else (key,)
            tag = str(parts[0]) if len(parts) == 1 else f"L{parts[0]}_{parts[1]}"
            endpoints[tag] = rows.set_index(id_col)[value]
        return endpoints, None
    outcomes = []
    for col in table:
        lower = col.lower()
        tags = [tag for tag in ("cellfm", "scgpt") if tag in lower]
        if (tags and model not in tags) or (not tags and not attributed):
            continue
        if CHANNEL_NAME.search(col) or lower in ACT_NAMES or ACT_LABEL.search(col):
            outcomes.append(col)
    indexed = table.set_index(id_col)
    return {col: indexed[col] for col in outcomes}, None if outcomes else "no identifiable activation columns"


def optional_model(model, donors, studies, designs):
    """Only identified donor activation measurements are eligible for the shared fits."""
    is_cellfm = model == "CellFM"
    base = CELLFM_DIR if is_cellfm else OUT_DIR
    summary = base / ("cellfm_hlca_summary.json" if is_cellfm else "scgpt_hlca_deconf_clamp_summary.json")
    search_dirs = list(dict.fromkeys([base, OUT_DIR]))
    report = {"search_directories": [str(p) for p in search_dirs], "summary": str(summary),
              "summary_present": summary.is_file(), "tables": {}}
    referenced = set()
    if summary.is_file():
        with summary.open(encoding="utf-8") as f:
            for ref in table_references(json.load(f)):
                referenced.add(ref if ref.is_absolute() else summary.parent / ref)
    candidates = set(referenced)
    for folder in search_dirs:
        if folder.is_dir():
            candidates.update(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".parquet"})
    fits = 0
    for path in sorted(candidates):
        relative = str(path.relative_to(base)) if path.is_relative_to(base) else str(path)
        other_model = "scgpt" if is_cellfm else "cellfm"
        if other_model in relative.lower() and model.lower() not in relative.lower() and path not in referenced:
            continue
        rec = {}
        report["tables"][str(path)] = rec
        if not path.is_file():
            rec["status"] = "referenced table missing"
            continue
        tab = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
        attributed = ((is_cellfm and path.is_relative_to(CELLFM_DIR)) or path in referenced
                      or model.lower() in relative.lower())
        endpoints, message = donor_endpoints(tab, model, attributed, donors.index)
        if not endpoints:
            rec.update(status=message, columns=list(map(str, tab.columns)))
            continue
        rec["endpoints"] = {}
        for feature, series in endpoints.items():
            matched = series.loc[series.index.isin(donors.index)]
            missing = sorted(set(donors.index) - set(matched.index))
            dup = sorted(set(matched.index[matched.index.duplicated()]))
            if missing or dup:
                rec["endpoints"][feature] = {"status": "incomplete or duplicated donor measurements",
                                             "missing_donor_ids": missing, "duplicated_donor_ids": dup}
                continue
            values = pd.to_numeric(matched.reindex(donors.index), errors="raise").astype(float)
            if not np.isfinite(values).all():
                rec["endpoints"][feature] = {"status": "nonfinite donor measurements",
                                             "donors": values.index[~np.isfinite(values)].tolist()}
                continue
            rec["endpoints"][feature] = {
                "status": "fitted", "n_source_rows": len(series), "n_analysis_donors": len(values),
                "values_in_canonical_donor_order": values.tolist(),
                "results": analyze_outcome(values, donors, studies, designs),
            }
            fits += 1
    report["status"] = ("fitted" if fits else
                        "no donor-level activation endpoint with one finite value for each of the 297 donors")
    report["n_endpoints_fitted"] = fits
    return report


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(SEED)
    meta = pd.read_parquet(HLCA_RES / "hlca_eval_30k_meta.parquet").reset_index(drop=True)
    cells, donors, studies, diagnostics = canonical_cohort(meta)
    print(f"Canonical cohort verified: {len(cells)} cells, 52 IPF, 245 normal, {len(studies)} IPF studies.",
          flush=True)
    designs, fold_info = designs_for_folds(donors, studies)
    acts, inference = geneformer_activations(meta, cells)
    acts = acts.reindex(donors.index)
    result = {
        "seed": SEED, "source_metadata": str(HLCA_RES / "hlca_eval_30k_meta.parquet"),
        "membership_rule": "First disease, lung_condition, study and assay per donor in cached parquet "
                           "order, as in the published scripts. Keep lung_condition == IPF or disease == "
                           "normal. Include all cached cells for each retained donor.",
        "n_donors": len(donors), "n_cells": len(cells), "n_ipf": int(donors.is_ipf.sum()),
        "n_normal": int(donors.is_ipf.eq(0).sum()), "ipf_studies": studies,
        "cohort_diagnostics": diagnostics,
        "analysis": {
            "shared_outcome": "Mean [CLS] FC2 input over all cached cells per donor. Both "
                              "formulas use the same leading 512 tokens (7-disease context; the "
                              "historical Stage 1 extraction used up to 2048).",
            "outcome_units": "beta = IPF minus normal in donor SD units; raw_beta in activation units. "
                             "is_ipf is 0/1 in both fits. Covariates and outcome use population SD "
                             "within the current fit. SE, CI and two-sided p use classical OLS.",
            "composition": {"source": "ann_level_3, case-insensitive regex, missing labels count as "
                                      "nonmatches in denominator of all donor cells", "patterns": COMPOSITION},
            "formulas": {k: {"standardized_terms": v, "binary_term": "is_ipf", "intercept": True,
                             "categorical_terms": (["assay", "study (pool levels with <3 donors in fit)"]
                                                   if k == "full_table2" else ["study (all levels)"])}
                         for k, v in FORMULAS.items()},
            "study_and_assay_coding": "First alphabetical level is the reference. Both designs implement "
                                      "the requested covariate lists. The historical Stage 1 design used "
                                      "different composition terms and standardized the disease indicator. "
                                      "The historical 7-disease code screened study levels for >=3 donors.",
            "loso": "Omit every donor contributing any cells to the held study, including donors "
                    "assigned to another first study. Rebuild designs and rare-study pools in each fold. "
                    "Count two-sided p < 0.05 over the four IPF-bearing study deletions.",
            "designs_and_folds": fold_info,
        },
        "canonical_donor_table": donors.join(acts).reset_index().to_dict("records"),
        "Geneformer-V2-316M": {
            "inference": inference,
            "endpoints": {name: analyze_outcome(acts[name], donors, studies, designs) for name in acts},
        },
    }
    for model in ("scGPT", "CellFM"):
        result[model] = optional_model(model, donors, studies, designs)
    destination = OUT_DIR / "unified_table2_297donors_summary.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile("w", dir=OUT_DIR, suffix=".tmp", encoding="utf-8", delete=False) as f:
            temp = Path(f.name)
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        temp.replace(destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
