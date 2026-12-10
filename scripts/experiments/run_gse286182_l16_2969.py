#!/usr/bin/env python3
"""Experiment C: Zero-shot external audit of Geneformer-V2-316M L16 #2969 (and L17 #1785 control)
on GSE286182 (8 IPF patients, 23 microCT-scored lung tissue cores, all epithelial subtypes)."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch
from transformers import BertForMaskedLM

ROOT = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/runs/gse286182_2415")
sys.path.insert(0, str(ROOT))
from regional_stats import evaluate
from run_model import WEIGHTS, tokenize, tensor_batch

OUT_DIR = Path("/cloud/cloud-ssd1/paper2_cross_model_validation/results/incremental_audits")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    full = pd.read_csv(ROOT / "rds_metadata.tsv.gz", sep="\t", low_memory=False, dtype=str)
    # Use the exact same linkage rules as prepare_cells.py
    linkage = json.loads((ROOT / "linkage.json").read_text())
    fields = linkage["fields"]
    g = full.copy()
    for rule in fields.get("require", []):
        fld, val = rule.split("=", 1)
        g = g[g[fld] == val].copy()

    spec = pd.read_csv(ROOT / "geo_cores.tsv", sep="\t", dtype=str)
    spec = spec[spec.condition == "IPF"].set_index("sample")
    keys = {k: re.compile(r"(?<!\d)" + re.escape(k).replace("_", r"[_ .-]") + r"(?!\d)") for k in spec.index}

    def core_key(text):
        matches = [k for k, rx in keys.items() if rx.search(str(text))]
        return matches[0] if len(matches) == 1 else None

    mapping = {v: core_key(v) for v in g[fields["sample"]].dropna().unique()}
    g["core"] = g[fields["sample"]].map(mapping)
    g = g[g.core.notna()].copy()
    g["patient"] = g.core.map(spec.subject)
    g["subtype"] = g[fields["label"]].astype(str)
    g["density"] = pd.to_numeric(g[fields["density"]], errors="coerce")
    g["damage"] = -g["density"]
    g = g[g.damage.notna() & g.subtype.notna()].copy()

    present = set((ROOT / "rna_cells.txt").read_text().splitlines())
    g = g[g.cell_id.isin(present)].copy()
    print("Total eligible epithelial nuclei in GSE286182:", len(g), "subtypes:", g.subtype.value_counts().to_dict(), flush=True)

    # Sample up to 150 nuclei per (core, subtype) for fast, balanced, reproducible audit
    rng = np.random.default_rng(20261209)
    sampled_idx = []
    for (_, _), grp in g.groupby(["core", "subtype"]):
        if len(grp) <= 150:
            sampled_idx.extend(grp.index.tolist())
        else:
            sampled_idx.extend(rng.choice(grp.index.to_numpy(), size=150, replace=False).tolist())
    inp = g.loc[sorted(sampled_idx)].reset_index(drop=True)
    print(f"Sampled {len(inp)} nuclei across {inp.core.nunique()} cores, {inp.patient.nunique()} patients", flush=True)

    seqs, _, pad = tokenize(inp, "token_mapping.json")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = BertForMaskedLM.from_pretrained(
        str(WEIGHTS), local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().cuda()
    # Need up to layer 17 (0-indexed 16 for L17 #1785, 15 for L16 #2969)
    model.bert.encoder.layer = model.bert.encoder.layer[:17]
    fc16 = model.bert.encoder.layer[15].output.dense
    fc17 = model.bert.encoder.layer[16].output.dense

    ordered = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    act_2969 = np.full(len(inp), np.nan, dtype=np.float64)
    act_1785 = np.full(len(inp), np.nan, dtype=np.float64)

    with torch.inference_mode():
        pos = 0
        bs = 32
        while pos < len(ordered):
            ix = ordered[pos:pos + bs]
            def save16(_, a):
                act_2969[ix] = a[0][:, 0, 2969].float().cpu().numpy()
            def save17(_, a):
                act_1785[ix] = a[0][:, 0, 1785].float().cpu().numpy()
            h16 = fc16.register_forward_pre_hook(save16)
            h17 = fc17.register_forward_pre_hook(save17)
            try:
                t, m = tensor_batch(ix, seqs, pad)
                model.bert(t, attention_mask=m)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                continue
            finally:
                h16.remove()
                h17.remove()
            pos += len(ix)
            if pos % 2048 == 0 or pos == len(ordered):
                print(f"Processed {pos}/{len(ordered)} nuclei", flush=True)

    inp["act_2969"] = act_2969
    inp["act_1785"] = act_1785
    inp["log_umi"] = np.log1p(pd.to_numeric(inp["nUMI"], errors="coerce").fillna(0))
    inp["log_genes"] = np.log1p(pd.to_numeric(inp["nGene"], errors="coerce").fillna(0))

    # 1. Subtype profile of L16 #2969
    sub_profile = {}
    for st, grp in inp.groupby("subtype"):
        sub_profile[st] = {
            "n": int(len(grp)),
            "l16_2969_mean": float(grp.act_2969.mean()),
            "l16_2969_sd": float(grp.act_2969.std()),
            "l16_2969_pos_frac": float((grp.act_2969 > 0).mean()),
            "l17_1785_mean": float(grp.act_1785.mean()),
        }

    # Airway (Secretory + SecretorySFTPB + Basal) vs Alveolar (ATII + ATI) Mann-Whitney
    airway = inp[inp.subtype.isin(["Secretory", "SecretorySFTPB", "Basal"])]["act_2969"]
    alveolar = inp[inp.subtype.isin(["ATII", "ATI"])]["act_2969"]
    mwu = stats.mannwhitneyu(airway, alveolar, alternative="two-sided")

    # 2. Within-patient regional fibrosis damage tracking (exact patient-permutation protocol)
    regional_out = {}
    for label, mask_sub in [
        ("All_Epithelial", np.ones(len(inp), dtype=bool)),
        ("Airway_Sec_Basal", inp.subtype.isin(["Secretory", "SecretorySFTPB", "Basal"]).to_numpy()),
        ("Secretory_all", inp.subtype.isin(["Secretory", "SecretorySFTPB"]).to_numpy()),
        ("Secretory", (inp.subtype == "Secretory").to_numpy()),
        ("Basal", (inp.subtype == "Basal").to_numpy()),
        ("AberrantBasaloid", (inp.subtype == "AberrantBasaloid").to_numpy()),
        ("ATII", (inp.subtype == "ATII").to_numpy()),
    ]:
        sub_df = inp[mask_sub]
        cores = sub_df.groupby(["patient", "core"], as_index=False).agg(
            n=("act_2969", "size"),
            a=("act_2969", "mean"),
            damage=("damage", "first"),
            log_umi=("log_umi", "mean"),
            log_genes=("log_genes", "mean"),
        )
        cores = cores[cores.n >= 10]
        if cores.patient.nunique() >= 4:
            _, res = evaluate(cores)
            regional_out[label] = res
        else:
            regional_out[label] = {"skipped": f"only {cores.patient.nunique()} patients with >=10 nuclei"}

    summary = {
        "n_sampled_nuclei": int(len(inp)),
        "subtype_profile": sub_profile,
        "airway_vs_alveolar_l16_2969": {
            "airway_mean": float(airway.mean()),
            "alveolar_mean": float(alveolar.mean()),
            "mwu_p": float(mwu.pvalue),
        },
        "within_patient_damage_tracking_l16_2969": regional_out,
    }
    out_json = OUT_DIR / "gse286182_l16_2969_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("\n=== GSE286182 L16 #2969 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
