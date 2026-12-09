import json
import anndata as ad

path = "/dev/shm/hlca_full.h5ad"
print(f"[AUDIT] Opening {path} in backed mode...")
adata = ad.read_h5ad(path, backed="r")
obs = adata.obs.copy()
var = adata.var.copy()

summary = {
    "n_obs": int(adata.n_obs),
    "n_vars": int(adata.n_vars),
    "var_index_sample": list(var.index[:10]),
    "var_columns": list(var.columns),
    "obs_columns": list(obs.columns),
}

key_cols = [
    c for c in [
        "donor_id", "disease", "sex", "age", "development_stage",
        "smoking_status", "BMI", "study", "dataset", "assay",
        "tissue", "ann_level_1", "ann_level_2", "ann_level_3",
        "cell_type", "suspension_type",
    ]
    if c in obs.columns
]
col_stats = {}
for c in key_cols:
    s = obs[c]
    non_null = int(s.notna().sum())
    vc = s.astype(str).value_counts().head(15).to_dict()
    col_stats[c] = {
        "non_null": non_null,
        "non_null_pct": round(100.0 * non_null / len(obs), 2),
        "nunique": int(s.nunique(dropna=True)),
        "top15": vc,
    }
summary["key_col_stats"] = col_stats

if "donor_id" in obs.columns:
    donors = obs.groupby("donor_id", observed=True).first()
    summary["n_unique_donors"] = int(len(donors))
    if "disease" in donors.columns:
        summary["donors_by_disease"] = (
            donors["disease"].astype(str).value_counts().head(20).to_dict()
        )
    donor_cov = {}
    for c in [
        "sex", "age", "development_stage", "smoking_status",
        "BMI", "study", "assay", "disease",
    ]:
        if c in donors.columns:
            vals = donors[c].astype(str)
            valid = ~vals.isin(["nan", "None", "unknown", "NA", ""])
            donor_cov[c] = {
                "valid_donors": int(valid.sum()),
                "valid_pct": round(100.0 * valid.sum() / len(donors), 2),
            }
    summary["donor_covariate_coverage"] = donor_cov

for out_json in [
    "/cloud/cloud-s3fs/zye/paper2_hlca/hlca_metadata_audit.json",
    "/cloud/cloud-ssd1/paper2_cross_model_validation/hlca_metadata_audit.json",
]:
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

print("[AUDIT] DONE")
print("n_obs:", summary["n_obs"], "n_vars:", summary["n_vars"], "n_donors:", summary.get("n_unique_donors"))
print("donors_by_disease:", summary.get("donors_by_disease"))
print("donor_covariate_coverage:", summary.get("donor_covariate_coverage"))
