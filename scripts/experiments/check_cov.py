import anndata as ad
obs = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r").obs
d = obs.groupby("donor_id", observed=True).first()
for c in ["sex", "age_or_mean_of_age_range", "smoking_status", "BMI", "assay", "core_or_extension", "study"]:
    s = d[c].astype(str)
    missing = s.str.lower().isin(["nan", "none", "unknown", "na", "", "not applicable"])
    print(f"{c}: valid={int((~missing).sum())}/{len(d)} ({100*(~missing).mean():.1f}%) | top5={s.value_counts().head(5).to_dict()}")
# Also check sex & age coverage specifically for normal vs pulmonary fibrosis vs COVID-19
for dis in ["normal", "pulmonary fibrosis", "COVID-19", "chronic obstructive pulmonary disease", "lung adenocarcinoma"]:
    sub = d[d["disease"].astype(str) == dis]
    s_ok = ~sub["sex"].astype(str).str.lower().isin(["nan", "none", "unknown", "na", ""])
    a_ok = ~sub["age_or_mean_of_age_range"].astype(str).str.lower().isin(["nan", "none", "unknown", "na", ""])
    sm_ok = ~sub["smoking_status"].astype(str).str.lower().isin(["nan", "none", "unknown", "na", ""])
    print(f"  [{dis}] n={len(sub)} | sex_ok={int(s_ok.sum())} | age_ok={int(a_ok.sum())} | smoking_ok={int(sm_ok.sum())}")
