#!/usr/bin/env python3
"""Independently reproduce Theorem-6 OLS bounds and alpha-sweep Ridge omitted-depth bounds
across all 18 canonical 297-donor matrices from the 501,024-cell three-seed replication."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCH = REPO_ROOT / "verification" / "v3_empirical_inputs" / "unified_table2_297donors_summary.json"
MAT_DIR = REPO_ROOT / "source_data" / "donor297_501k_3seeds"
ALPHAS = [0.01, 0.1, 1.0, 10.0]


def main():
    arch = json.loads(ARCH.read_text(encoding="utf-8"))
    table = pd.DataFrame(arch["canonical_donor_table"]).set_index("donor_id")
    n = len(table)
    H = table["is_ipf"].to_numpy(dtype=np.float64)
    D = table["seq_len"].to_numpy(dtype=np.float64)
    studies = table["study"].astype(str).to_numpy()
    dummies = pd.get_dummies(studies, drop_first=True, dtype=np.float64).to_numpy()
    W = np.column_stack([np.ones(n, dtype=np.float64), dummies])
    Qw, _ = np.linalg.qr(W, mode="reduced")
    MW = np.eye(n) - Qw @ Qw.T

    h = MW @ H
    d = MW @ D
    a = float((h @ d) / (h @ h))
    r = d - a * h
    u = r / np.linalg.norm(r)
    B_max = float(np.sqrt(n) * abs(a) / np.linalg.norm(r))
    print(f"Canonical design: n={n}, rank(W)={W.shape[1]}, residual_df={n - W.shape[1]}, B_max={B_max:.6f}")

    rows = []
    for var in ["V0_StdPreLN", "V4_BypassPlusCap", "V7_VarPreservedDeconf"]:
        for pool in ["cls", "mean"]:
            ols_vals = []
            ridge_vals = {al: [] for al in ALPHAS}
            for sd in ["s05", "s06", "s07"]:
                fn = MAT_DIR / f"r3_500k_{sd}_{var}_297donors_{pool}.csv"
                df_z = pd.read_csv(fn).set_index("donor_id").loc[table.index]
                Z = df_z.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
                X = MW @ Z
                Qx, _ = np.linalg.qr(X, mode="reduced")
                ols_b = float(B_max * np.linalg.norm(Qx.T @ u))
                ols_vals.append(ols_b)

                sd_col = np.std(X, axis=0) + 1e-5
                Xs = X / sd_col
                p = Xs.shape[1]
                K = (Xs @ Xs.T) / float(p)
                evals, evecs = np.linalg.eigh(K)
                evals = np.maximum(evals, 0.0)
                proj2 = (evecs.T @ u) ** 2
                for al in ALPHAS:
                    J = float(np.sum((evals / (evals + al)) * proj2))
                    ridge_vals[al].append(float(B_max * np.sqrt(max(J, 0.0))))
            row = {
                "variant": var,
                "readout": pool,
                "ols_min": min(ols_vals),
                "ols_max": max(ols_vals),
                **{f"ridge_{al}": float(np.mean(ridge_vals[al])) for al in ALPHAS},
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    print("\n501k Three-Seed Summary (OLS range & mean B_Ridge across alpha):")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nV4 / V7 Ridge Reduction Ratios (three-seed means):")
    for pool in ["cls", "mean"]:
        r_v4 = df[(df.variant == "V4_BypassPlusCap") & (df.readout == pool)].iloc[0]
        r_v7 = df[(df.variant == "V7_VarPreservedDeconf") & (df.readout == pool)].iloc[0]
        ratios = [r_v4[f"ridge_{al}"] / r_v7[f"ridge_{al}"] for al in ALPHAS]
        print(f"  {pool:4s}: " + ", ".join(f"alpha={al}: {rt:.2f}x" for al, rt in zip(ALPHAS, ratios)))


if __name__ == "__main__":
    main()
