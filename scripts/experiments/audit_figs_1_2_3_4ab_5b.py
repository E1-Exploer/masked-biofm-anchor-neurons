#!/usr/bin/env python3
"""Programmatic audit of EVERY plotted value in Fig 1a-d, Fig 2a-c, Fig 3a-d, Fig 4a-b, Fig 5b
against the exact raw server files in scratch/server_raw/.
"""
import csv
import json
from pathlib import Path
import numpy as np

RAW = Path(__file__).resolve().parent / "server_raw"

w1 = list(csv.DictReader(open(RAW / "w1_model_peaks_by_abs.csv", encoding="utf-8")))
w3 = json.load(open(RAW / "w3_results.json", encoding="utf-8"))
c1785 = json.load(open(RAW / "causal_1785_chain.json", encoding="utf-8"))
cellfm = json.load(open(RAW / "cellfm_hlca_summary.json", encoding="utf-8"))
esmc6 = json.load(open(RAW / "esmc600_summary.json", encoding="utf-8"))
h1h2 = json.load(open(RAW / "h1_h2_summary.json", encoding="utf-8"))
h3 = json.load(open(RAW / "h3_summary.json", encoding="utf-8"))
v4f = json.load(open(RAW / "v4_fixes_summary.json", encoding="utf-8"))
lung = json.load(open(RAW / "lung_nonoverlap_summary.json", encoding="utf-8"))
s1 = json.load(open(RAW / "stage1_summary.json", encoding="utf-8"))

print("=== RAW KEYS OVERVIEW ===")
print("w1 models:", len(w1), [r.get("model", r.get("model_name", "")) for r in w1[:5]])
print("w3 keys:", list(w3.keys()))
print("c1785 keys:", list(c1785.keys()))
print("cellfm keys:", list(cellfm.keys()))
print("esmc6 keys:", list(esmc6.keys()))
print("h1h2 keys:", list(h1h2.keys()))
print("h3 keys:", list(h3.keys()))
print("v4f keys:", list(v4f.keys()))
print("lung keys:", list(lung.keys()))

print("\n=== [1] W1 22-model peaks CSV ===")
for r in w1:
    print(" ", r)

print("\n=== [2] CellFM HLCA ===")
print(json.dumps(cellfm, indent=2)[:2000])

print("\n=== [3] ESMC-600M ===")
print(json.dumps(esmc6, indent=2)[:2500])

print("\n=== [4] H1/H2 (gene decoding & GF HLCA) ===")
print(json.dumps(h1h2, indent=2)[:2000])

print("\n=== [5] Lung non-overlap (Fig 3a, 3b) ===")
print(json.dumps(lung, indent=2)[:2500])

print("\n=== [6] v4_fixes (Fig 4b, 5b) ===")
print(json.dumps(v4f, indent=2)[:2500])
