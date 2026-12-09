# Masked Biological Foundation Models Evolve Anchor Neurons That Confound Clinical Interpretation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU Verification](https://img.shields.io/badge/CPU%20Theory%20Checks-2%2C113%20%2F%202%2C113%20Passed-brightgreen)](verification/check_unified_theory_v3.py)
[![Max Residual](https://img.shields.io/badge/Max%20Residual-1.83e--14-informational)](verification/unified_theory_v3_results.json)

Official code, source data, plotting scripts, and deterministic double-precision mathematical verification repository accompanying the manuscript:

> **Masked biological foundation models evolve anchor neurons that confound clinical interpretation**

---

## Reviewer Quick-Start: Direct Downloads & 10-Second Verification

| Resource | Purpose | Direct Link |
| :--- | :--- | :--- |
| **Unified Mathematical Appendix (PDF)** | Full proofs of **Theorems 1–8**, Eqs. `(1)–(35)`, and Supplementary Figs. A1–A2 | [docs/Supplementary_Note_Unified_Mathematical_Appendix_v3.pdf](docs/Supplementary_Note_Unified_Mathematical_Appendix_v3.pdf) |
| **Deterministic CPU Verifier** | Independently verifies **2,113 named checks** (`790` double-precision identities + `1,323` conditions across 15 archived theory and Supplementary Table 1–6 blocks; max error `1.83e-14`) | [verification/check_unified_theory_v3.py](verification/check_unified_theory_v3.py) |
| **501k Three-Seed $\alpha$-Sweep Verifier** | Independently recomputes Theorem-6 OLS bounds and $\alpha \in \{0.01, 0.1, 1.0, 10.0\}$ Ridge bounds across all 18 501k three-seed donor matrices (`3.2–7.5×` V7 vs. V4 reduction) | [verification/verify_501k_alpha_sweep.py](verification/verify_501k_alpha_sweep.py) |
| **Machine-Verified Results JSON** | Full numerical residuals, 31 canonical 297-donor bounds, and 80 training snapshots | [verification/unified_theory_v3_results.json](verification/unified_theory_v3_results.json) |
| **Fig. 2d Donor Source Data** | Per-donor, per-stratum real 15%-masked cross-entropy across 207 held-out / 206 paired lung donors | [source_data/SourceData_Fig2d_donor_masked_loss.csv](source_data/SourceData_Fig2d_donor_masked_loss.csv) |
| **Canonical 297-Donor Matrices** | Matched 297-donor (52 strict IPF / 245 normal, 25 studies) representations across `scGPT` & 150k `V0–V7` (plus 501k 3-seed matrices in `source_data/donor297_501k_3seeds/`) | [verification/v3_empirical_inputs/donor297_subspace_matrices/](verification/v3_empirical_inputs/donor297_subspace_matrices/) |
| **Pretraining Ablation Metrics** | Full 150k (`V0–V7`, 10 milestones) and 501,024-cell 3-seed (`s05/s06/s07`) evaluation tables | [source_data/](source_data/) |
| **Cross-Modal Masked-Loss Audit** | Real 15%-masked cross-entropy bounds on `NT-v2-500M`, `ESM-2-650M`, and `ESM-2-150M` | [source_data/t5_cross_modal_masked_loss_summary.json](source_data/t5_cross_modal_masked_loss_summary.json) |

### Run Full Mathematical & Empirical Verification on Any CPU (< 10 seconds, no GPU needed)

```bash
git clone https://github.com/E1-Exploer/masked-biofm-anchor-neurons.git
cd masked-biofm-anchor-neurons
pip install -r requirements.txt
python verification/check_unified_theory_v3.py
python verification/verify_501k_alpha_sweep.py
```

Expected output:
```text
2113 named checks passed (790 numerical, 1323 conditions).
Maximum absolute residual 1.8318679906315083e-14 at T6.scgpt_297donors_2peaks.original_study_design.
31 donor representations, 80 unique snapshots, 15 manuscript tables / 125 rows. Wrote unified_theory_v3_results.json.
```

*(On Windows PowerShell, run `$env:PYTHONUTF8 = $null` before `python` if a legacy UTF-8 `.pth` hook is installed.)*

---

## Core Scientific Findings Mapped to Code & Figures

| Manuscript Section | Main Finding | Experiment Scripts (`scripts/experiments/`) | Plotting Scripts (`scripts/plotting/`) |
| :--- | :--- | :--- | :--- |
| **Section 1 (Fig. 1)** | 22-model cross-modal anatomy across RNA, protein, DNA (incl. non-Softmax `CellFM-800M` & `ESMC`); causal falsification of entropy-neuron, scalar super-weight, and attention-sink hypotheses | `run_h1_h2_hlca.py`, `run_cellfm_hlca.py`, `run_sclong_anatomy_scan.py` | `generate_nmi_figures_final.py` |
| **Section 2 (Fig. 2, Table 1)** | Scale-emergent high-frequency background subtraction across 12 fixed-vocabulary MLMs (+ prospective `scLong-1B`), 207-donor masked-gene functional gain (`88.5%` constant-mean recovery), and cross-modal masked-loss bounds | `run_sec2_full_12model_bg_clamp.py`, `run_protein_causal_clamp.py`, `run_exp_a_donor_level.py`, `run_exp_ab_functional_and_downsampling.py`, `run_t5_cross_modal_masked_loss.py` | `plot_fig_cross_modal_bg.py` |
| **Sections 3–4 (Fig. 3, Table 2)** | Depth-coupled confounding across three single-cell generations in HLCA strict IPF (48 studies, 484 donors), canonical 297-donor omitted-depth bounds (Theorem 6), and zero-leakage / 7-disease / cross-tissue separation of `L16 #2969` & `L17 #4383` | `run_exp_c_unified_table2_audit.py`, `run_scgpt_hlca_deconf_and_clamp.py`, `run_hlca_disease_specificity_and_hallmark.py`, `run_hlca_l16_2969_biology.py`, `run_hlca_within_celltype_ipf.py`, `run_hlca_zeroshot_ifnb_transfer.py` | `generate_nmi_figures_final.py` |
| **Section 5 (Figs. 4–5, Table 3)** | 8-model × 9-scheme 8-bit/4-bit quantization audit, SHA-256 pre-registered prospective validation, and 6-checkpoint same-weight `MeanPool` bias amplification | `run_published_quant_downstream.py`, `run_all_models_prot_dna_quant.py`, `run_dna_and_cellfm_quant.py`, `run_esmc600_proteingym.py`, `run_stage2_frozen_rule.py`, `run_h4_m2_meanpool.py`, `run_ipf_myeloid_downstream.py` | `generate_fig4_fig5_from_raw.py` |
| **Section 6 (Fig. 6, Supp. Table 7)** | Matched-backbone Pre-LN 8-arm ablation (`V0–V7`, 150k cells, 10 milestones) & 501,024-cell 3-seed replication: decoder offloading + soft-capping (`V4`) vs. `98.0%–99.9%` constant-offset collapse (`V5/V6`) and variance-preserved Pareto frontier (`V7`) | `run_anchor_evolution_and_elimination.py`, `run_anchor_v6_and_500k_multiseed.py`, `extract_297donor_subspace_matrices.py` | `plot_anchor_evolution_and_elimination.py` |

---

## Repository Layout

```text
masked-biofm-anchor-neurons/
├── README.md                                           # This reviewer guide
├── LICENSE                                             # MIT License
├── requirements.txt                                    # Python dependencies (CPU & GPU)
├── verification/
│   ├── check_unified_theory_v3.py                      # Self-contained CPU verifier (2,113 checks: 790 numerical + 1,323 conditions)
│   ├── verify_501k_alpha_sweep.py                      # Independent 501k 3-seed Theorem-6 alpha-sweep & OLS verifier
│   ├── v3_empirical_inputs/                            # Frozen inputs for deterministic verification
│   └── unified_theory_v3_results.json                  # Reference verification output
├── scripts/
│   ├── experiments/                                    # 40 GPU experiment, clamping, auditing & pretraining scripts
│   └── plotting/                                       # 5 publication figure generation scripts (Figs. 1–6)
├── source_data/
│   ├── summaries/                                      # 26 clean raw summary JSON/CSV/log files driving figure scripts
│   ├── SourceData_Fig2d_donor_masked_loss.csv          # Donor-level masked-gene loss source table
│   ├── donor297_501k_3seeds/                           # 18 canonical 297-donor CSVs for 501k 3-seed V0/V4/V7
│   ├── pilot_metrics_150k_V0_V6.csv                    # 150k matched-backbone ablation (V0–V6)
│   ├── pilot_metrics_150k_V7.csv                       # 150k variance-preserved deconfounding (V7)
│   ├── pilot_trajectory_150k_10milestones.csv          # Complete 80 training milestone snapshots (V0–V7 × 10 steps)
│   ├── pilot_metrics_501k_s05.csv / s06.csv / s07.csv  # Full-scale 501,024-cell 3-seed replication
│   └── t5_cross_modal_masked_loss_summary.json         # Cross-modal real masked CE bounds (NT-v2, ESM-2)
└── docs/
    ├── Supplementary_Note_Unified_Mathematical_Appendix_v3.pdf
    ├── Supplementary_Note_Unified_Mathematical_Appendix_v3.md
    ├── anchor_validation.pdf                           # Supplementary Fig. A1
    └── anchor_evolution_and_elimination_validation.pdf # Supplementary Fig. A2
```

---

## Public Datasets & Pretrained Models

All external datasets and model checkpoints are publicly available de-identified resources (not bundled to keep this repository lightweight and GitHub-friendly):

- **Human Lung Cell Atlas (HLCA Full)** (`2,282,447` cells, 48 studies, 484 donors): [CELLxGENE HLCA](https://cellxgene.cziscience.com/)
- **ProteinGym Substitutions Benchmark**: [ProteinGym](https://proteingym.org/)
- **HepG2 LentiMPRA Regulatory DNA Sequences**: Agarwal et al. (*Nature*, 2025)
- **Pretrained Checkpoints**: `Geneformer-V2-316M` / `V2-104M` / `V1-10M`, `scGPT-53M`, `CellFM-800M`, `scLong-1B`, `ESM-2` (`8M–3B`), `ESMC` (`300M/600M`), `Nucleotide Transformer v2` (`50M–500M`), `DNABERT-2-117M`, `Caduceus-16L`, `C2S-Scale-2B`, `ProGen2-small`, `Evo2` (`1B/7B`) from their respective official HuggingFace / model hubs.

---

## License

Released under the [MIT License](LICENSE).
