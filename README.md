# SAQC: Energy-Aware Multi-Objective Feature Selection and Physical-Constraint Adaptive Sensing for Wearable Sleep Staging

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Code, energy DAG configuration, precomputed experimental artifacts, and manuscript sources for **SAQC (2027)** — *"Energy-Aware Multi-Objective Feature Selection and Physical-Constraint Adaptive Sensing for Wearable Sleep Staging"* (Department of Computer Engineering & Information Technology, Veermata Jijabai Technological Institute, Mumbai).

---

## Overview

Wrist-worn sleep staging devices face steep energy constraints because optical photoplethysmography (PPG) draws substantially more power than three-axis accelerometry (ACC). Standard classifiers run every sensor continuously, ignoring shared DSP preprocessing pipelines and night-level sleep architecture errors.

This repository implements a leak-free, five-stage experimental pipeline on **100 clinical subjects (80,096 30-second epochs)** from the **DREAMT 64 Hz** dataset under **5-fold subject-grouped cross-validation**:

1. **Group-Structured Analytical Energy DAG (`configs/energy_registry.yaml`)**: Charges physical sensor front-ends (`ACC`, `TEMP`, `EDA`, `PPG`) and shared DSP nodes (`acc_mag_filter`, `acc_spectral_fft`, `ppg_bandpass`, `ppg_peaks_ibi`, `ppg_spectral_fft`, `eda_filter_scr`, `temp_stats`, `cross_sync`) **once per active group** across 40 multi-modal features, plus marginal per-feature costs. All energy values are expressed strictly in **analytical relative units (not mJ)**.
2. **Nested Tri-Objective NSGA-II Feature Selection**: Jointly minimizes epoch loss ($1 - \kappa$), composite normalized error across six night-level clinical endpoints (`TST`, `SE`, `SOL`, `WASO`, `REM%`, `N3%`), and group-structured energy using inner training splits only.
3. **Causal 3-Tier Entropy-Gated Sensing Cascade**: Simulates sequential runtime sensing (`ACC-Only` $\rightarrow$ `ACC+PPG` $\rightarrow$ `Multi-Modal`) under realistic physical constraints: `15 s` optical warm-up latency, `5 min` dwell hysteresis, and causal Signal Quality Index (SQI) fallback.

---

## Pipeline Architecture

| Stage | Script | Description |
|---|---|---|
| **Stage 1** | `src/s1_ingest_qc.py` | Ingests 64 Hz DREAMT recordings, strips pre-sleep Preparation (`P`) epochs, maps 5-class AASM labels to 3 classes (`Wake`, `NREM`, `REM`), computes cardiac-band SQI, and caches `artifacts/cached_epochs.parquet`. |
| **Stage 2** | `src/s2_features_energy.py` | Extracts 40 multi-modal features across 5 domains (`PPG`: 20, `ACC`: 12, `EDA`: 4, `TEMP`: 3, `CROSS`: 1) and validates the group-structured energy DAG. |
| **Stage 3** | `src/s3_baselines_cv.py` | Evaluates 5-fold subject-grouped LightGBM baselines: Full Set, ACC-Only, PPG-Only, Majority Class, Greedy cost-efficiency, budgeted mRMR, and Random subsets (10%, 25%, 50%, 75% energy budgets). |
| **Stage 4** | `src/s4_nsga2_pareto.py` | Runs nested tri-objective NSGA-II (`pymoo`) on inner splits to discover Pareto-optimal feature masks. |
| **Stage 5** | `src/s5_cascade_plots.py` | Simulates the 3-tier causal entropy-gated cascade, performs constraint ablations, and generates tables and figures. |
| **Stage 10** | `src/s10_final_paper_additions.py` | Computes 5-epoch temporal context comparisons, paired statistical tests, and hypervolume metrics. |
| **Utilities** | `src/s11_polish_artifacts.py`, `src/s12_vector_arch.py` | Artifact formatting and vector architecture diagram generation. |

---

## Repository Structure

```text
.
├── configs/
│   └── energy_registry.yaml       # Sensor front-end, shared DSP node, and 40-feature energy DAG
├── src/                           # Pipeline scripts (Stages 1–5, 10–12)
├── artifacts/                     # Cached epochs, fold caches, CSV results, tables, and figures
├── paper_outputs/                 # Publication-ready tables and figures
├── SAQC_2027_English_Paper/       # English LaTeX manuscript sources & compiled PDF
├── SAQC_2027_Marathi_Paper/       # Marathi LaTeX manuscript sources & compiled PDF
├── Resources/                     # Templates and reference materials
├── run_all.sh                     # End-to-end pipeline runner
├── requirements.txt               # Python dependencies
└── LICENSE                        # MIT License
```

---

## Setup & Usage

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Dataset (Optional for Stages 2–10)

Stage 1 (`src/s1_ingest_qc.py`) expects the **DREAMT 64 Hz** dataset (v2.2.0) from PhysioNet. Set `DREAMT_DATA_DIR` to point to your local `data_64Hz/` directory:

```bash
export DREAMT_DATA_DIR=/path/to/dreamt/data_64Hz
```

> **Note:** Precomputed quality-controlled epochs are already included at `artifacts/cached_epochs.parquet`, so Stages 2–10 can be run directly without re-ingesting the raw 64 Hz signals.

### 3. Run the Pipeline

Run the full pipeline from Stage 1, or pass a starting stage number (e.g., `2` to skip Stage 1 ingestion):

```bash
chmod +x run_all.sh
./run_all.sh 2
```

---

## Key Results (5-Fold Subject-Grouped CV)

All energy values below are in **analytical relative units (not mJ)**; full-set energy is `29.14` units.

| Method | # Features | Energy (Rel. Units) | Cohen's $\kappa$ | Macro-F1 | TST MAE (min) |
|---|---|---|---|---|---|
| **Full Set** | 40 | 29.14 | 0.210 ± 0.012 | 0.444 ± 0.008 | 73.0 ± 8.8 |
| **ACC-Only** | 12 | 2.99 | 0.164 ± 0.030 | 0.412 ± 0.020 | 72.0 ± 11.8 |
| **PPG-Only** | 20 | 19.75 | 0.141 ± 0.032 | 0.399 ± 0.026 | 81.6 ± 4.8 |
| **Greedy / mRMR (50% Budget)** | 19 | 8.74 | 0.203 ± 0.025 | 0.439 ± 0.015 | 72.0 ± 14.2 |
| **3-Tier Cascade ($h = 0.65$)** | Dynamic | 27.48 ± 0.37 | 0.210 ± 0.013 | 0.443 ± 0.009 | 73.8 ± 9.3 |

- **Inertial vs. Optical**: `ACC-Only` (`2.99` units, $\kappa = 0.164$) outperforms `PPG-Only` (`19.75` units, $\kappa = 0.141$) at **6.6× lower energy**.
- **Non-Optical Subset**: A 19-feature non-optical subset reduces energy by **70.0%** (`8.74` vs. `29.14` units) while retaining comparable agreement ($\kappa = 0.203$ vs. $0.210$).
- **Causal Dynamic Cascade**: Matches full-set accuracy ($\kappa = 0.210$) while saving **5.7%–9.8%** energy depending on the entropy threshold ($h \in [0.65, 0.75]$).

---

## Citation

If you use this code or energy DAG in your research, please cite:

```bibtex
@inproceedings{shenoy2027saqc,
  title     = {Energy-Aware Multi-Objective Feature Selection and Physical-Constraint Adaptive Sensing for Wearable Sleep Staging},
  author    = {Shenoy, Adithya Ramesh and Shingade, Sandip},
  booktitle = {Advanced Computing (SAQC-2027)},
  institution = {Veermata Jijabai Technological Institute, Mumbai},
  year      = {2027}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
