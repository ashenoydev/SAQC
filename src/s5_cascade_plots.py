#!/usr/bin/env python3
"""
Stage 5: 3-Tier Dynamic Cascade Simulation, Comparison Tables & Paper Figures (s5_cascade_plots.py)
- Simulates 3-tier adaptive sensing cascade (Tier 0: ACC-only, Tier 1: ACC+PPG, Tier 2: Multi-Modal)
  over sequential 30s epochs per night with:
    * Optical warm-up latency T_warm = 15s (0.5x PPG sensor cost on fresh activation from Tier 0)
    * Minimum dwell time T_min_on = 10 epochs (5 min) before powering down
    * Causal PPG SQI fallback (only inspects PPG SQI when PPG is active or upon activation)
- Saves artifacts/cascade_results.csv (including warmups_per_night & switches_per_night).
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from s2_features_energy import load_energy_registry, get_feature_names, evaluate_energy
from s3_baselines_cv import evaluate_predictions, LGBM_PARAMS

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
FIGURES_DIR = os.path.join(ARTIFACTS_DIR, "figures")
PARQUET_PATH = os.path.join(ARTIFACTS_DIR, "cached_epochs.parquet")
BASELINE_CSV = os.path.join(ARTIFACTS_DIR, "baseline_5fold.csv")
PARETO_CSV = os.path.join(ARTIFACTS_DIR, "pareto_solutions.csv")
CASCADE_CSV = os.path.join(ARTIFACTS_DIR, "cascade_results.csv")
TABLES_MD = os.path.join(ARTIFACTS_DIR, "paper_tables.md")
TABLES_TEX = os.path.join(ARTIFACTS_DIR, "paper_tables.tex")

T_MIN_ON = 10  # 10 epochs = 5 minutes minimum dwell time
T_WARM_PENALTY_FRAC = 0.5  # 15s / 30s warm-up penalty on fresh PPG activation


def pred_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log2(p), axis=1) / np.log2(probs.shape[1])


def simulate_cascade_night(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray,
    sqi_valid: np.ndarray,
    e0: float, e1: float, e2: float, ppg_sensor_cost: float,
    h_thresh: float = 0.65,
    t_min_on: int = T_MIN_ON,
    t_warm_frac: float = T_WARM_PENALTY_FRAC,
    use_sqi_fallback: bool = True,
    e_sqi_abort: float | None = None,
) -> tuple[np.ndarray, float, dict, int, int]:
    """
    Simulate 3-tier dynamic cascade sequentially over 30s epochs for one night.
    SQI fallback is epoch-boundary causal: PPG quality is only observed when PPG
    is active or upon paying optical warm-up. Because observing SQI requires PPG
    acquisition and bandpass/SNR evaluation before downstream DSP aborts,
    SQI-failed epochs incur e_sqi_abort (ACC + PPG + bandpass + ppg_snr = 16.19)
    plus warm_pen if triggered on a fresh activation from Tier 0.
    """
    e_abort = e0 if e_sqi_abort is None else e_sqi_abort
    n = len(p0)
    ent0 = pred_entropy(p0)
    ent1 = pred_entropy(p1)
    y_pred = np.zeros(n, dtype=int)
    energies = np.zeros(n, dtype=float)
    tier_counts = {0: 0, 1: 0, 2: 0}

    cur_tier = 0
    dwell_rem = 0
    warmups = 0
    switches = 0

    for i in range(n):
        # If PPG is already active from previous epoch and SQI fails, abort downstream DSP and drop to Tier 0
        if use_sqi_fallback and cur_tier >= 1 and not sqi_valid[i]:
            switches += 1
            y_pred[i] = int(np.argmax(p0[i]))
            energies[i] = e_abort
            tier_counts[0] += 1
            cur_tier = 0
            dwell_rem = 0
            continue

        desired = 0
        if ent0[i] > h_thresh:
            desired = 1
            if ent1[i] > h_thresh:
                desired = 2

        warm_pen = 0.0
        if desired > cur_tier:
            if cur_tier == 0:
                warm_pen = t_warm_frac * ppg_sensor_cost
                if warm_pen > 0.0:
                    warmups += 1
            switches += 1
            cur_tier = desired
            dwell_rem = t_min_on
        elif desired < cur_tier:
            if dwell_rem > 0:
                dwell_rem -= 1
            else:
                switches += 1
                cur_tier = desired
        else:
            if dwell_rem > 0:
                dwell_rem -= 1

        # If we just activated PPG from Tier 0, inspect SQI; on failure pay warm-up + SQI acquisition abort and fall back
        if use_sqi_fallback and cur_tier >= 1 and not sqi_valid[i]:
            switches += 1
            y_pred[i] = int(np.argmax(p0[i]))
            energies[i] = e_abort + warm_pen
            tier_counts[0] += 1
            cur_tier = 0
            dwell_rem = 0
            continue

        if cur_tier == 0:
            y_pred[i] = int(np.argmax(p0[i]))
            energies[i] = e0
        elif cur_tier == 1:
            y_pred[i] = int(np.argmax(p1[i]))
            energies[i] = e1 + warm_pen
        else:
            y_pred[i] = int(np.argmax(p2[i]))
            energies[i] = e2 + warm_pen
        tier_counts[cur_tier] += 1

    return y_pred, float(np.mean(energies)), tier_counts, warmups, switches


def run_cascade_cv(df: pd.DataFrame, fnames: list[str], registry: dict) -> pd.DataFrame:
    acc_cols = [f for f in fnames if f.startswith("acc_")]
    acc_ppg_cols = [f for f in fnames if f.startswith("acc_") or f.startswith("ppg_")]
    all_cols = fnames

    m0 = np.array([f in acc_cols for f in fnames], dtype=bool)
    m1 = np.array([f in acc_ppg_cols for f in fnames], dtype=bool)
    m2 = np.ones(len(fnames), dtype=bool)
    m_sqi = np.array([f in acc_cols or f == "ppg_snr" for f in fnames], dtype=bool)

    e0 = evaluate_energy(m0, registry, fnames)
    e1 = evaluate_energy(m1, registry, fnames)
    e2 = evaluate_energy(m2, registry, fnames)
    e_sqi = evaluate_energy(m_sqi, registry, fnames)
    ppg_cost = float(registry["sensors"]["PPG"])

    sgkf = StratifiedGroupKFold(n_splits=5)
    X_all = df[fnames]
    y_all = df["stage_3class"].values
    groups = df["subject_id"].values

    rows = []
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X_all, y_all, groups), 1):
        df_tr = df.iloc[tr_idx]
        df_te = df.iloc[te_idx]
        n3_ratio = int(np.sum(df_tr["stage_5class"] == "N3")) / max(int(np.sum(df_tr["stage_3class"] == 1)), 1)

        clf0 = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X_all.iloc[tr_idx][acc_cols], y_all[tr_idx])
        clf1 = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X_all.iloc[tr_idx][acc_ppg_cols], y_all[tr_idx])
        clf2 = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X_all.iloc[tr_idx][all_cols], y_all[tr_idx])

        p0 = clf0.predict_proba(X_all.iloc[te_idx][acc_cols])
        p1 = clf1.predict_proba(X_all.iloc[te_idx][acc_ppg_cols])
        p2 = clf2.predict_proba(X_all.iloc[te_idx][all_cols])

        for h_thresh in [0.55, 0.65, 0.75]:
            y_pred_fold = np.zeros(len(df_te), dtype=int)
            night_energies, night_warmups, night_switches = [], [], []
            tier_tot = {0: 0, 1: 0, 2: 0}

            for _, grp in df_te.groupby("subject_id", sort=False):
                pos = df_te.index.get_indexer(grp.index.values)
                yp, ne, tc, wu, sw = simulate_cascade_night(
                    p0[pos], p1[pos], p2[pos],
                    grp["sqi_valid"].values,
                    e0, e1, e2, ppg_cost, h_thresh=h_thresh, e_sqi_abort=e_sqi,
                )
                y_pred_fold[pos] = yp
                night_energies.append(ne)
                night_warmups.append(wu)
                night_switches.append(sw)
                for k in (0, 1, 2):
                    tier_tot[k] += tc[k]

            metrics = evaluate_predictions(df_te, y_pred_fold, n3_ratio)
            tot_ep = sum(tier_tot.values())
            rows.append({
                "fold": fold,
                "method": f"cascade_h{int(h_thresh*100)}",
                "h_thresh": h_thresh,
                "energy": float(np.mean(night_energies)),
                "warmups_per_night": float(np.mean(night_warmups)),
                "switches_per_night": float(np.mean(night_switches)),
                "t0_pct": 100.0 * tier_tot[0] / tot_ep,
                "t1_pct": 100.0 * tier_tot[1] / tot_ep,
                "t2_pct": 100.0 * tier_tot[2] / tot_ep,
                **metrics,
            })

    df_cas = pd.DataFrame(rows)
    df_cas.to_csv(CASCADE_CSV, index=False)
    print(f"[Stage 5] Saved cascade results to {CASCADE_CSV}")
    return df_cas


def main():
    t0 = time.time()
    registry = load_energy_registry(os.path.join(PROJECT_ROOT, "configs", "energy_registry.yaml"))
    fnames = get_feature_names(registry)
    df = pd.read_parquet(PARQUET_PATH).reset_index(drop=True)
    run_cascade_cv(df, fnames, registry)
    print(f"[Stage 5] Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
