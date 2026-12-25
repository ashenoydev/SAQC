#!/usr/bin/env python3
"""
Stage 3: 5-Fold Subject-Grouped Baselines (s3_baselines_cv.py)
- Runs 5-fold StratifiedGroupKFold on subject_id (zero inter-subject leakage).
- Uses LightGBM (class_weight='balanced', random_state=42) with native NaN handling.
- Evaluates majority_class, full_set, acc_only, ppg_only, and random/mRMR/greedy
  across budget tiers (10%, 25%, 50%, 75% of max group energy).
- Computes epoch-level Cohen's kappa, Macro-F1, and night-level TST MAE, SE MAE,
  and Composite Normalized Architecture MAE (TST, SE, SOL, WASO, REM%, N3%).
- Saves artifacts/baseline_5fold.csv.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.feature_selection import mutual_info_classif
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_features_energy import load_energy_registry, get_feature_names, evaluate_energy

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET_PATH = os.path.join(PROJECT_ROOT, "artifacts", "cached_epochs.parquet")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "artifacts", "baseline_5fold.csv")

LGBM_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "class_weight": "balanced",
    "n_estimators": 150,
    "learning_rate": 0.08,
    "num_leaves": 31,
    "subsample_for_bin": 50000,
    "random_state": 42,
    "n_jobs": 6,
    "verbose": -1,
}

# Normalization scales for Composite Normalized Architecture MAE
ARCH_SCALES = {
    "TST": 480.0,   # minutes
    "SE": 100.0,    # %
    "SOL": 60.0,    # minutes
    "WASO": 120.0,  # minutes
    "REM_pct": 25.0,
    "N3_pct": 25.0,
}


def compute_night_architecture(stages_3: np.ndarray, n3_nrem_ratio: float = 0.25, stages_5: np.ndarray | None = None) -> dict:
    """Compute night-level sleep architecture metrics from 30s epoch sequence."""
    n_ep = len(stages_3)
    tib_min = n_ep * 0.5
    is_sleep = stages_3 != 0
    n_sleep = int(np.sum(is_sleep))
    tst_min = n_sleep * 0.5
    se_pct = (tst_min / tib_min * 100.0) if tib_min > 0 else 0.0

    sleep_indices = np.where(is_sleep)[0]
    if len(sleep_indices) > 0:
        first_sleep = int(sleep_indices[0])
        sol_min = first_sleep * 0.5
        waso_min = float(np.sum(stages_3[first_sleep:] == 0) * 0.5)
    else:
        sol_min = tib_min
        waso_min = 0.0

    rem_pct = float(np.sum(stages_3 == 2) / max(n_sleep, 1) * 100.0)
    if stages_5 is not None:
        n3_pct = float(np.sum(stages_5 == "N3") / max(n_sleep, 1) * 100.0)
    else:
        nrem_pct = float(np.sum(stages_3 == 1) / max(n_sleep, 1) * 100.0)
        n3_pct = nrem_pct * n3_nrem_ratio

    return {
        "TST": tst_min,
        "SE": se_pct,
        "SOL": sol_min,
        "WASO": waso_min,
        "REM_pct": rem_pct,
        "N3_pct": n3_pct,
    }


def evaluate_predictions(df_test: pd.DataFrame, y_pred: np.ndarray, n3_nrem_ratio: float) -> dict:
    """Compute epoch-level and night-level metrics on test fold."""
    y_true = df_test["stage_3class"].values
    kappa = float(cohen_kappa_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    tst_errs, se_errs, sol_errs, waso_errs, rem_errs, n3_errs = [], [], [], [], [], []
    for _, grp in df_test.groupby("subject_id", sort=False):
        idx = grp.index.values
        # Map index positions relative to df_test
        pos = df_test.index.get_indexer(idx)
        gt = compute_night_architecture(grp["stage_3class"].values, n3_nrem_ratio, grp["stage_5class"].values)
        pr = compute_night_architecture(y_pred[pos], n3_nrem_ratio, None)
        tst_errs.append(abs(gt["TST"] - pr["TST"]))
        se_errs.append(abs(gt["SE"] - pr["SE"]))
        sol_errs.append(abs(gt["SOL"] - pr["SOL"]))
        waso_errs.append(abs(gt["WASO"] - pr["WASO"]))
        rem_errs.append(abs(gt["REM_pct"] - pr["REM_pct"]))
        n3_errs.append(abs(gt["N3_pct"] - pr["N3_pct"]))

    tst_mae = float(np.mean(tst_errs))
    se_mae = float(np.mean(se_errs))
    sol_mae = float(np.mean(sol_errs))
    waso_mae = float(np.mean(waso_errs))
    rem_mae = float(np.mean(rem_errs))
    n3_mae = float(np.mean(n3_errs))

    comp_mae = float(np.mean([
        tst_mae / ARCH_SCALES["TST"],
        se_mae / ARCH_SCALES["SE"],
        sol_mae / ARCH_SCALES["SOL"],
        waso_mae / ARCH_SCALES["WASO"],
        rem_mae / ARCH_SCALES["REM_pct"],
        n3_mae / ARCH_SCALES["N3_pct"],
    ]))

    return {
        "kappa": kappa,
        "macro_f1": macro_f1,
        "tst_mae": tst_mae,
        "se_mae": se_mae,
        "comp_arch_mae": comp_mae,
    }


def select_mrmr_budget(X_tr: pd.DataFrame, y_tr: np.ndarray, fnames: list[str], registry: dict, budget: float) -> np.ndarray:
    """mRMR feature selection inside training fold up to energy budget."""
    # Subsample for fast MI estimation
    n_sub = min(15000, len(X_tr))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_tr), size=n_sub, replace=False)
    X_sub = X_tr.iloc[idx].copy()
    # Temporary median fill ONLY for mutual_info_classif ranking (never used in LightGBM)
    X_mi = X_sub.fillna(X_sub.median()).fillna(0.0)
    mi = mutual_info_classif(X_mi.values, y_tr[idx], random_state=42)
    corr = np.abs(np.corrcoef(X_mi.values, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)

    mask = np.zeros(len(fnames), dtype=bool)
    selected = []
    remaining = list(range(len(fnames)))

    while remaining:
        best_score = -1e9
        best_j = None
        for j in remaining:
            cand = mask.copy()
            cand[j] = True
            if evaluate_energy(cand, registry, fnames) <= budget + 1e-9:
                red = np.mean(corr[j, selected]) if selected else 0.0
                score = mi[j] - red
                if score > best_score:
                    best_score = score
                    best_j = j
        if best_j is None:
            break
        mask[best_j] = True
        selected.append(best_j)
        remaining.remove(best_j)
    return mask


def select_greedy_budget(X_tr: pd.DataFrame, y_tr: np.ndarray, fnames: list[str], registry: dict, budget: float) -> np.ndarray:
    """Cost-aware greedy selection using MI / marginal_energy ratio inside training fold."""
    n_sub = min(15000, len(X_tr))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_tr), size=n_sub, replace=False)
    X_sub = X_tr.iloc[idx].fillna(X_tr.iloc[idx].median()).fillna(0.0)
    mi = mutual_info_classif(X_sub.values, y_tr[idx], random_state=42)

    mask = np.zeros(len(fnames), dtype=bool)
    remaining = list(range(len(fnames)))
    cur_e = 0.0
    while remaining:
        best_ratio = -1e9
        best_j = None
        for j in remaining:
            cand = mask.copy()
            cand[j] = True
            new_e = evaluate_energy(cand, registry, fnames)
            if new_e <= budget + 1e-9:
                de = max(new_e - cur_e, 1e-4)
                ratio = mi[j] / de
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_j = j
        if best_j is None:
            break
        mask[best_j] = True
        cur_e = evaluate_energy(mask, registry, fnames)
        remaining.remove(best_j)
    return mask


def select_random_budget(fnames: list[str], registry: dict, budget: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(fnames))
    mask = np.zeros(len(fnames), dtype=bool)
    for j in order:
        cand = mask.copy()
        cand[j] = True
        if evaluate_energy(cand, registry, fnames) <= budget + 1e-9:
            mask[j] = True
    return mask


def main():
    t0 = time.time()
    registry = load_energy_registry()
    fnames = get_feature_names(registry)
    max_energy = evaluate_energy(np.ones(len(fnames), dtype=bool), registry, fnames)

    df = pd.read_parquet(PARQUET_PATH)
    df.reset_index(drop=True, inplace=True)

    sgkf = StratifiedGroupKFold(n_splits=5)
    X_all = df[fnames]
    y_all = df["stage_3class"].values
    groups = df["subject_id"].values

    results = []
    tiers = [0.10, 0.25, 0.50, 0.75]

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X_all, y_all, groups), 1):
        t_fold = time.time()
        df_tr = df.iloc[tr_idx]
        df_te = df.iloc[te_idx]
        assert set(df_tr["subject_id"]).isdisjoint(set(df_te["subject_id"])), "Subject leakage detected!"

        X_tr, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
        X_te = X_all.iloc[te_idx]

        n_nrem_tr = int(np.sum(df_tr["stage_3class"] == 1))
        n_n3_tr = int(np.sum(df_tr["stage_5class"] == "N3"))
        n3_ratio = n_n3_tr / max(n_nrem_tr, 1)

        # 1. Majority class
        maj_cls = int(pd.Series(y_tr).mode()[0])
        y_pred_maj = np.full(len(df_te), maj_cls, dtype=int)
        m_maj = evaluate_predictions(df_te, y_pred_maj, n3_ratio)
        results.append({"fold": fold, "method": "majority_class", "budget_tier": "0%", "n_features": 0, "energy": 0.0, **m_maj})

        # 2. Static modality baselines
        static_masks = {
            "full_set": np.ones(len(fnames), dtype=bool),
            "acc_only": np.array([f.startswith("acc_") for f in fnames], dtype=bool),
            "ppg_only": np.array([f.startswith("ppg_") for f in fnames], dtype=bool),
        }

        # 3. Budgeted baselines
        all_configs = list(static_masks.items())
        for pct in tiers:
            b = pct * max_energy
            all_configs.append((f"random_{int(pct*100)}pct", select_random_budget(fnames, registry, b, seed=42 + fold)))
            all_configs.append((f"mRMR_{int(pct*100)}pct", select_mrmr_budget(X_tr, y_tr, fnames, registry, b)))
            all_configs.append((f"greedy_{int(pct*100)}pct", select_greedy_budget(X_tr, y_tr, fnames, registry, b)))

        for name, mask in all_configs:
            sel_cols = [f for f, m in zip(fnames, mask) if m]
            if not sel_cols:
                continue
            clf = lgb.LGBMClassifier(**LGBM_PARAMS)
            clf.fit(X_tr[sel_cols], y_tr)
            y_pred = clf.predict(X_te[sel_cols])
            metrics = evaluate_predictions(df_te, y_pred, n3_ratio)
            e_val = evaluate_energy(mask, registry, fnames)
            tier_str = name.split("_")[-1] if "pct" in name else "static"
            results.append({
                "fold": fold,
                "method": name,
                "budget_tier": tier_str,
                "n_features": int(mask.sum()),
                "energy": e_val,
                **metrics,
            })
        print(f"  [Stage 3] Fold {fold}/5 completed in {time.time() - t_fold:.1f}s")

    df_res = pd.DataFrame(results)
    df_res.to_csv(OUTPUT_CSV, index=False)

    summary = df_res.groupby("method")[["n_features", "energy", "kappa", "macro_f1", "tst_mae", "se_mae", "comp_arch_mae"]].mean()
    print("\n[Stage 3 Summary (5-Fold Mean)]")
    print(summary.round(4).to_string())
    print(f"\n  Saved to: {OUTPUT_CSV} (Elapsed: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
