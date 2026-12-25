#!/usr/bin/env python3
"""
Final Paper Additions for SAQC 2027 (s10_final_paper_additions.py)
A. Temporal Context (per-epoch vs. 5-epoch rolling prob smoothing) & nested fold-wise NSGA-II Knee
B. Independent 3D Hypervolume comparison (Outer-test NSGA-II vs. 30 Independent Random Masks per fold)
   + Paired Wilcoxon tests, 95% CIs, and Cohen's d
C. Pareto Feature/Modality Stability
D. Causal Cascade Threshold Sweep & Physical Constraint Ablations (with warmups/switches per night)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import cohen_kappa_score
from scipy.stats import wilcoxon, t as t_dist
import lightgbm as lgb

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from s2_features_energy import load_energy_registry, get_feature_names, evaluate_energy
from s3_baselines_cv import evaluate_predictions, select_greedy_budget, LGBM_PARAMS
from s5_cascade_plots import simulate_cascade_night

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
PARQUET_PATH = os.path.join(ARTIFACTS_DIR, "cached_epochs.parquet")
PARETO_CSV = os.path.join(ARTIFACTS_DIR, "pareto_solutions.csv")

OUT_FINAL_5FOLD = os.path.join(ARTIFACTS_DIR, "final_additions_5fold.csv")
OUT_FEAT_STATS = os.path.join(ARTIFACTS_DIR, "pareto_feature_modality_stats.csv")
OUT_ABLATIONS = os.path.join(ARTIFACTS_DIR, "cascade_constraint_ablations.csv")
OUT_HYPERVOL = os.path.join(ARTIFACTS_DIR, "hypervolume_5fold.csv")
OUT_STATS = os.path.join(ARTIFACTS_DIR, "paired_stats_vs_full.csv")


def compute_hypervolume_3d(pts: np.ndarray, ref: np.ndarray = np.array([1.0, 1.0, 1.0])) -> float:
    """Monte Carlo 3D hypervolume for minimization below ref."""
    valid = np.all(pts < ref, axis=1)
    pts = pts[valid]
    if len(pts) == 0:
        return 0.0
    rng = np.random.default_rng(42)
    samples = rng.uniform(0.0, ref, size=(100000, 3))
    dom = np.any(np.all(pts[:, None, :] <= samples[None, :, :], axis=2), axis=0)
    return float(np.mean(dom) * np.prod(ref))


def smooth_probs_by_subject(df_te: pd.DataFrame, probs: np.ndarray, window: int = 5) -> np.ndarray:
    """Non-causal centered rolling mean probability smoothing within each subject recording."""
    smoothed = np.zeros_like(probs)
    for _, grp in df_te.groupby("subject_id", sort=False):
        pos = df_te.index.get_indexer(grp.index.values)
        p_sub = pd.DataFrame(probs[pos]).rolling(window=window, min_periods=1, center=True).mean().values
        smoothed[pos] = p_sub
    return smoothed


def main():
    t0 = time.time()
    registry = load_energy_registry(os.path.join(PROJECT_ROOT, "configs", "energy_registry.yaml"))
    fnames = get_feature_names(registry)
    max_energy = evaluate_energy(np.ones(len(fnames), dtype=bool), registry, fnames)

    df = pd.read_parquet(PARQUET_PATH).reset_index(drop=True)
    df_par = pd.read_csv(PARETO_CSV, dtype={"mask_bits": str})

    acc_act_cols = [
        "acc_mag_mean", "acc_mag_std", "acc_mag_max", "acc_mag_mad",
        "acc_enmo_mean", "acc_activity_count", "acc_zero_crossings",
    ]
    acc_cols = [f for f in fnames if f.startswith("acc_")]
    acc_ppg_cols = [f for f in fnames if f.startswith("acc_") or f.startswith("ppg_")]

    sgkf = StratifiedGroupKFold(n_splits=5)
    X_all, y_all, groups = df[fnames], df["stage_3class"].values, df["subject_id"].values

    rows_part_a = []
    rows_ablation = []
    hv_records = []

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X_all, y_all, groups), 1):
        t_f = time.time()
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        X_tr, y_tr, X_te = X_all.iloc[tr_idx], y_all[tr_idx], X_all.iloc[te_idx]
        n3_ratio = int(np.sum(df_tr["stage_5class"] == "N3")) / max(int(np.sum(df_tr["stage_3class"] == 1)), 1)

        greedy_50_mask = select_greedy_budget(X_tr, y_tr, fnames, registry, 0.50 * max_energy)

        # Leak-free fold-specific inner-selected Knee mask
        fold_knee_df = df_par[(df_par["fold"] == fold) & (df_par["is_inner_knee"] == True)]
        if len(fold_knee_df) == 0:
            fold_knee_df = df_par[df_par["fold"] == fold].sort_values("energy")
            knee_row = fold_knee_df.iloc[len(fold_knee_df) // 2]
        else:
            knee_row = fold_knee_df.iloc[0]
        knee_mask = np.array([c == "1" for c in knee_row["mask_bits"]], dtype=bool)

        configs = {
            "acc_activity_only": np.array([f in acc_act_cols for f in fnames], dtype=bool),
            "acc_only": np.array([f in acc_cols for f in fnames], dtype=bool),
            "greedy_50pct": greedy_50_mask,
            "nsga2_knee_nested": knee_mask,
            "full_set": np.ones(len(fnames), dtype=bool),
        }

        probs_cache = {}
        for name, mask in configs.items():
            cols = [f for f, m in zip(fnames, mask) if m]
            clf = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X_tr[cols], y_tr)
            probs = clf.predict_proba(X_te[cols])
            probs_cache[name] = probs
            e_val = evaluate_energy(mask, registry, fnames)

            yp_raw = np.argmax(probs, axis=1)
            m_raw = evaluate_predictions(df_te, yp_raw, n3_ratio)

            sqi_m = df_te["sqi_valid"].values
            k_hi = float(cohen_kappa_score(df_te["stage_3class"].values[sqi_m], yp_raw[sqi_m]))
            k_lo = float(cohen_kappa_score(df_te["stage_3class"].values[~sqi_m], yp_raw[~sqi_m])) if np.sum(~sqi_m) > 10 else np.nan
            rows_part_a.append({
                "fold": fold, "method": name, "context": "per_epoch",
                "n_features": int(mask.sum()), "energy": e_val, **m_raw,
                "kappa_high_sqi": k_hi, "kappa_low_sqi": k_lo,
            })

            probs_sm = smooth_probs_by_subject(df_te, probs, window=5)
            yp_sm = np.argmax(probs_sm, axis=1)
            m_sm = evaluate_predictions(df_te, yp_sm, n3_ratio)
            rows_part_a.append({
                "fold": fold, "method": name, "context": "temporal_5ep",
                "n_features": int(mask.sum()), "energy": e_val, **m_sm,
                "kappa_high_sqi": np.nan, "kappa_low_sqi": np.nan,
            })

        # Part B: True independent Random Masks (30 masks per fold) vs Outer-Test NSGA-II front HV
        df_par_f = df_par[df_par["fold"] == fold]
        pts_nsga = np.column_stack([
            df_par_f["o1_loss"].values,
            df_par_f["o2_arch_mae"].values,
            df_par_f["o3_energy"].values / max_energy,
        ])
        hv_nsga = compute_hypervolume_3d(pts_nsga)

        rng = np.random.default_rng(100 + fold)
        rand_pts = []
        for _ in range(30):
            p_inc = rng.uniform(0.20, 0.80)
            rmask = rng.random(len(fnames)) < p_inc
            if rmask.sum() == 0:
                rmask[int(rng.integers(0, len(fnames)))] = True
            rcols = [f for f, m in zip(fnames, rmask) if m]
            rclf = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X_tr[rcols], y_tr)
            ryp = rclf.predict(X_te[rcols])
            rm = evaluate_predictions(df_te, ryp, n3_ratio)
            re = evaluate_energy(rmask, registry, fnames)
            rand_pts.append([1.0 - rm["kappa"], rm["comp_arch_mae"], re / max_energy])
        hv_rand = compute_hypervolume_3d(np.array(rand_pts))
        hv_records.append({
            "fold": fold,
            "n_nsga_sols": len(df_par_f),
            "n_rand_sols": 30,
            "hv_nsga2_nested": hv_nsga,
            "hv_random_indep": hv_rand,
        })

        # Part D: Causal Cascade threshold sweep & constraint ablations
        m0 = np.array([f in acc_cols for f in fnames], dtype=bool)
        m1 = np.array([f in acc_ppg_cols for f in fnames], dtype=bool)
        m_sqi = np.array([f in acc_cols or f == "ppg_snr" for f in fnames], dtype=bool)
        e0, e1, e2 = evaluate_energy(m0, registry, fnames), evaluate_energy(m1, registry, fnames), max_energy
        e_sqi = evaluate_energy(m_sqi, registry, fnames)
        ppg_cost = float(registry["sensors"]["PPG"])

        clf1 = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X_tr[acc_ppg_cols], y_tr)
        p0, p1, p2 = probs_cache["acc_only"], clf1.predict_proba(X_te[acc_ppg_cols]), probs_cache["full_set"]

        ablation_configs = [
            ("sweep_h45", 0.45, 10, 0.5, True),
            ("sweep_h55", 0.55, 10, 0.5, True),
            ("sweep_h65_full", 0.65, 10, 0.5, True),
            ("sweep_h75", 0.75, 10, 0.5, True),
            ("sweep_h85", 0.85, 10, 0.5, True),
            ("ablation_no_dwell", 0.65, 0, 0.5, True),
            ("ablation_no_warmup", 0.65, 10, 0.0, True),
            ("ablation_no_sqi_fallback", 0.65, 10, 0.5, False),
        ]
        for aname, ht, tmin, tw, usqi in ablation_configs:
            yp_cas = np.zeros(len(df_te), dtype=int)
            ne_list, wu_list, sw_list = [], [], []
            tier_tot = {0: 0, 1: 0, 2: 0}
            for _, grp in df_te.groupby("subject_id", sort=False):
                pos = df_te.index.get_indexer(grp.index.values)
                yp_n, ne_n, tc, wu, sw = simulate_cascade_night(
                    p0[pos], p1[pos], p2[pos], grp["sqi_valid"].values,
                    e0, e1, e2, ppg_cost, h_thresh=ht, t_min_on=tmin, t_warm_frac=tw, use_sqi_fallback=usqi, e_sqi_abort=e_sqi
                )
                yp_cas[pos] = yp_n
                ne_list.append(ne_n)
                wu_list.append(wu)
                sw_list.append(sw)
                for k in (0, 1, 2):
                    tier_tot[k] += tc[k]
            m_cas = evaluate_predictions(df_te, yp_cas, n3_ratio)
            tot_ep = sum(tier_tot.values())
            rows_ablation.append({
                "fold": fold,
                "ablation": aname,
                "energy": float(np.mean(ne_list)),
                "warmups_per_night": float(np.mean(wu_list)),
                "switches_per_night": float(np.mean(sw_list)),
                "t0_pct": 100.0 * tier_tot[0] / tot_ep,
                "t1_pct": 100.0 * tier_tot[1] / tot_ep,
                "t2_pct": 100.0 * tier_tot[2] / tot_ep,
                **m_cas,
            })

        print(f"  [s10] Fold {fold}/5 completed in {time.time() - t_f:.1f}s")

    df_a = pd.DataFrame(rows_part_a)
    df_a.to_csv(OUT_FINAL_5FOLD, index=False)
    df_ab = pd.DataFrame(rows_ablation)
    df_ab.to_csv(OUT_ABLATIONS, index=False)
    df_hv = pd.DataFrame(hv_records)
    df_hv.to_csv(OUT_HYPERVOL, index=False)

    # Part C: Pareto Feature & Modality Stability across nested fronts
    feat_counts = {f: 0 for f in fnames}
    for bits in df_par["mask_bits"]:
        for f, b in zip(fnames, bits):
            if b == "1":
                feat_counts[f] += 1
    n_sols = max(len(df_par), 1)
    feat_rows = [
        {"feature": f, "domain": registry["features"][f]["domain"], "count": feat_counts[f], "freq_pct": 100.0 * feat_counts[f] / n_sols}
        for f in fnames
    ]
    pd.DataFrame(feat_rows).sort_values("freq_pct", ascending=False).to_csv(OUT_FEAT_STATS, index=False)

    # Paired stats vs full_set (kappa)
    df_per = df_a[df_a["context"] == "per_epoch"]
    full_k = df_per[df_per["method"] == "full_set"].sort_values("fold")["kappa"].values
    stat_rows = []
    for m in ["acc_activity_only", "acc_only", "greedy_50pct", "nsga2_knee_nested"]:
        mk = df_per[df_per["method"] == m].sort_values("fold")["kappa"].values
        diff = mk - full_k
        mean_d = float(np.mean(diff))
        sd_d = float(np.std(diff, ddof=1))
        ci95 = float(t_dist.ppf(0.975, df=len(diff) - 1) * sd_d / np.sqrt(len(diff)))
        cohens_d = float(mean_d / sd_d) if sd_d > 0 else 0.0
        w_stat, pval = wilcoxon(mk, full_k)
        stat_rows.append({
            "method": m,
            "mean_kappa_diff_vs_full": mean_d,
            "ci95_halfwidth": ci95,
            "cohens_d": cohens_d,
            "wilcoxon_W": float(w_stat),
            "wilcoxon_p": float(pval),
            "fold_wins": int(np.sum(diff > 0)),
        })
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(OUT_STATS, index=False)

    print("\n[s10 Summary]")
    print("Paired stats vs full_set:")
    print(df_stats.round(4).to_string(index=False))
    print("\n3D Hypervolume (Nested NSGA-II vs Independent Random 30 Masks):")
    print(df_hv.round(4).to_string(index=False))
    print("Mean HV:", df_hv[["hv_nsga2_nested", "hv_random_indep"]].mean().round(4).to_dict())
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
