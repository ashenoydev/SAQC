#!/usr/bin/env python3
"""
Stage 4: Leak-Free Nested Tri-Objective NSGA-II Pareto Search (s4_nsga2_pareto.py)
- Runs strict nested subject-grouped cross-validation:
    * Outer loop: 5-fold StratifiedGroupKFold on subject_id (outer test fold NEVER seen by NSGA-II).
    * Inner loop: StratifiedGroupKFold(n_splits=4) inside each outer training fold (~60 inner-train, ~20 inner-val subjects).
- Formulates a 40-bit binary feature-selection problem in pymoo (NSGA2) on inner split:
    O1 = 1 - kappa (epoch-level classification loss on inner validation)
    O2 = Composite night-level sleep architecture error (normalized MAE on inner validation)
    O3 = Group-structured analytical energy (RELATIVE UNITS, NOT mJ)
- Selects the inner-validation knee solution (closest to normalized Utopia origin).
- Retrains LightGBM on the FULL outer training fold for every inner Pareto mask and
  evaluates ONCE on the strictly held-out outer test fold.
- Saves nested Pareto front solutions to artifacts/pareto_solutions.csv.
"""

import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize
from pymoo.termination import get_termination

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from s2_features_energy import load_energy_registry, get_feature_names, evaluate_energy
from s3_baselines_cv import evaluate_predictions, LGBM_PARAMS

PARQUET_PATH = os.path.join(PROJECT_ROOT, "artifacts", "cached_epochs.parquet")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
OUTPUT_CSV = os.path.join(ARTIFACTS_DIR, "pareto_solutions.csv")

POP_SIZE = 32
N_GEN = 18
MAX_FOLD_SEC = 6 * 60  # 6 min inner-search guardrail per outer fold (~30 min total)


class InnerSleepFeatureSelectionProblem(ElementwiseProblem):
    def __init__(self, X_in_tr, y_in_tr, X_in_val, df_in_val, n3_ratio_in, fnames, registry, cache_path, t_start_fold):
        super().__init__(n_var=len(fnames), n_obj=3, xl=0, xu=1, vtype=bool)
        self.X_in_tr = X_in_tr
        self.y_in_tr = y_in_tr
        self.X_in_val = X_in_val
        self.df_in_val = df_in_val
        self.n3_ratio_in = n3_ratio_in
        self.fnames = fnames
        self.registry = registry
        self.cache_path = cache_path
        self.t_start_fold = t_start_fold
        self.max_energy = evaluate_energy(np.ones(len(fnames), dtype=bool), registry, fnames)
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                self.cache = pickle.load(f)
        else:
            self.cache = {}
        self.eval_count = 0

    def _save_cache(self):
        with open(self.cache_path, "wb") as f:
            pickle.dump(self.cache, f)

    def _evaluate(self, x, out, *args, **kwargs):
        mask = np.asarray(x, dtype=bool)
        key = mask.tobytes()
        if key in self.cache:
            res = self.cache[key]
            out["F"] = [res["o1"], res["o2"], res["o3"]]
            return

        if mask.sum() == 0:
            res = {
                "o1": 1.0, "o2": 1.0, "o3": 0.0,
                "kappa": 0.0, "macro_f1": 0.0, "tst_mae": 480.0, "se_mae": 100.0,
                "comp_arch_mae": 1.0, "n_features": 0, "energy": 0.0,
            }
            self.cache[key] = res
            out["F"] = [1.0, 1.0, 0.0]
            return

        # Wall-clock guardrail: if inner budget exceeded, return penalized fallback without caching
        if (time.time() - self.t_start_fold) > MAX_FOLD_SEC:
            e_val = evaluate_energy(mask, self.registry, self.fnames)
            out["F"] = [0.99, 0.99, e_val]
            return

        sel_cols = [f for f, m in zip(self.fnames, mask) if m]
        clf = lgb.LGBMClassifier(**LGBM_PARAMS)
        clf.fit(self.X_in_tr[sel_cols], self.y_in_tr)
        y_pred = clf.predict(self.X_in_val[sel_cols])
        metrics = evaluate_predictions(self.df_in_val, y_pred, self.n3_ratio_in)
        e_val = evaluate_energy(mask, self.registry, self.fnames)

        o1 = 1.0 - metrics["kappa"]
        o2 = metrics["comp_arch_mae"]
        o3 = e_val

        res = {
            "o1": o1, "o2": o2, "o3": o3,
            "kappa": metrics["kappa"],
            "macro_f1": metrics["macro_f1"],
            "tst_mae": metrics["tst_mae"],
            "se_mae": metrics["se_mae"],
            "comp_arch_mae": metrics["comp_arch_mae"],
            "n_features": int(mask.sum()),
            "energy": e_val,
        }
        self.cache[key] = res
        self.eval_count += 1
        if self.eval_count % 25 == 0:
            self._save_cache()

        out["F"] = [o1, o2, o3]


def select_utopia_knee_idx(objs: np.ndarray) -> int:
    """Select knee solution on inner Pareto front closest to min-max normalized Utopia (0,0,0)."""
    if len(objs) == 1:
        return 0
    mins = objs.min(axis=0)
    spans = np.maximum(objs.max(axis=0) - mins, 1e-12)
    norm_objs = (objs - mins) / spans
    dists = np.linalg.norm(norm_objs, axis=1)
    return int(np.argmin(dists))


def main():
    t0 = time.time()
    registry = load_energy_registry(os.path.join(PROJECT_ROOT, "configs", "energy_registry.yaml"))
    fnames = get_feature_names(registry)

    df = pd.read_parquet(PARQUET_PATH).reset_index(drop=True)

    outer_sgkf = StratifiedGroupKFold(n_splits=5)
    X_all = df[fnames]
    y_all = df["stage_3class"].values
    groups = df["subject_id"].values

    pareto_rows = []
    for fold, (tr_idx, te_idx) in enumerate(outer_sgkf.split(X_all, y_all, groups), 1):
        t_fold = time.time()
        df_tr = df.iloc[tr_idx].reset_index(drop=True)
        df_te = df.iloc[te_idx].reset_index(drop=True)
        assert set(df_tr["subject_id"]).isdisjoint(set(df_te["subject_id"])), "Outer subject leakage!"

        X_tr, y_tr = df_tr[fnames], df_tr["stage_3class"].values
        X_te = df_te[fnames]

        # Inner subject-grouped split (purely inside outer training fold)
        inner_sgkf = StratifiedGroupKFold(n_splits=4)
        in_tr_idx, in_val_idx = next(inner_sgkf.split(X_tr, y_tr, df_tr["subject_id"].values))
        df_in_tr = df_tr.iloc[in_tr_idx].reset_index(drop=True)
        df_in_val = df_tr.iloc[in_val_idx].reset_index(drop=True)
        assert set(df_in_tr["subject_id"]).isdisjoint(set(df_in_val["subject_id"])), "Inner subject leakage!"
        assert set(df_in_val["subject_id"]).isdisjoint(set(df_te["subject_id"])), "Outer test leakage!"

        n3_ratio_in = int(np.sum(df_in_tr["stage_5class"] == "N3")) / max(int(np.sum(df_in_tr["stage_3class"] == 1)), 1)
        n3_ratio_outer = int(np.sum(df_tr["stage_5class"] == "N3")) / max(int(np.sum(df_tr["stage_3class"] == 1)), 1)

        cache_path = os.path.join(ARTIFACTS_DIR, f"nested_nsga2_cache_fold{fold}.pkl")
        problem = InnerSleepFeatureSelectionProblem(
            df_in_tr[fnames], df_in_tr["stage_3class"].values,
            df_in_val[fnames], df_in_val,
            n3_ratio_in, fnames, registry, cache_path, t_fold,
        )

        algorithm = NSGA2(
            pop_size=POP_SIZE,
            sampling=BinaryRandomSampling(),
            crossover=TwoPointCrossover(prob=0.9),
            mutation=BitflipMutation(prob=1.0 / len(fnames)),
            eliminate_duplicates=True,
        )
        termination = get_termination("n_gen", N_GEN)
        res = minimize(problem, algorithm, termination, seed=42 + fold, verbose=False)
        problem._save_cache()

        X_pareto = res.X
        if X_pareto.ndim == 1:
            X_pareto = X_pareto[None, :]

        # Keep only masks actually evaluated on inner split (exclude empty / uncached guardrail)
        valid_masks = []
        inner_objs = []
        for mask in X_pareto:
            mask_b = np.asarray(mask, dtype=bool)
            key = mask_b.tobytes()
            if mask_b.sum() > 0 and key in problem.cache:
                c = problem.cache[key]
                valid_masks.append((mask_b, c))
                inner_objs.append([c["o1"], c["o2"], c["o3"]])

        knee_idx = select_utopia_knee_idx(np.array(inner_objs))

        # Evaluate each inner Pareto mask ONCE on the strictly held-out outer test fold
        for sol_i, (mask_b, c_in) in enumerate(valid_masks):
            sel_feats = [f for f, m in zip(fnames, mask_b) if m]
            clf = lgb.LGBMClassifier(**LGBM_PARAMS)
            clf.fit(X_tr[sel_feats], y_tr)
            y_pred_te = clf.predict(X_te[sel_feats])
            m_te = evaluate_predictions(df_te, y_pred_te, n3_ratio_outer)
            e_val = evaluate_energy(mask_b, registry, fnames)

            pareto_rows.append({
                "fold": fold,
                "sol_id": sol_i,
                "is_inner_knee": bool(sol_i == knee_idx),
                "n_features": int(mask_b.sum()),
                "energy": e_val,
                "inner_o1_loss": c_in["o1"],
                "inner_o2_arch_mae": c_in["o2"],
                "inner_kappa": c_in["kappa"],
                "o1_loss": 1.0 - m_te["kappa"],
                "o2_arch_mae": m_te["comp_arch_mae"],
                "o3_energy": e_val,
                "kappa": m_te["kappa"],
                "macro_f1": m_te["macro_f1"],
                "tst_mae": m_te["tst_mae"],
                "se_mae": m_te["se_mae"],
                "comp_arch_mae": m_te["comp_arch_mae"],
                "mask_bits": "".join("1" if m else "0" for m in mask_b),
                "features": ";".join(sel_feats),
            })

        print(
            f"  [Stage 4 Nested] Fold {fold}/5: {len(valid_masks)} inner Pareto sols evaluated on outer test, "
            f"{len(problem.cache)} inner cache evals ({time.time() - t_fold:.1f}s)"
        )

    df_pareto = pd.DataFrame(pareto_rows)
    df_pareto.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[Stage 4 Summary] Saved {len(df_pareto)} leak-free nested Pareto solutions to {OUTPUT_CSV} (Elapsed: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
