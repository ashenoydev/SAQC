#!/usr/bin/env python3
"""
Stage 2: 40-Feature Registry & Group-Structured Energy DAG (s2_features_energy.py)
- Loads configs/energy_registry.yaml.
- Implements Group-Structured Analytical Energy Evaluator (RELATIVE UNITS, NOT mJ)
  with unit assertions for monotonicity and group sharing.
- Extracts all 40 features across 30s epochs with NaN propagation for invalid segments.
- Appends the 40 feature columns to artifacts/cached_epochs.parquet.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import skew, kurtosis

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.environ.get("DREAMT_DATA_DIR", "/data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO/dreamt/data_64Hz")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "energy_registry.yaml")
PARQUET_PATH = os.path.join(PROJECT_ROOT, "artifacts", "cached_epochs.parquet")

FS = 64
EPOCH_SEC = 30
EPOCH_SAMPLES = FS * EPOCH_SEC  # 1920

_B_CARDIAC, _A_CARDIAC = butter(4, [0.5 / (0.5 * FS), 3.5 / (0.5 * FS)], btype="band")
_B_EDA, _A_EDA = butter(2, 1.0 / (0.5 * FS), btype="low")


def load_energy_registry(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_feature_names(registry: dict) -> list[str]:
    return list(registry["features"].keys())


def evaluate_energy(mask: np.ndarray, registry: dict, feature_names: list[str] | None = None) -> float:
    """
    Compute group-structured analytical energy (RELATIVE UNITS, NOT mJ) for a 40-bit mask.
    Physical sensor front-ends and shared preprocessing nodes are charged ONCE per active
    group/node; marginal feature costs are added per active feature.
    """
    if feature_names is None:
        feature_names = get_feature_names(registry)
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return 0.0

    sensors_cfg = registry["sensors"]
    nodes_cfg = registry["preprocessing_nodes"]
    feats_cfg = registry["features"]

    active_sensors = set()
    active_nodes = set()
    marginal_sum = 0.0

    for active, fname in zip(mask, feature_names):
        if not active:
            continue
        finfo = feats_cfg[fname]
        marginal_sum += float(finfo["marginal_cost"])
        for node in finfo["nodes"]:
            active_nodes.add(node)
            ninfo = nodes_cfg[node]
            if ninfo.get("sensor") is not None:
                active_sensors.add(ninfo["sensor"])
            for s in ninfo.get("depends_on_sensors", []):
                active_sensors.add(s)

    sensor_cost = sum(float(sensors_cfg[s]) for s in active_sensors)
    node_cost = sum(float(nodes_cfg[n]["cost"]) for n in active_nodes)
    return float(sensor_cost + node_cost + marginal_sum)


def run_energy_assertions(registry: dict) -> None:
    """Verify energy monotonicity and group-sharing subadditivity."""
    fnames = get_feature_names(registry)
    assert len(fnames) == 40, f"Expected 40 features, got {len(fnames)}"

    # 1. Zero mask -> 0 energy
    z_mask = np.zeros(40, dtype=bool)
    assert evaluate_energy(z_mask, registry, fnames) == 0.0

    # 2. Monotonicity: adding any feature never decreases energy
    rng = np.random.default_rng(42)
    for _ in range(50):
        m1 = rng.integers(0, 2, size=40, dtype=bool)
        e1 = evaluate_energy(m1, registry, fnames)
        idx = int(rng.integers(0, 40))
        m2 = m1.copy()
        m2[idx] = True
        e2 = evaluate_energy(m2, registry, fnames)
        assert e2 >= e1, f"Monotonicity violated: {e2} < {e1}"

    # 3. Group sharing: two PPG features together < sum of standalone costs
    m_hr = np.zeros(40, dtype=bool)
    m_hr[fnames.index("ppg_hr_mean")] = True
    m_ibi = np.zeros(40, dtype=bool)
    m_ibi[fnames.index("ppg_ibi_mean")] = True
    m_both = m_hr | m_ibi
    e_hr = evaluate_energy(m_hr, registry, fnames)
    e_ibi = evaluate_energy(m_ibi, registry, fnames)
    e_both = evaluate_energy(m_both, registry, fnames)
    assert e_both < (e_hr + e_ibi), f"Group sharing violated: {e_both} >= {e_hr} + {e_ibi}"
    print(f"[Stage 2] Energy DAG assertions passed (max_energy={evaluate_energy(np.ones(40, dtype=bool), registry, fnames):.2f} RELATIVE UNITS, NOT mJ)")


def _sample_entropy(x: np.ndarray, m: int = 2, r_scale: float = 0.2) -> float:
    n = len(x)
    if n < 10 or np.std(x) < 1e-8:
        return float("nan")
    r = r_scale * np.std(x)
    xm = np.array([x[i : i + m] for i in range(n - m)])
    xm1 = np.array([x[i : i + m + 1] for i in range(n - m - 1)])
    if len(xm1) < 2:
        return float("nan")
    # Vectorized Chebyshev distance counts
    d_m = np.max(np.abs(xm[:, None, :] - xm[None, :, :]), axis=2)
    d_m1 = np.max(np.abs(xm1[:, None, :] - xm1[None, :, :]), axis=2)
    b = (np.sum(d_m <= r) - len(xm)) / (len(xm) * (len(xm) - 1))
    a = (np.sum(d_m1 <= r) - len(xm1)) / (len(xm1) * (len(xm1) - 1))
    if a <= 0 or b <= 0:
        return float("nan")
    return float(-np.log(a / b))


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x))


def extract_ppg_features(bvp: np.ndarray, sqi_valid: bool) -> dict:
    nan_dict = {
        "ppg_hr_mean": np.nan, "ppg_hr_std": np.nan, "ppg_ibi_mean": np.nan, "ppg_ibi_std": np.nan,
        "ppg_rmssd": np.nan, "ppg_pnn50": np.nan, "ppg_vlf_power": np.nan, "ppg_lf_power": np.nan,
        "ppg_hf_power": np.nan, "ppg_lf_hf_ratio": np.nan, "ppg_sd1": np.nan, "ppg_sd2": np.nan,
        "ppg_sd_ratio": np.nan, "ppg_sample_entropy": np.nan, "ppg_perfusion_index": np.nan,
        "ppg_amplitude_mean": np.nan, "ppg_amplitude_std": np.nan, "ppg_snr": np.nan,
        "ppg_skewness": np.nan, "ppg_kurtosis": np.nan,
    }
    if not sqi_valid or np.any(~np.isfinite(bvp)) or np.std(bvp) < 1e-8:
        return nan_dict

    try:
        bvp_f = filtfilt(_B_CARDIAC, _A_CARDIAC, bvp)
    except Exception:
        return nan_dict

    std_f = np.std(bvp_f)
    if std_f < 1e-8:
        return nan_dict

    # Morphology & SQI
    ac = np.ptp(bvp_f)
    dc = np.abs(np.mean(bvp)) + 1e-6
    perf_idx = float(ac / dc)
    ppg_skew = float(skew(bvp_f))
    ppg_kurt = float(kurtosis(bvp_f))

    freqs, psd = welch(bvp, fs=FS, nperseg=min(512, len(bvp)))
    p_card = _trapz(psd[(freqs >= 0.5) & (freqs <= 3.5)], freqs[(freqs >= 0.5) & (freqs <= 3.5)])
    p_noise = _trapz(psd[freqs > 5.0], freqs[freqs > 5.0])
    snr_db = float(10.0 * np.log10(max(p_card, 1e-12) / max(p_noise, 1e-12)))

    # Peaks & IBI cleaning [300 ms, 2000 ms] + median-jump rejection
    peaks, _ = find_peaks(bvp_f, distance=int(0.3 * FS), prominence=0.2 * std_f)
    if len(peaks) < 3:
        nan_dict.update({
            "ppg_perfusion_index": perf_idx,
            "ppg_snr": snr_db,
            "ppg_skewness": ppg_skew,
            "ppg_kurtosis": ppg_kurt,
        })
        return nan_dict

    ibi_ms = np.diff(peaks) / FS * 1000.0
    valid_ibi = (ibi_ms >= 300.0) & (ibi_ms <= 2000.0)
    ibi_clean = ibi_ms[valid_ibi]
    if len(ibi_clean) >= 3:
        med_ibi = np.median(ibi_clean)
        ibi_clean = ibi_clean[np.abs(ibi_clean - med_ibi) <= 0.35 * med_ibi]

    if len(ibi_clean) < 2:
        nan_dict.update({
            "ppg_perfusion_index": perf_idx,
            "ppg_snr": snr_db,
            "ppg_skewness": ppg_skew,
            "ppg_kurtosis": ppg_kurt,
        })
        return nan_dict

    hr = 60000.0 / ibi_clean
    diff_ibi = np.diff(ibi_clean)
    rmssd = float(np.sqrt(np.mean(diff_ibi ** 2))) if len(diff_ibi) > 0 else np.nan
    pnn50 = float(np.mean(np.abs(diff_ibi) > 50.0) * 100.0) if len(diff_ibi) > 0 else np.nan
    sd1 = float(np.sqrt(0.5 * np.var(diff_ibi))) if len(diff_ibi) > 1 else np.nan
    sd2_val = 2.0 * np.var(ibi_clean) - 0.5 * np.var(diff_ibi) if len(diff_ibi) > 1 else np.nan
    sd2 = float(np.sqrt(max(sd2_val, 0.0))) if np.isfinite(sd2_val) else np.nan
    sd_ratio = float(sd1 / sd2) if (np.isfinite(sd1) and np.isfinite(sd2) and sd2 > 1e-8) else np.nan
    samp_en = _sample_entropy(ibi_clean)

    # Spectral HRV on BVP/IBI
    vlf_p = _trapz(psd[(freqs >= 0.003) & (freqs < 0.04)], freqs[(freqs >= 0.003) & (freqs < 0.04)])
    lf_p = _trapz(psd[(freqs >= 0.04) & (freqs < 0.15)], freqs[(freqs >= 0.04) & (freqs < 0.15)])
    hf_p = _trapz(psd[(freqs >= 0.15) & (freqs <= 0.40)], freqs[(freqs >= 0.15) & (freqs <= 0.40)])
    lf_hf = float(lf_p / hf_p) if hf_p > 1e-12 else np.nan

    peak_amps = bvp_f[peaks]
    return {
        "ppg_hr_mean": float(np.mean(hr)),
        "ppg_hr_std": float(np.std(hr)),
        "ppg_ibi_mean": float(np.mean(ibi_clean)),
        "ppg_ibi_std": float(np.std(ibi_clean)),
        "ppg_rmssd": rmssd,
        "ppg_pnn50": pnn50,
        "ppg_vlf_power": vlf_p,
        "ppg_lf_power": lf_p,
        "ppg_hf_power": hf_p,
        "ppg_lf_hf_ratio": lf_hf,
        "ppg_sd1": sd1,
        "ppg_sd2": sd2,
        "ppg_sd_ratio": sd_ratio,
        "ppg_sample_entropy": samp_en,
        "ppg_perfusion_index": perf_idx,
        "ppg_amplitude_mean": float(np.mean(peak_amps)),
        "ppg_amplitude_std": float(np.std(peak_amps)),
        "ppg_snr": snr_db,
        "ppg_skewness": ppg_skew,
        "ppg_kurtosis": ppg_kurt,
    }


def extract_acc_features(ax: np.ndarray, ay: np.ndarray, az: np.ndarray, acc_valid: bool) -> dict:
    nan_dict = {
        "acc_mag_mean": np.nan, "acc_mag_std": np.nan, "acc_mag_max": np.nan, "acc_mag_mad": np.nan,
        "acc_enmo_mean": np.nan, "acc_activity_count": np.nan, "acc_zero_crossings": np.nan,
        "acc_pitch_mean": np.nan, "acc_roll_mean": np.nan, "acc_posture_changes": np.nan,
        "acc_dominant_freq": np.nan, "acc_spectral_entropy": np.nan,
    }
    if not acc_valid:
        return nan_dict

    mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    mag_mean = float(np.mean(mag))
    mag_std = float(np.std(mag))
    mag_max = float(np.max(mag))
    mag_mad = float(np.median(np.abs(mag - np.median(mag))))
    # ENMO (assuming Empatica E4 1g ~ 64 units; normalize by median baseline)
    g_ref = np.median(mag) if np.median(mag) > 1e-3 else 1.0
    enmo = np.maximum(0.0, mag / g_ref - 1.0)
    enmo_mean = float(np.mean(enmo))

    mag_centered = mag - mag_mean
    act_count = float(np.sum(np.abs(mag_centered) > 0.05 * g_ref))
    zc = float(np.sum(np.diff(np.signbit(mag_centered)) != 0))

    pitch = np.arctan2(ax, np.sqrt(ay ** 2 + az ** 2) + 1e-6) * 180.0 / np.pi
    roll = np.arctan2(ay, az + 1e-6) * 180.0 / np.pi
    posture_changes = float(np.sum(np.abs(np.diff(pitch)) > 15.0))

    freqs, psd = welch(mag_centered, fs=FS, nperseg=min(512, len(mag_centered)))
    psd_sum = np.sum(psd)
    if psd_sum > 1e-12:
        dom_freq = float(freqs[np.argmax(psd)])
        p_norm = psd / psd_sum
        p_norm = p_norm[p_norm > 0]
        spec_ent = float(-np.sum(p_norm * np.log2(p_norm)) / np.log2(len(psd)))
    else:
        dom_freq = 0.0
        spec_ent = 0.0

    return {
        "acc_mag_mean": mag_mean, "acc_mag_std": mag_std, "acc_mag_max": mag_max, "acc_mag_mad": mag_mad,
        "acc_enmo_mean": enmo_mean, "acc_activity_count": act_count, "acc_zero_crossings": zc,
        "acc_pitch_mean": float(np.mean(pitch)), "acc_roll_mean": float(np.mean(roll)),
        "acc_posture_changes": posture_changes, "acc_dominant_freq": dom_freq, "acc_spectral_entropy": spec_ent,
    }


def extract_eda_features(eda: np.ndarray, eda_valid: bool) -> dict:
    if not eda_valid:
        return {"eda_mean": np.nan, "eda_std": np.nan, "eda_slope": np.nan, "eda_scr_peaks": np.nan}
    try:
        eda_f = filtfilt(_B_EDA, _A_EDA, eda)
    except Exception:
        eda_f = eda
    t = np.arange(len(eda_f), dtype=np.float32) / FS
    slope = float(np.polyfit(t, eda_f, 1)[0]) if np.std(eda_f) > 1e-8 else 0.0
    peaks, _ = find_peaks(eda_f, distance=FS * 2, prominence=max(1e-4, 0.1 * np.std(eda_f)))
    return {
        "eda_mean": float(np.mean(eda_f)),
        "eda_std": float(np.std(eda_f)),
        "eda_slope": slope,
        "eda_scr_peaks": float(len(peaks)),
    }


def extract_temp_features(temp: np.ndarray, temp_valid: bool) -> dict:
    if not temp_valid:
        return {"temp_mean": np.nan, "temp_std": np.nan, "temp_slope": np.nan}
    t = np.arange(len(temp), dtype=np.float32) / FS
    slope = float(np.polyfit(t, temp, 1)[0]) if np.std(temp) > 1e-8 else 0.0
    return {
        "temp_mean": float(np.mean(temp)),
        "temp_std": float(np.std(temp)),
        "temp_slope": slope,
    }


def process_subject_features(args: tuple[str, pd.DataFrame]) -> list[dict]:
    subject_id, sub_meta = args
    csv_path = os.path.join(DATASET_DIR, f"{subject_id}_whole_df.csv")
    df = pd.read_csv(
        csv_path,
        usecols=["BVP", "ACC_X", "ACC_Y", "ACC_Z", "TEMP", "EDA"],
        dtype=np.float32,
        low_memory=False,
    )
    n_epochs = len(df) // EPOCH_SAMPLES
    n_use = n_epochs * EPOCH_SAMPLES
    bvp_arr = df["BVP"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    ax_arr = df["ACC_X"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    ay_arr = df["ACC_Y"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    az_arr = df["ACC_Z"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    eda_arr = df["EDA"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    temp_arr = df["TEMP"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)

    rows = []
    for _, row in sub_meta.iterrows():
        ep_i = int(row["raw_epoch_idx"])
        bvp = bvp_arr[ep_i]
        ax, ay, az = ax_arr[ep_i], ay_arr[ep_i], az_arr[ep_i]
        eda = eda_arr[ep_i]
        temp = temp_arr[ep_i]

        feats = {}
        feats.update(extract_ppg_features(bvp, bool(row["sqi_valid"])))
        feats.update(extract_acc_features(ax, ay, az, bool(row["acc_valid"])))
        feats.update(extract_eda_features(eda, bool(row["eda_valid"])))
        feats.update(extract_temp_features(temp, bool(row["temp_valid"])))

        if bool(row["sqi_valid"]) and bool(row["acc_valid"]):
            mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
            if np.std(mag) > 1e-8 and np.std(bvp) > 1e-8:
                feats["cross_acc_bvp_corr"] = float(np.corrcoef(mag, bvp)[0, 1])
            else:
                feats["cross_acc_bvp_corr"] = np.nan
        else:
            feats["cross_acc_bvp_corr"] = np.nan

        feats["subject_id"] = subject_id
        feats["epoch_idx"] = int(row["epoch_idx"])
        rows.append(feats)
    return rows


def main():
    t0 = time.time()
    registry = load_energy_registry(CONFIG_PATH)
    run_energy_assertions(registry)
    feature_names = get_feature_names(registry)

    df_meta = pd.read_parquet(PARQUET_PATH)
    # Drop existing feature columns if re-running Stage 2
    cols_to_drop = [c for c in feature_names if c in df_meta.columns]
    if cols_to_drop:
        df_meta = df_meta.drop(columns=cols_to_drop)

    groups = [(sid, g) for sid, g in df_meta.groupby("subject_id", sort=True)]
    print(f"[Stage 2] Extracting 40 features for {len(groups)} subjects ({len(df_meta)} epochs)...")

    all_feat_rows = []
    n_workers = min(16, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(process_subject_features, g): g[0] for g in groups}
        for i, fut in enumerate(as_completed(futures), 1):
            all_feat_rows.extend(fut.result())
            if i % 25 == 0 or i == len(groups):
                print(f"  Extracted {i}/{len(groups)} subjects...")

    df_feats = pd.DataFrame(all_feat_rows)
    df_merged = df_meta.merge(df_feats, on=["subject_id", "epoch_idx"], how="left")
    df_merged.to_parquet(PARQUET_PATH, index=False)

    elapsed = time.time() - t0
    nan_rates = df_merged[feature_names].isna().mean()
    print("\n[Stage 2 Summary]")
    print(f"  Total columns     : {len(df_merged.columns)} (including 40 features)")
    print(f"  Mean NaN rate     : {nan_rates.mean() * 100:.2f}% (PPG NaN rate reflects SQI < 0 dB / <3 peaks)")
    print(f"  Saved to          : {PARQUET_PATH}")
    print(f"  Elapsed           : {elapsed:.1f}s")


if __name__ == "__main__":
    main()
