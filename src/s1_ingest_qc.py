#!/usr/bin/env python3
"""
Stage 1: DREAMT Ingestion & Quality-Control Cache (s1_ingest_qc.py)
- Ingests 64 Hz wearable signals (BVP, ACC_X/Y/Z, EDA, TEMP) and 30s AASM/PSG
  stage annotations from /data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO/dreamt/data_64Hz/.
- Strips contiguous pre-sleep Preparation ('P') epochs at recording start while
  preserving post-lights-off nocturnal Wake ('W') epochs.
- Maps 5-class AASM stages (Wake, N1, N2, N3, REM) and 3-class targets (Wake=0, NREM=1, REM=2).
- Computes cardiac-band SQI (0.5-3.5 Hz SNR vs >5 Hz motion noise, systolic peak count)
  without silent zero-imputation.
- Saves /data/shenoy_workspace/Syncthing/Code/SACQ/artifacts/cached_epochs.parquet.
"""

import os
import sys
import time
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.environ.get("DREAMT_DATA_DIR", "/data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO/dreamt/data_64Hz")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
OUTPUT_PARQUET = os.path.join(ARTIFACTS_DIR, "cached_epochs.parquet")

FS = 64
EPOCH_SEC = 30
EPOCH_SAMPLES = FS * EPOCH_SEC  # 1920 samples

STAGE_5CLASS_MAP = {
    "W": "Wake",
    "N1": "N1",
    "N2": "N2",
    "N3": "N3",
    "R": "REM",
}
STAGE_3CLASS_MAP = {
    "Wake": 0,
    "N1": 1,
    "N2": 1,
    "N3": 1,
    "REM": 2,
}

# Precompute 0.5-3.5 Hz Butterworth bandpass filter coefficients
_B_CARDIAC, _A_CARDIAC = butter(4, [0.5 / (0.5 * FS), 3.5 / (0.5 * FS)], btype="band")


def compute_epoch_sqi(bvp: np.ndarray) -> tuple[float, int, bool]:
    """Compute cardiac-band SQI (0.5-3.5 Hz SNR vs >5 Hz) and systolic peak count."""
    if np.any(~np.isfinite(bvp)) or np.std(bvp) < 1e-8:
        return float("nan"), 0, False

    try:
        bvp_filt = filtfilt(_B_CARDIAC, _A_CARDIAC, bvp)
    except Exception:
        return float("nan"), 0, False

    freqs, psd = welch(bvp, fs=FS, nperseg=min(512, len(bvp)))
    cardiac_mask = (freqs >= 0.5) & (freqs <= 3.5)
    noise_mask = freqs > 5.0
    p_cardiac = np.trapezoid(psd[cardiac_mask], freqs[cardiac_mask]) if hasattr(np, "trapezoid") else np.trapz(psd[cardiac_mask], freqs[cardiac_mask])
    p_noise = np.trapezoid(psd[noise_mask], freqs[noise_mask]) if hasattr(np, "trapezoid") else np.trapz(psd[noise_mask], freqs[noise_mask])

    if p_noise <= 1e-12:
        snr_db = 30.0 if p_cardiac > 1e-12 else float("nan")
    elif p_cardiac <= 1e-12:
        snr_db = -30.0
    else:
        snr_db = float(10.0 * np.log10(p_cardiac / p_noise))

    # Systolic peak count: minimum distance 0.3s (200 bpm max), prominence > 0.2 * std
    std_f = np.std(bvp_filt)
    if std_f < 1e-8:
        n_peaks = 0
    else:
        peaks, _ = find_peaks(bvp_filt, distance=int(0.3 * FS), prominence=0.2 * std_f)
        n_peaks = int(len(peaks))

    sqi_valid = bool(np.isfinite(snr_db) and (snr_db >= 0.0) and (n_peaks >= 3))
    return snr_db, n_peaks, sqi_valid


def process_subject(csv_path: str) -> list[dict]:
    """Ingest a single subject CSV and return epoch-level metadata + QC records."""
    fname = os.path.basename(csv_path)
    subject_id = fname.split("_")[0]

    df = pd.read_csv(
        csv_path,
        usecols=["TIMESTAMP", "BVP", "ACC_X", "ACC_Y", "ACC_Z", "TEMP", "EDA", "Sleep_Stage"],
        dtype={
            "TIMESTAMP": np.float64,
            "BVP": np.float32,
            "ACC_X": np.float32,
            "ACC_Y": np.float32,
            "ACC_Z": np.float32,
            "TEMP": np.float32,
            "EDA": np.float32,
            "Sleep_Stage": str,
        },
        low_memory=False,
    )

    n_total = len(df)
    n_epochs = n_total // EPOCH_SAMPLES
    if n_epochs == 0:
        return []

    # Trim to exact multiple of EPOCH_SAMPLES
    n_use = n_epochs * EPOCH_SAMPLES
    stages_raw = df["Sleep_Stage"].to_numpy(dtype=str)[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    # Take mode/first stage per 30s epoch (annotations are constant within 30s)
    epoch_stages_raw = [str(s[0]).strip() for s in stages_raw]

    # Strip contiguous pre-sleep 'P' epochs at the start
    start_idx = 0
    while start_idx < n_epochs and epoch_stages_raw[start_idx] == "P":
        start_idx += 1

    if start_idx >= n_epochs:
        return []

    bvp_arr = df["BVP"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    acc_x = df["ACC_X"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    acc_y = df["ACC_Y"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    acc_z = df["ACC_Z"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    eda_arr = df["EDA"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    temp_arr = df["TEMP"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)
    ts_arr = df["TIMESTAMP"].values[:n_use].reshape(n_epochs, EPOCH_SAMPLES)

    records = []
    for ep_i in range(start_idx, n_epochs):
        raw_st = epoch_stages_raw[ep_i]
        if raw_st not in STAGE_5CLASS_MAP:
            continue  # Skip any trailing 'P' or missing/unknown stage

        st_5 = STAGE_5CLASS_MAP[raw_st]
        st_3 = STAGE_3CLASS_MAP[st_5]

        bvp_ep = bvp_arr[ep_i]
        acc_valid = bool(
            np.all(np.isfinite(acc_x[ep_i]))
            and np.all(np.isfinite(acc_y[ep_i]))
            and np.all(np.isfinite(acc_z[ep_i]))
        )
        bvp_valid = bool(np.all(np.isfinite(bvp_ep)) and np.std(bvp_ep) > 1e-8)
        eda_valid = bool(np.all(np.isfinite(eda_arr[ep_i])))
        temp_valid = bool(np.all(np.isfinite(temp_arr[ep_i])))

        snr_db, n_peaks, sqi_valid = compute_epoch_sqi(bvp_ep)

        records.append(
            {
                "subject_id": subject_id,
                "raw_epoch_idx": ep_i,
                "epoch_idx": ep_i - start_idx,
                "timestamp_start": float(ts_arr[ep_i, 0]),
                "stage_5class": st_5,
                "stage_3class": st_3,
                "sqi_snr_db": snr_db,
                "sqi_n_peaks": n_peaks,
                "sqi_valid": sqi_valid,
                "bvp_valid": bvp_valid,
                "acc_valid": acc_valid,
                "eda_valid": eda_valid,
                "temp_valid": temp_valid,
            }
        )

    return records


def main():
    t0 = time.time()
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(DATASET_DIR, "S*_whole_df.csv")))
    if not csv_files:
        print(f"ERROR: No subject CSVs found in {DATASET_DIR}", file=sys.stderr)
        sys.exit(1)

    print(f"[Stage 1] Found {len(csv_files)} subject CSVs in {DATASET_DIR}")

    all_records = []
    n_workers = min(16, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(process_subject, p): p for p in csv_files}
        for i, fut in enumerate(as_completed(futures), 1):
            recs = fut.result()
            all_records.extend(recs)
            if i % 25 == 0 or i == len(csv_files):
                print(f"  Processed {i}/{len(csv_files)} subjects ({len(all_records)} epochs so far)...")

    df_out = pd.DataFrame(all_records)
    df_out.sort_values(["subject_id", "epoch_idx"], inplace=True)
    df_out.reset_index(drop=True, inplace=True)

    df_out.to_parquet(OUTPUT_PARQUET, index=False)

    elapsed = time.time() - t0
    n_subj = df_out["subject_id"].nunique()
    n_ep = len(df_out)
    n_sqi = int(df_out["sqi_valid"].sum())
    print("\n[Stage 1 Summary]")
    print(f"  Subjects ingested : {n_subj}")
    print(f"  Valid sleep epochs: {n_ep}")
    print(f"  SQI valid epochs  : {n_sqi} ({100.0 * n_sqi / n_ep:.1f}%)")
    print(f"  3-class dist      : {df_out['stage_3class'].value_counts().sort_index().to_dict()}")
    print(f"  5-class dist      : {df_out['stage_5class'].value_counts().to_dict()}")
    print(f"  Saved to          : {OUTPUT_PARQUET}")
    print(f"  Elapsed           : {elapsed:.1f}s")


if __name__ == "__main__":
    main()
