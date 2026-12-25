#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
LOG_FILE="${PROJECT_ROOT}/artifacts/pipeline.log"

mkdir -p "${PROJECT_ROOT}/artifacts/figures"

START_STAGE=${1:-1}

STAGES=(
  "1:${PROJECT_ROOT}/src/s1_ingest_qc.py:Stage 1 - DREAMT Ingestion & QC"
  "2:${PROJECT_ROOT}/src/s2_features_energy.py:Stage 2 - 40-Feature Extraction & Energy DAG"
  "3:${PROJECT_ROOT}/src/s3_baselines_cv.py:Stage 3 - 5-Fold Subject-Grouped Baselines"
  "4:${PROJECT_ROOT}/src/s4_nsga2_pareto.py:Stage 4 - Tri-Objective NSGA-II Pareto Search"
  "5:${PROJECT_ROOT}/src/s5_cascade_plots.py:Stage 5 - 3-Tier Cascade, Tables & Figures"
  "10:${PROJECT_ROOT}/src/s10_final_paper_additions.py:Stage 10 - Final Paper Additions"
)

echo "=== SACQ Pipeline Started at $(date -Iseconds) (start_stage=${START_STAGE}) ===" | tee -a "${LOG_FILE}"

for entry in "${STAGES[@]}"; do
  IFS=":" read -r stage_num script_path stage_name <<< "${entry}"
  if [ "${stage_num}" -lt "${START_STAGE}" ]; then
    echo "[SKIP] ${stage_name}" | tee -a "${LOG_FILE}"
    continue
  fi
  if [ ! -f "${script_path}" ]; then
    echo "[ERROR] Missing script: ${script_path}" | tee -a "${LOG_FILE}"
    exit 1
  fi

  echo "[RUN] ${stage_name} ($(date -Iseconds))" | tee -a "${LOG_FILE}"
  t_start=$(date +%s)
  "${PYTHON_BIN}" "${script_path}" 2>&1 | tee -a "${LOG_FILE}"
  status=${PIPESTATUS[0]}
  t_end=$(date +%s)
  duration=$((t_end - t_start))

  if [ "${status}" -ne 0 ]; then
    echo "[FAIL] ${stage_name} exited with status ${status} after ${duration}s" | tee -a "${LOG_FILE}"
    exit "${status}"
  fi
  echo "[DONE] ${stage_name} completed in ${duration}s" | tee -a "${LOG_FILE}"
done

echo "=== SACQ Pipeline Finished at $(date -Iseconds) ===" | tee -a "${LOG_FILE}"
