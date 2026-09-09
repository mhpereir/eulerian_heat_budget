#!/bin/bash
# Submit the yearly production heat-budget array.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?PROJECT_ROOT must identify the clean Venus checkout}"
SCHEDULER_DIR="${SCHEDULER_DIR:-${PROJECT_ROOT}/schedulers}"
SCRIPT_DIR="${SCRIPT_DIR:-${PROJECT_ROOT}/scripts}"
SETTINGS_FILE="${PRODUCTION_RUN_CLI_SETTINGS:-${SCHEDULER_DIR}/production_run_cli_settings.sh}"
QSUB_BIN="${QSUB_BIN:-/opt/pbs/bin/qsub}"
MAX_PARALLEL="${MAX_PARALLEL:-5}"

source "${SETTINGS_FILE}"
ehb_require_external_production_paths
EXPECTED_COMMIT=$(ehb_verify_production_submission_checkout)
DEPENDENCY_ARGS=()
if [[ -n "${RUN_BUDGET_AFTEROK_JOB_ID:-}" ]]; then
  if [[ "${DATA_SOURCE}" != "staged_arco_cache" ]]; then
    echo "[error] RUN_BUDGET_AFTEROK_JOB_ID requires DATA_SOURCE=staged_arco_cache." >&2
    exit 2
  fi
  if [[ -z "${PYTHON_EXECUTABLE:-}" ]]; then
    export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/miniconda3}"
    source "${MAMBA_ROOT_PREFIX}/etc/profile.d/mamba.sh"
    VENUS_MAMBA_ENV="${VENUS_MAMBA_ENV:-dev_env}"
    mamba activate "${VENUS_MAMBA_ENV}"
    PYTHON_EXECUTABLE=$(command -v python)
  fi
  VERIFY_ARGS=()
  ehb_build_staged_campaign_init_args VERIFY_ARGS
  VERIFY_ARGS=("verify-consolidation" "${VERIFY_ARGS[@]:3}")
  "${PYTHON_EXECUTABLE}" "${SCRIPT_DIR}/staged_arco_run_manifest.py" \
    "${VERIFY_ARGS[@]}" \
    --manifest-path "${STAGED_RUN_MANIFEST_PATH}" \
    --staged-cache-root "${STAGED_CACHE_ROOT}" \
    --git-commit "${EXPECTED_COMMIT}" \
    --consolidation-job-id "${RUN_BUDGET_AFTEROK_JOB_ID}"
  DEPENDENCY_ARGS=(-W "depend=afterok:${RUN_BUDGET_AFTEROK_JOB_ID}")
else
  ehb_require_consolidated_staged_cache
fi

if [[ ! -x "${QSUB_BIN}" ]]; then
  echo "[error] qsub is not executable: ${QSUB_BIN}" >&2
  exit 2
fi
if (( MAX_PARALLEL < 1 )); then
  echo "[error] MAX_PARALLEL must be at least one." >&2
  exit 2
fi
if [[ ! "${RUN_BUDGET_WALLTIME}" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]; then
  echo "[error] RUN_BUDGET_WALLTIME must use HH:MM:SS format." >&2
  exit 2
fi
mkdir -p "${LOG_DIR}" "${PRODUCTION_OUTPUT_DIR}"
if [[ ! -w "${LOG_DIR}" || ! -w "${PRODUCTION_OUTPUT_DIR}" ]]; then
  echo "[error] production log or output directory is not writable." >&2
  exit 2
fi

TASK_COUNT=$((END_YEAR - START_YEAR + 1))
if (( TASK_COUNT < 1 )); then
  echo "[error] END_YEAR must not precede START_YEAR." >&2
  exit 2
fi
LAST_TASK=$((TASK_COUNT - 1))

EXPORTS="PROJECT_ROOT=${PROJECT_ROOT},EXPECTED_COMMIT=${EXPECTED_COMMIT},PRODUCTION_RUN_CLI_SETTINGS=${SETTINGS_FILE}"
EXPORTS+=",START_YEAR=${START_YEAR},END_YEAR=${END_YEAR},RUN_START_MONTH_DAY=${RUN_START_MONTH_DAY}"
EXPORTS+=",RUN_END_MONTH_DAY=${RUN_END_MONTH_DAY},DATA_SOURCE=${DATA_SOURCE}"
EXPORTS+=",CAMPAIGN_ID=${CAMPAIGN_ID},RUN_ID=${RUN_ID},REGION=${REGION},MARGIN_N=${MARGIN_N}"
EXPORTS+=",ZG_TOP_PA=${ZG_TOP_PA},ZG_BOTTOM=${ZG_BOTTOM},ZG_BOTTOM_PA=${ZG_BOTTOM_PA}"
EXPORTS+=",ALLOW_BOTTOM_OVERFLOW=${ALLOW_BOTTOM_OVERFLOW}"
EXPORTS+=",ENABLE_DIAGNOSTIC_PLOTS=${ENABLE_DIAGNOSTIC_PLOTS}"
EXPORTS+=",ENABLE_CONSTANT_TEMPERATURE_TEST=${ENABLE_CONSTANT_TEMPERATURE_TEST}"
EXPORTS+=",ENABLE_BENCHMARK_VARIABLES=${ENABLE_BENCHMARK_VARIABLES}"
EXPORTS+=",STAGED_CACHE_ROOT=${STAGED_CACHE_ROOT},PRODUCTION_OUTPUT_DIR=${PRODUCTION_OUTPUT_DIR}"
EXPORTS+=",MANIFEST_PATH=${MANIFEST_PATH},MANIFEST_LOCK_DIR=${MANIFEST_LOCK_DIR}"
EXPORTS+=",MANIFEST_WAIT_SECONDS=${MANIFEST_WAIT_SECONDS},VENUS_MAMBA_ENV=${VENUS_MAMBA_ENV:-dev_env}"
EXPORTS+=",LOG_DIR=${LOG_DIR},EHB_WORKSPACE_ROOT=${EHB_WORKSPACE_ROOT}"
EXPORTS+=",EHB_CAMPAIGN_DATA_ROOT=${EHB_CAMPAIGN_DATA_ROOT}"
EXPORTS+=",EHB_STAGED_ZARR_ROOT=${EHB_STAGED_ZARR_ROOT}"
EXPORTS+=",EHB_RUN_BUDGET_ROOT=${EHB_RUN_BUDGET_ROOT},EHB_LOG_ROOT=${EHB_LOG_ROOT}"
EXPORTS+=",RUN_BUDGET_AFTEROK_JOB_ID=${RUN_BUDGET_AFTEROK_JOB_ID:-}"

echo "[submit] run_id=${RUN_ID}"
echo "[submit] cache_root=${STAGED_CACHE_ROOT}"
echo "[submit] output_dir=${PRODUCTION_OUTPUT_DIR}"
echo "[submit] log_dir=${LOG_DIR}"
echo "[submit] commit=${EXPECTED_COMMIT}"
echo "[submit] walltime=${RUN_BUDGET_WALLTIME}"
echo "[submit] afterok_job_id=${RUN_BUDGET_AFTEROK_JOB_ID:-none}"
if (( TASK_COUNT == 1 )); then
  echo "[submit] production_serial_year=${START_YEAR}"
  PRODUCTION_JOB_ID=$(
    "${QSUB_BIN}" \
      "${DEPENDENCY_ARGS[@]}" \
      -C "#NO_PBS_DIRECTIVES" \
      -N eulerian_heat_budget_prod \
      -l select=1:ncpus=8:mem=25gb \
      -l walltime="${RUN_BUDGET_WALLTIME}" \
      -j oe \
      -o "${LOG_DIR}/" \
      -v "${EXPORTS},EHB_SERIAL_TASK_INDEX=0" \
      "${SCHEDULER_DIR}/schedule_run_budget_production.sh"
  )
else
  echo "[submit] production_array=0-${LAST_TASK}%${MAX_PARALLEL}"
  PRODUCTION_JOB_ID=$(
    "${QSUB_BIN}" \
      "${DEPENDENCY_ARGS[@]}" \
      -J "0-${LAST_TASK}%${MAX_PARALLEL}" \
      -l walltime="${RUN_BUDGET_WALLTIME}" \
      -o "${LOG_DIR}/" \
      -v "${EXPORTS}" \
      "${SCHEDULER_DIR}/schedule_run_budget_production.sh"
  )
fi
echo "[submit] production_job_id=${PRODUCTION_JOB_ID}"
