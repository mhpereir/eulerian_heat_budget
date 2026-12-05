#!/bin/bash
# Research-only bootstrap. Campaign, resources and paths are in an explicit JSON file.
set -euo pipefail
: "${EHB_FG_WORKSPACE_ROOT:?Set the dedicated research workspace}"
: "${EHB_FG_PROJECT_ROOT:?Set the named research execution checkout}"
: "${EHB_FG_SETTINGS_FILE:?Set the immutable research JSON settings file}"
: "${EHB_FG_MAMBA_ROOT:?Set the Mamba installation root}"
export EHB_FG_WORKSPACE_ROOT EHB_FG_PROJECT_ROOT EHB_FG_SETTINGS_FILE EHB_FG_MAMBA_ROOT
export EHB_FG_MAMBA_ENV="${EHB_FG_MAMBA_ENV:-dev_env}"
export MAMBA_ROOT_PREFIX="${EHB_FG_MAMBA_ROOT}"
source "${EHB_FG_MAMBA_ROOT}/etc/profile.d/mamba.sh"
mamba activate "${EHB_FG_MAMBA_ENV}"
python -c 'import sys; print(sys.executable)'
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Do not inherit the original project's runtime path configuration.
unset EHB_DATA_ROOT EHB_OUTPUT_ROOT EHB_WORKSPACE_ROOT STAGED_CACHE_ROOT PRODUCTION_OUTPUT_DIR LOG_DIR
