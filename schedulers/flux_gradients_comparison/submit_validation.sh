#!/bin/bash
set -euo pipefail
source "${EHB_FG_PROJECT_ROOT:?}/schedulers/flux_gradients_comparison/settings.sh"
exec python "${EHB_FG_PROJECT_ROOT}/scripts/flux_gradients_project.py" submit-validation
