#!/usr/bin/env bash
# Called by serve.sh before the engine starts. Patches the installed vllm package so the rank-2 abliteration runs.
set -euo pipefail
export VLLM_DS_ABLIT="${ABLIT_EDIT_FILE:?}"
exec python3 -I /ablit/vllm_ablit.py apply --vllm-dir "${VLLM_PKG_DIR:?}"
