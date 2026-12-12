#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON_BIN:-python}" train.py --config "${CONFIG:-configs/dual_lift.json}" --experiment paper_joint_command "$@"
