#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON_BIN:-../flexiv-policy-runner/.venv/bin/python}" deploy.py --config "${CONFIG:-configs/deployment_flexiv.json}" "$@"
