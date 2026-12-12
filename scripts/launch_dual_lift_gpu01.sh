#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/checkpoints/dual_lift"
LOG="$REPO/logs/dual_lift"
mkdir -p "$OUT" "$LOG"

COMMON="cd $REPO && export PYTHON_BIN=/mnt/data/dakun/envs/openpi/bin/python PYTHONPATH=$REPO/lerobot/src:$REPO CONFIG=$REPO/configs/dual_lift_dakun.json PYTHONUNBUFFERED=1"

tmux new-session -d -s dual_lift_dp -n gpu0_dp_state \
  "bash -lc '$COMMON && echo \$\$ > $LOG/gpu0_dp_state.pid && CUDA_VISIBLE_DEVICES=0 exec scripts/train_dp_state.sh --device cuda --output $OUT/gpu0_dp_state.pt 2>&1 | tee $LOG/gpu0_dp_state.log'"

tmux new-window -t dual_lift_dp -n gpu0_bimanual_state \
  "bash -lc '$COMMON && echo \$\$ > $LOG/gpu0_bimanual_state.pid && CUDA_VISIBLE_DEVICES=0 exec scripts/train_bimanual_state.sh --device cuda --output $OUT/gpu0_bimanual_state.pt 2>&1 | tee $LOG/gpu0_bimanual_state.log'"

tmux new-window -t dual_lift_dp -n gpu1_dp_command \
  "bash -lc '$COMMON && echo \$\$ > $LOG/gpu1_dp_command.pid && CUDA_VISIBLE_DEVICES=1 exec scripts/train_dp_command.sh --device cuda --output $OUT/gpu1_dp_command.pt 2>&1 | tee $LOG/gpu1_dp_command.log'"

tmux new-window -t dual_lift_dp -n gpu1_bimanual_command \
  "bash -lc '$COMMON && echo \$\$ > $LOG/gpu1_bimanual_command.pid && CUDA_VISIBLE_DEVICES=1 exec scripts/train_bimanual_command.sh --device cuda --output $OUT/gpu1_bimanual_command.pt 2>&1 | tee $LOG/gpu1_bimanual_command.log'"
