#!/usr/bin/env bash
# Single-command launcher for 4-instance parallel LIBERO evaluation from a saved RTX 4090 48GB image.
# Each shard runs independently on 1 x RTX 4090 48GB (no cross-node networking required) with MAX_RESPONSE=131072.
#
# Usage:
#   bash /opt/pear/examples/rtx4090/eval_libero_shard.sh <spatial | object | goal | 10 | smoke | all> [extra hydra args...]
#
# Optional export env vars (see examples/rtx4090/export_run_results.sh):
#   EXPORT_DIR=/root/autodl-fs/pear_results
#   EXPORT_HF_REPO=<user/pear-eval-logs> HF_TOKEN=<hf_...>
#   EXPORT_GIT_REPO=<https://token@github.com/user/repo.git>
#   EXPORT_HTTP_URL=<https://...>
#   EXPORT_STDOUT_BASE64=1
set -euo pipefail

SHARD=${1:?usage: eval_libero_shard.sh <spatial | object | goal | 10 | smoke | all> [extra hydra args...]}
shift

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)

# Ensure /opt image contents are symlinked into /root/autodl-tmp on freshly booted instances
if [ ! -e /root/autodl-tmp/pear_work ] && [ -d /opt/pear_work ]; then
  mkdir -p /root/autodl-tmp
  ln -sfn /opt/pear_work /root/autodl-tmp/pear_work
fi
if [ ! -e /root/autodl-tmp/pear ] && [ -d /opt/pear ]; then
  mkdir -p /root/autodl-tmp
  ln -sfn /opt/pear /root/autodl-tmp/pear
fi

case "$SHARD" in
  spatial)     EPISODES=$ROOT/pear/envs/libero/configs/libero_shard_spatial.json ;;
  object)      EPISODES=$ROOT/pear/envs/libero/configs/libero_shard_object.json ;;
  goal)        EPISODES=$ROOT/pear/envs/libero/configs/libero_shard_goal.json ;;
  10)          EPISODES=$ROOT/pear/envs/libero/configs/libero_shard_10.json ;;
  smoke)       EPISODES=$ROOT/pear/envs/libero/configs/libero_smoke.json ;;
  paired20)    EPISODES=$ROOT/pear/envs/libero/configs/libero_demo_paired20.json ;;
  paired_l10)  EPISODES=$ROOT/pear/envs/libero/configs/libero_demo_paired_l10.json ;;
  baseline400) EPISODES=$ROOT/pear/envs/libero/configs/libero_baseline_400.json ;;
  all)         EPISODES=$ROOT/pear/envs/libero/configs/libero_all.json ;;
  *)
    if [ -f "$SHARD" ]; then
      EPISODES=$SHARD
      SHARD=$(basename "$SHARD" .json)
    else
      echo "unknown shard '$SHARD' (expected: spatial | object | goal | 10 | smoke | baseline400 | all | <path.json>)" >&2
      exit 1
    fi
    ;;
esac

export WORK_DIR=${WORK_DIR:-/root/autodl-tmp/pear_work}
export EPISODES
export MAX_RESPONSE=${MAX_RESPONSE:-131072}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
export WEIGHT_MODE=${WEIGHT_MODE:-fp8}
export RUN_TAG=${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
export RUN_NAME=${RUN_NAME:-eval_libero_${SHARD}_${WEIGHT_MODE}_${RUN_TAG}}
export RUN=${RUN:-$WORK_DIR/runs/$RUN_NAME}

exec bash "$ROOT/examples/rtx4090/eval_libero_rtx4090.sh" "$@"
