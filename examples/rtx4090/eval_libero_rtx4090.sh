#!/usr/bin/env bash
# Launches a single-node Ray rollout cluster on a 1 x RTX 4090 48GB instance and evaluates a model on LIBERO.
# By default runs the 8-episode smoke suite (pear/envs/libero/configs/libero_smoke.json) in online FP8 mode.
# For full parallel evaluation across 4 instances, pass EPISODES=.../libero_shard_{spatial,object,goal,10}.json.
#   WORK_DIR=/root/autodl-tmp/pear_work RUN=/root/autodl-tmp/pear_work/runs/smoke \
#     bash examples/rtx4090/eval_libero_rtx4090.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"

# Preserve venv shebang compatibility when image stores pear_work in /opt and a new instance mounts empty /root/autodl-tmp
if [ ! -e /root/autodl-tmp/pear_work ] && [ -d /opt/pear_work ]; then
  mkdir -p /root/autodl-tmp
  ln -sfn /opt/pear_work /root/autodl-tmp/pear_work
fi
if [ ! -e /root/autodl-tmp/pear ] && [ -d /opt/pear ]; then
  mkdir -p /root/autodl-tmp
  ln -sfn /opt/pear /root/autodl-tmp/pear
fi

export WORK_DIR=${WORK_DIR:-/root/autodl-tmp/pear_work}
export GPU=rtx4090
export MODEL_FILE=${MODEL_FILE:-$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b_rtx4090.sh}
export MODEL=${MODEL:-$WORK_DIR/models/Qwen3.8-27B-PEAR}
export EPISODES=${EPISODES:-$ROOT/pear/envs/libero/configs/libero_smoke.json}
export EVAL_STEP=${EVAL_STEP:-0}
export RUN=${RUN:-$WORK_DIR/runs/eval_libero_smoke}
export ROLLOUT_NNODES=1
# Auto-export evaluation records & diagnostic logs to AutoDL shared storage (/root/autodl-fs) for encapsulated runs
export EXPORT_DIR=${EXPORT_DIR:-/root/autodl-fs/pear_results}
EXPORT_SYNC_INTERVAL=${EXPORT_SYNC_INTERVAL:-60}

# Container-friendly defaults for 20 vCPU / 96 GiB RAM / 48 GiB /dev/shm AutoDL instances
export NUM_CPUS=${NUM_CPUS:-20}
export LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-8}
export OBJECT_STORE_GB=${OBJECT_STORE_GB:-8}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
export MAX_RESPONSE=${MAX_RESPONSE:-65536}
export WEIGHT_MODE=${WEIGHT_MODE:-fp8}
export RAY_PORT=${RAY_PORT:-6379}
export LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}

mkdir -p "$RUN"
RAY_BIN=$WORK_DIR/envs/verl/bin/ray
RUN_NAME=${RUN_NAME:-$(basename "$RUN")_$(hostname -s)}

export_results() {
  local is_final=${1:-0}
  bash "$ROOT/examples/rtx4090/export_run_results.sh" "$RUN" "$RUN_NAME" "$is_final" || true
}

cleanup() {
  if [ -n "${SYNC_PID:-}" ]; then
    kill "$SYNC_PID" 2>/dev/null || true
  fi
  export_results 1 || true
  if [ -n "${RAY_NODE_PID:-}" ]; then
    kill "$RAY_NODE_PID" 2>/dev/null || true
  fi
  "$RAY_BIN" stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

if [ -n "${EXPORT_DIR:-}" ] && [ -d "$(dirname "$EXPORT_DIR")" ]; then
  (
    while sleep "$EXPORT_SYNC_INTERVAL"; do
      export_results 0 || true
    done
  ) &
  SYNC_PID=$!
fi

"$RAY_BIN" stop --force >/dev/null 2>&1 || true

echo "== Starting single-node Ray rollout head (1 GPU, $NUM_CPUS CPUs, $LIBERO_SERVERS_PER_NODE LIBERO servers) =="
PORT=$RAY_PORT bash "$ROOT/scripts/start_ray_node.sh" rollout > "$RUN/ray_head.log" 2>&1 &
RAY_NODE_PID=$!

export RAY_ADDRESS=127.0.0.1:$RAY_PORT
for _ in $(seq 1 60); do
  if "$RAY_BIN" status --address "$RAY_ADDRESS" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$RAY_NODE_PID" 2>/dev/null; then
    echo "Ray head exited unexpectedly; log:" >&2
    cat "$RUN/ray_head.log" >&2
    exit 1
  fi
  sleep 1
done
"$RAY_BIN" status --address "$RAY_ADDRESS"

echo "== Running LIBERO evaluation: MODEL=$MODEL, EPISODES=$EPISODES, WEIGHT_MODE=$WEIGHT_MODE =="
# Default base.yaml requests 32 TransferQueue SimpleStorage actors (32 CPUs), which starves a 20-vCPU single container
TQ_STORAGE_UNITS=${TQ_STORAGE_UNITS:-2}
THINK_BUDGET_ARGS=()
if [ -n "${PEAR_TURN_THINK_BUDGET:-}" ] && [ "${PEAR_TURN_THINK_BUDGET}" != "0" ]; then
  THINK_BUDGET_ARGS+=(
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_TURN_THINK_BUDGET='${PEAR_TURN_THINK_BUDGET}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_TURN_THINK_START_TURN='${PEAR_TURN_THINK_START_TURN:-1}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_TURN_WRAPUP_BUDGET='${PEAR_TURN_WRAPUP_BUDGET:-512}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_TURN_ANSWER_BUDGET='${PEAR_TURN_ANSWER_BUDGET:-512}'"
  )
  if [ "${PEAR_THINK_SOFT_PROMPT+set}" = "set" ]; then
    THINK_BUDGET_ARGS+=(
      "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_THINK_SOFT_PROMPT='${PEAR_THINK_SOFT_PROMPT}'"
    )
  fi
  if [ "${PEAR_THINK_CLOSE_SUFFIX+set}" = "set" ]; then
    THINK_BUDGET_ARGS+=(
      "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_THINK_CLOSE_SUFFIX='${PEAR_THINK_CLOSE_SUFFIX}'"
    )
  fi
fi
if [ -n "${PEAR_MID_THINK_MODE:-}" ] && [ "${PEAR_MID_THINK_MODE}" != "off" ]; then
  THINK_BUDGET_ARGS+=(
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_MID_THINK_MODE='${PEAR_MID_THINK_MODE}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_MID_THINK_START_TURN='${PEAR_MID_THINK_START_TURN:-1}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_MID_THINK_END_TURN='${PEAR_MID_THINK_END_TURN:-0}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_MID_THINK_EFFORT='${PEAR_MID_THINK_EFFORT:-low}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_MID_THINK_CONTACT_Z='${PEAR_MID_THINK_CONTACT_Z:-12.0}'"
  )
  if [ "${PEAR_MID_THINK_HINT+set}" = "set" ]; then
    THINK_BUDGET_ARGS+=(
      "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_MID_THINK_HINT='${PEAR_MID_THINK_HINT}'"
    )
  fi
  if [ "${PEAR_MID_THINK_STOPPED_HINT+set}" = "set" ]; then
    THINK_BUDGET_ARGS+=(
      "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_MID_THINK_STOPPED_HINT='${PEAR_MID_THINK_STOPPED_HINT}'"
    )
  fi
  if [ "${PEAR_MID_THINK_CONTACT_HINT+set}" = "set" ]; then
    THINK_BUDGET_ARGS+=(
      "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_MID_THINK_CONTACT_HINT='${PEAR_MID_THINK_CONTACT_HINT}'"
    )
  fi
fi
if [ -n "${PEAR_PHYS_FEEDBACK:-}" ] && [ "${PEAR_PHYS_FEEDBACK}" != "0" ]; then
  THINK_BUDGET_ARGS+=(
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_PHYS_FEEDBACK='${PEAR_PHYS_FEEDBACK}'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PEAR_EMPTY_GRASP_WIDTH='${PEAR_EMPTY_GRASP_WIDTH:-1.0}'"
  )
fi
if [ -n "${PEAR_REASONING_EFFORT:-}" ]; then
  THINK_BUDGET_ARGS+=(
    "+data.apply_chat_template_kwargs.reasoning_effort=${PEAR_REASONING_EFFORT}"
  )
fi
bash "$ROOT/examples/eval/eval_libero.sh" \
  "transfer_queue.backend.SimpleStorage.num_data_storage_units=$TQ_STORAGE_UNITS" \
  "${THINK_BUDGET_ARGS[@]}" \
  "$@"
