#!/usr/bin/env bash
# Installs PEAR's LIBERO + verl environments and downloads Qwen3.8-27B-PEAR on a single RTX 4090 48GB instance
# (e.g., AutoDL container with ~100 GB local disk and 96 GB cgroup RAM).
#   WORK_DIR=/root/autodl-tmp/pear_work bash examples/rtx4090/install_rtx4090.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"

export WORK_DIR=${WORK_DIR:-/root/autodl-tmp/pear_work}
export CUDA_ARCH=${CUDA_ARCH:-8.9}
export MAX_JOBS=${MAX_JOBS:-8}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export MODEL_FILE=${MODEL_FILE:-$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b_rtx4090.sh}
CLEAN_BUILD_CACHE=${CLEAN_BUILD_CACHE:-1}

# On AutoDL instances, enable academic proxy for GitHub while keeping PyPI / PyTorch / Conda / hf-mirror direct
if [ -f /etc/network_turbo ] && [ "${USE_NETWORK_TURBO:-1}" = "1" ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo >/dev/null 2>&1 || true
  export no_proxy="localhost,127.0.0.1,modelscope.com,aliyuncs.com,tencentyun.com,wisemodel.cn,hf-mirror.com,pypi.org,files.pythonhosted.org,download.pytorch.org,anaconda.org,anaconda.com,flashinfer.ai"
  export NO_PROXY="$no_proxy"
fi

CHECK_ENV_ARGS='{"suite": "libero_spatial", "task_id": 0, "trial_id": 0}'
CHECK_ACTION='{"arm": {"x": 2.0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}'

echo "== [1/5] Installing LIBERO simulator environment ($WORK_DIR/envs/libero) =="
bash "$ROOT/scripts/install.sh" libero

echo "== [2/5] Installing numactl ($WORK_DIR/envs/numactl) =="
bash "$ROOT/scripts/install.sh" numactl

echo "== [3/5] Installing verl + vLLM + FlashAttention-2 + LMCache for CUDA_ARCH=$CUDA_ARCH =="
bash "$ROOT/scripts/install.sh" verl

if [ "$CLEAN_BUILD_CACHE" = "1" ]; then
  echo "== Cleaning wheel/build caches to free disk space before 55GB model download =="
  rm -rf "$WORK_DIR/cache/uv" "$WORK_DIR/cache/pip" "$WORK_DIR/cache/micromamba"
fi

echo "== [4/5] Downloading model from $MODEL_FILE (HF_ENDPOINT=$HF_ENDPOINT) =="
bash "$ROOT/scripts/download_model.sh"

echo "== [5/5] Running GPU environment & LIBERO simulator checks =="
(
  export VERL_ENV=$WORK_DIR/envs/verl LOCAL_DIR=$WORK_DIR/cache/environment_test
  # shellcheck source=../../scripts/gpu_process_variables.sh
  source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
  "$VERL_ENV/bin/python" -m pytest "$ROOT/tests/test_training_environment_on_gpu.py"
)
LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python \
  LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero \
  LIBERO_MESA_DIR=$WORK_DIR/envs/mesa \
  "$WORK_DIR/envs/verl/bin/python" -m pear.sim.checker \
  --tool-config "$ROOT/pear/envs/libero/configs/tool_config.yaml" \
  --env-args "$CHECK_ENV_ARGS" \
  --action "$CHECK_ACTION" \
  --log-dir "$WORK_DIR/runs/install/rtx4090"

echo "== Installation and verification succeeded! =="
