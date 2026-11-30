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
# Disable hf-xet when using hf-mirror.com (xet tries cas-bridge.xethub.hf.co which stalls behind domestic mirrors)
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
export UV_PYTHON_INSTALL_MIRROR=${UV_PYTHON_INSTALL_MIRROR:-https://registry.npmmirror.com/-/binary/python-build-standalone}
export UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple/}
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
PYTORCH_CU130_MIRROR=${PYTORCH_CU130_MIRROR:-https://mirror.nju.edu.cn/pytorch/whl/cu130}
# Ignore any stale url.*.insteadOf mirrors baked into container ~/.gitconfig
export GIT_CONFIG_GLOBAL=${GIT_CONFIG_GLOBAL:-/dev/null}
export MODEL_FILE=${MODEL_FILE:-$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b_rtx4090.sh}
CLEAN_BUILD_CACHE=${CLEAN_BUILD_CACHE:-1}

# On AutoDL instances, enable academic proxy for GitHub while keeping domestic mirrors, PyPI, PyTorch & Conda direct
if [ -f /etc/network_turbo ] && [ "${USE_NETWORK_TURBO:-1}" = "1" ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo >/dev/null 2>&1 || true
  export no_proxy="localhost,127.0.0.1,modelscope.com,aliyun.com,aliyuncs.com,tencentyun.com,wisemodel.cn,hf-mirror.com,npmmirror.com,mirror.nju.edu.cn,pypi.org,files.pythonhosted.org,download.pytorch.org,anaconda.org,anaconda.com,flashinfer.ai"
  export NO_PROXY="$no_proxy"
fi

CHECK_ENV_ARGS='{"suite": "libero_spatial", "task_id": 0, "trial_id": 0}'
CHECK_ACTION='{"arm": {"x": 2.0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}'

# Shallow-fetch large GitHub repositories before install.sh runs (avoids full history clones over slow links)
shallow_checkout() {
  local dir=$1 url=$2 commit=$3
  if [ ! -d "$dir/.git" ] || ! git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
    rm -rf "$dir"
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$commit"
    git -C "$dir" checkout -q "$commit"
  fi
}

echo "== [1/5] Installing LIBERO simulator environment ($WORK_DIR/envs/libero) =="
mkdir -p "$WORK_DIR/src"
shallow_checkout "$WORK_DIR/src/LIBERO" "https://github.com/Lifelong-Robot-Learning/LIBERO.git" "8f1084e3132a39270c3a13ebe37270a43ece2a01"
bash "$ROOT/scripts/install.sh" libero

echo "== [2/5] Installing numactl ($WORK_DIR/envs/numactl) =="
bash "$ROOT/scripts/install.sh" numactl

echo "== [3/5] Installing verl + vLLM + FlashAttention-2 + LMCache for CUDA_ARCH=$CUDA_ARCH =="
shallow_checkout "$WORK_DIR/src/flash-attention" "https://github.com/Dao-AILab/flash-attention.git" "eed1971f5132630dc296fe37601e834d4b57a248"
# Pre-seed the 3 large cu130 PyTorch wheels from domestic NJU mirror before verl/install.sh runs
(
  # shellcheck source=../../scripts/install/common.sh
  source "$ROOT/scripts/install/common.sh"
  create_environment "$WORK_DIR/envs/verl" "$VERL_PYTHON_VERSION"
  uv pip install --python "$WORK_DIR/envs/verl/bin/python" \
    --index "$PYTORCH_CU130_MIRROR" \
    --constraint "$ROOT/scripts/install/verl/constraints.txt" \
    --no-deps torch torchvision torchaudio || true
)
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
