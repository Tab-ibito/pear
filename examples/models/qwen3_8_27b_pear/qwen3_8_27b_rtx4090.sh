# shellcheck shell=bash disable=SC2034
# Sourced, not run: Qwen3.8-27B-PEAR configured for single-GPU RTX 4090 48GB instances (Ada Lovelace, SM89).
# Supports WEIGHT_MODE=fp8 (default: online vLLM FP8 quantization + FP8 KV cache on Ada Tensor Cores),
# WEIGHT_MODE=bf16_offload (native BF16 with pinned host memory offload), or WEIGHT_MODE=bf16 (for smaller models).

MODEL_REPO=mit-han-lab/Qwen3.8-27B-PEAR
MODEL_REVISION=65176e435e5fa80a059ebfafaf8215e6ad00a83e
MODEL_MODULES=pear.models.qwen3_5.tool_parser
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
WEIGHT_MODE=${WEIGHT_MODE:-fp8}

model_image_tokens() {
  local token_px=32
  local columns=$((($1 + token_px / 2) / token_px))
  local rows=$((($2 + token_px / 2) / token_px))
  echo $((columns * rows))
}

configure_rtx4090() {
  GPUS_PER_NODE=${GPUS_PER_NODE:-1}
  TP=${TP:-1}
  LMCACHE_ARGS=("+actor_rollout_ref.rollout.custom.lmcache={enable: false}")
  SP=${SP:-1}
  FSDP_SIZE=${FSDP_SIZE:-1}
  ATTN_IMPL=flash_attention_2
  RETAIN_ATTN=true
  TOK_PER_GPU=${TOK_PER_GPU:-32768}
  ACTIVATION_OFFLOAD_ARGS=(actor_rollout_ref.model.enable_activation_offload=True)
  TQ_NODE_RESOURCE=${TQ_NODE_RESOURCE:-trainer}
}

case "$GPU" in
  rtx4090) configure_rtx4090 ;;
  *)
    echo "unknown GPU $GPU (expected rtx4090)"
    exit 1
    ;;
esac

WEIGHT_ROLLOUT_ARGS=()
WEIGHT_SERVER_ARGS=()
case "$WEIGHT_MODE" in
  fp8)
    # Disable Fp32Modules cast during eval/serve so dynamically quantized fp8_e4m3fn parameters stay intact
    WEIGHT_ROLLOUT_ARGS=(
      "actor_rollout_ref.rollout.fp32_modules=[]"
      "+actor_rollout_ref.rollout.engine_kwargs.vllm.quantization=fp8"
      "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=fp8"
    )
    WEIGHT_SERVER_ARGS=(--quantization fp8 --kv-cache-dtype fp8)
    ;;
  bf16_offload)
    CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-14}
    WEIGHT_ROLLOUT_ARGS=(
      "+actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_gb=$CPU_OFFLOAD_GB"
    )
    WEIGHT_SERVER_ARGS=(--cpu-offload-gb "$CPU_OFFLOAD_GB")
    ;;
  bf16)
    ;;
  *)
    echo "unknown WEIGHT_MODE $WEIGHT_MODE (fp8 | bf16_offload | bf16)"
    exit 1
    ;;
esac

MODEL_ARGS=(
  +qwen3_5=config
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.trust_remote_code=True
  "+actor_rollout_ref.model.override_config.attn_implementation=$ATTN_IMPL"
  +data.apply_chat_template_kwargs.enable_thinking=true
)

MODEL_ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP"
  actor_rollout_ref.rollout.kernels=null
  "${LMCACHE_ARGS[@]}"
  "${WEIGHT_ROLLOUT_ARGS[@]}"
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization="${GPU_MEM_UTIL:-0.88}"
)

MODEL_TRAINING_ARGS=(
  actor_rollout_ref.actor.fsdp_config.use_gpu_backend=false
  actor_rollout_ref.model.gradient_checkpointing_retain_attention="$RETAIN_ATTN"
  actor_rollout_ref.model.use_liger=true
  "${ACTIVATION_OFFLOAD_ARGS[@]}"
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size="$SP"
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$FSDP_SIZE"
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$TOK_PER_GPU"
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$TOK_PER_GPU"
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
  actor_rollout_ref.actor.fsdp_config.optimizer_offload_step=False
  "+transfer_queue.backend.SimpleStorage.required_node_resource=$TQ_NODE_RESOURCE"
)

MODEL_SERVER_ARGS=(
  --reasoning-parser qwen3
  --enable-prefix-caching
  --prefix-cache-retention-interval None
  --no-enable-extensible-kv-cache
  --no-mm-device-do-normalize
  --no-numa-bind
  "${WEIGHT_SERVER_ARGS[@]}"
)
