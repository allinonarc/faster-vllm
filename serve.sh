#!/usr/bin/env bash
# ============================================================================
# vLLM-XPU launch script (runs INSIDE the intel/llm-scaler-vllm container).
# Builds the `vllm serve` command from environment variables set by compose.
# ============================================================================
set -euo pipefail

# vLLM rejects an EMPTY VLLM_ATTENTION_BACKEND (compose passes "" by default);
# unset it so vLLM auto-selects. Set it to a real backend (e.g. TORCH_SDPA) to override.
[ -n "${VLLM_ATTENTION_BACKEND:-}" ] || unset VLLM_ATTENTION_BACKEND

MODEL=/model
PORT="${PORT:-8100}"
TP="${TENSOR_PARALLEL_SIZE:-4}"
DTYPE="${DTYPE:-bfloat16}"
MAXLEN="${MAX_MODEL_LEN:-32768}"
GPU_UTIL="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_SEQS="${MAX_NUM_SEQS:-64}"
SERVED="${SERVED_MODEL_NAME:-qwen3.6-35b-a3b}"
RPARSER="${REASONING_PARSER:-qwen3}"
ENABLE_GRAPH="${ENABLE_GRAPH:-1}"
# Vision ENABLED: Qwen3.6 is a VL model and its image encoder works on this
# custom image (newer transformers fixed the Qwen2VL processor crash the stock
# 0.14 image hit). "image":4 = up to 4 images per prompt (the UI keeps images in
# history, so a multi-image chat needs >1); video stays 0 (untested on XPU).
# Set MM_LIMIT_JSON='{"image":0,"video":0}' to force text-only.
MM_LIMIT_JSON="${MM_LIMIT_JSON:-}"
[ -n "${MM_LIMIT_JSON}" ] || MM_LIMIT_JSON='{"image":4,"video":0}'

echo "=================================================================="
echo " vLLM-XPU serve"
echo "   model            : ${MODEL}  (served as ${SERVED})"
echo "   tensor-parallel  : ${TP}"
echo "   dtype            : ${DTYPE}"
echo "   max-model-len    : ${MAXLEN}"
echo "   gpu-mem-util     : ${GPU_UTIL}"
echo "   visible XPUs     : $(python3 -c 'import torch;print(torch.xpu.device_count())' 2>/dev/null)"
echo "   xpu-graph        : ${VLLM_XPU_ENABLE_XPU_GRAPH:-0}  custom-AR: ${VLLM_XPU_CUSTOM_AR:-0}"
echo "   cudagraph capture: ${ENABLE_GRAPH}"
echo "=================================================================="

ARGS=(
  "${MODEL}"
  --served-model-name "${SERVED}"
  --tensor-parallel-size "${TP}"
  --dtype "${DTYPE}"
  --max-model-len "${MAXLEN}"
  --gpu-memory-utilization "${GPU_UTIL}"
  --max-num-seqs "${MAX_SEQS}"
  --reasoning-parser "${RPARSER}"
  --limit-mm-per-prompt "${MM_LIMIT_JSON}"
  --host 0.0.0.0
  --port "${PORT}"
)

# Optional free-form extra CLI args (space-separated), e.g. "--enforce-eager".
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  ARGS+=( ${EXTRA_ARGS} )
fi

# CUDA-graph / torch.compile capture config — taken from the proven Reddit run
# for this exact hybrid-attention MoE. FULL_DECODE_ONLY captures the decode
# path (where single-request tok/s is won) while leaving prefill dynamic.
if [[ "${ENABLE_GRAPH}" == "1" ]]; then
  # PIECEWISE keeps the SYCL-Graph-incompatible kernels (FlashAttention, mamba,
  # gated-delta-net -- they use work_group_scratch_memory) EAGER via splitting_ops
  # and captures only the compatible pieces (MoE/MLP/norm). FULL/FULL_DECODE_ONLY
  # fail on XPU with "sycl_ext_oneapi_work_group_scratch_memory ... not available
  # for use with the SYCL Graph extension".
  CG_MODE="${CUDAGRAPH_MODE:-PIECEWISE}"
  CG_SIZES="${CG_SIZES:-1,2,4,8,16,32,48,100}"
  CG_COPY="${CG_COPY:-false}"
  # Inductor knobs. combo_kernels (horizontal fusion) can produce a fused gather
  # that reads a stride-padded index tensor mis-aligned under cudagraph capture;
  # set CG_COMBO=false to keep kernels separate.
  CG_COMBO="${CG_COMBO:-true}"
  IND_CFG='"inductor_compile_config":{"combo_kernels":'"${CG_COMBO}"',"benchmark_combo_kernel":'"${CG_COMBO}"'},'
  COMPILE_CFG='{'"${IND_CFG}"'"cudagraph_copy_inputs":'"${CG_COPY}"',"cudagraph_mode":"'"${CG_MODE}"'","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_mla_attention_with_output","vllm::mamba_mixer2","vllm::mamba_mixer","vllm::short_conv","vllm::linear_attention","vllm::plamo2_mamba_mixer","vllm::qwen_gdn_attention_core","vllm::gdn_attention_core_xpu","vllm::olmo_hybrid_gdn_full_forward","vllm::kda_attention","vllm::sparse_attn_indexer","vllm::rocm_aiter_sparse_attn_indexer","vllm::deepseek_v4_attention","vllm::unified_kv_cache_update","vllm::unified_mla_kv_cache_update","vllm::all_reduce","vllm::reduce_scatter","vllm::all_gather"],"cudagraph_capture_sizes":['"${CG_SIZES}"']}'
  ARGS+=( --compilation-config "${COMPILE_CFG}" )
fi

set -x
# Use the module entrypoint, not the `vllm` console script: the editable
# vLLM-main install in the custom graph image ships a broken `vllm` wrapper
# (exits 127). The module form is identical and works on both images.
exec python3 -m vllm.entrypoints.cli.main serve "${ARGS[@]}"
