#!/usr/bin/env bash
# Boot the Thor's `worker` lane: NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4
# with its built-in MTP head (K=3) — the Nemotron Super VL worker reinstated
# after the Qwen4-35B-A3B/DFlash2 period, this time WITH speculative decoding.
# Measured in docs/evidence/2026-12-28-accept-nemotron-worker-thor.txt (T1-T4).
#
# Run on the Thor, ONLY once embed + rerank report healthy (one vLLM boot at a
# time: two concurrent boots hung this board 2026-11-29). The container runs
# with restart=no on purpose: an auto-start would race the embed/rerank boots.
#
# NEVER restart it in place (docker restart / stop -t N): vLLM's abort-mode
# shutdown force-kills the engine core mid-teardown and strands ~92 GiB of
# driver memory, unreclaimable without a reboot (measured 2026-12-28, T3a).
# The `docker rm -f` below is the leak-free path ONLY against an EXITED or
# absent container. Stop it, reboot, then run this script.
#
# The recipe this boots is committed beside this script:
#   nemotron-NVFP4_MTP.config.yaml  (mjolnir config.yaml, verbatim; the live
#                                    box copy md5 c3d99d0c2882290629975347454d7cb3)
# The engine env below is embedded (inherited from the container snapshot
# inspect; engine switches + paths only, no secrets). The model revision is
# pinned in the config (59b8721646c38111a242da18218859fb2b454322) — never hub
# HEAD. Depends on the mjolnir worktree ~/git/mjolnir-qwen4 (configs mount;
# the image narandill/mjolnir-vllm:v0.35.0rc0.dev was built there from the
# vLLM nightly 647a76866b4559a74e27d1c6b55fbffe85c07ce4).
set -euo pipefail
docker rm -f mjolnir-vllm 2>/dev/null || true
docker run -d --name mjolnir-vllm \
  --network lobes_default \
  --volume /home/thor/.local/share/mjolnir/models:/data/models --volume /home/thor/.local/share/mjolnir/cache:/data/cache --volume /home/thor/.local/share/mjolnir/kernels-cache:/data/kernels-cache --volume /home/thor/.local/share/mjolnir/flashinfer-cache:/data/flashinfer-cache --volume /home/thor/.local/share/mjolnir/triton-cache:/data/triton-cache --volume /dev/shm:/dev/shm --volume /etc/localtime:/etc/localtime:ro --volume /home/thor/.local/share/mjolnir/tiktoken:/data/tiktoken --volume /home/thor/git/mjolnir-qwen4/configs:/configs:ro --volume /etc/machine-id:/etc/machine-id:ro --volume /home/thor/.local/share/mjolnir/models/huggingface:/data/models/huggingface \
  -p 6011:8000 \
  --gpus all \
  --shm-size 67108864 \
  --runtime nvidia \
  --privileged \
  --ulimit memlock=-1:-1 \
  --ulimit nofile=65536:65536 \
  --ulimit stack=67108864:67108864 \
  --workdir /opt/vllm-patches \
  --user 0:0 \
  --env VLLM_CACHE_ROOT=/data/cache \
  --env NVIDIA_VISIBLE_DEVICES=all \
  --env MJOLNIR_ADAPTIVE_VERIFY=1 \
  --env DO_NOT_TRACK=1 \
  --env VLLM_USAGE_SOURCE=production \
  --env TORCH_CUDA_ARCH_LIST=11.0a \
  --env TORCH_MATMUL_PRECISION=high \
  --env VLLM_MOE_SKIP_PADDING=1 \
  --env MJOLNIR_MXFP8_TACTIC=256:8 \
  --env NVCC_THREADS=2 \
  --env VLLM_TRITON_USE_TD=1 \
  --env NCCL_P2P_DISABLE=1 \
  --env HF_HUB_OFFLINE=1 \
  --env QWEN4EXP_LM_HEAD_SCREENED=1 \
  --env NVIDIA_DISABLE_REQUIRE=1 \
  --env VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  --env MJOLNIR_DFLASH2_CANDIDATE_HEAD=fp8 \
  --env QWEN4EXP_SKINNY_GEMM=hc_down,hc_up \
  --env VLLM_HTTP_TIMEOUT_KEEP_ALIVE=600 \
  --env VLLM_LOGGING_LEVEL=INFO \
  --env SAFETENSORS_FAST_GPU=1 \
  --env ENABLE_TRIATTENTION=0 \
  --env VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel \
  --env VLLM_THOR_DRAFT_CG_MIN_BATCH=1 \
  --env QWEN4EXP_SIDE_FP8=1 \
  --env FLASHINFER_JIT_DIR=/data/flashinfer-cache \
  --env TIKTOKEN_ENCODINGS_BASE=/data/tiktoken \
  --env MJOLNIR_SKIP_TARGET_DRAFT_METADATA=1 \
  --env FLASHINFER_NVCC_THREADS=2 \
  --env TRITON_CACHE_DIR=/data/triton-cache \
  --env QWEN4EXP_SIDE_FP8_SKIP=self_attn.indexer.index_qk_proj \
  --env HF_HUB_CACHE=/data/models/huggingface \
  --env VLLM_ASSETS_CACHE=/data/assets \
  --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  --env NVIDIA_FORWARD_COMPAT=1 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env QWEN4EXP_HC_FP8=1 \
  --env FLASHINFER_DISABLE_VERSION_CHECK=1 \
  --env FLASHINFER_WORKSPACE_BASE=/data/flashinfer-cache \
  --env TORCHINDUCTOR_CACHE_DIR=/data/cache/inductor \
  --env CUDA_VISIBLE_DEVICES=0 \
  --env PYTHONUNBUFFERED=1 \
  --env QWEN4EXP_DFLASH2=1 \
  --env TORCH_COMPILE_CACHE_DIR=/data/cache/torch_compile_cache \
  --env FLASHINFER_CUDA_ARCH_LIST=11.0a \
  --env CUTE_DSL_ARCH=sm_110a \
  --env VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  --env MAX_JOBS=4 \
  --env VLLM_TUNED_CONFIG_FOLDER=/data/kernels-cache \
  --env TIKTOKEN_RS_CACHE_DIR=/data/tiktoken \
  --env CUDA_TOOLKIT_PATH=/usr/local/cuda-13 \
  --env TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
  --env VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  --env VLLM_NO_USAGE_STATS=1 \
  --env XDG_CACHE_HOME=/data/cache/xdg \
  --env CUDA_MANAGED_FORCE_DEVICE_ALLOC=1 \
  --env PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --env NVARCH=sbsa \
  --env 'NVIDIA_REQUIRE_CUDA=cuda>=13.2 brand=unknown,driver>=535,driver<536 brand=grid,driver>=535,driver<536 brand=tesla,driver>=535,driver<536 brand=nvidia,driver>=535,driver<536 brand=quadro,driver>=535,driver<536 brand=quadrortx,driver>=535,driver<536 brand=nvidiartx,driver>=535,driver<536 brand=vapps,driver>=535,driver<536 brand=vpc,driver>=535,driver<536 brand=vcs,driver>=535,driver<536 brand=vws,driver>=535,driver<536 brand=cloudgaming,driver>=535,driver<536 brand=unknown,driver>=570,driver<571 brand=grid,driver>=570,driver<571 brand=tesla,driver>=570,driver<571 brand=nvidia,driver>=570,driver<571 brand=quadro,driver>=570,driver<571 brand=quadrortx,driver>=570,driver<571 brand=nvidiartx,driver>=570,driver<571 brand=vapps,driver>=570,driver<571 brand=vpc,driver>=570,driver<571 brand=vcs,driver>=570,driver<571 brand=vws,driver>=570,driver<571 brand=cloudgaming,driver>=570,driver<571 brand=unknown,driver>=580,driver<581 brand=grid,driver>=580,driver<581 brand=tesla,driver>=580,driver<581 brand=nvidia,driver>=580,driver<581 brand=quadro,driver>=580,driver<581 brand=quadrortx,driver>=580,driver<581 brand=nvidiartx,driver>=580,driver<581 brand=vapps,driver>=580,driver<581 brand=vpc,driver>=580,driver<581 brand=vcs,driver>=580,driver<581 brand=vws,driver>=580,driver<581 brand=cloudgaming,driver>=580,driver<581 brand=unknown,driver>=590,driver<591 brand=grid,driver>=590,driver<591 brand=tesla,driver>=590,driver<591 brand=nvidia,driver>=590,driver<591 brand=quadro,driver>=590,driver<591 brand=quadrortx,driver>=590,driver<591 brand=nvidiartx,driver>=590,driver<591 brand=vapps,driver>=590,driver<591 brand=vpc,driver>=590,driver<591 brand=vcs,driver>=590,driver<591 brand=vws,driver>=590,driver<591 brand=cloudgaming,driver>=590,driver<591' \
  --env NV_CUDA_CUDART_VERSION=13.2.75-1 \
  --env CUDA_VERSION=13.2.1 \
  --env LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
  --env DEBIAN_FRONTEND=noninteractive \
  --env CUDA_HOME=/usr/local/cuda \
  --env CRIU_CUDA_PLUGIN_DIR=/usr/local/lib/criu \
  --env UV_HTTP_TIMEOUT=500 \
  --env UV_INDEX_STRATEGY=unsafe-best-match \
  --env UV_LINK_MODE=copy \
  --env UV_PYTHON_INSTALL_DIR=/opt/uv/python \
  --env UV_CACHE_DIR=/opt/uv/cache \
  --env UV_COMPILE_BYTECODE=1 \
  --env UV_OVERRIDE=/etc/uv-overrides.txt \
  --env VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
  --env VLLM_CUDA_COMPATIBILITY_PATH=/usr/local/cuda/compat \
  --env VLLM_BUILD_COMMIT=647a76866b4559a74e27d1c6b55fbffe85c07ce4 \
  --env VLLM_BUILD_PIPELINE=019d130e-464e-4ff7-b84b-492992c0c06b \
  --env VLLM_BUILD_URL=https://buildkite.com/vllm/release-v2/builds/11433 \
  --env VLLM_IMAGE_TAG=vllm/vllm-openai:nightly-647a76866b4559a74e27d1c6b55fbffe85c07ce4 \
  --entrypoint bash \
  narandill/mjolnir-vllm:v0.35.0rc0.dev \
  -lc \
  'vllm serve --config /configs/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B/NVFP4/config.yaml --host 0.0.0.0 --cpu-offload-gb 0 --pipeline-parallel-size 1 --disable-fastapi-docs --enable-force-include-usage --enable-prompt-tokens-details --download-dir /data/models/huggingface'
