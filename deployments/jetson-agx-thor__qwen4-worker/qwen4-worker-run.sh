#!/usr/bin/env bash
# Boot the Thor's `worker` lane: Qwen/Qwen4-35B-A3B (RadixArk NVFP4 + DFlash2 K=7)
# from mjolnir PR #92, as measured in
# docs/evidence/2026-12-14-accept-qwen4-worker-thor.txt (boot #2).
#
# Run on the Thor, after a reboot, ONLY once embed + rerank report healthy
# (one vLLM boot at a time: two concurrent boots hung this board 2026-11-29).
# The container runs with restart=no on purpose: an auto-start would race the
# embed/rerank boots.
#
# Never restart it in place: stopping a large lane on this board strands driver
# memory (~78-97 GiB). Stop it, reboot, then run this script.
#
# The recipe this boots is committed beside this script:
#   qwen4-NVFP4_SFP8_DFLASH2_FG.config.yaml  (mjolnir config.yaml, verbatim)
#   qwen4-NVFP4_SFP8_DFLASH2_FG.recipe-env   (mjolnir config .env, verbatim)
# from the mjolnir PR #92 worktree (~/git/mjolnir-qwen4 @ 7a433c0).
set -euo pipefail

: "${MJOLNIR_CONFIGS_DIR:=$HOME/git/mjolnir-qwen4/configs}"
# Without MJOLNIR_HF_CACHE, the recipe's HF_HUB_OFFLINE=1 makes vLLM's
# get_model_path() fail with LocalEntryNotFoundError: mjolnir only exports
# HF_HUB_CACHE when this is set, and `mjolnir serve up --dry-run` cannot catch it.
: "${MJOLNIR_HF_CACHE:=$HOME/.local/share/mjolnir/models/huggingface}"
export MJOLNIR_CONFIGS_DIR MJOLNIR_HF_CACHE

# mjolnir lives in ~/.local/bin, which is not on PATH for non-interactive ssh.
MJOLNIR="${MJOLNIR:-$HOME/.local/bin/mjolnir}"

"$MJOLNIR" serve up --model Qwen/Qwen4-35B-A3B \
  --config NVFP4_SFP8_DFLASH2_FG --port 6011

# The gateway reaches the lane as WORKER_BASE_URL=http://mjolnir-vllm:8000.
docker network connect lobes_default mjolnir-vllm
