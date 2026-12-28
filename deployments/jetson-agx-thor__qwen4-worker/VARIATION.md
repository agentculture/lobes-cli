# `jetson-agx-thor__qwen4-worker` — Thor serving `worker` on Qwen4-35B-A3B

> **Superseded (2026-12-28).** The Thor's `worker` lane was reinstated to
> Nemotron 3.5 Super VL NVFP4 + MTP K=3 — see
> `deployments/jetson-agx-thor__nemotron-worker/`. This variation stays in the
> catalog as the historical capture of the Qwen4-35B-A3B / DFlash2 K=7 period
> (2026-12-14 → 2026-12-28); it is kept, not deleted (cite-don't-delete). Its
> open contract mismatch (text-only lane vs an image/video `worker` advert) is
> resolved by the Nemotron recipe, which is a VL model.

## What this variation is

A **Jetson AGX Thor** (sm_110, 122.8 GiB unified), card profile `thor`, that
serves the mesh's **`worker`** role: `Qwen/Qwen4-35B-A3B`, using the
`RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint at revision `7d83fac3c8f0` and the
`RadixArk/Qwen4-35B-A3B-Dflash2` drafter at `cb9d9b218715` (K=7), with a
262,144-token window and up to 4 concurrent sequences. It was captured from
the live box on 2026-12-16. It replaces the Nemotron 3.5 Super VL worker and
the short Inkling-2-Mini period that followed it.

There are two halves.

**The worker** is not a compose service. It is the container `mjolnir-vllm`,
booted by **`qwen4-worker-run.sh`** through `mjolnir serve up` from mjolnir
PR #92 (the worktree `~/git/mjolnir-qwen4` at `7a433c0`) on the image
`narandill/mjolnir-vllm:v0.35.0rc0.dev`, which was built on the Thor from
that PR. vLLM reports `0.34.0rc1.dev1133+g647a76866`. The recipe is committed
verbatim beside the script:

- `qwen4-NVFP4_SFP8_DFLASH2_FG.config.yaml`, mjolnir's `config.yaml`
- `qwen4-NVFP4_SFP8_DFLASH2_FG.recipe-env`, mjolnir's config `.env` (engine
  switches only, no secrets; renamed so that the repo's `*.env` ignore rule
  does not drop it)

| Setting | Value |
|---|---|
| `gpu-memory-utilization` | `0.80` |
| `max-model-len` / `max-num-seqs` | `262144` / `4` |
| `kv-cache-dtype` | `fp8_e4m3` (the drafter's KV stays bf16) |
| `language-model-only` | `true`: the lane is **text-only** |
| parsers | `qwen4` tool call and reasoning |
| restart policy | `no`: it does not come back after a reboot |

The lane joins `lobes_default` as `mjolnir-vllm:8000`. `.env` points the
gateway at it with `WORKER_BASE_URL=http://mjolnir-vllm:8000` and declares
`WORKER_SERVED_NAME=Qwen/Qwen4-35B-A3B`, `WORKER_MAX_MODEL_LEN=262144`,
`WORKER_MAX_NUM_SEQS=4` and the `qwen4` parsers. The lock's
`WORKER_GPU_MEM_UTIL=0.45` belongs to the packaged `vllm-worker` lane, which
this box does not run.

**The lobes deployment** is the gateway plus `embedder`, `reranker` and the
`stt-he` lane. The chain is `docker-compose.yml`, `docker-compose.shape.yml`,
`docker-compose.override.yml`, `docker-compose.stt-he.yml`,
`docker-compose.embed.yml` and `docker-compose.decider.yml`.
`vllm-primary` and `vllm-multimodal` are defined but stopped, with their
restart policy set to `no` (see Notes).

To adopt: run `lobes init --from-lock` with this directory, set `.env`'s
secrets and `WORKER_BASE_URL`, run `lobes up gateway --apply`, and wait for
embed and rerank to report healthy. Then check out mjolnir PR #92, build its
`docker/vllm-thor` image, download both RadixArk checkpoints into the
mjolnir HF cache, and run `./qwen4-worker-run.sh`.

## Measured result

Measured live on 2026-12-14:
`docs/evidence/2026-12-14-accept-qwen4-worker-thor.txt`. It covers boot #2
(model 41.33 GiB, KV 43.64 GiB = 2,504,607 tokens = 9.55x at 262,144, engine
init 196 s), the direct smoke (known answer, `qwen4` tool call, streamed
reasoning), and the role wired through the Thor's gateway and reached across
the mesh from core. **Not covered:** the gated `mjolnir bench perf` sweep was
never run, so every throughput figure is still upstream's PR #92 claim
(74.9 tok/s c1 empty, 83.7 at 32K, 197.7 c4 aggregate).

## Notes

- **Contract mismatch, open.** The `worker` role advertises
  `image_understanding` and `video_understanding`, but this recipe sets
  `language-model-only: true`. Send image or video work elsewhere until that
  is resolved.
- **Never restart `mjolnir-vllm` in place.** On this board, stopping a large
  lane strands driver memory: about 78 GiB on 2026-12-14 (Inkling) and 97 GiB
  on 2026-11-21. Stop it, reboot, then run the script. The board's
  `gpu-mem-guard` logs `unaccounted_kb` on every container death.
- **Boot one vLLM at a time.** `vllm-primary` and `vllm-multimodal` had
  restart-looped about 1,460 times, each attempt held by the lobes memory
  gate. Freeing memory would have let one boot beside the worker, the
  collision that hung this board on 2026-11-29. Both were stopped and set to
  `restart=no`.
- The lane serves from an **unmerged** mjolnir PR. Re-capture this variation
  once PR #92 merges and the image is retagged.
- `MODEL_GEAR_VERSION` on the box is `0.100.0`, and so is its lobes CLI. There
  is still no capture verb: the lock was written with
  `lobes.runtime._lock.capture_lock` / `write_lock` over the live `.env`, read
  only for the allowlist and never committed.
