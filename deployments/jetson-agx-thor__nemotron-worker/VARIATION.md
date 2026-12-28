# `jetson-agx-thor__nemotron-worker` — Thor serving `worker` on Nemotron 3.5 Super VL NVFP4 + MTP

## What this variation is

A **Jetson AGX Thor** (sm_110, 122.8 GiB unified), card profile `thor`, that
serves the mesh's **`worker`** role: `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`
at revision `59b8721646c38111a242da18218859fb2b454322` (pinned — never hub HEAD),
with its **built-in MTP head as a speculative decoder** (`method: mtp`,
`num_speculative_tokens: 3` — the checkpoint's own `mtp.layers.0`, no separate
drafter), a 262,144-token window, single-sequence (`max-num-seqs: 1`), and
**vision + video ON** (it is a VL model: C-RADIO ViT, video-pruning-rate 0.5,
`fps=2`/`num_frames=256` media-io). It was captured from the live box on
2026-12-28. It replaces the `qwen4-worker` variation (Qwen4-35B-A3B + DFlash2
K=7) — the Nemotron Super VL worker, retired in favour of Qwen4 on 2026-12-14,
is reinstated, this time with speculative decoding.

There are two halves.

**The worker** is not a compose service. It is the container `mjolnir-vllm`,
booted by **`nemotron-worker-run.sh`** on the image
`narandill/mjolnir-vllm:v0.35.0rc0.dev` (built on the Thor from the vLLM
nightly `647a76866b4559a74e27d1c6b55fbffe85c07ce4`; vLLM reports
`0.34.0rc1.dev1133`). The recipe is committed verbatim beside the script:

- `nemotron-NVFP4_MTP.config.yaml` — mjolnir's `config.yaml` (the live-box copy
  is md5 `c3d99d0c2882290629975347454d7cb3`; the committed copy is byte-identical
  apart from nothing — it is the file verbatim).

There is **no separate recipe-env**: unlike the qwen4 lane, every engine switch
is embedded in the runner as `docker run --env` flags (inherited from the
container snapshot inspect; engine switches and paths only, no secrets). The
committed runner is the deployed runner plus a documentation header — the
`docker run` body is byte-identical.

| Setting | Value |
|---|---|
| `gpu-memory-utilization` | `0.75` (the card's own value; Spark's 0.65 was desktop headroom) |
| `max-model-len` / `max-num-seqs` | `262144` / `1` (single-sequence agent lane) |
| KV | `kv-cache-dtype: fp8` (the checkpoint's own design), pinned at 7 GiB (`kv-cache-memory-bytes: 7516192768`) |
| attention / mamba | `flashinfer` pinned (fp8-native on sm_110); `mamba-backend: flashinfer` + the card's cache flags |
| ViT | `mm-encoder-attn-backend: TORCH_SDPA` (the sm_110 PTX-crash workaround, vLLM issue #38411) |
| parsers | `qwen3_coder` tool call, `nemotron_v3` reasoning |
| speculation | built-in MTP head, K=3 (`speculative-config: {method: mtp, num_speculative_tokens: 3}`) |
| restart policy | `no`: it does not come back after a reboot |

The lane joins `lobes_default` as `mjolnir-vllm:8000`. `.env` points the
gateway at it with `WORKER_BASE_URL=http://mjolnir-vllm:8000` and declares the
Nemotron truth: `WORKER_MODEL`, `WORKER_SERVED_NAME=nemotron-3.5-super-vl`,
`WORKER_QUANTIZATION=modelopt`, `WORKER_GPU_MEM_UTIL=0.75`,
`WORKER_MAX_MODEL_LEN=262144`, `WORKER_MAX_NUM_SEQS=1`,
`WORKER_KV_CACHE_DTYPE=fp8`, the MTP `WORKER_SPECULATIVE_CONFIG`, and the
`qwen3_coder`/`nemotron_v3` parsers. (The declaration was corrected on
2026-12-28; before that the box's `.env` still described the retired Qwen4
worker — see Notes.) The lock's `WORKER_GPU_MEM_UTIL=0.75` describes this
standalone lane; the packaged `vllm-worker` compose service is not run here.

**The lobes deployment** is the gateway plus `embedder`, `reranker`, the
`stt-he` lane and the `realtime` + `bluetts` Hebrew-voice stack (added
2026-12-21, CPU-only). The chain is `docker-compose.yml`,
`docker-compose.shape.yml`, `docker-compose.override.yml`,
`docker-compose.stt-he.yml`, `docker-compose.embed.yml` and
`docker-compose.decider.yml`. `vllm-primary` and `vllm-multimodal` are defined
but stopped, with their restart policy set to `no`.

To adopt: run `lobes init --from-lock` with this directory, set `.env`'s
secrets and `WORKER_BASE_URL`, run `lobes up gateway --apply`, and wait for
embed and rerank to report healthy. Then check out the mjolnir worktree
(`~/git/mjolnir-qwen4`), confirm the `narandill/mjolnir-vllm:v0.35.0rc0.dev`
image is present, download the checkpoint at the pinned revision into the
mjolnir HF cache, and run `./nemotron-worker-run.sh`. **One vLLM boot at a
time** (see Notes).

## Measured result

Measured live on 2026-12-28:
`docs/evidence/2026-12-28-accept-nemotron-worker-thor.txt`. It covers the
four-wave migration acceptance — base boot oracle (T1), the no-spec acceptance
battery incl. vision 2/2 (T2), the MTP boot with the head loaded and the
T3a mechanics finding (T3), and the Gate 2 scripted battery on the MTP lane
(T4: vision 2/2, video 2/2 through the EVS/fps=2 path with the PR #76984 risk
stood down, spec-on speed anchors text 39.9 / image 36.9 / video 34.7 tok/s,
reviews 4/4 with spec active, spec proven active open-to-close). **Not
covered:** the MTP speedup delta (no spec-off tok/s baseline exists for this
model/lane — the tok/s figures are spec-on anchors, not a claimed improvement);
per-request acceptance metrics (`per_request_spec_decode_metrics='none'`);
long-run soak; the embed/rerank recovery (a prod-stack finding, reported not
executed).

## Notes

- **Supersedes `jetson-agx-thor__qwen4-worker`**, which stays in the catalog as
  the historical capture of the Qwen4/DFlash2 period. The contract mismatch it
  recorded (`worker` advertises `image_understanding`/`video_understanding` but
  the recipe was `language-model-only: true`) is **resolved** here: this is a
  VL model and vision/video are measured working (T2/T4).
- **Never restart `mjolnir-vllm` in place.** On this board, stopping a large
  lane strands driver memory: vLLM's abort-mode shutdown force-kills the engine
  core mid-teardown and leaks ~92 GiB, unreclaimable without a reboot (measured
  2026-12-28, T3a — `docker restart`/`stop -t 60` does NOT prevent it). The
  runner's `docker rm -f` is the leak-free path only against an EXITED or absent
  container. Stop it, reboot, then run the script.
- **Boot one vLLM at a time.** Two concurrent boots hung this board on
  2026-11-29. `vllm-primary` and `vllm-multimodal` are stopped and `restart=no`
  for exactly this reason.
- The lane serves from an **unmerged** mjolnir worktree
  (`~/git/mjolnir-qwen4`). Re-capture this variation once the work is merged
  and the image is retagged.
- `MODEL_GEAR_VERSION` on the box is `0.100.0`, and so is its lobes CLI. There
  is still no capture verb: the lock was written with
  `lobes.runtime._lock.capture_lock` / `write_lock` over the live `.env`, read
  only for the allowlist and never committed.
- The box's `.env` `WORKER_*` keys were corrected to the Nemotron truth on
  2026-12-28 (backup `~/.lobes/.env.bak-20261228-pre-nemotron-worker`); before
  that they still described the retired Qwen4 worker, so any lock captured
  earlier would record the wrong model. This variation captures the corrected
  declaration.
- The `docker-compose.override.yml` captured here **includes the realtime
  Hebrew-voice stack** (`realtime` + `bluetts`, 2026-12-21) — drift since the
  qwen4-worker capture, which predates it. `Dockerfile.realtime` is carried
  because `Dockerfile.realtime.local` builds `FROM lobes-realtime:local`.
- **Prod-stack finding at capture time (not part of this variation):**
  `model-gear-vllm-embed`/`rerank` were crash-looping on an expired HF OAuth
  token (see the transcript). The Nemotron lane is unaffected
  (`HF_HUB_OFFLINE=1`, pinned local snapshot), but an adopter should refresh
  the token before expecting embed/rerank healthy.