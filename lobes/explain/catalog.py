"""Markdown catalog for ``lobes explain <path>``.

Each entry is verbatim markdown. Keys are topic-path tuples. The empty tuple,
``("lobes",)`` / ``("lobes-cli",)``, and the deprecated ``("model",)`` /
``("model-gear",)`` aliases all resolve to the root entry.

Keep bodies self-contained — an agent reading a single entry should get enough
context without chaining reads.
"""

from __future__ import annotations

_ROOT = """\
# lobes

lobes is the tooling that **runs, assesses, and switches** the local,
OpenAI-compatible vLLM model the Culture mesh consumes. The binary is `lobes`
(with `model` kept as a deprecated alias).

The served model is what the **lobes** agent connects to over the acp
`vllm-local` provider — the same lobes runs the engine and consumes it (the
tool and the deployed agent share one identity).

## Verbs

- `lobes init [TARGET]` — scaffold a deployment dir (default `~/.lobes`).
  Dry-run by default; `--apply` writes, `--force` overwrites.
- `lobes serve` (alias `start`) / `lobes stop` — start / stop the vLLM server.
  Dry-run by default; `--apply` to commit.
- `lobes switch <model>` — switch the served model. Dry-run by default;
  `--apply` recreates the container and waits for `/health`.
- `lobes fleet up|down|status` — drive the gateway fleet (one OpenAI front over
  the generate primary plus co-resident embedding + reranker gears, routed by task
  family; a generate fallback is opt-in). Scaffold it with `lobes init --fleet`.
  `up`/`down` are dry-run by default; `--apply` to commit.
- `lobes tunnel` — expose the local API at a public hostname via a Cloudflare
  Tunnel (`--stop` to tear down). Dry-run by default; `--apply` to commit.
- `lobes status` — read-only: the configured served model (from `.env`), container
  state, `/health`. (For the full set you can switch to, use `lobes overview --list`;
  for what's actually loaded now, the live `/v1/models`.)
- `lobes assess` — read-only correctness probes + reasoning-trace detection.
- `lobes benchmark` — read-only decode throughput + prefill latency.
- `lobes overview` — snapshot of the tool, the served model, and the supported
  catalog (the gears you can switch to). `--current` = configured served model;
  `--list` = catalog.
- `lobes whoami` — tool, machine, served model, container health.
- `lobes doctor` — diagnose docker / compose / `.env` / health.

## Mutation safety

Write verbs (`switch`, `serve`, `stop`, `init`, `tunnel`, `fleet up`/`fleet down`)
are **dry-run by default** and require `--apply` to commit. The rest are read-only.

## Exit-code policy

- `0` success
- `1` user-input error (bad flag, bad path, missing arg)
- `2` environment / setup error (docker missing, `.env` unreadable, endpoint down)
- `3+` reserved

## See also

- `lobes explain switch`
- `lobes explain tuning` (purpose + machine profiles)
- `lobes explain fleet`
- `lobes explain gateway`
- `lobes explain roles` (the ten-role Colleague contract:
  cortex/senses/muse/embedder/reranker/stt/tts)
- `lobes explain lock` (the committed deployment lock + the variation catalog)
- `lobes explain rollout` (gradual mesh upgrade: plan / apply / status / rollback)
- `lobes explain tunnel` (expose the API from anywhere)
- `lobes explain assess`
- `lobes explain backend`
- `lobes explain models`
- `lobes explain embeddings` (POST /v1/embeddings — 1024-dim Qwen3 embedder)
- `lobes explain lanes` (specialist embed lanes such as gemma2-embed — not roles)
- `lobes explain decider` (POST /v1/systemone — schema-scored decisions)
- `lobes explain rerank` (POST /v1/rerank — Jina/Cohere reranking)
- `lobes explain score` (POST /v1/score — cross-encoder raw scoring)
- `lobes explain realtime` (the /v1/audio/* overlay — Parakeet STT + Chatterbox TTS)
- `lobes explain transcribe` / `lobes explain speak` (the STT / TTS endpoints)
- `lobes explain stt-lanes` (the `stt-he` / `stt-en` transcription lanes — not roles)
- `lobes explain api` (the full OpenAI-compatible endpoint surface)
"""

_SWITCH = """\
# lobes switch

`lobes switch <model>` changes which vLLM model is served. **Dry-run by
default** (prints the plan, changes nothing); `--apply` commits.

On `--apply` it resolves a serve config from three layers — the **machine**
profile (`--machine`, default auto-detected), the **workload** profile
(`--purpose`, default `balanced`), and the model's catalog entry (quantization,
tool parser) — and writes the `VLLM_*` vars to the deployment `.env` —

```text
VLLM_MODEL, VLLM_SERVED_NAME, VLLM_PORT, VLLM_PURPOSE, VLLM_MACHINE,
VLLM_MAX_MODEL_LEN, VLLM_GPU_MEM_UTIL, VLLM_ATTENTION_BACKEND,
VLLM_MAX_NUM_SEQS, VLLM_MAX_NUM_BATCHED_TOKENS
(+ VLLM_TOOL_CALL_PARSER / VLLM_QUANTIZATION for a known/overridden model)
```

— then recreates the container (`docker compose down && up -d`) and waits for
`/health` (the first run downloads weights, so this can take many minutes).

Flags: `--port`, `--purpose {balanced,prompt-heavy,decode-heavy}` (tunes batching
+ the benchmark shape), `--machine {auto,spark,thor,blackwell,generic}` (GPU mem /
context / attention defaults), `--max-model-len` / `--gpu-mem-util` (explicit
overrides of the machine profile), `--served-name`, `--tool-call-parser` (e.g.
`hermes` for Qwen3 dense, `qwen3_coder` for Qwen3-Coder/3.6), `--quantization`,
`--compose-dir`, `--apply`, `--json`. Switching to a model with catalog serve-extras
prints a reminder for the compose-only flags that can't be defaulted in the shared
template: the Qwen3.6-35B-A3B MoE wants `--moe-backend=marlin` (its MTP
speculative-config is *not* carried — it fails to load on that checkpoint), and the
`sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP` candidate carries an MTP
`--speculative-config` (plus `--trust-remote-code` / `--language-model-only`).
Only one ~30B-class model fits on a single GB10 at a time, so the switch frees
the prior model before starting the new one.

If the deployment carries a committed `deployment.lock.toml`, `switch` warns
that this write makes the lock stale — a normal, documented verb is just as
capable of leaving a committed lock describing a box that no longer exists as
a hand edit is. `lobes doctor`'s `lock_drift` names what now differs; see
`lobes explain lock`.
"""

_SERVE = """\
# lobes serve / lobes stop

`lobes serve` (alias `start`) runs `docker compose up -d` in the deployment dir
and waits for `/health`. `lobes stop` runs `docker compose down`. Both are
**dry-run by default**; pass `--apply` to commit. `--compose-dir` overrides the
deployment dir (default `$LOBES_DIR` or `~/.lobes`).
"""

_STATUS = """\
# lobes status

Read-only snapshot of the current deployment: the configured `VLLM_MODEL` /
`VLLM_SERVED_NAME` / `VLLM_PORT` (from `.env`), the `model-gear-vllm` container's
lifecycle + health state, and whether `/health` is responding. Supports
`--json`. This reports the *configured* served model (from `.env`) + health — not
a live `/v1/models` query, so for what's actually loaded now query `/v1/models`,
and for the full set you can switch to use `lobes overview --list`.
"""

_ASSESS = """\
# lobes assess

Read-only **correctness** probes against the served model, emitted as a markdown
block ready to paste into a per-model doc under `docs/`:

- `17 * 23 = 391`
- a train leaving 14:45 arriving 17:10 takes `145` minutes

It also detects which field carried the reasoning trace (`reasoning` on the
nv26.04 vLLM build, `reasoning_content` on older builds) and reports its length,
plus host-side facts (image tag, GPU memory). Throughput lives in
`lobes benchmark`. Supports `--json`.

`--tools` adds an OpenAI tool-calling probe: a `tool_choice:"auto"` request must
return a `tool_calls` array naming a `finish` function (degrades gracefully to a
FAIL row if the server lacks `--enable-auto-tool-choice`).
"""

_BENCHMARK = """\
# lobes benchmark

Read-only **throughput** measurement, emitted as a markdown block for a per-model
doc. The workload shape is the active **purpose** — it defaults to the configured
`VLLM_PURPOSE` (so the numbers track the serve config) and is overridable with
`--purpose {balanced,prompt-heavy,decode-heavy}` or explicit `--input-len` /
`--output-len`. Measures decode throughput (the output length forced over
`--runs` repetitions, batch=1 greedy) and prefill latency (a prompt sized to the
input length). Reports host-side facts (image tag, GPU memory) too. Correctness
lives in `lobes assess`. Supports `--json`.
"""

_INIT = """\
# lobes init

`lobes init [TARGET]` scaffolds a deployment directory by copying the packaged
`docker-compose.yml` and `env.example`→`.env`. `TARGET` defaults to
`~/.lobes`; pass a path, or `.` for the current folder. **Dry-run by
default** (lists what it would write); `--apply` writes, `--force` overwrites
existing files. Supports `--json`.

`--from-lock <path-or-dir>` is a different SOURCE, not another renderer input:
it restores a committed variation (`deployment.lock.toml` plus the compose
files and Dockerfiles it names) **verbatim**, bypassing profile/shape
resolution, and is refused alongside `--single`/`--audio`/`--profile`/
`--shape`. `.env` stays merge-only — existing lines are never rewritten — and
a machine-type mismatch refuses unless you pass `--allow-variation-mismatch`.
See `lobes explain lock`.
"""

_BACKEND = """\
# lobes backend

lobes runs a **local vLLM server** that exposes an OpenAI-compatible API.
The Culture `acp` backend (opencode's `vllm-local` provider) connects to it —
this is the model the **lobes** agent consumes.

## Deployment

`docker-compose.yml` runs the NGC vLLM image (`nvcr.io/nvidia/vllm:26.04-py3`)
as the `model-gear-vllm` container. `lobes init` scaffolds it into
`~/.lobes`; `lobes serve` brings it up. Key serve flags:

```text
--quantization=modelopt_fp4   # nvidia/ checkpoints are ModelOpt FP4
--kv-cache-dtype=fp8
--reasoning-parser=qwen3      # expose the <think> trace
--enable-auto-tool-choice     # OpenAI tool/function calling (tool_choice:"auto")
--tool-call-parser=hermes     # VLLM_TOOL_CALL_PARSER; qwen3_coder for Qwen3-Coder/3.6
--enable-prefix-caching
```

Tuned for DGX Spark (GB10 Grace Blackwell, 128 GB unified memory) via
`VLLM_GPU_MEM_UTIL` (default 0.6) and `VLLM_MAX_MODEL_LEN` (default 262144).

## The must-match invariant

`VLLM_SERVED_NAME` in `.env` **must equal** the part after `vllm-local/` in
the `culture.yaml` `model:` field, or the acp provider won't resolve the
model. `lobes doctor` checks this.
"""

_MODELS = """\
# lobes models

Per-model notes live under `docs/` — one markdown file per model that has been
run on this hardware, holding the correctness + throughput numbers produced by
`lobes assess` and `lobes benchmark`.

- `docs/qwen3.6-27b-text-nvfp4-mtp.md` — `sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP`,
  the fleet's **default primary** (promoted 2026-05-31): the 27B re-exported with its
  MTP draft head restored so vLLM speculative decoding works (the baseline NVFP4
  export drops it). Text-only; its MTP serve flags are baked into the compose
  template. Load-tested on the GB10: ~18.7-19.1 tok/s decode (~2.4x the archived
  baseline 27B) at ~72-79% MTP acceptance, tool calling + reasoning verified (#26).
- `docs/qwen3.6-27b-nvfp4.md` — `mmangkad/Qwen3.6-27B-NVFP4`, the **archived** former
  primary (hybrid Mamba/linear-attn + ViT, 256K native). Retained as the MTP
  primary's tokenizer source and the only vision-capable 27B.
- `docs/mistral-small-3.2-24b-nvfp4.md` — `RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-NVFP4`,
  a dense **warm-fallback candidate**. It was the default fleet fallback until the
  single-backend default removed it (the fleet runs one *generate* backend by
  default); wire it back via the opt-in `FALLBACK_*` config. Loads reliably on the
  GB10; serve with the mistral tokenizer + images disabled (required for tool-call
  parsing on this build; see the doc).
- `docs/qwen3-32b-nvfp4.md` — `nvidia/Qwen3-32B-NVFP4`, a dense candidate (faster
  decode; swap in via `PRIMARY_MODEL` / `lobes switch`).
- `docs/qwen3.6-35b-a3b-nvfp4.md` — `mmangkad/Qwen3.6-35B-A3B-NVFP4`, a MoE
  candidate (the former fallback; OOM'd/stalled on the GB10, never load-tested).
- `docs/qwen3-embedding-0.6b.md` — `Qwen/Qwen3-Embedding-0.6B`, the **embedding
  gear**: 0.6B dense text embedder, 1024-dim (Matryoshka-truncatable), 32K context,
  served via `/v1/embeddings` (`--runner pooling --convert embed`). Warm fleet
  backend — co-resident with the 27B primary on the GB10.
- `docs/qwen3-reranker-0.6b.md` — `Qwen/Qwen3-Reranker-0.6B`, the **reranker
  gear**: 0.6B cross-encoder, served via `/v1/rerank` + `/v1/score`
  (`--runner pooling --convert classify`). Same backend handles both endpoints.
  Warm fleet backend — co-resident on the GB10.

These models *are* the **supported catalog** — the gears you can switch to, each
tagged `load-tested` (proven on this box) or `configured` (declared, not yet
proven). It is static (defined in `lobes/catalog.py`, shipped in the wheel).
Read it with `lobes overview --list` or the gateway's `GET /v1/models/supported`;
it flags which one is currently served.

For what is *loaded right now* (in GPU memory this instant) use the live
`/v1/models` (which `lobes fleet status` queries) — that is runtime truth, not the
catalog. (`lobes status` / `lobes whoami` report the *configured* served model from
`.env` + health, not a live list.) Mnemonic: the catalog is what's on the menu;
`/v1/models` is what's hot now. See `lobes explain gateway` for the endpoint split,
and `lobes explain fleet` to run two side-by-side behind one OpenAI endpoint.
"""

_FLEET = """\
# lobes fleet

The fleet runs the **always-warm Qwen primary plus co-resident embedding and
reranker gears behind one OpenAI-compatible gateway**, managed as four containers
by default: `model-gear-vllm-primary`, `model-gear-vllm-embed`,
`model-gear-vllm-rerank`, and `model-gear-gateway` (a warm *generate* fallback,
`model-gear-vllm-fallback`, is opt-in). The gateway routes each request to the
right backend by task family (generate / embed / score / rerank). Scaffold it
with `lobes init --fleet` (writes the fleet `docker-compose.yml`, `.env`, and
`Dockerfile.gateway`), then:

- `lobes fleet up` — `docker compose up -d --build` (builds the gateway image),
  then waits for the gateway `/health`. The vLLM backend loads in the background.
- `lobes fleet down` — `docker compose down`.
- `lobes fleet status` — read-only: each container's state, the gateway `/health`,
  and the routed model list (`/v1/models`).
- `lobes fleet files` — read-only: the resolved `docker compose -f` chain (base +
  audio overlay + shape override + operator override, one argv token per line;
  empty for a plain deployment). The single chain authority (#137) — scripts
  consume this instead of re-implementing the file list.

`up`/`down` are **dry-run by default**; pass `--apply` to commit. `--compose-dir`
overrides the deployment dir. There is **one generate backend** by default, so the
primary runs at its solo headroom (`PRIMARY_GPU_MEM_UTIL=0.6`, full 256K); the
embedding + reranker gears are ~0.6B (`*_GPU_MEM_UTIL=0.06` each), so they
co-reside without crowding it. If you add a warm *generate* fallback, set
`PRIMARY_GPU_MEM_UTIL` + `FALLBACK_GPU_MEM_UTIL` to sum well under 1.0 (they share
the 128 GB unified memory).

Note: `lobes switch` does **not** drive the fleet (it rewrites the single-model
`VLLM_*` keys). Change the fleet primary by editing the fleet `.env` and
re-running `lobes fleet up --apply`. See `lobes explain gateway` for routing.
"""

_GATEWAY = """\
# lobes gateway

The gateway is a stdlib (no third-party deps) OpenAI-compatible reverse proxy
that fronts the fleet's vLLM backend(s) on one port — the host port the acp
`vllm-local` provider already expects. It runs as the `model-gear-gateway`
container (`python -m lobes.gateway`).

## Routing

- **By name** — a request's `model` field routes to the backend that serves it
  (plus any `GATEWAY_ALIASES`). The forwarded body's `model` is rewritten to the
  backend's `--served-model-name` so the backend accepts it.
- **Default** — a missing or unknown `model` routes to `GATEWAY_DEFAULT_MODEL`
  (the primary), so existing single-model clients keep working unchanged.
- **Failover** — if the chosen backend refuses the connection or returns a 5xx
  **before any response body**, the gateway retries the request against the other
  backend. A 4xx (client error) is returned verbatim — no failover. Once a 2xx
  body starts streaming, there is no retry. SSE streams (`"stream": true`) are
  relayed chunk-by-chunk with per-chunk flushing.

## Pressure (busy backpressure)

Under swap/iowait pressure the gateway **sheds** a full-tier request
(`main`/`cortex`, `multimodal`/`senses`, or `muse`) with **HTTP 429 +
`Retry-After`** and
`X-Lobes-Tier-Reason: busy` — it never substitutes a cheaper or
different-capability model in its place (issue #85). An explicit `model=minor`
request is the floor and is always served. There is no silent degrade and no
`LOBES_PRESSURE_POLICY` toggle. The `429` (`type: server_busy`) is distinct from
the hard `502` (`type: upstream_unavailable`, all backends down); clients must
honour `429` + `Retry-After` and retry with backoff. `X-Lobes-Override: true`
forces the requested tier (served, not shed). `lobes status --pressure` and the
gateway `GET /status` (`pressure` block) report the current busy state. `GET
/status` also answers "start new work now?" directly: top-level `admit`
(bool), `at` (RFC 3339, UTC), `stale_after_s`, and `reason` on a hold. A
request spelling the gateway forwards to a verified mesh member counts as
capacity (top-level `proxied` lists such spellings, e.g. `cortex`,
`cortex-thor`, `gemma2-embed`; not every one: aliases such as `main` are not
listed), so a proxy-only gateway admits; `admit` is one answer for
the whole gateway and can be `true` while the one lane a caller needs is
down, and a member that just died still counts until the roster drops it
(`LOBES_MESH_MISSED_MAX` x `LOBES_MESH_HEARTBEAT_S`, defaults 3 x 60 s).
Backend rows are background readings, re-probed every 2 s (`probed_at`;
older than `probe_max_age_s` reads `health: "unknown"`), so `/status`
answers at once; a hold where a backend's health was not judged
(`unknown` or `error`) says `unmeasured`, not `unreachable`. See
`docs/gateway-fleet.md`, "Reading admit: for a caller".

## Force-strict tool calling (opt-in, colleague#320)

`GATEWAY_FORCE_STRICT_TOOLS` (unset by default) injects `"strict": true` into
every `tools[i].function` on a `/v1/chat/completions` request that both routes
to the **cortex/primary** lane and carries a non-empty `tools` array — arming
xgrammar structural-tag constrained decoding so a malformed tool call is
impossible by construction. A caller-supplied `strict` (either value) always
wins over the injection; every other lane/endpoint (`multimodal`/`senses`,
`muse`, embed, rerank, audio, `/v1/completions`) is untouched, and the knob off
is a byte-identical passthrough. `muse` is excluded deliberately despite serving
tool calls: measured live on the 31B, `strict` never engages xgrammar on that
lane (a schema xgrammar cannot compile is still served 200, and output matches
`strict: false`), so injecting it would advertise a grammar-constrained lane
that isn't one (see `docs/gemma-4-31b-nvfp4.md#tool-calling`).
On an upstream schema/grammar-compile failure the
gateway retries the same request exactly once with `strict` stripped back out
and relays whatever that retry returns. Pairs with, but is independent of, the
`qwen3_coder_thinking` tool-parser plugin (a served-vLLM-side fix for the same
colleague#320 failure mode — see `docs/qwen3.6-27b-text-nvfp4-mtp.md`); this
knob is the gateway-side half. See `docs/openai-api.md` and
`docs/gateway-fleet.md` for the full contract.

## Endpoints

- `/v1/chat/completions`, `/v1/completions` — chat and completion requests;
  routed to the primary (or fallback, if configured) by `model` field.
- `/v1/embeddings` — dense text embeddings; served by the warm
  **Qwen3-Embedding-0.6B** fleet backend, routed by `model` field
  (`"model": "Qwen/Qwen3-Embedding-0.6B"`).
- `/v1/rerank` — Jina/Cohere-compatible re-ranking; served by the warm
  **Qwen3-Reranker-0.6B** fleet backend, routed by `model` field.
- `/v1/score` — vLLM cross-encoder raw scoring; same warm **Qwen3-Reranker-0.6B**
  backend as `/v1/rerank`, routed by `model` field.
- `/v1/models` — OpenAI-standard model list (lists all loaded backends).
- `/v1/models/supported` — the full supported-model catalog (every gear you can
  switch to, each flagged `loaded` / `default`).
- `/health` — gateway liveness check.

All endpoints are reached at the same gateway port — routing is by the request's
`model` field. Configured via the `gateway` service's environment in the fleet
compose (`PRIMARY_URL` / `FALLBACK_URL` / `*_SERVED_NAME` / `GATEWAY_DEFAULT_MODEL`
/ `GATEWAY_ALIASES` / timeouts).

## Auth (opt-in bearer gate)

Set `GATEWAY_API_KEY` (fallback `CULTURE_VLLM_API_KEY`) in `.env` to require
`Authorization: Bearer <key>` on every data-plane route: every POST (chat,
embeddings, rerank, `/v1/audio/*`) and `GET /v1/models` +
`/v1/models/supported`. `/health`, `/capabilities`, and `/status` stay
keyless by design — probes and
peers must reach them before any key is distributed. Unset (the default) is
byte-identical to before: no header is ever read. A rejected request gets
`401 invalid_api_key` + `WWW-Authenticate: Bearer`, timing-safe compared.
Keeping the port private (Cloudflare Access, an IP allowlist, `lobes tunnel`)
is now defense-in-depth on top of the gate, not the only protection. See
`docs/gateway-fleet.md#auth-opt-in-bearer-gate` and `lobes explain tunnel`.

## Mesh join (opt-in, the current cross-box mechanism)

A dropped role can be **awake** (hosted), **asleep** (referral-only 404
naming the peer), or **proxy** — a member forwards the request on the
caller's behalf. The mesh-brain join is how a box reaches proxy state today:
join with the fleet's one shared `LOBES_MESH_KEY` (plus `LOBES_MESH_NAME`,
and `LOBES_MESH_SEEDS` on a joining box) and a role this box lacks is
auto-wired to whichever verified mesh member announces it — no per-role
origin/proxy/key knob to type. The key alone admits; a persisted approval
ledger only restricts on top of that. Every mesh-forwarded answer carries
`X-Lobes-Mesh-Member: <name>`; a single-hop guard still refuses (`508
proxy_loop`) a request that would re-proxy. See `lobes explain mesh` and
`docs/gateway-fleet.md#the-mesh-brain-join-opt-in-every-member-is-the-brain`
— including its honest **Implementation status** note: the code-level
removal of the retired peer family is done (t14), and the mesh is
DECLARED/UNVALIDATED (#108) until a cutover transcript lands.

## Retired: proxy-lobes and replica pools (the per-pair peer family)

Before the mesh join (above), a dropped role's proxy state was armed by a
hand-typed, per-role peer channel — one declared origin, one proxy flag, one
outbound key per role — and a role this box ALSO HOSTS could pool with N
compatible peer replicas via a plural form of the same channel (issue #199,
VALIDATED live 2026-08-25 for `cortex` only on the Spark+Thor NVFP4 pair).
Both stages are RETIRED, both as the documented operator contract and in the
code (t14) — declare the mesh instead; a leftover key in an existing
deployment's `.env` is now silently inert (`lobes doctor`'s
`peer_family_retired` finding catches it). Full mechanism detail is kept in
`docs/gateway-fleet.md`'s Retired section (proxy-lobes' pairwise credential
model, the single-hop guard, `X-Lobes-Proxied-By`, and the replica pool's
fingerprint-compatibility and capacity-relative selection detail all live
there, kept for their measured numbers).
"""

_TUNNEL = """\
# lobes tunnel

`lobes tunnel` exposes the local OpenAI-compatible vLLM API (`127.0.0.1:8000`) at
an owner-chosen public hostname through a **Cloudflare Tunnel**, so Culture agents
can call it from anywhere as an ordinary provider (`base_url` + `api_key`).
**Dry-run by default** (prints the exact `cloudflared` command — plaintext tokens
redacted — and the public `https://<host>/v1` URL); `--apply` starts a standalone
`cloudflared tunnel run` in the background (logging to `cloudflared.log` in the
deployment dir), and `--stop --apply` terminates it.

## Config (never committed)

- **Hostname** — `--hostname`, else `$CULTURE_VLLM_PUBLIC_HOSTNAME`, else
  `CULTURE_VLLM_PUBLIC_HOSTNAME` in the gitignored `.cf-tunnel.env` (deployment dir).
- **Run-token** — from `.cf-tunnel.env`: `CULTURE_CF_TUNNEL_TOKEN_SHUSHU` (a
  shushu-sealed secret name, preferred) or `CULTURE_CF_TUNNEL_TOKEN` (plaintext
  fallback). `lobes init` scaffolds `cf-tunnel.env.example`; copy it to
  `.cf-tunnel.env` and edit.

## Two-step flow

1. **Cloudflare side, once** — the sibling `cultureflare` tool provisions the
   tunnel + ingress + DNS and seals the run-token:
   `cultureflare remote-login setup --hostname <host> --service http://127.0.0.1:8000
   --no-access --shushu --apply`.
2. **Local side** — `lobes serve --apply` (with `CULTURE_VLLM_API_KEY` set in
   `.env` so the API is bearer-gated) then `lobes tunnel --apply`.

`--apply` preflights that `cloudflared` (and `shushu`, for the sealed token) is on
PATH and that the local server answers `/health` first. **Set `CULTURE_VLLM_API_KEY`
before exposing the API** — without it the tunnel publishes an unauthenticated model.

**Single-model vs. fleet:** vLLM enforces `CULTURE_VLLM_API_KEY` on the `lobes
serve` (single-model) path directly. The fleet gateway has its own **opt-in**
bearer gate instead (`GATEWAY_API_KEY`, fallback `CULTURE_VLLM_API_KEY` —
see `lobes explain gateway`'s "Auth" section) — set it before tunnelling the
fleet, or tunnelling publishes an unauthenticated gateway. Either way,
Cloudflare Access or an IP allowlist remains good defense-in-depth on top.

See `lobes explain backend` and the README "Expose the API" section.
"""

_WHOAMI = """\
# lobes whoami

The smallest identity probe. Reports lobes's view: the `tool` + `version`,
the `machine` (hostname + GPU), the currently-`served_model` and `port` (read
from the deployment `.env`), the `container_health`, and the `agent` that
consumes the model (`lobes`, from `culture.yaml`). Read-only; supports
`--json`. `served_model` is the *configured* served model (from `.env`), not a live
`/v1/models` query — see `lobes overview --list` for the full supported catalog you
can switch to.
"""

_LEARN = """\
# lobes learn

Prints a structured self-teaching prompt: purpose, the command map, the mutation
-safety rule, the `--json` contract, and the exit-code policy. Enough shape for
an agent to author its own usage skill without scraping `--help`. Supports
`--json`.
"""

_EXPLAIN = """\
# lobes explain

Resolves a topic path against the markdown catalog and prints the body. With no
path it returns the root overview (same as `lobes explain lobes`). Unknown
paths exit `1` with a `hint:` pointing back at the root. Supports `--json`, which
wraps the markdown as `{"path": [...], "markdown": "..."}`.
"""

_OVERVIEW = """\
# lobes overview

A read-only snapshot of lobes: identity (tool / version / machine), the verb
surface, capabilities, the configured served model (from `.env`), and the
**supported catalog** — the gears you can switch to (`lobes/catalog.py`, each tagged
`load-tested` / `configured`). `--current` shows only the configured served-model
block (from `.env`); `--list` shows only the catalog (the same set as the gateway's
`/v1/models/supported`; for what's actually *loaded* now, query the live
`/v1/models`).
`lobes cli overview` is the parallel snapshot of the CLI surface itself. Supports
`--json` (`{"subject", "sections"}`). A stray path argument is accepted and
ignored, so `overview <path>` never hard-fails.
"""

_DOCTOR = """\
# lobes doctor

Diagnoses the deployment with real checks: `docker_available` (docker + compose
resolve), `compose_present` (a deployment is scaffolded), `env_coherence`
(`.env` has `VLLM_SERVED_NAME` and it matches `culture.yaml`),
`scaffold_files` (every expected scaffold file is on disk — a partial scaffold
can serve for hours with `/health` green while one lane is simply absent),
`profile_staleness` (the deployed `.env` carries the knobs the resolved
machine profile requires, rendered with the deployment's recorded shape —
`LOBES_SHAPE`, else the lock's `[variation] shape`, else machine-as-brain — so a
shape's own `[host_env]` values are required, not overrides; a pre-#110
`.env` missing its card's validated divergences is issue #119's silent-hang
incident; a key still carrying the
template default where the profile requires a divergence is named too, while
a genuine operator override only downgrades to info), `health_reachable`
(`/health` responds), and `gateway_version_match` (the deployed gateway's own
`lobes-cli` release, read from its `GET /health` `version` field, matches this
CLI's — issue #99, catching a stale `MODEL_GEAR_VERSION` pin baked into
`Dockerfile.gateway` at scaffold time and never re-pinned), and `lock_drift`
(the deployed files and locked knobs still match a committed
`deployment.lock.toml` — no lock present means no finding at all; a
divergence *warns* and names the specific differing files and keys, never
merely "drift exists"; read-only, so `--fix` never touches it — see `lobes
explain lock`). A down model is a
*warning*, not a failure; an unreachable gateway degrades the version check to
a non-fatal informational result (not a false pass) — only missing docker, an
un-scaffolded deployment, or an actual version *mismatch* make the run exit
non-zero.

**`--fix` — the missing-only heal lane (#119).** Plain `doctor` never writes.
`doctor --fix` prints the heal plan (absent scaffold files + absent `.env`
keys); `doctor --fix --apply` commits it — writing only files that do not
exist and appending only keys that are not present, so an existing `.env`
line (gateway key, peer config, reclaim values) is never rewritten. This is
the safe path between `lobes init`'s refuses-or-clobbers extremes; a
present-but-stale value is reported for the operator to change by hand.

**`--refresh-plugin` — replace a stale tool-parser plugin copy.** Each box
mounts its own `qwen3_thinking_tool_parser.py`, and `--fix` only writes it when
absent, so `doctor` reports a differing copy as the `plugin_stale` finding.
`doctor --refresh-plugin` prints the plan (the deployed and packaged sha256);
`--refresh-plugin --apply` writes exactly two paths:
`qwen3_thinking_tool_parser.py.bak`, then the packaged copy. An up-to-date copy
is left alone. Its own flag, never part of `--fix`; refused with `--role`;
combinable with `--refresh-logwrap` / `--repin-version`. Recreate the cortex
lane afterwards.

JSON contract: `{"healthy", "checks"}` (+ `fix_plan` / `fix_applied` with
`--fix`). Supports `--json`.
"""

_EMBEDDINGS = """\
# lobes explain embeddings

`POST /v1/embeddings` — OpenAI-compatible text embeddings served by the warm
**Qwen3-Embedding-0.6B** fleet backend, routed by model name through the gateway.

## Request

```json
{
  "model": "Qwen/Qwen3-Embedding-0.6B",
  "input": ["text a", "text b"]
}
```

`input` accepts a string or a list of strings. The served name `Qwen/Qwen3-Embedding-0.6B`
is the catalog id — the gateway routes to this backend by matching the `model` field.

Optional: `"dimensions": 512` — truncate the output embedding to any Matryoshka
sub-dimension (32 / 64 / 128 / 256 / 512 / 768 / 1024). Enabled via the
`--hf-overrides '{"is_matryoshka": true, "matryoshka_dimensions": [...]}'` serve flag.
Omit to get the native **1024-dim** output.

## Response

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [/* 1024 floats */]},
    {"object": "embedding", "index": 1, "embedding": [/* 1024 floats */]}
  ],
  "model": "Qwen/Qwen3-Embedding-0.6B",
  "usage": {"prompt_tokens": 4, "total_tokens": 4}
}
```

## Key facts

- **Dimension:** 1024 (native); request `"dimensions": N` for Matryoshka truncation.
- **Context:** 32K native, served at `--max-model-len 8192` (tiny KV footprint).
- **Serving:** `--runner pooling --convert embed` (vLLM pooling mode, not a chat
  model; this build's replacement for the old `--task embed`).
- **Served name == catalog id:** `Qwen/Qwen3-Embedding-0.6B`.
- **Warm fleet backend:** co-resident with the 27B primary on the GB10; its small
  `--max-model-len` keeps the KV footprint tiny so all three backends (primary +
  embedder + reranker) co-fit in 128 GB unified memory.
- **Gateway port:** same port as chat — the gateway routes by `model` field.
- **No quantization flag, no tool parser** — pooling model, not a chat model.

## See also

- `lobes explain rerank` — reranking via `/v1/rerank`
- `lobes explain score` — raw cross-encoder scoring via `/v1/score`
- `lobes explain models` — full model catalog
"""

_RERANK = """\
# lobes explain rerank

`POST /v1/rerank` — Jina / Cohere-compatible re-ranking served by the warm
**Qwen3-Reranker-0.6B** fleet backend (same backend as `/v1/score` — vLLM
`--runner pooling --convert classify`), routed by model name through the gateway.

## Request

```json
{
  "model": "Qwen/Qwen3-Reranker-0.6B",
  "query": "What is the capital of France?",
  "documents": ["Paris is the capital.", "Berlin is the capital.", "Rome is the capital."]
}
```

`query` is a string; `documents` is a list of strings. The gateway routes to this
backend by matching `"model": "Qwen/Qwen3-Reranker-0.6B"` — the catalog id and
served name are the same.

## Response

Results are sorted **best-first** (highest relevance score first). The `index`
refers to the position in the original `documents` list.

```json
{
  "results": [
    {"index": 0, "relevance_score": 0.91},
    {"index": 2, "relevance_score": 0.18},
    {"index": 1, "relevance_score": 0.07}
  ]
}
```

## Key facts

- **Shape:** Jina / Cohere `/v1/rerank` — sorted by relevance, best-first.
- **Backend:** `Qwen3-Reranker-0.6B` with `--runner pooling --convert classify`
  (cross-encoder via the `Qwen3ForSequenceClassification` hf-override).
- **Rerank + score share one backend** — `/v1/rerank` and `/v1/score` both route
  to the same running container; `/v1/rerank` applies the Jina/Cohere sort + shape.
- **Context:** 32K native, served at `--max-model-len 8192`.
- **Warm fleet backend:** co-resident on the GB10; tiny KV footprint (0.6B, 32K window).
- **Gateway port:** same port as chat — routed by `model` field.

## See also

- `lobes explain score` — raw pairwise scoring via `/v1/score`
- `lobes explain embeddings` — dense embeddings via `/v1/embeddings`
- `lobes explain gateway` — how routing works
"""

_SCORE = """\
# lobes explain score

`POST /v1/score` — OpenAI / vLLM cross-encoder scoring served by the warm
**Qwen3-Reranker-0.6B** fleet backend (same backend as `/v1/rerank` — vLLM
`--runner pooling --convert classify`), routed by model name through the gateway.

## Request

```json
{
  "model": "Qwen/Qwen3-Reranker-0.6B",
  "text_1": "What is the capital of France?",
  "text_2": ["Paris is the capital.", "Berlin is the capital."]
}
```

`text_1` is the query string; `text_2` is a string or list of strings (the passages
to score). The gateway routes to the backend by matching the `model` field.

## Response

Results are returned in input order (not sorted — use `/v1/rerank` for sorted output).

```json
{
  "object": "list",
  "data": [
    {"index": 0, "score": 0.91},
    {"index": 1, "score": 0.07}
  ]
}
```

## Key facts

- **Shape:** vLLM `/v1/score` — raw scores in input order (no sorting).
- **Backend:** `Qwen3-Reranker-0.6B` with `--runner pooling --convert classify`
  (cross-encoder via the `Qwen3ForSequenceClassification` hf-override).
- **Rerank + score share one backend** — `/v1/score` and `/v1/rerank` both route
  to the same running container; use `/v1/rerank` for Jina/Cohere sorted output.
- **Context:** 32K native, served at `--max-model-len 8192`.
- **Warm fleet backend:** co-resident on the GB10; tiny KV footprint (0.6B, 32K window).
- **Gateway port:** same port as chat — routed by `model` field.

## See also

- `lobes explain rerank` — sorted re-ranking via `/v1/rerank`
- `lobes explain embeddings` — dense embeddings via `/v1/embeddings`
- `lobes explain gateway` — how routing works
"""

_TUNING = """\
# lobes tuning — purpose + machine profiles

`lobes switch` resolves the serve config from three layers (explicit flags win):

1. **machine** (`--machine`, default auto-detected from nvidia-smi + hostname) →
   `VLLM_GPU_MEM_UTIL`, `VLLM_MAX_MODEL_LEN`, `VLLM_ATTENTION_BACKEND`.
   `spark` 0.6/262144 (shared GB10), `blackwell` 0.85/65536 (dedicated VRAM),
   `thor` 0.6/32768, `generic` 0.6/32768. spark is load-tested; the rest are
   configured estimates.
2. **purpose** (`--purpose`, default `balanced`) → `VLLM_MAX_NUM_SEQS`,
   `VLLM_MAX_NUM_BATCHED_TOKENS`, and the shape `lobes benchmark` exercises:
   `balanced` 4/8192 (≈1K in/1K out), `prompt-heavy` 4/16384 (≈8K in/1K out),
   `decode-heavy` 8/4096 (≈1K in/8K out).
3. **model** (the catalog) → `VLLM_QUANTIZATION`, `VLLM_TOOL_CALL_PARSER`, and a
   printed reminder for any compose-only serve-extras (can't be defaulted in the
   shared template): `--moe-backend=marlin` for the MoE candidate (whose own MTP
   speculative-config is not carried — it fails to load on that checkpoint), and the
   MTP `--speculative-config` for the `sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP`
   candidate (plus its `--trust-remote-code` / `--language-model-only`).

`lobes benchmark` defaults its workload shape to the configured `VLLM_PURPOSE`, so
the numbers track the serve config. Override with `--purpose` / `--input-len` /
`--output-len`. The throughput flags follow shahizat's cross-machine NVFP4
benchmark — see `docs/tuning-profiles.md`.
"""

_PROFILES = """\
# lobes profiles — machine detection and per-role tuning

A **machine profile** is a per-card tuning declaration: which models serve each
core role (`cortex` / `senses` / `muse` / `embedder` / `reranker`), their GPU
memory budget,
context length, attention backend, and vLLM knobs the compose template
substitutes. (`muse` is the opt-in-hosted seventh Colleague role: the card
profiles stay silent on it — the `thor-muse` SHAPE carries its declaration —
except `base.toml`, which vetoes it on unrecognised cards.)

## Detection

When `lobes init` or `lobes serve` runs, card detection gathers facts from the
host (device name via `nvidia-smi`, compute capability, total memory from
`/proc/meminfo`, hostname, Jetson device-tree model) and resolves them via the
live `lobes.machines` registry (one `CardStrategy` per supported chip). An
`UNKNOWN` result is honest and first-class — no guessing or silent fallback.

## Profile resolution

Once detection (or an explicit `--machine` / `--profile` flag) resolves the card
name, a profile is looked up: explicit `--profile` wins, then operator-defined
files in `<deploy-dir>/profiles/<name>.toml`, then packaged built-ins.

Built-in profiles:
- `spark` — DGX Spark (GB10 Grace Blackwell, 128 GB unified), load-tested.
- `thor` — Jetson AGX Thor (Blackwell-class sm_110, 128 GB unified), load-tested
  with four validated divergences from Spark (kv_cache_dtype, attention backend,
  enforce_eager for reranker).
- `base` — conservative fallback for UNKNOWN cards (small 4B model, no
  multimodal).

## Knobs per role

Each of the seven core roles (cortex, senses, muse, worker, hand, embedder,
reranker) carries tunable
knobs (each optional — "no opinion" = template default applies):
`feasible`, `model`, `gpu_mem_util`, `max_model_len`, `quantization`,
`kv_cache_dtype`, `attention_backend`, `enforce_eager`, `max_num_seqs`.

Render to env vars via role→prefix (`cortex` → `PRIMARY_`, `hand` → `HAND_`,
`senses` →
`MULTIMODAL_`, `muse` → `MUSE_`, `embedder` → `EMBED_`, `reranker` →
`RERANK_`), so `cortex.gpu_mem_util=0.30` → `PRIMARY_GPU_MEM_UTIL=0.30`.

## Thor's validated divergences (2026-07-13)

All four Thor correctness probes pass with these measured knobs:
- `cortex kv_cache_dtype=auto` — not `fp8` (uncalibrated scale on this
  checkpoint/board pairing; issue #109).
- `senses/embedder/reranker attention_backend=TRITON_ATTN` — not FlashInfer
  (pooling path hangs on sm_110; issue #105).
- `reranker enforce_eager=true` — CUDA-graph capture is unstable on sm_110
  (crashes with `cudaErrorLaunchFailure` without it; issue #105).

## Custom profiles

Operator-defined profiles go in `<deploy-dir>/profiles/<name>.toml`. They are
fully self-contained (not merged with built-ins); any knob/role omitted means
"no opinion" (template default applies).

```toml
name = "my-box"
summary = "Custom RTX 6000"

[roles.cortex]
feasible = true
model = "sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP"
gpu_mem_util = 0.75
max_model_len = 180000
```

Auto-detection only works if the detected machine name matches the profile name.
For new hardware, add a `CardStrategy` module to `lobes/machines/` (follow the
`spark.py` / `thor.py` pattern).

## Goldens contract

CI guards cross-machine safety via golden `.env` files (one per built-in
profile). Editing a machine strategy or profile code requires:
`uv run python tests/goldens/regen.py` (committed, diff'd by CI).

The invariant: editing the `thor` profile must not change the spark golden.

## See also

- `docs/machine-profiles.md` — the deep reference (detection, knobs, Thor
  caveats, custom profiles, goldens).
- `docs/tuning-profiles.md` — workload (`purpose`) profiles.
- `lobes/machines/` — CardStrategy modules (detection signatures, machine knobs).
- `lobes/profiles/` — schema, loader, renderer, built-in TOML.
- `lobes explain tuning` — the brief tuning reference (machine × purpose × model).
- `lobes explain shapes` — the orthogonal deployment-shape axis (which roles a
  box hosts at all, composed over this per-machine tuning).
"""

_SHAPES = """\
# lobes shapes — which lobes a box hosts

A **deployment shape** is the axis orthogonal to the machine profile: not
"how is each role tuned on this card?" (that's the profile, `lobes explain
profiles`) but "which of the ten Colleague roles does this box host at
all?" A shape composes as pure data over the resolved card profile at
render time — `shape × card` — never a per-shape code fork.

## The built-in shapes

- **`machine-as-brain`** (the default) — hosts every role the card can
  serve (the seven DEFAULT_HOSTED_ROLES — never the opt-in `muse`/`worker`).
  Carries zero overrides and renders byte-identically to the bare card
  profile: a non-hosted opt-in core role renders nothing at all. No
  `MUSE_FEASIBLE=false` marker is needed — the gateway already treats an
  unwired `muse` as infeasible (`OPT_IN_BACKENDS`).
- **`spark-lobe`** — drops `senses` (Gemma), keeps `cortex` + `embedder` +
  `reranker` + `stt`/`tts`. Reclaims the dropped budget: `cortex` rises to
  `gpu_mem_util=0.44` / `max_model_len=262144` (its full native 256K).
  Validated live on the DGX Spark GB10 (2026-07-14): measured KV pool
  888,946 tokens, 3.39× concurrency at the full 256K request.
- **`thor-lobe`** — drops `cortex` (Qwen), keeps `senses` + `embedder` +
  `reranker` + `stt`/`tts`. Reclaims the dropped budget: `senses` rises to
  `gpu_mem_util=0.30` / `max_model_len=131072` (its full native 128K).
  Validated live on the Jetson AGX Thor (2026-07-14): measured KV pool
  1,418,554 tokens, 10.82× concurrency at 131072.
- **`orin-lobe`** — `thor-lobe`'s sm_87 sibling for the Jetson AGX Orin
  64GB: keeps `senses` + `embedder` + `reranker`, drops `cortex` (the
  NVFP4 primary quantizes activations to FP4, which needs Blackwell — the
  `orin` card profile marks it infeasible too) and, uniquely among the
  built-ins, drops `stt`/`tts` as well: the Parakeet image is built from
  `scitrera/dgx-spark-vllm`, whose torch has no sm_87 kernels (measured
  live — 8 container restarts, "no kernel image is available"), so audio
  is forwarded to a peer via `AUDIO_URL` instead. Its `[overrides.senses]`
  carries the Orin card's OWN budget (`gpu_mem_util=0.45` /
  `max_model_len=262144`) so a sibling shape's values can never clobber
  it — running `--shape thor-lobe` on this card silently rendered Thor's
  0.30 / 131072. **Declared, UNVALIDATED** — no box has booted this shape,
  and the budget it carries is the card profile's own MEASURED-PENDING
  hypothesis.
- **`orin-cortex`** — the SAME board's opposite answer to `orin-lobe`:
  keeps `cortex` + `hand` + `embedder` + `reranker`, drops `senses` (and
  `stt`/`tts`, for orin-lobe's reason). `cortex` runs LOCALLY here, on the
  **llama.cpp** lane rather than vLLM: the Blackwell line is about the
  NVFP4 *checkpoint format*, not the role, and the `orin` card declares
  the catalog's GGUF gear (`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`,
  `engine = llama.cpp`), which is weight-only and decodes on Ampere. The
  render moves the lane and its origin with the model
  (`COMPOSE_PROFILES=llamacpp` + `PRIMARY_URL=http://llamacpp-primary:8000`)
  and parks `vllm-primary`, so the caller-facing alias never moves.
  `senses` goes because the two do not co-reside: MEASURED 2026-08-23,
  ~33 GiB (weights 15.33 + KV 16.00 at 64 KiB/token) for cortex against
  61.3 GiB with zero swap, while `senses` holds ~27.6 GiB. **No
  overrides** — `llama-server` has no utilization knob to reclaim into and
  the context already sits at the checkpoint's native 262144. **Declared,
  UNVALIDATED** — no box has booted this shape, and the spike behind its
  numbers measured 2.61 tok/s single-stream, below the covering plan's
  >= 5 tok/s gate.
- **`orin-small`** — drops BOTH `cortex` and `senses`, keeps the opt-in
  `minor` gear (`vllm-minor`) + `embedder` + `reranker` + `stt`/`tts`. The
  Jetson AGX Orin 64GB reference shape (mesh-brain end-state, issue #112,
  t2). **Declared, UNVALIDATED** — pure TOML + goldens only, no physical
  Orin has booted this shape (mirrors `base.toml`'s own conservative
  unrecognised-card fallback). No overrides (`minor` carries no Profile
  knobs to re-derive).
- **`thor-muse`** — drops BOTH `cortex` and `senses`, hosts the opt-in
  `muse` lobe (`vllm-muse`, Gemma 4 31B NVFP4 — the seventh Colleague
  role) + `embedder` + `reranker` + `stt`/`tts`. `muse` is an **opt-in
  core role** (OPT_IN_CORE_ROLES): machine-as-brain never hosts it, the
  card profiles stay silent on it (`base.toml` vetoes it), and THIS
  shape's own `[overrides.muse]` carries the full declaration. Hosting it
  renders the activation env (`COMPOSE_PROFILES=muse` +
  `MUSE_BASE_URL=http://vllm-muse:8000`) plus the MUSE_* knobs; the
  MUSE_PEER_* referral/proxy channels exist like every core role's.
  **Declared, UNVALIDATED** — its budget values (`gpu_mem_util=0.55`,
  `max_model_len=262144` — the full 256K window) were measured by the
  2026-07-17 live boot on a physical Thor (the 0.40 hypothesis was
  refused), but the shape stays UNVALIDATED until the acceptance
  transcript lands under `docs/evidence/` (#108).

Both mesh-lobe shapes' reclaim values are **measured**, not computed: a
naive reclaim-sum or the model's own solo default was refused by vLLM on
the live box (unified memory is shared with the host), so the shipped TOML
carries the value that fit, with a provenance comment.

- **`gateway-only`** — hosts NOTHING (`hosts = []`, the first built-in shape
  with an empty list). No overrides — there is nothing left to reclaim into.
  The consumer-only mesh-brain member: every role request is answered
  purely from the mesh join's auto-wired proxying (see the mesh section
  above). **Declared, UNVALIDATED** — no box of any card has booted it yet.

## Selecting a shape

```bash
lobes init --shape <machine-as-brain|spark-lobe|thor-lobe|orin-lobe
                   |orin-cortex|orin-associate|orin-small|thor-muse
                   |thor-worker|gateway-only> [--apply]
```

Dry-run by default (prints the resolved profile, the shape's `hosts` list,
and the env/override plan); `--apply` commits. Re-running with the previous
shape restores the previous rendering byte-for-byte. `--shape` is
incompatible with `--single` (the legacy topology has no profile/shape
resolution at all); it composes freely with `--audio` (every built-in shape
hosts `stt`/`tts` identically, except the two Orin ones — `orin-lobe` and
`orin-cortex` — whose board has no sm_87 Parakeet image).

## Dropped-lobe honesty, end-to-end

A mesh shape's dropped core role never half-serves: the generated
`docker-compose.shape.yml` override parks its service in the inert
`shape-dropped` compose profile so it never runs (the gateway needs no
patch: since issue #222 the base template declares no `depends_on` at all,
because `docker compose up -d <service>` WALKS it and a gateway restart
therefore started every heavy lane, dropped or not);
`lobes capabilities` and the gateway's `GET /capabilities` both flag it
`feasible: false`; `/v1/models` omits it; every alias 404s
`role_infeasible`; and `lobes up <dropped-role>` is a user error naming the
shape rather than an opaque compose failure.

## The mesh-brain join replaces per-pair referral (opt-in)

Cross-box reachability for a dropped role now has a fleet-wide answer: join
the mesh (`LOBES_MESH_KEY` + `LOBES_MESH_NAME`, plus `LOBES_MESH_SEEDS` on a
joining box) and a role this box lacks is auto-wired to whichever verified
mesh member announces it — no per-role config to type. The key alone admits;
a persisted approval ledger (`lobes mesh approve <name> [--for <duration>]` /
`revoke`) only RESTRICTS on top of that default. `lobes mesh status` is the
read-only roster view. See `lobes explain mesh` and
`docs/gateway-fleet.md#the-mesh-brain-join-opt-in-every-member-is-the-brain`
for the full contract, including the honest **Implementation status**
caveat: the code-level removal of the retired peer family is done (t14),
and every mesh behaviour is DECLARED/UNVALIDATED (#108) until a cutover
transcript lands.

## Retired: honest referral and replica pools (the per-pair peer family)

Before the mesh join (above), cross-box reachability was a hand-typed,
per-role env var per core role in the deployment's `.env` — honest referral
(`<PREFIX>_PEER_ORIGIN`, mirroring the `*_FEASIBLE` flags), then a second
opt-in to actually forward on the caller's behalf
(`<PREFIX>_PEER_PROXY`/`<PREFIX>_PEER_API_KEY`, see `lobes explain gateway`'s
"Retired" section), then a plural replica-pool form that composed on TOP of
the awake/asleep(referral)/proxy states above — not a fourth one
(`<PREFIX>_PEER_ORIGINS`/`<PREFIX>_PEER_API_KEYS`, VALIDATED live 2026-08-25
for `cortex` only on the Spark+Thor NVFP4 pair — see `lobes explain
gateway`'s "Replica pools" section). This family is RETIRED, both as the
documented operator contract and in the code (t14) — declare the mesh
instead; a leftover key in an existing deployment's `.env` is now silently
inert. See `docs/deployment-shapes.md`'s Retired section and
`docs/gateway-fleet.md#replica-pools-one-lobe-n-replicas-opt-in-cortex-validated-only`.

## The mesh-brain end-state (issue #112)

One heavy lobe per box, cheap gears co-reside, the brain stays whole across
the mesh — four decisions, all shipped: (1) cross-box reachability is
**direct addressing + the mesh-brain join** (above) — the join's auto-wired
proxying is this repo's current answer to "follow the referral on the
caller's behalf", superseding the retired per-role proxy-lobes extension;
(2) cheap gears (`embedder`/`reranker`/`stt`/
`tts`) **co-reside** on every box that wants them; (3) the reference shape
assignment is Spark GB10 = `cortex` via `spark-lobe`, Thor = `senses` via
`thor-lobe`, Orin 64GB = small-model lobes via `orin-small`; (4) the shape
axis is **mixable** — specialized, multi-role, and mixed boxes compose into
one brain, and `machine-as-brain` stays the default; a `gateway-only` box can
also host NOTHING and draw on every role via the mesh. `orin-small` and
`gateway-only` both ship as declared-but-unvalidated data only — physical
boot validation is its own follow-up for each.

## See also

- `docs/deployment-shapes.md` — the deep reference (support table, the
  co-residency tax numbers, the mesh-brain end-state decisions, the
  acceptance script, the dev lane)
- `lobes explain mesh` — the mesh-brain join contract
- `lobes explain profiles` — the per-machine tuning axis this composes with
- `lobes explain roles` — the ten-role Colleague contract
- `lobes/profiles/shapes.py` / `shape_render.py` — the schema + renderer
- `lobes/profiles/builtin_shapes/*.toml` — the ten shipped shapes
- `scripts/accept-shape.sh` — the live acceptance script
"""

_REALTIME = """\
# lobes realtime audio

An **opt-in fleet overlay** (`lobes init --fleet --audio`) that adds an OpenAI
`/v1/audio/*` facade to the gateway: speech-to-text and text-to-speech behind the
same port as chat. lobes owns this surface (it ships in the wheel as
`lobes.realtime`); it replaces the old separate `realtime-api` sibling stack.

## Topology

```text
client → gateway :8000 → (route /v1/audio/*) → realtime bridge :8080
                                                  ├─ /v1/audio/transcriptions → Parakeet STT :9002
                                                  └─ /v1/audio/speech         → Chatterbox TTS :9000
```

The gateway fans `/v1/audio/*` to the `realtime` bridge container (`AUDIO_URL`,
default `http://realtime:8080`); the bridge proxies each request to the right
sidecar and wraps the response in the OpenAI schema. The bridge's own LLM is the
fleet gateway — no extra vLLM container.

## Backends (both open-weights — no NGC key)

- **STT — Parakeet** (`nvidia/parakeet-tdt-0.6b-v2`, NVIDIA NeMo ASR): the `stt`
  container, `POST /v1/audio/transcriptions` (multipart upload → `{"text": ...}`).
  See `lobes explain transcribe` and `docs/parakeet-stt.md`.
- **TTS — Chatterbox** (Resemble AI, 0.5B, Apache-2.0): the `chatterbox` container,
  `POST /v1/audio/speech` (text → 24 kHz audio bytes), zero-shot voice cloning via a
  `.wav` reference. Replaced the retired Magpie NIM. See `lobes explain speak` and
  `docs/chatterbox-tts.md`.

Both backends are **fixed** — they are not in the switchable catalog
(`lobes/catalog.py`), so `lobes switch` does not target them. Swap the STT
checkpoint via `PARAKEET_MODEL` in `.env`; set `DEFAULT_VOICE` for TTS cloning.

## Bring-up

```bash
lobes init --fleet --audio --apply   # scaffold the audio overlay
lobes fleet up --apply               # build + start STT, TTS, and the bridge
lobes fleet status
python3 scripts/audio-smoke.py       # live smoke test (+ TTS→STT round-trip)
```

## Realtime session (`GET /v1/realtime`, WebSocket, issues #149, #151)

Beyond the two batch REST routes, `/v1/realtime` (a WebSocket upgrade) opens
a persistent `server_vad` session on ONE connection. Session config rides
connect-URL query params (e.g. `?input_sample_rate=16000`), not a first
message. Sessions are ephemeral: any disconnect (idle, mid-speech,
mid-transcription, mid-response) tears the session down completely; there is
no resume, and a reconnecting client always gets a brand-new session id.

### The wire: base64 JSON events, both directions (issue #151)

Audio in is `input_audio_buffer.append` with base64 PCM16 mono
little-endian — **24000 Hz default, 16000 Hz accepted**, the server resamples
down to 16 kHz itself (scipy). Audio out is `response.audio.delta`, same
encoding, 24 kHz (Chatterbox's rate IS the client rate, so audio-out never
resamples).

**Breaking change.** #149 shipped raw BINARY frames as the input wire; they
are no longer accepted — one now yields the named `error` /
`invalid_wire_event` event instead of being read as audio. Migration:
replace `send_binary(pcm)` with a text frame
`{"type": "input_audio_buffer.append", "audio": base64(pcm)}`. The deployed
reachy-mini-cli must adapt (tracked in reachy-mini-cli#115) — a recorded,
operator-accepted break, not a regression.

### Listening by default, conversation on request

A session emits `session.created` / `input_audio_buffer.speech_started` /
`...speech_stopped` / `conversation.item.input_audio_transcription.completed`
/ `error` and NOTHING else until the client sends `response.create`. That
transcription-only default is the contract reachy-mini-cli depends on, and
#151 leaves its behaviour unchanged.

Boundary events now carry `at_ms` (audio-stream time) and `speech_stopped`
carries `reason` — so VAD knob effects are observable on a live session, and
a client can finally tell the `VAD_MAX_TURN_MS` force-commit
(`reason: "max_turn"` — a normal boundary event, **not** an `error`) from a
silence-confirmed stop. Both were computed and dropped before the wire until
#151.

Once armed, a committed turn is answered on the same socket:
`response.created` → `response.text.done` → `response.audio.delta` × N →
`response.done`. Generation goes through the gateway's own
`/v1/chat/completions` (`OPENAI_BASE_URL`), defaulting to the `multimodal`
lane (~1 s to a short reply; a thinking lane spends that on a trace nobody
hears) and overridable with `OPENAI_MODEL`. Per-session history and system
prompt live on the server, in memory, and die with the session.

**Barge-in:** speaking during playback cancels generate AND TTS, drops the
undelivered audio, and emits `response.interrupted` (`truncated: true`).
`BARGE_IN_WINDOW_MS` (default 750) guards the instant just after the machine
takes the floor; `BARGE_IN_MODEL` is threaded but unconsumed — window-only
barge-in ships. Automatic mute-during-playback is FORBIDDEN in clients (it is
the AEC substitute that makes barge-in impossible); a USER-initiated mute is
allowed, since AEC is owned at the client edge.

Error codes: `invalid_session_config`, `vad_unavailable`,
`invalid_wire_event`, `stt_forward_failed`, `generate_failed`, `tts_failed`,
`response_timeout` (every stage is deadlined; the floor returns to the caller
rather than wedging).

### Reachability and status

Reached through the gateway (101-upgrade + byte tunnel, not a parsed HTTP
forward) under the same opt-in `GATEWAY_API_KEY` bearer gate as every other
route; a plain `GET` gets 426, a declared-off `stt` lane 404s
`role_infeasible` naming `hosted_by`, and the session is **never** proxied
cross-box (the #129 proxy-lobes forwarder is POST-only).

The #149 **session mechanism is VALIDATED** live on the DGX Spark GB10,
2026-07-21 (transcript: `docs/evidence/2026-07-21-accept-realtime-spark.txt`)
— a full session through the gateway tunnel against real Silero + Parakeet at
both wire rates. That run predates the #151 wire change, so it proves the
tunnel, the VAD and the STT forward, not today's wire. Everything #151 adds
— the base64 wire, the conversation surface, barge-in, the deadlines — is
**DECLARED and offline-proven, NOT validated**: no transcript for it has
landed under `docs/evidence/` yet (#108). Still unvalidated from #149 and not
retired by this work: a real microphone (the runs used synthesized audio),
the VAD-unavailable path, concurrent sessions, the max-turn cap.

## Hebrew, tool calls, and the latency knobs (opt-in overlay)

`lobes init --fleet --audio --audio-lang he` layers a Hebrew overlay on this
one (ivrit.ai Whisper STT + Chatterbox Multilingual TTS; the English files are
byte-identical without it). On the same session a client may now declare
tools (`session.update`) and receive
`response.function_call_arguments.done`; it runs the tool itself and answers
with `conversation.item.create{function_call_output}` + `response.create` —
lobes relays, it never executes a tool. Replies stream sentence by sentence
(`GENERATE_STREAM`, default on, every language). Two off-by-default knobs cut
the wait: `VAD_EAGER_MS` (hidden speculation during a pause, adopted only on a
byte-identical request) and `CONTINUATION_WINDOW_MS` (an early commit is taken
back when the speaker carries on). Measured live on the DGX Spark 2026-09-18
from a hand-carried deployment (first audio 2.6 s -> 1-113 ms after the
commit); the PACKAGED path is DECLARED/UNVALIDATED (#108). Client contract:
`docs/contracts/realtime-tool-calling.md`; the rest: `docs/hebrew-realtime.md`.

Audio POST routes and the `/v1/realtime` handshake are gated by the same
opt-in `GATEWAY_API_KEY` bearer check — `lobes explain gateway`. Full
topology, the session's event/config/teardown contract, runbooks, and
memory guidance: `docs/realtime-pipeline.md`; wire-format detail:
`docs/openai-api.md`. The local-only browser harness that drives all of it
lives in `site/` (never deployed; `ssh -L` dev flow in `site/README.md`).
"""

_STT = """\
# lobes explain transcribe — speech-to-text (Parakeet)

`POST /v1/audio/transcriptions` — OpenAI/Riva-shaped ASR served by **Parakeet**
(`nvidia/parakeet-tdt-0.6b-v2`, NVIDIA NeMo, 0.6B), the `stt` container in the
`--audio` fleet overlay. Reached through the gateway (default `:8000`); the
container is internal-only on `PARAKEET_PORT` (default 9002).

## Request / response

Multipart `multipart/form-data`: `file` (the audio, required) + `language`
(optional, default `"en"`; Parakeet is English-only). The server reads any format
`soundfile` supports, resamples to 16 kHz mono, and transcribes.

```bash
curl -s http://localhost:8000/v1/audio/transcriptions -F file=@clip.wav
# → {"text": "the transcribed words"}
```

## Readiness

`GET /v1/health/ready` reports `200 {"status": "ready"}` only when the NeMo model
is loaded AND a trivial CUDA op succeeds; otherwise `503 {"status": "not_ready",
"reason": ...}` (issue #39 — a real readiness check, not liveness). Decision logic:
`lobes/realtime/_readiness.py`.

Fixed backend — not in the switchable catalog; override the checkpoint with
`PARAKEET_MODEL`. To pick a language-specific engine instead, name a LANE
(`model=stt-he` / `model=stt-en`; `lobes explain stt-lanes`). See `lobes explain
realtime`, `lobes explain speak`, and `docs/parakeet-stt.md`.
"""

_TTS = """\
# lobes explain speak — text-to-speech (Chatterbox)

`POST /v1/audio/speech` — text-to-speech served by **Chatterbox** (Resemble AI,
0.5B, Apache-2.0), the `chatterbox` container in the `--audio` fleet overlay.
Reached through the gateway (default `:8000`); the container is internal-only on
`CHATTERBOX_PORT` (default 9000). Replaced the retired Magpie NIM — no NGC key.

## Request / response

```bash
curl -s http://localhost:8000/v1/audio/speech \\
  -d '{"model":"chatterbox","input":"Hello from lobes.","voice":""}' -o speech.wav
```

Returns **24 kHz mono audio** (matches the realtime client rate — no resample). The
`voice` field: empty/null → Chatterbox's built-in default voice; a `.wav` path on
the sidecar → zero-shot **voice cloning** (passed as `audio_prompt_path`). Set a
fleet-wide default with `DEFAULT_VOICE` in `.env`.

The sidecar's own contract is `POST /v1/audio/synthesize` (raw PCM16) +
`GET /v1/health/ready` (`503 {"status":"loading"}` → `200 {"status":"ok"}`); the
realtime bridge wraps PCM into the OpenAI `/v1/audio/speech` response.

Fixed backend — not in the switchable catalog. See `lobes explain realtime`,
`lobes explain transcribe`, and `docs/chatterbox-tts.md`.
"""

_API = """\
# lobes explain api — the OpenAI-compatible surface

Everything lobes serves speaks the OpenAI wire format on **one port** (default
`:8000`, `VLLM_PORT`), routed by the request's `model` field. Single-model mode
serves the generate endpoints; the fleet adds embeddings, reranking, and (with
`--audio`) audio.

| Endpoint | Method | Served by |
|---|---|---|
| `/v1/chat/completions`, `/v1/completions` | POST | generate primary (opt-in fallback) |
| `/v1/embeddings` | POST | Qwen3-Embedding-0.6B gear |
| `/v1/rerank`, `/v1/score` | POST | Qwen3-Reranker-0.6B gear |
| `/v1/audio/transcriptions` | POST | Parakeet STT (audio overlay) |
| `/v1/audio/speech` | POST | Chatterbox TTS (audio overlay) |
| `/v1/realtime` | GET (WS upgrade) | the realtime bridge, tunneled (audio overlay) |
| `/v1/models` | GET | the backends loaded now (what's hot) |
| `/v1/models/supported` | GET | the supported catalog (what you can switch to) |
| `/capabilities` | GET | the nine-role Colleague contract (`lobes explain roles`) |
| `/health` | GET | gateway liveness |

## Routing

- **By name** — `model` selects the backend (+ `GATEWAY_ALIASES`); the forwarded
  body's `model` is rewritten to the backend's `--served-model-name`.
- **Default** — missing/unknown `model` → `GATEWAY_DEFAULT_MODEL` (the primary), so
  single-model clients keep working.
- **Failover** — a generate backend that refuses or 5xx's *before any body* is
  retried against the other generate backend (4xx is verbatim; no retry once a 2xx
  body streams). SSE (`"stream": true`) is relayed chunk-by-chunk.
- **Audio** POSTs are fanned to the realtime bridge (`AUDIO_URL`);
  `/v1/realtime` reaches the same bridge as a 101-upgrade + opaque byte
  tunnel instead, and is never proxied cross-box. `lobes explain realtime`.

## Auth (opt-in)

Every POST plus `GET /v1/models` and `/v1/models/supported` requires
`Authorization: Bearer <key>` once `GATEWAY_API_KEY` (fallback
`CULTURE_VLLM_API_KEY`) is set; `/health`, `/capabilities`, `/status` stay
keyless. Unset = today's no-auth behaviour. See `lobes explain gateway`.

## Replica-pool markers (opt-in, cortex-validated only — issue #199)

A pooled role's answer carries `X-Lobes-Served-By` (local: this box's own
`GATEWAY_SELF_ORIGIN`, or `local`) or `X-Lobes-Proxied-By` (forwarded: the
peer origin), plus `X-Lobes-Route-Reason` on EVERY pooled answer
(`local-idle` / `peer-less-loaded` / `local-busy-forwarded` / `affinity` /
`sole-ready` / `none`) and `X-Lobes-Route-Attempts` when a pre-dispatch
retry happened. A caller may send `X-Lobes-Affinity: <key>` to prefer a
sticky replica. `GET /capabilities` gains an additive `replicas` list +
`fingerprint` per role. No pool declared = none of this appears. See
`lobes explain gateway` and
`docs/gateway-fleet.md#replica-pools-one-lobe-n-replicas-opt-in-cortex-validated-only`.

See `lobes explain gateway` (routing), `lobes explain embeddings|rerank|score`
(per-endpoint shapes), `lobes explain realtime` (audio), `lobes explain roles`
(the nine-role Colleague contract), and `docs/openai-api.md` for the full
reference with `curl` examples and auth/exposure.
"""

_ROLES = """\
# lobes explain roles — the nine-role Colleague contract

lobes exposes the fleet as NINE first-class, Colleague-facing **roles**
(issue #81) — a caller addresses a *capability*, never a hardcoded model id:

| Role | Backend | Endpoint path |
|---|---|---|
| `cortex` | `primary` (27B MTP) | `/v1/chat/completions` |
| `senses` | `multimodal` (Gemma 4 12B) | `/v1/chat/completions` |
| `muse` | `muse` (Gemma 4 31B NVFP4, opt-in hosting) | `/v1/chat/completions` |
| `worker` | `worker` (Qwen3.6-35B-A3B NVFP4, opt-in hosting) | `/v1/chat/completions` |
| `hand` | `hand` (LFM2.5-1.2B, default-hosted everywhere) | `/v1/chat/completions` |
| `embedder` | `embed` (Qwen3-Embedding-0.6B) | `/v1/embeddings` |
| `reranker` | `rerank` (Qwen3-Reranker-0.6B) | `/v1/rerank` (+ `/v1/score`) |
| `stt` | Parakeet (audio overlay, opt-in) | `/v1/audio/transcriptions` |
| `tts` | Chatterbox (audio overlay, opt-in) | `/v1/audio/speech` |

Responsibilities (what each role owns) / forbidden (what it must NOT do):

- `cortex` — reasoning, deciding, planning, tool_use, code_repo_actions,
  validation, final_authority. Forbidden: *(none — final authority)*.
- `senses` — intake, normalize_input, classify_intent,
  prepare_context_packet, speak_back. Forbidden: final_decision,
  repo_action, security_decision.
- `muse` — creative_generation, long_form_writing, ideation,
  style_variation, divergent_second_opinion, tool_use. Forbidden:
  final_decision, repo_action, security_decision (muse proposes, cortex
  decides).
- `worker` — execution, ground_work, bulk_transform, drafting,
  action_selection, retrieval_synthesis, summarization, log_digestion,
  structured_extraction, repo_inspection, run_authorized_commands, tool_use,
  repo_action. Forbidden: final_decision, security_decision, code_authoring —
  the fast, text-only, non-coding doer (issue #187): it may inspect/search/run
  authorized commands under cortex's direction, but code authoring escalates
  to cortex.
- `hand` — domain_mastery, learned_skill, specialized_task, tool_use.
  Forbidden: final_decision, repo_action, security_decision. The fleet's
  fine-tuning base: one cheap base, many LoRA adapters, each mastering a
  domain. `model=hand` serves the base, `model=hand:<domain>` an adapter.
- `embedder` — vectorization, memory_retrieval_input. Forbidden: *(none)*.
- `reranker` — retrieval_ordering, relevance_refinement. Forbidden: *(none)*.
- `stt` — transcribe, audio_input_to_text. Forbidden: *(none)*.
- `tts` — speech_output, synthesize. Forbidden: *(none)*.

`cortex`/`senses`/`muse`/`worker`/`hand`/`embedder`/`reranker` are always
enumerated (present with `loaded: false` if unwired); `stt`/`tts` need
`lobes init --fleet --audio`.
**`muse` is opt-in for HOSTING** — machine-as-brain never hosts the 31B
(it cannot co-reside with the cortex+senses duo on a 128 GB box); only a
muse-hosting shape (`thor-muse`, DECLARED/UNVALIDATED — budget measured
live 2026-07-17, acceptance transcript pending)
serves it, and on a non-hosting deployment an unwired `muse` defaults to
`feasible: false`, so `model=muse` 404s `role_infeasible` instead of
silently falling back to cortex (see `docs/gemma-4-31b-nvfp4.md`).
**`brain` is not a valid role** — `cortex` is the only decision authority.

## cortex/senses are layered names, not a rename

`cortex` == the `primary` backend == tier alias `main` (back-compat `hard`).
`senses` == the `multimodal` backend == tier alias `multimodal` (back-compat
`normal`). All four names resolve to the SAME warm backend — no internal
service/container/env var was renamed; this is additive vocabulary. `muse`
was the first role whose name IS its backend and tier name (`model=muse`, no
back-compat alias); `worker` and `hand` are the same way. The tier capability
order is hand < multimodal < worker < muse < main, and `hand` also answers to
the back-compat `minor`/`cheap` spellings it inherited when it replaced
Qwen3.5-4B in that tier.

## Discovery: `lobes capabilities` / `lobes endpoint` / `GET /capabilities`

```bash
lobes capabilities              # human table, all nine roles
lobes capabilities --json       # the machine-readable contract
lobes endpoint cortex           # just the base URL for one role
curl -s http://localhost:8000/capabilities   # same contract, over HTTP
```

Both are built by the ONE canonical registry (`lobes.roles.build_role_registry`),
so the CLI and gateway payloads are identical in shape. Each role carries:
`role, model, runtime, endpoint, path, context, quant, mtp, responsibilities,
forbidden_responsibilities, ready, loaded, feasible`. All gateway-fronted roles
share ONE `endpoint` (the gateway) — routing is by the `model` field, not
distinct URLs. An unwired role is never omitted, only `loaded: false`.

A `feasible: false` role (this box's shape dropped it — `lobes explain
shapes`) gains an optional `hosted_by: "<peer origin>"` when a peer is
declared (a mesh member the roster verified, or — retired — a hand-typed
peer), and a further `proxied: true` when this box also forwards that
role's requests there (today: the mesh join's auto-wired proxying; before
it: the retired opt-in proxy-lobes channel — see `lobes explain gateway`).
A proxied role's `ready` reflects a live probe of the PEER, not a local
boolean. See `docs/colleague-stack.md#a-third-role-state-proxied`.

A role a box HOSTS can additionally be pooled with N peer replicas (issue
#199, opt-in, VALIDATED live for `cortex` on Spark+Thor, declared-only
elsewhere, and RETIRED as the documented contract — see `lobes explain
gateway`'s "Retired" section): declaring the retired plural peer-origins
channel adds an ADDITIVE `replicas` list (per
candidate: origin, local, ready, busy, running, waiting, compatible, reason,
fingerprint) and a `fingerprint` object to that role's entry — every existing
key (`feasible`, `hosted_by`, `proxied`, `ready`, `loaded`) keeps its
documented meaning; no pool declared means no `replicas` key at
all. `lobes capabilities --replicas` / `lobes endpoint <role> --replicas`
render each candidate plus a "would choose: `<origin>` (`<reason>`)" line
from the same selection function the gateway uses; `lobes route` (the
task→tier classifier) is unrelated and untouched. See `lobes explain
gateway`'s "Retired" section and `docs/colleague-stack.md`'s
capabilities schema.

## Serving and measuring

- `lobes up <role> [--apply]` — start (or `--down`: stop) ONE role's gear;
  `lobes up colleague-stack --apply` brings up the SEVEN default-hosted roles
  (requires the audio overlay scaffolded; `muse` and `worker` are deliberately
  excluded, both being opt-in-hosted and compose-profile-gated — `lobes up
  muse` works on a muse-hosting deployment and errors helpfully when
  COMPOSE_PROFILES doesn't include muse. `hand` IS included). Dry-run by
  default.
- `lobes measure [--role <role>] [--json]` — read-only per-role RUNTIME
  metrics (ttft/decode/prefill for cortex/senses/muse/worker/hand;
  reqs-per-sec/latency
  for embedder/reranker; RTF/latency for stt/tts). Never a correctness claim.
- `lobes benchmark --profile {cortex-only,cortex+senses,senses-direct,
  qwen-nvfp4-vs-bf16,all}` — RUNTIME-ONLY side-by-side comparison across a
  fleet profile.

## Context migration

The legacy single-model scaffold (no fleet) serves `cortex` solo at the full
**256K**. The default fleet duo serves `cortex` at **128K**
(`PRIMARY_MAX_MODEL_LEN=131072`, util 0.30 — util-bound, not context-bound)
and `senses` at **32K** (`MULTIMODAL_MAX_MODEL_LEN=32768`, util 0.14) — an
earlier duo iteration ran the trade-off the other way (`cortex` 64K,
`senses` 128K) before the rebalance. See
`docs/colleague-stack.md#migration-before--after` for the full table.

## Runtime-only, always

Every field here — responsibilities, `lobes measure` metrics, benchmark
profile columns — is a serving/runtime descriptor. **Nothing lobes emits
asserts answer correctness, task quality, or agent-task success** — that
judgment is Colleague's job, not lobes'.

See `docs/colleague-stack.md` (the full contract + client-flow example),
`lobes explain fleet`, `lobes explain gateway`, and `docs/gateway-fleet.md`
(topology, tier-alias fallback, pressure policy).
"""

_DECIDER = """\
# lobes explain decider — schema-scored decisions (POST /v1/systemone)

`decider` answers typed questions with a probability for every option, not prose.

```http
POST /v1/systemone
X-Lobes-Model: decider:general
{"model": "clef", "state": "...", "questions": {"q": {"type": "choice", ...}}}
```

- Question types: `choice` (pick + confidence + full distribution), `noul`
  (probability of true), `score`.
- The domain comes from the `X-Lobes-Model` header (absent → `general`); the body
  is forwarded byte-identical and the answer passes through unchanged.
- Never shed: no `429` under memory pressure. `404 model_not_found` for an
  undeclared domain, `404 role_infeasible` when none is wired, `503` + `Retry-After`
  when the sidecar does not answer.
- Default checkpoint: `culture-dev/clef-27b-GPTQ-W4A16-g64` (Clef 27B, W4A16) on the
  Jetson AGX Orin via `lobes init --shape orin-decider --profile orin`. MEASURED
  0.988 top-1 agreement with bf16 (418 questions); the render is DECLARED until its
  live acceptance (#108).
- Strands Decider 2B: bf16, no quant; DECLARED/UNVALIDATED.

See `docs/decider.md`.
"""

_LANES = """\
# lobes explain lanes — specialist embed/rerank lanes (not roles)

A **lane** is a specialist model addressed by its **own name**, separate from the
ten-role Colleague contract (adding a role is effectively irreversible; lanes are
registry data, `lobes/embed_lanes.py`). The first deployment is the Jetson AGX
Orin's `orin-embed` shape (`lobes init --shape orin-embed --profile orin`).

## The lanes

- `gemma2-embed` — `google/embeddinggemma-2`: text, code, image, video, audio in
  one 768-d space (MRL 128/256/512/768), a Sentence-Transformers sidecar (vLLM
  refuses the checkpoint). The only **standard** lane. MEASURED on the Orin
  2026-10-07: 4.69 GiB resident; quality beyond code is UNVALIDATED (#296).
- `nemotron-embed` — `nvidia/Nemotron-3-Embed-8B-BF16`, 4096-d text: a declared
  **opt-in** candidate (best on 24 issue-to-source queries, +8.36 nDCG@10 points,
  no CI, at ~4.4x the memory: 20.56 vs 4.69 GiB).
- `nomic-code-embed`, `qwen3vl-embed`: measured, not carried. `qwen3vl-rerank`:
  excluded (never served).

## Using one

```json
{"model": "gemma2-embed", "input": ["text"], "dimensions": 256}
```

`model` is the lane name or the raw id (`google/embeddinggemma-2`). Optional
`prompt_name` and a chat-style `messages` body with `image_url` / `video_url` /
`audio_url` / `input_audio` parts (`data:` URLs only; one embedding per request).

## Contract

- `GET /capabilities` has a top-level key per wired lane with `lane: true`,
  `model`, `dimension`, `mrl_dims`, `modalities`, `normalization`, `ready`
  (+ `proxied` / `hosted_by` when mesh-forwarded).
- Mesh members forward a lane by name (`X-Lobes-Mesh-Member`); **no cross-lane
  fallback** — a stopped lane is 503, never another model's vector.
- Per-lane env: `<LANE>_BASE_URL` / `_FEASIBLE` / `_MAX_ACTIVE` / `_TESTED_ON` /
  `_MAX_MODEL_LEN` (`gemma2-embed` -> `GEMMA2_EMBED_*`). Operate with
  `lobes up <lane>`, `lobes status`, `lobes assess <lane>`.
- Vectors from different lanes (and the 0.6B `embedder`) are different spaces:
  consumers (`EIDETIC_EMBED_MODEL`, `COHERENCE_EMBED_MODEL`) opt in explicitly
  and must re-embed; none is switched implicitly.

## See also

- `docs/embeddinggemma-2.md`, `docs/orin-embed-deployment.md`,
  `docs/colleague-stack.md` ("Specialist lanes (not roles)")
- `lobes explain embeddings` — the 0.6B `embedder` role
- `lobes explain roles` — the Colleague role contract
"""

_STT_LANES = """\
# lobes explain stt-lanes — the stt-he / stt-en speech-to-text lanes (not roles)

Two LANES on `POST /v1/audio/transcriptions`, beside the `stt` role (registry
`lobes/stt_lanes.py`; `lobes.roles.ROLES` is unchanged). DECLARED/UNVALIDATED
(#108) until a live acceptance transcript lands.

- `stt-he` — `ivrit-ai/zipformer2-66m-streaming-he` (pinned revision), int8 on
  sherpa-onnx, CPU-only; weights CC-BY-4.0 (attribution required).
- `stt-en` — this box's own `stt` container asked for English (its model and
  runtime follow `STT_MODEL` / `STT_RUNTIME`).

## Selecting one

```bash
curl -s http://localhost:8000/v1/audio/transcriptions \\
  -F file=@clip.m4a -F model=stt-he
```

Or send the header `X-Lobes-Model: stt-he`. When both name lanes, the form field
wins. Any other request (no `model`, `stt`, a Whisper id) keeps the `stt` role
path unchanged. When the form has no `language`, the serving box appends
`language=<lane language>`; a caller's own value is kept.

## Hosting

- `<LANE>_BASE_URL` wires a lane here (`STT_HE_BASE_URL=http://stt-he:9002`,
  `STT_EN_BASE_URL=http://stt:9002`); `<LANE>_FEASIBLE=false` declares it off.
- Not hosted here: one mesh hop to the verified member announcing it (body
  verbatim, `X-Lobes-Mesh-Member`); 503 `role_unverified` in the boot window;
  else 404 `role_infeasible`. A hosted lane that is down is 503, never another
  engine.
- `lobes init --stt-he` scaffolds the CPU sidecar overlay
  (`docker-compose.stt-he.yml`, profile `stt-he`, container `model-gear-stt-he`).

`GET /capabilities` carries each wired or mesh-reached lane as a top-level key
with `lane: true`, `task: "transcribe"`, `model`, `runtime`, `language`,
`ready`; `GET /v1/models` lists the lane id while it is servable.

## See also

- `docs/stt-lanes.md` — the full contract, licence, and the experiment numbers
- `lobes explain transcribe` — the `stt` role
- `lobes explain lanes` — the specialist embed lanes
"""

_WATCHER = """\
# lobes watcher — the host watcher for memory-gated lanes

While a lane waits on the crash-backoff memory gate, `mg-logwrap.sh` keeps a
marker at `<log dir>/lane-state/<lane>.gated` (JSON: `lane`, `since`,
`need_kib`, `avail_kib`). On Jetson, memory freed by a crash can stay out of
`MemAvailable` until the page cache is dropped, so a gated lane may wait for
memory that a cache clear would hand back. The watcher closes that gap.

## What it does

- Polls `<deployment>/logs/lane-state/*.gated` (every 10 s by default).
- On a marker it runs the machine CLI's `drop-caches` (or the passwordless
  sudo fallback), at most once per `LOBES_WATCHER_MIN_INTERVAL_S` (default
  300). The last attempt is persisted in `<deployment>/.lobes-watcher-state.json`
  so a restart cannot bypass the rate limit.
- With no grant it logs `action=skipped:not_granted` and does nothing else.
- A marker older than twice `LOBES_MEM_GATE_TIMEOUT_S`, or whose lane has no
  running container, is stale: logged once, never acted on.
- While any other lane is still booting (docker `health: starting`) the clear
  is deferred: a drop mid-boot can trip vLLM's memory profiling.
- Its only docker call is a fixed, read-only `docker ps`; it **never** changes
  a container.
- Every action is one stderr line (the unit's journal): lane, need/avail,
  `cleared` / `skipped:<reason>` / `rate-limited` / `deferred:lane-starting` /
  `ignored:stale`.

## Verbs

- `lobes watcher run [--once] [--poll S] [--apply]` — the loop (the unit's
  ExecStart, which passes `--apply`). Without `--apply` it is a dry run: it logs
  `would-clear` and changes nothing.
- `lobes watcher install [--system] [--apply]` — WRITE, dry-run by default.
  The default is a **user** unit (`~/.config/systemd/user/lobes-watcher.service`)
  and it REQUIRES linger (`sudo loginctl enable-linger $USER`); `--system`
  writes `/etc/systemd/system/lobes-watcher.service` with `User=<you>` via
  `sudo -n` (never prompts). Every written file is recorded in
  `<deployment>/.lobes-watcher.json`.
- `lobes watcher uninstall [--apply]` — WRITE, dry-run by default; stops and
  disables the unit and removes exactly the files the manifest lists.
- `lobes watcher status` — read-only: installed, active, linger, last clear.

## The six lane-safety features (issues #304, #307, #308, #309)

For operators and agents. Each has an off value in the deployment `.env`
(`lobes/templates/fleet/env.example`, "Lane safety"); the Thor is code-only
during this delivery, so every Thor behaviour is DECLARED/UNVALIDATED (#108).

- **Boot hold** (`LOBES_BOOT_DELAY_S`, `_BOOT_ORDER`, `_BOOT_STAGGER_S`;
  off `LOBES_BOOT_DELAY_S=0`): each lane waits for host uptime, then a
  per-lane stagger, so a reboot does not race every lane for memory.
- **Compile cache** (`LOBES_COMPILE_CACHE_DIR`, `LOBES_VLLM_CACHE_ROOT`;
  off `LOBES_VLLM_CACHE_ROOT=/root/.cache/vllm`): vLLM's compiled kernels
  persist per lane on a host bind mount. Verified on the nightly and v0.31.0.
  FlashInfer's JIT cache gets its own bind, `<lane>-flashinfer` at
  `/cache/flashinfer` (`LOBES_FLASHINFER_WORKSPACE_BASE`; off `/root`).
- **Crash backoff and memory gate** (`LOBES_START_MAX`, `_START_WINDOW_S`,
  `LOBES_MEM_GATE`, `_MEM_GATE_TIMEOUT_S`; off `LOBES_START_MAX=0`,
  `LOBES_MEM_GATE=0`): a lane holds after repeated starts, and waits for free
  memory before starting. Clear a hold with `lobes up <role> --apply`.
- **Cache clear, grant, watcher**: lifecycle verbs clear the page cache when a
  passwordless rule is granted (never prompts, never fails the verb); `lobes
  watcher install` does it for a gated lane. `lobes doctor` reports
  `drop_caches_grant_missing`, `watcher_inactive`, `lane_state_writable` (a
  root-owned `logs/lane-state/` blocks counter resets) and `logwrap_stale`
  (`lobes doctor --refresh-logwrap --apply`).
- **Thermal shedding** (`LOBES_THERMAL_ZONES`, `_SHED_C`, `_RESUME_C`; off:
  empty): a 429 with `X-Lobes-Shed-Signal: thermal`. The compose passes the
  keys to the gateway (#311); the latch advances on a request or `GET /status`;
  Spark bands come from #304's batch-job governor, not a serving measurement.
- **Benchmark window** (`lobes benchmark --lock`, opt-in; plain `benchmark`
  is read-only and records `locked: false`, reason `not_requested`): locked
  clocks and `host.conditions` on single-model and `--all-lobes` results only (#312);
  the GB10 has no supported clock lock, so the Spark runs unlocked. The machine
  CLI verbs ship in dgx-spark-cli 0.9.1, jetson-thor-cli 0.6.1 and
  jetson-orin-cli 0.7.1 (`lobes-cli[spark|thor|orin]`).

- **Graded thermal governor** (`lobes governor run --container NAME`;
  dry-run unless `--apply`): the hottest thermal zone steps the container's
  CPU cap 16 / 12 / 8 / 4 at 84 / 88 / 91 C, pauses at 93.5 C and resumes
  below 86 C at 4 cpus (3 s poll, no root; `--bands`, `--pause-c`,
  `--resume-c` change the numbers). It resumes, and on SIGINT/SIGTERM
  unpauses, ONLY a pause it made itself, and restores the top cap on exit. One
  log line per band change goes to `<deployment>/logs/governor.log`
  (`--log` / `$LOBES_GOVERNOR_LOG`). History: the bash `governor2` (same
  bands) was retired 2026-10-14 after the CPU-quota step was blamed for two
  `cudaErrorNotPermitted` exits in a quantization job; that blame was later
  marked unproven (#304), and the pause-only governor that replaced it also
  resumed pauses it had not made. 2026-10-17 (#310 t3) measured the quota step
  (`--cpus` on a live container) on a RUNNING vLLM 0.31.0 container stepping 16/12/8/4/12/16 under
  load: 432/432 requests OK, 0 restarts, 0 CUDA errors
  (`docs/evidence/2026-10-17-verify-cpucap-running-vllm-spark.txt`). That
  covers a serving container; the quantization-job failure was never
  reproduced either way.

The live Spark acceptance under sustained load has not run (issue #313).
Docs: `docs/operating-a-deployment.md`, `docs/measuring-lane-performance.md`,
`docs/gateway-fleet.md`, `docs/machine-profiles.md`.

This is the first host unit lobes ships. `lobes init` never copies its unit
template into a deployment dir. Contract: `docs/contracts/lane-safety-runtime.md`
sections 4 and 5.
"""

_MESH = """\
# lobes mesh — the mesh-brain join

A home fleet of `lobes`-run boxes forms ONE mesh brain: every member holds
the same replicated roster, learned by gossip-style announce/heartbeat — no
hub, no elected leader, no per-pair config. This is the current, documented
answer to cross-box reachability, replacing the retired hand-typed
`<PREFIX>_PEER_*` family (`lobes explain gateway`'s "Retired" section;
`lobes explain shapes`' matching section).

## Joining

`LOBES_MESH_KEY` is ONE shared fleet-wide join key (a SECRET — mint once,
never commit it). `LOBES_MESH_NAME` is REQUIRED alongside it — an
operator-typed short name, never derived from the hostname — and is both the
approval-ledger key and the `{role}-{machine-name}` suffix source for a
divergent lane. `LOBES_MESH_SEEDS` is typed ONCE, on the box that is
joining: the comma-separated origins of at least one existing member; after
the first successful keyless `GET /mesh/detect` the roster propagates every
other member, so an established member needs no seeds. `GATEWAY_SELF_ORIGIN`
(operator-typed, never derived) is REQUIRED on every member.

## Key alone admits; the ledger only restricts

Presenting the correct `LOBES_MESH_KEY` is sufficient to join and announce.
The persisted approval ledger (`LOBES_MESH_LEDGER_PATH`, inside the mounted
`LOBES_MESH_DIR` — `chown 10001 <dir>` before enabling, since Docker creates
it root-owned on first recreate) is a RESTRICTION on top of that default,
never a second gate: `lobes mesh approve <name> [--for <duration>]` records
a timed-or-permanent approval, `lobes mesh revoke <name>` removes one, and a
LAPSED OR REVOKED name is refused — an UNLISTED name still joins on the key
alone. Heartbeats run every `LOBES_MESH_HEARTBEAT_S` (default 60); a member
missing `LOBES_MESH_MISSED_MAX` (default 3) consecutive heartbeats is
dropped. `lobes mesh status` is the read-only roster view; `request` /
`approve` / `revoke` are the write verbs, dry-run by default.

## Trust-but-verify, then auto-wired proxying

Each member announces its roles with a fingerprint (served id, quantization,
max context, runtime) and a capacity, but an announcement is never trusted
on arrival: the receiving side probes the announcer's own `GET /capabilities`
and compares fingerprints. An unverified member's roles receive nothing and
show an `unverified_reason`. Verified members whose fingerprint for a role
AGREES form one plain pool; a member that DISAGREES is exposed only under
`{role}-{machine-name}`, and the plain raw checkpoint id 404s on a box with
any divergent lane, listing every divergent name. A role a member LACKS is
auto-wired to whichever verified member announces it — `hand` included, no
never-proxied carve-out on this path — with no per-role config to type;
`GET /v1/realtime` is the one route NEVER proxied mesh-wide. Every forward is
single hop (`X-Lobes-Proxied` arriving twice refuses `508 proxy_loop`) and
carries `X-Lobes-Mesh-Member: <name>`. A role can be announced `private` to
stay off the mesh's auto-wiring entirely.

## Member lanes: `{role}-{member}` (VALIDATED for cortex, 2026-10-06)

Every verified member that serves a role is addressable by name as
`model={role}-{member}` (e.g. `cortex-spark2`) — agreeing members as well as
disagreeing ones. A peer's name forwards exactly once to that member, which
serves it locally and never re-balances it. This box's OWN name is served by
its local lane (429 `server_busy` under pressure, like the plain role) and
never forwarded. A member announced but not yet probed answers `503
role_unverified` + `Retry-After: 5`; an unknown member 404s
`model_not_found`. `stt`/`tts`/`innereye` take no member suffix, `GET
/v1/realtime` is never forwarded, and a role announced `private` has no
lanes. `GET /v1/models` lists every routable lane id and `GET /capabilities`
carries a per-role `member_lanes` list. Plain `cortex` does NOT yet spread
load across members (a parked follow-up). VALIDATED live for cortex on
spark/spark2/Thor (docs/evidence/2026-10-06-accept-mesh-member-lanes.txt); the pressure
429, the pending 503 and non-cortex lanes are unit-tested only.

## The boot-window status (MEASURED 2026-09-12)

A member the roster has announced but never yet probed carries
`"probed": false` and `unverified_reason: "not_yet_probed"` on `GET
/mesh/roster` — `None` only after a clean probe, distinct from a probe that
RAN and disagreed. A request for a role only such a member hosts answers
`503` instead of `404`: `error.type`/`error.code` `role_unverified`,
`error.hosted_by` naming the pending origin, `Retry-After: 5`
(`BACKEND_UNAVAILABLE_RETRY_AFTER_SECONDS`), and
`X-Lobes-Mesh-Member`/`X-Lobes-Mesh-Origin`/`X-Lobes-Mesh-Role`/
`X-Lobes-Mesh-Unverified: true` — retryable, the same discipline as
`backend_unavailable`/`server_busy`. A member whose probe ran and disagreed
on fingerprint, and an empty roster, both keep the plain `404
role_infeasible` with no `hosted_by`; a raw checkpoint id announced only by a
never-probed member follows the SAME `role_unverified` rule. The heartbeat
loop's first pass runs immediately at thread start (not a full
`LOBES_MESH_HEARTBEAT_S` later), and an inbound announce or a seed-discovered
member wakes an immediate, single-flight, loop-thread verification pass
instead of waiting for the next periodic tick.

`GET /capabilities` sources `hosted_by`/`ready`/`proxied` for a
mesh-provided role from this same verified roster: `proxied: true` whenever
the role is auto-wired to a peer; `ready` is that peer's own per-role
`ready` bit as captured at probe time (refreshed each pass, up to one
heartbeat stale); `hosted_by` names the peer's origin ONLY when the role has
exactly one plain (agreeing-fingerprint) origin — a `members` list of
origins takes its place, with `hosted_by` omitted, when the role is pooled
across more than one. `context` and `model` are the serving peer's own
advertised values from the same probe (a pool publishes each only when every
member agrees). With no mesh configured, `/capabilities` stays
byte-identical to today.

## The consumer-only shape

`lobes init --shape gateway-only` hosts NOTHING locally (`hosts = []`) and
answers every role purely from the mesh. See `lobes explain shapes` and
`docs/machine-profiles.md`.

## doctor findings

`peer_family_retired` (a deployment still setting a retired
`<PREFIX>_PEER_*` key — delete it, declare the mesh instead),
`mesh_key_shell_mismatch` (the invoking shell's `LOBES_MESH_KEY` disagrees
with the deployed `.env`), `passthrough_missing` (a `.env` mesh key with no
matching compose passthrough line).

## Rotating the key

Rotating `LOBES_MESH_KEY` is a FLEET-WIDE RESTART, not a per-pair credential
swap — every member gets the same new value, then every member's gateway
restarts. See `docs/secret-rotation.md#mesh-join-key`.

## Implementation status

The contract above is what this repo's docs, `lobes explain`, and `lobes
doctor` now hold operators to. The code-level removal of the retired peer
family is done (t14): the gateway no longer parses any of the retired peer
keys, and the replica-pool dispatch path reads the mesh roster as its
candidate source instead. **No mesh behaviour above has been
live-validated** — every one of it is
DECLARED/UNVALIDATED (#108) until an acceptance transcript for the actual
join/heartbeat/approve/verify/pool/auto-proxy cutover lands under
`docs/evidence/`.

See `docs/gateway-fleet.md#the-mesh-brain-join-opt-in-every-member-is-the-brain`
(the deep reference), `docs/deployment-shapes.md`, `lobes explain gateway`,
`lobes explain shapes`, and `lobes/cli/_commands/mesh.py`.
"""

_LOCK = """\
# lobes lock — the committed deployment lock and the variation catalog

A box's real serving contract is the compose files, overrides and Dockerfiles
it *actually runs*, not the packaged templates it was scaffolded from. The
**deployment lock** (`deployment.lock.toml`) captures that as a committed
artifact; `deployments/<id>/` publishes it so someone else can adopt it;
`lobes init --from-lock` restores it; `lobes doctor` reports `lock_drift`
when the deployment stops matching.

Motivating incident, on the record: on 2026-08-25 the Spark's compose was
found hand-edited with the DSpark `--speculative-config` while the Thor's
equalled the template — only a live diff revealed it, and the Spark could not
be safely re-scaffolded (see the "Deploy record" section of
`docs/evidence/2026-08-25-accept-cortex-replica-pool-spark-thor.txt`, and
issue #214).

## What the lock records

`deployment.lock.toml` — TOML, deliberately NOT env-shaped (the repo's
positional gitignore rule ignores a `.env` SUFFIX and allows a `.env.`
PREFIX, so an env-shaped committed file is exactly where a real `.env` would
get pasted and half-blanked).

- `[variation]` — the variation id (machine type or setup, NEVER a hostname),
  plus the profile, shape, `lobes_version` and an optional `evidence` path.
- `[env]` — an **ALLOWLIST** of rendered knob keys, derived from
  `lobes/profiles/render.py`'s own tables, never a denylist-redacted copy of
  a deployed `.env`. A credential is not a `RoleProfile` field, so it cannot
  enter. Two exclusions narrow it further: `COMPOSE_PROFILES` (operator-typed)
  and any `_URL`-suffixed key (wiring, retargetable by hand).
- `[files]` — filename to `sha256:<hex>` digest. A digest, never content.

## Restoring

```bash
lobes init --from-lock deployments/<id>            # dry run (default)
lobes init --from-lock deployments/<id> --apply    # writes
```

`--from-lock` is a distinct SOURCE, not a fourth renderer input: it bypasses
profile/shape resolution entirely (and is refused alongside `--single`,
`--audio`, `--profile`, `--shape`), which is what makes a restore
byte-identical to what the box RAN, hand edits included.

- `.env` stays **merge-only**: existing lines are never rewritten, only
  missing locked knobs are appended. No secret is restorable from a lock.
- A machine-type mismatch **refuses** (an UNKNOWN card counts as a mismatch),
  because bypassing resolution also bypasses the card's csv-vs-devices
  GPU-access correction. The override is its own flag,
  `--allow-variation-mismatch`, never `--force`.
- Generated overlays the lock does not name are removed; an operator's own
  `docker-compose.override.yml` never is.

## Drift

`lobes doctor` adds `lock_drift`: no lock present means no finding at all;
a match passes as `info`; a divergence warns and names the SPECIFIC differing
files and locked keys. It is read-only — `doctor --fix` never touches it, so
the never-rewrite-an-existing-`.env`-line convention is unchanged. `lobes
switch` warns whenever a lock is present, since it writes `.env`.

## Honesty — what is NOT validated (#108)

- **No real box has been captured.** `deployments/` ships a README and a
  template and ZERO variations; the contract is exercised against fixtures.
- **There is no capture verb.** `capture_lock` / `build_lock` / `write_lock`
  are a library (`lobes/runtime/_lock.py`) with no CLI caller — "re-capture
  the lock" means calling it, not running a command.
- **Serve-after-restore is unmeasured.** Byte-identical files plus a
  merge-only `.env` is an argument, not a measurement; no box has been
  restored and then served.
- **A restored FRESH box is not yet servable:** the fleet compose bind-mounts
  `mg-logwrap.sh` and the tool-parser plugin, which are packaged SCAFFOLD
  files, so a lock naming only compose + Dockerfiles restores an incomplete
  deployment.
- **The buildability preflight is offline and warn-only** — it warns on a
  `.devN` or missing `MODEL_GEAR_VERSION` pin, and cannot prove a wheel
  uninstallable; the raising path needs an index query nothing wires.
- Four implementation deviations are recorded and remain PROPOSED, not
  approved.

## See also

- `docs/deployment-lock.md` — the deep reference (audiences, the three costs,
  every success signal and the broken input it fails on, the full
  unvalidated list)
- `deployments/README.md` — the catalog layout and info-file contract
- `docs/secret-rotation.md` — leak recovery
- `lobes explain shapes` / `lobes explain profiles` — the orthogonal axes
"""

_ROLLOUT = """\
# lobes rollout — gradual mesh upgrade

**DECLARED/UNVALIDATED (#108).** Implemented and unit-tested with injected
transports; no live rollout has run. The live acceptance (plan task t20) will
land under `docs/evidence/`.

`lobes rollout` upgrades the `lobes-cli` release across the mesh's resident
boxes one wave at a time (canary first, this box last), verifies each member
through the mesh, and stops on the first regression. Write verbs are dry-run
unless `--apply`.

## Verbs

- `lobes rollout plan <version>` — read-only (exit 0): waves, skips (guest,
  current, offline, downgrade), gateway-env drift, lock-affected members.
  Flags: `--canary`, `--wave-size`, `--allow-downgrade`, `--template`,
  `--local`, `--port`, `--compose-dir`, `--json`. It does NOT run preflight.
- `lobes rollout apply <version> [--apply] [--patch-drift] [--allow-window]`
  — refuse on drift, preflight the release in the gateway base image (pip,
  retried with backoff for CDN lag), then per member: lock, window check, back
  up `.env`, install the CLI, repin `MODEL_GEAR_VERSION`, tag the running
  gateway image, rebuild the gateway, wait for health, verify through that
  member's gateway. Never rolls back by itself.
- `lobes rollout status [--target V]` — read-only journal projection and
  resume point. A re-run of `apply` resumes from the journal.
- `lobes rollout rollback --member M [--apply]` — restore `.env` and the
  previous gateway image from the journal.

Exit codes: `0` complete or incomplete; `1` drift refused or user error;
`2` preflight failed or the rollout halted (names member, check, rollback).

## Boundary

It touches only the CLI install, the `MODEL_GEAR_VERSION` pin, an `.env`
backup, the gateway image, the member lock, the journal, `residents.toml` and
(`--patch-drift`) `docker-compose.override.yml`. Never lane images,
checkpoints, shapes, profiles, `lobes init` or `up` of any lane but the
gateway (`tests/test_rollout_boundary.py`).

## Residents, export, site

- `residents.toml` (deployment dir): `[resident.<name>]` / `[guest.<name>]`
  with `ssh`, `user`, `port`, `lobes_path`, `gateway_key`; missing fields are
  `needs_you`. `lobes mesh resident add <name> [--apply]` promotes a verified
  roster member. `lobes doctor` adds `new_mesh_member`,
  `resident_field_missing`, `gateway_open`.
- `lobes lobe export <role>... --member M [--out DIR] [--apply]` — describe a
  lobe's Dockerfile, inputs and compose service (or image + `docker run`);
  read-only toward the member. Image-only lobes are described, not rebuilt.
- `lobes site [--apply]` — local read-only page and `/api/mesh`,
  `/api/rollout`, `/api/residents`, `/api/lobe-export` on
  `127.0.0.1:9490` (unauthenticated). `lobes site install --apply` keeps it
  up across reboots as a systemd user unit (`Restart=always`, linger
  required); `uninstall --apply` / `status`.

## Known limits

- Drift is checked against this CLI's template unless `--template`.
- `residents.toml` has no deploy-dir field (members assumed at `$HOME/.lobes`).
- The site reads split brains (TensorFold `TF_<X>_WORLD`/`TF_<X>_RANK`) and
  the hub (a running `lobes-cloudflared`) from each resident's containers
  over ssh, cached 120 s; a member it cannot read is unknown. Peer memory
  comes only from that member's own `/health`. Not yet run on the live mesh.

## See also

- `docs/rollout.md` — the deep reference, with the 2026-11-09 before-state
- `lobes explain mesh` / `lobes explain lock` / `lobes explain doctor`
"""

ENTRIES: dict[tuple[str, ...], str] = {
    (): _ROOT,
    ("lobes",): _ROOT,
    ("lobes-cli",): _ROOT,
    ("model",): _ROOT,  # back-compat alias (deprecated command name)
    ("model-gear",): _ROOT,  # back-compat alias (deprecated dist/repo name)
    ("switch",): _SWITCH,
    ("tuning",): _TUNING,
    ("purpose",): _TUNING,
    ("machine",): _TUNING,
    ("profiles",): _PROFILES,
    ("profile",): _PROFILES,
    ("shapes",): _SHAPES,
    ("shape",): _SHAPES,
    ("serve",): _SERVE,
    ("stop",): _SERVE,
    ("fleet",): _FLEET,
    ("gateway",): _GATEWAY,
    ("tunnel",): _TUNNEL,
    ("status",): _STATUS,
    ("assess",): _ASSESS,
    ("benchmark",): _BENCHMARK,
    ("init",): _INIT,
    ("backend",): _BACKEND,
    ("models",): _MODELS,
    ("whoami",): _WHOAMI,
    ("learn",): _LEARN,
    ("explain",): _EXPLAIN,
    ("overview",): _OVERVIEW,
    ("doctor",): _DOCTOR,
    ("embeddings",): _EMBEDDINGS,
    ("embedding",): _EMBEDDINGS,
    ("rerank",): _RERANK,
    ("score",): _SCORE,
    ("realtime",): _REALTIME,
    ("audio",): _REALTIME,
    ("transcribe",): _STT,
    ("stt",): _STT,
    ("parakeet",): _STT,
    ("speak",): _TTS,
    ("tts",): _TTS,
    ("chatterbox",): _TTS,
    ("api",): _API,
    ("openai",): _API,
    ("roles",): _ROLES,
    ("colleague",): _ROLES,
    ("colleague-stack",): _ROLES,
    ("capabilities",): _ROLES,
    ("lock",): _LOCK,
    ("deployment-lock",): _LOCK,
    ("variations",): _LOCK,
    ("rollout",): _ROLLOUT,
    ("fleet-rollout",): _ROLLOUT,
    ("lanes",): _LANES,
    ("decider",): _DECIDER,
    ("systemone",): _DECIDER,
    ("lane",): _LANES,
    ("specialist-lanes",): _LANES,
    ("mesh",): _MESH,
    ("mesh-brain",): _MESH,
    ("mesh-join",): _MESH,
    ("stt-lanes",): _STT_LANES,
    ("stt-he",): _STT_LANES,
    ("stt-en",): _STT_LANES,
    ("watcher",): _WATCHER,
    ("lane-safety",): _WATCHER,
}
