# Fleet: the cortex + senses roles behind one OpenAI gateway

The **fleet** runs the always-warm Qwen 27B generate primary — the Colleague
**`cortex`** role — and the Gemma 4 12B multimodal gear — the **`senses`**
role — as a **default-on duo**, plus two tiny co-resident **embedding**
(`embedder`) and **reranker** (`reranker`) gears, behind a single stdlib
OpenAI-compatible gateway, managed by lobes as Docker containers. Together with
the opt-in audio overlay's `stt`/`tts` roles, `muse` (the opt-in-hosted
creative/ideation lobe, Gemma 4 31B NVFP4 — **currently DORMANT/unhosted
mesh-wide**, see [`docs/colleague-stack.md`](colleague-stack.md) for the
callout), and `worker` (the opt-in-hosted fast ground-work DOER, Qwen3.6
35B-A3B — thor-worker-lobe plan, its hosting shape forthcoming) — these are
the NINE first-class Colleague-facing roles (issue #81) — see
[`docs/colleague-stack.md`](colleague-stack.md) for the full role contract
(`lobes capabilities`, `GET /capabilities`, `lobes up <role>`, `lobes
measure`). This doc covers the fleet's Docker topology, tuning, and memory
budget; the role contract lives in that sibling doc.

The fleet is an alternative to the bare single-model deployment — scaffold it
with `lobes init --fleet` (the single-model `lobes init` is unchanged and
remains the default). The gateway routes by **task family** (generate / embed
/ score / rerank) and by **capability-tier alias** (`main` / `minor` /
`multimodal` / `worker` / `muse`, with back-compat aliases `hard` / `cheap` /
`normal`, and the Colleague-role aliases `cortex` / `senses` layered on top
of `main` / `multimodal` — `muse`'s and `worker`'s role names ARE their
tier/backend names); the 4B `minor`, the legacy 14B, the 35B-A3B `worker`,
and the 31B `muse` are opt-in (see "Generate-lane tier aliases").

## Why

The single-model deployment serves one model on `:8000` and `lobes switch` swaps
it (freeing the prior model). The fleet instead puts a stable OpenAI endpoint in
front of the primary, so:

- existing clients (the acp `vllm-local` provider, `curl`, …) point at `:8000`
  and keep working — an unknown/missing `model` defaults to the primary;
- the gateway can route additional models by name and fail over **if** a second
  backend is wired up;
- the same front fans `/v1/audio/*` out to the audio overlay (`--audio`).

On the DGX Spark (GB10, 128 GB unified memory) the primary (`cortex`) — a
hybrid-Mamba **27B** — now serves its **full 128K native context at util
0.30**, co-resident with the default-on Gemma 4 12B multimodal gear
(`senses`), which is trimmed to **32K at util 0.14**, as the fleet's
"always-on duo" (retuned 2026-07-02 — see "Memory" below). An earlier
iteration of the same duo ran `cortex` trimmed to 64K so `senses` could hold
its full native 128K instead; the current default flips that trade-off in
`cortex`'s favor (see [`docs/colleague-stack.md`](colleague-stack.md#migration-before--after)
for the full before→after migration table, including the legacy single-model
scaffold's 256K). Serving `cortex` **solo** (no multimodal gear) restores its
load-tested full-256K/util-0.6 headroom (~75 GiB). The prior co-resident dense
**24B** Mistral *generate-fallback* was removed (two ~30B NVFP4 models do not
co-fit a shared GB10 — see "Live validation findings" below, which predates
the Gemma duo and describes a different pairing: two ~30B-class dense/MoE
models, not the current 27B+12B duo); Mistral stays a selectable catalog
candidate (`lobes overview --list`) and the opt-in fallback example.

## Topology

```text
client / acp ──:8000──▶ model-gear-gateway   (python -m lobes.gateway)
                          │  route by `model` / task family / tier alias
                          ├──▶ model-gear-vllm-primary    :8000  generate main tier (→ failover if a fallback is wired)
                          ├──▶ model-gear-vllm-multimodal :8000  generate multimodal tier (vision+audio)
                          ├──▶ model-gear-vllm-embed      :8000  embed (/v1/embeddings)
                          └──▶ model-gear-vllm-rerank     :8000  score/rerank (/v1/rerank, /v1/score)
```

Five containers by default, all `restart: unless-stopped`:

| Container | Role | Host port |
|---|---|---|
| `model-gear-gateway` | stdlib reverse proxy (the single OpenAI front) | `${VLLM_PORT:-8000}` |
| `model-gear-vllm-primary` | generate `main` tier (default: `sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP`) | internal only |
| `model-gear-vllm-multimodal` | generate `multimodal` tier (`coolthor/gemma-4-12B-it-NVFP4A16`, vision+audio, native MTP) | internal only |
| `model-gear-vllm-embed` | embedding gear (`Qwen/Qwen3-Embedding-0.6B`, `/v1/embeddings`) | internal only |
| `model-gear-vllm-rerank` | reranker gear (`Qwen/Qwen3-Reranker-0.6B`, `/v1/rerank` + `/v1/score`) | internal only |

The backends are reachable only on the compose network (`http://vllm-primary:8000`,
`vllm-embed:8000`, `vllm-rerank:8000`); only the gateway is published to the host. The
gateway needs no Docker socket access — compose owns the lifecycle; the gateway
only routes.

Each vLLM gear runs through `mg-logwrap` so its output (and any crash trace)
persists to per-boot files under the host log dir and **survives restart/recreate** —
read them with `lobes logs {primary,embed,rerank}` even after a container is gone.
See [docs/durable-logs.md](durable-logs.md) (issue #50).

### Engine: one vLLM nightly across the default fleet

Since the fleet-wide nightly-unification migration
(`docs/vllm-nightly-migration.md` §4–§8), the four default-on gears —
`vllm-primary`, `vllm-embed`, and `vllm-rerank` pin the **same** vLLM nightly
digest
(`vllm/vllm-openai@sha256:3fb023cc987cc7c2bca7ca14c1e0aff5ae06bd9431bf07773731ce7e8a682460`,
the official `v0.31.0-ubuntu2404` release index, #310) — moved from the
`0.26.1rc1.dev942+g5a4c8d992` nightly
(`sha256:8bd082c274fae025b7079498fe1da65182ba1d4c2188c0f5a68c1042c38c3695`),
which the qwen3.8-cortex-upgrade plan (t5) had bumped from the earlier
`sha256:7c5a10e9a8b3c8642f4d0463a41215176c0dd834b4f0967287c7e3e517cf1be9`
(`0.23.1rc1.dev672`) pin, the same bump that flipped `PRIMARY_MODEL` to
`unsloth/Qwen3.8-27B-NVFP4`. See
`docs/vllm-nightly-migration.md` §9 and
`docs/evidence/2026-08-19-spike-qwen3.8-official-nightly-spark.txt`.
**Deliberate exception:** the Gemma lanes (`vllm-multimodal`, the opt-in
`vllm-multimodal-coder`, and dormant `vllm-muse`) build via
`Dockerfile.vllm-gemma4`, whose `FROM` stays pinned to the **earlier**
`sha256:7c5a10e9…` (`0.23.1rc1.dev672`) base — an operator decision of the
2026-08-19 Spark-only rollout (the Spark hosts no Gemma lane; bumping the
Gemma base would widen the blast radius to the Orin's `senses` with no
validation behind it, and a test regression-guards the old pin). The Gemma
lanes are therefore NOT covered by the 0.26.1 new-image validation; a same-engine
27B-vs-12B comparison (`docs/vllm-nightly-migration.md` §6) is no longer
confounded by engine version.

**Opt-in gears still pin the pre-migration NGC image.** `vllm-minor` (4B) and
`vllm-middle` (legacy 14B) — both gated behind `COMPOSE_PROFILES`, neither
default-on — still pin `nvcr.io/nvidia/vllm:26.04-py3` (vLLM `0.19.0+nv26.04`).
Migrating them is devague plan task **t8**, explicitly **parked** as a
trailing follow-up (depends on t5; per its acceptance criteria, "if a gear
cannot serve on nightly its residual is documented, not silently dropped").
Until t8 lands, activating `minor` or `middle` runs two engines side by side
(nightly for the default gears, NGC 26.04 for the opt-in ones) — each gear is
independent so this is functionally fine, just worth knowing when diagnosing
version-specific behavior. This split lives in the **templates**
(`lobes/templates/fleet/`); a live redeploy (`lobes fleet up --apply`) is what
actually activates a template change on a running fleet.

### Adding a fallback

The gateway adds a second backend **only** when `FALLBACK_URL` or
`FALLBACK_SERVED_NAME` is set. To add a warm fallback: define a `vllm-fallback`
service in the fleet compose (mirror `vllm-primary` with the fallback's model /
quantization / tokenizer / tool-parser), set `FALLBACK_URL` +
`FALLBACK_SERVED_NAME` on the gateway, and **drop both
`*_GPU_MEM_UTIL` values** so they sum well under 1.0. The archived dense Mistral
fallback config is in git history and
[`docs/mistral-small-3.2-24b-nvfp4.md`](mistral-small-3.2-24b-nvfp4.md).

### Minor co-resident companion (opt-in)

The fleet compose also ships a `vllm-minor` service under `profiles: [minor]` —
a small 4B bf16 companion generate model that co-resides with the primary.
Activate it by setting `COMPOSE_PROFILES=minor` in `.env` or passing
`--profile minor` to `docker compose`. The gateway routes requests for
`model: Qwen/Qwen3.5-4B` to this backend only when `MINOR_BASE_URL` and
`MINOR_SERVED_NAME` are set in the gateway's environment; the defaults are empty,
so the gateway ignores the minor backend unless the operator explicitly opts in.

At `VLLM_MINOR_GPU_MEM_UTIL=0.10` (~13 GiB) the 4B model co-resides alongside
the 27B primary (~75 GiB) within the 128 GB GB10 budget, with the two ~0.6B
gears (util 0.06 each) also co-resident. See
[`docs/qwen3.5-4b-minor.md`](qwen3.5-4b-minor.md) for governance, the
minor-lobe verbs (`lobes run minor`, `lobes route`, `lobes eval minor`), and
serving details.

### Generate-lane tier aliases

The gateway supports five capability-tier **aliases** for the generate lane.
Callers send `model=main|minor|multimodal|worker|muse` (or the back-compat
aliases `hard|cheap|normal`) instead of a full model id; the gateway resolves
to the appropriate warm backend (ascending capability order:
`minor` < `multimodal` < `worker` < `muse` < `main`):

| Alias | Back-compat alias | Role | Checkpoint | Notes |
|---|---|---|---|---|
| `main` | `hard` | `primary` | `sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP` | full text capability; default-on |
| `minor` | `cheap` | `minor` | `Qwen/Qwen3.5-4B` | fast, small-brain; opt-in (`--profile minor`) |
| `multimodal` | `normal` | `multimodal` | `coolthor/gemma-4-12B-it-NVFP4A16` | text+image+audio, native MTP; default-on |
| `worker` | — | `worker` | `unsloth/Qwen3.6-35B-A3B-NVFP4` | fast ground-work DOER, MoE ~3B active/token, self-hosted MTP draft, MULTIMODAL image+video intake (the eighth Colleague role); opt-in hosting — served only by a worker-hosting shape (`thor-worker`, forthcoming), never by the default fleet. DECLARED, not yet live-booted. **Inverted feasibility default** (below): unwired ⇒ 404 `role_infeasible`, never an upward fallback |
| `muse` | — | `muse` | `nvidia/Gemma-4-31B-IT-NVFP4` | creative/ideation lobe (the seventh Colleague role); opt-in hosting — served only by a muse-hosting shape (`thor-muse`), never by the default fleet. **Currently DORMANT/unhosted mesh-wide** — no box declares `thor-muse`. DECLARED, budget measured but the acceptance run never landed. **Inverted feasibility default** (below): unwired ⇒ 404 `role_infeasible`, never an upward fallback |
| `multimodal-coder` | — | `candidate` (opt-in) | `sakamakismile/gemma-4-12B-coder-fable5-composer2.5-MTP-NVFP4` | coding-strong; opt-in `--profile multimodal-coder`, reachable via its own alias once wired (not a tier) |

**Colleague-role aliases (issue #81):** `model=cortex` and `model=senses` are
additional aliases for `main`/`hard` and `multimodal`/`normal` respectively —
same backends, same fallback contract, just the Colleague-facing role name
(`cortex` = the reasoning/decision authority, `senses` = perception/intake).
`model=muse` and `model=worker` are role names that ARE their own tier and
backend name — no extra alias layer, for either. `minor` has no role-name
alias — it is not one of the
nine first-class
Colleague roles; it is the servable floor under pressure (an explicit `minor`
request is always served, while full tiers are shed — see "Pressure policy and
busy backpressure" below). See [`docs/colleague-stack.md`](colleague-stack.md)
for the full nine-role contract
(`cortex`/`senses`/`muse`/`worker`/`hand`/`embedder`/`reranker`/`stt`/`tts`),
their `responsibilities`/`forbidden_responsibilities`, and `GET /capabilities`.

**Fallback contract:** when a tier's own backend is absent, the alias falls back
**upward** to the nearest available generate tier. `minor`→primary when the minor
gear is not started; `main` always resolves to the primary (which is always warm).
`multimodal` falls back to `main` if the multimodal gear is not wired. Pooling gears
(`embed` / `rerank`) are never reached via tier aliases — they are
task-family-routed, not tier-routed. **`muse` and `worker` are the deliberate
exception — the inverted feasibility default (`OPT_IN_BACKENDS` in
`lobes/gateway/_config.py`, `frozenset({"muse", "worker"})`):** with
`MUSE_FEASIBLE`/`WORKER_FEASIBLE` unset, each is feasible only when its
backend is actually WIRED (`MUSE_BASE_URL`/`WORKER_BASE_URL` set by its
hosting shape's render), so on every pre-muse/pre-worker or stale `.env` a
`model=muse` or `model=worker` request gets an honest `404 role_infeasible` —
naming the mesh member that hosts it when the mesh-brain join (below) has
verified one, or referable/proxyable via the retired
retired peer-origin/peer-proxy/peer-api-key family on a deployment
that has not yet moved to the mesh — instead of silently upward-falling-back
to `cortex`.
Serving a creative-lobe or ground-work request with the reasoning primary and
telling no one is exactly the half-honest substitution #92 forbids; a
default-feasible `muse`/`worker` would have done that on every deployment
scaffolded before each role existed. An explicit truthy/falsy
`MUSE_FEASIBLE`/`WORKER_FEASIBLE` always wins over this default. **As of this
writing no box in the mesh wires `MUSE_BASE_URL`** — `muse` is dormant, not
merely unwired-by-default — while `worker`'s backend wiring is shipped but
its hosting shape (`thor-worker`) and compose service are still forthcoming
(task t4/t7), so `model=worker` also 404s `role_infeasible` everywhere today.

The `minor` (4B) backend and the legacy `middle` (14B) backend are opt-in compose
profiles (`--profile minor` / `--profile middle`). Uncomment their `*_BASE_URL` in
`.env` after activating. Both still run the pre-migration NGC image (26.04-py3 /
vLLM 0.19.0) — see "Engine" above; migrating them to nightly is the parked task
t8. See [`docs/qwen3-14b-nvfp4.md`](qwen3-14b-nvfp4.md) for the legacy 14B
serving details and [`docs/gemma-4-12b-nvfp4.md`](gemma-4-12b-nvfp4.md) for the
multimodal gear.

**Caller migration example:** switch from a hardcoded model id to a tier alias
with no other change:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="ignored")

# Before — hardcoded model id (breaks if the primary is swapped)
response = client.chat.completions.create(
    model="sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP",
    messages=[{"role": "user", "content": "Summarise this PR in one sentence."}],
)

# After — tier alias (gateway resolves to the right gear; survives primary swap)
response = client.chat.completions.create(
    model="main",   # or "multimodal" / "minor"
    messages=[{"role": "user", "content": "Summarise this PR in one sentence."}],
)
```

The same swap works with raw `curl`:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "multimodal", "messages": [{"role": "user", "content": "Hello"}]}'
```

**LoRA scope:** LoRA adapter training targets the 4B bf16 `minor` lobe
(`Qwen/Qwen3.5-4B`) — not the 14B or 27B. The 14B NVFP4 and the Gemma 4 12B
multimodal are inference-only; there is no `lobes train` verb.

### Pressure policy and busy backpressure

The gateway enforces a **memory-pressure policy** that **sheds** full-tier
requests when the host is under swap or I/O pressure — instead of silently
degrading them onto a different model. The policy is side-effect-free and purely
computed from `/proc` readings (`lobes.gateway._pressure_policy`).

Under pressure a `main`/`cortex`, `multimodal`/`senses`, `worker`, or `muse`
request is shed with
**HTTP 429 + `Retry-After`** ("busy, retry shortly") — the gateway never
substitutes a cheaper or different-capability model in its place (issue #85).
`worker` and `muse` are each a distinct tier and are shed exactly like
`cortex`/`senses`. An explicit `minor` request is the floor and is **always
served** (served as requested, not a substitution). This replaced the former
degrade-to-minor behaviour: there is no `LOBES_PRESSURE_POLICY` toggle and no
silent downgrade — which makes the old cross-capability substitution (a
`cortex` request answered by Gemma when `minor` was unwired) structurally
impossible.

**Threshold table** (all comparisons are strictly `>` — exactly equal does not trigger):

| Condition | `main` / `multimodal` / `worker` / `muse` request | `minor` request | Mode |
|---|---|---|---|
| swap > 75 % OR iowait > 50 % | **shed → 429 busy** | served | **busy** |
| *(none)* | served as requested | served | warm |

The trigger reuses the existing swap/iowait signal — this is *not* queue-depth
admission control (considered and deferred). The old intermediate swap bands
(`LOBES_SWAP_NO_HARD_THRESHOLD`, `LOBES_SWAP_PREFER_CHEAP_THRESHOLD`,
`LOBES_IOWAIT_NO_HARD_THRESHOLD`) are retained as named env constants for
observability/tuning but no longer impose a tier ceiling.

Each threshold is a named env constant with a `LOBES_*` override:

| Env var | Default |
|---|---|
| `LOBES_SWAP_NO_HARD_THRESHOLD` | 50.0 |
| `LOBES_SWAP_PREFER_CHEAP_THRESHOLD` | 65.0 |
| `LOBES_SWAP_DEGRADED_THRESHOLD` | 75.0 |
| `LOBES_IOWAIT_NO_HARD_THRESHOLD` | 25.0 |
| `LOBES_IOWAIT_DEGRADED_THRESHOLD` | 50.0 |

**The 429 busy response.** A shed request receives:

| Field | Value |
|---|---|
| Status | `429 Too Many Requests` |
| `Retry-After` | seconds to wait before retrying (`5` by default) |
| `X-Lobes-Tier-Reason` | `busy` |
| Body | OpenAI-shaped `{"error": {"type": "server_busy", "code": "busy", "message": "…"}}` |

It is distinct from the hard **`502`** (`type: upstream_unavailable` — all
backends down, do *not* retry): a `429` means "the model is up but the box is
pressured; retry shortly." **Callers must honour `429` + `Retry-After` and retry
with backoff** — the acp `vllm-local` provider, colleague, and generic OpenAI
SDKs all treat `429` as a retryable transient. A caller that would rather wait
and retry than silently act on a weaker/wrong-capability answer is exactly who
this protects; a caller that treats `429` as fatal is strictly *less* available
under pressure than the old always-answer behaviour, so client-side retry is a
requirement, not an assumption.

**Served-path headers** (unchanged; travel with every served response,
streaming-safe — headers precede the body):

| Header | Value |
|---|---|
| `X-Lobes-Tier` | The tier actually served (`main` / `minor` / `multimodal` / `worker` / `muse`) |
| `X-Lobes-Tier-Reason` | `default` \| `manual_override` |

**Override header:** send `X-Lobes-Override: true` on the request to force the
gateway to serve the requested tier regardless of current pressure (the manual
escape hatch — the request is served, not shed).

**Boundary.** Only the *response* to pressure changed. The `/proc` sampler
(`lobes.runtime._pressure`) and the threshold env vars are untouched; this is not
a queue/scheduler or vLLM-batching change.

**Observability:** `lobes status --pressure` reads `/proc` live and reports the
busy-policy decision a full-tier request would receive right now — read-only, no
deployment dir or Docker needed. The gateway's `GET /status` carries the same
state in a `pressure` block:

```bash
lobes status --pressure
# mode:    busy
# shed:    main/cortex + senses requests return 429 busy (retry after 5s)
# servable: minor
# model:   Qwen/Qwen3.5-4B
# reason:  pressure
# swap:    82.4%
# iowait:  0.8%

lobes status --pressure --json
# {"mode": "busy", "shed": true, "servable_tier": "minor", "model": "...",
#  "reason": "pressure", "retry_after": 5,
#  "pressure": {"swap_used_percent": 82.4, "iowait_percent": 0.8}}
```

### Thermal shedding (lane safety, #304)

The pressure policy has a fourth shed signal, `thermal`. The gateway service has
no `env_file`, so the fleet compose passes `LOBES_THERMAL_ZONES`,
`LOBES_THERMAL_SHED_C` and `LOBES_THERMAL_RESUME_C` to it explicitly
(issue #311). **A deployment whose compose predates #311 has no such passthrough**, so
setting the keys in its `.env` does nothing until its compose gains the three
lines.

What it does once the keys reach the process (operators and agents):

- **Before:** only swap and iowait shed a request. A box running at its thermal
  limit kept accepting work until it reset (the Spark does so under sustained
  full-GPU load; #304).
- **After:** the gateway reads the hottest of the zones named by
  `LOBES_THERMAL_ZONES` (under `/sys/class/thermal`, skipping unreadable zones
  and readings outside -40 to 150 C). Above `LOBES_THERMAL_SHED_C` it sheds
  full-tier requests like swap does (429 busy); it stops shedding only once the
  reading falls to `LOBES_THERMAL_RESUME_C` (hysteresis). `hand` remains the
  servable floor. No reading (`thermal_c: null`) never sheds, and empty bands
  mean the signal is off.
- **How to see it.** A thermal 429 carries `shed_signal: "thermal"` in the error
  object and an `X-Lobes-Shed-Signal: thermal` header (swap and iowait 429s stay
  byte-identical). `GET /status` adds `pressure.thermal_c` and
  `pressure.thermal_shedding`; `lobes status --pressure` prints the reading
  against the band.
- **Latch timing.** The hysteresis latch advances on a request or a `GET
  /status` read, **not** on every 2 s sample. A quiet gateway holds its last
  state until the next request or status read.
- **Bands.** Spark ships zone `acpitz`, shed 91 C, resume 86 C: these come from
  #304's batch-job governor, **not from a serving-load measurement**. Thor and
  Orin ship the `tj-thermal` zone with no bands, so their signal is off; their
  bands are unmeasured (#108) and every Thor line is **DECLARED/UNVALIDATED**.
  The live Spark acceptance under sustained load has not run (issue #313).
- **Off:** leave the bands empty (`LOBES_THERMAL_SHED_C=`).

Contract: `docs/contracts/lane-safety-runtime.md` section 7.

## The gateway

A pure-stdlib (`http.server` + `http.client`, no third-party deps) reverse proxy:

- **Name routing** — a request's `model` routes to the backend that serves it,
  plus any `GATEWAY_ALIASES`. The forwarded body's `model` is rewritten to the
  backend's `--served-model-name` so the backend accepts aliased/default routes.
- **Default model** — a missing or unknown `model` routes to
  `GATEWAY_DEFAULT_MODEL` (the primary).
- **Failover** — when a fallback is wired up, a chosen backend that refuses the
  connection or returns a 5xx **before any response body** is retried against the
  other backend. (`main` and `multimodal` are different-capability tiers, not
  failover peers for each other; the embed/rerank gears are separate task families,
  not failover targets.) A 4xx is a client error (returned verbatim, no failover).
  Once a 2xx body starts streaming there is no retry — the client already has bytes.
- **Streaming** — `"stream": true` (SSE) is relayed chunk-by-chunk with per-chunk
  flushing; normal JSON is buffered with `Content-Length`.
- **Force-strict tool calling (opt-in, colleague#320)** — `GATEWAY_FORCE_STRICT_TOOLS`
  (unset by default) injects `"strict": true` into every tool schema on a
  `/v1/chat/completions` request that both routes to the **cortex/primary**
  lane and carries a non-empty `tools` array; every other lane/endpoint
  (`multimodal`/`senses`, embed, rerank, audio, `/v1/completions`) is
  untouched. A caller-supplied `strict` (either value) always wins over the
  injection. On an upstream schema/grammar-compile failure the gateway
  retries the SAME request exactly once with `strict` stripped back out and
  relays whatever that retry returns. Pairs with, but is independent of, the
  `qwen3_coder_thinking` tool-parser plugin (see
  [`docs/qwen3.6-27b-text-nvfp4-mtp.md`](qwen3.6-27b-text-nvfp4-mtp.md)) —
  strict schema enforcement vs. reasoning-aware parsing solve different
  halves of the same colleague#320 failure mode. See
  [`docs/openai-api.md`](openai-api.md#force-strict-tool-calling-opt-in-colleague320)
  for the full opt-in/injection/retry contract.
- **Endpoints** — `/v1/chat/completions`, `/v1/completions` (generate primary),
  `/v1/embeddings` (the embedding gear), `/v1/rerank` + `/v1/score` (the reranker
  gear), `/v1/audio/transcriptions` + `/v1/audio/speech` (the `--audio` overlay
  only — fanned to the realtime bridge → Parakeet STT / Chatterbox TTS),
  `/v1/realtime` (the same overlay's WebSocket session — see
  [Realtime lane](#realtime-lane-the-one-websocket-route) below),
  `/v1/models` (OpenAI-standard, lists the loaded backend(s)),
  `/v1/models/supported` (the full supported-model catalog — every gear you can
  change to, each flagged `loaded` / `default`), `/health` (gateway liveness), and
  `/status` (the live fleet aggregate — see below).
  See [Supported catalog vs. warm backends](#supported-catalog-vs-warm-backends)
  for what `/v1/models` and `/v1/models/supported` each mean.
- **`GET /status`** — a lobes-native (non-OpenAI) JSON aggregate of each
  backend's `/health` + `/metrics`, returned as
  `{object: "lobes.fleet_status", default_model, busy: {running, waiting},
  backends: [{name, task, served_name, health, metrics, probed_at}], endpoints,
  probe_max_age_s}`. The backends
  are internal-only, so the gateway is the only thing that can see them — this is
  the source for `lobes overview --live`.

  **Readings from the background (issue #349).** The running gateway does not
  probe a backend while it answers `/status`: one daemon thread per hosted
  backend probes it every 2 s (3 s timeout per request) and `/status` reports
  the last reading, so it answers at once even when a backend's address drops
  packets. The cost: every hosted backend now gets `GET /health` (and, when
  healthy, `GET /metrics`) every 2 s for as long as the gateway runs; before
  0.100.0 they were probed only when `/status` was read. Each row's
  `probed_at` is when its probe finished (RFC 3339, UTC; `null` before the
  first probe). A reading older than `probe_max_age_s` (`10.0`, above the
  slowest refresh of a backend that answers: 2 s + 2 × 3 s), or not taken
  yet, reads `health: "unknown"` with `metrics: null`. `health` is one of:
  `ok` (`/health` answered), `unreachable` (measured, did not answer),
  `unknown` (no fresh reading) and `error` (the probe round failed
  unexpectedly, so health could not be judged; the next round probes again).
  A `/metrics` body that cannot be read or parsed does not change the
  `/health` verdict: the row stays `ok` with `metrics: null`. Only `ok` is
  healthy. `unknown`, `error` and an `ok` row with `metrics: null` add no
  queue and mark `busy.partial`. There is one row per backend in the routing
  table: every backend this box wires, including one declared infeasible
  here, and each is probed.

  **What `/status` exposes.** It is keyless and may be reached over a public
  tunnel, so it carries no base URL and no mesh member origin or address. It
  does carry backend names and served model ids, and, in `proxied`, mesh
  member NAMES inside suffixed spellings such as `cortex-thor` — names that
  `GET /capabilities` and `GET /v1/models` already show.

  **Non-vLLM backends and telemetry honesty.** Prometheus series are namespaced
  per engine (`vllm:*` vs llama.cpp's `llamacpp:*`), so a parser keyed on vLLM
  alone would read a *busy* llama.cpp lane as all-zeros and `/status` would
  present those zeros as real. Instead `lobes._metrics` sniffs the engine from
  the series present: a llama.cpp backend's `metrics` object carries
  `engine: "llamacpp"` plus an `unsupported: [...]` list naming the live-view
  fields that engine genuinely cannot export (today: `requests_succeeded` and
  `by_finish_reason` — llama.cpp has no per-finish-reason success counter), and
  **omits those keys entirely** rather than emitting `0`. A field that IS present
  is measured, so `0` always means idle. A scrape from an engine lobes has never
  parsed yields `engine: "unknown"` and no numbers at all. When any backend
  cannot report in-flight counts, the top-level `busy` object gains
  `partial: true`; an all-vLLM fleet's payload is unchanged.

  **Admission signal (issue #346).** For a caller that decides whether to
  *start* work which will use this gateway, `/status` carries the gateway's own
  answer as four additive top-level fields, so the caller does not rebuild a
  rule from `busy` and `pressure`:

  | Field | Type | Meaning |
  | --- | --- | --- |
  | `admit` | bool | `true`: the gateway wants new work now. `false`: hold. |
  | `at` | string | When the pressure sample behind the answer was taken; when the gateway cannot say, when the status was computed. RFC 3339, UTC, to the second (`2026-11-26T12:00:00Z`). |
  | `stale_after_s` | float | Treat the answer as unknown once `at` is older than this (`10.0`, five 2 s pressure samples). |
  | `reason` | string | Only when `admit` is `false`: `no-sample`, `stale`, `shed:swap`, `shed:thermal`, `shed:iowait`, `unmeasured`, `unreachable`, or `waiting`. |

  The rule, in reporting order:

  1. the pressure reading is not a measurement, because the latest sample
     failed or none has succeeded → `no-sample`;
  2. the sample is older than `stale_after_s`, or stamped in the future after
     a clock step → `stale`;
  3. the pressure policy would shed a full-tier request (`pressure.shed`) →
     `shed:<pressure.shed_signal>`;
  4. no hosted backend is healthy (`backends[].health` is `ok`), which
     includes a fleet with no backend, **and** nothing is forwarded to the
     mesh (`proxied` is empty or absent) → `unmeasured` when at least one
     hosted row's health was not judged (`health: "unknown"`: just after
     start, or its reading is too old; or `"error"`: the probe round failed),
     so it might be healthy; else `unreachable` (judged, nothing answers);
  5. any backend reports a waiting queue (`busy.waiting > 0`) → `waiting`;
  6. otherwise admit.

  `admit` is therefore never `true` while `pressure.shed` is `true`. A failed
  pressure sample reads as zeros in the `pressure` block; `no-sample` is
  reported from the first failed sample on, so those zeros are never presented
  as an idle box. The decision is the one a live full-tier request meets,
  including the pool rule: a pooled box is not shed on iowait alone, so it is
  not held on it either. Limits, stated rather than implied:

  - The policy's `engine` shed signal needs the engine's load, which `/status`
    does not pass, so no engine-based reason appears here.
  - A backend that exports no in-flight counts (`busy.partial`) contributes no
    waiting queue, so `waiting` cannot fire for it.
  - It is a full-tier answer. An explicit `hand` request is the servable floor
    and is served even while `admit` is `false`.
  - It is **one answer for the whole gateway** (issue #349). A spelling
    forwarded to a verified mesh member counts as capacity, so a gateway that
    hosts nothing but forwards to the mesh admits; but `admit` does not know
    which role or lane a caller needs, so it can say `true` while that one lane
    is down. A caller that needs one lane looks for the exact `model` value it
    will send in `proxied` (for example `gemma2-embed`, or `cortex`), or for a
    `health: "ok"` row whose `served_name` is that value. Rows are keyed by
    backend name (`primary`), never by role name: a role this box serves
    itself (`cortex` on a box that hosts it) is in `proxied` only when a
    member could take over, so `/status` alone does not say whether it is up.
  - A gateway that hosts nothing still holds on its own pressure rules
    (`no-sample`, `stale`, `shed:*`), although a forwarded request does not
    pass through them.
  - `waiting` sees the queues of hosted backends only, never a mesh member's.
  - A mesh member that has just died still counts, for as long as routing
    still forwards to it: its verified roles stay until the roster drops it
    after `LOBES_MESH_MISSED_MAX` heartbeat ticks without an announcement,
    one tick every `LOBES_MESH_HEARTBEAT_S` (defaults 3 and 60 s: up to
    about 3 minutes).

  **Proxy capacity (issue #349).** On a gateway with the mesh on, `/status`
  carries `proxied`: sorted request spellings this gateway would forward to a
  verified mesh member, for example
  `["cortex", "gemma2-embed", "worker"]`. Each is decided by the same gate
  and the same placement the matching request path uses, so every listed
  spelling would be forwarded (for a role this box hosts: when its own
  backend fails). `tests/test_gateway_status_proxy_shapes.py` holds this
  for every role on every built-in shape. The list is not complete: the `<role>-<member>` member
  lanes of members that agree with the plain pool, and the tier aliases
  (`main`, `minor`, ...) that resolve to a listed role, are forwarded too but
  not listed. What is listed:

  - a role reached by `model` (`cortex`, `senses`, `muse`, `worker`,
    `associate`, `hand`, `embedder`, `reranker`), in one of two cases:
    - a request for the role's name resolves, on this box, to a backend
      declared infeasible (`<PREFIX>_FEASIBLE=false`, what a shape that
      drops a role renders), so the request is forwarded: the plain name,
      when at least one member agrees on the fingerprint of the role the
      request is placed as. That backend is usually the role's own, but
      not always: on a box whose primary is infeasible and which wires no
      `hand`, a `hand` request falls back to the primary and is forwarded
      to a member that serves `cortex`;
    - this box hosts the role: the plain name, when its pool holds a member
      that serves the same checkpoint as the local backend (that member
      takes over when the local backend fails; a member on another
      checkpoint is not counted).

    A role in neither case is not listed, whatever a member announces: a
    request for it is answered 404, or by a local backend its name falls
    back to. In every case `<role>-<member>` (for example `cortex-thor`) is
    listed for each member that disagrees on the fingerprint and is
    therefore reachable only by that name; the plain name is then not
    forwarded (refused 404 on a box that does not host the role, served
    only locally on one that does), so it is not listed. One more spelling
    that is forwarded but not listed: a role name that is forwarded as
    another role (the `hand` example above) when no member announces that
    name itself;
  - a specialist lane this box does not host (`gemma2-embed`, `stt-he`,
    ...): its name, when a member serves the lane's own checkpoint;
  - an embed or rerank lane this box hosts: its name, when the lane's pool
    holds a member that serves the lane's own checkpoint (a failed local
    lane fails over to it). The pool itself does not check the checkpoint
    (a known gap, filed separately); this listing does, so a member on
    another checkpoint is never counted;
  - a decider domain: `decider:<domain>`, the `X-Lobes-Model` value on
    `POST /v1/systemone`, when one member (or several identical ones) serves
    it and this box does not; a conflict is refused 409 and not listed.

  Never listed: `stt`/`tts` (an audio POST is not forwarded over the mesh),
  `innereye` (never forwarded), an stt lane or decider domain this box hosts
  (always served here), a member still in the boot window, a member
  probed and unverified. "Verified" and "live" are routing's own: a member in
  the roster whose `/capabilities` probe verified the name; see the limit
  above for a member that has just died. Names only: no member origin or
  address appears (a suffixed spelling carries a member's name). With the
  mesh off the key is absent.

  A reader that finds no `admit` key treats the signal as **not available**:
  that is every gateway older than 0.99.0, and a payload built without a
  pressure sample. `at` is a string here; it is not an epoch number. The
  endpoint is keyless, like `/health` and `/capabilities`.

The gateway image is built from the scaffolded `Dockerfile.gateway`
(`pip install lobes-cli==${MODEL_GEAR_VERSION}`, as a non-root user); `lobes init
--fleet` pins `MODEL_GEAR_VERSION` to the running lobes-cli release. The version
is required (pinning keeps the image reproducible); from-source/dev boxes that run
ahead of a PyPI release point `MODEL_GEAR_VERSION` at a published TestPyPI `.devN`
build.

**That pin is written once and nothing re-pins it (issue #99).** `lobes init`
sets `MODEL_GEAR_VERSION` at scaffold time; no other verb touches it
afterwards, so a long-lived deployment can silently keep running an old
gateway image long after the host's own `lobes` binary — and PyPI — have
moved on. `GET /health` reports the deployed gateway's own `lobes-cli`
`version` (additive field, issue #99) precisely so this is detectable without
docker: `lobes doctor`'s `gateway_version_match` check compares it against the
CLI's own version and fails the run on a real mismatch (remediation: bump
`MODEL_GEAR_VERSION` in `.env` and `docker compose up -d --build gateway`) —
see [Verbs](#verbs) below.

### Reading admit: for a caller

This section is for a program that asks a lobes gateway "may I start work
now?" before it sends a request. It stands alone; you do not need the rest of
this file.

**What to request.** `GET http://<gateway>/status`. No key is needed. The
answer is JSON.

**What deadline to use.** 1 second. From lobes 0.100.0 the gateway answers
`/status` from readings it already holds: it does not contact any backend
while it answers. Measured in a test script on one machine, with the real
gateway handler and a loopback listener that accepts connections and never
answers (standing in for a black-holed backend): 5 of 5 reads took 0.001 s;
with the old inline probe the same 5 reads took 3.0 s each. On a live
gateway this is NOT VERIFIED. Your deadline only has to cover the network
between you and the gateway.

**What to decide.** Read the fields in this order and stop at the first row
that matches.

| What you see | Decision |
| --- | --- |
| The request failed, timed out, or did not return HTTP 200 with a JSON object | Hold. Say "status could not be read". |
| No `admit` field | The signal is not available (lobes older than 0.99.0). Hold, or use your own rule. |
| `at` is older than `stale_after_s` seconds by your clock | Treat the answer as unknown: hold. (Your clock and the gateway's must agree to within a few seconds.) |
| `admit: true` | Send. |
| `admit: false`, `reason: "no-sample"` or `"stale"` | Hold. The gateway cannot measure its own load right now. |
| `admit: false`, `reason` starts with `"shed:"` | Hold. The box is under memory, heat or disk pressure. Try again in a few seconds. |
| `admit: false`, `reason: "unmeasured"` | Hold. The gateway could not judge its own backends (it just started, its readings are old, or a check failed) and nothing is served through the mesh. Try again in a few seconds. |
| `admit: false`, `reason: "unreachable"` | Hold. Nothing on this gateway answers and nothing is served through the mesh. |
| `admit: false`, `reason: "waiting"` | Hold. A hosted backend already has requests queued. |

Any other `reason` value: hold.

**The other fields.**

- `proxied` (only when the gateway is in a mesh): request names another
  machine can serve through this gateway, for example `"cortex"`,
  `"gemma2-embed"`, `"cortex-thor"` or `"decider:triage"`. If the `model`
  value you will send is in this list, another machine can serve it. The
  list is not complete: a name missing from it may still be served (for
  example the alias `main`, or a model this machine runs itself).
- `backends`: one row per backend this machine's configuration wires,
  including one it declares unable to run here. `health` is `"ok"`
  (answered), `"unreachable"` (did not answer), `"unknown"` (no fresh
  reading) or `"error"` (the check itself failed). Only `"ok"` means healthy.
- `probed_at` (in each row): when that row was last checked. `null` means
  never.
- `probe_max_age_s`: a row is shown as `"unknown"` once its reading is older
  than this many seconds (10). So a row that says `"ok"` was checked within
  the last 10 seconds.

**Two limits you must know.**

1. `admit` is one answer for the whole gateway. It can be `true` while the one
   model you need is down, because another model keeps the gateway admitting.
   If you need one model, also check that its name is in `proxied`. If it is
   not, `/status` does not tell you whether that model is up: send the
   request and treat a 404 or a 503 as a hold. A 404 from the gateway
   after `admit: true` says the gateway has no route for that model right
   now (the machine that serves it may be away); it says nothing about
   your request. Keep the work and try again later: do not drop it.
2. A machine in the mesh that has just died can still be counted (and
   requests are still sent to it) for up to about 3 minutes: until the mesh
   drops it after 3 missed heartbeats of 60 seconds (the defaults of
   `LOBES_MESH_MISSED_MAX` and `LOBES_MESH_HEARTBEAT_S`).

**Examples.** Fields not needed for the decision are left out.

A gateway that hosts nothing and serves everything through the mesh. Send:

```json
{"admit": true, "at": "2026-12-08T10:00:00Z", "stale_after_s": 10.0,
 "backends": [{"name": "primary", "health": "unreachable", "probed_at": "2026-12-08T10:00:01Z"}],
 "proxied": ["cortex", "gemma2-embed", "worker"]}
```

A gateway that has just started. Hold, try again in a few seconds:

```json
{"admit": false, "reason": "unmeasured", "at": "2026-12-08T10:00:00Z", "stale_after_s": 10.0,
 "backends": [{"name": "primary", "health": "unknown", "probed_at": null}],
 "proxied": []}
```

A gateway whose only backend is down and which has no mesh. Hold:

```json
{"admit": false, "reason": "unreachable", "at": "2026-12-08T10:00:00Z", "stale_after_s": 10.0,
 "backends": [{"name": "primary", "health": "unreachable", "probed_at": "2026-12-08T10:00:01Z"}]}
```

A busy gateway. Hold:

```json
{"admit": false, "reason": "shed:swap", "at": "2026-12-08T10:00:00Z", "stale_after_s": 10.0,
 "backends": [{"name": "primary", "health": "ok", "probed_at": "2026-12-08T10:00:01Z"}]}
```

An answer read at 10:00:30 whose `at` says 10:00:00. Older than
`stale_after_s` (10): treat as unknown and hold, whatever `admit` says:

```json
{"admit": true, "at": "2026-12-08T10:00:00Z", "stale_after_s": 10.0}
```

### Rolling this change out to a gateway, and back

This section tells an operator how to bring ONE running gateway from lobes
0.99.0 to 0.100.0 (the release with the background `/status` readings and the
proxy capacity), and how to return it to 0.99.0. It stands alone. Only the
gateway container changes; no model lane is stopped or rebuilt.

The way back does not need PyPI: before upgrading you keep a copy of `.env`
and a second name (a tag) for the running gateway image, and the way back
uses those two. These are the same two things `lobes rollout` keeps for each
member (`lobes/rollout/_member_step.py`, `lobes/rollout/_rollback.py`);
`lobes rollout` itself works on residents over SSH and is
DECLARED/UNVALIDATED (see [`docs/rollout.md`](rollout.md)), so this section
uses the plain commands.

**Before you start.**

- Run every command on the machine whose gateway you upgrade, as the user
  who runs lobes there.
- The deployment folder is `~/.lobes`. If `echo "${LOBES_DIR:-unset}"` prints
  anything but `unset`, use what it prints everywhere this section says
  `~/.lobes`.
- `PORT` below is the gateway port: the number after `VLLM_PORT=` in Step 2,
  or `8000` when Step 2 prints nothing.
- Run the steps in order. If a step does not print what it says, stop and
  report what it printed.

**Check the starting point.**

**Step 1.** `lobes --version`

Expected: `lobes 0.99.0`

**Step 2.** `grep '^VLLM_PORT=' ~/.lobes/.env`

Expected: one line such as `VLLM_PORT=8001`, or nothing (then PORT is
8000).

**Step 3.** `curl -s localhost:PORT/health`

Expected: JSON containing `"version": "0.99.0"`

**Keep what the way back needs.**

**Step 4.** `cp -p ~/.lobes/.env ~/.lobes/.env.bak-0.99.0-manual`

Expected: no output.

**Step 5.** `grep '^MODEL_GEAR_VERSION=' ~/.lobes/.env.bak-0.99.0-manual`

Expected: `MODEL_GEAR_VERSION=0.99.0`

**Step 6.** `docker inspect --format '{{.Config.Image}}' model-gear-gateway`

Expected: one name, for example `lobes-gateway`. Write it down: it is
`GATEWAY_IMAGE` in Step R3. (NOT VERIFIED: the exact name on your machine;
it is whatever this command prints.)

**Step 7.** `docker tag "$(docker inspect --format '{{.Image}}' model-gear-gateway)" lobes-gateway:0.99.0`

Expected: no output.

**Step 8.** `docker image ls lobes-gateway`

Expected: a row whose TAG is `0.99.0`.

**Upgrade.**

**Step 9.** `uv tool install lobes-cli==0.100.0`

Expected: a line saying lobes-cli 0.100.0 was installed. This is the
command when `uv tool list` names `lobes-cli`. When it does not, lobes was
installed with `pip`: run `pip install lobes-cli==0.100.0` instead.

**Step 10.** `lobes --version`

Expected: `lobes 0.100.0`

**Step 11.** `lobes doctor --repin-version`

Expected: the normal doctor report, then a section headed
`version re-pin (DRY RUN — re-run with --apply to write):` naming
`MODEL_GEAR_VERSION`. Nothing is written.

**Step 12.** `lobes doctor --repin-version --apply`

Expected: a section headed `version re-pin applied:`. The command may
end with a non-zero exit code, because its `gateway_version_match` check
still sees the old gateway running. That is expected; Step 13 is the
real check.

**Step 13.** `grep '^MODEL_GEAR_VERSION=' ~/.lobes/.env`

Expected: `MODEL_GEAR_VERSION=0.100.0`

Note: `MODEL_GEAR_VERSION` is not only the gateway's pin. The images
built from `Dockerfile.realtime`, `Dockerfile.decider`,
`Dockerfile.decider-vllm`, `Dockerfile.embed-st`, `Dockerfile.chatterbox`,
`Dockerfile.chatterbox-ml` and `Dockerfile.bluetts` read it too. From now
on, any `lobes up <role> --build` or `lobes fleet up` that builds one of
them builds it with 0.100.0. Step R1 puts the old pin back.

**Step 14.** `lobes up gateway --build`

Expected: the plan (what it would run). Nothing changes.

**Step 15.** `lobes up gateway --build --apply`

Expected: the gateway image is built and the gateway container is
recreated. If the build fails, the old gateway keeps running: stop here,
run Steps R1 and R2 only (they put the old pin back; the running gateway
needs nothing more), and report what the build printed. When it succeeds, run `date` and write the time down:
the waits below count from it.

**Check the upgrade.**

**Step 16.** `curl -s localhost:PORT/health`

Expected: JSON containing `"version": "0.100.0"`. If it still says
`0.99.0`, or still does not answer when you run it again 30 seconds
after the time you wrote down, the upgrade did not take:
report what it printed and go to Step R1.

**Step 17.** `curl -s -o /dev/null -w '%{http_code} %{time_total}\n' localhost:PORT/status`

Expected: `200` and a time well under 1 second, for example
`200 0.002`.

**Step 18.** `curl -s localhost:PORT/status | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("admit"), d.get("reason"), d.get("probe_max_age_s"), d.get("proxied"))'`

Expected: four values: `True` or `False`; the reason (`None` when
admitting); `10.0`; the `proxied` list (`None` on a gateway that is not
in a mesh). The third value `10.0` is what shows the upgrade is in place.
Then judge by the reason, not by `True` or `False` alone:

- `True None`: done, go to Step 19.
- `False unmeasured`: normal in the first seconds after Step 15. Wait 5
  seconds (`sleep 5`) and run it again. If it still says `unmeasured` one
  minute after the time you wrote down, report what it printed and go to
  Step R1.
- `False` with a reason that starts with `shed:`, or `no-sample`, `stale`
  or `waiting`: the upgrade worked. The machine is busy or under pressure
  right now, as it could be on any day. Do not roll back. Go to Step 19,
  and report the reason.
- `False unreachable`: look at the fourth value. A gateway "hosts
  nothing" when its models all run on other machines: before the upgrade
  its `/status` said `admit: false` with reason `unreachable` while
  requests through it worked. On such a gateway that is in a mesh, the
  list must now name what the mesh serves and the first value must be
  `True`. The mesh may need up to 3 minutes to check its members again,
  so run the step again each minute. If it is still `False unreachable`
  with an empty list 3 minutes after the time you wrote down, report what
  it printed and go to Step R1. On a gateway that runs its own models,
  `False unreachable` means those models are down, which this upgrade
  does not change: report it and go to Step 19.

**Step 19.** `lobes doctor`

Expected: a line
`[ok] gateway_version_match: gateway and CLI both report lobes-cli 0.100.0`

**Return to 0.99.0.** These steps use only the copies from Steps 4 and 7;
they do not download anything.

**Step R1.** `cp -p ~/.lobes/.env.bak-0.99.0-manual ~/.lobes/.env`

Expected: no output.

**Step R2.** `grep '^MODEL_GEAR_VERSION=' ~/.lobes/.env`

Expected: `MODEL_GEAR_VERSION=0.99.0`

**Step R3.** `docker tag lobes-gateway:0.99.0 GATEWAY_IMAGE`

(`GATEWAY_IMAGE` is the name Step 6 printed.) Expected: no output.

**Step R4.** `lobes up gateway --apply`

Do NOT add `--build`: a build would install lobes-cli from PyPI again.
Expected: the gateway container is recreated from the image tagged in
Step R3. (NOT VERIFIED on a live machine: that compose recreates from the
retagged image without building. `lobes rollout rollback` relies on the
same behaviour and is unit-tested only.)

**Step R5.** `curl -s localhost:PORT/health`

Expected: JSON containing `"version": "0.99.0"`

After Step R5 the gateway is back: `/status` has no `proxied`, `probed_at` or
`probe_max_age_s`, a proxy-only gateway holds `unreachable` again, and
`/status` again waits up to 3 s for a backend that does not answer.

The CLI on the machine is still 0.100.0, so `lobes doctor` now reports a
version mismatch for `gateway_version_match`. Do NOT run
`lobes doctor --repin-version --apply` while the CLI is 0.100.0: it would pin
0.100.0 again. To put the CLI back too, run `uv tool install lobes-cli==0.99.0`
(this one does need PyPI; the gateway does not depend on it).

NOT VERIFIED: none of these steps was run against a live gateway for this
release.

### Advertised evidence: memory

Additive, for `lobes site` (t21, amended by deviation d2). `GET /health`
carries `memory: {total_bytes, available_bytes}` from `/proc/meminfo`
(host-wide inside docker on Linux), omitted when unreadable, so an
unreadable host answers byte-identically to the original three keys.

Nothing on `/health` or `/capabilities` is operator-declared. Deviation d2
removed the hand-typed `<PREFIX>_SPANS`, `<PREFIX>_WORLD_SIZE` and
`LOBES_TUNNEL_PUBLIC_URL` keys that t21 added, because a typed fact can drift
from what is running. `lobes site` now reads split brains and the hub from
each member's running containers instead (see
[rollout.md](rollout.md#known-limits)). A leftover key in an existing `.env`
does nothing.

### Realtime lane: the one WebSocket route

Every other data-plane route the gateway serves is an HTTP forward.
`/v1/realtime` is not: it is a **101-upgrade handshake plus an opaque
bidirectional byte tunnel** to the local `realtime` bridge
(`lobes/gateway/_realtime.py`). The gateway relays the handshake, relays the
bridge's `101` back, then pumps bytes both ways until either side closes — it
never parses the WebSocket protocol, and therefore never parses the session's
events either.

That opacity is why the lane needed **no gateway change** when issue #151
turned the session from listen-only into a full conversation. The wire moved
to base64 JSON events in both directions and the bridge began streaming
spoken replies back over the same socket; the tunnel already pumped both
directions in parallel, so it relayed the new traffic without knowing it
existed. The session contract lives in
[`docs/realtime-pipeline.md`](realtime-pipeline.md#the-v1realtime-websocket-session-issues-149-151)
and [`docs/openai-api.md`](openai-api.md#realtime-session-v1realtime-websocket);
what belongs *here* is what the gateway itself guarantees:

- **Same auth, checked first.** The opt-in `GATEWAY_API_KEY` bearer gate (see
  below) is applied to the handshake before any tunnel or upstream socket is
  allocated — a rejected handshake costs nothing. Header-only `Authorization`,
  as everywhere else: there is no query-parameter or WebSocket-subprotocol
  token path, deliberately, since session config already travels as query
  params and a token there would reach the bridge and its logs.
- **Same feasibility contract.** A declared-off `stt` lane
  (`STT_FEASIBLE=false`) 404s the handshake `role_infeasible`, naming
  `hosted_by` when a peer origin is declared — identical to the batch STT
  route. A plain `GET` without `Upgrade: websocket` gets **426**, not a 404:
  the route exists, it was just not asked for correctly.
- **Never proxied cross-box.** Even with the retired STT peer-proxy knob armed, this lane
  refuses to forward: the #129 proxy-lobes forwarder is POST-only, and a
  half-served WebSocket crossing a box boundary would break the loop-guard
  (`X-Lobes-Proxied`) and attribution (`X-Lobes-Proxied-By`) guarantees the
  POST lane provides. Voice-to-voice added traffic *on* the session, not new
  session transport.

### Auth (opt-in bearer gate)

Set `GATEWAY_API_KEY` in the deployment `.env` to require every data-plane
request to present it as `Authorization: Bearer <key>` (issues #115/#127).
Unset — the default — leaves auth disabled, byte-identical to the pre-auth
gateway: the handler returns before the `Authorization` header is even read,
so an untouched deployment is unaffected. `CULTURE_VLLM_API_KEY` is a fallback
source for the same inbound key (`GATEWAY_API_KEY` wins if both are set, and
either resolves the same way vLLM's single-model path already reads
`CULTURE_VLLM_API_KEY`) — an operator who already distributes that key to
callers of this endpoint gets gateway auth for free, with no second secret to
mint or redistribute.

**Gated (the data plane):** every `POST` — `/v1/chat/completions`,
`/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/score`,
`/v1/audio/*` — every POST the gateway answers is a forward to a backend, so
the whole method is data plane; and the `GET /v1/*` namespace (`/v1/models`,
`/v1/models/supported`) — those enumerate this deployment's served models, and
gating the namespace also means an unauthenticated caller learns nothing about
which `/v1` routes exist (a 401 outranks the 404 a probing GET would otherwise
get).

**Keyless by policy, not omission:**

- `GET /health` — the compose healthcheck and peer boxes must reach it before
  any key has been distributed; a gated healthcheck would let a configured
  auth knob masquerade as an outage.
- `GET /capabilities` — the control-plane discovery/honesty surface
  (issues #81/#112): peers and referral-followers read it to learn which
  roles a box hosts (and, via `hosted_by`, where a dropped role lives)
  *before* they hold any key.
- `GET /status` — the operator observability aggregate `lobes overview --live`
  reads; it serves no inference and echoes no request/response data.

**The 401.** A missing, malformed (non-`Bearer` scheme, blank token), or
wrong key gets a static, OpenAI-shaped `invalid_api_key` body —
`{"error": {"type": "invalid_api_key", "code": "invalid_api_key", "message":
"..."}}` — plus a `WWW-Authenticate: Bearer` header (RFC 6750 §3). The
message names the fix but never echoes what the caller sent nor any part of
the expected key, and the comparison is `hmac.compare_digest` (timing-safe).
The gate runs *before* the request body is read off the socket, before model
resolution, and before any upstream connection, so a rejected request costs
the fleet zero parsing and zero sockets.

**What the rejection LOGS (issue #228).** The response says as little as
possible; the log says as much as the operator needs, and the asymmetry is
deliberate — the caller must not learn whether its key was missing, malformed
or merely wrong (that would make a 401 a key-material oracle), while whoever
reads their own gateway's stderr needs exactly that to tell a misconfigured
client from someone guessing. A rejection logs:

```text
[gateway] auth: rejected POST /tokenize from 172.21.0.1 (no Authorization header)
```

— the method and path, the **socket peer** (never `X-Forwarded-For`: a
security log whose attribution field the caller can write is worse than one
with none), and a reason from a fixed set (`no Authorization header` /
`not a Bearer credential` / `empty Bearer token` /
`Bearer token did not match this gateway's key`). No reason string is derived
from the presented credential or the configured key, so the classification
cannot leak what it classified.

Repeats from one source **collapse to one line per 60 s**, and the next line
after that window carries what was suppressed:

```text
[gateway] auth: rejected POST /tokenize from 172.21.0.1 (no Authorization header) [+28 more from this source in the previous 123s]
```

Both the diagnostic *and* the ordinary access line are suppressed for a
collapsed repeat — suppressing only one would leave the flood at its original
size. This is sized against the measured failure: a client with no key retried
in bursts of ~29 every ~2 minutes, putting **1190 identical, sourceless,
reasonless lines** into four hours of a DGX Spark's gateway log and burying
everything else it had to say. Sources collapse independently, so a second
address appearing is never hidden by a first one that is already flooding, and
the tracking table is capped (least-recently-seen evicted) because its keys are
attacker-chosen.

**Hosting `associate` makes the key non-optional — enforced by `lobes
doctor`.** The bearer gate above is opt-in fleet-wide, but the `associate`
lane is the one role whose exposure has already gone wrong in practice. On
2026-08-25 the Lightning spike ran NVIDIA's published Jetson recipe verbatim
— `--network host`, no key — and within *seconds* two distinct tailnet peers
queried the uncredentialed endpoint unprompted, `100.64.0.10` and
`100.64.0.11`, neither initiated by the operator
(`docs/evidence/2026-08-25-spike-lightning-vllm-orin.txt`; the full writeup is
`docs/evidence/2026-08-26-associate-gateway-auth-front.txt`). The shipped
lane corrects that in the one named way: `vllm-associate` does **not**
inherit host networking and publishes **no host port** — like every other
model lane it is `expose`-only, so the gateway is its sole front door. The
remaining way to leave it open is to run the gateway itself with no key, so
`lobes doctor` emits an **error**-severity `associate_auth_gate` finding on
any deployment whose `.env` wires `ASSOCIATE_BASE_URL` (i.e. hosts the lane)
while setting neither `GATEWAY_API_KEY` nor `CULTURE_VLLM_API_KEY`. It is
scoped to a locally *hosted* associate: a box that refers or proxies the role
to a peer, and every deployment that predates the role, emit no finding at
all.

**Tunnel guidance is now defense-in-depth, not the only option.** Before this,
keeping the gateway port off the public internet — Cloudflare Access, an IP
allowlist — was the *only* protection available for a `lobes tunnel`-exposed
fleet deployment. With `GATEWAY_API_KEY` set, the bearer gate protects the
endpoint in its own right; the tunnel guidance is unchanged (it's still the
right call to also keep the port private), it's just no longer the sole line
of defense.

**Known gaps.** The CLI's own gateway-dialing verbs (`lobes capabilities`,
`lobes assess`, `lobes status --pressure`, `lobes measure`'s LLM/embed/rerank
probes) resolve and attach `GATEWAY_API_KEY` / `CULTURE_VLLM_API_KEY`
automatically from the deployment's `.env`. Two paths do not yet: `lobes
measure`'s audio-overlay (`stt`/`tts`) probes build their requests with raw
`urllib` rather than reusing `lobes.assess`'s auth-aware helpers, and the
`minor`-lobe chat client (`lobes/minor/_client.py`, used by `lobes route` /
`run` / `eval`) never attaches it either — both degrade gracefully (a keyless
request against a keyed gateway gets the ordinary 401), never crash or
half-answer.

**If a key leaks.** Rotating `GATEWAY_API_KEY`/`CULTURE_VLLM_API_KEY` locally
is only half the job — every peer proxying or pooling to this box holds a
copy as its own retired peer-api-key value(s), and a
committed secret survives `git rm`. See
[`docs/secret-rotation.md`](secret-rotation.md) for the ordered drill:
rotate, restart, update every peer copy, and — if the leak was committed —
the history-rewrite step.

### The mesh-brain join (opt-in): every member is the brain

A home fleet of `lobes`-run boxes forms **one mesh brain** with no hub and no
elected leader: every member holds the same replicated roster, learned by
gossip-style announce/heartbeat rather than declared once per pair. This is
the operator-facing contract for cross-box reachability going forward — see
the "Implementation status" note below for exactly how far the code has
actually moved onto it.

**Joining is one shared secret, not one line per peer.** `LOBES_MESH_KEY` is
a single fleet-wide join key (a SECRET — mint it once with
`scripts/gen-api-key.py`, keep it in `.env`/`.secrets.env`, never commit it).
Any box that presents it — on `GET /mesh/detect` (keyless, a presence probe)
and `POST /mesh/join` (keyless, logs a join request) — is eligible to
announce; `LOBES_MESH_NAME` is REQUIRED alongside the key (an
operator-typed short name, never derived from the hostname — the
variation-catalog rule) and is both the approval-ledger key and the
`{role}-{machine-name}` suffix source below. `LOBES_MESH_SEEDS` is typed
**once**, on the box that is joining — the comma-separated origins of at
least one existing member; after the first successful `detect` the roster
propagates every other member, so an established member needs no seeds at
all. `GATEWAY_SELF_ORIGIN` (operator-typed, never derived) is REQUIRED on
every member — it is the origin announced to peers and stamped on
locally-served answers.

**Key alone admits; the ledger only restricts.** Presenting the correct
`LOBES_MESH_KEY` is sufficient to join and announce — there is no second
credential a member must additionally hold. The **approval ledger**
(`LOBES_MESH_LEDGER_PATH`, inside the mounted `LOBES_MESH_DIR` runtime
directory — Docker creates that directory root-owned on first recreate, so
`chown 10001 <dir>` before enabling the mesh, since the gateway runs
unprivileged) is a persisted, operator-driven RESTRICTION on top of that
default-admit posture, never a second gate a member must pass to be let in
at all: `lobes mesh approve <name> [--for <duration>]` records a
timed-or-permanent approval, `lobes mesh revoke <name>` removes one, and a
name with a lapsed or revoked approval is refused — but a name with no
ledger entry at all is unrestricted and joins on the key alone. Heartbeats
run every `LOBES_MESH_HEARTBEAT_S` (default 60); a member missing
`LOBES_MESH_MISSED_MAX` (default 3) consecutive heartbeats is dropped from
the roster. `lobes mesh status` is the read-only view (roster members,
heartbeat age, approval expiry); `lobes mesh request`/`approve`/`revoke` are
the write verbs, dry-run by default like every other write verb in this CLI.

**Every announcement carries what it can prove, not what it claims.**
Each member announces its roles with a fingerprint (served id, quantization,
max context, runtime) and a capacity, exactly the fingerprint fields the
retired replica-pool compatibility check used (below) — but a peer's
announcement is **trust-but-verify**, not trust-on-arrival: the receiving
side probes the announcing member's own `GET /capabilities` and runs
`compare_fingerprints` against what it announced. An unverified member's
roles receive nothing routed as a *confirmed* answer — no traffic reaches a
role this box has not independently confirmed — and it shows an
`unverified_reason` (a short, stable category, never the raw probe error)
rather than silently dropping out of the roster. **DECLARED/UNVALIDATED
(#108):** a member that has never yet been probed carries
`unverified_reason: "not_yet_probed"` — the roster's own way of telling
"nobody has checked yet" apart from "checked and disagreed" — and a request
that lands during that boot window no longer 404s. Instead it answers `503`,
`error.type`/`error.code` `role_unverified`, `error.hosted_by` naming the
pending member's origin, `Retry-After: 5`
(`BACKEND_UNAVAILABLE_RETRY_AFTER_SECONDS`) and
`X-Lobes-Mesh-Member`/`X-Lobes-Mesh-Origin`/`X-Lobes-Mesh-Role`/
`X-Lobes-Mesh-Unverified: true` — the same retryable discipline as
`backend_unavailable`/`server_busy`, not a 404 variant. A member whose probe
*ran* and disagreed on fingerprint, and an empty roster, both keep today's
`404 role_infeasible` with no `hosted_by` — the retryable status is scoped to
the never-probed boot window only. The heartbeat loop is meant to close that
window fast: its first verification pass runs immediately at thread start
rather than waiting a full `LOBES_MESH_HEARTBEAT_S`, and an inbound announce
or a seed-discovered member wakes an immediate out-of-band verification pass
(single-flight, always on the loop thread) instead of waiting for the next
periodic tick — so in practice a request lands in the `role_unverified`
window only for the seconds it takes that pass's probes to complete, not a
full heartbeat.

**Pools form from verified members whose fingerprints agree.** When two or
more verified members announce the same role with an equal fingerprint they
form one plain pool for that role, exactly as the retired replica-pool
mechanism balanced load across compatible replicas. A member whose
fingerprint for that role **disagrees** with the pool's reference is never
silently folded in or silently dropped — it is exposed only under its own
suffixed lane, `{role}-{machine-name}` (e.g. `cortex-thor`), so a caller can
still reach it deliberately. Addressing the plain **raw checkpoint id** on a
box that has any divergent lane for that role 404s, listing every divergent
lane name in the body — the ambiguity is refused, never guessed. A raw-id
request whose checkpoint is announced only by a never-probed member follows
the SAME `role_unverified` rule as the role alias, since the served-backend
lookup shares the same fall-through.

**MEASURED 2026-09-12 (`docs/evidence/2026-09-12-accept-mesh-boot-window-fleet.txt`):**
`GET /capabilities` sources `hosted_by`,
`ready` and `proxied` for a mesh-provided role from this same verified
roster, not from the retired `<PREFIX>_PEER_*` env family. `proxied` is
`true` whenever the role is auto-wired to a verified peer; `ready` is that
peer's own per-role `ready` bit as captured at probe time (up to one
heartbeat stale — refreshed on every verification pass, never a live
per-request probe); `hosted_by` names the peer's announced origin ONLY when
the role has exactly one plain (agreeing-fingerprint) origin. When the role
is pooled across more than one plain origin the entry instead carries a
`members` list of those origins and omits `hosted_by` — a pooled forward may
land on any member in the pool, so no single name would be honest, and
`X-Lobes-Proxied-By` always equals `hosted_by` whenever `hosted_by` is
present. With no mesh configured, `/capabilities` stays byte-identical to
today. See
[`docs/colleague-stack.md#a-third-role-state-proxied`](colleague-stack.md#a-third-role-state-proxied)
for the full JSON shape.

`context` and `model` for such a role come from the same probe: the window and
the model id the serving peer advertised for its own lane (`model` since
0.81.3; before that a member advertised its own `.env`'s model id for a lane
it does not host, e.g. the retired 12B for a Spark serving a 26B on
2026-09-19). A pooled role publishes each one only when every named member
agrees; otherwise the member's local value stays.

**A role a member lacks is auto-wired to the mesh, not left to referral.**
Where the retired peer family required an operator to type
retired peer-origin/peer-proxy/peer-api-key keys by hand for each
dropped role, the mesh join derives the same forwarding automatically from
the roster: a role this box does not host, but a verified mesh member does,
is proxied to that member with no per-role config at all — `hand` included
(there is no never-proxied carve-out for it on the mesh path, unlike the
retired family's `NEVER_PROXIED_BACKENDS`). The one deliberate exception is
`GET /v1/realtime` — the WebSocket session route is **never** proxied
mesh-wide, exactly as it was never proxied under the retired peer family
(the #129 forwarder is POST-only). Every mesh forward is still **single
hop** — a request already carrying `X-Lobes-Proxied` is refused `508
proxy_loop` rather than re-forwarded — and every proxied answer carries
`X-Lobes-Mesh-Member: <name>` so a caller can always tell which member
actually served it. A role a member wants to keep off the mesh entirely can
be announced **private** — it is never handed out to another member's
auto-wiring, exactly as if that member did not exist for the role.

**`lobes init --shape gateway-only`** is the consumer-only end state this
work exists for: a box that hosts nothing locally (`hosts = []`) and answers
every role request purely from the mesh — no `PRIMARY_*`/`MULTIMODAL_*`/etc.
lane at all. See [`docs/deployment-shapes.md`](deployment-shapes.md) and
[`docs/machine-profiles.md`](machine-profiles.md) for the shape row.

**`lobes doctor` carries three mesh-aware findings**: `peer_family_retired`
(a deployment still setting a retired `<PREFIX>_PEER_*` key is told to
delete it and declare the mesh instead), `mesh_key_shell_mismatch` (the
invoking shell's `LOBES_MESH_KEY` disagrees with the deployed `.env` — a
stale export never changes what the running container dials with, so the
mismatch is meaningful even though it changes nothing deployed), and
`passthrough_missing` (a `.env` mesh key with no matching compose
passthrough line — the same silent-inert trap every other per-role knob in
this file has hit before).

**Rotating the join key is a fleet-wide restart**, not a per-pair credential
swap — see [`docs/secret-rotation.md`](secret-rotation.md#mesh-join-key).

**Member lanes: every member of a role is addressable as `{role}-{member}`.**
Beyond the plain role (`model=cortex`), every verified mesh member that
serves a role is exposed under `model={role}-{member}` — for example
`model=cortex-spark2` pins a request to the member named `spark2` in
`LOBES_MESH_NAME`. This covers agreeing-fingerprint members as well as
disagreeing ones; the older `{role}-{machine-name}` lanes for a disagreeing
member are a subset of it and keep their meaning. Behaviour:

- **A peer's name** forwards the request exactly once, signed with the join
  key and hop-marked, with the outbound `model` rewritten to the
  destination's own announced served id (the role name when it announced
  none) — never the backend name (`primary`), which no gateway accepts as a
  model id. The destination serves it locally and never re-balances it. A box
  that does not host the role resolves member lanes before its own pool, so
  it pins rather than pools them.
- **This box's own name** (`LOBES_MESH_NAME`) is served by the local lane and
  never forwarded, under the plain role's pressure policy (`429
  server_busy` + `Retry-After`). On a box that does not host the role, its own
  name is `404 role_infeasible`. A hop-marked arrival naming this box's own
  lane is served locally; one naming a peer lane gets the `508 proxy_loop`
  refusal.
- **A member announced but not yet probed** answers `503 role_unverified`
  with `Retry-After: 5`, as in the boot window above.
- **Unknown member** is `404 model_not_found`.
- **Exclusions:** `stt`/`tts` are reached by `/v1/audio/*`, not a model id,
  and `innereye` is unforwardable (`MESH_UNFORWARDABLE_ROLES`), so none takes
  a member suffix (`404 model_not_found`); `GET /v1/realtime` is never
  forwarded; a role announced `private` is stripped before verification and
  gets no lanes. `hand` is mesh-forwarded like any other role
  (`NEVER_PROXIED_BACKENDS` is empty) and gets lanes.
- **Discovery:** `GET /v1/models` lists every routable member-lane id
  (pending members excluded); `GET /capabilities` carries an additive
  per-role `member_lanes` list (this box included when it hosts the role;
  pending members excluded). With the mesh disabled, behaviour is
  byte-identical to before.

**What this does not do.** Plain `model=cortex` still does not spread load
across members: mesh-only pools build no replica cache, so the hosting box
keeps everything local. Fixing that is a parked follow-up; member lanes let a
caller choose a member explicitly in the meantime. **Status:**
VALIDATED live for `cortex` across spark, spark2 and the Thor, 2026-10-06
(`docs/evidence/2026-10-06-accept-mesh-member-lanes.txt`): engine counters
moved only on the named box from every front. The live run also found and
fixed two bugs in the forward (deviation d1). Still unit-tested only: the
self-lane pressure 429, the pending-member 503, and member lanes for roles
other than `cortex`.

> **Implementation status.** The code-level removal of the retired
> `<PREFIX>_PEER_*` family is done (t14): `lobes.gateway._config.build_config`
> no longer parses any of the singular or plural peer-origin, peer-proxy, or
> peer-api-key keys, and the replica-pool dispatch path reads the mesh
> roster as its candidate source instead. Only `lobes doctor`'s
> `peer_family_retired` finding still knows the retired key names, for
> catching a leftover value in an operator's `.env`. **No mesh behaviour
> described above has been live-validated** — every one of it is
> DECLARED/UNVALIDATED (the #108 rule) until an acceptance transcript for the
> actual join/heartbeat/approve/verify/pool/auto-proxy cutover lands under
> `docs/evidence/`. Treat this section as the target contract, not a report
> of measured behaviour.

## Retired: the operator-typed peer family (`<PREFIX>_PEER_*`)

Everything below this heading — proxy-lobes, the cortex replica pool, and
peer-only pools — was the operator-facing contract for cross-box reachability
**before** the mesh-brain join (above) replaced it. It is kept here, not
deleted, because the mechanisms it measured (fingerprint compatibility,
capacity-relative selection, single-hop forwarding, the `X-Lobes-Proxied-By`
marker convention) are exactly what the mesh's own verified-member pooling
and auto-wired proxying build on — the mesh generalizes this design to a
gossiped roster instead of a hand-typed pair, it does not invent a new one.
Every measured number and acceptance transcript cited below (the 2026-08-25
Spark+Thor replica-pool run, the 2026-08-30 Orin peer-only-pool run, and
every throughput figure in between) remains true of the retired mechanism as
measured; none of it is a claim about the mesh, which is DECLARED/UNVALIDATED
per the note above.

**Operators: do not declare new `<PREFIX>_PEER_ORIGIN`/`_PEER_ORIGINS`/
`_PEER_PROXY`/`_PEER_API_KEY`/`_PEER_API_KEYS` values.** Declare the mesh
(`LOBES_MESH_KEY`/`LOBES_MESH_NAME`/`LOBES_MESH_SEEDS`) instead. The gateway
no longer parses any of these keys at all (t14) — a leftover value in an
existing deployment's `.env` is silently inert, and `lobes doctor`'s
`peer_family_retired` finding is what flags it.

The full mechanism detail (kept for the reasons above) follows.

### Proxy-lobes: the third lobe state (opt-in)

A dropped role (`<PREFIX>_FEASIBLE=false` — see
[`docs/deployment-shapes.md`](deployment-shapes.md)) has always had two
states: **awake** (this box serves it) and **asleep** (referral-only — a 404
`role_infeasible` naming the peer that hosts it, when one is declared).
Proxy-lobes (issues #115/#127, phase 1) adds a third: **proxy** — this box
*forwards* the request to the declared peer on the caller's behalf, instead of
404ing.

**Arming it is a second, deliberate opt-in step.** Declaring a peer origin
(`<PREFIX>_PEER_ORIGIN`) alone stays referral-only, unchanged — see
[Honest referral](deployment-shapes.md#honest-referral-to-the-peer-that-hosts-a-dropped-role-opt-in).
Setting the matching `<PREFIX>_PEER_PROXY=true` arms the gateway to dial that
origin itself — but only for a name that is *also* declared infeasible *and*
has a declared origin; a knob with neither is inert.

**The pairwise credential model — O(machines), not O(pairs).** One *inbound*
key per box (`GATEWAY_API_KEY`, above); one *outbound* key per dropped-role
peer (`<PREFIX>_PEER_API_KEY`) — the value you put there is **the peer's own
inbound `GATEWAY_API_KEY`**, never a caller's forwarded key and never this
box's own key. Because every box mints exactly one inbound key, and every box
that dials it simply carries a copy of that same value as its outbound
credential, key material scales with the number of **machines**, not the
number of proxy relationships: an N-box mesh needs N inbound keys total, and
a box that proxies to M peers holds (at most) M copies of those peers'
existing keys — never a uniquely-minted secret per pairing. The caller's own
`Authorization` (which authenticated it to *this* box, via the inbound gate)
is always stripped before the forward, and the peer's key is attached only
when one is declared — a caller's credential never reaches a peer.

**Transport assumption.** Peer origins are dialed over plain HTTP, exactly
like a local backend — the gateway does no TLS termination or certificate
validation of its own on this path. This is safe only when boxes reach each
other over a private, trusted network — a tailnet (e.g. Tailscale), a VPN, or
an isolated LAN — never the raw public internet. Confidentiality of the
pairwise keys and payloads in transit is the tailnet/tunnel's job at this
layer, not the gateway's; the gateway's own contribution is authenticating
*which* box is calling, not encrypting the call.

**First-class audio lanes (issue #129).** `stt`/`tts` ride the same channels
— `STT_`/`TTS_FEASIBLE` (absent = feasible, the sleeping-lobe default, so
every pre-#129 deployment is byte-identical), `*_PEER_ORIGIN`, `*_PEER_PROXY`,
`*_PEER_API_KEY` — with three audio-specific mechanics, because the audio
namespace is **path-routed, not model-routed**:

- **Per-endpoint routing.** `/v1/audio/speech` is the tts lane and
  `/v1/audio/transcriptions` the stt lane, and they move between boxes
  independently — the live ask this shipped for is Chatterbox (tts) on a peer
  while Parakeet (stt) stays local, which the one namespace-wide `AUDIO_URL`
  cannot express. `AUDIO_URL` remains the local-bridge lane for whatever this
  box serves itself; a proxied lane takes precedence for its endpoint only.
- **Verbatim forward.** An audio forward carries the caller's body untouched
  (multipart upload or TTS JSON — no model rewrite); everything else matches
  the core-role forward exactly: caller `Authorization` stripped, pairwise key
  attached, `X-Lobes-Proxied` single-hop guard (508 `proxy_loop`),
  `X-Lobes-Proxied-By` attribution.
- **Capabilities-probed readiness.** Audio roles never appear on a gateway's
  `/v1/models` (nothing to request by `model` name), so the peer probe reads
  the peer's `GET /capabilities` and requires the role's own `ready: true`.
  A declared-off, unproxied lane 404s `role_infeasible` (with `hosted_by`
  when a peer is declared) and is not advertised in `/status` endpoints.

Cross-box audio is **DECLARED/UNVALIDATED** until the live Spark→Thor
acceptance transcript lands under `docs/evidence/` (the #108 rule).

**Marker headers.** Every proxied departure carries `X-Lobes-Proxied:
<backend name>` (the hop marker, consulted only by the loop guard below);
every response the branch produces — a relayed 2xx/4xx, the peer-down 503,
the peer-declined 404 — carries `X-Lobes-Proxied-By: <peer origin, verbatim>`,
so a caller can always tell a proxied answer from a locally-served one, which
never carries the header. The loop refusal itself (below) carries neither —
nothing was actually proxied.

**Single hop only.** A request that *arrives* already carrying
`X-Lobes-Proxied` and would depart again via this branch is refused: `508
proxy_loop`, naming both hops, zero outbound attempts. Two boxes
misconfigured to proxy to each other fail fast instead of ping-ponging
forever. A marked arrival whose role is served *locally* is unaffected — the
marker only gates the proxy branch.

**Failure modes mirror the single-owner rules (issue #91 — never a
cross-model fallback):**

| Peer outcome | Response |
|---|---|
| refused / timeout / ≥500 | retryable **503** `backend_unavailable` + `Retry-After` — the same owner-down convention a down local backend gets |
| `404 role_infeasible` (the peer *also* dropped the role — a misdeclared referral) | terminal **404**, message rewritten to name the declining peer; no second hop is ever attempted |
| any other 2xx/4xx | relayed verbatim, including the peer's own `429` pressure shed |

**Pressure is the peer's job.** A proxied request bypasses this box's own
swap/iowait pressure policy entirely (issue #85) — pressure describes *this*
box's load, and the model runs on the peer, whose own gateway applies its own
policy when the forward arrives. Shedding here too would gate the role a
second time, against the wrong box's load.

**`/v1/models` and `GET /capabilities` only advertise what the peer honestly
serves.** A background thread probes the declared peer and lists the proxied
id on *this* box's `/v1/models` only when the peer honestly serves it —
issue #92 ("advertised implies reachable") extended across a box boundary. `GET
/capabilities` mirrors this: a proxied role reports `"proxied": true`
alongside `"hosted_by": "<peer origin>"`, and its `ready` reflects the live
peer-probe verdict, never a hardcoded `true`. See
[`docs/colleague-stack.md`](colleague-stack.md#a-third-role-state-proxied)
for the role-contract view.

**The advert is the PEER's, not a local guess (issue #220).** That background
probe reads the peer's own `GET /capabilities` and relays the role entry's
`ready` **and** `context`. Both halves fix a measured lie. On the DGX Spark,
2026-08-27, `associate` advertised `ready:false, context:1048576` against an
Orin reporting `ready:true, context:128000` and serving the seat in 0.6 s:

- *`ready`* — the probe used to require the peer's `/v1/models` to list the
  id this box forwards. That is unsatisfiable whenever the box forwards an
  **alias** rather than a raw checkpoint id, which `associate` must do (see
  below). The `/v1/models` check is **kept as a fallback** for a peer with no
  `/capabilities` entry for the role — an older lobes gateway, or a bare vLLM
  someone pointed a peer origin at — so no working deployment loses its
  signal.
- *`context`* — a role this box does not host has no
  `<PREFIX>_MAX_MODEL_LEN` in this box's `.env`, so the local computation fell
  through to the **catalog's native ceiling**: the checkpoint's maximum, not
  the window the peer chose to serve. A peer that reports no usable context
  leaves the local answer exactly as it was.

Only a role in the peer-proxy set reads this channel; a role this box hosts
always computes its own context from its own `.env`.

**Address a proxied role by its ROLE NAME.** `model=<role>` — `associate`,
`senses`, `worker` — is the supported way to reach a proxied lane, and for
some lanes it is the *only* one. Two lanes can share a checkpoint (`worker`
and `associate` both serve
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, one checkpoint with two
public addresses of different authority), so the **raw model id is ambiguous**:
it resolves to whichever backend this box wires locally, which on a box that
hosts `worker` and proxies `associate` is the local `worker` — the proxied
role then 404s `role_infeasible` for the raw id and for the other role's name,
while `model=associate` routes correctly. This is why such a lane declares
`ASSOCIATE_SERVED_NAME=associate` (forwarding the alias, not the checkpoint
id), and in turn why the `/v1/models` readiness check above could never
succeed for it. Role-name addressing is the documented contract
([`docs/colleague-stack.md`](colleague-stack.md)); a raw checkpoint id is a
convenience that only survives while it is unambiguous.

**Default off, byte-identical.** With no `<PREFIX>_PEER_PROXY` set anywhere —
every deployment that predates this feature, and every referral-only
deployment today — this branch never fires: every response stays
byte-identical to the pre-proxy contract, exactly as a referral-only
deployment is already byte-identical to the pre-referral one.

**Scope.** Proxy-lobes' peer channels (`<PREFIX>_PEER_ORIGIN` /
`<PREFIX>_PEER_PROXY` / `<PREFIX>_PEER_API_KEY`) exist for eight prefixes —
the six Profile-machinery core roles (`PRIMARY_` / `MULTIMODAL_` / `MUSE_` /
`WORKER_` / `EMBED_` / `RERANK_`, i.e. `cortex`/`senses`/`muse`/`worker`/
`embedder`/`reranker`) plus the first-class audio lanes (`STT_`/`TTS_`, see
"First-class audio lanes" above) — mirroring the eight-name `FEASIBLE_ENV`
map exactly. See [`docs/openai-api.md`](openai-api.md#auth-and-exposure) for
the wire-level header/401 detail.

### Replica pools — one lobe, N replicas (opt-in, cortex-validated only)

Proxy-lobes (above) is one-peer-per-role: a dropped role forwards to exactly
the one box that hosts it. **Replica pools (issue #199)** generalize that to
N compatible replicas of a role a box *itself hosts* — the pool composes on
top of the **awake** or **proxy** state, it is not a fourth lobe state
(`docs/deployment-shapes.md`'s three states — awake / asleep (referral) /
proxy — stay exactly as documented). Two or more boxes serving the same
checkpoint (today: Spark and Thor, both `unsloth/Qwen3.8-27B-NVFP4` at
262144) can each answer `model=cortex` (or the raw served id) themselves
*or* on the other box's behalf, whichever is less loaded — so a caller
dialing either gateway gets served by whichever replica is actually free,
with no change to the request it sends.

> **Status: VALIDATED live 2026-08-25 (issue #108), cortex-only** — on the
> Spark+Thor NVFP4 pair, `docs/evidence/2026-08-25-accept-cortex-replica-pool-spark-thor.txt`:
> three concurrent requests to one front served by the peer at 19.1 tok/s
> aggregate vs the 11.0 tok/s single-owner baseline, busy→forward, peer-down
> continuity, and single-hop all measured. Two divergences are recorded there
> rather than hidden: a raw-id request under local *pressure* is not
> forwarded (the pressure gate is tier-alias-only — issue #215), and affinity
> yields whenever the preferred replica's box turns busy. Every other pooled
> role stays declared/unvalidated. The pre-pool baseline this is measured
> against:
> `docs/evidence/2026-08-25-baseline-cortex-single-owner.txt` — three
> concurrent `model=cortex` requests to one gateway queued to **11.0 tok/s
> aggregate** while the Thor sat idle, and the dialed box's own alias
> requests shed **429** under organic iowait pressure with the peer
> unconsulted. A pooled embed/rerank/senses/worker/muse/hand/stt/tts
> deployment is likewise declared-unvalidated — the plural peer family below
> is generic across all nine role prefixes, but only `cortex` on the
> Spark+Thor pair has (or will have) a live acceptance run. The Orin's
> llama.cpp `Q4_K_M` cortex is exempt from the pool entirely — it stays a
> separately-addressed candidate; a llama.cpp replica needs its own
> `/status` field mapping before it could ever be compatible.

#### Peer-only pools — a role this box hosts NOWHERE

The pool above forwards a role a box *hosts*. A box that hosts the role
**nowhere** used to have no such choice: its dropped role took the
referral/proxy branch, which forwards to the **singular**
`<PREFIX>_PEER_ORIGIN` and therefore pins every request to one peer — even
when several equally-good replicas were declared. Measured on the Jetson AGX
Orin, 2026-08-30: every `model=cortex` request answered 200 with
`X-Lobes-Proxied-By` naming the same peer, while the Spark and Thor each
published two compatible, ready cortex replicas.

A **peer-only pool** closes that. Declare the plural family on a box whose
role is `FEASIBLE=false` and the gateway places each request across the
declared replicas instead of pinning:

```bash
# On the Orin (hosts no cortex; both peers do):
PRIMARY_FEASIBLE=false
PRIMARY_PEER_ORIGIN=http://spark.example.ts.net:8001    # REQUIRED, see below
PRIMARY_PEER_API_KEY=<spark's inbound GATEWAY_API_KEY>
PRIMARY_PEER_ORIGINS=http://spark.example.ts.net:8001,http://thor.example.ts.net:8000
PRIMARY_PEER_API_KEYS=<spark's key>,<thor's key>
```

Four rules make it safe, and each one is a decision with a reason:

- **Peers agree with each other.** With no local lane there is nothing to
  compare a peer against, so the **first READY peer in declaration order**
  supplies the reference fingerprint and every other declared peer is
  compared to it — the same disqualifying fields, the same field-naming
  reason strings. Declaration order, not probe order, so the verdict does not
  move with network timing. The replica that supplied it is published with
  `reason: "fingerprint reference"`. Peers that disagree leave nothing
  compatible; an unknown never pools silently (#199 h11 restated).
- **The singular origin is REQUIRED.** `hosted_by` — the honest referral —
  is read from `<PREFIX>_PEER_ORIGIN`, so declaring only the plural channel
  would arm a pool and silently drop the referral at the same time.
  Plural-without-singular is refused at startup with a named
  `ReplicaConfigError`. (A pool on a role the box *hosts* needs no singular
  origin — it publishes no referral at all.)
- **Never worse than today.** Nothing selectable — no ready peer, or peers
  that disagree — falls through to the existing singular-proxy forward; with
  no singular origin the terminal 404 `role_infeasible` is byte-identical to
  the pre-pool contract. The pool is an optimisation, never a new failure
  mode.
- **The singular credential is inherited.** The two key channels parse
  independently, so a box that has been forwarding on `<PREFIX>_PEER_API_KEY`
  would otherwise start sending *no* `Authorization` to that same peer the
  moment plural origins were added. The replica whose origin **is** the
  singular peer inherits the singular key; any other replica needs its own
  positional slot.

Two surfaces follow the placement. `GET /capabilities` folds the advert
across the set — `ready` is true when **any** compatible replica is ready
(not when one probed peer is), and `context` is the fingerprint-agreed
window rather than the catalog ceiling (the #220 lie in a new costume).
`GET /v1/models` lists a pooled dropped role on that same evidence, so a
plain OpenAI client that never reads `/capabilities` can discover it; the
entry disappears again when every replica goes unready. `feasible` stays
`false` throughout — pooling does not make a box a host.

Local **pressure** is not re-applied: a peer-only pooled request sits on the
same side of the pressure gate as the singular proxy branch, because
this box's swap/iowait says nothing about a model it does not run. The
single-hop guard is unchanged — an arriving `X-Lobes-Proxied` request is
never placed and still answers 508 `proxy_loop`.

> **Status: MECHANISM VALIDATED live 2026-08-30 on the Jetson AGX Orin
> against the Spark and Thor
> (`docs/evidence/2026-08-30-accept-peer-only-pool-orin.txt`); THROUGHPUT
> BENEFIT DISPROVEN on that pair.** Placement across both peers, the
> reference rule (the Thor became the reference when a replica declared
> ahead of it was unreachable), credential inheritance (the Spark runs an
> inbound gate and every placement onto it authenticated), the
> nothing-selectable fall-through, the markers, the advert fold
> (`ready` false→true, `context` 1048576→262144) and continuity with a
> replica down are all measured. **Aggregate throughput is not**: the pool
> ran 51% slower at 4 concurrent requests and 3.5% slower at 8 than pinning
> to one peer, because it balances by QUEUE DEPTH while those two replicas
> differ in SPEED by 4.4x (Spark 48.9 tok/s vs Thor 11.0 tok/s
> single-stream). Both DO publish a capacity — 2.0 each, calibrated, and
> intentional — but `<PREFIX>_MAX_ACTIVE` is a CONCURRENCY figure: nothing in
> the fingerprint or the capacity model expresses SERVICE RATE, so equal slot
> counts rank equal however differently the two boxes actually produce
> tokens. `build_replica_caches` also builds each `PeerReplica` with no
> weight, so a pooling box has no channel to declare what a peer is worth
> even if it knew. Both are gaps in #199's capacity half that the peer-only
> pool inherits rather than causes. **Do not claim a throughput benefit for
> a heterogeneous pair.** The live run also caught a real defect before
> merge: the first build placed 4/4 onto one peer because the branch dialled
> without counting the dispatch, so every concurrent arrival read the same
> idle snapshot and stampeded.

**Declaring a pool — the plural peer family.** Beside each role's existing
singular `<PREFIX>_PEER_ORIGIN` (proxy-lobes, above), a new **plural**
channel declares a whole set of same-role replicas:

```bash
# On the Spark (lists the Thor; the Thor has no inbound GATEWAY_API_KEY):
PRIMARY_PEER_ORIGINS=http://thor.example.ts.net:8000
PRIMARY_PEER_API_KEYS=
GATEWAY_SELF_ORIGIN=http://spark.example.ts.net:8001

# On the Thor (lists the Spark; the Spark DOES gate inbound):
PRIMARY_PEER_ORIGINS=http://spark.example.ts.net:8001
PRIMARY_PEER_API_KEYS=<spark's own inbound GATEWAY_API_KEY>
GATEWAY_SELF_ORIGIN=http://thor.example.ts.net:8000
```

- `<PREFIX>_PEER_ORIGINS` is comma-separated, one entry per replica peer (the
  peer set differs per box — each box lists the *others*, never itself, so
  no hostname is ever the same across two boxes' declarations).
- `<PREFIX>_PEER_API_KEYS` is **positional** against `_PEER_ORIGINS` — index
  *i* is the outbound key for replica *i*, exactly the peer's own inbound
  `GATEWAY_API_KEY` (never a value minted per pairing, same O(machines) rule
  as proxy-lobes). An **empty slot is legal** (`k1,,k3` — the second peer has
  no inbound gate, e.g. the Thor today); a key list **shorter or longer**
  than the origins list is a startup `ReplicaConfigError` naming the prefix,
  not a silent unauthenticated forward.
- `GATEWAY_SELF_ORIGIN` is this box's own operator-typed origin (the #92
  never-derived rule, same as every peer origin) — it is what a *local*
  answer's `X-Lobes-Served-By` names. Unset, local answers say `local` and
  the pool still works.
- Every deployment that never sets `<PREFIX>_PEER_ORIGINS` anywhere is
  **byte-identical** to the pre-pool release: no `replicas` key, no new
  headers, no behavior change.

**Live-probed compatibility, not catalog trust.** A background `ReplicaCache`
thread (the same daemon-thread/O(1)-`current()` pattern as the existing
readiness cache — no probe ever runs on the request path) reads each local
lane's own `GET /v1/models` (served id, `max_model_len`) and each peer
gateway's `GET /status` (busy, backend health, `metrics.running`/`waiting`)
and `GET /capabilities` (that peer's own fingerprint, fetched with the
declared peer key). Two replicas are **compatible** only when served id,
quantization, max context length, and runtime all agree — an `unknown` on
either side disqualifies. `kv_cache_dtype`, the reasoning/tool-call parser,
and speculative/draft config (`LANE_FINGERPRINT_SUFFIXES` in
`lobes/gateway/_config.py`) are recorded as **informational** fields on the
fingerprint, never disqualifiers — the Spark+Thor pair differs in exactly
these (Spark `fp8` KV + DSpark draft, Thor `auto` KV + MTP draft) and pools
anyway, by explicit operator decision, not bit-equivalence. An incompatible
peer still appears in the `replicas` list, with `compatible: false` and a
`reason` naming the differing field — never silently pooled.

**Selection is capacity-relative (capacity-relative-pool-routing,
2026-08-27).** A candidate is selectable when it is `compatible`, `ready`,
and NOT FULL — "full" meaning its active count (`running + waiting`) has
reached its own CAPACITY, not a peer's host-level pressure verdict (see the
d1 paragraph below). Every selectable candidate is then ranked by
utilisation, `(running + waiting) / capacity`, ascending; a local replica
that is ready and idle always wins a tie (locality); a declared
`X-Lobes-Affinity` request header is honoured — sticky to a
rendezvous-hashed preferred replica — only when that replica is selectable
and not worse-placed than the best candidate by more than a declared margin
(1.0). No candidate selectable at all → `Selection(None, "none")`. This is
deliberately NOT learned routing (no latency EMA, no history, no clock) —
that stays parked in issue #128.

A box's **capacity** is `<PREFIX>_MAX_ACTIVE` from its own `.env` — a
MEASURED throughput knee from `lobes calibrate <role> [--apply]`, explicitly
**not** `<PREFIX>_MAX_NUM_SEQS` (vLLM's OOM safety cap, a number chosen to
avoid running out of memory, not to describe useful throughput) and not
vLLM's KV-derived concurrency ceiling either (the "N.NNx concurrency at
depth D" figures elsewhere in this doc) — both are numbers chosen for other
reasons, and conflating either of them with capacity is the specific
confusion this work exists to prevent. A box learns its own capacity from
`.env`; it learns a PEER's the same way it learns everything else about that
peer — **self-published on the peer's own `/status`** at
`backends[].capacity`, picked up by the probe `ReplicaCache` already runs
every refresh interval, so declaring a pool stays O(machines) in config,
never O(pairs). An **absent** `capacity` key means *uncalibrated* —
deliberately distinct from a *declared* `1.0`, which is a real one-slot
capacity (an engine that admits one request at a time) and is honoured as
one. Because those two states share a `weight` of `1.0`, "was a capacity
published?" is carried by its own `calibrated` field on the replica row and
is never inferred from the weight's value. An uncalibrated replica is never
full (an unpublished capacity must never make a replica unselectable) and
ranks, for ranking purposes only, at the median of the calibrated capacities
present in the same candidate set — not at `1.0`, which would otherwise
systematically drain a mixed-version fleet toward whichever boxes happen to
be calibrated (an uncalibrated peer at one active request would rank 8x
worse than a calibrated weight-8 peer at the same load, read literally). A
*calibrated* one-slot replica, by contrast, is genuinely full at one active
request and drops out of selection until it finishes.

Because capacity is peer-CONTROLLED input that the ranking arithmetic
DIVIDES by, an ingested capacity is **clamped** to a configured ceiling
(`CAPACITY_CLAMP_MAX = 64.0`, chosen to sit above every concurrency figure
this fleet has ever measured) — a peer publishing an inflated number would
otherwise score a near-zero wait at every load level and silently vacuum the
entire pool, a black hole with no error anywhere. The clamp is never silent:
it is recorded in that replica row's `reason` field (e.g. `"capacity
clamped: 128 -> 64"`), observable from `/capabilities` rather than inferred
from traffic patterns. A single **`GATEWAY_CAPACITY_KILL_SWITCH`** env knob
pins every resolved capacity — local and peer alike — back to the `1.0`
sentinel fleet-wide, reproducing today's ranking exactly while leaving the
pool armed and still forwarding; it exists because the only other rollback,
un-declaring every `*_PEER_ORIGINS`, would trade away load balancing
entirely just to escape one bad capacity number.

Probed load is up to one refresh interval (5s) stale, and an accurate
capacity makes a stale snapshot WORSE, not better: at yesterday's uniform
weight of 1.0, ties resolved to local and a burst of concurrent arrivals
stayed put; once ranking is genuinely capacity-relative, a burst would
otherwise pile onto whichever replica the last probe saw as least-full,
before the next probe corrects it. So each box also counts its OWN
outstanding dispatches at the moment they are made — incremented before
dial, released on completion including the error/retry paths — and
**reconciles** that local bookkeeping against the probed number, so the 5s
snapshot self-corrects between probes rather than only after one.

Reconciliation rather than addition, because a probe and a local token can
each see the same request and both naive rules are wrong in a measured way.
A dispatch is registered *before* the dial, so a probe completing in the
window before the request reaches the engine sees neither it nor (if the
token were discarded as "older than the probe") the local count —
recreating the very burst undercount the counter exists to prevent. In the
other direction, a probe can keep reporting load from a burst that has
already finished: the t10 acceptance run measured a peer read at `run=2`
from a completed burst, which at capacity 2 read as *full*, made the peer
unselectable, and dropped one run in five back to single-box throughput
(50.82 tok/s against 98.6). So each of this box's dispatches is bucketed
against the probe's own timestamp: one started after it is added outright;
one started before it and still running is added only insofar as the probed
count cannot account for it; and one started before it and *finished* after
it is subtracted, because our own completion is first-hand evidence the
probed number is stale. Both corrections are bounded by the probed count, so
this box never invents load a replica never reported and never cancels more
than it did — and a fresh probe is authoritative again within one interval.

A box also counts local work it did **not** place: a single-hop arrival
forwarded by a peer makes no placement (it is served here or refused, never
re-selected), but it occupies this engine exactly like a locally-placed
request, so it is counted too. The in-flight tally is a record of what the
engine is executing, not of what the router decided.

Every choice still carries a reason from the closed vocabulary: `local-idle`
| `peer-less-loaded` | `local-busy-forwarded` | `affinity` | `sole-ready` |
`none` — **unchanged in membership, but `peer-less-loaded` is REDEFINED.**
It used to mean "the peer has fewer active requests"; it now means "the peer
is less loaded *relative to its own capacity*" (lower utilisation) — so a
peer with MORE active requests than this box can legitimately win it, if it
has more headroom. `peer-less-loaded` is also now the reason emitted when
the local replica is excluded from selectability for being FULL — a state
that previously could only arise from a pressure verdict, and reported
`local-busy-forwarded`. **A caller parsing the old closed set: the
vocabulary is the same six strings, but the meaning behind one of them
changed** — see `lobes/gateway/_selection.py`'s module docstring and
`lobes/gateway/server.py`'s header-contract comment (where
`ROUTE_REASON_HEADER`/`ROUTE_LOAD_HEADER` are declared) for the in-code
version of this same statement.

**Candidacy no longer depends on a peer's host-level pressure verdict, AND
receiving a pooled arrival no longer sheds on host pressure alone — a
two-sided change (deviation d1).** Before this work, a peer's `busy` flag
(derived from ITS OWN swap/iowait reading) excluded it from the pool
outright — which is how a fully idle DGX Spark (`running=0, waiting=0`) got
evicted for a ~60% iowait reading traced to one sleeping desktop terminal
cgroup with zero block I/O ever charged. Candidacy now gates on capacity
utilisation (`active >= capacity`) instead — the same fact the fullness
check above uses — never on a peer's pressure verdict; a peer under GENUINE
pressure with a FULL engine still ranks last, since decoupling candidacy
from the verdict must not make an actually-saturated box look attractive.
The receiving side had to change too, or the fix was only half real: a box
that forwarded to a peer which then shed the forwarded request on its OWN
iowait reading alone had just wasted a round trip for the same 429. So a box
no longer sheds a *pooled* arrival on host iowait alone; shedding remains on
`swap > 75%` and on the same capacity-full check (`active >= capacity`) that
gates candidacy. For a **single-owner** role a 429 is honest backpressure,
but for a **pooled** role it is a lie whenever some replica has room — which
is why the carve-out is pooled-only; an unpooled role's shed decision is
untouched. `lobes status --pressure` / `/status`'s `mode` still report the
host's swap/iowait state exactly as honestly as before — only the shed band
that ACTS on it narrowed, and only for pooled roles.

**Dispatch and markers.** The pool path applies identically whether the
request names the role alias (`model=cortex`) or the raw served id
(`model=unsloth/Qwen3.8-27B-NVFP4`) — every deployed Culture consumer pins
the raw id, so an alias-only pool would never see a real caller. Every
pooled answer carries exactly one of:

| Header | Meaning |
|---|---|
| `X-Lobes-Served-By` | this box's own `GATEWAY_SELF_ORIGIN` (or literal `local` if unset) — present on every LOCALLY-served pooled answer |
| `X-Lobes-Proxied-By` | the peer origin that actually served it — present on every FORWARDED pooled answer, exactly as proxy-lobes already defines it |
| `X-Lobes-Route-Reason` | the selection reason (above) — present on EVERY pooled answer, local or forwarded |
| `X-Lobes-Route-Load` | the capacity/utilisation the placement actually used, e.g. `active=1; capacity=8; utilisation=0.125; calibrated=true` — present on EVERY pooled answer; `calibrated=false` marks the neutral substitute rather than a measured one-slot capacity |
| `X-Lobes-Route-Attempts` | how many replicas were actually dispatched to — present ONLY when more than one (a pre-dispatch retry happened) |

plus one request-side header a caller may set: `X-Lobes-Affinity` (forwarded
to whichever peer is chosen, so a session can stick to one replica while it
stays selectable). An inbound request already carrying `X-Lobes-Proxied` is
served by the LOCAL replica only, single-hop, exactly as proxy-lobes — `508
proxy_loop` only when this box has no local replica for the role at all.

**Pressure integrates, it doesn't compete.** Under this box's own
swap/iowait pressure, a pooled request that would have shed `429` is instead
forwarded to a selectable peer; the `429 busy` + `Retry-After` (with
`X-Lobes-Route-Reason: none`) is reserved for "no replica anywhere is
selectable" — never a mid-tier substitution (issue #91 still holds: no
cross-model fallback, only cross-*replica* of the identical model). At most
**one** forward happens per request: a peer's own `429`/4xx relays straight
back to the caller and is never retried locally, so two mutually-busy boxes
cannot ping-pong.

**Failure modes, extending the proxy-lobes table above:**

| Outcome | Response |
|---|---|
| Local busy, a peer selectable | forward; `200` + `X-Lobes-Proxied-By` + `X-Lobes-Route-Reason: local-busy-forwarded` |
| Local busy, no replica selectable anywhere | the unchanged `429 busy` + `Retry-After`, `X-Lobes-Route-Reason: none` |
| Chosen replica refuses / times out / ≥500 BEFORE any response body | retry the next selectable replica once each; all exhausted → `503 backend_unavailable` listing every attempt in `error.attempts` |
| Chosen replica drops mid-stream (after a 2xx body started) | the client's stream ends; nothing is replayed and no other replica is tried |
| Inbound request already marked `X-Lobes-Proxied` | served by the LOCAL replica only; `508 proxy_loop` if none exists here |

**Compose passthrough + doctor.** `<PREFIX>_PEER_ORIGINS`,
`<PREFIX>_PEER_API_KEYS`, `GATEWAY_SELF_ORIGIN`, and the five declared
fingerprint knobs (`<PREFIX>_QUANTIZATION` / `_KV_CACHE_DTYPE` /
`_REASONING_PARSER` / `_TOOL_CALL_PARSER` / `_SPECULATIVE_CONFIG`) all ride
the gateway service's environment passthrough in the packaged
`docker-compose.yml`, exactly like every other per-role knob — the 2026-07-17
`MUSE_*` trap (a `.env` key set with no compose passthrough, silently never
reaching the container) applies here too. `lobes doctor`'s `gateway_passthrough`
finding flags a deployed compose missing any of these while `.env` sets
them; the remedy is always **re-scaffolding** (`lobes init --apply`), never a
hand-patch — doctor never edits `docker-compose.yml` itself.

**Discovery.** `GET /capabilities`, `lobes capabilities --replicas`, and
`lobes endpoint <role> --replicas` render an additive per-role `replicas`
list (origin, local, ready, busy, running, waiting, compatible, reason,
fingerprint) and a `fingerprint` object, plus a "would choose: `<origin>`
(`<reason>`)" line derived from the same `select_replica` function the
gateway itself calls — see
[`docs/colleague-stack.md#capabilities-schema`](colleague-stack.md) for the
JSON shape. A payload built with no declared pool has no `replicas` key at
all and is byte-identical to the pre-pool contract; `lobes route` (the
task→tier classifier) is untouched — this view lives on capabilities/endpoint,
not route.

**Rollback.** Delete the `*_PEER_ORIGINS` line (and, if set,
`GATEWAY_SELF_ORIGIN`) from `.env` and recreate the gateway container. There
is no migration and no persisted state — every response reverts to
byte-identical pre-pool behavior immediately.

### Supported catalog vs. warm backends

Two questions that look alike but aren't:

- **What's loaded right now?** — the model(s) actually in GPU memory. The live
  source is `GET /v1/models` (OpenAI-standard; one model in single-model mode; the
  generate primary plus the embedding + reranker gears in the fleet); `lobes fleet
  status` queries it. It changes when you
  `lobes switch` or bring the fleet up/down. (`lobes status` / `lobes whoami`
  instead report the model the deployment is *configured* to serve — from `.env` —
  plus container health, which is configuration, not a live `/v1/models` query.)
- **What's *supported* (what can I warm up)?** — the curated catalog of "gears"
  lobes knows how to serve, from `lobes overview --list` or
  `GET /v1/models/supported`. Each entry is tagged `load-tested` (proven on this
  box) or `configured` (declared, not yet proven). It's **static** — defined in
  `lobes/catalog.py`, shipped in the wheel, unchanged by what's running. On
  the gateway endpoint each entry also carries a runtime-computed `loaded` /
  `default` flag.

Mnemonic: the catalog is *what's on the menu (and which dishes we've cooked)*;
`/v1/models` is *what's hot now*.

## Verbs

```bash
lobes init --fleet --apply        # scaffold compose + .env + Dockerfile.gateway
lobes fleet up --apply            # docker compose up -d --build, wait for gateway /health
lobes fleet status                # each container's state + gateway /health + /v1/models
lobes fleet files                 # the resolved docker compose -f chain (read-only)
lobes overview --live             # live dashboard: online / offered / busy + usage + endpoints
lobes fleet down --apply          # docker compose down
```

`lobes fleet up` / `down` are **dry-run by default**; pass `--apply` to commit.
`--compose-dir` overrides the deployment dir (default `$LOBES_DIR` or
`$HOME/.lobes`). `lobes fleet status` is read-only — it reports the *warm*
backend(s) (`/v1/models`); for the full set you can switch to, use
`lobes overview --list` / `/v1/models/supported` (see above).

`lobes fleet files` is the read-only **chain authority surface** (#137): it
prints exactly the `-f` argv tokens every lobes verb hands to `docker compose`
(base + audio overlay + shape override + the operator's own
`docker-compose.override.yml`, in that order), one token per line — empty for a
plain deployment, where compose's own base+override auto-discovery is the
faithful chain. Shell scripts consume it (`mapfile -t files < <(lobes fleet
files --compose-dir "$dir")`) instead of re-implementing the chain, so they
cannot drift from the CLI by construction.

`lobes overview --live` is the read-only **live dashboard**: it reads the gateway
`/status` (or, against a bare single-model server, that server's `/metrics` +
`/health`) and prints what is **online** (per-backend health), **offered**
(models, task families, endpoints), **busy** (in-flight / queued requests), and
cumulative **usage** (prompt/generation tokens, finished requests by reason). HTTP-only, so it
works against a local deployment or a `lobes tunnel` hostname alike; it degrades
gracefully when a backend or its metrics is unreachable.

**`lobes switch` does not drive the fleet** — it rewrites the single-model
`VLLM_*` keys. Change the fleet primary by editing the fleet `.env`
(`PRIMARY_MODEL` and its `PRIMARY_SERVED_NAME` / `PRIMARY_GPU_MEM_UTIL`
/ `PRIMARY_TOOL_CALL_PARSER` / `PRIMARY_QUANTIZATION`) and re-running `lobes fleet
up --apply`. (A fallback, when wired up, uses the parallel `FALLBACK_*` keys.)

## Memory

The fleet default is **four always-warm backends** — the 27B generate primary
(`main` tier), the Gemma 4 12B multimodal gear (`multimodal` tier), the 0.6B
embedding gear, and the 0.6B reranker gear. The 4B `minor` (back-compat `cheap`)
and the legacy 14B are opt-in compose profiles. Default budget — the
**"always-on duo"**, live-validated co-resident on the DGX Spark GB10
2026-07-02 (`docs/vllm-nightly-migration.md` §8):

| Gear | Model | Context | `--gpu-memory-utilization` | Approx GiB |
|---|---|---|---|---|
| `primary` (main) | `sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP` | **128K** (full native) | **0.30** | ~38 |
| `multimodal` (default-on) | `coolthor/gemma-4-12B-it-NVFP4A16`, native MTP on | **32K** (trimmed from 128K) | **0.14** | ~18 |
| `embed` | `Qwen/Qwen3-Embedding-0.6B` | 8K | 0.06 | ~7 |
| `rerank` | `Qwen/Qwen3-Reranker-0.6B` | 8K | 0.06 | ~7 |
| **Total (default)** | | | **0.56** | ~70 / 128 GB |

Opt-in gears (add to `COMPOSE_PROFILES`) — `minor`/`middle` still run the
pre-migration NGC image (see "Engine" above; t8 parked):

| Gear | Model | `--gpu-memory-utilization` | Approx GiB |
|---|---|---|---|
| `minor` (cheap, opt-in) | `Qwen/Qwen3.5-4B` | 0.10 | ~13 |
| `middle` (legacy, opt-in) | `nvidia/Qwen3-14B-NVFP4` | 0.12 | ~15 |
| `multimodal-coder` (opt-in) | `sakamakismile/gemma-4-12B-coder-fable5-composer2.5-MTP-NVFP4` | 0.12 | ~15 |

The 31B `muse` gear (`vllm-muse`, behind the `muse` compose profile) is
deliberately **not** in this table: it is never added on top of the default
duo — it only runs on a deployment shape that drops BOTH heavy default lobes
first (`thor-muse`), where its `util 0.55` was **measured** (2026-07-17 live
boot; the 0.40 hypothesis was refused with 0.6 GiB KV) though the full
acceptance run never landed. **`muse` is now additionally DORMANT** — no box
in the mesh currently hosts `thor-muse` (see
[`docs/colleague-stack.md`](colleague-stack.md) for the callout). See
[`docs/gemma-4-31b-nvfp4.md`](gemma-4-31b-nvfp4.md) and
[`docs/deployment-shapes.md`](deployment-shapes.md).

The 35B-A3B `worker` gear (`vllm-worker`, behind the `worker` compose
profile — forthcoming, thor-worker-lobe plan task t4) mirrors `muse`'s
placement exactly: it is likewise never added on top of the default duo — it
only runs on a deployment shape that drops BOTH heavy default lobes first
(`thor-worker`, forthcoming — task t7). Its `--gpu-memory-utilization` and
`--max-model-len` are **not yet measured**, so no value is declared here;
they are committed to the shape only once a live boot on the physical Jetson
AGX Thor produces them. See
[`docs/qwen3.6-35b-a3b-nvfp4.md`](qwen3.6-35b-a3b-nvfp4.md) and
[`docs/deployment-shapes.md`](deployment-shapes.md).

The **primary now serves its full 128K native context**
(`PRIMARY_MAX_MODEL_LEN=131072`, `PRIMARY_GPU_MEM_UTIL=0.30` — util-bound, not
context-bound, so the earlier 64K trim was not needed to hold this util) while
the default-on multimodal gear is **trimmed to 32K context**
(`MULTIMODAL_MAX_MODEL_LEN=32768`, `MULTIMODAL_GPU_MEM_UTIL=0.14`, down from an
earlier 128K/0.22 pairing) to free the KV headroom the primary's full context
needs (see "Always-on duo budget" below). Without the
multimodal gear (single-primary mode), restore `PRIMARY_GPU_MEM_UTIL=0.6` and
optionally `PRIMARY_MAX_MODEL_LEN=262144` for the full 256K solo footprint
(the load-tested default; see findings below).

### Always-on duo budget (live-validated, 2026-07-03)

Can `cortex` serve **128K** *and* `senses` serve **32K** co-resident on one GB10,
without either starving the other? **Yes** — live-validated on the DGX Spark GB10
2026-07-03 (#81 t12): `cortex` (27B MTP @128K, util 0.30) held **3.58×** measured
concurrency (18.02 GiB / 468,886-token KV cache) and `senses` (Gemma 4 12B @32K,
util 0.14) held **5.62×** (8.87 GiB / 184,084-token KV) — both healthy and
simultaneous, alongside embed + rerank (util 0.06 each). Default budget
`0.30 + 0.14 + 0.06 + 0.06 = 0.56`.

This confirms the 27B KV is **util-bound, not context-bound**: the prior
2026-07-02 pairing served `cortex` at 64K/util 0.30 (**6.36×**) and `senses` at
128K/util 0.22 (**4.67×**); the #81 rebalance to 128K/32K at the *same* primary
util simply trades cortex concurrency (6.36×→3.58×) for the longer context while
freeing KV headroom on the senses side (32K at util 0.14 keeps 5.62×). It
supersedes the #71 co-resident-safe fallback (8K context @ util 0.12 for the
multimodal gear — see
[`gemma-4-12b-nvfp4.md`](gemma-4-12b-nvfp4.md#live-validation-status-71)) that
predated the duo-budget retune.

The co-resident embedding and reranker gears are ~0.6B each at `*_GPU_MEM_UTIL=0.06`
(a couple GiB apiece), so they tuck into the remaining headroom without crowding
the primary; what does **not** co-fit is a second ~30B *generate* model (below).
That still leaves room for the OS and other processes.

`--gpu-memory-utilization` is a fraction of *total* unified memory, computed
independently per vLLM process (they don't coordinate). So **if you add a warm
fallback**, `PRIMARY_GPU_MEM_UTIL` + `FALLBACK_GPU_MEM_UTIL` must sum well under
1.0 — two ~30B NVFP4 models do **not** co-fit a GB10 that is also running other
services (the prior `0.40` + `0.35` co-residence default OOM-looped; that's why
the fallback was removed). **Validate live** (watch `spark memory` / `nvidia-smi`
at `lobes fleet up`; OOM is the top operational risk).

Note the throughput trade-off if you do co-resident two backends: decode is
memory-bandwidth bound and the bandwidth (~273 GB/s) is **shared** — two backends
decoding *simultaneously* split it. The gateway routes one request to one backend,
so a single client sees full speed.

## Live validation findings — DGX Spark (GB10), 2026-05-30

First live `lobes fleet up` of the 27B-primary + 35B-A3B-fallback pair on
`spark-f8a9` (a **shared** box: tritonserver/realtime-api, nova, reachy, mongo
also running, ~12–20 GiB baseline). Measured with `dgx-spark-cli` (`spark`):

| What | Result |
|---|---|
| **27B (primary) solo load → `/health`** | **~423 s (~7 min)**: weight load 160 s (28.25 GiB), profiling/warmup 55 s, CUDA-graph capture + KV ~200 s |
| 27B decode (batch=1, 512 tok) | **8.0 tok/s**; prefill 2,015 tok in 3.29 s |
| 27B footprint | **~75.5 GiB at util 0.6** (≈ 28 GiB weights + 42 GiB KV + 3.7 GiB CUDA graphs) |
| **35B-A3B (old fallback) load** | **Did not complete.** Co-resident: `CUDA error: out of memory` on engine init → 14+ restart crash-loop. Even *solo* (65 GiB free): crashed/stalled at "Loading safetensors 0%", never `/health` in 8+ min. No benchmark obtained. |
| Co-residence (27B + 35B-A3B) | **Not viable on this box.** 27B alone (~75 GiB) + 35B-A3B (~24 GiB weights + KV) + baseline services exceed the 121.7 GiB unified pool → OOM + swap thrash (swap hit 68 %). |
| **Mistral-24B (new fallback) solo load → `/health`** | **Loaded cleanly** (port 8001, util 0.4): 15.05 GiB weights, 30.69 GiB KV, ~49.6 GiB total. Decode **14.9 tok/s**; prefill 2,009 tok in 1.49 s; tool calling ✅. See [`docs/mistral-small-3.2-24b-nvfp4.md`](mistral-small-3.2-24b-nvfp4.md). |

**Conclusion (2026-05-30, scoped to this pairing) — the "two always-warm ~30B
*generate* models" premise needs a dedicated box.** On a GB10 shared with other
services, two ~30B NVFP4 models do not co-fit with usable KV caches. At the
time, the default fleet therefore served the **Qwen generate primary** at its
load-tested solo headroom (util 0.6, full 256K, ~75 GiB), with the tiny
embedding + reranker gears co-resident (util 0.06 each). If you genuinely need
two *~30B-class* warm generate models, run on a dedicated machine, pair two
small models, or wire the opt-in fallback (see "Adding a fallback") and drop
both utils. Single-model `lobes switch` (one warm at a time) remains the other
path for that case.

**Superseded by the always-on duo (2026-07-02).** This conclusion is about
pairing the 27B primary with a *second ~30B-class* model (35B-A3B / 24B
Mistral) — it does not rule out the Gemma 4 12B multimodal gear, which is
smaller and retuned for co-residency (see "Always-on duo budget" above). The
default fleet today runs **two** generate backends — `cortex` (the 27B
primary; **128K**, util 0.30) and `senses` (the 12B Gemma multimodal gear;
**32K**, util 0.14) — live-validated co-resident on this same GB10, per
`docs/vllm-nightly-migration.md` §8. (An earlier retune of this same duo ran
`cortex` at 64K/util 0.30 and `senses` at its full 128K/util 0.22 before the
current context rebalance flipped the trade-off in `cortex`'s favor — see
[`docs/colleague-stack.md`](colleague-stack.md#migration-before--after) for
the full before→after table.) The "one generate backend" constraint above
still applies to a *second ~30B-class* warm fallback (the opt-in path), not to
the `senses` gear.

**Fallback history.** The original 35B-A3B MoE fallback never loaded
([`docs/qwen3.6-35b-a3b-nvfp4.md`](qwen3.6-35b-a3b-nvfp4.md)); it was replaced
(2026-05-30) by the dense `RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-NVFP4`
(loads reliably, ~15 GiB weights —
[`docs/mistral-small-3.2-24b-nvfp4.md`](mistral-small-3.2-24b-nvfp4.md)). Even the
dense 24B stayed tight on a shared box, so the warm fallback was **removed from
the default fleet** — Mistral remains a selectable catalog candidate and the
documented opt-in fallback. The `0.55`/`0.30` → `0.40`/`0.35` util history above is
the record of that co-residence struggle.

## Coherence with the single-model verbs

The fleet `.env` mirrors `VLLM_MODEL` / `VLLM_SERVED_NAME` / `VLLM_TOOL_CALL_PARSER`
(= the primary's) so the read-only single-model verbs (`lobes status`,
`lobes whoami`, `lobes doctor`'s `env_coherence` check) stay sensible on a fleet
deployment. `culture.yaml`'s `model: vllm-local/unsloth/Qwen3.8-27B-NVFP4`
resolves through the gateway on `:8000` as the default.
