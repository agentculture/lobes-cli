# qwen4-35b-moe-recipe-on-thor

> Test Qwen4-35B-A3B on the mesh Thor via the mjolnir PR-92 recipe (RadixArk NVFP4 + DFlash2 drafter): pull/verify image + checkpoints, boot the `NVFP4_SFP8_DFLASH2_FG` config in a dedicated window (mjolnir lane stops; restart contingency planned), smoke it, run one gated bench perf sweep against the PR's published numbers, and land the acceptance transcript + devague frame so a keep-or-revert decision on the Thor's worker lane starts from evidence.
> instruction: The window: (1) pre-window (no lane stop): fetch pr-92, build the qwen4 image on the Thor, download both RadixArk checkpoints + tokenizer-compat; (2) open the window: mesh announce, docker stop the Inkling worker boot (SIGTERM, restart policy preserved), verify memory drained via free + gpu-mem-guard; (3) boot `NVFP4_SFP8_DFLASH2_FG` via mjolnir serve up --config `NVFP4_SFP8_DFLASH2_FG` (exactly one boot for the whole bench); (4) smoke: /v1/models lists Qwen/Qwen4-35B-A3B, 17\*23=391 known-answer, one tool call via qwen4 parser, `reasoning_content` streams; (5) gated mjolnir bench perf sweep at c1@0/32K (+ c4 if time), --repeat 2 discipline; (6) close: restore the pre-window serving state per the operator's keep-or-revert call, quote residue with sizes; transcript to docs/evidence/

## Audience

- The operator (ori) drives the mesh's role assignments; this window's evidence feeds the later keep-or-revert decision on the Thor worker lane, and the lobes docs (docs/qwen4-35b... to be authored) feed future fleet shapes
  - instruction: Write the transcript for the operator's keep-or-revert call; state every verdict with its delta

## Before → After

- Before: The Thor currently serves the mesh worker role from the Inkling-2-Mini boot (mjolnir-vllm container, port 6001, restart=no, up 2 weeks since 2026-11-29 window-2); super-worker (Nemotron Super VL) sits exited with restart=unless-stopped preserved as the revert path; the mjolnir checkout on the Thor is at main 6764b4d with pr-92 fetched locally (commit 7a433c0); 214 GiB disk free; no RadixArk checkpoints in any on-box HF cache yet (~47 GB NVFP4 + ~0.4 GB drafter to download)
  - instruction: At window open re-quote: docker inspect mjolnir-vllm (image, restart, ports), docker ps -a super-worker, free -g, df -h /
- After: After the window: the Thor returns to its pre-window serving state (Inkling worker boot restored OR super-worker per the operator's call at close), the acceptance transcript + bench records land in ~/git/mjolnir/benchmarks/history.jsonl on the Thor and the transcript in the lobes-cli repo docs/evidence/, and the frame carries measured-vs-published verdicts
  - instruction: At close: restore the pre-window boot per the operator's call, list residue (image ~40GB, checkpoints ~47GB, caches) with sizes, restore any docker update changes

## Requirements

- The recipe under test is mjolnir PR #92's `NVFP4_SFP8_DFLASH2_FG` config: checkpoint RadixArk/Qwen4-35B-A3B-NVFP4 (rev 7d83fac), drafter RadixArk/Qwen4-35B-A3B-Dflash2 (rev cb9d9b2), DFlash2 K=7, FULL decode graphs, PLE table in GPU memory, kv `fp8_e4m3`, gpu-memory-utilization 0.80, max-num-seqs 4, max-model-len 262144, parsers qwen4/qwen4 — per configs/Qwen/Qwen4-35B-A3B/`NVFP4_SFP8_DFLASH2_FG`/config.yaml + .env on the pr-92 branch (verified on thor: ~/git/mjolnir pr-92 commit 7a433c0)
  - instruction: Quote the config pins from pr-92 on-box files at window time; the download needs HF auth (the grant secret) for the RadixArk repos if gated
  - honesty: Verified only against on-box state and web sources as of 2026-12-14; any number quoted from the PR or the forum is upstream's claim, not this board's measurement until the window's bench lands
    - instruction: c2: the config pins (checkpoint revs, K=7, dtypes, util, parsers) are read verbatim from pr-92's config.yaml + .env on the Thor — verify by quoting the file at window time, since the PR branch can move
  - honesty: c2's pins match pr-92's config.yaml/.env verbatim at window time
    - instruction: Verify by quoting pr-92's config.yaml + .env at window time; the PR branch can move
- Mjolnir itself already supports Qwen4-35B-A3B on Thor: the PR-92 tree carries configs/Qwen/Qwen4-35B-A3B/{FP8,NVFP4}`_SFP8_DFLASH2_FG` with published bench numbers (NVFP4: decode c1 74.9 empty / 83.7 @32K tok/s, c4 197.7 aggregate, prefill 5.5K tok/s, tool-calls 92.0 / hard-mode 80.4), measured on a Thor with mjolnir bench perf/accuracy — the operator's 'Mjolnir may support already' is confirmed by the PR tree + NVIDIA forum post 391169
  - instruction: Prove support on-board: the boot itself + smoke; cite the PR + forum only as upstream claims
  - honesty: Verified only against on-box state and web sources as of 2026-12-14; any number quoted from the PR or the forum is upstream's claim, not this board's measurement until the window's bench lands
    - instruction: c3: 'Mjolnir supports Qwen4' is confirmed by the PR tree + forum post, NOT by a boot on this board — the window's smoke is the actual proof
  - honesty: c3's support claim rests on the PR tree + forum; on-board proof is the window's smoke
    - instruction: Support is proven by the window's smoke pass, not by the PR's existence
- No released image carries the Qwen4 recipe yet: Docker Hub has no qwen4-tagged mjolnir image (checked tags list 2026-12-14); the newest is v0.35.0rc0.dev-8add5f7 (main, inkling-only). The PR image must be built locally on the Thor from the pr-92 Dockerfile (docker build -f docker/vllm-thor/Dockerfile), or PR #92 merged upstream first
  - instruction: Build the image from pr-92's Dockerfile on the Thor after re-checking Docker Hub for a published qwen4 tag
  - honesty: Verified only against on-box state and web sources as of 2026-12-14; any number quoted from the PR or the forum is upstream's claim, not this board's measurement until the window's bench lands
    - instruction: c4: the missing Docker Hub tag was checked 2026-12-14; re-check before building in case the PR merges and CI publishes in the meantime
  - honesty: c4's no-published-image fact held at check time 2026-12-14; re-check before build
    - instruction: Re-check Docker Hub tags right before building; CI may have published meanwhile
- The restart contingency carries forward from the inkling window verbatim: mjolnir serve down uses docker rm -f (SIGKILL) — the wedge class that cost this board ~97 GiB unaccounted memory twice (2026-11-13, 2026-11-21). Exactly one boot serves the whole bench (bench perf, not ab); the worker lane leaves via docker stop (SIGTERM); a reboot is preceded by docker update --restart=no on super-worker; gpu-mem-guard `unaccounted_kb` checked after every container transition
  - instruction: One boot per bench (perf not ab); docker stop for the worker lane; docker update --restart=no super-worker before any reboot; gpu-mem-guard after every transition
  - honesty: Intent stated by the operator 2026-12-14; holds unless the operator redirects at the window boundary
    - instruction: c11: the wedge-class rules are carried from the inkling window's deviations d1-d3 verbatim; every container transition gets a gpu-mem-guard check
  - honesty: c11's wedge rules applied at every container transition; guard output quoted
    - instruction: Wedge rules applied at every container transition; gpu-mem-guard output quoted

## Honesty conditions

- Verified only against on-box state and web sources as of 2026-12-14; any number quoted from the PR or the forum is upstream's claim, not this board's measurement until the window's bench lands
- The announcement's scope (test, not switch) holds; the recipe = PR-92 `NVFP4_SFP8_DFLASH2_FG` as quoted in c2
  - instruction: The announcement's scope (test, not switch) holds; the recipe = PR-92 `NVFP4_SFP8_DFLASH2_FG` as quoted in c2
- Grounded in the 2026-12-14 on-box inspection quoted in the frame; container/memory/disk state drifts by the hour, so re-verify before the window opens
  - instruction: c5: the occupant list is a point-in-time quote; re-run docker ps + free at window open and stop only what the operator approved
- c5's occupant list re-verified at window open before any stop
  - instruction: Re-run docker ps + free at window open; stop only what the operator approved
- Grounded in the 2026-12-14 on-box inspection quoted in the frame; container/memory/disk state drifts by the hour, so re-verify before the window opens
  - instruction: c7: success = smoke pass + gated bench cells inside the published band; a miss is stated as a miss with the delta, never smoothed
- c7's success bars: smoke pass, gated bench inside published band, misses stated as misses
  - instruction: Smoke pass + gated bench cells inside the published band; a miss is stated as a miss with the delta
- Grounded in the 2026-12-14 on-box inspection quoted in the frame; container/memory/disk state drifts by the hour, so re-verify before the window opens
  - instruction: c8: before-state facts quoted from the 2026-12-14 inspection; re-capture at window open
- c8's before-state quoted from on-box inspection, re-captured at open
  - instruction: Re-capture before-state at window open; quote docker inspect + free
- Intent stated by the operator 2026-12-14; holds unless the operator redirects at the window boundary
  - instruction: c9: audience is the operator + the mesh's later keep-or-revert decision
- c9's audience claim reflects the operator's stated intent
  - instruction: Audience = operator + the later keep-or-revert decision
- Intent stated by the operator 2026-12-14; holds unless the operator redirects at the window boundary
  - instruction: c10: after-state = pre-window serving restored per operator call; residue listed with sizes
- c10's after-state matches the operator's close-out call, residue quoted with sizes
  - instruction: After-state = restored pre-window serving per operator call; residue with sizes
- Intent stated by the operator 2026-12-14; holds unless the operator redirects at the window boundary
  - instruction: c14: DFlash2 NVFP4 only; MTP K=3 and FP8 config need an explicit operator redirect
- c14's shipped-recipe-only boundary held unless operator redirects
  - instruction: Shipped DFlash2 NVFP4 recipe only; MTP K=3 / FP8 need explicit redirect

## Success signals

- The window lands: (1) a boot of `NVFP4_SFP8_DFLASH2_FG` answering /health with Qwen/Qwen4-35B-A3B in /v1/models, passing the smoke set (known-answer 17\*23=391, one tool call parsing via the qwen4 parser, `reasoning_content` streaming), (2) one gated mjolnir bench perf sweep (clean window, 6 runs/2 warmups per cell) whose c1@0/32K decode cells sit within the PR's published bands (74.9 / 83.7 tok/s, +/-3% E2E noise), and (3) an acceptance transcript + this frame recording measured-vs-published, including misses stated as misses
  - instruction: Smoke = /v1/models lists Qwen/Qwen4-35B-A3B + 17\*23=391 + one qwen4 tool call + `reasoning_content` stream; bench = gated mjolnir bench perf, c1@0/32K minimum, repeat 2; compare vs published 74.9/83.7 with the +/-3% E2E band

## Scope / boundaries

- The window is dedicated-GPU: the Thor's other heavy lanes stop for its duration. Current occupants observed 2026-12-14: mjolnir-vllm (Inkling, serving the mesh worker role on :6001, restart=no), model-gear-vllm-primary + multimodal (Qwen3.8-27B senses, ~96 GiB total used of 122), embed/rerank (~6 GiB). No concurrent second vLLM boot — that hung the board in window-2 (deviation d3 of inkling-2-mini-recipe-on-thor, 2026-11-29)
  - instruction: Open the window by re-quoting docker ps + free -g, then docker stop the Inkling worker boot only (SIGTERM, policy preserved); embed/rerank co-tenants (~6 GiB) stay
- The window tests the SHIPPED recipe only: `NVFP4_SFP8_DFLASH2_FG`. The PR's unvalidated MTP K=3 variant (~85 t/s bring-up, not in the PR) and the FP8 sibling config are out of scope unless the NVFP4 boot fails and the operator redirects
  - instruction: Serve `NVFP4_SFP8_DFLASH2_FG` only; if it fails, stop and ask the operator before touching FP8 or MTP variants

## Non-goals

- No mesh-holding decision is in this frame: this window tests the recipe, it does not switch the Thor's worker lane permanently, does not touch the spark hosts (cortex stays GLM on spark), and does not modify lobes shapes — the keep-or-revert decision on the worker lane is a separate follow-on decision taken from this window's evidence (same pattern as inkling-2-mini-recipe-on-thor d2)
- No changes to the mjolnir repo upstream: we test PR #92's recipe, we do not review/merge/patch it (the four qwen4exp fixes and their GPU evidence are the PR author's claims; our window independently reproduces its serving behavior, not its code review)

## Assumptions

- Thor's 122 GiB unified memory fits the recipe: the PR measured model ~41.3 GiB + KV 53.1 GiB at share 0.80 (3.0M KV tokens) on the same `sm_110` board; our co-tenants (embed ~3.1 + rerank ~2.7 GiB, 0.9-1.3 load average) sit outside the share the same way the PR board's did — but this is arithmetic, not a measurement on THIS board

## Scope exploration

- `s1` — `thor:~/git/mjolnir (branch pr-92 = 7a433c0, fetched 2026-12-14)`: PR-92 tree verified on-box: configs/Qwen/Qwen4-35B-A3B/{FP8,NVFP4}`_SFP8_DFLASH2_FG` exist with config.yaml + .env; NVFP4 config pins RadixArk/Qwen4-35B-A3B-NVFP4 rev 7d83fac + Dflash2 drafter rev cb9d9b2, DFlash2 K=7, kv `fp8_e4m3`, util 0.80, max-num-seqs 4, 262144 ctx, qwen4 parsers; seeded c2
  - seeds: `c2`
- `s2` — `Docker Hub narandill/mjolnir-vllm tags (queried 2026-12-14)`: No qwen4-tagged image published; newest v0.35.0rc0.dev-8add5f7 (2026-11-30, inkling-era main). The Qwen4 recipe image must be built locally from pr-92's Dockerfile on the Thor — seeded c4
  - seeds: `c4`
- `s3` — `thor on-box state (docker ps/inspect, df, du, 2026-12-14)`: Inkling worker boot live on :6001 serving mesh worker role (restart=no, up 2wk); super-worker exited w/ unless-stopped (revert path); 214 GiB disk free; mjolnir caches under ~/.local/share/mjolnir (19G models, 402M triton); no RadixArk checkpoints downloaded; ~96/122 GiB memory in use with senses lanes up — seeded c5, c8
  - seeds: `c5`, `c8`
- `s4` — `mjolnir benchmarks/history.jsonl on thor (2026-10-17 records)`: Prior Qwen3.6-35B-A3B benches on this board exist: `NVFP4_DFLASH` 86.1 t/s c1 and `NVFP4_MJOLNIR_E2M3` 126.2 t/s c1 (tg128/pp2048, gated clean windows) — a same-board precedent for the bench harness and for reading c1 decode vs published; NOT directly comparable to Qwen4 numbers (different checkpoint) — seeded c7
  - seeds: `c7`
- `s5` — `inkling-2-mini-recipe-on-thor frame (.devague/deliveries/...json, deviations d1-d3)`: Window mechanics carry over: d1 (released image dead on Thor, derived thor-local image needed), d3 (two concurrent vLLM boots hung the board 2026-11-29, physical power-cycle recovery) — hence c5's dedicated-window boundary and c11's restart contingency; the mesh-announce-first pattern (t2) answers q2's shape — seeds none (mechanics, not claims)
- `s6` — `NVIDIA forum post 391169 + PR #92 description (web, 2026-12-14)`: Independent publish trail: forum post (2026-12-04) quotes the PR's two-recipe table verbatim; PR ships accuracy records (tool 92.0/hard 80.4 on NVFP4) + bench history row; MTP K=3 alt config mentioned but NOT shipped/validated in the PR — our window tests only the shipped DFlash2 recipe — seeded c3
  - seeds: `c3`

## Hard questions

- The PR's numbers were measured on a DIFFERENT Thor co-tenancy (dedicated board, its own caches). Our Thor runs embed/rerank lanes beside the window and carries different caches — what delta band do we accept before calling the reproduction a miss? (Inkling window precedent: +/-10% long-L drift, +/-3% E2E noise)
- The PR image build applies 33+ vLLM patches on the 0.35.0rc0.dev base — a build failure on the Thor's aarch64 (or a new base drift) is the main schedule risk. What is the fallback: build from the PR tree as-is, or cherry-pick the four qwen4 commits onto the locally-known-good inkling-thor image tree?
