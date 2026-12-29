# Proposal — split model exploration out of lobes-cli into edge-ai-lab

- **Date:** 2026-12-29
- **Status:** PROPOSED — awaiting review; no code changed by this document
- **Repos touched:** `lobes-cli` (primary), `edge-ai-lab` (dependency target)
- **Driver:** lobes-cli is the *serving runtime*; model *exploration* (candidate
  benchmarking, per-model number production, comparison/scoring) belongs in
  `edge-ai-lab`, the mesh's exploration engine.

## TL;DR

`lobes` keeps its identity as the runtime that **runs, assesses, and switches**
the served model — but the *measurement implementation* moves to `edge-ai-lab`
as a new library module, and `lobes` **imports** it. The `assess` / `benchmark`
/ `calibrate` / `eval` verbs stay as thin lobes commands that delegate to
`edge_ai_lab.measure`. This realises the split that **both repos' READMEs
already describe** but neither has implemented: edge-ai-lab is "the exploration
engine … that hands proven configurations to lobes-cli, the runtime that serves
them," and lobes-cli's README still lists assessment as an owned concern.

The migration is phased so **every step is independently shippable and
reversible**, and the pivotal step is a **re-export shim** that keeps all
importers and the 17 coupled test files green while the code physically moves.

## Why now (motivation)

1. **The architecture is already agreed in prose.** `edge-ai-lab/README.md`:
   "A lab for edge AI — the exploration engine … designs, runs and compares
   experiments … then hands proven configurations to lobes-cli, which is the
   runtime that serves them." `edge-ai-lab/docs/lab-conventions.md` already
   names `../lobes-cli` as "the runtime that consumes proven configurations."
   The only thing missing is the code actually living on the far side of that
   line.
2. **edge-ai-lab already has the receiving end.** Its CLI ships the *arm*
   machinery — `edge_ai_lab/cli/_commands/{arm,arm_run,arm_export,arm_validate}.py`
   — the experiment-arm concept that measurement belongs to. It does **not yet**
   have a measurement module (`edge_ai_lab/` today is just `cli/` + `explain/`),
   so this proposal adds one rather than reshaping an existing one.
3. **Packaging is clean.** `edge-ai-lab` is on PyPI (latest **0.8.2**, published
   2026-12-26, Trusted Publishing wired). lobes-cli adds it as a normal
   dependency — no git/path hack, no vendoring.
4. **The current coupling is real but bounded.** Exploration code is concentrated
   in two places (`lobes/assess.py`, `lobes/bench/`) with a known importer set.
   Moving it now — before more surfaces depend on it — is cheaper than later.

## Current state (grounded inventory)

### `lobes/assess.py` — a shared module, not a command

It is imported by **four** runtime modules, so it cannot be moved wholesale:

| Importer | Uses |
|---|---|
| `lobes/cli/_commands/calibrate.py` | `CalibrationKnee`, `calibration_knee`, `run_concurrent` |
| `lobes/roles_measure.py` | `run_benchmark` (decode-throughput helper) |
| `lobes/minor/_client.py` | `assess` (measurement helpers) |
| `lobes/cli/_runtime_ops.py` | `assess` (endpoint/health helpers) |

Its contents fall into three concern groups:

- **Endpoint/runtime plumbing** (serving-side): `health_status`, `served_model`,
  `auth_headers` / `_current_auth_headers`, `_post`, `_get`, `_api_errors`.
- **Measurement / exploration** (the move candidates): correctness probes
  (`run_correctness`, `probe_cortex_correctness`, `probe_embed_correctness`,
  `probe_rerank_correctness`), tool/capability probes (`probe_tool_calls`,
  `run_strict_tool_matrix`), performance (`run_benchmark`, `_decode_throughput`,
  `_prefill`), thinking-preservation (`run_preserve_thinking_probe`), and the
  calibration primitives (`CalibrationKnee`, `calibration_knee`,
  `run_concurrent`).
- **CLI presentation**: `render_correctness`, `render_strict_tool_matrix`,
  `render_preserve_thinking`.

### `lobes/bench/` — self-contained, cleanly movable

`compare.py`, `cat_score.py`, `cat_probe.py`, `report.py` — model comparison,
scoring, case generation, and report rendering. No runtime coupling beyond the
measurement helpers they call.

### Test surface

**17 test files** reference `lobes.assess` / `lobes.bench` (e.g. `test_assess`,
`test_assess_perf`, `test_calibration_knee`, `test_bench_compare`,
`test_bench_report`, `test_cat_probe`, `test_cat_score`, `test_cli_calibrate`,
`test_preserve_thinking_diagnostic`, `test_cli_eval_cat`,
`test_cli_benchmark_profiles`, `test_role_probes`, `test_smoke_duo`,
`test_cli_gateway_auth`). These must move with the code or be re-pointed.

## Target architecture

**Split by concern, not by file.** The rule: *measurement that informs a
decision lives in edge-ai-lab; the runtime that serves and applies a proven
configuration lives in lobes-cli.*

| Concern | Owner after migration |
|---|---|
| `serve`, `switch`, compose / gateway / rollout / runtime | **lobes-cli** (unchanged) |
| `health_status`, `served_model`, gateway/endpoint auth plumbing | **lobes-cli** (runtime state of the *served* model) |
| `assess` / `benchmark` / `calibrate` / `eval` **commands** | **lobes-cli** — thin wrappers that import `edge_ai_lab.measure` |
| Correctness / tool / perf / thinking probes | **edge-ai-lab** → new `edge_ai_lab/measure/` |
| Calibration primitives (`CalibrationKnee`, `calibration_knee`, `run_concurrent`) | **edge-ai-lab** → `edge_ai_lab/measure/` |
| `bench/` (compare / score / probe / report) | **edge-ai-lab** → `edge_ai_lab/measure/bench/` |
| CLI renderers (`render_*`) | **decision D1** (below) |

### The import strategy (the user's "lobes can import edge-ai-lab")

`edge-ai-lab` becomes a declared dependency of lobes-cli
(`edge-ai-lab>=0.9`, the version that first ships `edge_ai_lab.measure`). The
pivotal mechanic is a **re-export shim**: in the transition, lobes-cli's
`assess.py` and `bench/` become thin modules that do
`from edge_ai_lab.measure import …`, so **every existing importer and test keeps
working unchanged** while the implementation physically lives in edge-ai-lab.
Only after the shims are proven do we re-point the four importers directly and
delete the shims. This is what makes the migration low-risk and reversible.

## Migration plan (phased; each phase shippable + reversible on its own)

- **Phase 0 — this proposal.** No code. Review + sign-off on the split, the
  phase order, and decisions D1–D3.
- **Phase 1 — edge-ai-lab PR (lands first).** Add `edge_ai_lab/measure/` with the
  moved functions + the moved tests; keep it stdlib-only (matching both repos'
  no-third-party-dep discipline). Bump and publish a new edge-ai-lab version
  (≥0.9). **No lobes-cli change yet.** Reversible: it is purely additive there.
- **Phase 2 — lobes-cli PR: add the dependency + re-export shims.** Add
  `edge-ai-lab>=0.9` to `pyproject.toml`; rewrite `lobes/assess.py` and
  `lobes/bench/*` as re-export shims over `edge_ai_lab.measure`. **Zero behaviour
  change** — all importers and the 17 tests pass untouched. This is the "lobes
  imports edge-ai-lab" step. Reversible: `git revert` restores the old files.
- **Phase 3 — lobes-cli PR: re-point importers, drop shims.** Change
  `calibrate.py`, `roles_measure.py`, `minor/_client.py`, `runtime_ops.py` to
  import from `edge_ai_lab.measure` directly; delete the shims; move or re-point
  the tests. Full test suite + smoke must be green.
- **Phase 4 — docs + skills + evidence.** Point `docs/model-switch-playbook.md`
  benchmark steps at edge-ai-lab as the arm/transcript owner; update the
  `model-runner` skill's exploration guidance to reference `edge_ai_lab.measure`;
  update both READMEs to state the realised split; record the migration in the
  evidence ledger and CHANGELOG (minor version bump).

## Cross-repo dependency

Phase 1 (edge-ai-lab) **must land and publish before Phase 2**. The edge-ai-lab
side is a separate PR in that repo; this document scopes the lobes-cli side and
names the dependency. The edge-ai-lab PR should carry its own tests and a
published version so Phase 2 can pin it.

## Verification plan

- **No behaviour change in Phases 1–2.** The moved functions are pure
  (URL/model in → data out); the shim is indirection only. Prove it by running
  the full lobes-cli test suite unchanged in Phase 2, and the edge-ai-lab suite
  in Phase 1.
- **Known-answer re-check after Phase 3.** Re-run `lobes assess` /
  `lobes benchmark` / `lobes calibrate` against the live served model and confirm
  identical output to the pre-migration run (the same discipline as the Nemotron
  migration: oracle + known-answer, re-run personally, not trusted from paste).
- **Import-graph check.** After Phase 3, `grep -rn "from lobes import assess\|lobes.assess\|lobes.bench"`
  over `lobes/` must return only the re-pointed importers (or nothing), confirming
  no stray coupling remains.
- **Evidence.** Record the before/after command output and the test counts in
  `docs/evidence/` per the repo's evidence discipline.

## Risks and open decisions

- **D1 — renderers.** Do `render_correctness` / `render_strict_tool_matrix` /
  `render_preserve_thinking` move to edge-ai-lab (so its `lab` CLI can render
  too), or stay in lobes-cli (presentation for the lobes commands)? *Leaning:
  move the pure rendering with the functions; keep a thin lobes-side formatter
  if the lobes CLI needs a different layout.* — needs your call.
- **D2 — calibration ownership.** `lobes calibrate` is an *operations* command
  (it tunes the served fleet), but its primitives are measurement. Proposal:
  primitives live in edge-ai-lab, the `calibrate` command stays in lobes-cli and
  imports them. Confirm this matches "calibrate stays operational."
- **D3 — HTTP plumbing.** The measurement functions need `_post`/`_get`/auth
  headers. Either edge-ai-lab grows a tiny stdlib HTTP client, or lobes-cli
  passes a configured client in. *Leaning: edge-ai-lab owns a minimal stdlib
  client (it already has `cli/_errors.py`, `_output.py` patterns to mirror).*
- **Risk — test churn.** 17 coupled test files. The Phase-2 shim exists precisely
  to avoid touching them until Phase 3; budget the Phase-3 test re-pointing as
  the largest single chunk of work.
- **Risk — version skew.** If edge-ai-lab's published API drifts from what the
  shim expects, Phase 2 breaks. Mitigate by pinning `edge-ai-lab>=0.9,<0.10`
  initially and adding an import-smoke test in lobes-cli's CI.
- **Non-goal.** This does **not** move `serve`/`switch`/compose/gateway/rollout,
  and does **not** change the wire protocol or the served-model contract. The
  runtime's observable behaviour is identical before and after.

## Recommended next step

Review this proposal and settle **D1–D3**. On sign-off, the first concrete move
is the **edge-ai-lab Phase-1 PR** (additive, no lobes-cli risk), because Phase 2
depends on a published `edge_ai_lab.measure`. I can draft that PR's module
skeleton next, or hold until the decisions are made.