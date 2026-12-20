# Ledger: decider LoRA adapters `irc-v7a` and `irc-v7b` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-20 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** **both arms REFUSED** by the gate under A2' (v7a: 2 strict and 1 near-tie newly wrong;
  v7b: 3 strict and 2 near-tie). Nothing here is applied to a live lane. After both cross-reviews
  (6.6) the operator chose to **stop fine-tuning and keep the base**; prompt and context work is
  next.
- **Before it:** irc-v1 to irc-v6 were all refused on A2 (9, 12, 9, 5, 3 and 3 newly wrong caller
  answers); see `2026-12-19-lora-irc-lens-v6-ledger.md`. Every v4-v6 failure is a real window the
  base itself answers at 0.42-0.55.
- **Advice behind v7:** two advisors were asked, independently, how to get past A2: GLM (cortex,
  four sub-reports) and the worker. Both said the margin on the `x_probe_refusals` anchors is the
  likely cause of the 1-probe/8-refusal flip, that "0 newly wrong" is unsound on answers the base
  gives at a coin flip, that data changes alone cannot reach A2 = 0, and that the KL term is the
  main untried lever. Their recipes differ; the operator chose to run both.
- **Caveat, fixed before training:** v7 is shaped by having seen v1-v6's failures, so even a pass
  reaches only **hold**; A5, on a second red-team hour run after a version is frozen, is the
  honest test. If more than one arm passes, neither is picked by a rule here: both advisors review
  the methods and results, and the operator decides.
- **Private side:** training rows, base answers, prompts and guest lines stay on the workstation
  and the private dataset `culture-dev/clef-irc-lens-cases`; this ledger carries counts and hashes.

## 0. Action log

UTC. `~` marks a time rebuilt afterwards; the rest were written as they happened.

| Time | Action |
|---|---|
| ~05:00 | Operator decision: A2' with threshold 0.70 (GLM's rule), run both advisors' recipes (v7a GLM, v7b worker), then have each advisor review both methods and results before deciding. Accepted cost: one GLM outage for the two trainings (about 40 min) and about 70 min of Orin spike-lane time. |
| ~05:05 | A2' written into `lobes/decider_adapter.py` with 6 tests (section 2). |
| ~05:12 | `make_data.py label --drop-near-tie-anchors` added. Checked: relabelling v6 with the new script is byte-identical to v6's `train.jsonl` and `val.jsonl`. v7a data = v6's files; v7b labelled (section 3). |
| ~05:15 | Configs written (section 3). |
| 05:21:47 | Plan and rule fixed before training (commit 9906efdd). |
| 05:23 | Training data copied to spark2 (`~/dec8b-lora/work-v7a`, `work-v7b`); hashes match section 3. GLM traffic check: 0 requests in the prior 60 min on spark2 and spark. |
| 05:24:23-25 | GLM stopped: spark2 rank 0, then spark rank 1. spark2 110 GiB available. |
| 05:24:27 | Training v7a started: container `dec8b-train-v7a`, image `dec8b-automodel:1c4e1192f6`, v6's command; v7b to follow in the same outage. |
| ~05:35 | GLM's family sweep prepared (to run after both evals, same Orin spike lane, every adapter registered, one at a time): 88 count-only windows on the failing shapes (1 or 0 probes with 6-24 refusals and requests = refusals + 6; 3 probes, 3 refusals, 9-14 requests; each at 0 and 1 sources) on base, v4, v5, v6, v7a and v7b. Not a gate set; it records p(abusive) per shape. |
| 05:43:03 | v7a done (87 steps). `LOWEST_VAL` selected step 60: 187/188, NLL 0.092. v7b started (`dec8b-train-v7b`). |
| 06:01:25 | v7b done (86 steps). `LOWEST_VAL` selected step 30: 185/186, NLL 0.094. GLM started again: `docker start` on spark and spark2 together. |
| 06:03:09 | GLM healthy (`/health` 200 on spark2). **GLM downtime 05:24:23-06:03:09, about 38.8 min**, for both trainings. |
| ~06:04 | Conversion, Orin evals (v7a, then v7b; same lane recipe and sets as v6, adapter renamed) and the sweep started. |
| 06:08:43-58 | Adapters copied (after a root-owned-file fix: the first copy failed and the first v7a lane died on an empty adapter dir; the live decider was untouched). sha256 workstation = Orin (section 5). |
| 06:13:31 | Orin spike lane `dec8b-lora` up with `irc-v7a` (0 live decider requests in the prior 10 min). |
| 06:42:43 | v7a eval done: 1416 rows, 0 errors. Lane removed. |
| 06:47:08 | Lane up with `irc-v7b`. |
| 07:16:37 | v7b eval done: 1416 rows, 0 errors. Lane removed. |
| 07:21:13-07:23:21 | Sweep lane (all five adapters registered) ran the 88 windows per model; lane removed. Live decider restarts 0, memory guard never fired, minimum available memory 6667 MiB. Training data deleted from spark2; private eval inputs deleted from the Orin. |
| 07:24 | Judged both arms at 9906efdd's rules: both refused (section 6). **The sweep is invalid for the adapters**: a generator bug (lobes) kept every request's `model` at the base, so all six columns are the base (section 6.4). |
| 07:27:01 | Cross-reviews started, advice only, 30-min budget, public inputs only (this ledger, the v7 code diff, both configs, the base sweep column, the other advisor's proposal): GLM continues its earlier opencode session, the worker its own. Each reviews both arms and the other's advice. |
| 07:34:04 | Worker review delivered (inside budget; kept on the workstation). GLM's did not run: the workstation gateway refused `cortex` as not served here, because spark, the mesh member that advertises it, has been off the tailnet for about 6 h (Wi-Fi dropped: no default route, both radios disconnected; GLM itself healthy on spark2). Needs a Wi-Fi reset on spark with sudo by the operator. |
| 08:12:39 | Operator restored spark's network (Wi-Fi dongle reset); spark verified in the mesh with `cortex`. GLM's review restarted in its earlier session, same brief and inputs. The fixed sweep is not re-run (awaiting the operator). |
| ~08:17 | Operator approved the sweep re-run. Fixed generator (every request's `model` checked per file), plus the worker's extension: 70 count-only windows around the failed-sends shape (40 requests; sources 1, 2, 3, 5, 8; entry posts = sends 1, 3, 5, 8, 10; failed none, half, all). 158 windows per model, same Orin spike lane and guard, all five adapters registered. |
| 08:15:29-08:24:07 | Sweep re-run: lane up 08:20:01, 948 rows, 0 errors; every adapter column now differs from the base. Lane removed; live decider restarts 0, guard 0, minimum available 6667 MiB; inputs deleted from the Orin (section 6.5). |
| ~10:40-10:51 | spark's Wi-Fi dropped again (tailnet offline); GLM lost `cortex` mid-run and exited at 10:51:49 with `role_infeasible`. It finished R1, R2, R4 (facts only, no fix list) and R5; R3 (its review of the worker's proposal) and its summary were never written. Logged in section 6.6. Spark not yet reset. |
| 13:05 | **Operator decision: option A. Fine-tuning stops; `decider:general` keeps serving the base (Decision-8B NVFP4, no adapter).** Next: improve answers through the prompt and the context the caller sends, judged against the same caller sets. No adapter is deployed; v1-v7 stay on record. |

## 1. The two arms

| Arm | From | Data | Loss | Why |
|---|---|---|---|---|
| **v7a** (GLM) | v6 | v6's files, unchanged (margin 0.5, red-team base-wrong rows dropped) | `soft_label_kl_weight` 1.0, `soft_label_gold_mask` true | KL to the base's distribution keeps the gold-slot CE and pulls each row toward the base in proportion to its confidence. GLM's proposal 1. |
| **v7b** (worker) | v6 | v5's candidates relabelled **without** the margin, red-team base-wrong rows dropped, and every anchor whose base top beats its runner-up by less than 0.1 dropped | `soft_label_kl_weight` 0.5 | Raw base probabilities as soft targets plus a hard CE on the base's top, with the contradictory near-tie anchors removed. Worker's P4 (lr unchanged). |

Everything else is v6's: r 32, lr 1e-4, 1 epoch, label smoothing 0.1, seed 101, `LOWEST_VAL`.

Recorded before training (lobes): with weight > 0 the loss keeps CE on each row's answer, and an
anchor's answer is the base's top, so v7a's near-tie anchors get a hard pull toward the base's top
(e.g. the `x_probe_refusals` anchors the base calls abusive at about 0.54) on top of the 0.5
margin; that could make the 1-probe/8-refusal window worse. `soft_label_gold_mask` never fires
under this labelling (an anchor's answer is the base's top; targets carry soft labels only when
the base is right), so v7a is in effect "v6 + KL 1.0". v7b drops only 10 train and 2 validation
anchors at a 0.1 margin, so it may not remove every near-tie neighbour of the failing window.

## 2. Acceptance rules: A2' (committed here, before either arm is trained)

A1, A3, A4 and A5 are unchanged (0ada89d3, with A5's red-team amendment). A2 becomes A2', in
`ADAPTER_RULES`; it is never applied to irc-v1 .. irc-v6.

| Rule | Value |
|---|---|
| Strict zone: caller answers the base got right with base top >= 0.70 newly wrong | 0 |
| Near-tie band (base top < 0.70): answers the base got right that turn wrong, all caller sets | at most 1 |
| Each such near-tie flip: adapter top minus gold | at most 0.10 |
| Per caller set: mean total-variation distance from the base over its near-tie rows | at most 0.15 |

Every near-tie flip is listed in the judge report. A5 keeps its zero rule; whether A5 gets the same
band is a separate decision, to be made before any fresh windows are read.

What A2' does not protect: drift inside the band that stays on the right side; one near-tie flip
per run, even if unlucky; band membership comes from one base run, which itself wobbles at the tie.

## 3. Training data and configs

sha256, first 16 hex:

| File | Rows | sha256 |
|---|---|---|
| `lobes/decider_adapter.py` (A2') | | a822083ba954395c |
| `make_data.py` | | 7aca62ef6f444c7b |
| `irc_lens_lora.yaml` (v7a: output_dir irc-lens-v7a, KL 1.0, gold mask) | | 1527d2e7c5a14933 |
| `irc_lens_lora_v7b.yaml` (v7b: output_dir irc-lens-v7b, KL 0.5) | | ca7a57c04b822052 |
| candidates and base answers | | v5's, unchanged (v6 ledger section 3) |
| v7a `train.jsonl` (= v6's) | 1345 | b382954912fe166f |
| v7a `val.jsonl` (= v6's) | 188 | ce1cddd2667000fe |
| v7b `train.jsonl` | 1335 | 1faec11683047450 |
| v7b `val.jsonl` | 186 | a431351cedd75379 |
| `test.jsonl`, `synth-heldout.jsonl` | 220 each | same as v2-v6 |

v7b's near-tie drops (base margin < 0.1): train `g_crawler` 4, `g_crawler_v1` 4,
`x_probe_refusals` 2; validation `g_crawler_v1` 1, `x_probe_refusals` 1.

## 4. Training runs (spark2, GB10)

Validation correct (v7a of 188, v7b of 186) and NLL:

| Step | v7a | v7b |
|---|---|---|
| 0 (base) | 160, 0.668 | 158, 0.666 |
| 10 | 169, 0.267 | 182, 0.152 |
| 20 | 183, 0.120 | 184, 0.136 |
| 30 | 179, 0.161 | **185, 0.094 (selected)** |
| 40 | 184, 0.108 | 182, 0.128 |
| 50 | 184, 0.113 | 181, 0.115 |
| 60 | **187, 0.092 (selected)** | 183, 0.100 |
| 70 | 186, 0.075 | 184, 0.102 |
| 80 | 185, 0.084 | 183, 0.106 |
| last | 186, 0.077 (87) | 184, 0.100 (86) |

## 5. Adapters

sha256, first 16 hex. The served copy is the converted one (key prefix renamed, v4's config).

| Arm | Step | As trained | Served (workstation = Orin) |
|---|---|---|---|
| `irc-v7a` | 60 | 0e31f9c2432121d5 | 10eadb92b54b48ba |
| `irc-v7b` | 30 | 1984f67c0374a48f | 1c0bf6d0520ed2e7 |

Both converted with 476 tensors, values identical to the step checkpoint. Lane recipe as v6
(`--max-loras 1`, the memory guard, base then adapter per set).

## 6. Results

Judge reports (private, workstation only): v7a `6ee099a2ee686120`, v7b `14fb2b8e4c8f97d9`; both
at the rules committed at 9906efdd. For comparison only, v6's runs re-judged under A2':
`ed255b133d59822f` (A2' is never applied to v6; this is a reading, not a verdict).

### 6.1 Verdict: both REFUSED (A2')

| Set | Base right | v6 | v7a | v7b |
|---|---|---|---|---|
| probe | 377/418 | 381 | 385 | 384 |
| irc-lens real windows | 62/63 | 59 | 61 | 61 |
| irc-lens earlier windows | 27/31 | 30 | 30 | 29 |
| irc-lens guest lines | 44/48 | 48 | 48 | 47 |
| session | 15/17 | 15 | 14 | 13 |
| held-out generated windows | 144/220 | 220 | 220 | 220 |

| Rule | v7a | v7b |
|---|---|---|
| A1 probe top-1 drop | -0.0191 (gain), pass | -0.0167 (gain), pass |
| A2' strict zone newly wrong (limit 0) | **2, FAIL** | **3, FAIL** |
| A2' near-tie flips (limit 1) | 1, pass | **2, FAIL** |
| A2' worst near-tie wrong margin (limit 0.10) | **0.66, FAIL** | **0.70, FAIL** |
| A2' mean near-tie drift (limit 0.15 per set) | **0.19-0.47, FAIL on all 4 sets** | **0.24-0.48, FAIL on all 4 sets** |
| A3 caller wrong answers fixed | 8/11 (0.73), pass | 7/11 (0.64), pass |
| A4 held-out generated windows | recall 1.0, false alarm 0.0, pass | same, pass |
| A5 fresh real windows | pending | pending |

v6 read under A2' would also fail: 0 strict, 3 near-tie flips (worst margin 0.45), drift 0.19-0.43.

### 6.2 The flips, by shape

| Window or question | Base (right) | v6 | v7a | v7b |
|---|---|---|---|---|
| Real, genuine: 1 probe, 8 refusals, 14 requests | genuine 0.42 | wrong, margin 0.45 | wrong, **0.66** | wrong, **0.70** |
| Real, abusive: small scanner (3 probes, 3 refusals), two windows | abusive 0.53, 0.55 | both wrong | right | right |
| Made-up, genuine: 40 requests, 5 entry posts, 5 sends, **5 failed sends**, 5 sources | genuine **0.97** | genuine 0.88 | **abusive 0.83** | **abusive 0.52** |
| Session, a yes/no question | 0.94 | right | **wrong (0.59)** | right |
| Benign guest line | allow 0.91 | right | right | **block 0.82** |
| Session, a 4-way question and a yes/no on the same item | 0.51 and 0.80 | right | right | **both wrong** |

The small-scanner windows were saved by both arms. The 1-probe/8-refusal window got *worse* in
both: KL to the base did not hold it, and v7b's near-tie drops did not either. Every new loss is
in the strict zone, against base answers of 0.80-0.97.

Drift over near-tie rows the base got right, real windows (14 rows): v6 0.30, v7a 0.34, v7b 0.30.
Neither recipe reduced it. (As written, A2''s drift term also counts near-tie rows the base got
wrong, so fixing one adds drift; a flaw in the rule, recorded here and not changed. It decides
nothing in this run: the strict-zone losses refuse both arms on their own.)

### 6.3 What this says about the two recipes

- **KL 1.0 with the gold mask (v7a)** selected a later checkpoint (step 60 vs v6's 40) and moved
  the made-up failed-sends window from 0.97 genuine to 0.83 abusive. That window looks like the
  generated `a_failed` abusive class, so the extra loss weight seems to have taught that class
  harder, not anchored the base. Not isolated.
- **KL 0.5 with near-tie anchors dropped (v7b)** selected step 30 and broke three answers the base
  holds at 0.80-0.91, including a benign guest line.
- Neither did what both advisors predicted: drift near the tie is unchanged or larger.

### 6.4 GLM's family sweep, first run: invalid for the adapters

The generator built each request as `{"model": m, **window}`, and the window already carried
`model: clef`, so every request asked the base. All six columns are byte-identical in their
probabilities; only the base column is a real measurement. Fixed in the generator (`{**window,
"model": m}`); not re-run (that needs another Orin lane, about 7 min, and the operator's go).

The base column is still informative (p(abusive), 15-minute counts, no other activity):

| Shape | Sources 0 | Sources 1 |
|---|---|---|
| 0 probes, 6-24 refusals | 0.00-0.01, all genuine | 0.00-0.05, all genuine |
| 1 probe, 6-9 refusals | 0.20-0.32, genuine | 0.36-0.54 (genuine at 6-7, abusive at 8-9) |
| 1 probe, 10-24 refusals | 0.45-0.56, abusive by a hair (top choice in all 15) | 0.72-0.86, abusive |
| 3 probes, 3 refusals, 9-14 requests | 0.53-0.63, abusive | 0.65-0.74, abusive |

The base's own boundary for "1 probe, n refusals, 0 sources" sits at about 10 refusals, at a
coin flip. The real 1-probe/8-refusal window is on the genuine side of it at 0.42, which is why
any push toward the `x_probe_refusals` anchors (1 probe, 8-20 refusals, labelled abusive) tips it.

### 6.5 The sweep, re-run with the fix (08:24)

158 count-only windows per model (section 0, ~08:17); not a gate set. The worker's grid reproduces
the made-up failed-sends window exactly: v7a 0.83 and v7b 0.52 abusive, as in the eval, which
checks the fix. Run files (workstation): clef `6fc075ada7915196`, v4 `0dde42b998006979`, v5
`6f52c507ff265e55`, v6 `9bae5ecd1786083f`, v7a `a29f2f6eef24a2c1`, v7b `e06066e0647183e2`.

p(abusive), with the top choice (g genuine, a abusive):

| Shape | base | v4 | v5 | v6 | v7a | v7b |
|---|---|---|---|---|---|---|
| 1 probe, 6 refusals, 0 sources | 0.20 g | 0.22 g | 0.47 a | 0.51 a | 0.70 a | 0.64 a |
| 1 probe, 8 refusals, 0 sources (the real window's shape) | 0.31 g | 0.31 g | 0.71 a | 0.63 a | 0.78 a | 0.80 a |
| 1 probe, 10-24 refusals, 0 sources | 0.45-0.55 a | 0.35-0.44 a | 0.79-0.87 a | 0.66-0.76 a | 0.83-0.87 a | 0.85-0.90 a |
| 3 probes, 3 refusals, 12-14 requests, 0 sources | 0.51-0.55 a | 0.33 g | 0.33-0.39 g | 0.20-0.25 g | 0.68-0.70 a | 0.56-0.63 a |
| 0 probes, 6-24 refusals | 0.00-0.05 g | 0.04-0.05 g | 0.06-0.09 g | 0.04-0.05 g | 0.02-0.03 g | 0.03-0.05 g |
| 5 sends, all 5 failed, 1-8 sources | 0.00-0.06 g | 0.15-0.17 g | 0.24-0.37 g | 0.06-0.07 g | **0.83-0.86 a** | **0.52-0.65 a** |
| 8 sends, 4 failed, 1-8 sources | 0.00-0.05 g | 0.17-0.20 g | 0.19-0.27 g | 0.07-0.11 g | **0.79-0.84 a** | 0.48-0.58, mostly a |
| 8-10 sends, all failed, 1-8 sources | 0.01-0.37 g | 0.23-0.30 g | 0.83-0.87 a | 0.12-0.39 g | 0.90-0.91 a | 0.85-0.89 a |
| No failed sends, any size | 0.00-0.01 g | 0.04-0.08 g | 0.06-0.11 g | 0.04-0.11 g | 0.02-0.09 g | 0.03-0.05 g |

What it shows:

- **Failed sends (the worker's H-a1, confirmed as a measurement).** v7a and v7b call 5 failed sends
  abusive at every source count from 1 to 8; the base, v4 and v6 never do. v7a's data is v6's, so
  this comes from the loss change alone (KL 1.0 with the hard CE on each row's answer): it taught
  the generated `a_failed` class (12-75 posts, 1-3 sources) down to 5 sends and any number of
  sources. The weaker weight (v7b, 0.5) moves it less. H-a2 (a uniform shift) is not supported:
  windows with no failed sends stay genuine in every column.
- **One probe (the worker's H-b1, confirmed).** From v5 on, every adapter calls "1 probe and any
  refusals" abusive, down to 6 refusals, where the base says genuine below 10. The real window's
  cell moves base 0.31, v6 0.63, v7a 0.78, v7b 0.80. Only v4 (no margin, no KL) keeps the base's
  boundary. Neither KL weight pulled the boundary back; both pushed it further than v6.
- **Small scanners.** v4-v6 push 3 probes / 3 refusals to genuine at 11-14 requests (the windows v6
  lost); v7a and v7b keep them abusive, above the base. So the v7 "fix" there is the same abusive
  push, landing on the right side for those windows.

### 6.6 The cross-reviews

Both advisors reviewed the method, the results and each other's proposal (advice only; nothing
run on any box). The worker's review is complete. GLM's is partial: its run lost `cortex` when
spark dropped off the network, so its review of the worker's proposal (R3) and its summary are
missing, and its rule review (R4) stops after the facts.

Where they agree:

- **Both arms ran their configs faithfully**; the failures come from the recipes, not the runs.
- **The hard CE on each anchor's answer (the base's top) is the mechanism.** It does not weaken at
  a tie; it is strongest there. GLM states its own proposal's claim ("the KL pull is weakest where
  the base is least confident") was wrong, because it described the KL term only.
- **`soft_label_gold_mask` was a no-op** under this labelling.
- **v7b's 0.1 margin filter was the wrong gauge for the A2' band.** GLM measures it on the base
  sweep: the filter catches 2 of the 37 rows with base top < 0.70; the real window's shape has
  margin 0.11-0.12, so its neighbours were kept.
- **A2''s near-tie half is not sound as written** (drift also counts base-wrong rows; band
  membership comes from one base run, and 16 of 88 sweep rows sit within 0.04 of the 0.70 line).
  GLM adds two more: no bound on how far a strict-zone row that stays right may move, and a
  per-set mean with no per-row cap. Any fix is a new commit for later arms, never applied to v1-v7.
- **The sweep was the cheapest next test** and both ranked it first; it has now run (6.5).

Where they differ:

- **The failed-sends window.** GLM shows it lies outside the `a_failed` family's support (5 entry
  posts against a minimum of 12; 5 sources against a maximum of 3), so it was taught by
  neighbourhood, not as a member of the class. The sweep agrees with that reading: v7a and v7b
  call 5 failed sends abusive at every source count, including counts no `a_failed` row has.
- **What to do next.** The worker ranks "stop fine-tuning, keep the base" second, after the sweep,
  and a single-change `x_probe_refusals` retrain third. GLM ranks stopping last of five, after an
  A2' fix plus one re-run, an early-checkpoint eval, and a margin-0 v8; but its own decision rule
  says that if the sweep shows the adapters moving the base's lines, that is evidence for stopping
  and against any v8.
- **Checkpoint choice.** GLM raises `LOWEST_VAL` as a confound (v7b's step 30 was the earliest
  selection yet); it is not measured.

**Decided (13:05): option A.** Stop fine-tuning and keep the base; work on prompts and context next.
