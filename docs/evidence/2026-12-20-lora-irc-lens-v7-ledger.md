# Ledger: decider LoRA adapters `irc-v7a` and `irc-v7b` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-20 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** plan and rule fixed; not trained yet. Nothing here is applied to a live lane.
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

Pending.

## 6. Results

Pending.
