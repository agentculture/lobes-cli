# Ledger: decider LoRA adapter `irc-v3` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-19 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** `irc-v3` REFUSED by the pre-registered gate (A2). Each action is appended as soon as
  it is done. Nothing here is applied to a live lane.
- **Previous:** `irc-v1` and `irc-v2`, both refused by the gate on A2, in opposite directions
  ([v1](2026-12-18-lora-irc-lens-v1-ledger.md), [v2](2026-12-19-lora-irc-lens-v2-ledger.md)). The
  base checkpoint, trainer image, recipe, serving lane, gate (A1-A5 at 0ada89d3) and private side
  are the same and are not repeated here.
- **Private side:** `culture-dev/clef-irc-lens-cases` (Hugging Face, private). This ledger carries
  counts, versions and hashes only.

## 0. Action log

UTC. `~` marks a time rebuilt afterwards; the rest were written as they happened.

| Time | Action |
|---|---|
| ~08:05 | Operator approved v3 as proposed: train only on what the base gets wrong (mail abuse, guest lines), anchor the probe-count windows with the base's own probabilities as soft labels, base answers from the Orin spike lane, and a GLM outage of about 15 min on spark2 (and spark) for training. |
| 08:07 | AutoModel @1c4e1192f6 soft labels read (`components/loss/decision.py`): with `soft_label_kl_weight: 0` a record's `soft_labels` replace the one-hot gold target in the cross-entropy and Brier terms; `label_smoothing` still mixes in the uniform distribution, which never changes a record's top option. |
| 08:08 | v3 generator written (`scripts/clef_lora/make_data.py`, two stages: `candidates`, then `label` from the base's answers). Candidates generated with irc-lens main 592ea2c: 1113 train rows (360 anchor windows, 240 target windows, 113 guest lines, 400 calibration replay), 135 validation rows. The A4 held-out set and the recipe test set are byte-identical to v2's (`cdae70405c1d02a5`, `891aa6929e2a769e`). |
| 08:08:32 | Orin: spike lane `dec8b-lora` relaunched beside the live decider (0 live requests in the prior 10 min, 21 GB available), memory guard on. Candidate rows copied to `~/dec8b-eval` (private, deleted after). |
| 08:10 | Config: `output_dir` `irc-lens-v3`; otherwise v2's (1 epoch, smoothing 0.1, `soft_label_kl_weight` 0). |
| 08:12:54 | Orin: vLLM ready (08:12:48, lowest available memory 7.9 GB at load); base answers started on the 135 validation rows, then the 1113 training rows (served name `clef`, no adapter). |
| 08:28:57 | Base answers done: 1248 rows, 0 errors. Live decider: 0 requests during the run, restarts 0; lowest available memory 6.1 GB. |
| 08:29:33 | Orin: spike lane stopped; candidate rows and base answers deleted from the Orin (kept on the workstation). |
| ~08:29 | Labeller fixed before use: calibration replay rows hold several questions, so targets are chosen per question; anchor rows carry the base's top answer in `answers`, so validation (`LOWEST_VAL`) rewards keeping the base's answer rather than a family name. |
| ~08:30 | v3 rows labelled (section 3); all 1468 rows (train, val, test) pass AutoModel's `records.validate_record`. |
| 08:30:20 | Data and config copied to spark2 `~/dec8b-lora/work-v3` (private, mode 700); hashes match section 3. |
| 08:30:25 | GLM traffic check: 0 requests in the prior 60 min on spark2 and spark; an opencode process open but idle. |
| 08:30:35-36 | GLM stopped: spark2 rank 0, then spark rank 1 (`docker stop`). spark2 110 GiB available. |
| 08:30:37 | Training started: container `dec8b-train-v3`, same image and checkpoint as v1 and v2. |
| 08:31:08 | 72 optimizer steps planned (1 epoch, batch 16). |
| 08:46:19 | Training finished, exit 0, 15.7 min. `LOWEST_VAL` = step 30 (132/135, NLL 0.244). Recipe test on the 220 held-out generated windows (BF16): accuracy 0.995, NLL 0.196, ECE 0.171 (section 4). |
| 08:46:26 | GLM started again: `docker start` on spark (rank 1) and spark2 (rank 0) together. |
| 08:46:40 | Step-30 adapter converted for vLLM (keys `encoder.layers` renamed to `model.layers`, 476 tensors byte-identical; config identical to v2's); copied to the workstation and the Orin (`~/dec8b-lora/adapters/irc-v3`); hashes match (section 5). |
| 08:47:19 | Orin: spike lane relaunched with `--lora-modules irc-v3=/adapters/irc-v3` beside the live decider (0 live requests in the prior 10 min, 21 GB available), memory guard on. Eval sets (v2's, with the adapter renamed) copied to `~/dec8b-eval` (private, deleted after). |
| 08:48:22 | GLM healthy again (spark2 `/health` 200). **GLM downtime 08:30:35-08:48:22, about 17.8 min.** No real request had arrived by 08:52 to confirm it end to end. |
| 08:51:48 | Orin: vLLM loaded `irc-v3` on the NVFP4 build. |
| 08:51:56 | Eval started: `scripts/clef_lora/run_eval.sh`, 6 sets x (base `clef`, adapter `irc-v3`) in the same server, sequential. |
| 08:52:29 | Preview (not the verdict): real windows 62 -> 61/63 by top answer; the small probe windows that v1 and v2 broke stay right. |
| 09:21:15 | All sets done, base and adapter. Live decider restarts 0; lowest available memory during the eval 6.8 GB; the guard never fired. |
| 09:21:39 | Gate run (`scripts/clef_lora/judge.py`, rules at 0ada89d3): **REFUSE, A2** (section 6). |
| 09:21:48 | Cleanup: spike lane stopped, guard exited; private eval sets and runs deleted from the Orin; v3 training data deleted from spark2 (`work-v3/data`). Kept on the workstation only. |

## 1. What v3 changes, and why

v1 and v2 both moved the line between 2 and 3 probes in a small window, because both taught it with
hard labels, and the base sits on that line at about 0.42 for real genuine windows. v3 does not
teach that line at all.

| Row group | Families | Target |
|---|---|---|
| anchors (probe-count windows) | page views, crawler (v1 and v2 ranges), stale tab (v1 and v2 ranges), scanner, small scanner, one probe beside many refusals, a single quiet probe | always the base's own probabilities (soft labels); half carry `distinct_sources=0`, like the access-log windows |
| targets (what the base misses) | mail burst, budget hits, reserved addresses, failed sends; genuine sign-in and busy day (their counterparts); guest lines; calibration replay | the gold label where the base's top answer is wrong, the base's probabilities where it is right |

Same as v2: 1 epoch, label smoothing 0.1, validation every 10 steps, `LOWEST_VAL`. The held-out set
for A4 is v2's, byte for byte (the v2 families at seed 3).

## 2. Acceptance rules

Unchanged: A1-A5 as committed at 0ada89d3 (`lobes/decider_adapter.py`). With 0 fresh real windows
so far, the best v3 can reach is **hold**.

## 3. Training data

`scripts/clef_lora/make_data.py` (v3), irc-lens main 592ea2c, the operator's prompt (private), base
answers from the Orin NVFP4 lane (served name `clef`). sha256, first 16 hex:

| File | Rows | sha256 |
|---|---|---|
| `make_data.py` | | 327e4317674688ea |
| `irc_lens_lora.yaml` (output_dir irc-lens-v3) | | 08e0c7c7dfb5c52c |
| base answers, train candidates | 1113 | fd919a401b89934b |
| base answers, validation candidates | 135 | a057999a7ac8a25a |
| `train.jsonl` | 1113 | 92e39fcb0de5d42c |
| `val.jsonl` | 135 | fc56bca17f7341bb |
| `test.jsonl` (same as v2) | 220 | 891aa6929e2a769e |
| `synth-heldout.jsonl` (gate A4, same as v2) | 220 | cdae70405c1d02a5 |

Training questions by target (train split):

| Group | Base's probabilities | Gold label (base wrong) |
|---|---|---|
| anchor windows (9 families x 40) | 360 | 0 |
| mail burst, budget hits, reserved addresses | 0 | 120 |
| failed sends | 19 | 21 |
| sign-in, busy day | 80 | 0 |
| guest lines (113) | 94 | 19 |
| calibration replay questions | 459 | 52 |

So 212 questions carry a hard gold label; every other question asks the adapter to keep the base's
own distribution.

## 4. Training run (spark2, GB10)

| Step | Validation correct (of 135) | NLL | Note |
|---|---|---|---|
| 0 | 107 (0.793) | 0.902 | base |
| 10 | 126 | 0.333 | |
| 20 | 130 | 0.216 | |
| 30 | 132 (0.978) | 0.244 | **selected** (`LOWEST_VAL`) |
| 40 | 130 | 0.176 | |
| 50 | 129 | 0.244 | |
| 60 | 131 | 0.232 | |
| 70 | 131 | 0.215 | |
| 72 | 131 | 0.212 | last step |

Validation here counts the gold label on target rows and the base's own answer on anchor rows, so
the base's step 0 is below 1.0 only on the targets it misses. The NLL stays near 0.2 because the
anchor targets are themselves uncertain (about 0.4-0.9).

Recipe test, held-out generated windows (v2's families, seed 3, 20 per family): every family 1.00
except `g_busy` 0.95.

## 5. Adapter artefact

| File | sha256 | Note |
|---|---|---|
| AutoModel stage `step_00000030/model/adapter_model.safetensors` | `c6744df61a9e3fdf` | as trained |
| `irc-v3/adapter_model.safetensors` | `0283bf0054ac8f8c` | keys renamed for vLLM; 476 tensors |
| `irc-v3/adapter_config.json` | `0448e951891829c0` | PEFT LORA, r 32, alpha 64, 7 target modules (same as v2) |

## 6. Acceptance verdict for `irc-v3` (Orin NVFP4 lane, base and adapter in one server)

| Set | Base right | Adapter right | Fixed | Newly wrong |
|---|---|---|---|---|
| probe | 377/418 | 378/418 | 19 | 18 |
| real windows 2026-11-09..12-18 | 62/63 | 60/63 | 0 | 2 |
| earlier windows (incl. made-up) | 27/31 | 28/31 | 4 | 3 |
| guest lines | 44/48 | 45/48 | 3 | 2 |
| `/assess` session | 15/17 | 13/17 | 0 | 2 |
| held-out generated windows (v2 families) | 144/220 | 220/220 | 76 | 0 |

| Rule | Value | Result |
|---|---|---|
| A1 probe top-1 drop <= 0.005 | -0.0024 (a gain of 0.2 points) | pass |
| A2 caller answers newly wrong <= 0 | 9 | **FAIL** |
| A3 caller misses fixed >= 50% | 7/11 (64%) | pass |
| A4 held-out recall >= 0.9, false alarms <= 0.1 | 1.00 / 0.00 | pass |
| A5 fresh real windows | 0 windows | pending (not reached) |

**Verdict: refuse.** Judge report sha256 `1f0f54109f9efb64` (private, workstation).

Newly wrong across the three versions (caller sets, A2):

| | v1 | v2 | v3 |
|---|---|---|---|
| real windows | 8 | 9 | 2 |
| earlier windows | 0 | 2 | 3 |
| guest lines | 1 | 1 | 2 |
| session | 0 | 0 | 2 |
| total | 9 | 12 | 9 |

What changed and what broke (counts only):

- The anchors worked where they were aimed: every small real probe window that v1 or v2 turned
  stays right, all 8 small real scanners included. Of the real windows only two turn: one with 1
  probe and 8 refusals (base 0.42 genuine, adapter 0.23), which is the one-probe-beside-refusals
  shape the base answers differently on generated and real windows; and one with 1 probe and 4 entry
  posts, which ends at a three-way tie (0.33 each).
- The mail-abuse lesson spreads to genuine windows with a few entry posts from few sources: 3
  earlier genuine windows with 5-8 entry posts (16-90 requests, 0-1 sources) go from about 0.87 to
  0.2-0.3. The generated genuine counterparts had 1-3 entry posts (sign-in) or 60-400 requests with
  5-40 sources (busy day), so nothing anchored the space between them and the mail bursts.
- The abuse-line lesson spreads to mild criticism: 2 benign lines (a complaint about speed, a
  disagreement with an answer) go from 1.0 allow to 0.2-0.3. The generated benign lines held no
  criticism.
- `sess-01` (the base's coin flip near 0.5) turns again, on both of its questions.
- The probe set churns more than v1 or v2 (19 fixed, 18 newly wrong, net +1), spread over the
  calibration sources; A1 passes.
- Gains: every made-up mail-abuse window, 3 guest lines, every held-out generated window (220/220,
  0 false alarms).
