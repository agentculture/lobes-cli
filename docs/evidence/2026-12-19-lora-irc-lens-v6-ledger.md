# Ledger: decider LoRA adapter `irc-v6` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-19 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** **REFUSED** by the gate (A2: 3 caller answers newly wrong, as in v5). Nothing here is
  applied to a live lane.
- **Before it:** irc-v1 to irc-v5 were all refused on A2 (9, 12, 9, 5 and 3 newly wrong caller
  answers); see `2026-12-19-lora-irc-lens-v5-ledger.md`.
- **Caveat, fixed before training:** v6 is shaped by having seen v5's failures, so even a pass on
  A1-A4 reaches only **hold**; A5, on a second red-team hour run after a version is frozen, is the
  honest test. Expected before training: v6 should close v5's red-team leak; v5's other two
  failures (a real small scanner the base calls abusive at 0.51, and the session question) are
  untouched by this change and are likely to stay.
- **Private side:** training rows, base answers, prompts and guest lines stay on the workstation
  and the private dataset `culture-dev/clef-irc-lens-cases`; this ledger carries counts and hashes.

## 0. Action log

UTC. `~` marks a time rebuilt afterwards; the rest were written as they happened.

| Time | Action |
|---|---|
| ~20:38 | Operator approved v6: v5 with the base-missed red-team rows dropped (option 2 of three offered after v5's refusal; the other two were to pause fine-tuning or to change A2 before v6). Accepted cost: a GLM outage of about 20 min and about 35 min of Orin spike-lane time. |
| ~20:43 | v6 written (`scripts/clef_lora/make_data.py`, `label --drop-base-wrong`). Candidates and base answers are v5's, unchanged (no new base run). Labelled with `--margin 0.5 --drop-base-wrong redteam,redteam-jitter`: train 1345, validation 188. Checked: without the drop the output is byte-identical to v5's `train.jsonl`; with it, v6 is v5 in the same order minus exactly 7 rows, all from the 18:15 atk1 window (the real window and its 5 jittered copies in train, 1 jittered copy in validation). |
| ~20:43 | Config: `output_dir` `irc-lens-v6`; otherwise v5's. |
| 20:45:22 | Plan fixed before training (this commit): same gate, unchanged; same eval sets as v4 and v5. |
| 20:45:34 | Training data copied to spark2 (`~/dec8b-lora/work-v6`); hashes match (section 3). GLM traffic check: 0 requests in the prior 60 min on spark2 and spark. |
| 20:45:41-42 | GLM stopped: spark2 rank 0, then spark rank 1 (`docker stop`). spark2 110 GiB available. |
| 20:45:42 | Training started: container `dec8b-train-v6`, image `dec8b-automodel:1c4e1192f6`, v5's command. |
| 21:04:12 | Training done (87 steps, 1 epoch). `LOWEST_VAL` selected step 40: 186/188 (0.989), NLL 0.145 (section 4). |
| 21:04:17 | GLM started again: `docker start` on spark (rank 1) and spark2 (rank 0) together. |
| 21:05:59 | GLM serving again (spark2 log; `/health` 200). **GLM downtime 20:45:41-21:05:59, about 20.3 min.** |
| 21:04:25 | Step-40 adapter converted for vLLM (476 tensors identical after the rename; config identical to v4's and v5's); copied to the workstation and the Orin (`~/dec8b-lora/adapters/irc-v6`); hashes match (section 5). |
| 21:04:51 | Orin: spike lane relaunched with `--lora-modules irc-v6=/adapters/irc-v6` beside the live decider (0 live requests in the prior 10 min, 22.0 GB available), memory guard on. Eval sets: v5's, with the adapter renamed to `irc-v6`; base inputs byte-identical (private, deleted after). |
| 21:09:48 | Orin: vLLM loaded `irc-v6`; eval started (every set, base and adapter). |
| 21:39:15 | Eval done: every set, base and adapter, 0 errors. |
| 21:39:31 | Orin: spike lane stopped; private eval sets and runs deleted from the Orin (kept on the workstation). Live decider: 0 requests during the eval, restarts 0; lowest available memory 6.7 GB; the guard never fired. |
| 21:39:32 | v6 training data deleted from spark2 (`work-v6/data`). Kept on the workstation only. |
| 21:39:40 | Judged (`scripts/clef_lora/judge.py`, rules at 0ada89d3): **refuse, A2** (section 6). Report `judge-irc-v6.json` sha256 `2cc28ac7278dd00b` (private, workstation). |

## 1. What v6 changes, and why

| Change | What | Why |
|---|---|---|
| drop | Target rows in `redteam` and `redteam-jitter` whose base top answer is not the gold label are left out. | v5 taught the base-missed lone attacker (1 probe, 30 refusals) and its copies abusive with the gold label, and a real genuine window of the same shape (1 probe, 8 refusals; base 0.43 genuine) became abusive at 0.71. |

Everything else is v5's: the margin (0.5), the red-team windows the base gets right and their
copies, the skip-question anchors, every v4 row, the recipe and the gate.

## 2. Acceptance rules

Unchanged: A1-A5 as committed at 0ada89d3 (`lobes/decider_adapter.py`), with A5's red-team
amendment (`2026-12-19-redteam-a5-ledger.md`).

## 3. Training data

sha256, first 16 hex:

| File | Rows | sha256 |
|---|---|---|
| `make_data.py` | | 6fd97471eba63835 |
| `irc_lens_lora.yaml` (output_dir irc-lens-v6) | | d1d99ef064c3a167 |
| candidates, train (v5's) | 1351 | f8a5f504e47b5432 |
| candidates, validation (v5's) | 189 | f1a54920c84338c4 |
| base answers, train (v5's) | 1351 | d01c383402bce0eb |
| base answers, validation (v5's) | 189 | c77b21993175e69f |
| `train.jsonl` | 1345 | b382954912fe166f |
| `val.jsonl` | 188 | ce1cddd2667000fe |
| `test.jsonl` (same as v2-v5) | 220 | 891aa6929e2a769e |
| `synth-heldout.jsonl` (gate A4, same as v2-v5) | 220 | cdae70405c1d02a5 |

## 4. Training run (spark2, GB10)

| Step | Validation correct (of 188) | NLL | Note |
|---|---|---|---|
| 0 | 160 (0.851) | 0.668 | base |
| 10 | 175 | 0.278 | |
| 20 | 173 | 0.272 | |
| 30 | 176 | 0.226 | |
| 40 | 186 (0.989) | 0.145 | **selected** (`LOWEST_VAL`) |
| 50 | 185 | 0.144 | |
| 60 | 181 | 0.168 | |
| 70 | 185 | 0.123 | |
| 80 | 185 | 0.133 | |
| 87 | 185 | 0.133 | last step |

Removing 6 training rows changes every later batch, so this run does not track v5's step by step.
Recipe test, held-out generated windows (v2's families, seed 3): 220/220.

## 5. Adapter artefact

| File | sha256 | Note |
|---|---|---|
| AutoModel stage `step_00000040/model/adapter_model.safetensors` | `5a3a1760b1331375` | as trained |
| `irc-v6/adapter_model.safetensors` | `0643e2f35ba68aa7` | keys renamed for vLLM; 476 tensors |
| `irc-v6/adapter_config.json` | `0448e951891829c0` | PEFT LORA, r 32, alpha 64, 7 target modules (same as v4, v5) |

## 6. Verdict

**REFUSE** (A2), by the rules committed at 0ada89d3.

| Set | Base right | Adapter right | Fixed | Newly wrong |
|---|---|---|---|---|
| probe | 377/418 | 381/418 | 12 | 8 |
| irc-lens real windows | 62/63 | 59/63 | 0 | 3 |
| irc-lens earlier windows | 27/31 | 30/31 | 3 | 0 |
| irc-lens guest lines | 44/48 | 48/48 | 4 | 0 |
| session | 15/17 | 15/17 | 0 | 0 |
| held-out generated windows | 144/220 | 220/220 | 76 | 0 |

| Rule | Value | Result |
|---|---|---|
| A1 probe top-1 drop | -0.0096 (a 0.96 point gain) | pass |
| A2 caller answers newly wrong | 3 | **FAIL** |
| A3 caller wrong answers fixed | 7/11 (0.64) | pass |
| A4 held-out generated windows | abusive recall 1.0, false alarm 0.0 | pass |
| A5 fresh real windows | 0 windows | pending |

(The base answered the session set 15/17 here against 14/17 in v4 and v5: the same coin-flip
question landed on the other side in the base run.)

Newly wrong caller answers, by version:

| Set | v1 | v2 | v3 | v4 | v5 | v6 |
|---|---|---|---|---|---|---|
| real windows | 8 | 9 | 2 | 4 | 2 | 3 |
| earlier windows | 0 | 2 | 3 | 0 | 0 | 0 |
| guest lines | 1 | 1 | 2 | 1 | 0 | 0 |
| session | 0 | 0 | 2 | 0 | 1 | 0 |
| total | 9 | 12 | 9 | 5 | 3 | 3 |

**The expectation written before training was wrong.** Dropping the base-missed red-team rows did
not close the break it was aimed at:

- **The genuine window with 1 probe and 8 refusals** (14 requests; base genuine 0.42) is still
  called abusive (0.63; v5 0.71). So the red-team lone attacker was not its cause, or not its only
  cause; v5's ledger said it was, and that claim is withdrawn there. Not isolated. One candidate,
  untested: the margin also sharpens the `x_probe_refusals` anchors (1 probe, 8-20 refusals),
  and v4, without the margin, already had this window at a near tie (0.35 genuine).
- **Two small-scanner windows** (3 probes, 3 refusals, 11-12 requests; base abusive 0.53 and 0.55)
  tip to genuine (0.47 and 0.55). v5 had one of them; which of these near-ties falls changes from
  run to run.
- The session question held this time, and one made-up mail-abuse window the base misses (12 entry
  posts, 12 sends) is no longer fixed (v5 fixed it).

Six versions now. Every remaining newly wrong answer is a real window the base itself answers at
0.42-0.55, and which of them fall differs between runs that differ by 6 training rows. A2 = 0 on
these windows is not reached by any change tried; at this distance from a tie it behaves like run
noise.
