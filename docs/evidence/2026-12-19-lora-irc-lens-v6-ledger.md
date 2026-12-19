# Ledger: decider LoRA adapter `irc-v6` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-19 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** in progress. Each action is appended as soon as it is done. Nothing here is applied
  to a live lane.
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
