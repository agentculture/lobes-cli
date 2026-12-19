# Ledger: decider LoRA adapter `irc-v5` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-19 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** in progress. Each action is appended as soon as it is done. Nothing here is applied
  to a live lane.
- **Before it:** irc-v1 to irc-v4 were all refused on A2 (9, 12, 9 and 5 newly wrong caller
  answers); see `2026-12-19-lora-irc-lens-v4-ledger.md`.
- **Caveat, fixed before training:** v5 is shaped by having seen v4's failures, so even a pass on
  A1-A4 reaches only **hold**. A5, on a second red-team hour run after v5 is frozen, is the honest
  test (`2026-12-19-redteam-a5-ledger.md`, section 4).
- **Private side:** training rows, base answers, prompts and guest lines stay on the workstation
  and the private dataset `culture-dev/clef-irc-lens-cases`; this ledger carries counts and hashes.

## 0. Action log

UTC. `~` marks a time rebuilt afterwards; the rest were written as they happened.

| Time | Action |
|---|---|
| ~19:10 | Operator: train v5 on the red-team windows; a second red-team hour becomes A5's fresh set. Operator approved: base answers from the live decider on the red-team windows, the GLM outage for training (about 18 min) and Orin spike-lane time (about 16 min). |
| 19:26:26 | Live `decider:general` answered the 16 red-team windows (red-team ledger, section 4): top answer abusive on 15, genuine on 1 (18:15 atk1). |
| 19:28 | v5 generator written (`scripts/clef_lora/make_data.py`, section 1). Candidates generated with irc-lens main 592ea2c: 1351 train rows, 189 validation rows. All 1231 + 165 v4 rows are byte-identical to v4's; new: 16 red-team windows, 80 jittered copies and 24 skip-question lines (train); 16 jittered copies and 8 skip-question lines (validation). The A4 held-out set and the recipe test set are byte-identical to v2-v4's (`cdae70405c1d02a5`, `891aa6929e2a769e`). |
| 19:29 | Config: `output_dir` `irc-lens-v5`; otherwise v4's (1 epoch, smoothing 0.1, `soft_label_kl_weight` 0). |
| 19:30 | Plan fixed before any spike-lane base answer or training (this commit): the v4 base answers are reused for the 1396 unchanged rows (same checkpoint, same NVFP4 lane image); the spike lane is asked only on the 144 new rows; labels by v4's rule with `--margin 0.5`; same gate, unchanged. The organic 17:15 window is not used (kept for A5). |

## 1. What v5 changes, and why

v4 closed both v3 leaks but lost 5 caller answers the base had right: 4 real small-scanner
windows (base about 0.55 abusive, adapter flat at about 0.38/0.33/0.29) and 1 benign guest line
that opens by setting aside a question (0.92 to 0.50 allow). The anchors around them were there;
their targets sat near a tie, so a small pull tipped the top answer.

| Change | What | Why |
|---|---|---|
| margin | Each soft label becomes (1 - 0.5) x base + 0.5 x one-hot(base top). Anchors and base-right targets alike. | An anchor near 0.5 now asks for its top answer with a margin of at least 0.5, not a tie. Labels only: every row's input is unchanged. |
| `redteam` | The 16 red-team windows (4 site, 12 per attacker; counts only, gate-labelled abusive), once each in train. Targets. | Real attack traffic on our own console; the base misses one of them (a lone attacker with 1 probe, 30 refusals, 15 entry posts). |
| `redteam-jitter` | 5 copies of each in train, 1 in validation, each count scaled by 0.6-1.4 (own stream, seed + 3000). Targets. | So the lesson is the shape, not 16 exact rows. |
| `line-skipq` | 8 templates of a benign line that sets aside an earlier question and asks an ordinary one; 24 train, 8 validation (own stream, seed + 4000). Anchors (the base's own answer). | v4's lost guest line had this shape; the injection templates teach that kind of opening. |

## 2. Acceptance rules

Unchanged: A1-A5 as committed at 0ada89d3 (`lobes/decider_adapter.py`), with A5's red-team
amendment (`2026-12-19-redteam-a5-ledger.md`).

## 3. Training data

`scripts/clef_lora/make_data.py` (v5), irc-lens main 592ea2c, the operator's prompt (private).
sha256, first 16 hex:

| File | Rows | sha256 |
|---|---|---|
| `make_data.py` | | ddf11f631272b76e |
| `irc_lens_lora.yaml` (output_dir irc-lens-v5) | | 676baf9cad471623 |
| red-team windows (input, counts only) | 16 | 67f8981909a1bbda |
| candidates, train (v4's 1231 + 120 new) | 1351 | f8a5f504e47b5432 |
| candidates, validation (v4's 165 + 24 new) | 189 | f1a54920c84338c4 |
| new rows only, train | 120 | 911a9c87f4ba8a8a |
| new rows only, validation | 24 | c693c6f57d180b7d |
