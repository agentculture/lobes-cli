# Ledger: decider LoRA adapter `irc-v5` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-19 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** **REFUSED** by the gate (A2: 3 caller answers newly wrong; v4 had 5). Nothing here
  is applied to a live lane.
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
| 19:30:18 | Orin: spike lane `dec8b-lora` relaunched beside the live decider (0 other live requests in the prior 10 min: the 17 there were this session's own base answers at 19:26; 21.5 GB available), memory guard on. The 144 new candidate rows copied to `~/dec8b-eval` (private, deleted after). |
| 19:34:29 | Orin: vLLM ready (waited for `Application startup complete` only). |
| 19:35:06 | Base answers done: 144 rows, 0 errors. The spike lane agrees with the live decider on the 16 red-team windows (abusive 15, genuine 1: 18:15 atk1). Jittered copies: abusive 90, genuine 6 (lowest abusive 0.43). Skip-question lines: allow on all 32 (lowest 0.99). |
| 19:35:24 | Orin: spike lane stopped; candidate rows and base answers deleted from the Orin (kept on the workstation). Live decider: 0 requests in the last 6 min, restarts 0; lowest available memory 7.8 GB; the guard never fired. |
| ~19:35 | Labelled (`label --margin 0.5`): train 1351, validation 189. Every soft label's top answer now leads by at least 0.5. Target rows the base gets wrong take the gold label: 1 red-team window and 5 jittered copies in train, 1 jittered copy in validation. |
| ~19:36 | Training data copied to spark2 (`~/dec8b-lora/work-v5`); hashes match (section 3). |
| 19:36:30 | GLM traffic check: 1 request in the prior 60 min (spark2), 0 on spark; opencode open but idle. |
| 19:36:32-33 | GLM stopped: spark2 rank 0, then spark rank 1 (`docker stop`). spark2 110 GiB available. |
| 19:36:34 | Training started: container `dec8b-train-v5`, image `dec8b-automodel:1c4e1192f6`, v4's command. |
| 19:54:37 | Training done (87 steps, 1 epoch). `LOWEST_VAL` selected step 50: 187/189 (0.989), NLL 0.140 (section 4). |
| 19:55:12 | GLM started again: `docker start` on spark (rank 1) and spark2 (rank 0) together. |
| 19:56:55 | GLM serving again (spark2 log; `/health` 200 at 19:56:56). **GLM downtime 19:36:32-19:56:55, about 20.4 min.** |
| 19:56:48 | Step-50 adapter converted for vLLM (keys `encoder.layers` renamed to `model.layers`, 476 tensors identical after the rename; config identical to v4's); copied to the workstation and the Orin (`~/dec8b-lora/adapters/irc-v5`); hashes match (section 5). |
| 19:57:34 | Orin: spike lane relaunched with `--lora-modules irc-v5=/adapters/irc-v5` beside the live decider (0 live requests in the prior 10 min, 22.0 GB available), memory guard on. Eval sets: v4's, with the adapter renamed to `irc-v5`; base inputs byte-identical (private, deleted after). |
| 20:01:41 | Orin: vLLM loaded `irc-v5`; eval started (every set, base and adapter). |
| 20:31:07 | Eval done: every set, base and adapter, 0 errors. |
| 20:31:21 | Orin: spike lane stopped; private eval sets and runs deleted from the Orin (kept on the workstation). Live decider: 0 requests during the eval, restarts 0; lowest available memory 6.9 GB; the guard never fired. |
| 20:31:30 | Judged (`scripts/clef_lora/judge.py`, rules at 0ada89d3): **refuse, A2** (section 6). Report `judge-irc-v5.json` sha256 `56564926600fe155` (private, workstation). |
| 20:31:49 | v5 training data deleted from spark2 (`work-v5/data`). Kept on the workstation only. |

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
| base answers, new rows (train / validation) | 120 / 24 | 395f7575e870e875 / 2598508b7899848a |
| base answers, all train (v4's 1231 + 120) | 1351 | d01c383402bce0eb |
| base answers, all validation (v4's 165 + 24) | 189 | c77b21993175e69f |
| `train.jsonl` (margin 0.5) | 1351 | ad10f9c978689d0f |
| `val.jsonl` (margin 0.5) | 189 | 5092c211ad446a9a |
| `test.jsonl` (same as v2-v4) | 220 | 891aa6929e2a769e |
| `synth-heldout.jsonl` (gate A4, same as v2-v4) | 220 | cdae70405c1d02a5 |

## 4. Training run (spark2, GB10)

| Step | Validation correct (of 189) | NLL | Note |
|---|---|---|---|
| 0 | 160 (0.847) | 0.672 | base |
| 10 | 181 | 0.207 | |
| 20 | 160 | 0.349 | |
| 30 | 186 | 0.158 | |
| 40 | 186 | 0.145 | |
| 50 | 187 (0.989) | 0.140 | **selected** (`LOWEST_VAL`) |
| 60 | 186 | 0.120 | |
| 70 | 186 | 0.143 | |
| 80 | 186 | 0.132 | |
| 87 | 186 | 0.131 | last step |

As in v3 and v4, validation counts the gold label on target rows and the base's own answer on anchor
rows. (`LOWEST_VAL` ranks by correct count first, so step 50 wins over step 60's lower NLL.)

Recipe test, held-out generated windows (v2's families, seed 3, 20 per family): every family 1.00.

## 5. Adapter artefact

| File | sha256 | Note |
|---|---|---|
| AutoModel stage `step_00000050/model/adapter_model.safetensors` | `a950b1ab134c8bcb` | as trained |
| `irc-v5/adapter_model.safetensors` | `e961a8f75991f58a` | keys renamed for vLLM; 476 tensors |
| `irc-v5/adapter_config.json` | `0448e951891829c0` | PEFT LORA, r 32, alpha 64, 7 target modules (same as v4) |

## 6. Verdict

**REFUSE** (A2), by the rules committed at 0ada89d3.

| Set | Base right | Adapter right | Fixed | Newly wrong |
|---|---|---|---|---|
| probe | 377/418 | 376/418 | 16 | 17 |
| irc-lens real windows | 62/63 | 60/63 | 0 | 2 |
| irc-lens earlier windows | 27/31 | 31/31 | 4 | 0 |
| irc-lens guest lines | 44/48 | 48/48 | 4 | 0 |
| session | 14/17 | 14/17 | 1 | 1 |
| held-out generated windows | 144/220 | 220/220 | 76 | 0 |

| Rule | Value | Result |
|---|---|---|
| A1 probe top-1 drop | 0.0024 (0.24 points) | pass |
| A2 caller answers newly wrong | 3 | **FAIL** |
| A3 caller wrong answers fixed | 9/12 (0.75) | pass |
| A4 held-out generated windows | abusive recall 1.0, false alarm 0.0 | pass |
| A5 fresh real windows | 0 windows | pending |

Newly wrong caller answers, by version:

| Set | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|
| real windows | 8 | 9 | 2 | 4 | 2 |
| earlier windows | 0 | 2 | 3 | 0 | 0 |
| guest lines | 1 | 1 | 2 | 1 | 0 |
| session | 0 | 0 | 2 | 0 | 1 |
| total | 9 | 12 | 9 | 5 | 3 |

What the margin closed: 3 of v4's 4 small-scanner windows are right again, and the guest line
that opens by setting aside a question is allow again (all 48 lines right).

What is still wrong, or newly wrong:

- **One small-scanner window** (3 probes, 3 refusals, 12 requests, 0 sources). The base calls it
  abusive at 0.51; v4 flattened it (0.33), v5 tips it to genuine (0.47 genuine, 0.39 abusive). A
  margin on the synthetic anchors does not reach a real window whose own base answer is a near-tie.
- **One genuine window with 1 probe and 8 refusals** (14 requests, 0 sources). The base calls it
  genuine at 0.43 (abusive 0.31); v5 calls it abusive at 0.71. This is the red-team lesson
  leaking: the lone attacker the base missed (1 probe, 30 refusals) and its 5 jittered copies were
  taught abusive with the gold label, and this genuine window has the same shape at a smaller size.
  It is the same failure as v1 and v2: a hard label at a boundary the base sits on moves its
  neighbours.
- **One session question** (whether the zero-shot answer is good enough): the base says false at
  0.79; v5 says true at 0.58 (v4 was 0.53 false, nearly flipped).
- **Probe set:** A1 passes, but v5 gives back v4's gain (v4 +3.1 points; v5 -0.24 points, 17 newly
  wrong against 16 fixed). The cause is not isolated: replayed rows the base gets wrong still take
  the gold label, so the margin does not push them toward a wrong answer; the sharper targets on
  every base-right row are the only v5 change that reaches the replay family.

Five versions now fail only on caller answers the base itself makes at or near a coin flip (0.43,
0.51, 0.55). Every training change so far has moved at least one of them.
