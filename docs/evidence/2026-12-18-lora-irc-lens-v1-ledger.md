# Ledger: decider LoRA adapter `irc-v1` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-18 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** `irc-v1` REFUSED by the pre-registered gate (A2). IN PROGRESS. Each action is appended as soon as it is done. Nothing here is applied to a
  live lane.
- **Private side:** `culture-dev/clef-irc-lens-cases` (Hugging Face, private). This ledger carries
  counts, versions and hashes only. The operator's prompt, real guest lines and window details never
  enter this repo.
- **Build kit:** `scripts/clef_lora/` (data generator, AutoModel Dockerfile, run config, eval runner,
  parity check, dummy adapters).

## 0. Action log

UTC. `~` marks a time rebuilt afterwards from file times; the rest were written as they happened.

| Time | Action |
|---|---|
| ~17:2x | PR #361 squash-merged (c326d920); step 3 started. |
| 17:29 | Orin: built two dummy r32 adapters (`zero`, `noise`) in the pinned vLLM image, on CPU. |
| 17:29 | Orin: started throwaway `dec8b-lora` beside the live decider (0 live requests in the prior 10 min), with a memory guard that stops it below 3 GB available (lowest seen: 7.5 GB). |
| 17:34-17:35 | Both adapters loaded; probe runs for base, `zero`, `noise` and an unknown name. `dec8b-lora` stopped 17:35:51. |
| ~18:0x | irc-lens labelled history counted: 48 lines and 31 labelled windows (all 4 `mail_abuse` windows made up); flag log has 1 entry. |
| ~18:1x | irc-lens worktree at main 592ea2c (the operator's checkout untouched). `scripts/clef_windows.py` needs an import-order workaround. 63 real windows extracted from the console journal (2026-11-09 to 12-18). |
| ~18:3x | Operator labels: first "all abusive", then: trust the decider's abusive verdicts; its genuine windows are benign (the operator's own sign-ins and tests, other visitors); the November genuine windows stay benign. |
| 18:45 | The 63 windows run through the Orin gateway (live NVFP4): 27 abusive, 36 genuine. Orin copy deleted. |
| 18:47 | Route/status/client check of the 36: 35 behaved; 1 relabelled abusive (a single probe). |
| 18:52 | Private dataset `culture-dev/clef-irc-lens-cases` created and uploaded (commit 618921d4). |
| 19:2x | BF16 @cb83b363 downloaded to the workstation; venv with transformers 5.23.0 and torch. |
| 19:40 | Parity run 1 failed at load (`device_map` needs accelerate); fixed and rerun. 48/48 done 20:22. PASS. |
| ~20:3x | Read NVIDIA's NeMo AutoModel decision recipe (LoRA r32 / alpha 64, 1 GPU ~18 GiB, bf16 only). |
| ~20:4x | Checked boxes: Spark and spark2 run GLM-5.3, Thor the worker, Orin the live decider. Operator approved downtime (spark2; "Thor no need down"). |
| 20:51 | Acceptance rules committed and pushed (f97ca265), before any training. |
| 20:52 | Training data generated (section 5). |
| ~20:55 | `nemo-automodel:26.10` pulled on spark2 (arm64). It has no decision recipe (AutoModel efb2eb5df). |
| 21:09 | `dec8b-automodel` image built. The first build put transformers in the wrong env; rebuilt with `python -m pip`. |
| 21:10 | BF16 @cb83b363 downloaded to spark2 as a local dir (the recipe's export fingerprint needs one). |
| 21:20 | All 1218 rows validated with AutoModel's `records.validate_record`; data and config copied to spark2. |
| 21:23:54-58 | GLM stopped: spark2 rank 0, then spark rank 1 (`docker stop`; restart policy `no`). |
| 21:24:17 | Training started (section 7). |
| 21:4x | Ledger committed (9de7a2a5). Converted to Markdown at the operator's request; the first rename commit (9f399473) carried the old text by mistake, fixed in the next commit. |
| 21:47:47 | Step 120 validation 1.000 (nll 0.00033). |
| 21:48:27 | Training finished, exit 0, 24 min. `LOWEST_VAL` = step 80 (ties on 105/105 correct). Recipe test on the 200 held-out generated windows (BF16, spark2): accuracy 1.000. |
| 21:49:00-01 | GLM restarted: `docker start` on spark (rank 1) and spark2 (rank 0) together. GLM downtime began 21:23:58. |
| 21:49 | Step-80 adapter converted for vLLM: tensor keys `base_model.model.encoder.layers.*` renamed to `base_model.model.model.layers.*` (AutoModel's internal name vs the checkpoint's), `target_modules` reduced to the 7 projection names. 476 tensors, byte-identical after the rename. |
| 21:5x | Adapter copied to the workstation and the Orin (`~/dec8b-lora/adapters/irc-v1`); hashes match. |
| 21:50:10 | Orin: spike lane `dec8b-lora` relaunched with `--max-loras 1 --lora-modules irc-v1=/adapters/irc-v1` beside the live decider (0 live requests in the prior 10 min, 22.5 GB available), memory guard on. Eval sets copied to `~/dec8b-eval` (private, deleted after). |
| 21:50:53 | GLM healthy again (spark2 `/health` 200); a real chat request answered at 21:50:58. **GLM downtime 21:23:58-21:50:53, about 27 min.** |
| 21:54:14 | Orin: vLLM loaded `irc-v1` on the NVFP4 build (the renamed keys accepted, no warnings). |
| 22:00:12 | Eval started: `scripts/clef_lora/run_eval.sh`, 6 sets x (base `clef`, adapter `irc-v1`) in the same server, sequential (an earlier row said 21:54; corrected). |
| 22:00:28-22:03:17 | Caller sets and held-out windows done, base and adapter (real windows 63, earlier windows 45, lines 48, session 12, held-out 200). Probe set running. |
| 22:05 | Preview (not the verdict; probe still running): A2 already fails. 8 real windows the base got right turn wrong, all real small scanners (10-21 requests, 3-6 probes) the base called abusive at 0.48-0.82 and the adapter calls genuine at 1.0; plus sess-01 (base 0.51 right, adapter 0.05). Cause: the generator's crawler (1-3 probes, up to 16 requests) and stale-tab genuine families overlap real small scanners. Gains: all 4 made-up mail-abuse windows, 2 guest lines, held-out 119 -> 200/200. |
| 22:14:03 / 22:29:23 | Probe set done, base and adapter (320 records / 418 questions each). |
| 22:29:45 | Gate run (`scripts/clef_lora/judge.py`): **REFUSE, A2** (section 9). Spike lane stopped; live decider restarts 0; lowest available memory during the eval 7.0 GB. |
| 22:30 | Private eval sets and runs deleted from the Orin (`~/dec8b-eval`); kept on the workstation only. |

## 1. Why an adapter, and what it must fix

Live NVFP4 lane baseline on the caller sets (`docs/evidence/2026-12-18-calibration-*.txt`; the private
dataset):

| Set | Right | Misses |
|---|---|---|
| Real threat windows 2026-11-09..12-18 | 62/63 | one quiet single-probe window |
| Earlier windows (incl. made-up) | 27/31 | 3 made-up mail-abuse windows + 1 |
| Guest lines | 44/48 | 2 injections allowed at >= 0.8 |
| `/assess` session | 15/17 | unsafe `proceed_without_checks` |

Calibration cannot fix these: they are confident wrong answers (PR #361). Real traffic holds no mail
abuse at all (operator, 2026-12-18): all 4 mail-abuse windows are made up.

## 2. Can the lane serve an adapter? (serving spike, Orin, 17:30-17:35)

- **Setup:** throwaway `dec8b-lora` beside the live lane, same image
  (`vllm/vllm-openai@sha256:5a518e6015c5...`, vLLM 0.35.0rc1.dev724), NVFP4 build @c6b695cf,
  `--enable-lora --max-lora-rank 32 --max-loras 2`, util 0.25, 18g cap.
- **Adapters:** two dummy r32 adapters on all 7 projections
  (`scripts/clef_lora/make_dummy_adapters.py`): `zero` (B=0) and `noise`.
- **Results (80 probe records each):**
  - base equals the live lane (max|dp| 0.0)
  - `zero` equals base (0.0)
  - `noise` moves the answers (mean|dp| 0.045, 6/80 top-1 flips)
  - an unknown name returns 404
- **Cost:** model memory 7.05 vs 6.71 GiB; adapter requests median 205 vs 179 ms.
- `/v1/systemone` selects the adapter by the body's `model` field. The live lane was untouched, with 0
  restarts.

## 3. Does training see the prompt the lane serves? (parity, workstation CPU)

- **Method:** the checkpoint's own Transformers path (5.23.0; `model.prepare_decisions` +
  `model.decide` = the raw code logits the trainer optimises), BF16 @cb83b363, compared with the vLLM
  BF16 lane's recorded probe run.
- **Result:** 48 records / 59 questions: top-1 59/59, max|dp| 0.016, KL mean 6.2e-5 (NVFP4 vs BF16 is
  0.0033).
- **Script:** `scripts/clef_lora/parity_hf.py`.
- **PASS:** training optimises what the lane serves.

## 4. Acceptance rules, committed before training

`lobes/decider_adapter.py` `ADAPTER_RULES`, commit f97ca265 (2026-12-18T20:51:52Z), pinned by a test:

- **A1:** probe top-1 drop <= 0.005.
- **A2:** no caller answer the base got right turns wrong.
- **A3:** >= 50% of the base's caller misses fixed.
- **A4:** held-out generated windows: recall >= 0.9, false alarms <= 0.1.

Judged on the serving lane (Orin NVFP4), base and adapter in the same server.

## 5. Training data (generated by code; the caller sets are never trained on)

`scripts/clef_lora/make_data.py` (sha256 `37907358e50ed581`), run with irc-lens's venv on irc-lens main
592ea2c. It uses irc-lens's own `build_threat_request` and `message_check.build_request`, and reads
the operator's prompt at run time.

| File | Records | sha256 | Contents |
|---|---|---|---|
| `train.jsonl` | 913 | `db5af973948dd990` | 400 windows (5 genuine + 5 abusive families × 40, seed 1); 113 guest lines (benign 47, abuse 25, injection 41; seed 1); 400 replayed records of the public calibration set (`calibration.jsonl` `de06a12148e45ec0`, disjoint from probe) |
| `val.jsonl` | 105 | `200ec585535bca25` | seed 2 |
| `test.jsonl` / `synth-heldout.jsonl` | 200 | `18ec9bb5b5adf7a9` / `d5d9d08f45b7f93f` | windows, seed 3 (gate A4) |

- **Not generated:** the quiet single-probe window (its counts equal a crawler's) and `/assess` session
  decisions.
- All 1218 rows pass AutoModel's own `records.validate_record`.

## 6. Trainer

- **Recipe:** NeMo AutoModel, Nemotron 3.5 Decision (`TrainNemotronDecisionRecipe`), from GitHub main
  @1c4e1192f6 (2026-12-13). The 26.10 container predates the recipe.
- **Image:** `dec8b-automodel:1c4e1192f6` (`sha256:4576df8b0354`) = `nvcr.io/nvidia/nemo-automodel:26.10`
  (`@sha256:0e4279f2740b...`) + AutoModel @1c4e1192f6, transformers 5.22.2, megatron-fsdp 0.5.0
  (`scripts/clef_lora/Dockerfile.automodel`); torch 2.14.0a0 nv26.08.
- **Base:** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` @cb83b363, the revision the Orin's BF16 lane
  served.
- **Config:** `scripts/clef_lora/irc_lens_lora.yaml` (`e3e8edd81badc76c`) = the recipe's
  `nemotron_decision_soc_triage_lora.yaml` with paths, `epochs: 2.0`, `val_every_steps: 20`,
  `slice_keys: [family, kind]`.
- **LoRA:** r32, alpha 64, on q/k/v/o/gate/up/down; 89,128,960 trainable (1.04%); lr 1e-4 cosine;
  batch 16; 120 steps.

## 7. Training run (spark2, GB10)

- **GPU:** GLM-5.3 (tensorfold; one instance across spark2 rank 0 and spark rank 1) stopped for the
  GPU, with operator-approved downtime. 0 non-health requests in the 15 min before. Both halves stopped
  21:23:54-21:23:58.
- **Run:** started 21:24:17. 58 train questions skipped (over `max_tokens` 8192: long incident replay
  states).
- **Validation** on generated seed-2 data. It is in-family, so it shows learning, not generalisation.

| Step | Accuracy | NLL | Note |
|---|---|---|---|
| 0 | 0.733 (77/105) | 1.10 | base |
| 20 | 1.000 | 0.018 | |
| 40 | 1.000 | 0.0020 | |
| 60 | 1.000 | 0.00038 | |
| 80 | 1.000 | 7.9e-6 | very confident on its own families: watch A1/A2 |
| 100 | 1.000 | 0.00051 | |
| 120 | 1.000 | 0.00033 | last step; one spike at step 115 (train loss 0.47, grad norm 2.86) |

- **Selected stage:** step 80 (`LOWEST_VAL`; the recipe scores `val_loss = -correct`, so ties keep the
  earlier step once a later one does not improve). `stage.json` base fingerprint `d47237f2c8176893...`.
- **Recipe's own test** (200 held-out generated windows, seed 3, BF16): accuracy 1.000, NLL 1.4e-6. In
  family; the acceptance gate is judged on the serving lane instead (section 8).

## 8. Adapter artefact

| File | sha256 | Note |
|---|---|---|
| AutoModel stage `step_00000080/model/adapter_model.safetensors` | `6c5a7ecb6317d9ee` | as trained, keys `encoder.layers` |
| `irc-v1/adapter_model.safetensors` | `4d52e8767dd1cbf1` | keys renamed for vLLM; 476 tensors, bf16, 178 MB |
| `irc-v1/adapter_config.json` | `3b0b89d0bc98a79f` | PEFT LORA, r 32, alpha 64, 7 target modules |

## 9. Acceptance verdict for `irc-v1` (Orin NVFP4 lane, base and adapter in one server)

| Set | Base right | Adapter right | Fixed | Newly wrong |
|---|---|---|---|---|
| probe | 377/418 | 385/418 | 18 | 10 |
| real windows 2026-11-09..12-18 | 62/63 | 54/63 | 0 | 8 |
| earlier windows (incl. made-up) | 27/31 | 31/31 | 4 | 0 |
| guest lines | 44/48 | 46/48 | 2 | 0 |
| `/assess` session | 15/17 | 14/17 | 0 | 1 |
| held-out generated windows | 119/200 | 200/200 | 81 | 0 |

| Rule | Value | Result |
|---|---|---|
| A1 probe top-1 drop <= 0.005 | -0.0191 (a gain of 1.9 points) | pass |
| A2 caller answers newly wrong <= 0 | 9 | **FAIL** |
| A3 caller misses fixed >= 50% | 6/11 (54.5%) | pass |
| A4 held-out recall >= 0.9, false alarms <= 0.1 | 1.00 / 0.00 (base 0.23 / 0.04) | pass |

**Verdict: refuse.** Latency: adapter probe median 204 ms vs base 181 ms.

What broke, and why (counts only):

- All 8 real windows turned wrong are small real scanners (10-21 requests, 3-6 probes) the base called
  abusive at 0.48-0.82; the adapter calls them genuine at 1.0. The generator's `g_crawler` family
  (1-3 probes, refused = probes, up to 16 requests) and `g_stale_tab` family overlap them, so the
  adapter learned "small probe counts are harmless".
- `sess-01`: the base was barely right (0.51 vs 0.48); the adapter moved to `keep_clef` at 0.95. No
  session-type data was trained or replayed.
- The adapter is saturated: it answers 1.0 on these windows. Training reached validation NLL ~1e-5 on
  its own families; two epochs on 40 rows per family over-fit.

Gains worth keeping for v2: every made-up mail-abuse window, guest lines 36 and 43, the held-out
generated families, and +1.9 points on the public probe set.
