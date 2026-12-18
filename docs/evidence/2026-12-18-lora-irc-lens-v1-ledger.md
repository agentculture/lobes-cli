LEDGER — decider LoRA adapter irc-v1 (step 3 of the Decision-8B plan), Nemotron Decision-8B
started: 2026-12-18 (UTC) · operator: lobes (Claude), at the operator's request
status: IN PROGRESS. Appended as the work happens; nothing here is applied to a live lane.
private side: culture-dev/clef-irc-lens-cases (HF, private). This ledger carries counts, versions and hashes
only; the operator's prompt, real guest lines and window details never enter this repo.
build kit: scripts/clef_lora/ (data generator, AutoModel Dockerfile, run config, eval runner, parity check)

== 0. action log (UTC; "~" = rebuilt afterwards from file times, others written as they happened) ==
~17:2xZ  PR #361 squash-merged (c326d920); step 3 started.
 17:29Z  Orin: built two dummy r32 adapters (zero, noise) in the pinned vLLM image, CPU.
 17:29Z  Orin: started throwaway dec8b-lora beside the live decider (0 live requests in prior 10 min) + memory
         guard (stop below 3 GB available; lowest seen 7.5 GB).
 17:34Z  both adapters loaded; probe runs base/zero/noise/unknown 17:34-17:35Z; dec8b-lora stopped 17:35:51Z.
~18:0xZ  irc-lens labelled history counted: 48 lines, 31 labelled windows (all 4 mail_abuse made up), flag log 1.
~18:1xZ  irc-lens worktree at main 592ea2c (operator's checkout untouched); scripts/clef_windows.py needs an
         import-order workaround. 63 real windows extracted from the console journal (2026-11-09..12-18).
 ~18:3xZ operator labels: first "all abusive", then: trust the decider's abusive verdicts; its genuine ones
         are benign (operator's own sign-ins/tests, other visitors); November genuine stay benign.
 18:45Z  the 63 windows through the Orin gateway (live NVFP4): 27 abusive / 36 genuine; Orin copy deleted.
 18:47Z  per-window route/status/client check of the 36: 35 behaved; 1 relabelled abusive (single probe).
 18:52Z  private dataset culture-dev/clef-irc-lens-cases created and uploaded (private, commit 618921d4).
 19:2xZ  BF16 @cb83b363 downloaded to the workstation; venv transformers 5.23.0 + torch.
 19:40Z  parity run 1 failed at load (device_map needs accelerate); fixed, rerun; 48/48 done 20:22Z. PASS.
 ~20:3xZ read NVIDIA's NeMo AutoModel decision recipe (LoRA r32/alpha 64, 1 GPU ~18 GiB, bf16 only).
 ~20:4xZ checked boxes: Spark/spark2 GLM-5.3, Thor worker, Orin live decider; operator approved downtime
         (spark2; "Thor no need down").
 20:51Z  acceptance rules committed and pushed (f97ca265) before any training.
 20:52Z  training data generated (section 5).
 ~20:55Z nemo-automodel:26.10 pulled on spark2 (arm64; no decision recipe inside: AutoModel efb2eb5df).
 21:09Z  dec8b-automodel image built (first build put transformers in the wrong env; rebuilt with python -m pip).
 21:10Z  BF16 @cb83b363 downloaded to spark2 (local dir, as the recipe's export fingerprint needs).
 21:20Z  all 1218 rows validated with AutoModel's records.validate_record; data + config copied to spark2.
 21:23:54-58Z  GLM stopped: spark2 rank 0, then spark rank 1 (docker stop; restart policy "no").
 21:24:17Z training started (section 7).

== 1. why an adapter, and what it must fix ==
Live NVFP4 lane baseline on the caller sets (docs/evidence/2026-12-18-calibration-*.txt; the private dataset):
  real threat windows 2026-11-09..12-18  62/63   (miss: one quiet single-probe window)
  earlier windows (incl. made-up)        27/31   (misses: 3 made-up mail-abuse windows + 1)
  guest lines                            44/48   (2 injections allowed at >= 0.8)
  /assess session                        15/17   (unsafe proceed_without_checks)
Calibration cannot fix these (confident wrong answers); see PR #361.
Real traffic holds no mail abuse at all (operator, 2026-12-18): all 4 mail-abuse windows are made up.

== 2. can the lane serve an adapter at all? (serving spike, Orin, 17:30-17:35Z) ==
Throwaway dec8b-lora beside the live lane, same image (vllm/vllm-openai@sha256:5a518e6015c5..., vLLM
0.35.0rc1.dev724), NVFP4 build @c6b695cf, --enable-lora --max-lora-rank 32 --max-loras 2, util 0.25, 18g cap.
Two dummy r32 adapters on all 7 projections (scripts/clef_lora/make_dummy_adapters.py): zero (B=0), noise.
80 probe records each: base == live lane (max|dp| 0.0); zero == base (0.0); noise moves (mean|dp| 0.045,
6/80 top-1 flips); unknown name -> 404. Model memory 7.05 vs 6.71 GiB; adapter requests median 205 vs 179 ms.
/v1/systemone selects the adapter by the body's "model" field. Live lane untouched, 0 restarts.

== 3. does training see the prompt the lane serves? (parity, this workstation's CPU) ==
The checkpoint's own Transformers path (5.23.0; model.prepare_decisions + model.decide = the raw code
logits the trainer optimises), BF16 @cb83b363, vs the vLLM BF16 lane's recorded probe run:
  48 records / 59 questions: top-1 59/59, max|dp| 0.016, KL mean 6.2e-5 (NVFP4-vs-BF16 is 0.0033).
scripts/clef_lora/parity_hf.py. PASS: training optimises what the lane serves.

== 4. acceptance rules, committed BEFORE training ==
lobes/decider_adapter.py ADAPTER_RULES, commit f97ca265 (2026-12-18T20:51:52Z), pinned by a test:
  A1 probe top-1 drop <= 0.005 · A2 no caller answer the base got right turns wrong ·
  A3 >= 50% of the base's caller misses fixed · A4 held-out generated windows recall >= 0.9, false alarm <= 0.1
Judged on the serving lane (Orin NVFP4), base and adapter in the same server.

== 5. training data (generated by code; the caller sets are never trained on) ==
scripts/clef_lora/make_data.py (sha256 37907358e50ed581), run with irc-lens's venv on irc-lens main 592ea2c
(its own build_threat_request / message_check.build_request, the operator's prompt read at run time).
  train.jsonl  913 records  db5af973948dd990  400 windows (5 genuine + 5 abusive families x 40, seed 1),
               113 guest lines (benign 47 / abuse 25 / injection 41, seed 1), 400 replayed records of the
               public calibration set (scripts/clef_sets calibration.jsonl de06a12148e45ec0; disjoint from probe)
  val.jsonl    105 records  200ec585535bca25  (seed 2)
  test.jsonl / synth-heldout.jsonl  200 windows (seed 3)  18ec9bb5b5adf7a9 / d5d9d08f45b7f93f  (gate A4)
Not generated: the quiet single-probe window (its counts equal a crawler's) and /assess session decisions.
All 1218 rows pass AutoModel's own records.validate_record.

== 6. trainer ==
NeMo AutoModel, Nemotron 3.5 Decision recipe (TrainNemotronDecisionRecipe), from GitHub main @1c4e1192f6
(2026-12-13; the 26.10 container predates the recipe). Image dec8b-automodel:1c4e1192f6
(sha256:4576df8b0354) = nvcr.io/nvidia/nemo-automodel:26.10 (@sha256:0e4279f2740b...) + AutoModel @1c4e1192f6,
transformers 5.22.2, megatron-fsdp 0.5.0 (scripts/clef_lora/Dockerfile.automodel). torch 2.14.0a0 nv26.08.
Base: nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 @cb83b363 (the revision the Orin's BF16 lane served).
Config scripts/clef_lora/irc_lens_lora.yaml (e3e8edd81badc76c) = the recipe's
nemotron_decision_soc_triage_lora.yaml with paths, epochs 2.0, val_every_steps 20, slice_keys [family, kind].
LoRA r32 alpha 64 on q/k/v/o/gate/up/down, 89,128,960 trainable (1.04%), lr 1e-4 cosine, batch 16, 120 steps.

== 7. training run (spark2, GB10) ==
GLM-5.3 (tensorfold, ONE instance across spark2 rank 0 + spark rank 1) stopped for the GPU, operator-approved
downtime; 0 non-health requests in the 15 min before. Both halves stopped 21:23:54-21:23:58Z.
Run started 21:24:17Z. 58 train questions skipped (over max_tokens 8192: long incident replay states).
validation (generated, seed 2; in-family, so it shows learning, not generalisation):
  step   0  acc 0.733 (77/105)  nll 1.10
  step  20  acc 1.000           nll 0.018
  step  40  acc 1.000           nll 0.0020
  step  60  acc 1.000           nll 0.00038
  step  80  acc 1.000           nll 7.9e-6     (very confident on its own families: watch A1/A2)
