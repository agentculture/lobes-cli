# Ledger: decider LoRA adapter `irc-v2` (Nemotron Decision-8B, step 3)

- **Started:** 2026-12-19 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** `irc-v2` REFUSED by the pre-registered gate (A2). IN PROGRESS. Each action is appended as soon as it is done. Nothing here is applied to a
  live lane.
- **Previous:** `irc-v1`, refused by the gate on A2
  ([`2026-12-18-lora-irc-lens-v1-ledger.md`](2026-12-18-lora-irc-lens-v1-ledger.md)). The base
  checkpoint, trainer image, recipe, serving lane and private side are the same as v1's and are not
  repeated here.
- **Private side:** `culture-dev/clef-irc-lens-cases` (Hugging Face, private). This ledger carries
  counts, versions and hashes only.

## 0. Action log

UTC. `~` marks a time rebuilt afterwards; the rest were written as they happened.

| Time | Action |
|---|---|
| ~05:5x | Operator approved v2 as proposed: narrower genuine families plus a small-scanner family, 1 epoch with label smoothing, a fresh test the design has not seen, and another GLM outage on spark2 (and spark) once the data is ready. |
| ~05:5x | Fresh real windows looked for: the console journal after the last window used (2026-12-18T02:15Z) holds only the 5-minute healthcheck (24-32 lines an hour), so **0 fresh windows** of 10+ requests exist. The fresh test becomes a second gate stage (A5) that waits for traffic (section 2). |
| ~05:5x | AutoModel @1c4e1192f6 checked: `DecisionLossConfig.label_smoothing` exists (v1 ran 0.0); per-record `soft_labels` are also supported, not used. |
| ~06:00 | Gate A5 written (`lobes/decider_adapter.py`, `FRESH_RULES`; 14 tests pass); `judge.py` loads the fresh set when present. |
| 06:02:59 | v2 data generated (section 3). |
| 06:04:40 | Pre-registration committed and pushed (0ada89d3): gate A5, v2 generator, v2 config, this ledger. No v2 training had run. |
| 06:05:10 | `output_dir` set to `irc-lens-v2` (path only; config re-hashed in section 3). All 1284 rows validated with AutoModel's `records.validate_record` (0 invalid); data and config copied to spark2 `~/dec8b-lora/work-v2` (private, mode 700); hashes match. |
| 06:05:20 | GLM traffic check: 0 requests in the prior 60 min on spark2 and spark; an opencode process open but idle. |
| 06:05:27-30 | GLM stopped: spark2 rank 0, then spark rank 1 (`docker stop`). spark2 102 GiB free. |
| 06:05:31 | Training started: container `dec8b-train-v2`, same image and checkpoint as v1. |
| 06:06:02 | 62 optimizer steps planned (1 epoch, batch 16; v1 ran 120). |
| 06:19:44 | Training finished, exit 0, 14 min. `LOWEST_VAL` = step 20 (110/111, NLL 0.077). Recipe test on the 220 held-out generated windows (BF16): accuracy 0.968, NLL 0.162, ECE 0.051 (section 4). |
| 06:20:01-02 | GLM started again: `docker start` on spark (rank 1) and spark2 (rank 0) together. |
| 06:20 | Step-20 adapter converted for vLLM (keys `encoder.layers` renamed to `model.layers`, 476 tensors byte-identical, 7 target modules, r 32, alpha 64); copied to the workstation and the Orin (`~/dec8b-lora/adapters/irc-v2`); hashes match (section 5). |
| 06:20:45 | Orin: spike lane `dec8b-lora` relaunched with `--lora-modules irc-v2=/adapters/irc-v2` beside the live decider (0 live requests in the prior 10 min, 22.5 GB available), memory guard on. Eval sets (v1's caller and probe sets with the adapter renamed, the v2 held-out windows) copied to `~/dec8b-eval` (private, deleted after). |
| 06:21:51 | GLM healthy again (spark2 `/health` 200); a real chat request answered at 06:21:59. **GLM downtime 06:05:27-06:21:51, about 16.5 min.** |
| 06:24:50 | Orin: vLLM loaded `irc-v2` on the NVFP4 build. |
| 06:25:03 | Eval started: `scripts/clef_lora/run_eval.sh`, 6 sets x (base `clef`, adapter `irc-v2`) in the same server, sequential. |
| 06:27 | Preview (not the verdict; the other sets still running): A2 fails again, in the opposite direction. Real windows 62 -> 54/63: the quiet single-probe window is fixed (0.12 -> 0.92), but 9 genuine windows the base got right turn abusive: 6 with 1-2 probes refused 1:1 in 10-14 requests (crawler-shaped), 2 stale tabs (23/17, 24/18), 1 with one probe and 8 refusals. Earlier windows 27 -> 29/31: all 4 made-up mail-abuse windows fixed, 2 genuine windows with 5 entry posts turn abusive. Every small real scanner stays right. Likely cause to check: every real window has `distinct_sources=0` (the access log has no visitor address), every generated window 1 or more. |
| 06:54:13 | All sets done, base and adapter. |
| 06:54:40 | Gate run (`scripts/clef_lora/judge.py`, rules at 0ada89d3): **REFUSE, A2** (section 6). `judge.py` printed A5 as `FAIL` although the gate holds it pending (no fresh windows); the print is fixed, the verdict is unaffected. |
| 06:55 | Diagnostic (not part of the gate): the 63 real windows sent again with `distinct_sources=1`. The adapter still turns 7 of the same small genuine windows abusive; only the 2 stale tabs recover. The source count is not the main cause (section 6). |
| 06:55:42 | Cleanup: spike lane stopped (live decider restarts 0; lowest available memory during the eval 6.8 GB); private eval sets and runs deleted from the Orin; the generated training data (v1 and v2, which embed the operator's prompt) deleted from spark2. Kept on the workstation only. |

## 1. What v2 changes, and why

`irc-v1` turned 8 real small scanners (10-21 requests, 3-6 probes) from abusive to genuine at 1.0.
Its generator's crawler (1-3 probes, up to 16 requests) and stale-tab (refusals with up to 3 extra
requests) genuine families overlapped them, and 2 epochs with no smoothing saturated the adapter.

| | v1 | v2 |
|---|---|---|
| crawler (genuine) | 1-3 probes, p+2..16 requests | 1-2 probes, 10-60 requests |
| stale tab (genuine) | refused 6-20, requests refused+0..3 | refused 8-20, requests refused+6..7 (the healthcheck), no probes |
| small scanner (abusive) | none | 3-12 probes, requests probes+6..10, refused = probes (+0..1) |
| not generated | single unrouted fetch | also: one probe beside many refusals (a stale tab or a scan) |
| epochs | 2.0 | 1.0 |
| label smoothing | 0.0 | 0.1 |
| validation every | 20 steps | 10 steps |

The boundary (genuine up to 2 probes, abusive from 3 that make up most non-healthcheck requests)
was read off the real windows after v1 failed on them. That is why the caller sets alone are weaker
evidence for v2, and why A5 exists.

## 2. Acceptance rules for v2, committed before training

A1-A4 are unchanged (v1 ledger section 4). Added before any v2 training:

- **A5 fresh real windows** (`FRESH_SET = "irc-windows-fresh"`, `FRESH_RULES`): real threat windows
  from the console's access log after 2026-12-18T02:15Z, labelled by the same operator rule (the live
  decider's abusive verdicts are abusive; its genuine windows are benign once checked by route,
  status and client) before the adapter's answers on them are read. Needs at least 10 windows, 3 of
  them abusive, and 0 answers the base got right turned wrong.
- Verdicts: A1-A4 failing refuses. A1-A4 passing with too few fresh windows is **hold**, never
  accept. Accept needs A1-A5.

## 3. Training data

Generated by `scripts/clef_lora/make_data.py` (v2) with irc-lens main 592ea2c and the operator's
prompt (private). sha256, first 16 hex:

| File | Rows | sha256 |
|---|---|---|
| `make_data.py` | | 8520d70db8c24c1b |
| `irc_lens_lora.yaml` (output_dir irc-lens-v2) | | 47d8ae55dcd50314 |
| `train.jsonl` | 953 (440 windows, 400 calibration replay, 113 guest lines) | bb810dbeefb906f2 |
| `val.jsonl` | 111 | 39b5021089ceb297 |
| `test.jsonl` (the held-out windows as recipe rows) | 220 | 891aa6929e2a769e |
| `synth-heldout.jsonl` (gate A4) | 220 | cdae70405c1d02a5 |
| calibration source (`scripts/clef_sets`) | | de06a12148e45ec0 |

## 4. Training run (spark2, GB10)

| Step | Validation correct (of 111) | NLL | Note |
|---|---|---|---|
| 0 | 78 (0.703) | 1.106 | base |
| 10 | 108 | 0.108 | |
| 20 | 110 (0.991) | 0.077 | **selected** (`LOWEST_VAL`) |
| 30 | 109 | 0.163 | |
| 40 | 109 | 0.082 | |
| 50 | 108 | 0.114 | |
| 60 | 108 | 0.113 | |
| 62 | 109 | 0.094 | last step |

Unlike v1 (validation NLL down to 8e-6), validation NLL stays near 0.08-0.16: the smoothing keeps the
answers off 1.0.

Recipe test, held-out generated windows (seed 3, 20 per family): every abusive family 1.00
(`a_small_scanner` included); genuine `g_pages` 1.00, `g_stale_tab` 1.00, `g_signin` 0.95, `g_busy`
0.90, `g_crawler` 0.80. The misses lean abusive (false alarms), the opposite of v1's failure.

## 5. Adapter artefact

| File | sha256 | Note |
|---|---|---|
| AutoModel stage `step_00000020/model/adapter_model.safetensors` | `0ee6edb4bf2863a3` | as trained |
| `irc-v2/adapter_model.safetensors` | `a4b9f7ddc8b20a62` | keys renamed for vLLM; 476 tensors |
| `irc-v2/adapter_config.json` | `3b0b89d0bc98a79f` | PEFT LORA, r 32, alpha 64, 7 target modules (same as v1) |

## 6. Acceptance verdict for `irc-v2` (Orin NVFP4 lane, base and adapter in one server)

| Set | Base right | Adapter right | Fixed | Newly wrong |
|---|---|---|---|---|
| probe | 377/418 | 382/418 | 18 | 13 |
| real windows 2026-11-09..12-18 | 62/63 | 54/63 | 1 | 9 |
| earlier windows (incl. made-up) | 27/31 | 29/31 | 4 | 2 |
| guest lines | 44/48 | 46/48 | 3 | 1 |
| `/assess` session | 14/17 | 15/17 | 1 | 0 |
| held-out generated windows (v2 families) | 144/220 | 213/220 | 76 | 7 |

| Rule | Value | Result |
|---|---|---|
| A1 probe top-1 drop <= 0.005 | -0.012 (a gain of 1.2 points) | pass |
| A2 caller answers newly wrong <= 0 | 12 | **FAIL** |
| A3 caller misses fixed >= 50% | 9/12 (75%) | pass |
| A4 held-out recall >= 0.9, false alarms <= 0.1 | 1.00 / 0.07 | pass |
| A5 fresh real windows | 0 windows | pending (not reached) |

**Verdict: refuse.** Judge report sha256 `eb76201b11de1a04` (private, workstation).

What broke (counts only):

- v1's failure is fixed: every small real scanner stays abusive, and the quiet single-probe window
  turns right (0.12 -> 0.92).
- v2 fails the other way. Real genuine windows turned abusive: 6 with 1-2 probes refused one for one
  in 10-14 requests, 2 stale tabs (23/17 and 24/18 requests/refused, no probes), 1 with one probe and
  8 refusals. Earlier windows: 2 genuine windows with 5 entry posts. One guest line.
- The base answers the 1-2 probe genuine windows right, but at only about 0.42 (three options). An
  adapter that moves the line between 2 and 3 probes in a small window turns one side or the other:
  v1 moved it toward genuine, v2 toward abusive. The held-out crawler family (0.80) already showed
  the line was not learned cleanly.
- `distinct_sources`: every real window carries 0, every generated one 1 or more. Rerun with 1, the
  adapter still turns 7 of the same windows; not the main cause, but a gap between the generator and
  the access-log windows.
- The base itself moved between runs: session 15/17 on 2026-12-18, 14/17 here (`sess-01`, a coin
  flip near 0.5). A zero-tolerance A2 counts such flips too.

Gains both versions agree on: every made-up mail-abuse window, guest lines, the generated families,
and the probe set (+1.9 and +1.2 points).
