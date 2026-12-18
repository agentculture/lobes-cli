# Measuring and calibrating a decider

This is the repeatable procedure behind the Orin decider's Nemotron Decision-8B
work (2026-12-17/18). It covers three jobs:

1. comparing two checkpoints on one box,
2. accepting a lane with the callers' own cases, and
3. calibrating its probabilities with decisions made by code.

The scripts are in `scripts/clef_eval/` and `scripts/clef_sets/`, and the
decision logic is in `lobes/decider_calibration.py`.

## The labelled sets

`scripts/clef_sets` builds two disjoint sets from pinned public datasets plus
records the mesh wrote:

- **probe**: 320 records / 418 questions. Accuracy and agreement are measured
  on it.
- **calibration**: 530 records / 678 questions. It is used only to fit
  temperatures (and for quantization), never to judge.

```bash
uv run --no-project --with huggingface_hub --with pyarrow \
  python scripts/clef_sets/build_sets.py materialize OUT_DIR   # probe.jsonl, calibration.jsonl
```

The callers' cases come from irc-lens's own request builders. Run the builder
with irc-lens's venv. Its config dir holds the operator's private prompt and
real access-log windows, so never commit the outputs, and delete them after
the run:

```bash
~/git/irc-lens/.venv/bin/python scripts/clef_eval/irc_lens_sets.py OUT_DIR
# set-irc-lines.jsonl (48 labelled guest lines), set-irc-windows.jsonl (45 windows, 31 labelled)
```

The `/assess` session set (12 requests, judged before either model answered) is
in `docs/evidence/2026-12-17-live-nemotron-decision-8b-orin.txt`.

## Running a set against a lane

`run_probe.py` is stdlib only. On a Jetson, run it on the box itself so it
needs no tunnel. Through the gateway:

```bash
export GATEWAY_API_KEY=...   # read it from the gateway container's env; never print it
python3 run_probe.py --url http://127.0.0.1:8000/v1/systemone --probe probe.jsonl \
  --out run.jsonl --label NAME --header "X-Lobes-Model: decider:general" \
  --bearer-env GATEWAY_API_KEY --warmup 1
```

To call a lane directly, skipping the gateway (as in an A/B of two containers
on the compose network), run the client in a throwaway container:

```bash
docker run --rm --network lobes_default -v $PWD:/w --entrypoint python3 <lane image> \
  /w/run_probe.py --url http://decider-general:8000/v1/systemone --probe /w/probe.jsonl --out /w/run.jsonl
```

Timings on the Orin's NVFP4 lane: the probe set takes about 11 minutes, the
calibration set about 18. Before stopping or swapping a lane, check for live
traffic: `docker logs --since 10m <lane> | grep -c "POST /v1/systemone"`.

## 1. A/B of two checkpoints

Run both on the same image and knobs, one after the other, and compare:

```bash
python3 scripts/clef_eval/compare.py --reference a.jsonl b.jsonl     # top-1, agreement, KL, promotable (>= 0.97)
python3 scripts/clef_eval/ab_report.py a.jsonl b.jsonl               # Brier, ECE, paired latency by input length
```

Record: `docs/evidence/2026-12-18-ab-nemotron-decision-8b-nvfp4-orin.txt`.

## 2. Acceptance with the callers' cases

Run the probe set and the irc-lens and session sets through the gateway, then
compare each case set with the previous lane's run:

```bash
python3 scripts/clef_eval/score_cases.py old-irc-windows.jsonl new-irc-windows.jsonl
```

Record: `docs/evidence/2026-12-18-accept-orin-decider-nemotron-nvfp4.txt`.

## 3. Calibration, decided by code

```bash
uv run python scripts/clef_eval/calibrate.py \
  --fit calibration-run.jsonl --eval probe-run.jsonl \
  --case irc-windows=irc-windows-run.jsonl --case irc-lines=irc-lines-run.jsonl \
  --case session=session-run.jsonl --out report.json
```

The verdicts come from `RULES` in `lobes/decider_calibration.py`:

- **R1** decides whether to adopt one global temperature.
- **R2** decides which domains get their own temperature.
- **R3** decides whether to adopt an abstention threshold.
- **R4** checks whether that closes the callers' wrong answers.
- **The live gate** decides whether anything reaches a live lane. G1: the
  single temperature a live request would get must pass R1's test on every
  caller set. G2: the threshold may withhold at most 10% of any caller set's
  correct answers. With no caller cases, nothing goes live.

Change a rule only in a commit of its own, made before the run it will judge,
with the reason in the message. A test pins the values, so a change is always
visible. The script only prints the verdicts.

Result on 2026-12-18, for the NVFP4 lane:

- **On the probe set:** the rules adopt t=1.80, own temperatures for
  arc_challenge, incident and snli, and an abstention threshold at 0.776. ECE
  falls 0.070 → 0.024.
- **Where the overconfidence is:** in the language-understanding benchmarks.
  The ops domains that callers send are near-calibrated (incident t=1.14), and
  the global temperature makes them worse.
- **On the callers' cases:** the threshold withholds 20 of 27 correct threat
  windows to catch 1 of 4 mail-abuse windows.
- **Live gate:** the temperature raises every caller set's ECE (G1 fails on
  all three) and the threshold fails G2 on two of them, so nothing goes live.
  The gate was added after this run's results, so the next run is the first
  it judges without hindsight.
- **Outcome:** the callers' gaps need training (step 3).

Record: `docs/evidence/2026-12-18-calibration-nemotron-decision-8b-nvfp4.txt`,
with the full report beside it.
