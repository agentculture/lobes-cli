#!/bin/bash
# Run every set on base and adapter against the spike lane; one line per finished run in progress.txt.
set -u
IMG=$(docker inspect model-gear-decider-general --format '{{.Image}}')
cd ~/dec8b-eval
for set in irc-windows-real irc-windows-nov irc-lines session synth-heldout probe; do
  for arm in base adapter; do
    docker run --rm --network lobes_default -v ~/dec8b-eval:/w --entrypoint python3 "$IMG" /w/run_probe.py \
      --url http://dec8b-lora:8000/v1/systemone --probe /w/${set}__${arm}.jsonl --out /w/run-${set}__${arm}.jsonl \
      --label ${set}-${arm} --warmup 1 > ~/dec8b-eval/log-${set}__${arm}.txt 2>&1 || echo "FAIL ${set} ${arm}" >> progress.txt
    echo "$(date -u +%H:%M:%SZ) done ${set} ${arm} $(wc -l < run-${set}__${arm}.jsonl 2>/dev/null)" >> progress.txt
  done
done
echo ALLDONE >> progress.txt
