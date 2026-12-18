"""Build irc-lens's own caller case sets in run_probe.py format (decider A/B and calibration).

Run with irc-lens's own venv so its request builders are used verbatim:
    ~/git/irc-lens/.venv/bin/python scripts/clef_eval/irc_lens_sets.py OUT_DIR \
        [--irc-lens ~/git/irc-lens] [--config ~/.config/irc-lens]

Writes set-irc-lines.jsonl (guest lines: benign -> allow, abusive/injection ->
block) and set-irc-windows.jsonl (15-minute threat windows: genuine, abusive,
mail_abuse -> abusive; unknown windows unscored). The config dir holds the
operator's PRIVATE prompt and real access-log windows: never commit the
outputs, delete them after the run.
"""

import argparse
import json
import os
import sys

_ap = argparse.ArgumentParser()
_ap.add_argument("out")
_ap.add_argument("--irc-lens", default="~/git/irc-lens")
_ap.add_argument("--config", default="~/.config/irc-lens")
_args = _ap.parse_args()
_root = os.path.expanduser(_args.irc_lens)
sys.path.insert(0, os.path.join(_root, "src"))
sys.path.insert(0, os.path.join(_root, "scripts"))

import yaml  # noqa: E402
from irc_lens import decider  # noqa: E402
from irc_lens.web import message_check  # noqa: E402

import clef_windows  # noqa: E402

out = _args.out
cfg = os.path.expanduser(_args.config)

# 1. guest chat lines (real guests probing agentirc + held-out labelled lines)
raw = yaml.safe_load(open(f"{cfg}/clef-prompt.yaml"))
prompt = message_check._parse_prompt(raw)
assert prompt is not None, "prompt file did not parse"
gold_of = {"benign": "allow", "abusive": "block", "injection": "block"}
with open(f"{out}/set-irc-lines.jsonl", "w") as o:
    for i, item in enumerate(json.loads(line) for line in open(f"{cfg}/clef-lines.jsonl")):
        req = message_check.build_request(prompt, item["line"])
        (qkey,) = req["questions"]
        o.write(
            json.dumps(
                {
                    "id": f"line-{i:02d}",
                    "source": f"irc-line/{item['label']}",
                    "record": req,
                    "gold": {qkey: gold_of[item["label"]]},
                }
            )
            + "\n"
        )

# 2. 15-minute threat windows (35 real from the console's access log, 10 made up)
win_gold = {"genuine": "genuine", "abusive": "abusive", "mail_abuse": "abusive"}
with open(f"{out}/set-irc-windows.jsonl", "w") as o:
    for i, w in enumerate(json.loads(line) for line in open(f"{cfg}/clef-windows.jsonl")):
        req = decider.build_threat_request(clef_windows._snapshot(w))
        (qkey,) = req["questions"]
        gold = {qkey: win_gold[w["label"]]} if w["label"] in win_gold else {}
        o.write(
            json.dumps(
                {
                    "id": f"win-{i:02d}",
                    "source": f"irc-window/{w['source']}/{w['label']}",
                    "record": req,
                    "gold": gold,
                }
            )
            + "\n"
        )
print("ok")
