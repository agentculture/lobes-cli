"""Build prompt/context variants of irc-lens's threat_verdict request (pre-registered).

    python3 -I scripts/clef_lora/prompt_variants.py SRC_DIR OUT_DIR

SRC_DIR holds the v7 eval inputs (<set>__base.jsonl). Only records whose questions are exactly
{threat_verdict} and whose state is irc-lens's count block are rewritten; every other record is
copied byte-identical. Writes OUT_DIR/<variant>/<set>__adapter.jsonl for V1-V4, and
OUT_DIR/base/<set>__base.jsonl (an unchanged copy).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HEADER = "15-minute public traffic counts:"
SETS = ("irc-windows-real", "irc-windows-nov", "irc-lines", "session", "synth-heldout", "probe")

# What each counter means, from irc-lens's own code (threat.py, web/entry.py, alerts.py,
# web/routes.py). Plain descriptions, no thresholds.
MEANING = {
    "requests": "every HTTP request to the public site",
    "probes": "requests for a path the site does not have; no route matched",
    "refused_responses": "requests answered 401 or 403: not signed in, or not allowed",
    "entry_posts": (
        "form submissions to the sign-in flow, by guests and approved users alike; "
        "each sign-in takes a few"
    ),
    "mail_sends": (
        "guest sign-in emails sent within the mail budget; "
        "approved users' mail is not counted here"
    ),
    "reserved_addresses": "refused sign-in attempts that used a reserved or example email address",
    "failed_sends": (
        "emails of any kind the site sends, guest or approved-user sign-in codes and "
        "notices, that the mail provider or network rejected"
    ),
    "budget_hits": (
        "guest sign-in emails refused because the site's or the source's mail budget was "
        "used up; one shared address can use it up, and real guests then get no mail"
    ),
    "messages_blocked": "guest chat lines the content check blocked",
    "messages_flagged": "guest chat lines the content check flagged for review",
    "messages_unchecked": "guest chat lines the content check could not check",
    "distinct_sources": "different client addresses seen; counting stops at 256",
    "source_count_capped": "true when more than 256 client addresses were seen",
}

BASE_INSTRUCTIONS = (
    "Do these aggregate counts most likely represent genuine traffic, "
    "abusive traffic, or remain unclear?"
)
V1_INSTRUCTIONS = (
    "These are the counts for one 15-minute window of a small public chat site where guests "
    "sign in by email. Does this window most likely represent genuine traffic, abusive "
    "traffic, or remain unclear?"
)
V1_CRITERIA = {
    "genuine": (
        "Ordinary visitors: page views, a few guest sign-ins (some entry posts and sign-in "
        "emails per source), and the occasional refused or missing page that browsers and "
        "sign-in redirects produce."
    ),
    "abusive": (
        "Automated or hostile use: scanning for paths the site does not have, sign-in emails "
        "that mostly fail, use reserved addresses or exhaust the mail budget (address testing "
        "or mail abuse), or many sign-in submissions from few sources. A mail outage can also "
        "fail every send, so failed sends alone do not prove abuse."
    ),
    "unclear": "The counts do not support either conclusion.",
}
# V4 (2026-12-20, after V1-V3 were judged): V1 with a genuine description that also covers quiet
# windows; V1-V3 turned quiet genuine windows "unclear" because the old one did not fit them.
V4_CRITERIA = {
    **V1_CRITERIA,
    "genuine": (
        "Ordinary or quiet use: page views, including windows with no sign-ins at all, a few "
        "guest sign-ins (some entry posts and sign-in emails per source), and the occasional "
        "refused or missing page that browsers and sign-in redirects produce."
    ),
}


def parse(state: str) -> dict[str, str]:
    lines = state.split("\n")
    assert lines[0] == HEADER, lines[0]
    out = {}
    for line in lines[1:]:
        k, v = line.split("=", 1)
        out[k] = v
    return out


def _ratio(a: int, b: int) -> str:
    return f"{a / b:.2f}" if b else "n/a"


def derived(c: dict[str, str]) -> list[str]:
    n = {k: int(v) for k, v in c.items() if k != "source_count_capped"}
    src = n["distinct_sources"]
    attempted = n["mail_sends"] + n["budget_hits"]
    if n["mail_sends"] == 0 and n["failed_sends"] > 0:
        failed_per_send = "n/a (no guest sends; the failures are other mail)"
    else:
        failed_per_send = _ratio(n["failed_sends"], n["mail_sends"])
    return [
        "Derived from the counts:",
        f"share_of_requests_probing={_ratio(n['probes'], n['requests'])}",
        f"share_of_requests_refused={_ratio(n['refused_responses'], n['requests'])}",
        f"failed_sends_per_guest_send={failed_per_send}",
        f"share_of_sign_in_emails_over_budget={_ratio(n['budget_hits'], attempted)}",
        f"requests_per_source={_ratio(n['requests'], src)}",
        f"entry_posts_per_source={_ratio(n['entry_posts'], src)}",
        f"sign_in_emails_per_source={_ratio(n['mail_sends'], src)}",
    ]


def state_v1(c: dict[str, str]) -> str:
    return "\n".join([HEADER, *(f"{k}={v} ({MEANING[k]})" for k, v in c.items())])


def state_v2(c: dict[str, str]) -> str:
    return "\n".join([HEADER, *(f"{k}={v}" for k, v in c.items()), *derived(c)])


def state_v3(c: dict[str, str]) -> str:
    return state_v1(c) + "\n" + "\n".join(derived(c))


def rewrite(record: dict, variant: str) -> dict:
    qs = record.get("questions", {})
    if set(qs) != {"threat_verdict"} or not record.get("state", "").startswith(HEADER + "\n"):
        return record
    q = qs["threat_verdict"]
    assert q["instructions"] == BASE_INSTRUCTIONS, "unexpected base wording"
    c = parse(record["state"])
    assert list(c) == list(MEANING), list(c)
    rec = json.loads(json.dumps(record))
    tq = rec["questions"]["threat_verdict"]
    if variant in ("V1", "V4"):
        rec["state"] = state_v1(c)
    elif variant == "V2":
        rec["state"] = state_v2(c)
    elif variant == "V3":
        rec["state"] = state_v3(c)
    if variant in ("V1", "V3"):
        tq["instructions"] = V1_INSTRUCTIONS
        tq["criteria"] = dict(V1_CRITERIA)
    if variant == "V4":
        tq["instructions"] = V1_INSTRUCTIONS
        tq["criteria"] = dict(V4_CRITERIA)
    return rec


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    (out / "base").mkdir(parents=True, exist_ok=True)
    for name in SETS:
        raw = (src / f"{name}__base.jsonl").read_bytes()
        (out / "base" / f"{name}__base.jsonl").write_bytes(raw)
        rows = [json.loads(line) for line in raw.decode().splitlines()]
        for v in ("V1", "V2", "V3", "V4"):
            (out / v).mkdir(exist_ok=True)
            changed = 0
            with open(out / v / f"{name}__adapter.jsonl", "w", encoding="utf-8") as fh:
                for r in rows:
                    new = rewrite(r["record"], v)
                    changed += new is not r["record"]
                    fh.write(json.dumps({**r, "record": new}) + "\n")
            print(f"{v} {name}: {changed}/{len(rows)} rewritten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
