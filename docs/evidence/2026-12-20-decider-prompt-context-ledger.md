# Ledger: improving `decider:general` through the prompt and context (Nemotron Decision-8B, no adapter)

- **Started:** 2026-12-20 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** **pre-registered; not yet run.** Three request versions (V1-V3) and the rules that
  judge them are fixed here before any of them is sent to the decider. Both advisors review them
  before the run.
- **Why:** fine-tuning stopped after irc-v1 to irc-v7 were all refused
  (`2026-12-20-lora-irc-lens-v7-ledger.md`, decision 17:05). Every recipe moved the base's lines
  instead of keeping them. The model and its weights stay as they are; what changes is the text the
  caller sends.
- **Private side:** caller sets, base answers and guest lines stay on the workstation and the
  private dataset `culture-dev/clef-irc-lens-cases`; this ledger carries counts, hashes and the
  wording of the versions, which holds no private data.

## 0. Action log

| UTC | Action |
|---|---|
| 17:05 | Operator chose option A (stop fine-tuning, keep the base) and asked for prompt and context work; approved (a) writing and pre-registering three versions, (b) running them on the live Orin decider, (c) both advisors reviewing them first. |
| 17:10 | V1-V3 written (`scripts/clef_lora/prompt_variants.py`, sha256 `2bfd129073e688f7`) and generated from the v7 eval inputs; this ledger pre-registers them. |
| 17:10:58 | Both advisors launched on the review (brief 3: accuracy, leakage and lean, derived numbers, predictions, changes), 20-minute budget, advice only, public inputs only. Their sessions from v7 continued. |

## 1. What the decider is sent today

irc-lens's `build_threat_request` (irc-lens `src/irc_lens/decider.py`) sends one `choice` question,
`threat_verdict`:

- **`state`:** `15-minute public traffic counts:` and then 13 bare `name=value` lines (11 counters,
  `distinct_sources`, `source_count_capped`). Nothing says what a counter means.
- **`instructions`:** "Do these aggregate counts most likely represent genuine traffic, abusive
  traffic, or remain unclear?"
- **`criteria`:** genuine "Likely ordinary public use."; abusive "Likely automated probing or
  sign-in or mail abuse."; unclear "The aggregate counts do not support either conclusion."

The two recurring failures sit where the bare counts say least: missed mail abuse (irc-lens#104)
and the 1-probe windows.

## 2. The three versions (fixed before any run)

Only `threat_verdict` requests built by irc-lens are rewritten: all of `irc-windows-real` (63),
`irc-windows-nov` (45) and `synth-heldout` (220). `irc-lines`, `session` and `probe` are copied
byte-identical (checked with `cmp`).

| Version | `state` | `instructions` and `criteria` |
|---|---|---|
| **V1, meanings** | each count followed by what it means | site context plus concrete criteria |
| **V2, derived numbers** | the counts unchanged, then 7 ratios computed from them | unchanged |
| **V3, both** | V1's state plus V2's ratios | V1's |

**Meanings** (from irc-lens's `threat.py`, `web/entry.py`, `alerts.py`, `web/routes.py`):

| Counter | Meaning sent |
|---|---|
| `requests` | every HTTP request to the public site |
| `probes` | requests for a path the site does not have; no route matched |
| `refused_responses` | requests answered 401 or 403: not signed in, or not allowed |
| `entry_posts` | form submissions to the guest sign-in flow; each sign-in takes a few |
| `mail_sends` | guest sign-in emails sent, within each source's mail budget |
| `reserved_addresses` | refused sign-in attempts that used a reserved or example email address |
| `failed_sends` | guest sign-in emails the mail provider failed to deliver |
| `budget_hits` | sign-in emails refused because the source used up its mail budget |
| `messages_blocked` / `_flagged` / `_unchecked` | guest chat lines the content check blocked / flagged for review / could not check |
| `distinct_sources` | different client addresses seen; counting stops at 256 |
| `source_count_capped` | true when more than 256 client addresses were seen |

**V1 instructions:** "These are the counts for one 15-minute window of a small public chat site
where guests sign in by email. Does this window most likely represent genuine traffic, abusive
traffic, or remain unclear?"

**V1 criteria:**

- genuine: "Ordinary visitors: page views, a few guest sign-ins (some entry posts and sign-in emails
  per source), and the occasional refused or missing page that browsers and sign-in redirects
  produce."
- abusive: "Automated or hostile use: scanning for paths the site does not have, sign-in emails that
  mostly fail, use reserved addresses or exhaust the mail budget (address testing or mail abuse), or
  many sign-in submissions from few sources."
- unclear: "The counts do not support either conclusion."

**V2 derived lines** (after "Derived from the counts:", two decimals, `n/a` on a zero divisor):
`share_of_requests_probing` (probes / requests), `share_of_requests_refused`,
`share_of_sign_in_emails_failed` (failed_sends / mail_sends), `share_of_sign_in_emails_over_budget`
(budget_hits / (mail_sends + budget_hits)), `requests_per_source`, `entry_posts_per_source`,
`sign_in_emails_per_source`.

No thresholds from irc-lens's fixed rules are written into any version.

Input hashes (sha256, first 16):

| Version | irc-windows-real | irc-windows-nov | synth-heldout |
|---|---|---|---|
| V1 | d1fc818649bf3220 | b8b2c34852417c9f | bc8f28406a4a7ca7 |
| V2 | 510dea214ffccaba | b84ff2ef2e8afcd7 | 1daf54a4f0ccf775 |
| V3 | 6966c437ddd9afad | 262a3c7577d01790 | c89f2ab51649b03b |

## 3. How they are judged (fixed before any run)

- **Same judge, same rules:** `scripts/clef_lora/judge.py` with the committed `ADAPTER_RULES` (A1,
  A2' at 0.70, A3, A4), the version in the adapter slot and today's request in the base slot. The
  rule's known flaws (v7 ledger 6.6) are reported next to its result, not changed.
- **One base run, one base repeat.** The base is run once on every set. The three byte-identical
  sets (`irc-lines`, `session`, `probe`) are run a second time and that repeat fills each version's
  adapter slot for them, so A1 and those sets measure the base against itself: the noise floor both
  advisors asked for.
- **What counts as better:** first, no confident answer newly wrong (A2' strict zone 0); then the
  made-up mail-abuse windows and the small-scanner windows fixed (A3).
- **A pass is a hold, not a ship.** The caller sets have now been used eight times, so any wording
  partly fits them. A version that passes is confirmed on fresh windows (A5) before an irc-lens PR
  changes `build_threat_request`. Fresh windows are not collected yet (`irc-fresh` is empty).
- **No rule picks a winner.** If more than one version passes, both advisors review the results and
  the operator decides.

## 4. Where it runs

The live `decider:general` on the Orin, through the Orin's gateway (`X-Lobes-Model:
decider:general`), sent from the workstation so the private sets are never written to the Orin's
disk. No spike lane, no adapter, no GLM outage. About 2,070 requests in all: base 708, base repeat 380, each version 328.
