# Ledger: improving `decider:general` through the prompt and context (Nemotron Decision-8B, no adapter)

- **Started:** 2026-12-20 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** **V4 is refused on A4 only** (synthetic abusive recall 0.856 against 0.9) and passes
  A1-A3 under the rule-firing scope and A3-b (section 8, a re-read). The operator chose A4-b: keep
  0.9, record V4 as refused on A4 but an improvement, and decide on V4 directly. Nothing is
  deployed.
- **Before that:** V1 and V4 were REFUSED under the rule-firing scope on A3 and A4 (section 7: A2'
  passes with 0 newly wrong, A3 3/10 and A4 0.85-0.86 fail). Earlier: **all three versions REFUSED** by the
  committed gate (section 5). V1 and V3 catch 3-4
  of the made-up mail-abuse windows the base misses, but turn 35 quiet genuine real windows into
  "unclear"; V2 loses one confident genuine window (0.83 to unclear 0.51). The base answers
  byte-identical requests almost identically: 1,035 of 1,036 repeated rows matched, and the one
  that moved shifted by at most 3.4e-05 with the same top answer (section 9). Today's request stays; the operator decides
  what follows.
- **Why:** fine-tuning stopped after irc-v1 to irc-v7 were all refused
  (`2026-12-20-lora-irc-lens-v7-ledger.md`, decision 17:05). Every recipe moved the base's lines
  instead of keeping them. The model and its weights stay as they are; what changes is the text the
  caller sends.
- **Private side:** caller sets, base answers and guest lines stay on the workstation and the
  private dataset `culture-dev/clef-irc-lens-cases`; this ledger carries counts, hashes and the
  wording of the versions, which holds no private data.

## 0. Action log

Times are UTC; where a row and a commit disagree, the commit time (`git log`) is the record. Rows for 18:14, 18:54, 18:59 and 20:11 were corrected from commit times on 2026-12-20.

| UTC | Action |
|---|---|
| 17:05 | Operator chose option A (stop fine-tuning, keep the base) and asked for prompt and context work; approved (a) writing and pre-registering three versions, (b) running them on the live Orin decider, (c) both advisors reviewing them first. |
| 17:10 | V1-V3 written (`scripts/clef_lora/prompt_variants.py`, sha256 `2bfd129073e688f7`) and generated from the v7 eval inputs; this ledger pre-registers them. |
| 17:10:58 | Both advisors launched on the review (brief 3: accuracy, leakage and lean, derived numbers, predictions, changes), 20-minute budget, advice only, public inputs only. Their sessions from v7 continued. |
| 17:16 | The worker's review delivered (`worker-ask/prompt-review/review.md`): one counter meaning wrong (`failed_sends`), V1's abusive description reads failed sends only as abuse, the failed-mail ratio mismatched; five edits proposed. |
| 18:05 | The `failed_sends` scope checked in irc-lens `mail.py`: `send_with_alert` feeds the counter on any provider or network rejection, for guest codes, approved users' sign-in codes, notices, set-password and deletion mail. GLM's P1 sub-report agrees. |
| 18:14 | Operator: continue without GLM (its run left alone, not used); the worker is the default advisor. Section 2.1 amendment applied before any run; generator sha256 `5599f574eae1ea26`. |
| 18:14:16 | Run started on the live `decider:general` (workstation to the Orin's gateway); decider restarts 0, up since 2026-12-18 12:30. |
| 18:17 | GLM's review run stopped at the operator's request (`opencode` process ended with SIGTERM after 1 h 08 min); its partial sub-reports are kept in the scratchpad, unused. |
| 18:45:11 | Run done: 2,072 rows, 0 errors; decider restarts 0 before and after. Judged with `scripts/clef_lora/judge.py`: V1, V2, V3 all refused (section 5). Private run files stay on the workstation. |
| 18:54 | Post-hoc re-read (5.1), not a verdict: irc-lens asks the decider only after a fixed rule fires and uses the answer as advisory text on the alert; results split by whether a window would fire a rule. |
| 18:59 | Operator approved (1) committing a gate change that scores only rule-firing windows and (2) a re-run. Committed here before any request: `scope_to_rule_firing` + `judge.py --scope-requests`, V4 added (section 6). Full suite: 1 failure, `test_gateway_pool_saturation.py::test_the_engine_plumbing_is_gone_from_the_server_module`, which fails identically without this change. |
| 18:59:33-19:05:40 | Re-run: base, V1, V4 on the window sets, 984 rows, 0 errors, decider restarts 0. The base and V1 reproduced section 5's probabilities on all 656 rows they repeated (V4 had no earlier run). Judged with `--scope-requests`: V1 and V4 refused (section 7). |
| 20:11 | Operator approved A3-b (A3 counts only the caller sets a change touches) and chose A4-b (keep A4 at 0.9; V4 recorded as refused on A4 but an improvement; the operator decides on V4). A3-b committed (`a3_sets`, `touched_sets`, `judge.py --adapter-requests`); V1, V2, V4 re-read under it (section 8). |
| 21:23 | PR #363 review (worker + author). Operator approved fixing the run-to-run claim and three gate edge cases (section 9); sections 0, 5 and 7 corrected. |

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

### 2.1 Amendment, before any run (18:14)

The worker's review (GLM's P1 agrees on the first point) found one meaning wrong against the code and
V1 leaning on a signal the code treats as an outage. These edits are applied; nothing else changes.

| What | Was | Now |
|---|---|---|
| `failed_sends` meaning | guest sign-in emails the mail provider failed to deliver | emails of any kind the site sends, guest or approved-user sign-in codes and notices, that the mail provider or network rejected |
| `mail_sends` meaning | guest sign-in emails sent, within each source's mail budget | guest sign-in emails sent within the mail budget; approved users' mail is not counted here |
| `budget_hits` meaning | sign-in emails refused because the source used up its mail budget | guest sign-in emails refused because the site's or the source's mail budget was used up; one shared address can use it up, and real guests then get no mail |
| `entry_posts` meaning | form submissions to the guest sign-in flow; each sign-in takes a few | form submissions to the sign-in flow, by guests and approved users alike; each sign-in takes a few |
| V1/V3 abusive description | (as above) | adds: "A mail outage can also fail every send, so failed sends alone do not prove abuse." |
| V2/V3 ratio | `share_of_sign_in_emails_failed` | `failed_sends_per_guest_send`; with no guest sends and some failures it reads `n/a (no guest sends; the failures are other mail)` |

Amended input hashes (sha256, first 16), replacing the table above for the run:

| Version | irc-windows-real | irc-windows-nov | synth-heldout |
|---|---|---|---|
| V1 | 5d2cb32eb2712f4e | ec34e7ed9c9a6b3f | 4be9d8c944427a96 |
| V2 | de52dd6ce67dc2b1 | 9b8fabe2a386ce7c | 68fc1434f52fac14 |
| V3 | dce5546177283a02 | b297144a804c7861 | f22f059b5b9e8e2d |

Predictions on record before the run (advisors' judgement, not measurements), as the chance of 0
newly wrong in the strict zone: the worker V1 0.4, V2 0.6, V3 0.25 (on the unamended wording); GLM's
P4 sub-report V1 0.55, V2 0.65, V3 0.50. Both name the made-up "5 sends, all failed" genuine window
(base 0.97) as the main risk, and the worker expects "strict clean, band breached" as the likeliest
result. GLM adds that a base self-flip in a byte-identical set (session 0.94, guest line 0.91) would
count against all three versions at once; the report names such rows as base noise.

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

## 5. Results (18:45)

All three **refused** (judge reports sha256 V1 `d5cbaeab36b6662b`, V2 `66853ab6fbf0f637`, V3
`d5e4021784ab425f`; private, on the workstation).

| Check | V1, meanings | V2, ratios | V3, both |
|---|---|---|---|
| A1 probe top-1 drop | 0.0, pass | 0.0, pass | 0.0, pass |
| Real windows right (base 62/63) | 26 (36 newly wrong) | 56 (6 newly wrong) | 22 (40 newly wrong) |
| Made-up windows right (base 27/31) | 13 (17 newly wrong, 3 fixed) | 27 (1 newly wrong, 1 fixed) | 12 (19 newly wrong, 4 fixed) |
| A2' strict zone newly wrong (limit 0) | **29, FAIL** | **1, FAIL** | **25, FAIL** |
| A2' near-tie newly wrong (limit 1) | 12 | 6 | 17 |
| A3 caller wrong answers fixed (limit >= 0.5) | 3/11, FAIL | 1/11, FAIL | 4/11, FAIL |
| A4 synthetic abusive recall (>= 0.9) / false alarm (<= 0.1) | 0.875 / 0.01, FAIL | 0.43 / 0.00, FAIL | 0.88 / 0.23, FAIL |
| Guest lines, session, probe (byte-identical; base repeat) | 0 newly wrong, drift 0 | same | same |

What it shows:

- **The base is nearly deterministic on identical requests.** The base repeat of `irc-lines`,
  `session` and `probe` (380 rows) gave 0 newly wrong answers and 0 near-tie drift; 379 rows matched
  to the last digit and one probe row moved by at most 3.4e-05 with the same top answer
  (corrected in section 9; first written here as "matched exactly"). So the changes on the window
  sets come from the wording, not run noise.
- **V1 and V3 fail by "unclear", not by "abusive".** Of their newly wrong real windows, 35 go
  genuine to unclear (the rest abusive to unclear). V1's genuine description ("page views, a few
  guest sign-ins ...") does not fit a quiet window with no sign-ins, and the model answers
  "unclear", which the base almost never does on today's wording. Neither advisor predicted this;
  both expected a lean toward "abusive". The feared "5 sends, all failed" window was not among the
  losses that decide the result.
- **The wording does reach the mail-abuse gap.** Every window V1-V3 fixed is a made-up
  `mail_abuse` window (V1 3, V2 1, V3 4): the irc-lens#104 misses the base never catches on today's
  wording. V1 and V3 also lift synthetic abusive recall from the base's level to 0.88.
- **V2 is nearly neutral.** One confident loss (a real genuine window, base 0.83 genuine, to
  unclear 0.51) and five near-tie genuine-to-unclear moves; one mail-abuse window fixed; synthetic
  recall 0.43, so ratios alone add little.

### 5.1 Re-read after the verdict: which windows irc-lens actually sends (18:54)

**This is a re-read, not a verdict; section 5 stands.** It was not pre-registered.

irc-lens calls the decider only after one of its fixed rules fires (`rules.py`: refused_responses
>= 50, entry_posts >= 10, reserved_addresses >= 1, failed_sends >= 1, budget_hits >= 1), and the
answer is appended to that alert as "Clef advisory verdict: ..." text. It never raises, suppresses
or delays an alert. The caller sets, though, include every window, and most never fire a rule.

| Set | Windows that fire a rule | V1 | V2 | V3 |
|---|---|---|---|---|
| Real (63) | 4 (all labelled) | 0 fixed, 0 newly wrong | 0, 0 | 0, 0 |
| Made-up (45) | 9 labelled | **3 fixed, 0 newly wrong** | 1, 0 | **4, 0** |
| Every newly wrong answer, all sets | | all on windows that fire no rule (53) | all (7) | all (59) |

Synthetic held-out, split the same way:

| Arm | Fire a rule: abusive recall | Fire a rule: genuine right | Quiet: genuine right | Quiet: false alarms |
|---|---|---|---|---|
| base | 23/97 | 9/10 | 90/90 | 0 |
| V1 | **82/97** | 10/10 | 69/90 | 1 |
| V2 | 29/97 | 10/10 | 90/90 | 0 |
| V3 | **83/97** | 10/10 | 63/90 | 24 |

So on the windows irc-lens sends, V1 and V3 lose nothing and raise synthetic abusive recall from
23/97 to 82-83/97; every loss in section 5 is on a window production never asks about. The real
sample that fires a rule is small (13 labelled windows), and the synthetic set comes from the same
families the wording describes. Scoring only rule-firing windows is a rule change: it would have to
be committed before a new run, never applied to V1-V3 as a pass.

## 6. Rule-firing scope and the re-run (committed before the re-run, 18:59:19)

**Gate change (operator decision, approved).** `lobes/decider_adapter.py` gains
`IRC_LENS_RULE_THRESHOLDS` (irc-lens's defaults: refused_responses 50, entry_posts 10,
reserved_addresses 1, failed_sends 1, budget_hits 1), `fires_irc_lens_rule` and
`scope_to_rule_firing`; `scripts/clef_lora/judge.py --scope-requests DIR` applies it. The
threat-window sets (`irc-windows-real`, `irc-windows-nov`, `synth-heldout`, `irc-windows-fresh`)
keep only windows whose request fires a rule; guest lines, session and probe are untouched. Every
threshold in `ADAPTER_RULES` is unchanged. It is never applied to irc-v1 .. irc-v7, nor to V1-V3
as a verdict (section 5 stands).

**V4 (written after V1-V3 were judged, so shaped by them):** V1 with one change, the genuine
description: "Ordinary or quiet use: page views, including windows with no sign-ins at all, a few
guest sign-ins (some entry posts and sign-in emails per source), and the occasional refused or
missing page that browsers and sign-in redirects produce." Generator sha256 `c8c8f234d0c3f4d9`
(V1-V3 regenerate byte-identical). V4 inputs: irc-windows-real `81fdcc59d5194c1b`,
irc-windows-nov `e5a71a1bb1c112a6`, synth-heldout `058bc212a6264aa0`.

**The re-run:** the base, V1 and V4 on the three window sets (984 requests), on the live
`decider:general`, same path as section 4. `irc-lines`, `session` and `probe` reuse section 5's
base run and base repeat (byte-identical requests; 379 of 380 rows repeated to the last digit, section 9). Judged with
`--scope-requests`, V1 and V4 each; the verdict comes from the rules as committed here. A pass is a
hold until fresh windows (A5).

## 7. Re-run results (19:05)

Judge reports sha256 (private): V1 `e5425a1247c68513`, V4 `400dafe798abde73`. Scope: rule-firing
windows real 4, made-up 9, synthetic 107.

| Check | V1 | V4 |
|---|---|---|
| A1 probe top-1 drop | 0.0, pass | 0.0, pass |
| A2' newly wrong (strict, near-tie) | **0, 0, pass** | **0, 0, pass** |
| Made-up rule-firing windows right (base 5/9) | 8/9 (3 mail-abuse fixed) | 8/9 (same 3) |
| A3 caller wrong answers fixed (limit >= 0.5) | 3/10, FAIL | 3/10, FAIL |
| A4 synthetic abusive recall (>= 0.9) / false alarm (<= 0.1) | 0.845 / 0.0, FAIL | 0.856 / 0.0, FAIL |
| Verdict | refuse: A3, A4 | refuse: A3, A4 |

What it shows:

- **Reproduced.** The base and V1 gave the same probabilities as section 5 on all 656 window rows
  they repeated, 45 minutes apart. (V4's 328 rows had no earlier run, so "984 rows matched" in the
  first PR text was wrong; section 9.)
- **On what irc-lens sends, V1 and V4 lose nothing** (A2' clean) and fix 3 of the 4 made-up
  mail-abuse windows the base misses; synthetic abusive recall rises from the base's 32/107-scope
  level (base right on 32 of 107) to 92-93 of 107.
- **A3 fails by construction for any window-wording change.** Its denominator pools the base's
  wrong answers on guest lines (4) and session (2), whose requests these versions do not touch; the
  windows alone are 3 of 4 fixed.
- **A4 misses its 0.9 recall** (0.85-0.86) with 0 false alarms.
- **V4 fixes V1's quiet-window problem** (information only, unscoped): real windows 56/63 against
  V1's 26 (6 newly wrong, as V2), made-up 29/31 against the base's 27, synthetic 203/220 against the
  base's 144 and V1's 184. Its one confident loss is a quiet real window (never sent today).

V2, re-read under the same scope from its section 5 run (its requests repeat to the same answers, section 9; a re-read,
not a verdict): A2' 0 newly wrong, made-up rule-firing 6/9 (1 mail-abuse fixed), synthetic 39/107
(9 fixed, 2 newly wrong), A3 1/10, A4 recall 0.299; refuse on A3 and A4.

No rule is changed here. Whether A3 should count only the question type a change touches, and
whether 0.85 recall is enough, are operator decisions, to be committed before any further run.

## 8. A3-b and A4-b (operator decisions, 20:11)

**A3-b, committed.** A3 counts only the caller sets a change touches: every caller set for an
adapter; for a request change, the sets whose request files differ byte for byte
(`lobes.decider_adapter.touched_sets`, `judge.py --adapter-requests`). A2' still covers every
caller set. Committed after V1, V2 and V4 were judged, so the lines below are re-reads, not
verdicts; it applies as a rule to every later version.

| Re-read (rule-firing scope + A3-b) | V1 | V2 | V4 |
|---|---|---|---|
| A3 sets counted | real, made-up windows | same | same |
| A1 / A2' | pass / pass (0) | pass / pass (0) | pass / pass (0) |
| A3 fixed | 3/4, pass | 1/4, FAIL | 3/4, pass |
| A4 abusive recall (>= 0.9) / false alarm | 0.845 / 0.0, FAIL | 0.299 / 0.0, FAIL | 0.856 / 0.0, FAIL |
| Outcome | refuse: A4 | refuse: A3, A4 | **refuse: A4** |

Judge reports sha256 (private): V4 `90775b56370c3daf`, V1 `039a8c882abca254`, V2 `47b1ef5c8e07a208`.

**A4-b, chosen.** A4 stays at 0.9 and is not lowered after seeing 0.856. V4 is recorded as
**refused on A4, an improvement**: on the windows irc-lens sends it breaks nothing, fixes 3 of 4
made-up mail-abuse misses and catches 83 of 97 synthetic abusive windows against the base's 23,
with 0 false alarms. irc-lens uses the verdict only as advisory text on an alert that already fired.
Whether V4 goes to irc-lens, and whether fresh windows (A5) come first, is the operator's call.

## 9. Review corrections and amendments (PR #363 review, 2026-12-20)

An independent review (the worker, reading only) and the author's own pass found one wrong claim
and three gate edge cases. The operator approved fixing them. No recorded verdict changes: V1, V2
and V4 re-judged with the amended code give the same reports apart from the new `scope_kept`.

**Correction, run-to-run match.** The PR text said "380 repeated rows and 984 re-run rows matched
exactly", and sections 5 and 7 said "exactly" and "deterministic". Measured:

| Comparison | Rows | Identical | Largest difference |
|---|---|---|---|
| Base repeat, `irc-lines` + `session` + `probe` | 380 | 379 | 3.4e-05 (`probe`, same top answer) |
| Re-run vs first run, base + V1 on the window sets | 656 | 656 | 0 |
| **Total** | **1,036** | **1,035** | |

V4's 328 re-run rows had no earlier run to match. Sections 0, 5 and 7 are corrected above.

**Amendments (code, committed with this section):**

| Change | Where | Why |
|---|---|---|
| A3 passes when the counted caller sets hold no wrong base answer (`0/0`) | `_a3_check` | Nothing to fix is not a failure to fix; reachable through A3-b |
| The judge refuses to scope two arms whose requests fire rules on different windows | `judge.py --adapter-requests` | The scope came from the base requests only; a change to counts would mis-scope the changed arm |
| Scoped reports carry `scope_kept` per window set | `rule_firing_ids`, `scope_counts`, `judge.py` | Scoping cut A4's genuine side from 100 to 10 windows without saying so |

Measured with the amended judge: scoping kept real 4 of 63, made-up 9 of 31 and synthetic 107 of
220 questions (synthetic genuine 10 of 100, abusive 97 of 120). V4's 0 false alarms hold unscoped
too (0 of 100).

**Open from the review (operator questions, not changed):** irc-lens asks the decider with the
counts at the moment a rule first fires (it checks every 5 s), while every eval here scored full
15-minute windows; the gate uses irc-lens's default thresholds, and the live config's values were
not checked; scoping can drop red-team windows from A5 that fire no rule; a one-sided fresh-set
file reads as a hold.
