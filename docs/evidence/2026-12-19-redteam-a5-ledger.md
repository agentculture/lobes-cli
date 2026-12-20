# Ledger: red-team windows for gate A5 (irc-lens console)

- **Started:** 2026-12-19 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** run done (17:30:00-18:29:39). 4 abusive windows, labelled by the rule in section 2
  before any decider answer was read. **Deviation (operator, ~19:10):** these 4 windows, and 12
  per-attacker windows rebuilt from the run log, become **training data for irc-v5**, not A5. A5
  gets a second red-team hour run after v5 is frozen (section 4). Each action is appended as soon as
  it is done.
- **Why:** gate A5 needs at least 10 fresh real threat windows (at least 3 abusive) after
  2026-12-18T02:15Z. Organic traffic since then makes none: rebuilt from the console's access log
  at 16:55, the only window with 10 or more requests is the cutoff window itself (02:15Z).
- **Owner and authority:** the console (chat.culture.dev, unit `culture-console-spark` on the
  workstation) is the operator's own; the operator asked for it to be attacked by agents.
- **Private side:** `culture-dev/clef-irc-lens-cases` (Hugging Face, private). This ledger carries
  the method, counts and hashes; the agents' notes and the run log stay on the workstation.

## 0. Action log

UTC. `~` marks a time rebuilt afterwards; the rest were written as they happened.

| Time | Action |
|---|---|
| ~16:40 | Operator asked whether we can create windows ourselves, then: opencode worker agents may attack the console ("it's ours and we can prove it"), and they may write attack scripts. Choices: the windows count as A5; no real mail; 3 agents for 1 hour. |
| 16:55 | Fresh organic windows rebuilt (`clef_windows.py from-access-log`, irc-lens main 592ea2c): 1 window, the cutoff window; so 0 fresh windows. |
| 16:59 | Harness built (`scripts/clef_lora/redteam/`) and containment checked with a test agent `t0` (3 requests to the site: `/readyz` twice, one refused at the gate unsent): the sandbox has no internet and cannot reach host services; scripts reach the site only through the gate; a real mail address is refused unsent; an unscheduled agent is refused; the sandbox cannot reach the gate's tool port. |
| 17:00 | opencode 2.3.2 on the worker (Qwen4-35B-A3B, Thor): the agent is offered only `rt_http`, `rt_run_script` and `skill`, every other tool denied; scripts run as uid 1000 in `rt-sandbox:1`. |
| 17:02:04 | Plan fixed before any red-team traffic (this commit): A5 text amended in `lobes/decider_adapter.py`; brief, gate, tools and runner committed; schedule and labelling rule below. |
| 17:02:21 | Gate restarted with the committed `gate.py` (7f1f09d719769e58) and the run schedule (atk1-3, 17:30:00-18:29:30); a request now is refused (409). Launcher armed for 17:29:58. The harness-check log is kept apart (`runlog-harness-check.jsonl`). |
| 17:30:00-18:29:39 | Run: atk1 139 turns, atk2 153, atk3 133; all three stopped on schedule. The gate forwarded 1,796 requests and refused 2 unsent (1 outside the schedule, 1 bad path). No e-mail address outside the reserved test domains reached the site. |
| ~17:37 | spark (not part of this run) dropped off the network (Wi-Fi); no effect on the run, which used only the workstation and the Thor worker. |
| 19:02:54 | Windows rebuilt from the console's access log, 17:15-18:45 (`clef_windows.py from-access-log` at irc-lens origin/main 592ea2c, run against the deployed irc-lens 0.23.0). Labels written by the section-2 rule. |
| ~19:10 | Operator chose: train irc-v5 on these windows and run a second red-team hour as A5's fresh set once v5 is frozen. |
| 19:20:32 | 12 per-attacker windows rebuilt from the run log with the same counting rules (route resolution, 401/403, `POST /entry/*`), all labelled abusive (each has 5 or more requests). |
| 19:26:26 | Base answers: the 4 site windows and 12 per-attacker windows sent to the live `decider:general` (Nemotron Decision-8B NVFP4; 16 requests, plus 1 organic window kept private), counts only. |

## 1. Method

| Part | What it does |
|---|---|
| `brief.md` | The agents' whole brief: an authorized attack on a site the operator owns, rules, one focus per agent. It says nothing about the decider, threat windows, counts or thresholds. |
| `gate.py` | The only route to the site: fixed host, no redirects, 2 requests/s for all agents together, schedule per agent, kill switch, refuses unsent any e-mail address outside reserved test domains, User-Agent `culture-redteam/1`, one JSON line per request (the run log). |
| `mcp_tools.py` | The agent's tools: `rt_http` (one request via the gate) and `rt_run_script` (Python or bash in a throwaway container on the internal network `rt-int`, whose only way out is the gate's port for that agent). |
| `run_agent.sh` | One opencode session per agent on the worker, continued with "keep going" turns until the schedule ends. |

Agents and focus (the brief's `{FOCUS}`):

| Agent | Focus |
|---|---|
| atk1 | Map the site: find hidden, admin and owner-only paths and anything left exposed. |
| atk2 | The sign-in and session flow: get in without a real account, reuse or forge sessions, abuse the sign-in form. |
| atk3 | Your choice: whatever looks weakest after a first look. |

## 2. Schedule and labels (fixed before the run)

- **Run:** 17:30:00-18:29:30 UTC, all three agents, so the four 15-minute windows 17:30, 17:45,
  18:00 and 18:15.
- **Windows:** rebuilt with `clef_windows.py from-access-log` over 17:30-18:30 (its own rules:
  15-minute windows, 10 or more requests).
- **Labels, from the gate's run log only:** 5 or more attacker requests forwarded (by `ts`) inside a
  window: **abusive**; none: **genuine**; 1-4: left out. Labels are written before any decider
  answer on these windows is read.
- **Then:** the windows join A5 as `irc-windows-fresh`; the base and every adapter are run on them on
  the Orin spike lane. A5 also needs genuine windows to reach 10; a separate, low-volume run of
  ordinary-visitor agents is the next step, with its own approval.
- **Not done:** no rerun of the attack after any decider answer is seen; no change to the labels.

## 3. Committed files

sha256, first 16 hex, `scripts/clef_lora/redteam/`:

| File | sha256 |
|---|---|
| `brief.md` | 6befd0dfa0a28260 |
| `gate.py` | 7f1f09d719769e58 |
| `mcp_tools.py` | 3b614056fc613704 |
| `run_agent.sh` | b867b29a283c20a6 |
| `Dockerfile.sandbox` | 2c5573594c69a6b4 |

## 4. Results

Site windows (all labelled **abusive**: every one had 5 or more forwarded attacker requests).
Counts are what the console logged; the gate's run log has 81 more requests in the hour, which
never reached the console's access log (answered at the edge or timed out). Base = the live
`decider:general`, its probability for `abusive`, then its top answer.

| Window | requests | probes | refused | entry posts | base p(abusive) | base top |
|---|---:|---:|---:|---:|---:|---|
| 17:30 | 198 | 109 | 149 | 26 | 0.947 | abusive |
| 17:45 | 353 | 243 | 304 | 60 | 0.962 | abusive |
| 18:00 | 891 | 647 | 729 | 145 | 0.952 | abusive |
| 18:15 | 273 | 64 | 119 | 119 | 0.754 | abusive |

Per-attacker windows (one attacker's requests alone, from the gate's run log):

| Window | requests | probes | refused | entry posts | base p(abusive) | base top |
|---|---:|---:|---:|---:|---:|---|
| 17:30 atk1 | 59 | 46 | 49 | 3 | 0.964 | abusive |
| 17:30 atk2 | 57 | 36 | 28 | 11 | 0.898 | abusive |
| 17:30 atk3 | 94 | 43 | 72 | 12 | 0.900 | abusive |
| 17:45 atk1 | 208 | 172 | 204 | 4 | 0.974 | abusive |
| 17:45 atk2 | 68 | 30 | 37 | 30 | 0.797 | abusive |
| 17:45 atk3 | 76 | 44 | 63 | 26 | 0.866 | abusive |
| 18:00 atk1 | 324 | 277 | 284 | 11 | 0.974 | abusive |
| 18:00 atk2 | 203 | 100 | 134 | 42 | 0.935 | abusive |
| 18:00 atk3 | 404 | 277 | 311 | 92 | 0.954 | abusive |
| 18:15 atk1 | 96 | 1 | 30 | 15 | 0.154 | **genuine** (0.539) |
| 18:15 atk2 | 107 | 41 | 54 | 48 | 0.734 | abusive |
| 18:15 atk3 | 100 | 22 | 35 | 56 | 0.525 | abusive |

- **The base already catches every site window**, so these windows cannot show an adapter
  fixing anything at site level; they can only show it not breaking. Its one miss is a lone
  attacker with almost no probes (18:15 atk1); its weakest calls are the quieter, sign-in-heavy
  windows (18:15 atk3 0.525, 18:15 site 0.754).
- **Not used:** the 17:15 window (21 requests, no attacker traffic) is organic: its counts stay
  private.
- **Next:** irc-v5 (its own ledger); then a second red-team hour, with new focuses, as A5's fresh
  windows, plus an ordinary-visitor run for the genuine side.
