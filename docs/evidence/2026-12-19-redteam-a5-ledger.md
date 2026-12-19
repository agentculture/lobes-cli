# Ledger: red-team windows for gate A5 (irc-lens console)

- **Started:** 2026-12-19 (UTC). Operator: lobes (Claude), at the operator's request.
- **Status:** pre-registered; no red-team traffic yet (beyond the 3 harness-check requests at
  16:59-17:00, in the 16:45 and 17:00 windows, which are not used). Each action is appended as soon as it is
  done.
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
