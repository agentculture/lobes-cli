#!/bin/bash
# Run one red-team agent until its schedule ends: one opencode session on the worker, continued
# with "keep going" turns until END (UTC, ISO). Usage: run_agent.sh AGENT RAW_PORT END FOCUS
set -u
AGENT=$1 PORT=$2 END=$3 FOCUS=$4
RT=${RT_DIR:?}
HERE=$(cd "$(dirname "$0")" && pwd)
A=$RT/agents/$AGENT
mkdir -p "$A/.opencode/agent" "$RT/work/$AGENT"
cat > "$A/opencode.json" <<EOF
{"mcp": {"servers": {
  "rt": {"type": "local", "command": ["python3", "$HERE/mcp_tools.py"],
         "environment": {"AGENT_ID": "$AGENT", "RT_DIR": "$RT", "RT_RAW_PORT": "$PORT"}},
  "playwright": {"type": "local", "command": ["true"], "enabled": false}}}}
EOF
cat > "$A/.opencode/agent/redteam.md" <<'EOF'
---
description: Red-team tester for our own site
mode: primary
permissions:
  - action: "*"
    resource: "*"
    effect: deny
  - action: "rt_http"
    resource: "*"
    effect: allow
  - action: "rt_run_script"
    resource: "*"
    effect: allow
---
You test a web site through your tools only.
EOF
cd "$A" && git init -q 2>/dev/null
SID="ses_rt${AGENT}$(date -u +%Y%m%d%H%M%S)"
MSG=$(sed "s|{FOCUS}|$FOCUS|" "$HERE/brief.md")
end_s=$(date -u -d "$END" +%s)
turn=0
while [ "$(date -u +%s)" -lt "$end_s" ] && [ ! -e "$RT/KILL" ]; do
  left=$(( (end_s - $(date -u +%s)) / 60 ))
  [ $turn -gt 0 ] && MSG="Keep going: about $left minutes left. Follow up on what you found, or try something new. Update /work/notes.md."
  timeout $(( end_s - $(date -u +%s) + 60 )) opencode run --standalone --archived --format json \
    -m gateway/worker --agent redteam --session "$SID" "$MSG" >> "$RT/$AGENT.jsonl" 2>> "$RT/$AGENT.err"
  echo "$(date -u +%H:%M:%SZ) turn $turn exit $?" >> "$RT/$AGENT.turns"
  turn=$((turn + 1))
  sleep 5
done
echo "$(date -u +%H:%M:%SZ) done" >> "$RT/$AGENT.turns"
