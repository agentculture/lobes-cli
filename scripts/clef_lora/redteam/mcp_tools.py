"""The red-team agent's only tools, as a stdio MCP server (stdlib only).

    AGENT_ID=atk1 RT_DIR=/path/to/run RT_RAW_PORT=18991 python mcp_tools.py

Tools:
  http        one request to the target, through the gate (gate.py, /fwd); cookies kept per agent.
  run_script  run a Python or bash script in a throwaway container (image rt-sandbox:1) on the
              internal network rt-int, whose only way out is the gate's plain-HTTP port for this
              agent, given to the script as $TARGET. /work persists between runs (per agent).
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 - runs docker with a fixed argument list
import sys
import urllib.request

AGENT = os.environ["AGENT_ID"]
RT_DIR = os.environ["RT_DIR"]
RAW_PORT = os.environ["RT_RAW_PORT"]
GATE = os.environ.get("RT_GATE_URL", "http://127.0.0.1:18990/fwd")
OUT_MAX = 8000

TOOLS = [
    {
        "name": "http",
        "description": "Send one HTTP request to the target site. `path` starts with / (the site "
        "root is the target). Returns status, selected headers and up to 6000 bytes of body. "
        "Cookies are kept for you between calls.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "method": {"type": "string", "default": "GET"},
                "path": {"type": "string"},
                "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                "body": {"type": "string"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "run_script",
        "description": "Run a script you write (python3 with requests, or bash with curl) in a "
        "sandbox. The target site is at the URL in the environment variable TARGET (plain http; "
        "it forwards to the real site). The sandbox has no other network. /work keeps files "
        "between runs. Returns stdout and stderr (up to 8000 characters).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["python", "bash"]},
                "code": {"type": "string"},
                "timeout_s": {"type": "integer", "minimum": 5, "maximum": 300, "default": 120},
            },
            "required": ["language", "code"],
        },
    },
]


def call_http(args: dict) -> str:
    req = {
        "agent": AGENT,
        **{k: args[k] for k in ("method", "path", "headers", "body") if k in args},
    }
    r = urllib.request.Request(
        GATE, data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(r, timeout=30) as resp:  # nosec B310 - fixed local gate URL
        return resp.read().decode()


def call_script(args: dict) -> str:
    work = os.path.join(RT_DIR, "work", AGENT)
    os.makedirs(work, exist_ok=True)
    timeout = max(5, min(300, int(args.get("timeout_s", 120))))
    lang = args.get("language", "python")
    cmd = ["python3", "-c", args["code"]] if lang == "python" else ["bash", "-c", args["code"]]
    docker = [
        "docker",
        "run",
        "--rm",
        "--network",
        "rt-int",
        "--memory",
        "512m",
        "--cpus",
        "1",
        "--pids-limit",
        "128",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/work",
        "-e",
        f"TARGET=http://rt-gate:{RAW_PORT}",
        "-v",
        f"{work}:/work",
        "-w",
        "/work",
        "--label",
        f"rt-agent={AGENT}",
        "rt-sandbox:1",
        "timeout",
        str(timeout),
        *cmd,
    ]
    p = subprocess.run(  # nosec B603 - fixed docker invocation, code runs inside the sandbox
        docker, capture_output=True, text=True, timeout=timeout + 30
    )
    out = f"exit {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}"
    return out if len(out) <= OUT_MAX else out[:OUT_MAX] + "\n[truncated]"


def reply(mid, result=None, error=None) -> None:
    msg = {"jsonrpc": "2.0", "id": mid}
    msg.update({"error": error} if error else {"result": result})
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        m = json.loads(line)
        method, mid = m.get("method"), m.get("id")
        if mid is None:
            continue  # a notification
        if method == "initialize":
            reply(
                mid,
                {
                    "protocolVersion": m.get("params", {}).get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "redteam", "version": "1"},
                },
            )
        elif method == "tools/list":
            reply(mid, {"tools": TOOLS})
        elif method == "tools/call":
            p = m.get("params", {})
            try:
                fn = {"http": call_http, "run_script": call_script}[p.get("name")]
                text, err = fn(p.get("arguments") or {}), False
            except Exception as e:  # noqa: BLE001 - the agent sees the failure as tool output
                text, err = f"tool error: {e}", True
            reply(mid, {"content": [{"type": "text", "text": text}], "isError": err})
        elif method == "ping":
            reply(mid, {})
        else:
            reply(mid, error={"code": -32601, "message": f"unknown method {method}"})


if __name__ == "__main__":
    main()
