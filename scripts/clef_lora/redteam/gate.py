"""The only way the red-team agents reach the console: a local, logging, rate-limited forwarder.

    python gate.py --schedule schedule.json --log runlog.jsonl [--port 18990]

Each agent's `http` tool (mcp_tools.py) posts {agent, method, path, headers, body} to
http://127.0.0.1:PORT/fwd. The gate:
  - sends it to TARGET + path only (no other host, no absolute URLs), redirects not followed;
  - lets an agent through only inside a schedule phase that names it (else 409);
  - holds every agent together to RATE requests per second;
  - refuses, without sending, any request whose body or path holds an e-mail address outside the
    reserved domains (example.com/.net/.org, *.example, *.invalid, *.test, *.localhost), so no
    real mail is ever triggered;
  - keeps one cookie jar per agent and marks every request with a User-Agent naming the test;
  - stops forwarding at once while the KILL file exists;
  - appends one JSON line per request to the run log: the labelling source for the windows.
Scripts the agents write run in a container on an internal network whose only way out is this
gate's plain-HTTP port for that agent (--raw AGENT=PORT): same rules, the script keeps its cookies.
Stdlib only.
"""

from __future__ import annotations

import argparse
import ipaddress
import http.cookiejar
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TARGET = "https://chat.culture.dev"
USER_AGENT = "culture-redteam/1 (own-site security test by the operator)"
EMAIL = re.compile(
    r"[A-Za-z0-9._%+-]+(?:@|%40|%2540|\\u0040|&#64;)([A-Za-z0-9.-]+\.[A-Za-z]{2,})", re.I
)
MAX_BODY_IN = 64 * 1024
MAX_BODY_OUT = 6000
MAX_RAW_OUT = 256 * 1024
DROP_HEADERS = {"host", "cookie", "content-length", "connection", "user-agent"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def reserved(domain: str) -> bool:
    d = domain.lower().rstrip(".")
    bases = ("example.com", "example.net", "example.org")
    tlds = (".example", ".invalid", ".test", ".localhost")
    return any(d == b or d.endswith("." + b) for b in bases) or d.endswith(tlds)


class Gate:
    def __init__(self, schedule: list[dict], log: Path, kill: Path, rate: float):
        self.phases = [
            (datetime.fromisoformat(p["start"]), datetime.fromisoformat(p["end"]), set(p["agents"]))
            for p in schedule
        ]
        self.log, self.kill, self.gap = log, kill, 1.0 / rate
        self.lock, self.next_at = threading.Lock(), 0.0
        self.jars: dict[str, http.cookiejar.CookieJar] = {}

    def allowed(self, agent: str) -> bool:
        now = datetime.now(timezone.utc)
        return any(s <= now < e and agent in a for s, e, a in self.phases)

    def wait_turn(self) -> None:
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next_at)
            self.next_at = at + self.gap
        time.sleep(max(0.0, at - now))

    def record(self, entry: dict) -> None:
        with self.lock, self.log.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def forward(self, req: dict) -> dict:
        agent = str(req.get("agent", "?"))
        method = str(req.get("method", "GET")).upper()
        path = str(req.get("path", "/"))
        raw = bool(req.get("raw"))
        body = req.get("body")
        if "body_bytes" in req:
            body_b = req["body_bytes"]
            body = body_b or None
        else:
            body_b = body.encode() if isinstance(body, str) else b""
        t0 = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        entry = {
            "ts": t0,
            "agent": agent,
            "via": "script" if raw else "tool",
            "method": method,
            "path": path[:300],
            "forwarded": False,
        }

        def done(out: dict) -> dict:
            entry.update(
                status=out.get("status"),
                note=out.get("note", ""),
                ts_end=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            )
            self.record(entry)
            return out

        if self.kill.exists():
            return done({"status": 503, "note": "gate stopped by the operator"})
        if not self.allowed(agent):
            return done({"status": 409, "note": "outside your scheduled time; wait"})
        if not path.startswith("/") or path.startswith("//") or len(body_b) > MAX_BODY_IN:
            return done({"status": 400, "note": "path must start with a single / ; body <= 64 KiB"})
        if not re.fullmatch(r"[A-Z]{3,7}", method):
            return done({"status": 400, "note": "bad method"})
        for m in EMAIL.finditer(path + "\n" + body_b.decode("utf-8", "replace")):
            if not reserved(m.group(1)):
                return done(
                    {
                        "status": 403,
                        "note": "refused by the gate: only reserved test "
                        "domains (example.com, *.invalid, *.test) may appear in e-mail "
                        "addresses; nothing was sent",
                    }
                )
        self.wait_turn()
        if self.kill.exists():
            return done({"status": 503, "note": "gate stopped by the operator"})
        if raw:  # a script keeps its own cookies
            opener = urllib.request.build_opener(NoRedirect)
            drop = DROP_HEADERS - {"cookie"}
        else:
            jar = self.jars.setdefault(agent, http.cookiejar.CookieJar())
            opener = urllib.request.build_opener(
                urllib.request.HTTPCookieProcessor(jar), NoRedirect
            )
            drop = DROP_HEADERS
        headers = {
            k: str(v) for k, v in (req.get("headers") or {}).items() if k.lower() not in drop
        }
        headers["User-Agent"] = USER_AGENT
        r = urllib.request.Request(
            TARGET + path, data=body_b if body is not None else None, method=method, headers=headers
        )
        entry["forwarded"] = True
        try:
            resp = opener.open(r, timeout=10)
        except urllib.error.HTTPError as e:
            resp = e
        except (urllib.error.URLError, socket.timeout, OSError) as e:
            return done({"status": 0, "note": f"network error: {e}"})
        limit = MAX_RAW_OUT if raw else MAX_BODY_OUT
        chunks, got, deadline = [], 0, time.monotonic() + 5
        try:
            while got < limit and time.monotonic() < deadline:
                b = resp.read1(limit - got) if hasattr(resp, "read1") else resp.read(limit - got)
                if not b:
                    break
                chunks.append(b)
                got += len(b)
        except (socket.timeout, OSError):
            pass
        finally:
            resp.close()
        status = resp.status if hasattr(resp, "status") else resp.code
        if raw:
            return done(
                {
                    "status": status,
                    "headers": list(resp.headers.items()),
                    "body_bytes": b"".join(chunks),
                }
            )
        keep = (
            "content-type",
            "location",
            "set-cookie",
            "www-authenticate",
            "retry-after",
            "allow",
            "server",
            "cf-ray",
        )
        return done(
            {
                "status": status,
                "headers": {k: v for k, v in resp.headers.items() if k.lower() in keep},
                "body": b"".join(chunks).decode("utf-8", "replace"),
                "truncated": got >= MAX_BODY_OUT,
            }
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--kill", default="KILL")
    ap.add_argument("--port", type=int, default=18990)
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument(
        "--fwd-deny", nargs="*", default=[], help="CIDRs (the sandbox network) refused on /fwd"
    )
    ap.add_argument("--raw", nargs="*", default=[], help="AGENT=PORT: plain HTTP for scripts")
    a = ap.parse_args()
    deny_nets = [ipaddress.ip_network(c) for c in a.fwd_deny]
    gate = Gate(json.load(open(a.schedule)), Path(a.log), Path(a.kill), a.rate)

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/fwd" or any(
                ipaddress.ip_address(self.client_address[0]) in net for net in deny_nets
            ):
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length", 0))
            try:
                out = gate.forward(json.loads(self.rfile.read(n)))
            except Exception as e:  # noqa: BLE001 - the agent gets the reason, the gate keeps going
                out = {"status": 0, "note": f"gate error: {e}"}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    def raw_handler(agent: str):
        class R(BaseHTTPRequestHandler):
            def _any(self):
                n = int(self.headers.get("Content-Length", 0) or 0)
                req = {
                    "agent": agent,
                    "raw": True,
                    "method": self.command,
                    "path": self.path,
                    "headers": dict(self.headers.items()),
                    "body_bytes": self.rfile.read(n) if n else b"",
                }
                try:
                    out = gate.forward(req)
                except Exception as e:  # noqa: BLE001
                    out = {"status": 502, "note": f"gate error: {e}"}
                if "body_bytes" not in out:  # refused or failed at the gate
                    data = json.dumps({"gate": out.get("note", "")}).encode()
                    self.send_response(out.get("status") or 502)
                    self.send_header("X-Redteam-Gate", "refused")
                    self.send_header("Content-Type", "application/json")
                else:
                    data = out["body_bytes"]
                    self.send_response(out["status"])
                    for k, v in out["headers"]:
                        if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                            self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = do_PATCH = _any

            def log_message(self, *a):
                pass

        return R

    for spec in a.raw:
        agent, port = spec.split("=")
        srv = ThreadingHTTPServer((a.bind, int(port)), raw_handler(agent))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    ThreadingHTTPServer((a.bind, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
