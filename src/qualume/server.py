"""Minimal local HTTP server exposing orchestrate's cycle functions to
n8n. Run this on the Mac/N100 (wherever Postgres/the pipeline actually
runs); n8n's Schedule Trigger -> HTTP Request node calls
POST http://host.docker.internal:<port>/run-<cycle>-cycle on a cadence.
host.docker.internal is confirmed reachable from inside the real
qualume-n8n Docker container (OrbStack resolves it automatically; no
extra Docker networking config needed).

stdlib http.server only — this project has no web framework dependency
anywhere else, and a handful of POST endpoints each calling one existing
function doesn't justify adding FastAPI/Flask. Deliberately NOT exposed
outside localhost by default (see DEFAULT_HOST) — this has no auth and
triggers real side-effecting work (Gemini/Claude API calls, DB writes);
binding it beyond localhost is the operator's explicit choice, not the
default.

ThreadingHTTPServer, not plain HTTPServer (real production incident,
2026-10-31): with a single-threaded HTTPServer, one in-flight POST
/run-ingestion-cycle call (which realistically runs for HOURS on a large
backlog) blocked GET /health entirely — no way to tell from outside
whether the server was alive, deadlocked, or crashed while a cycle ran.
ThreadingHTTPServer handles each request in its own thread, so /health
stays answerable throughout a long cycle. Each cycle function's own DB
connections are already per-call, short-lived (get_connection/conn.close()
per query inside each sub-function, never held across the whole cycle),
so concurrent requests don't share stale connections — no new
thread-safety concern introduced by this change.

_cycle_lock (added same session, same incident): ThreadingHTTPServer on
its own introduces a NEW risk — if n8n's schedule fires a fresh
/run-ingestion-cycle while a previous multi-hour cycle is still running,
naive threading would run BOTH concurrently, doubling up orchestrate.py's
own worker pools (ANNOTATION_CONCURRENCY etc.) and recreating the exact
memory-exhaustion incident that forced those constants down from 8 to 4.
A non-blocking lock.acquire(blocking=False) rejects a second concurrent
request with 409 rather than queueing or running it in parallel — the
operator (or n8n's own retry/skip-if-running logic) decides what to do
next, this server never silently doubles up its own real work.

2026-11-08 orchestration split: run_ingestion_cycle() used to run
EVERYTHING (annotation AND discovery) behind that ONE lock/function. On
a real ~19K-video backlog, annotation (I/O-bound on Gemini) took 1-2
DAYS to drain, and discovery (mining/clustering/anomaly/tiers — pure
local CPU work that finishes in under a minute) sat completely idle
behind it the entire time, confirmed live via a stale `insights_external`
table. The fix: THREE independent routes, each with its OWN lock, so a
slow annotation backlog can never block discovery or training (and vice
versa) — that is the entire point of this split. `run_ingestion_cycle`
is kept as a deprecated alias route (-> run_annotation_cycle, sharing
ANNOTATION_cycle's own lock) so a not-yet-updated n8n node doesn't 404.

Usage: `uv run python -m qualume.server` (reads PORT from env, defaults
to 8420 - arbitrary, unlikely to collide with anything else on the host).
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from qualume.orchestrate import (  # noqa: F401 - imported for test patch targets
    run_annotation_cycle,
    run_discovery_cycle,
    run_training_cycle,
)
from qualume.run_batch import run_batch  # noqa: F401 - imported for test patch targets

DEFAULT_HOST = "127.0.0.1"  # localhost-only by default - see module docstring
DEFAULT_PORT = 8420

# Each cycle gets its OWN lock — that is the entire point of the
# 2026-11-08 split. A discovery-cycle request must NEVER be blocked by
# an in-flight annotation-cycle request, and vice versa. The deprecated
# /run-ingestion-cycle alias shares the annotation lock (it calls the
# same underlying function), so an old n8n node and a new one can't
# double up annotation's own worker pools either.
_annotation_cycle_lock = threading.Lock()
_discovery_cycle_lock = threading.Lock()
_training_cycle_lock = threading.Lock()
_batch_lock = threading.Lock()  # run_batch has no concurrency guard of its
# own (only ever invoked as a single foreground CLI call before this route
# existed) — same non-blocking-acquire-then-409 pattern as the other three,
# so two concurrent /run-batch requests can't race on the same
# output_dir/Postgres writes.

# path -> (module-level attribute NAME, its lock) for every real POST
# route — deliberately a NAME looked up via globals() at call time, not
# a direct function reference captured here at import time. Real bug
# found and fixed this session: binding the function OBJECT directly
# (e.g. `run_annotation_cycle` instead of "run_annotation_cycle") meant
# `unittest.mock.patch("qualume.server.run_annotation_cycle")` in tests
# only ever rebound this module's own global name — a dict already
# holding the pre-patch function object kept calling the REAL,
# unmocked function underneath, which actually hit live DB/network
# calls during tests and held a lock indefinitely across test
# boundaries (causing unrelated later tests to see a stale 409).
# Resolving the name through globals() on every request makes the
# lookup see whatever is CURRENTLY bound to that name, patched or not.
_ROUTES = {
    "/run-annotation-cycle": ("run_annotation_cycle", _annotation_cycle_lock),
    "/run-discovery-cycle": ("run_discovery_cycle", _discovery_cycle_lock),
    "/run-training-cycle": ("run_training_cycle", _training_cycle_lock),
    # Deprecated alias: not yet fully-updated callers (old n8n node,
    # stale script) keep working unchanged, pointed at annotation.
    "/run-ingestion-cycle": ("run_annotation_cycle", _annotation_cycle_lock),
}


class _Handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path in _ROUTES or self.path == "/run-batch":
            # Only POST may trigger the real, expensive, side-effecting
            # cycle (real Gemini/Claude API calls, real DB writes) — a
            # GET (e.g. from a browser preview, or a misconfigured
            # monitoring probe) must never accidentally run one.
            self._send_json(405, {"error": f"use POST to run {self.path}"})
        else:
            self._send_json(404, {"error": f"no such path: {self.path}"})

    def _handle_run_batch(self):
        """/run-batch reads a JSON POST body for the brief (unlike the
        other three routes, which take no input) — see module docstring
        on the 2026-11-11 Part 3 addition. brief_text/goal are required
        REAL human-provided input (400, not auto-derived, on either
        being missing); count/niche are optional, matching run_batch's
        own defaults."""
        if not _batch_lock.acquire(blocking=False):
            self._send_json(409, {"error": "a batch of this type is already running — try again later"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length) if content_length else b"{}"
            try:
                body = json.loads(raw_body or b"{}")
            except json.JSONDecodeError:
                self._send_json(400, {"error": "request body must be valid JSON"})
                return

            brief_text = body.get("brief_text")
            goal = body.get("goal")
            if not brief_text or not goal:
                # A malformed request is a client error (400), not a
                # server bug (500) — same "surface real errors
                # honestly" discipline this module already follows for
                # genuine exceptions, applied to validation too.
                self._send_json(400, {"error": "brief_text and goal are both required"})
                return

            kwargs = {"brief_text": brief_text, "goal": goal}
            if "count" in body:
                kwargs["count"] = body["count"]
            if "niche" in body:
                kwargs["niche"] = body["niche"]

            # Resolved by NAME at call time (globals()), not a captured
            # function reference — same real bug/fix as _ROUTES' own
            # comment above (mock.patch not taking effect otherwise).
            fn = globals()["run_batch"]
            result = fn(**kwargs)
            self._send_json(200, result)
        except Exception as e:
            self._send_json(500, {"error": f"{type(e).__name__}: {e}"})
        finally:
            _batch_lock.release()

    def do_POST(self):
        if self.path == "/run-batch":
            self._handle_run_batch()
            return
        route = _ROUTES.get(self.path)
        if route is None:
            self._send_json(404, {"error": f"no such path: {self.path}"})
            return
        cycle_fn_name, lock = route
        if not lock.acquire(blocking=False):
            # A cycle of this type is already running — real
            # 2026-10-31 incident prevention, see module docstring.
            # Reject, don't queue or run concurrently. This lock is
            # scoped to THIS route only — it never blocks the other
            # two cycle types, see 2026-11-08 split in the module
            # docstring.
            self._send_json(409, {"error": "a cycle of this type is already running — try again later"})
            return
        try:
            # Resolved by NAME at call time (globals()), not a captured
            # function reference — see _ROUTES' own comment for the
            # real bug this fixes (mock.patch not taking effect).
            cycle_fn = globals()[cycle_fn_name]
            result = cycle_fn()
            self._send_json(200, result)
        except Exception as e:
            # Every stage inside each cycle function already catches
            # its own exceptions (see orchestrate.py) — reaching here
            # means a genuinely unexpected bug, which must surface as a
            # real error to n8n (failed workflow run, visible in its
            # UI), not a silent empty/broken response that looks like
            # success.
            self._send_json(500, {"error": f"{type(e).__name__}: {e}"})
        finally:
            lock.release()

    def log_message(self, format, *args):
        pass  # keep test output / systemd logs clean; real logging can be added later


def make_server(address: tuple[str, int] | None = None) -> ThreadingHTTPServer:
    if address is None:
        address = (DEFAULT_HOST, int(os.environ.get("PORT", DEFAULT_PORT)))
    return ThreadingHTTPServer(address, _Handler)


if __name__ == "__main__":
    server = make_server()
    host, port = server.server_address
    print(f"qualume orchestration server listening on http://{host}:{port}")
    print("  GET  /health                - liveness check, does nothing")
    print("  POST /run-annotation-cycle   - poll -> download -> annotate -> classify -> content-type")
    print("  POST /run-discovery-cycle    - mining -> clustering -> visual-clustering -> anomaly -> tiers")
    print("  POST /run-training-cycle     - pooled-model retrain")
    print("  POST /run-batch              - Write -> eval gate -> Design -> score -> persist (requires JSON body: brief_text, goal; optional count, niche)")
    print("  POST /run-ingestion-cycle    - DEPRECATED alias for /run-annotation-cycle")
    server.serve_forever()
