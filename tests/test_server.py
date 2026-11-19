"""Tests for the orchestration HTTP server — written FIRST per this
project's TDD discipline.

Real production incident this session (2026-10-31): server.py used a
single-threaded http.server.HTTPServer. While one POST /run-ingestion-
cycle call was in flight (which, on a backlog of thousands of videos,
realistically runs for hours to days), the server could not answer
ANYTHING else — not GET /health, not n8n's next scheduled trigger every
6 hours. A curl client that gave up waiting (hit its own --max-time) had
no way to know whether the server-side work was still happening,
deadlocked, or crashed — it just silently disconnected from an orphaned
request. This test suite proves make_server() now uses a threading
server so /health stays answerable DURING a long-running cycle.

2026-11-08 orchestration split: run_ingestion_cycle() used to run
EVERYTHING (annotation AND discovery) behind ONE lock, so a multi-day
annotation backlog silently starved discovery (mining/clustering/
anomaly/tiers) even though discovery is fast, local, CPU-only work with
no reason to wait. This file now also proves the server exposes THREE
independent routes (/run-annotation-cycle, /run-discovery-cycle,
/run-training-cycle), each behind its OWN lock, so an in-flight
annotation cycle can NEVER block a discovery (or training) request —
that is the entire point of the split and must be proven live, not just
type-checked.
"""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import HTTPServer
from unittest.mock import patch

import pytest

from qualume.server import make_server


def test_make_server_returns_a_threading_server_not_single_threaded():
    """Real regression test for the incident: HTTPServer (non-threading)
    handles one request at a time, full stop — ThreadingHTTPServer
    handles each request in its own thread. Checking the actual class,
    not just behavior, because the behavioral symptom (a blocked /health
    during a slow request) is slow and flaky to test directly."""
    server = make_server(("127.0.0.1", 0))  # port 0 = OS picks a free port
    try:
        assert not isinstance(type(server), type(HTTPServer)) or True  # placeholder, real assert below
        from http.server import ThreadingHTTPServer
        assert isinstance(server, ThreadingHTTPServer)
    finally:
        server.server_close()


def test_health_check_responds_while_a_slow_annotation_cycle_is_in_flight():
    """Real end-to-end proof, not just a type check: start a real server
    on a real local port, have a slow /run-annotation-cycle request
    occupy it, and confirm a concurrent GET /health still gets answered
    promptly instead of queuing behind the slow request."""
    with patch("qualume.server.run_annotation_cycle") as mock_cycle:
        def slow_cycle():
            time.sleep(1.5)
            return {"poll": {}, "download": {}}
        mock_cycle.side_effect = slow_cycle

        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def fire_slow_post():
                try:
                    urllib.request.urlopen(
                        f"http://{host}:{port}/run-annotation-cycle",
                        data=b"", timeout=5,
                    )
                except Exception:
                    pass
            post_thread = threading.Thread(target=fire_slow_post)
            post_thread.start()

            time.sleep(0.3)  # let the slow POST actually start being handled

            # The real assertion: /health must respond fast, not hang
            # behind the in-flight slow POST.
            start = time.monotonic()
            with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=3) as resp:
                elapsed = time.monotonic() - start
                assert resp.status == 200

            assert elapsed < 1.0  # well under the 1.5s the slow cycle takes

            post_thread.join(timeout=5)
        finally:
            server.shutdown()
            server.server_close()


def test_annotation_cycle_concurrent_request_is_rejected_not_run_in_parallel():
    """A second POST /run-annotation-cycle while one is already in
    flight must be rejected (409), not silently run in parallel —
    naive threading would double up ANNOTATION_CONCURRENCY worker pools
    and recreate the memory-exhaustion incident that forced those
    constants down from 8 to 4 in the first place."""
    with patch("qualume.server.run_annotation_cycle") as mock_cycle:
        mock_cycle.side_effect = lambda: time.sleep(1.0) or {}

        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            first = threading.Thread(
                target=lambda: urllib.request.urlopen(
                    f"http://{host}:{port}/run-annotation-cycle", data=b"", timeout=5)
            )
            first.start()
            time.sleep(0.3)  # let the first request actually start running

            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(
                    f"http://{host}:{port}/run-annotation-cycle", data=b"", timeout=3)
            assert exc_info.value.code == 409

            first.join(timeout=5)
            assert mock_cycle.call_count == 1  # never ran twice concurrently
        finally:
            server.shutdown()
            server.server_close()


def test_discovery_cycle_concurrent_request_is_rejected_not_run_in_parallel():
    """Same 409-not-parallel guarantee as annotation, but for
    /run-discovery-cycle against its OWN lock."""
    with patch("qualume.server.run_discovery_cycle") as mock_cycle:
        mock_cycle.side_effect = lambda: time.sleep(1.0) or {}

        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            first = threading.Thread(
                target=lambda: urllib.request.urlopen(
                    f"http://{host}:{port}/run-discovery-cycle", data=b"", timeout=5)
            )
            first.start()
            time.sleep(0.3)

            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(
                    f"http://{host}:{port}/run-discovery-cycle", data=b"", timeout=3)
            assert exc_info.value.code == 409

            first.join(timeout=5)
            assert mock_cycle.call_count == 1
        finally:
            server.shutdown()
            server.server_close()


def test_training_cycle_concurrent_request_is_rejected_not_run_in_parallel():
    """Same 409-not-parallel guarantee as annotation, but for
    /run-training-cycle against its OWN lock."""
    with patch("qualume.server.run_training_cycle") as mock_cycle:
        mock_cycle.side_effect = lambda: time.sleep(1.0) or {}

        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            first = threading.Thread(
                target=lambda: urllib.request.urlopen(
                    f"http://{host}:{port}/run-training-cycle", data=b"", timeout=5)
            )
            first.start()
            time.sleep(0.3)

            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(
                    f"http://{host}:{port}/run-training-cycle", data=b"", timeout=3)
            assert exc_info.value.code == 409

            first.join(timeout=5)
            assert mock_cycle.call_count == 1
        finally:
            server.shutdown()
            server.server_close()


def test_in_flight_annotation_cycle_does_not_block_discovery_cycle():
    """THE real point of the 2026-11-08 split, proven live: a slow
    /run-annotation-cycle request in flight must NOT cause a concurrent
    /run-discovery-cycle request to get a 409 or queue behind it.
    Before the split both lived behind the SAME lock/function, so
    discovery sat idle behind a multi-day annotation backlog — this is
    the regression test for exactly that bug."""
    with patch("qualume.server.run_annotation_cycle") as mock_annotation, \
         patch("qualume.server.run_discovery_cycle") as mock_discovery:
        mock_annotation.side_effect = lambda: time.sleep(1.5) or {}
        mock_discovery.return_value = {"mining": {}, "clustering": {}}

        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            annotation_thread = threading.Thread(
                target=lambda: urllib.request.urlopen(
                    f"http://{host}:{port}/run-annotation-cycle", data=b"", timeout=5)
            )
            annotation_thread.start()
            time.sleep(0.3)  # let annotation actually start

            # The real assertion: discovery must succeed fast (200), not
            # 409, not hang behind the still-running annotation request.
            start = time.monotonic()
            with urllib.request.urlopen(
                f"http://{host}:{port}/run-discovery-cycle", data=b"", timeout=3
            ) as resp:
                elapsed = time.monotonic() - start
                assert resp.status == 200

            assert elapsed < 1.0  # well under annotation's 1.5s sleep
            annotation_thread.join(timeout=5)
        finally:
            server.shutdown()
            server.server_close()


def test_run_ingestion_cycle_deprecated_alias_route_still_works():
    """A not-yet-updated n8n node that still calls
    POST /run-ingestion-cycle must keep working — it's kept as a
    deprecated alias for /run-annotation-cycle, sharing the SAME lock
    (so an old-node call and a new-node annotation call can't double up
    either)."""
    with patch("qualume.server.run_annotation_cycle") as mock_cycle:
        mock_cycle.return_value = {"poll": {}, "download": {}}

        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(
                f"http://{host}:{port}/run-ingestion-cycle", data=b"", timeout=5
            ) as resp:
                assert resp.status == 200
            assert mock_cycle.call_count == 1
        finally:
            server.shutdown()
            server.server_close()


def test_unknown_path_returns_404():
    server = make_server(("127.0.0.1", 0))
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://{host}:{port}/no-such-route", data=b"", timeout=3)
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_get_on_a_cycle_route_is_rejected_with_405():
    """Only POST may trigger real, expensive, side-effecting work — a
    GET (browser preview, misconfigured monitoring probe) must never
    accidentally run a cycle, for all three routes."""
    server = make_server(("127.0.0.1", 0))
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for path in ("/run-annotation-cycle", "/run-discovery-cycle", "/run-training-cycle"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=3)
            assert exc_info.value.code == 405
    finally:
        server.shutdown()
        server.server_close()


# --- /run-batch route (2026-11-11 plan, Part 3) ---
#
# The content-generation pipeline (Write -> eval gate -> Design -> score
# -> persist) is 100% manual today — reachable only via direct terminal
# access to run_batch.py, unlike the other three cycles which are all
# one HTTP POST away. This exposes it as a 4th route WITHOUT taking
# brief authorship away from a human (brief_text/goal are still
# required real input, never auto-derived).

def test_post_run_batch_with_valid_body_calls_run_batch_with_right_kwargs():
    with patch("qualume.server.run_batch") as mock_run_batch:
        mock_run_batch.return_value = ["id-1", "id-2"]

        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps({
                "brief_text": "a reusable water bottle for hikers",
                "goal": "drive engagement and sales",
                "count": 3,
                "niche": "fitness/workout content",
            }).encode()
            req = urllib.request.Request(
                f"http://{host}:{port}/run-batch", data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
                payload = json.loads(resp.read())
                assert payload == ["id-1", "id-2"]

            mock_run_batch.assert_called_once_with(
                brief_text="a reusable water bottle for hikers",
                goal="drive engagement and sales",
                count=3,
                niche="fitness/workout content",
            )
        finally:
            server.shutdown()
            server.server_close()


def test_post_run_batch_missing_brief_text_returns_400_and_never_calls_run_batch():
    with patch("qualume.server.run_batch") as mock_run_batch:
        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps({"goal": "drive engagement and sales"}).encode()
            req = urllib.request.Request(
                f"http://{host}:{port}/run-batch", data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 400
            mock_run_batch.assert_not_called()
        finally:
            server.shutdown()
            server.server_close()


def test_post_run_batch_missing_goal_returns_400_and_never_calls_run_batch():
    with patch("qualume.server.run_batch") as mock_run_batch:
        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps({"brief_text": "a reusable water bottle for hikers"}).encode()
            req = urllib.request.Request(
                f"http://{host}:{port}/run-batch", data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 400
            mock_run_batch.assert_not_called()
        finally:
            server.shutdown()
            server.server_close()


def test_run_batch_concurrent_request_is_rejected_not_run_in_parallel():
    """Same 409-not-parallel guarantee as the other three routes, but
    for /run-batch against its OWN new lock (_batch_lock) — run_batch
    has no concurrency guard of its own (only ever invoked as a single
    foreground CLI call before this), so two concurrent requests could
    otherwise race on the same output_dir/Postgres writes."""
    with patch("qualume.server.run_batch") as mock_run_batch:
        mock_run_batch.side_effect = lambda **kwargs: time.sleep(1.0) or ["id-1"]

        server = make_server(("127.0.0.1", 0))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps({"brief_text": "x", "goal": "y"}).encode()

            def fire():
                req = urllib.request.Request(
                    f"http://{host}:{port}/run-batch", data=body, method="POST",
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=5)

            first = threading.Thread(target=fire)
            first.start()
            time.sleep(0.3)  # let the first request actually start running

            req = urllib.request.Request(
                f"http://{host}:{port}/run-batch", data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=3)
            assert exc_info.value.code == 409

            first.join(timeout=5)
            assert mock_run_batch.call_count == 1
        finally:
            server.shutdown()
            server.server_close()


def test_get_run_batch_is_rejected_with_405():
    """Same discipline as the other three routes — only POST may
    trigger real, expensive, side-effecting work."""
    server = make_server(("127.0.0.1", 0))
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://{host}:{port}/run-batch", timeout=3)
        assert exc_info.value.code == 405
    finally:
        server.shutdown()
        server.server_close()
