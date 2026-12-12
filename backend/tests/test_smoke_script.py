"""Phase 10: scripts/smoke_test.py against a local stub deployment."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "smoke_test.py"
spec = importlib.util.spec_from_file_location("smoke_test", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["smoke_test"] = smoke  # dataclasses look the module up
spec.loader.exec_module(smoke)

HTML = b'<!doctype html><html><body><div id="root"></div></body></html>'
SEC = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"}


def ready_body(status="ready", mode="yolo", model="yolo11n-640-20261210"):
    checks = [{"name": "supabase_reachable", "status": "pass", "detail": "ok"}]
    if status == "degraded":
        checks.append({"name": "ai_inference_mode", "status": "warn", "detail": "demo"})
    if status == "not_ready":
        checks.append({"name": "inference_reachable", "status": "fail", "detail": "down"})
    return {"status": status, "checks": checks, "inference_service": {"inference_mode": mode, "model_version": model}}


def make_routes(**over):
    routes = {
        ("GET", "/"): (200, SEC, HTML),
        ("GET", "/inspections"): (200, SEC, HTML),
        ("GET", "/api/v1/health"): (
            200,
            {},
            {"status": "ok", "environment": "production", "ai_inference_mode": "yolo"},
        ),
        ("GET", "/api/v1/auth/me"): (401, {}, {"detail": "Missing bearer token"}),
        ("GET", "/api/v1/health/ready"): (200, {}, ready_body()),
        ("GET", "/svc/health"): (200, {}, {"status": "ok", "inference_mode": "yolo", "model_version": "v1"}),
        ("POST", "/svc/v1/detect"): (401, {}, {"detail": "Invalid or missing API key"}),
    }
    routes.update(over)
    return routes


@pytest.fixture()
def server():
    state = {"routes": make_routes()}

    class Handler(BaseHTTPRequestHandler):
        def _serve(self, method):
            if method == "POST":
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, headers, body = state["routes"].get((method, self.path), (404, {}, {"detail": "nf"}))
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            self._serve("GET")

        def do_POST(self):  # noqa: N802
            self._serve("POST")

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, state
    httpd.shutdown()


def _statuses(report):
    return {name.strip(): status for status, name, _ in report.results}


def test_healthy_deployment_passes(server):
    base, _ = server
    report = smoke.run(
        base, inference_url=f"{base}/svc", expect_yolo=True, expect_model="yolo11n-640-20261210", require_ready=True
    )
    assert not report.failed, report.results
    s = _statuses(report)
    assert s["readiness"] == "PASS" and s["inference_auth"] == "PASS" and s["model"] == "PASS"


def test_not_ready_fails_and_degraded_warns(server):
    base, state = server
    state["routes"][("GET", "/api/v1/health/ready")] = (503, {}, ready_body("not_ready"))
    assert smoke.run(base).failed
    state["routes"][("GET", "/api/v1/health/ready")] = (200, {}, ready_body("degraded", mode="demo", model=None))
    report = smoke.run(base)
    assert not report.failed
    assert _statuses(report)["readiness"] == "WARN"
    assert smoke.run(base, require_ready=True).failed
    assert _statuses(report)["model"] == "WARN"
    assert smoke.run(base, expect_yolo=True).failed


def test_open_auth_and_missing_spa_fallback_fail(server):
    base, state = server
    state["routes"][("GET", "/api/v1/auth/me")] = (200, {}, {"id": "x"})
    state["routes"][("GET", "/inspections")] = (404, {}, b"not found")
    s = _statuses(smoke.run(base))
    assert s["auth_enforced"] == "FAIL" and s["spa_fallback"] == "FAIL"


def test_missing_headers_only_warn_on_plain_http(server):
    base, state = server
    state["routes"][("GET", "/")] = (200, {}, HTML)
    assert _statuses(smoke.run(base))["security_headers"] == "WARN"


def test_unreachable_host_fails_cleanly():
    report = smoke.run("http://127.0.0.1:9")
    assert report.failed
    assert all(status == "FAIL" for status, _, _ in report.results)


def test_cli_exit_code(server, capsys):
    base, _ = server
    assert smoke.main(["--app-url", base]) == 0
    assert "RESULT: OK" in capsys.readouterr().out
