#!/usr/bin/env python3
"""Post-deployment smoke test for RunwayAI (Phase 10). Python standard library only.

    python scripts/smoke_test.py --app-url https://runwayai.vercel.app ^
        --inference-url https://<workspace>--runwayai-inference-web.modal.run --expect-yolo

Checks, in order:

1. the React app is served (and, on https, the security headers from vercel.json);
2. a deep link such as ``/inspections`` falls back to the SPA (Vercel rewrite);
3. ``GET /api/v1/health`` answers ``ok``;
4. protected endpoints refuse anonymous calls (``/api/v1/auth/me`` -> 401);
5. ``GET /api/v1/health/ready``: every readiness check is printed; ``not_ready``
   fails, ``degraded`` warns (fails with ``--require-ready``);
6. with ``--inference-url``: the service ``/health`` answers and ``/v1/detect``
   refuses a call without the API key.

Exit code 0 when nothing failed. It sends no credentials and changes no data,
so it is safe to run against production at any time (CI runs it on a schedule).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field

USER_AGENT = "runwayai-smoke-test/1.0"


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self):
        return json.loads(self.body.decode("utf-8"))


@dataclass
class Report:
    results: list[tuple[str, str, str]] = field(default_factory=list)

    def add(self, status: str, name: str, detail: str) -> None:
        self.results.append((status, name, detail))

    @property
    def failed(self) -> bool:
        return any(s == "FAIL" for s, _, _ in self.results)


def fetch(url: str, method: str = "GET", body: bytes | None = None, timeout: float = 20.0) -> Response:
    req = urllib.request.Request(url, data=body, method=method, headers={"User-Agent": USER_AGENT})
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URLs come from the operator
            return Response(resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read())
    except urllib.error.HTTPError as exc:
        return Response(exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read())


def _try(report: Report, name: str, url: str, **kwargs) -> Response | None:
    try:
        return fetch(url, **kwargs)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        report.add("FAIL", name, f"{url} unreachable: {getattr(exc, 'reason', exc)}")
        return None


def run(
    app_url: str,
    api_url: str | None = None,
    inference_url: str | None = None,
    require_ready: bool = False,
    expect_yolo: bool = False,
    expect_model: str | None = None,
) -> Report:
    report = Report()
    app_url = app_url.rstrip("/")
    api = (api_url or f"{app_url}/api/v1").rstrip("/")
    https = app_url.startswith("https://")

    r = _try(report, "frontend", f"{app_url}/")
    if r is not None:
        if r.status == 200 and b'id="root"' in r.body:
            report.add("PASS", "frontend", "React app served")
        else:
            report.add("FAIL", "frontend", f"HTTP {r.status}, React root element not found")
        expected = {"x-content-type-options": "nosniff", "x-frame-options": "DENY"}
        missing = [k for k, v in expected.items() if r.headers.get(k, "").lower() != v.lower()]
        if missing:
            report.add("FAIL" if https else "WARN", "security_headers", f"missing or wrong: {', '.join(missing)}")
        else:
            report.add("PASS", "security_headers", "nosniff + frame DENY")

    r = _try(report, "spa_fallback", f"{app_url}/inspections")
    if r is not None:
        ok = r.status == 200 and b'id="root"' in r.body
        report.add("PASS" if ok else "FAIL", "spa_fallback", f"deep link HTTP {r.status}")

    r = _try(report, "api_health", f"{api}/health")
    if r is not None:
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status == 200 and body.get("status") == "ok":
            report.add("PASS", "api_health", f"env={body.get('environment')} ai_mode={body.get('ai_inference_mode')}")
        else:
            report.add("FAIL", "api_health", f"HTTP {r.status}")

    r = _try(report, "auth_enforced", f"{api}/auth/me")
    if r is not None:
        report.add("PASS" if r.status == 401 else "FAIL", "auth_enforced", f"anonymous /auth/me -> HTTP {r.status}")

    r = _try(report, "readiness", f"{api}/health/ready")
    if r is not None:
        try:
            body = r.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or "status" not in body:
            report.add("FAIL", "readiness", f"HTTP {r.status}, no readiness body (is Phase 10 deployed?)")
        else:
            for c in body.get("checks", []):
                mark = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}.get(c.get("status"), "WARN")
                report.add(mark, f"  ready.{c.get('name')}", c.get("detail", ""))
            status = body["status"]
            if status == "ready":
                report.add("PASS", "readiness", "ready")
            elif status == "degraded":
                report.add("FAIL" if require_ready else "WARN", "readiness", "degraded (see warnings above)")
            else:
                report.add("FAIL", "readiness", status)
            svc = body.get("inference_service") or {}
            if expect_yolo and svc.get("inference_mode") != "yolo":
                report.add("FAIL", "model", f"expected yolo, service reports {svc.get('inference_mode')!r}")
            if expect_model and svc.get("model_version") != expect_model:
                report.add("FAIL", "model", f"expected {expect_model}, service reports {svc.get('model_version')!r}")
            elif svc.get("inference_mode") == "yolo":
                report.add("PASS", "model", f"yolo {svc.get('model_version')}")
            elif svc:
                report.add("WARN", "model", f"{svc.get('inference_mode')}: no trained weights serving")

    if inference_url:
        base = inference_url.rstrip("/")
        r = _try(report, "inference_health", f"{base}/health")
        if r is not None:
            ok = r.status == 200
            detail = f"HTTP {r.status}"
            if ok:
                body = r.json()
                detail = f"mode={body.get('inference_mode')} model={body.get('model_version')}"
                if expect_yolo and body.get("inference_mode") != "yolo":
                    ok = False
                    detail += " (expected yolo)"
            report.add("PASS" if ok else "FAIL", "inference_health", detail)
        r = _try(
            report,
            "inference_auth",
            f"{base}/v1/detect",
            method="POST",
            body=json.dumps({"image_url": "https://example.supabase.co/x.jpg"}).encode(),
        )
        if r is not None:
            report.add(
                "PASS" if r.status == 401 else "FAIL", "inference_auth", f"detect without key -> HTTP {r.status}"
            )
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app-url", required=True, help="Vercel URL, e.g. https://runwayai.vercel.app")
    ap.add_argument("--api-url", help="API base (default: <app-url>/api/v1)")
    ap.add_argument("--inference-url", help="inference service base URL (optional)")
    ap.add_argument("--require-ready", action="store_true", help="treat 'degraded' as a failure")
    ap.add_argument("--expect-yolo", action="store_true", help="fail unless real YOLO weights are serving")
    ap.add_argument("--expect-model", help="fail unless this model_version is loaded")
    args = ap.parse_args(argv)
    report = run(
        args.app_url, args.api_url, args.inference_url, args.require_ready, args.expect_yolo, args.expect_model
    )
    width = max(len(n) for _, n, _ in report.results) if report.results else 10
    for status, name, detail in report.results:
        print(f"[{status}] {name.ljust(width)}  {detail}")
    print("RESULT:", "FAILED" if report.failed else "OK")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
