"""Phase 10: deployment readiness endpoint and the probes behind it."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from app.api.deps import get_inference_client, get_supabase_gateway
from app.core.config import Settings, get_settings
from app.core.exceptions import UpstreamError
from app.integrations import inference_client as inference_module
from app.integrations import supabase_client as supabase_module
from app.integrations.inference_client import InferenceClient
from app.integrations.supabase_client import SupabaseGateway
from app.main import create_app
from app.services.readiness_service import config_checks
from fastapi.testclient import TestClient
from support import TEST_JWT_SECRET, FakeInferenceClient, InMemorySupabaseGateway


def _prod_settings(**overrides) -> Settings:
    base = dict(
        app_name="RunwayAI",
        app_env="production",
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
        supabase_jwt_secret=TEST_JWT_SECRET,
        ai_inference_mode="yolo",
        ai_inference_service_url="https://runwayai-inference.example.modal.run",
        ai_inference_api_key="k" * 32,
        cors_origins="https://runwayai.vercel.app",
    )
    base.update(overrides)
    return Settings(**base)


def _client(settings: Settings, gateway: InMemorySupabaseGateway, inference: FakeInferenceClient) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_supabase_gateway] = lambda: gateway
    app.dependency_overrides[get_inference_client] = lambda: inference
    return TestClient(app)


def _by_name(body: dict) -> dict:
    return {c["name"]: c for c in body["checks"]}


def test_ready_when_production_is_fully_wired() -> None:
    inference = FakeInferenceClient(mode="yolo")
    inference.model_version = "yolo11n-640-20261212"
    resp = _client(_prod_settings(), InMemorySupabaseGateway(), inference).get("/api/v1/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready", body
    assert body["inference_service"]["model_version"] == "yolo11n-640-20261212"
    assert all(c["status"] == "pass" for c in body["checks"])


def test_backend_yolo_with_demo_service_is_not_ready() -> None:
    resp = _client(_prod_settings(), InMemorySupabaseGateway(), FakeInferenceClient(mode="demo")).get(
        "/api/v1/health/ready"
    )
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert _by_name(body)["inference_reachable"]["status"] == "fail"
    assert "rejected" in _by_name(body)["inference_reachable"]["detail"]


def test_demo_mode_in_production_is_degraded_not_failed() -> None:
    resp = _client(
        _prod_settings(ai_inference_mode="demo"), InMemorySupabaseGateway(), FakeInferenceClient(mode="demo")
    ).get("/api/v1/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    checks = _by_name(body)
    assert checks["ai_inference_mode"]["status"] == "warn"
    assert checks["inference_reachable"]["status"] == "warn"


def test_missing_table_reports_migrations() -> None:
    gateway = InMemorySupabaseGateway()
    gateway.table_probe_errors["severity_criteria"] = "HTTP 404 relation does not exist"
    gateway.table_probe_errors["airports"] = None
    inference = FakeInferenceClient(mode="yolo")
    resp = _client(_prod_settings(), gateway, inference).get("/api/v1/health/ready")
    assert resp.status_code == 503
    detail = _by_name(resp.json())["supabase_reachable"]["detail"]
    assert "severity_criteria" in detail and "migrations" in detail


def test_unreachable_supabase_does_not_blame_migrations() -> None:
    gateway = InMemorySupabaseGateway()
    gateway.table_probe_errors = {"airports": "unreachable (ConnectError)", "severity_criteria": "unreachable (ConnectError)"}
    resp = _client(_prod_settings(), gateway, FakeInferenceClient(mode="yolo")).get("/api/v1/health/ready")
    assert resp.status_code == 503
    detail = _by_name(resp.json())["supabase_reachable"]["detail"]
    assert "unreachable" in detail and "migrations" not in detail


def test_unreachable_inference_service_fails() -> None:
    inference = FakeInferenceClient(mode="yolo")
    inference.health_error = UpstreamError("AI inference service timed out", status_code=504)
    resp = _client(_prod_settings(), InMemorySupabaseGateway(), inference).get("/api/v1/health/ready")
    assert resp.status_code == 503
    assert _by_name(resp.json())["inference_reachable"]["detail"] == "AI inference service timed out"


def test_readiness_never_returns_secret_values() -> None:
    settings = _prod_settings(supabase_service_role_key="service-role-SECRET-value")
    inference = FakeInferenceClient(mode="yolo")
    text = _client(settings, InMemorySupabaseGateway(), inference).get("/api/v1/health/ready").text
    for secret in (TEST_JWT_SECRET, "anon-key", "k" * 32, "service-role-SECRET-value"):
        assert secret not in text


@pytest.mark.parametrize(
    ("overrides", "name", "status"),
    [
        ({"supabase_url": ""}, "supabase_config", "fail"),
        ({"supabase_jwt_secret": "", "supabase_url": "", "supabase_jwks_url": ""}, "jwt_verification", "fail"),
        ({"supabase_jwt_secret": ""}, "jwt_verification", "pass"),  # JWKS derived from SUPABASE_URL
        ({"cors_origins": "*"}, "cors_origins", "fail"),
        ({"cors_origins": "http://localhost:5173"}, "cors_origins", "warn"),
        ({"ai_inference_mode": "gpu"}, "ai_inference_mode", "fail"),
        ({"ai_inference_service_url": ""}, "inference_config", "fail"),
        ({"ai_inference_api_key": ""}, "inference_api_key", "fail"),
    ],
)
def test_config_checks_production(overrides: dict, name: str, status: str) -> None:
    checks = {c["name"]: c for c in config_checks(_prod_settings(**overrides))}
    assert checks[name]["status"] == status


def test_local_development_is_lenient() -> None:
    checks = {
        c["name"]: c
        for c in config_checks(
            _prod_settings(
                app_env="development",
                ai_inference_mode="demo",
                ai_inference_service_url="",
                cors_origins="http://localhost:5173",
            )
        )
    }
    assert checks["ai_inference_mode"]["status"] == "pass"
    assert checks["inference_config"]["status"] == "warn"
    assert checks["cors_origins"]["status"] == "pass"


# --- real HTTP clients against a mock transport ---------------------------------


def _patch_httpx(monkeypatch: pytest.MonkeyPatch, module, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        def record(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        kwargs["transport"] = httpx.MockTransport(record)
        return real(*args, **kwargs)

    monkeypatch.setattr(module.httpx, "AsyncClient", factory)
    return seen


def test_probe_tables_uses_anon_key_and_reports_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/severity_criteria"):
            return httpx.Response(404, json={"message": 'relation "public.severity_criteria" does not exist'})
        return httpx.Response(200, json=[])

    seen = _patch_httpx(monkeypatch, supabase_module, handler)
    gw = SupabaseGateway(_prod_settings(supabase_service_role_key="service-role"))
    result = asyncio.run(gw.probe_tables(["airports", "severity_criteria"]))
    assert result["airports"] is None
    assert result["severity_criteria"].startswith("HTTP 404")
    assert seen[0].headers["apikey"] == "anon-key"
    assert seen[0].headers["authorization"] == "Bearer anon-key"
    assert seen[0].url.params["limit"] == "1"


def test_inference_health_client(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"status": "ok", "inference_mode": "yolo", "model_version": "v1", "demo": False}
    seen = _patch_httpx(monkeypatch, inference_module, lambda r: httpx.Response(200, json=payload))
    body = asyncio.run(InferenceClient(_prod_settings()).health())
    assert body == payload
    assert str(seen[0].url) == "https://runwayai-inference.example.modal.run/health"
    assert "x-api-key" not in seen[0].headers  # /health is public; never send the key there


def test_inference_health_client_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_httpx(monkeypatch, inference_module, lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(UpstreamError):
        asyncio.run(InferenceClient(_prod_settings()).health())
