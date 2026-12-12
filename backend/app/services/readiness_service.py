"""Deployment readiness checks (Phase 10).

``GET /api/v1/health`` only says the function is running. Readiness also checks
that the deployment is wired the way a production demo needs it:

* configuration: Supabase keys, JWT verification, CORS, inference mode;
* Supabase: the REST API answers and the tables from migrations 0001 and 0005
  exist (an empty answer under RLS still counts);
* inference service: ``/health`` answers, and its real mode matches the
  backend's ``AI_INFERENCE_MODE`` (a backend in ``yolo`` mode talking to a
  service that fell back to demo would reject every analysis).

Each check is ``pass``, ``warn`` or ``fail``. Any ``fail`` makes the overall
status ``not_ready``; otherwise any ``warn`` makes it ``degraded``. The result
names settings but never contains a secret value.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol

from app.core.config import Settings
from app.core.exceptions import AppError

PRODUCTION_ENVS = {"production", "prod"}
# 0001 creates airports; 0005 creates severity_criteria. Both answering means the
# schema is at least at Phase 5. Later migrations add policies and indexes that
# the REST API cannot see, so they are listed in the runbook instead.
PROBE_TABLES = ["airports", "severity_criteria"]
LOCAL_ORIGIN_MARKERS = ("localhost", "127.0.0.1")


class _Gateway(Protocol):
    async def probe_tables(self, tables: List[str], timeout_s: float = 5.0) -> Dict[str, Optional[str]]: ...


class _Inference(Protocol):
    @property
    def is_configured(self) -> bool: ...

    async def health(self, timeout_s: float = 8.0) -> Dict[str, Any]: ...


def _check(name: str, status: str, detail: str) -> Dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def config_checks(settings: Settings) -> List[Dict[str, str]]:
    prod = settings.app_env.strip().lower() in PRODUCTION_ENVS
    checks: List[Dict[str, str]] = []

    if settings.is_supabase_configured:
        checks.append(_check("supabase_config", "pass", "SUPABASE_URL and an API key are set"))
    else:
        checks.append(_check("supabase_config", "fail", "Set SUPABASE_URL and SUPABASE_ANON_KEY"))

    if settings.supabase_jwt_secret.strip():
        checks.append(_check("jwt_verification", "pass", "SUPABASE_JWT_SECRET is set"))
    elif settings.effective_jwks_url:
        checks.append(_check("jwt_verification", "pass", "JWTs are verified against the project JWKS"))
    else:
        checks.append(_check("jwt_verification", "fail", "Set SUPABASE_JWT_SECRET or SUPABASE_JWKS_URL"))

    origins = settings.cors_origins_list
    if "*" in origins:
        checks.append(
            _check("cors_origins", "fail", "CORS_ORIGINS must list origins; '*' is not allowed with credentials")
        )
    elif prod and (not origins or all(any(m in o for m in LOCAL_ORIGIN_MARKERS) for o in origins)):
        checks.append(
            _check(
                "cors_origins",
                "warn",
                "CORS_ORIGINS only lists localhost; add the Vercel production URL if the browser calls the API cross-origin",
            )
        )
    else:
        checks.append(_check("cors_origins", "pass", f"{len(origins)} origin(s) allowed"))

    mode = settings.ai_inference_mode.strip().lower()
    if mode not in {"demo", "yolo"}:
        checks.append(_check("ai_inference_mode", "fail", f"AI_INFERENCE_MODE must be demo or yolo, got {mode!r}"))
    elif mode == "demo":
        checks.append(
            _check(
                "ai_inference_mode",
                "warn" if prod else "pass",
                "demo: results are stored as labelled demo output, not AI detections",
            )
        )
    else:
        checks.append(_check("ai_inference_mode", "pass", "yolo: only real model output is accepted"))

    if settings.is_inference_configured:
        checks.append(_check("inference_config", "pass", "AI_INFERENCE_SERVICE_URL is set"))
    else:
        checks.append(
            _check(
                "inference_config",
                "fail" if prod else "warn",
                "AI_INFERENCE_SERVICE_URL is not set: analysis and comparisons are unavailable",
            )
        )
    if settings.is_inference_configured and not settings.ai_inference_api_key.strip():
        checks.append(
            _check(
                "inference_api_key",
                "fail" if prod else "warn",
                "AI_INFERENCE_API_KEY is empty; the service refuses unauthenticated detect calls",
            )
        )
    return checks


async def _supabase_check(gateway: _Gateway, settings: Settings) -> Dict[str, str]:
    if not settings.is_supabase_configured:
        return _check("supabase_reachable", "fail", "skipped: Supabase is not configured")
    try:
        results = await gateway.probe_tables(PROBE_TABLES)
    except AppError as exc:
        return _check("supabase_reachable", "fail", exc.message)
    except Exception as exc:  # noqa: BLE001 - report, never crash the probe
        return _check("supabase_reachable", "fail", f"probe error: {exc.__class__.__name__}")
    failed = {t: e for t, e in results.items() if e}
    if failed:
        detail = "; ".join(f"{t}: {e}" for t, e in failed.items())
        if any(str(e).startswith("HTTP 404") for e in failed.values()):
            detail += " (are migrations 0001-0007 applied?)"
        return _check("supabase_reachable", "fail", detail)
    return _check("supabase_reachable", "pass", f"tables answered: {', '.join(results)}")


async def _inference_check(client: _Inference, settings: Settings) -> tuple[Dict[str, str], Dict[str, Any]]:
    if not client.is_configured:
        return _check("inference_reachable", "warn", "skipped: no inference service URL"), {}
    try:
        body = await client.health()
    except AppError as exc:
        return _check("inference_reachable", "fail", exc.message), {}
    except Exception as exc:  # noqa: BLE001
        return _check("inference_reachable", "fail", f"probe error: {exc.__class__.__name__}"), {}

    service = {
        "inference_mode": body.get("inference_mode"),
        "model_version": body.get("model_version"),
        "service_version": body.get("service_version"),
        "demo": bool(body.get("demo")),
    }
    backend_mode = settings.ai_inference_mode.strip().lower()
    if backend_mode == "yolo" and service["inference_mode"] != "yolo":
        return _check(
            "inference_reachable",
            "fail",
            f"backend expects yolo but the service runs {service['inference_mode']!r}: every analysis would be rejected",
        ), service
    if service["demo"]:
        return _check(
            "inference_reachable", "warn", "service is in labelled demo mode (no trained weights loaded)"
        ), service
    return _check("inference_reachable", "pass", f"model {service['model_version']} loaded"), service


async def run_readiness(settings: Settings, gateway: _Gateway, inference: _Inference) -> Dict[str, Any]:
    checks = config_checks(settings)
    supa, (infer, service) = await asyncio.gather(
        _supabase_check(gateway, settings), _inference_check(inference, settings)
    )
    checks.extend([supa, infer])
    statuses = {c["status"] for c in checks}
    overall = "not_ready" if "fail" in statuses else "degraded" if "warn" in statuses else "ready"
    return {
        "status": overall,
        "environment": settings.app_env,
        "ai_inference_mode": settings.ai_inference_mode,
        "inference_service": service or None,
        "checks": checks,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
