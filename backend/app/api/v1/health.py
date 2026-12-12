"""Service health, readiness and configuration diagnostics endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.deps import get_inference_client, get_supabase_gateway
from app.core.config import Settings, get_settings
from app.integrations.inference_client import InferenceClient
from app.integrations.supabase_client import SupabaseGateway
from app.schemas.inspection import HealthOut, ReadinessOut
from app.services.readiness_service import run_readiness

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthOut)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthOut:
    return HealthOut(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        deployment_platform="vercel+supabase",
        supabase_configured=settings.is_supabase_configured,
        ai_inference_mode=settings.ai_inference_mode,
        ai_inference_configured=settings.is_inference_configured,
        timestamp=datetime.now(timezone.utc),
    )


@router.get(
    "/health/ready",
    response_model=ReadinessOut,
    responses={503: {"model": ReadinessOut, "description": "At least one check failed"}},
)
async def readiness_check(
    settings: Settings = Depends(get_settings),
    gateway: SupabaseGateway = Depends(get_supabase_gateway),
    inference: InferenceClient = Depends(get_inference_client),
):
    """Deployment readiness (Phase 10): config, Supabase tables and the inference service.

    200 when ``ready`` or ``degraded``; 503 when ``not_ready`` so uptime monitors
    and the post-deploy smoke test can alert on it.
    """
    result = ReadinessOut.model_validate(await run_readiness(settings, gateway, inference))
    status_code = 503 if result.status == "not_ready" else 200
    return JSONResponse(status_code=status_code, content=result.model_dump(mode="json"))
