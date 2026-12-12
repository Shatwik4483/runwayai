"""HTTP client for the independent inference service (ml/inference).

The backend never runs a model itself (Vercel bundle limits). It sends the
service a short-lived signed URL of the private original image and receives
detections plus an optional annotated JPEG.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from app.core.config import Settings
from app.core.exceptions import UpstreamError


class InferenceClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.ai_inference_service_url.rstrip("/")

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    async def health(self, timeout_s: float = 8.0) -> Dict[str, Any]:
        """The service's public ``GET /health`` (mode and model version, no secrets)."""
        if not self.is_configured:
            raise UpstreamError("AI inference service is not configured", status_code=503)
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.get(f"{self.base_url}/health")
        except httpx.TimeoutException as exc:
            raise UpstreamError("AI inference service timed out", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(f"AI inference service unreachable: {exc.__class__.__name__}", status_code=502) from exc
        if resp.status_code >= 400:
            raise UpstreamError(f"AI inference health check failed ({resp.status_code})", status_code=502)
        try:
            body = resp.json()
        except ValueError as exc:
            raise UpstreamError("AI inference health check returned non-JSON", status_code=502) from exc
        if not isinstance(body, dict):
            raise UpstreamError("AI inference health check returned an unexpected body", status_code=502)
        return body

    async def detect(self, image_url: str, *, return_annotated: bool = True) -> Dict[str, Any]:
        if not self.is_configured:
            raise UpstreamError(
                "AI inference service is not configured. Set AI_INFERENCE_SERVICE_URL "
                "(run ml/inference locally or deploy it).",
                status_code=503,
            )
        headers = {}
        if self.settings.ai_inference_api_key:
            headers["X-API-Key"] = self.settings.ai_inference_api_key
        try:
            async with httpx.AsyncClient(timeout=self.settings.ai_inference_timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/detect",
                    json={"image_url": image_url, "return_annotated": return_annotated},
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise UpstreamError("AI inference service timed out", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(f"AI inference service unreachable: {exc.__class__.__name__}", status_code=502) from exc

        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail") or detail
            except Exception:
                pass
            status = 422 if resp.status_code == 422 else 502
            raise UpstreamError(f"AI inference failed ({resp.status_code}): {detail}", status_code=status)
        return resp.json()

    async def compare(
        self,
        baseline_image_url: str,
        current_image_url: str,
        *,
        baseline_boxes: Optional[List[Dict[str, Any]]] = None,
        method: str = "auto",
    ) -> Dict[str, Any]:
        if not self.is_configured:
            raise UpstreamError("AI inference service is not configured", status_code=503)
        headers = {}
        if self.settings.ai_inference_api_key:
            headers["X-API-Key"] = self.settings.ai_inference_api_key
        try:
            async with httpx.AsyncClient(timeout=self.settings.ai_inference_timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/compare",
                    json={
                        "baseline_image_url": baseline_image_url,
                        "current_image_url": current_image_url,
                        "baseline_boxes": baseline_boxes or [],
                        "method": method,
                    },
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise UpstreamError("Image alignment service timed out", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(
                f"Image alignment service unreachable: {exc.__class__.__name__}", status_code=502
            ) from exc

        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail") or detail
            except Exception:
                pass
            status = 422 if resp.status_code == 422 else 502
            raise UpstreamError(f"Image alignment failed ({resp.status_code}): {detail}", status_code=status)
        return resp.json()
