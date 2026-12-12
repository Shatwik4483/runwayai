"""RunwayAI independent inference service (FastAPI).

Run locally from the ``ml/`` folder (no Docker):

    uvicorn inference.app:app --port 8001

Endpoints
* ``GET  /health``            liveness + mode (no auth; reveals no secrets)
* ``GET  /v1/model``          detector details (auth)
* ``POST /v1/detect``         JSON ``{"image_url": "<signed url>"}`` (auth)
* ``POST /v1/detect/upload``  multipart ``file`` (auth; dev/testing convenience)

Auth: ``X-API-Key`` (or ``Authorization: Bearer``) must equal
``INFERENCE_API_KEY``. Without a key configured, requests are refused unless
``INFERENCE_ALLOW_UNAUTHENTICATED=true`` (local development only).
"""

from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from runway_cv import __version__
from runway_cv.comparison import compare_images
from runway_cv.detectors import DetectorSettings, DetectorUnavailableError, build_detector
from runway_cv.pipeline import run_detection
from runway_cv.preprocessing import ImageValidationError, PreprocessConfig
from runway_cv.schemas import DetectionResult

from .fetch import ImageFetchError, fetch_image
from .settings import ServiceSettings
from .weights import WeightsError, WeightsSource, ensure_weights

log = logging.getLogger("runwayai.inference")


class DetectRequest(BaseModel):
    image_url: str = Field(description="Short-lived signed URL of the original image")
    return_annotated: bool = False


class BoxInput(BaseModel):
    defect_id: str | None = None
    x1_norm: float = Field(ge=0.0, le=1.0)
    y1_norm: float = Field(ge=0.0, le=1.0)
    x2_norm: float = Field(ge=0.0, le=1.0)
    y2_norm: float = Field(ge=0.0, le=1.0)


class CompareRequest(BaseModel):
    baseline_image_url: str
    current_image_url: str
    baseline_boxes: list[BoxInput] = Field(default_factory=list)
    method: str = Field(default="auto")


def _prepare_weights(det_settings: DetectorSettings, source: WeightsSource | None) -> None:
    """Download / verify pinned weights (Phase 10). Never loads a file that fails its hash."""
    src = source or WeightsSource.from_env(det_settings.weights_path)
    try:
        notes, warnings = ensure_weights(src)
    except WeightsError as exc:
        if det_settings.mode == "yolo":
            log.error("Pinned weights check failed: %s", exc)
            raise DetectorUnavailableError(str(exc)) from exc
        msg = f"Pinned weights check failed ({exc}); running in labelled DEMO mode"
        log.warning(msg)
        det_settings.mode = "demo"
        det_settings.load_warnings.append(msg)
        return
    for note in notes:
        log.info(note)
    for warning in warnings:
        log.warning(warning)
        det_settings.load_warnings.append(warning)


def create_app(
    service_settings: ServiceSettings | None = None,
    detector_settings: DetectorSettings | None = None,
    detector=None,
    weights_source: WeightsSource | None = None,
) -> FastAPI:
    svc = service_settings or ServiceSettings.from_env()
    det_settings = detector_settings or DetectorSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if detector is not None:
            app.state.detector = detector
        else:
            if det_settings.mode != "demo":
                _prepare_weights(det_settings, weights_source)
            try:
                app.state.detector = build_detector(det_settings)
            except DetectorUnavailableError:
                log.exception("INFERENCE_MODE=yolo but the model could not be loaded")
                raise
        app.state.load_warnings = list(det_settings.load_warnings)
        if getattr(app.state.detector, "mode", None) == "yolo":
            try:
                app.state.detector.warmup()
            except Exception:
                log.warning("YOLO warmup pass failed; continuing", exc_info=True)
        if svc.api_key is None and not svc.allow_unauthenticated:
            log.warning("INFERENCE_API_KEY is not set: all detect requests will be refused")
        log.info("Inference service ready: %s", app.state.detector.describe())
        yield

    app = FastAPI(title="RunwayAI Inference Service", version=__version__, lifespan=lifespan)
    if svc.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=svc.cors_origins, allow_methods=["GET", "POST"],
                           allow_headers=["*"])

    def require_key(
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        if svc.api_key is None:
            if svc.allow_unauthenticated:
                return
            raise HTTPException(503, "Inference API key is not configured on the server")
        supplied = x_api_key
        if not supplied and authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:]
        if not supplied or not hmac.compare_digest(supplied.encode(), svc.api_key.encode()):
            raise HTTPException(401, "Invalid or missing API key")

    preprocess_cfg = PreprocessConfig(max_side_px=svc.max_side_px, apply_clahe=svc.apply_clahe)

    def _detect(request: Request, data: bytes, return_annotated: bool) -> DetectionResult:
        try:
            return run_detection(
                data, request.app.state.detector, preprocess_cfg,
                return_annotated=return_annotated, warnings=request.app.state.load_warnings,
            )
        except ImageValidationError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/health")
    def health(request: Request) -> dict:
        d = request.app.state.detector
        return {
            "status": "ok",
            "service_version": __version__,
            "inference_mode": d.mode,
            "model_version": d.model_version,
            "demo": d.mode == "demo",
        }

    @app.get("/v1/model", dependencies=[Depends(require_key)])
    def model_info(request: Request) -> dict:
        return {**request.app.state.detector.describe(), "warnings": request.app.state.load_warnings}

    # Sync handlers: FastAPI runs them in a worker thread, so CPU-bound
    # inference does not block the event loop.
    @app.post("/v1/detect", response_model=DetectionResult, dependencies=[Depends(require_key)])
    def detect(body: DetectRequest, request: Request) -> DetectionResult:
        try:
            data = fetch_image(
                body.image_url, patterns=svc.allowed_image_hosts, allow_http=svc.allow_http_urls,
                max_bytes=svc.max_image_bytes, timeout_s=svc.fetch_timeout_s,
            )
        except ImageFetchError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        return _detect(request, data, body.return_annotated)

    @app.post("/v1/detect/upload", response_model=DetectionResult, dependencies=[Depends(require_key)])
    def detect_upload(
        request: Request,
        file: UploadFile = File(...),
        return_annotated: bool = Form(False),
    ) -> DetectionResult:
        data = file.file.read(svc.max_image_bytes + 1)
        if len(data) > svc.max_image_bytes:
            raise HTTPException(413, "image exceeds size limit")
        return _detect(request, data, return_annotated)

    @app.post("/v1/compare", dependencies=[Depends(require_key)])
    def compare(body: CompareRequest) -> dict:
        try:
            baseline_bytes = fetch_image(
                body.baseline_image_url, patterns=svc.allowed_image_hosts, allow_http=svc.allow_http_urls,
                max_bytes=svc.max_image_bytes, timeout_s=svc.fetch_timeout_s,
            )
            current_bytes = fetch_image(
                body.current_image_url, patterns=svc.allowed_image_hosts, allow_http=svc.allow_http_urls,
                max_bytes=svc.max_image_bytes, timeout_s=svc.fetch_timeout_s,
            )
        except ImageFetchError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        try:
            return compare_images(
                baseline_bytes,
                current_bytes,
                baseline_boxes=[b.model_dump() for b in body.baseline_boxes],
                method=body.method,
            )
        except ImageValidationError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
