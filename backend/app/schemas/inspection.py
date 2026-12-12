"""Schemas for airports, runways, inspections, and image uploads."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from app.schemas.detection import DefectOut


InspectionStatus = Literal["draft", "uploaded", "analyzing", "analyzed", "failed"]


class AirportCreate(BaseModel):
    airport_name: str = Field(..., min_length=2, max_length=160)
    airport_code: Optional[str] = Field(default=None, min_length=3, max_length=10)
    location: Optional[str] = Field(default=None, max_length=160)


class AirportUpdate(BaseModel):
    airport_name: Optional[str] = Field(default=None, min_length=2, max_length=160)
    airport_code: Optional[str] = Field(default=None, max_length=10)
    location: Optional[str] = Field(default=None, max_length=160)


class AirportOut(BaseModel):
    id: str
    airport_name: str
    airport_code: Optional[str] = None
    location: Optional[str] = None
    created_by: Optional[str] = None
    created_at: Optional[datetime] = None


class RunwayCreate(BaseModel):
    runway_identifier: str = Field(..., min_length=1, max_length=32)
    runway_length: Optional[float] = Field(default=None, gt=0)
    runway_width: Optional[float] = Field(default=None, gt=0)


class RunwayUpdate(BaseModel):
    runway_identifier: Optional[str] = Field(default=None, min_length=1, max_length=32)
    runway_length: Optional[float] = Field(default=None, gt=0)
    runway_width: Optional[float] = Field(default=None, gt=0)


class RunwayOut(BaseModel):
    id: str
    airport_id: str
    runway_identifier: str
    runway_length: Optional[float] = None
    runway_width: Optional[float] = None
    created_at: Optional[datetime] = None


class AirportDetailOut(AirportOut):
    runways: List[RunwayOut] = Field(default_factory=list)


class InspectionCreate(BaseModel):
    airport_id: Optional[str] = None
    runway_id: Optional[str] = None
    airport_name: Optional[str] = Field(default=None, min_length=2, max_length=160)
    airport_code: Optional[str] = Field(default=None, max_length=10)
    runway_identifier: Optional[str] = Field(default=None, min_length=1, max_length=32)
    inspection_date: date
    runway_section: str = Field(..., min_length=1, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def validate_airport_and_runway_inputs(self) -> "InspectionCreate":
        has_ids = bool(self.airport_id and self.runway_id)
        has_airport_id_new_runway = bool(self.airport_id and self.runway_identifier)
        has_names = bool(self.airport_name and self.runway_identifier)
        if not (has_ids or has_airport_id_new_runway or has_names):
            raise ValueError(
                "Provide either (airport_id and runway_id), (airport_id and runway_identifier), "
                "or (airport_name and runway_identifier)."
            )
        return self


class InspectionUpdate(BaseModel):
    inspection_date: Optional[date] = None
    runway_section: Optional[str] = Field(default=None, min_length=1, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=2000)
    status: Optional[InspectionStatus] = None


class InspectionImageRegister(BaseModel):
    storage_path: str = Field(..., min_length=5, max_length=512)
    original_filename: str = Field(..., min_length=1, max_length=255)
    content_type: str = Field(..., min_length=3, max_length=80)
    file_size_bytes: int = Field(..., gt=0)
    width_px: Optional[int] = Field(default=None, gt=0)
    height_px: Optional[int] = Field(default=None, gt=0)


class InspectionImageOut(BaseModel):
    id: str
    inspection_id: str
    original_image_path: str
    annotated_image_path: Optional[str] = None
    original_filename: str
    content_type: str
    file_size_bytes: int
    width_px: Optional[int] = None
    height_px: Optional[int] = None
    inference_mode: Optional[str] = None
    model_version: Optional[str] = None
    uploaded_at: Optional[datetime] = None
    analyzed_at: Optional[datetime] = None
    analysis_params: Optional[Dict[str, Any]] = None
    original_signed_url: Optional[str] = None
    annotated_signed_url: Optional[str] = None
    signed_url_expires_at: Optional[datetime] = None
    defects: List[DefectOut] = Field(default_factory=list)


class ImageSignedUrlsOut(BaseModel):
    inspection_id: str
    image_id: str
    original_signed_url: Optional[str] = None
    annotated_signed_url: Optional[str] = None
    expires_in: int
    expires_at: datetime


class InspectionOut(BaseModel):
    id: str
    user_id: str
    airport_id: str
    runway_id: str
    airport_name: Optional[str] = None
    airport_code: Optional[str] = None
    runway_identifier: Optional[str] = None
    inspection_date: date
    runway_section: str
    notes: Optional[str] = None
    status: InspectionStatus
    image_count: int = 0
    defect_count: int = 0
    critical_high_count: int = 0
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class InspectionDetailOut(InspectionOut):
    images: List[InspectionImageOut] = Field(default_factory=list)


class ReadinessCheck(BaseModel):
    name: str
    status: Literal["pass", "warn", "fail"]
    detail: str


class InferenceServiceStatus(BaseModel):
    inference_mode: Optional[str] = None
    model_version: Optional[str] = None
    service_version: Optional[str] = None
    demo: bool = False


class ReadinessOut(BaseModel):
    status: Literal["ready", "degraded", "not_ready"]
    environment: str
    ai_inference_mode: str
    inference_service: Optional[InferenceServiceStatus] = None
    checks: List[ReadinessCheck]
    timestamp: datetime


class HealthOut(BaseModel):
    status: str
    app_name: str
    environment: str
    deployment_platform: str
    supabase_configured: bool
    ai_inference_mode: str
    ai_inference_configured: bool = False
    timestamp: datetime
