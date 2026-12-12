"""Shared helpers for RunwayAI backend tests."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

import jwt

TEST_JWT_SECRET = "test-supabase-jwt-secret-must-be-at-least-32-bytes"


def make_supabase_jwt(
    user_id: str,
    email: str = "inspector@runwayai.test",
    role: str = "inspector",
    full_name: str = "Test Inspector",
) -> str:
    now = int(datetime.now(timezone.utc).timestamp())
    payload = {
        "sub": user_id,
        "email": email,
        "aud": "authenticated",
        "exp": now + 3600,
        "iat": now,
        "user_metadata": {"role": role, "full_name": full_name},
    }
    return jwt.encode(payload, TEST_JWT_SECRET, algorithm="HS256")


class InMemorySupabaseGateway:
    """In-memory test double mirroring SupabaseGateway behavior."""

    def __init__(self) -> None:
        self.profiles: Dict[str, Dict[str, Any]] = {}
        self.airports: Dict[str, Dict[str, Any]] = {}
        self.runways: Dict[str, Dict[str, Any]] = {}
        self.inspections: Dict[str, Dict[str, Any]] = {}
        self.images: Dict[str, Dict[str, Any]] = {}
        self.deleted_objects: List[tuple[str, str]] = []
        self.defects: Dict[str, Dict[str, Any]] = {}
        self.uploaded_objects: Dict[tuple[str, str], bytes] = {}
        self.severity_criteria: Dict[str, Dict[str, Any]] = {}
        self.comparisons: Dict[str, Dict[str, Any]] = {}
        self.reports: Dict[str, Dict[str, Any]] = {}
        self.defect_updates = 0
        # Phase 10 readiness probe: table name -> error message (None = reachable).
        self.table_probe_errors: Dict[str, Optional[str]] = {}

    async def probe_tables(self, tables: List[str], timeout_s: float = 5.0) -> Dict[str, Optional[str]]:
        return {t: self.table_probe_errors.get(t) for t in tables}

    async def get_profile(self, user_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        return self.profiles.get(user_id)

    async def list_profiles(self, _user_token: str) -> List[Dict[str, Any]]:
        return list(self.profiles.values())

    async def update_profile(self, user_id: str, full_name: str, _user_token: str) -> Dict[str, Any]:
        profile = self.profiles[user_id]
        profile["full_name"] = full_name
        return profile

    async def update_profile_role(self, user_id: str, role: str, _user_token: str) -> Optional[Dict[str, Any]]:
        profile = self.profiles.get(user_id)
        if not profile:
            return None
        profile["role"] = role
        return profile

    async def list_airports(self, _user_token: str) -> List[Dict[str, Any]]:
        return list(self.airports.values())

    async def get_airport(self, airport_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        return self.airports.get(airport_id)

    async def find_airport_by_name(self, airport_name: str, _user_token: str) -> Optional[Dict[str, Any]]:
        target = airport_name.strip().lower()
        return next((a for a in self.airports.values() if a["airport_name"].lower() == target), None)

    async def create_airport(self, payload: Dict[str, Any], _user_token: str) -> Dict[str, Any]:
        row = {
            "id": str(uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        self.airports[row["id"]] = row
        return row

    async def update_airport(
        self, airport_id: str, payload: Dict[str, Any], _user_token: str
    ) -> Optional[Dict[str, Any]]:
        row = self.airports.get(airport_id)
        if not row:
            return None
        row.update(payload)
        return row

    async def delete_airport(self, airport_id: str, _user_token: str) -> None:
        self.airports.pop(airport_id, None)
        for rw_id in [k for k, v in self.runways.items() if v["airport_id"] == airport_id]:
            self.runways.pop(rw_id, None)

    async def list_runways(self, airport_id: str, _user_token: str) -> List[Dict[str, Any]]:
        return [r for r in self.runways.values() if r["airport_id"] == airport_id]

    async def get_runway(self, airport_id: str, runway_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        row = self.runways.get(runway_id)
        if not row or row["airport_id"] != airport_id:
            return None
        return row

    async def find_runway(
        self, airport_id: str, runway_identifier: str, _user_token: str
    ) -> Optional[Dict[str, Any]]:
        target = runway_identifier.strip().upper()
        return next(
            (
                r
                for r in self.runways.values()
                if r["airport_id"] == airport_id and r["runway_identifier"].upper() == target
            ),
            None,
        )

    async def create_runway(self, payload: Dict[str, Any], _user_token: str) -> Dict[str, Any]:
        row = {
            "id": str(uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        self.runways[row["id"]] = row
        return row

    async def update_runway(
        self, airport_id: str, runway_id: str, payload: Dict[str, Any], _user_token: str
    ) -> Optional[Dict[str, Any]]:
        row = await self.get_runway(airport_id, runway_id, _user_token)
        if not row:
            return None
        row.update(payload)
        return row

    async def delete_runway(self, airport_id: str, runway_id: str, _user_token: str) -> None:
        row = await self.get_runway(airport_id, runway_id, _user_token)
        if row:
            self.runways.pop(runway_id, None)

    def _hydrate_inspection(self, row: Dict[str, Any]) -> Dict[str, Any]:
        airport = self.airports.get(row["airport_id"])
        runway = self.runways.get(row["runway_id"])
        imgs = [img for img in self.images.values() if img["inspection_id"] == row["id"]]
        return {
            **row,
            "airports": airport,
            "runways": runway,
            "inspection_images": imgs,
            "defects": [d for d in self.defects.values() if d["inspection_id"] == row["id"]],
        }

    async def list_inspections(
        self,
        _user_token: str,
        *,
        user_id: Optional[str] = None,
        airport_id: Optional[str] = None,
        runway_id: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        rows = [self._hydrate_inspection(r) for r in self.inspections.values()]
        if user_id:
            rows = [r for r in rows if r["user_id"] == user_id]
        if airport_id:
            rows = [r for r in rows if r["airport_id"] == airport_id]
        if runway_id:
            rows = [r for r in rows if r["runway_id"] == runway_id]
        if status:
            rows = [r for r in rows if r["status"] == status]
        if date_from:
            rows = [r for r in rows if r["inspection_date"] >= date_from]
        if date_to:
            rows = [r for r in rows if r["inspection_date"] <= date_to]
        rows.sort(key=lambda r: (r["inspection_date"], r.get("created_at") or ""), reverse=True)
        if limit is not None:
            return rows[offset : offset + limit]
        if offset:
            return rows[offset:]
        return rows

    async def get_inspection(self, inspection_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        row = self.inspections.get(inspection_id)
        return self._hydrate_inspection(row) if row else None

    async def create_inspection(self, payload: Dict[str, Any], _user_token: str) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        row = {
            "id": str(uuid4()),
            "created_at": now,
            "updated_at": now,
            **payload,
        }
        self.inspections[row["id"]] = row
        return row

    async def update_inspection(
        self, inspection_id: str, payload: Dict[str, Any], _user_token: str
    ) -> Optional[Dict[str, Any]]:
        row = self.inspections.get(inspection_id)
        if not row:
            return None
        row.update(payload)
        row["updated_at"] = datetime.now(timezone.utc).isoformat()
        return row

    async def delete_inspection(self, inspection_id: str, _user_token: str) -> None:
        self.inspections.pop(inspection_id, None)
        for img_id in [k for k, v in self.images.items() if v["inspection_id"] == inspection_id]:
            self.images.pop(img_id, None)

    async def register_inspection_image(self, payload: Dict[str, Any], _user_token: str) -> Dict[str, Any]:
        row = {
            "id": str(uuid4()),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        self.images[row["id"]] = row
        return row

    async def delete_inspection_image(self, image_id: str, _user_token: str) -> None:
        self.images.pop(image_id, None)

    async def create_signed_url(
        self, bucket: str, object_path: str, **_kwargs: Any
    ) -> Optional[str]:
        return f"https://example.supabase.co/storage/v1/object/sign/{bucket}/{object_path}?token=test"

    async def delete_storage_object(
        self, bucket: str, object_path: str, _user_token: Optional[str] = None
    ) -> None:
        self.deleted_objects.append((bucket, object_path))

    async def update_inspection_image(
        self, image_id: str, payload: Dict[str, Any], _user_token: str
    ) -> Optional[Dict[str, Any]]:
        row = self.images.get(image_id)
        if row is not None:
            row.update(payload)
        return row

    async def replace_image_defects(
        self, image_id: str, rows: List[Dict[str, Any]], _user_token: str
    ) -> List[Dict[str, Any]]:
        for key in [k for k, v in self.defects.items()
                    if v["image_id"] == image_id and v.get("detection_source") != "manual"]:
            self.defects.pop(key)
        return [self._insert(r) for r in rows]

    @staticmethod
    def _check_constraints(r: Dict[str, Any]) -> None:
        # Mirror the 0003 + 0004 migration CHECK constraints.
        src = r.get("detection_source", "model")
        assert not (r["is_demo"] and r["confidence_score"] is not None)
        assert src in {"model", "demo", "manual"}
        assert r["is_demo"] == (src == "demo")
        assert src != "manual" or (r["confidence_score"] is None and r.get("model_version") is None)
        assert r.get("review_status", "pending") in {"pending", "confirmed", "false_positive"}
        assert src != "manual" or r.get("review_status") == "confirmed"
        # 0005 (Phase 5 severity)
        sev = r.get("severity", "unassessed")
        assert sev in {"critical", "high", "medium", "low", "unassessed"}
        assert (sev == "unassessed") == (r.get("severity_source") is None)
        assert r.get("severity_source") in {None, "rules", "inspector"}
        if r.get("severity_source") == "inspector":
            assert r.get("severity_override_by") and (r.get("severity_override_note") or "").strip()
        assert r.get("review_status", "pending") != "false_positive" or sev == "unassessed"
        assert not r.get("is_verified_criteria") or sev != "unassessed"
        score = r.get("severity_score")
        assert score is None or 0 <= score <= 100

    def _insert(self, r: Dict[str, Any]) -> Dict[str, Any]:
        self._check_constraints(r)
        row = {"id": str(uuid4()), "created_at": datetime.now(timezone.utc).isoformat(),
               "review_status": "pending", "reviewed_by": None, "reviewed_at": None, "review_note": None, **r}
        self.defects[row["id"]] = row
        return row

    async def get_defect(self, defect_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        return self.defects.get(defect_id)

    async def update_defect(self, defect_id: str, payload: Dict[str, Any], _user_token: str):
        row = self.defects.get(defect_id)
        if row is None:
            return None
        candidate = {**row, **payload}
        self._check_constraints(candidate)
        self.defect_updates += 1
        row.update(payload)
        return row

    async def insert_defect(self, row: Dict[str, Any], _user_token: str) -> Dict[str, Any]:
        return self._insert(row)

    async def delete_defect(self, defect_id: str, _user_token: str) -> None:
        self.defects.pop(defect_id, None)

    async def list_defects_for_quality(
        self, _user_token: str, *, inspection_id: Optional[str] = None, include_demo: bool = False,
        limit: int = 10000,
    ) -> List[Dict[str, Any]]:
        rows = []
        for d in self.defects.values():
            if inspection_id and d["inspection_id"] != inspection_id:
                continue
            if not include_demo and d.get("detection_source") == "demo":
                continue
            img = self.images.get(d["image_id"]) or {}
            rows.append({**d, "inspection_images": {"model_version": img.get("model_version")}})
        return rows[:limit]

    async def list_defects_for_severity(
        self, _user_token: str, *, inspection_id: Optional[str] = None, airport_id: Optional[str] = None,
        runway_id: Optional[str] = None, date_from: Optional[str] = None, date_to: Optional[str] = None,
        include_demo: bool = False, limit: int = 10000,
    ) -> List[Dict[str, Any]]:
        rows = []
        for d in self.defects.values():
            insp = self.inspections.get(d["inspection_id"])
            if not insp:
                continue
            if inspection_id and d["inspection_id"] != inspection_id:
                continue
            if airport_id and insp["airport_id"] != airport_id:
                continue
            if runway_id and insp["runway_id"] != runway_id:
                continue
            if date_from and insp["inspection_date"] < date_from:
                continue
            if date_to and insp["inspection_date"] > date_to:
                continue
            if not include_demo and d.get("detection_source") == "demo":
                continue
            rows.append({**d, "inspections": {
                "inspection_date": insp["inspection_date"], "runway_section": insp["runway_section"],
                "airport_id": insp["airport_id"], "runway_id": insp["runway_id"],
                "airports": self.airports.get(insp["airport_id"]),
                "runways": self.runways.get(insp["runway_id"]),
            }})
        return rows[:limit]

    async def get_severity_criteria(self, airport_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        return self.severity_criteria.get(airport_id)

    async def upsert_severity_criteria(self, row: Dict[str, Any], _user_token: str) -> Dict[str, Any]:
        assert (row["approval_reference"] is None) == (row["approved_at"] is None)
        now = datetime.now(timezone.utc).isoformat()
        existing = self.severity_criteria.get(row["airport_id"]) or {"id": str(uuid4()), "created_at": now}
        merged = {**existing, **row, "updated_at": now}
        self.severity_criteria[row["airport_id"]] = merged
        return merged

    async def delete_severity_criteria(self, airport_id: str, _user_token: str) -> None:
        self.severity_criteria.pop(airport_id, None)

    async def list_defect_history(
        self,
        _user_token: str,
        *,
        inspection_id: Optional[str] = None,
        airport_id: Optional[str] = None,
        runway_id: Optional[str] = None,
        defect_category: Optional[str] = None,
        severity: Optional[str] = None,
        review_status: Optional[str] = None,
        detection_source: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        include_demo: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[List[Dict[str, Any]], int]:
        rows: List[Dict[str, Any]] = []
        for d in self.defects.values():
            insp = self.inspections.get(d["inspection_id"])
            if not insp:
                continue
            if inspection_id and d["inspection_id"] != inspection_id:
                continue
            if airport_id and insp["airport_id"] != airport_id:
                continue
            if runway_id and insp["runway_id"] != runway_id:
                continue
            if defect_category and d.get("defect_category") != defect_category:
                continue
            if severity and d.get("severity") != severity:
                continue
            if review_status and d.get("review_status") != review_status:
                continue
            if detection_source:
                if d.get("detection_source") != detection_source:
                    continue
            elif not include_demo and d.get("detection_source") == "demo":
                continue
            if date_from and insp["inspection_date"] < date_from:
                continue
            if date_to and insp["inspection_date"] > date_to:
                continue
            rows.append(
                {
                    **d,
                    "inspections": {
                        "id": insp["id"],
                        "inspection_date": insp["inspection_date"],
                        "runway_section": insp["runway_section"],
                        "airport_id": insp["airport_id"],
                        "runway_id": insp["runway_id"],
                        "airports": self.airports.get(insp["airport_id"]),
                        "runways": self.runways.get(insp["runway_id"]),
                    },
                }
            )
        rows.sort(key=lambda r: (r.get("created_at") or "", r["id"]), reverse=True)
        total = len(rows)
        return rows[offset : offset + limit], total

    async def get_defect_with_context(self, defect_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        d = self.defects.get(defect_id)
        if not d:
            return None
        insp = self.inspections.get(d["inspection_id"])
        if not insp:
            return None
        return {
            **d,
            "inspections": {
                "id": insp["id"],
                "inspection_date": insp["inspection_date"],
                "runway_section": insp["runway_section"],
                "airport_id": insp["airport_id"],
                "runway_id": insp["runway_id"],
                "airports": self.airports.get(insp["airport_id"]),
                "runways": self.runways.get(insp["runway_id"]),
            },
        }

    async def list_reports_for_inspection(self, inspection_id: str, _user_token: str) -> List[Dict[str, Any]]:
        return [r for r in self.reports.values() if r["inspection_id"] == inspection_id]

    async def list_comparisons(
        self, _user_token: str, *, inspection_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        rows = list(self.comparisons.values())
        if inspection_id:
            rows = [
                r
                for r in rows
                if r["previous_inspection_id"] == inspection_id
                or r["current_inspection_id"] == inspection_id
            ]
        return rows

    async def get_comparison(self, comparison_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        return self.comparisons.get(comparison_id)

    async def upsert_comparison(self, row: Dict[str, Any], _user_token: str) -> Dict[str, Any]:
        existing = next(
            (
                c
                for c in self.comparisons.values()
                if c["previous_inspection_id"] == row["previous_inspection_id"]
                and c["current_inspection_id"] == row["current_inspection_id"]
            ),
            None,
        )
        now = datetime.now(timezone.utc).isoformat()
        if existing:
            existing.update({**row, "created_at": existing["created_at"]})
            return existing
        rec = {"id": str(uuid4()), "created_at": now, **row}
        self.comparisons[rec["id"]] = rec
        return rec

    async def delete_comparison(self, comparison_id: str, _user_token: str) -> None:
        self.comparisons.pop(comparison_id, None)

    def _hydrate_report(self, row: Dict[str, Any]) -> Dict[str, Any]:
        insp = self.inspections.get(row["inspection_id"])
        return {**row, "inspections": self._hydrate_inspection(insp) if insp else {}}

    async def list_reports(
        self, _user_token: str, *, inspection_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        rows = [self._hydrate_report(r) for r in self.reports.values()]
        if inspection_id:
            rows = [r for r in rows if r["inspection_id"] == inspection_id]
        return rows

    async def get_report(self, report_id: str, _user_token: str) -> Optional[Dict[str, Any]]:
        row = self.reports.get(report_id)
        return self._hydrate_report(row) if row else None

    async def insert_report(self, row: Dict[str, Any], _user_token: str) -> Dict[str, Any]:
        rec = {
            "id": row.get("id") or str(uuid4()),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            **row,
        }
        self.reports[rec["id"]] = rec
        return rec

    async def delete_report(self, report_id: str, _user_token: str) -> None:
        self.reports.pop(report_id, None)

    async def upload_storage_object(
        self, bucket: str, object_path: str, content: bytes, content_type: str, _user_token: Optional[str] = None
    ) -> None:
        self.uploaded_objects[(bucket, object_path)] = content


class FakeInferenceClient:
    """Stands in for InferenceClient; returns a canned service response."""

    def __init__(self, mode: str = "demo") -> None:
        self.mode = mode
        self.calls: List[str] = []
        self.error: Optional[Exception] = None
        self.extra_detections: List[Dict[str, Any]] = []
        self.compare_response: Optional[Dict[str, Any]] = None
        self.configured: bool = True
        self.health_error: Optional[Exception] = None
        self.model_version: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        return self.configured

    async def health(self, timeout_s: float = 8.0) -> Dict[str, Any]:
        if self.health_error is not None:
            raise self.health_error
        return {
            "status": "ok",
            "service_version": "test",
            "inference_mode": self.mode,
            "model_version": self.model_version,
            "demo": self.mode == "demo",
        }

    async def compare(
        self,
        _baseline_image_url: str,
        _current_image_url: str,
        *,
        baseline_boxes: Optional[List[Dict[str, Any]]] = None,
        method: str = "auto",
    ) -> Dict[str, Any]:
        if self.compare_response is not None:
            return self.compare_response
        return {
            "method": "orb" if method == "auto" else method,
            "alignment_status": "aligned",
            "keypoints_baseline": 180,
            "keypoints_current": 190,
            "good_matches": 48,
            "inlier_count": 32,
            "inlier_ratio": 0.6667,
            "reprojection_error_px": 1.2,
            "luminance_delta": 6.5,
            "projected_boxes": baseline_boxes or [],
            "warnings": [],
            "uncertainty_notice": "Geometric alignment succeeded under RANSAC.",
        }

    async def detect(self, image_url: str, *, return_annotated: bool = True) -> Dict[str, Any]:
        self.calls.append(image_url)
        if self.error:
            raise self.error
        demo = self.mode == "demo"
        bbox = {"x1": 10, "y1": 20, "x2": 110, "y2": 220, "x1_norm": 0.005, "y1_norm": 0.0185,
                "x2_norm": 0.057, "y2_norm": 0.2037}
        return {
            "inference_mode": self.mode,
            "model_version": "demo-heuristic-v1" if demo else "runway-yolo11n-640-20261207-1830",
            "demo_notice": "DEMO MODE" if demo else None,
            "image": {"width_px": 1920, "height_px": 1080, "original_format": "jpeg",
                      "exif_orientation_applied": False, "sha256": "abc"},
            "detections": [
                {"category": "surface_crack", "class_name": "demo_elongated_dark_region" if demo else "surface_crack",
                 "confidence": None if demo else 0.81, "bbox": bbox, "area_px": 20000, "area_ratio": 0.0096,
                 "is_demo": demo},
                {"category": "not_a_category", "class_name": "x", "confidence": None, "bbox": bbox,
                 "area_px": 1, "area_ratio": 0.0, "is_demo": demo},
                *self.extra_detections,
            ],
            "warnings": [],
            "timing_ms": {"total": 12.0},
            "detector_params": {"inference_mode": self.mode, "tile_size": 0},
            "annotated_image_jpeg_base64": "/9j/AAAA",
        }
