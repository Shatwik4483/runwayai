"""Async Supabase REST (PostgREST) & Storage gateway built on httpx."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx

from app.core.config import Settings
from app.core.exceptions import UpstreamError


DEFECT_COLUMNS = (
    "id,inspection_id,image_id,defect_category,class_name,confidence_score,bounding_box,severity,"
    "measured_dimensions,is_verified_criteria,severity_rationale,is_demo,model_version,"
    "detection_source,review_status,reviewed_by,reviewed_at,review_note,created_at,"
    "severity_score,severity_factors,severity_criteria_version,severity_source,severity_assessed_at,"
    "severity_override_by,severity_override_note"
)

SEVERITY_CRITERIA_COLUMNS = (
    "id,airport_id,criteria,version,approval_reference,approved_by,approved_at,created_by,created_at,updated_at"
)


class SupabaseGateway:
    """Thin async client for Supabase PostgREST and Storage REST APIs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.supabase_url.rstrip("/")

    def _require_configured(self) -> None:
        if not self.base_url or not (
            self.settings.supabase_anon_key or self.settings.supabase_service_role_key
        ):
            raise UpstreamError(
                "Supabase is not configured. Set SUPABASE_URL and SUPABASE_ANON_KEY/SUPABASE_SERVICE_ROLE_KEY.",
                status_code=503,
            )

    def _rest_headers(self, user_token: Optional[str] = None, prefer: Optional[str] = None) -> Dict[str, str]:
        self._require_configured()
        api_key = self.settings.supabase_anon_key or self.settings.supabase_service_role_key
        bearer = user_token or self.settings.supabase_service_role_key or api_key
        headers = {
            "apikey": api_key,
            "Authorization": f"Bearer {bearer}",
            "Content-Type": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        return headers

    def _storage_headers(self, user_token: Optional[str] = None) -> Dict[str, str]:
        self._require_configured()
        bearer = self.settings.supabase_service_role_key or user_token or self.settings.supabase_anon_key
        api_key = self.settings.supabase_service_role_key or self.settings.supabase_anon_key
        return {
            "apikey": api_key,
            "Authorization": f"Bearer {bearer}",
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        headers: Dict[str, str],
        params: Optional[Dict[str, str]] = None,
        json_body: Any = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.request(method, url, headers=headers, params=params, json=json_body)

        if resp.status_code >= 400:
            detail = resp.text
            try:
                parsed = resp.json()
                detail = parsed.get("message") or parsed.get("error") or parsed.get("hint") or detail
            except Exception:
                pass
            raise UpstreamError(f"Supabase error ({resp.status_code}): {detail}", status_code=resp.status_code)

        if not resp.content:
            return None
        return resp.json()

    # ------------------------------------------------------------------
    # Readiness (Phase 10)
    # ------------------------------------------------------------------
    async def probe_tables(self, tables: List[str], timeout_s: float = 5.0) -> Dict[str, Optional[str]]:
        """Check that each table answers a 1-row PostgREST select with the anon key.

        Returns ``{table: None}`` when reachable, else ``{table: "<error>"}``. RLS may
        hide every row; an empty 200 answer still proves the project is up and the
        migration that created the table was applied. The query also counts as
        database activity, which keeps a Supabase Free project from pausing.
        """
        self._require_configured()
        api_key = self.settings.supabase_anon_key or self.settings.supabase_service_role_key
        headers = {"apikey": api_key, "Authorization": f"Bearer {api_key}"}
        results: Dict[str, Optional[str]] = {}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            for table in tables:
                try:
                    resp = await client.get(
                        f"{self.base_url}/rest/v1/{table}",
                        headers=headers,
                        params={"select": "id", "limit": "1"},
                    )
                except httpx.HTTPError as exc:
                    results[table] = f"unreachable ({exc.__class__.__name__})"
                    continue
                if resp.status_code >= 400:
                    detail = ""
                    try:
                        detail = resp.json().get("message") or ""
                    except Exception:
                        pass
                    results[table] = f"HTTP {resp.status_code} {detail}".strip()
                else:
                    results[table] = None
        return results

    # ------------------------------------------------------------------
    # Profiles
    # ------------------------------------------------------------------
    async def get_profile(self, user_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/profiles",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{user_id}", "select": "id,full_name,email,role,created_at"},
        )
        return rows[0] if rows else None

    async def list_profiles(self, user_token: str) -> List[Dict[str, Any]]:
        return await self._request(
            "GET",
            "/rest/v1/profiles",
            headers=self._rest_headers(user_token),
            params={"select": "id,full_name,email,role,created_at", "order": "created_at.asc"},
        )

    async def update_profile(self, user_id: str, full_name: str, user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "PATCH",
            "/rest/v1/profiles",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"id": f"eq.{user_id}", "select": "id,full_name,email,role,created_at"},
            json_body={"full_name": full_name},
        )
        if not rows:
            raise UpstreamError("Profile update returned no record", status_code=404)
        return rows[0]

    async def update_profile_role(self, user_id: str, role: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "PATCH",
            "/rest/v1/profiles",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"id": f"eq.{user_id}", "select": "id,full_name,email,role,created_at"},
            json_body={"role": role},
        )
        return rows[0] if rows else None

    # ------------------------------------------------------------------
    # Airports & Runways
    # ------------------------------------------------------------------
    async def list_airports(self, user_token: str) -> List[Dict[str, Any]]:
        return await self._request(
            "GET",
            "/rest/v1/airports",
            headers=self._rest_headers(user_token),
            params={"select": "id,airport_name,airport_code,location,created_by,created_at", "order": "airport_name.asc"},
        )

    async def get_airport(self, airport_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/airports",
            headers=self._rest_headers(user_token),
            params={
                "id": f"eq.{airport_id}",
                "select": "id,airport_name,airport_code,location,created_by,created_at",
                "limit": "1",
            },
        )
        return rows[0] if rows else None

    async def find_airport_by_name(self, airport_name: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/airports",
            headers=self._rest_headers(user_token),
            params={
                "airport_name": f"ilike.{airport_name.strip()}",
                "select": "id,airport_name,airport_code,location,created_by,created_at",
                "limit": "1",
            },
        )
        return rows[0] if rows else None

    async def create_airport(self, payload: Dict[str, Any], user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "POST",
            "/rest/v1/airports",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            json_body=payload,
        )
        return rows[0]

    async def update_airport(
        self, airport_id: str, payload: Dict[str, Any], user_token: str
    ) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "PATCH",
            "/rest/v1/airports",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"id": f"eq.{airport_id}", "select": "id,airport_name,airport_code,location,created_by,created_at"},
            json_body=payload,
        )
        return rows[0] if rows else None

    async def delete_airport(self, airport_id: str, user_token: str) -> None:
        await self._request(
            "DELETE",
            "/rest/v1/airports",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{airport_id}"},
        )

    async def list_runways(self, airport_id: str, user_token: str) -> List[Dict[str, Any]]:
        return await self._request(
            "GET",
            "/rest/v1/runways",
            headers=self._rest_headers(user_token),
            params={
                "airport_id": f"eq.{airport_id}",
                "select": "id,airport_id,runway_identifier,runway_length,runway_width,created_at",
                "order": "runway_identifier.asc",
            },
        )

    async def get_runway(self, airport_id: str, runway_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/runways",
            headers=self._rest_headers(user_token),
            params={
                "id": f"eq.{runway_id}",
                "airport_id": f"eq.{airport_id}",
                "select": "id,airport_id,runway_identifier,runway_length,runway_width,created_at",
                "limit": "1",
            },
        )
        return rows[0] if rows else None

    async def find_runway(self, airport_id: str, runway_identifier: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/runways",
            headers=self._rest_headers(user_token),
            params={
                "airport_id": f"eq.{airport_id}",
                "runway_identifier": f"eq.{runway_identifier.strip()}",
                "select": "id,airport_id,runway_identifier,runway_length,runway_width,created_at",
                "limit": "1",
            },
        )
        return rows[0] if rows else None

    async def create_runway(self, payload: Dict[str, Any], user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "POST",
            "/rest/v1/runways",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            json_body=payload,
        )
        return rows[0]

    async def update_runway(
        self, airport_id: str, runway_id: str, payload: Dict[str, Any], user_token: str
    ) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "PATCH",
            "/rest/v1/runways",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={
                "id": f"eq.{runway_id}",
                "airport_id": f"eq.{airport_id}",
                "select": "id,airport_id,runway_identifier,runway_length,runway_width,created_at",
            },
            json_body=payload,
        )
        return rows[0] if rows else None

    async def delete_runway(self, airport_id: str, runway_id: str, user_token: str) -> None:
        await self._request(
            "DELETE",
            "/rest/v1/runways",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{runway_id}", "airport_id": f"eq.{airport_id}"},
        )

    # ------------------------------------------------------------------
    # Inspections & Inspection Images
    # ------------------------------------------------------------------
    async def list_inspections(
        self,
        user_token: str,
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
        params: List[tuple[str, str]] = [
            (
                "select",
                "id,user_id,airport_id,runway_id,inspection_date,runway_section,notes,status,created_at,updated_at,"
                "airports(airport_name,airport_code),runways(runway_identifier),inspection_images(id),"
                "defects(id,severity,review_status)",
            ),
            ("order", "inspection_date.desc,created_at.desc"),
        ]
        if user_id:
            params.append(("user_id", f"eq.{user_id}"))
        if airport_id:
            params.append(("airport_id", f"eq.{airport_id}"))
        if runway_id:
            params.append(("runway_id", f"eq.{runway_id}"))
        if status:
            params.append(("status", f"eq.{status}"))
        if date_from:
            params.append(("inspection_date", f"gte.{date_from}"))
        if date_to:
            params.append(("inspection_date", f"lte.{date_to}"))
        if limit is not None:
            params.append(("limit", str(limit)))
        if offset:
            params.append(("offset", str(offset)))

        url = f"{self.base_url}/rest/v1/inspections"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=self._rest_headers(user_token), params=params)
        if resp.status_code >= 400:
            raise UpstreamError(f"Supabase error ({resp.status_code}): {resp.text}", status_code=resp.status_code)
        return resp.json()

    async def get_inspection(self, inspection_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/inspections",
            headers=self._rest_headers(user_token),
            params={
                "id": f"eq.{inspection_id}",
                "select": (
                    "id,user_id,airport_id,runway_id,inspection_date,runway_section,notes,status,created_at,updated_at,"
                    "airports(airport_name,airport_code),runways(runway_identifier),"
                    "inspection_images(id,inspection_id,original_image_path,annotated_image_path,original_filename,"
                    "content_type,file_size_bytes,width_px,height_px,inference_mode,model_version,uploaded_at,analyzed_at,"
                    "analysis_params),"
                    f"defects({DEFECT_COLUMNS})"
                ),
            },
        )
        return rows[0] if rows else None

    async def create_inspection(self, payload: Dict[str, Any], user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "POST",
            "/rest/v1/inspections",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            json_body=payload,
        )
        return rows[0]

    async def update_inspection(
        self, inspection_id: str, payload: Dict[str, Any], user_token: str
    ) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "PATCH",
            "/rest/v1/inspections",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"id": f"eq.{inspection_id}"},
            json_body=payload,
        )
        return rows[0] if rows else None

    async def delete_inspection(self, inspection_id: str, user_token: str) -> None:
        await self._request(
            "DELETE",
            "/rest/v1/inspections",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{inspection_id}"},
        )

    async def register_inspection_image(self, payload: Dict[str, Any], user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "POST",
            "/rest/v1/inspection_images",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            json_body=payload,
        )
        return rows[0]

    async def update_inspection_image(
        self, image_id: str, payload: Dict[str, Any], user_token: str
    ) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "PATCH",
            "/rest/v1/inspection_images",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"id": f"eq.{image_id}"},
            json_body=payload,
        )
        return rows[0] if rows else None

    # ------------------------------------------------------------------
    # Defects (AI detections)
    # ------------------------------------------------------------------
    async def replace_image_defects(
        self, image_id: str, rows: List[Dict[str, Any]], user_token: str
    ) -> List[Dict[str, Any]]:
        """Delete previous detector output for the image, then insert the new set.

        Manual (missed-defect) rows drawn by inspectors are kept: they describe
        the image, not a model run.
        """
        await self._request(
            "DELETE",
            "/rest/v1/defects",
            headers=self._rest_headers(user_token),
            params={"image_id": f"eq.{image_id}", "detection_source": "neq.manual"},
        )
        if not rows:
            return []
        return await self._request(
            "POST",
            "/rest/v1/defects",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"select": DEFECT_COLUMNS},
            json_body=rows,
        )

    async def get_defect(self, defect_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/defects",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{defect_id}", "select": DEFECT_COLUMNS},
        )
        return rows[0] if rows else None

    async def update_defect(
        self, defect_id: str, payload: Dict[str, Any], user_token: str
    ) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "PATCH",
            "/rest/v1/defects",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"id": f"eq.{defect_id}", "select": DEFECT_COLUMNS},
            json_body=payload,
        )
        return rows[0] if rows else None

    async def insert_defect(self, row: Dict[str, Any], user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "POST",
            "/rest/v1/defects",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"select": DEFECT_COLUMNS},
            json_body=row,
        )
        return rows[0]

    async def delete_defect(self, defect_id: str, user_token: str) -> None:
        await self._request(
            "DELETE",
            "/rest/v1/defects",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{defect_id}"},
        )

    async def list_defects_for_quality(
        self,
        user_token: str,
        *,
        inspection_id: Optional[str] = None,
        include_demo: bool = False,
        limit: int = 10000,
    ) -> List[Dict[str, Any]]:
        """Lightweight defect rows for review statistics (RLS decides visibility).

        The image's model_version is embedded so manual (missed) rows, which
        carry no model_version, can be attributed to the model that missed them.
        """
        params: Dict[str, str] = {
            "select": (
                "defect_category,detection_source,review_status,model_version,inspection_id,"
                "inspection_images(model_version)"
            ),
            "limit": str(limit),
        }
        if inspection_id:
            params["inspection_id"] = f"eq.{inspection_id}"
        if not include_demo:
            params["detection_source"] = "neq.demo"
        return await self._request("GET", "/rest/v1/defects", headers=self._rest_headers(user_token), params=params)

    async def list_defects_for_severity(
        self,
        user_token: str,
        *,
        inspection_id: Optional[str] = None,
        airport_id: Optional[str] = None,
        runway_id: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        include_demo: bool = False,
        limit: int = 10000,
    ) -> List[Dict[str, Any]]:
        """Defect rows with their inspection context for the severity dashboard (RLS decides visibility)."""
        params: List[tuple[str, str]] = [
            (
                "select",
                "id,inspection_id,image_id,defect_category,severity,severity_score,severity_source,"
                "severity_criteria_version,severity_rationale,is_verified_criteria,is_demo,detection_source,"
                "review_status,inspections!inner(inspection_date,runway_section,airport_id,runway_id,"
                "airports(airport_name,airport_code),runways(runway_identifier))",
            ),
            ("limit", str(limit)),
        ]
        if inspection_id:
            params.append(("inspection_id", f"eq.{inspection_id}"))
        if airport_id:
            params.append(("inspections.airport_id", f"eq.{airport_id}"))
        if runway_id:
            params.append(("inspections.runway_id", f"eq.{runway_id}"))
        if date_from:
            params.append(("inspections.inspection_date", f"gte.{date_from}"))
        if date_to:
            params.append(("inspections.inspection_date", f"lte.{date_to}"))
        if not include_demo:
            params.append(("detection_source", "neq.demo"))
        url = f"{self.base_url}/rest/v1/defects"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=self._rest_headers(user_token), params=params)
        if resp.status_code >= 400:
            raise UpstreamError(f"Supabase error ({resp.status_code}): {resp.text}", status_code=resp.status_code)
        return resp.json()

    async def list_defect_history(
        self,
        user_token: str,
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
        """Paginated persistent defect history with embedded inspection/airport/runway context."""
        params: List[tuple[str, str]] = [
            (
                "select",
                f"{DEFECT_COLUMNS},"
                "inspections!inner(id,inspection_date,runway_section,airport_id,runway_id,"
                "airports(airport_name,airport_code),runways(runway_identifier))",
            ),
            ("order", "created_at.desc,id.asc"),
            ("limit", str(limit)),
            ("offset", str(offset)),
        ]
        if inspection_id:
            params.append(("inspection_id", f"eq.{inspection_id}"))
        if airport_id:
            params.append(("inspections.airport_id", f"eq.{airport_id}"))
        if runway_id:
            params.append(("inspections.runway_id", f"eq.{runway_id}"))
        if defect_category:
            params.append(("defect_category", f"eq.{defect_category}"))
        if severity:
            params.append(("severity", f"eq.{severity}"))
        if review_status:
            params.append(("review_status", f"eq.{review_status}"))
        if detection_source:
            params.append(("detection_source", f"eq.{detection_source}"))
        elif not include_demo:
            params.append(("detection_source", "neq.demo"))
        if date_from:
            params.append(("inspections.inspection_date", f"gte.{date_from}"))
        if date_to:
            params.append(("inspections.inspection_date", f"lte.{date_to}"))

        url = f"{self.base_url}/rest/v1/defects"
        headers = self._rest_headers(user_token, prefer="count=exact")
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=headers, params=params)
        if resp.status_code >= 400:
            raise UpstreamError(f"Supabase error ({resp.status_code}): {resp.text}", status_code=resp.status_code)
        rows = resp.json()
        total = len(rows)
        content_range = resp.headers.get("Content-Range") or resp.headers.get("content-range") or ""
        if "/" in content_range:
            tail = content_range.split("/")[-1].strip()
            if tail.isdigit():
                total = int(tail)
        return rows, total

    async def get_defect_with_context(self, defect_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/defects",
            headers=self._rest_headers(user_token),
            params={
                "id": f"eq.{defect_id}",
                "select": (
                    f"{DEFECT_COLUMNS},"
                    "inspections!inner(id,inspection_date,runway_section,airport_id,runway_id,"
                    "airports(airport_name,airport_code),runways(runway_identifier))"
                ),
                "limit": "1",
            },
        )
        return rows[0] if rows else None

    async def list_reports_for_inspection(self, inspection_id: str, user_token: str) -> List[Dict[str, Any]]:
        return await self._request(
            "GET",
            "/rest/v1/reports",
            headers=self._rest_headers(user_token),
            params={"inspection_id": f"eq.{inspection_id}", "select": "id,report_storage_path"},
        )

    # ------------------------------------------------------------------
    # Historical Comparisons & Reports (Phase 8)
    # ------------------------------------------------------------------
    async def list_comparisons(
        self, user_token: str, *, inspection_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        params: List[tuple[str, str]] = [
            ("select", "id,previous_inspection_id,current_inspection_id,comparison_results,created_by,created_at"),
            ("order", "created_at.desc"),
        ]
        if inspection_id:
            params.append(("or", f"(previous_inspection_id.eq.{inspection_id},current_inspection_id.eq.{inspection_id})"))
        url = f"{self.base_url}/rest/v1/inspection_comparisons"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=self._rest_headers(user_token), params=params)
        if resp.status_code >= 400:
            raise UpstreamError(f"Supabase error ({resp.status_code}): {resp.text}", status_code=resp.status_code)
        return resp.json()

    async def get_comparison(self, comparison_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/inspection_comparisons",
            headers=self._rest_headers(user_token),
            params={
                "id": f"eq.{comparison_id}",
                "select": "id,previous_inspection_id,current_inspection_id,comparison_results,created_by,created_at",
                "limit": "1",
            },
        )
        return rows[0] if rows else None

    async def upsert_comparison(self, row: Dict[str, Any], user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "POST",
            "/rest/v1/inspection_comparisons",
            headers=self._rest_headers(user_token, prefer="return=representation,resolution=merge-duplicates"),
            params={
                "on_conflict": "previous_inspection_id,current_inspection_id",
                "select": "id,previous_inspection_id,current_inspection_id,comparison_results,created_by,created_at",
            },
            json_body=row,
        )
        return rows[0]

    async def delete_comparison(self, comparison_id: str, user_token: str) -> None:
        await self._request(
            "DELETE",
            "/rest/v1/inspection_comparisons",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{comparison_id}"},
        )

    async def list_reports(
        self, user_token: str, *, inspection_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        params: List[tuple[str, str]] = [
            (
                "select",
                "id,inspection_id,report_storage_path,generated_by,generated_at,"
                "inspections(id,user_id,inspection_date,runway_section,status,"
                "airports(airport_name,airport_code),runways(runway_identifier))",
            ),
            ("order", "generated_at.desc"),
        ]
        if inspection_id:
            params.append(("inspection_id", f"eq.{inspection_id}"))
        url = f"{self.base_url}/rest/v1/reports"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=self._rest_headers(user_token), params=params)
        if resp.status_code >= 400:
            raise UpstreamError(f"Supabase error ({resp.status_code}): {resp.text}", status_code=resp.status_code)
        return resp.json()

    async def get_report(self, report_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/reports",
            headers=self._rest_headers(user_token),
            params={
                "id": f"eq.{report_id}",
                "select": (
                    "id,inspection_id,report_storage_path,generated_by,generated_at,"
                    "inspections(id,user_id,inspection_date,runway_section,status,"
                    "airports(airport_name,airport_code),runways(runway_identifier))"
                ),
                "limit": "1",
            },
        )
        return rows[0] if rows else None

    async def insert_report(self, row: Dict[str, Any], user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "POST",
            "/rest/v1/reports",
            headers=self._rest_headers(user_token, prefer="return=representation"),
            params={"select": "id,inspection_id,report_storage_path,generated_by,generated_at"},
            json_body=row,
        )
        return rows[0]

    async def delete_report(self, report_id: str, user_token: str) -> None:
        await self._request(
            "DELETE",
            "/rest/v1/reports",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{report_id}"},
        )

    # ------------------------------------------------------------------
    # Severity criteria (Phase 5, admin managed per airport)
    # ------------------------------------------------------------------
    async def get_severity_criteria(self, airport_id: str, user_token: str) -> Optional[Dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/rest/v1/severity_criteria",
            headers=self._rest_headers(user_token),
            params={"airport_id": f"eq.{airport_id}", "select": SEVERITY_CRITERIA_COLUMNS},
        )
        return rows[0] if rows else None

    async def upsert_severity_criteria(self, row: Dict[str, Any], user_token: str) -> Dict[str, Any]:
        rows = await self._request(
            "POST",
            "/rest/v1/severity_criteria",
            headers=self._rest_headers(user_token, prefer="return=representation,resolution=merge-duplicates"),
            params={"on_conflict": "airport_id", "select": SEVERITY_CRITERIA_COLUMNS},
            json_body=row,
        )
        return rows[0]

    async def delete_severity_criteria(self, airport_id: str, user_token: str) -> None:
        await self._request(
            "DELETE",
            "/rest/v1/severity_criteria",
            headers=self._rest_headers(user_token),
            params={"airport_id": f"eq.{airport_id}"},
        )

    async def delete_inspection_image(self, image_id: str, user_token: str) -> None:
        await self._request(
            "DELETE",
            "/rest/v1/inspection_images",
            headers=self._rest_headers(user_token),
            params={"id": f"eq.{image_id}"},
        )

    # ------------------------------------------------------------------
    # Private Storage Signed URLs & Object Management
    # ------------------------------------------------------------------
    async def create_signed_url(
        self,
        bucket: str,
        object_path: str,
        *,
        expires_in: int = 3600,
        user_token: Optional[str] = None,
    ) -> Optional[str]:
        encoded_path = quote(object_path.lstrip("/"), safe="/")
        data = await self._request(
            "POST",
            f"/storage/v1/object/sign/{bucket}/{encoded_path}",
            headers={**self._storage_headers(user_token), "Content-Type": "application/json"},
            json_body={"expiresIn": expires_in},
        )
        signed_path = data.get("signedURL") or data.get("signedUrl")
        if not signed_path:
            return None
        if signed_path.startswith("http"):
            return signed_path
        if signed_path.startswith("/storage/v1"):
            return f"{self.base_url}{signed_path}"
        return f"{self.base_url}/storage/v1{signed_path}"

    async def upload_storage_object(
        self,
        bucket: str,
        object_path: str,
        content: bytes,
        content_type: str,
        user_token: Optional[str] = None,
    ) -> None:
        encoded_path = quote(object_path.lstrip("/"), safe="/")
        url = f"{self.base_url}/storage/v1/object/{bucket}/{encoded_path}"
        headers = {**self._storage_headers(user_token), "Content-Type": content_type, "x-upsert": "true"}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers, content=content)
        if resp.status_code >= 400:
            raise UpstreamError(
                f"Supabase storage upload failed ({resp.status_code}): {resp.text}", status_code=502
            )

    async def delete_storage_object(
        self, bucket: str, object_path: str, user_token: Optional[str] = None
    ) -> None:
        encoded_path = quote(object_path.lstrip("/"), safe="/")
        url = f"{self.base_url}/storage/v1/object/{bucket}/{encoded_path}"
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.delete(url, headers=self._storage_headers(user_token))
