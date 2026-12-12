"""Phase 10: pinned weights download / verification before the detector loads."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from inference.app import create_app
from inference.settings import ServiceSettings
from inference.weights import WeightsError, WeightsSource, ensure_weights, sha256_file
from runway_cv.detectors import DetectorSettings, DetectorUnavailableError

BLOB = b"fake-yolo-weights" * 1000
BLOB_SHA = hashlib.sha256(BLOB).hexdigest()
META = json.dumps({"model_version": "yolo11n-640-test"}).encode()
META_SHA = hashlib.sha256(META).hexdigest()


def transport(routes: dict[str, httpx.Response], seen: list[str] | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url))
        return routes.get(str(request.url), httpx.Response(404))

    return httpx.MockTransport(handler)


def test_nothing_configured_is_a_no_op(tmp_path):
    assert ensure_weights(WeightsSource(path=tmp_path / "w.pt")) == ([], [])


def test_download_verifies_and_places_weights_and_sidecar(tmp_path):
    dest = tmp_path / "models" / "w.pt"
    src = WeightsSource(
        path=dest,
        url="https://example.com/w.pt",
        sha256=BLOB_SHA,
        metadata_url="https://example.com/w.pt.json",
        metadata_sha256=META_SHA,
    )
    t = transport(
        {
            "https://example.com/w.pt": httpx.Response(200, content=BLOB),
            "https://example.com/w.pt.json": httpx.Response(200, content=META),
        }
    )
    notes, warnings = ensure_weights(src, transport=t)
    assert dest.read_bytes() == BLOB
    assert (tmp_path / "models" / "w.pt.json").read_bytes() == META
    assert warnings == []
    assert any("verified" in n for n in notes)
    assert not list(dest.parent.glob("*.part"))


def test_download_hash_mismatch_leaves_nothing_behind(tmp_path):
    dest = tmp_path / "w.pt"
    src = WeightsSource(path=dest, url="https://example.com/w.pt", sha256="0" * 64)
    t = transport({"https://example.com/w.pt": httpx.Response(200, content=BLOB)})
    with pytest.raises(WeightsError, match="sha256 mismatch"):
        ensure_weights(src, transport=t)
    assert not dest.exists()
    assert not list(tmp_path.glob("*.part"))


def test_download_without_pinned_hash_is_refused(tmp_path):
    seen: list[str] = []
    src = WeightsSource(path=tmp_path / "w.pt", url="https://example.com/w.pt")
    with pytest.raises(WeightsError, match="unverified"):
        ensure_weights(src, transport=transport({}, seen))
    assert seen == []


def test_http_url_is_refused(tmp_path):
    src = WeightsSource(path=tmp_path / "w.pt", url="http://example.com/w.pt", sha256=BLOB_SHA)
    with pytest.raises(WeightsError, match="https"):
        ensure_weights(src, transport=transport({}))


def test_size_limit(tmp_path):
    src = WeightsSource(path=tmp_path / "w.pt", url="https://example.com/w.pt", sha256=BLOB_SHA, max_bytes=100)
    t = transport({"https://example.com/w.pt": httpx.Response(200, content=BLOB)})
    with pytest.raises(WeightsError, match="exceeds"):
        ensure_weights(src, transport=t)


def test_http_error_status(tmp_path):
    src = WeightsSource(path=tmp_path / "w.pt", url="https://example.com/w.pt", sha256=BLOB_SHA)
    with pytest.raises(WeightsError, match="HTTP 404"):
        ensure_weights(src, transport=transport({}))


def test_existing_file_is_verified_not_redownloaded(tmp_path):
    dest = tmp_path / "w.pt"
    dest.write_bytes(BLOB)
    seen: list[str] = []
    src = WeightsSource(path=dest, url="https://example.com/w.pt", sha256=BLOB_SHA)
    notes, warnings = ensure_weights(src, transport=transport({}, seen))
    assert seen == []
    assert any("verified" in n for n in notes)
    assert any("no w.pt.json" in w for w in warnings)


def test_existing_file_with_wrong_hash_is_refused(tmp_path):
    dest = tmp_path / "w.pt"
    dest.write_bytes(b"something else")
    with pytest.raises(WeightsError, match="refusing to load"):
        ensure_weights(WeightsSource(path=dest, sha256=BLOB_SHA))


def test_pinned_hash_but_no_file_and_no_url(tmp_path):
    with pytest.raises(WeightsError, match="does not exist"):
        ensure_weights(WeightsSource(path=tmp_path / "w.pt", sha256=BLOB_SHA))


def test_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_MODEL_URL", " https://example.com/w.pt ")
    monkeypatch.setenv("YOLO_MODEL_SHA256", BLOB_SHA.upper())
    monkeypatch.setenv("YOLO_MODEL_MAX_MB", "2")
    src = WeightsSource.from_env(tmp_path / "w.pt")
    assert src.url == "https://example.com/w.pt"
    assert src.sha256 == BLOB_SHA
    assert src.max_bytes == 2 * 1024 * 1024
    assert sha256_file(_write(tmp_path / "x", BLOB)) == BLOB_SHA


def _write(path, data):
    path.write_bytes(data)
    return path


# --- service startup ------------------------------------------------------------


def test_yolo_mode_refuses_to_start_on_hash_mismatch(tmp_path):
    dest = _write(tmp_path / "w.pt", b"tampered")
    app = create_app(
        service_settings=ServiceSettings(api_key="k"),
        detector_settings=DetectorSettings(mode="yolo", weights_path=str(dest)),
        weights_source=WeightsSource(path=dest, sha256=BLOB_SHA),
    )
    with pytest.raises(DetectorUnavailableError, match="refusing to load"):
        with TestClient(app):
            pass


def test_auto_mode_falls_back_to_labelled_demo_on_hash_mismatch(tmp_path):
    dest = _write(tmp_path / "w.pt", b"tampered")
    app = create_app(
        service_settings=ServiceSettings(api_key="k"),
        detector_settings=DetectorSettings(mode="auto", weights_path=str(dest)),
        weights_source=WeightsSource(path=dest, sha256=BLOB_SHA),
    )
    with TestClient(app) as c:
        assert c.get("/health").json()["demo"] is True
        warnings = c.get("/v1/model", headers={"X-API-Key": "k"}).json()["warnings"]
    assert any("Pinned weights check failed" in w for w in warnings)
