"""Fetch and verify the released YOLO weights before the detector loads (Phase 10).

Weights are git-ignored, so a fresh host has none. Two ways to provide them:

* put the file at ``YOLO_MODEL_PATH`` yourself (Modal volume, VM disk), or
* set ``YOLO_MODEL_URL`` (https, e.g. a GitHub release asset or a Supabase
  signed URL) and the service downloads it once at startup.

``YOLO_MODEL_SHA256`` pins the exact file from ``release.json`` (written by
``ml/training/release_model.py``). A download without a pinned hash is refused,
and an existing file whose hash differs is never loaded. Optional
``YOLO_MODEL_METADATA_URL`` (+ ``YOLO_MODEL_METADATA_SHA256``) fetches the
``.pt.json`` sidecar that carries the model version and tuned thresholds.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

log = logging.getLogger(__name__)


class WeightsError(RuntimeError):
    """The weights could not be fetched or did not match the pinned hash."""


@dataclass
class WeightsSource:
    path: Path
    url: str | None = None
    sha256: str | None = None
    metadata_url: str | None = None
    metadata_sha256: str | None = None
    max_bytes: int = 500 * 1024 * 1024
    timeout_s: float = 300.0

    @classmethod
    def from_env(cls, path: str | Path) -> "WeightsSource":
        env = os.environ.get

        def clean(v: str | None) -> str | None:
            return v.strip() or None if v else None

        return cls(
            path=Path(path),
            url=clean(env("YOLO_MODEL_URL")),
            sha256=(clean(env("YOLO_MODEL_SHA256")) or "").lower() or None,
            metadata_url=clean(env("YOLO_MODEL_METADATA_URL")),
            metadata_sha256=(clean(env("YOLO_MODEL_METADATA_SHA256")) or "").lower() or None,
            max_bytes=int(float(env("YOLO_MODEL_MAX_MB", "500")) * 1024 * 1024),
            timeout_s=float(env("YOLO_MODEL_DOWNLOAD_TIMEOUT_S", "300")),
        )

    @property
    def configured(self) -> bool:
        return bool(self.url or self.sha256 or self.metadata_url)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_url(url: str) -> None:
    if urlparse(url).scheme != "https":
        raise WeightsError("YOLO_MODEL_URL / YOLO_MODEL_METADATA_URL must be https")


def _download(
    url: str,
    dest: Path,
    expected_sha256: str | None,
    max_bytes: int,
    timeout_s: float,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Stream ``url`` to a temp file next to ``dest``, verify, then rename into place."""
    _check_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    fd, tmp_name = tempfile.mkstemp(prefix=dest.name + ".", suffix=".part", dir=dest.parent)
    tmp = Path(tmp_name)
    try:
        with (
            os.fdopen(fd, "wb") as out,
            httpx.Client(timeout=timeout_s, follow_redirects=True, transport=transport) as client,
            client.stream("GET", url) as resp,
        ):
            if resp.status_code >= 400:
                raise WeightsError(f"download failed: HTTP {resp.status_code}")
            for chunk in resp.iter_bytes(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    raise WeightsError(f"download exceeds YOLO_MODEL_MAX_MB ({max_bytes // (1024 * 1024)} MB)")
                h.update(chunk)
                out.write(chunk)
        digest = h.hexdigest()
        if expected_sha256 and digest != expected_sha256:
            raise WeightsError(f"sha256 mismatch for downloaded {dest.name}: got {digest}, expected {expected_sha256}")
        os.replace(tmp, dest)
        return digest
    except httpx.HTTPError as exc:
        raise WeightsError(f"download failed: {exc.__class__.__name__}") from exc
    finally:
        tmp.unlink(missing_ok=True)


def ensure_weights(src: WeightsSource, transport: httpx.BaseTransport | None = None) -> tuple[list[str], list[str]]:
    """Make ``src.path`` hold the pinned weights. Returns ``(notes, warnings)``.

    Raises ``WeightsError`` when a pinned file is wrong or a download fails.
    Does nothing when no ``YOLO_MODEL_*`` source variable is set.
    """
    notes: list[str] = []
    warnings: list[str] = []
    if not src.configured:
        return notes, warnings
    path = src.path
    if path.is_file():
        if src.sha256:
            digest = sha256_file(path)
            if digest != src.sha256:
                raise WeightsError(
                    f"{path.name} sha256 {digest} does not match YOLO_MODEL_SHA256 {src.sha256}; refusing to load it"
                )
            notes.append(f"weights {path.name} verified (sha256 {digest[:12]})")
        else:
            warnings.append(f"weights {path.name} present but not pinned: set YOLO_MODEL_SHA256 from release.json")
    elif src.url:
        if not src.sha256:
            raise WeightsError("YOLO_MODEL_URL is set without YOLO_MODEL_SHA256; refusing an unverified download")
        log.info("Downloading YOLO weights to %s", path)
        digest = _download(src.url, path, src.sha256, src.max_bytes, src.timeout_s, transport)
        notes.append(f"weights downloaded to {path} and verified (sha256 {digest[:12]})")
    else:
        raise WeightsError(f"YOLO_MODEL_SHA256 is set but {path} does not exist and YOLO_MODEL_URL is empty")

    sidecar = path.with_suffix(path.suffix + ".json")
    if src.metadata_url and not sidecar.is_file():
        _download(src.metadata_url, sidecar, src.metadata_sha256, 5 * 1024 * 1024, 60.0, transport)
        notes.append(f"metadata {sidecar.name} downloaded")
    elif sidecar.is_file() and src.metadata_sha256:
        digest = sha256_file(sidecar)
        if digest != src.metadata_sha256:
            raise WeightsError(f"{sidecar.name} sha256 {digest} does not match YOLO_MODEL_METADATA_SHA256")
    if not sidecar.is_file():
        warnings.append(
            f"no {sidecar.name}: model version falls back to a file hash and tuned thresholds are not loaded"
        )
    return notes, warnings
