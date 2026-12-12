"""Ultralytics YOLO detector for trained ``.pt`` (or exported ``.onnx``) weights.

Drop trained weights at ``YOLO_MODEL_PATH`` and restart the service: no code
changes are needed. Class names in the weights are mapped to RunwayAI
categories with ``taxonomy.resolve_category``; unknown classes are dropped and
reported once in the service warnings.

Phase 4 accuracy tuning (all optional, all reported by ``describe()``):

* per-category confidence thresholds: from the weights sidecar
  (``tuned_thresholds``, written by ``error_analysis.py --tune-thresholds``),
  overridden by ``YOLO_CLASS_THRESHOLDS``;
* tiled inference for small objects such as FOD on high-resolution photos
  (``YOLO_TILE_SIZE``), merged with the full-image pass by class-wise NMS;
* test-time augmentation (``YOLO_AUGMENT``) and a minimum box size filter.

``ultralytics`` (and therefore PyTorch) is imported lazily so the rest of the
package, the demo mode and the tests run without it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from ..postprocess import ClassThresholds, make_tiles, merge_detections
from ..preprocessing import PreprocessedImage
from ..schemas import Detection
from ..taxonomy import CATEGORIES, resolve_category
from .base import BaseDefectDetector, DetectorUnavailableError

log = logging.getLogger(__name__)


def read_model_metadata(weights: Path) -> dict:
    """The sidecar ``<weights>.json`` written by training (empty if absent/unreadable)."""
    sidecar = weights.with_suffix(weights.suffix + ".json")
    if sidecar.is_file():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            return meta if isinstance(meta, dict) else {}
        except (OSError, ValueError):
            log.warning("Ignoring unreadable model metadata %s", sidecar)
    return {}


def read_model_version(weights: Path) -> str:
    """Version from the sidecar ``<weights>.json`` written by training, else file hash."""
    meta = read_model_metadata(weights)
    if meta.get("model_version"):
        return str(meta["model_version"])
    h = hashlib.sha256()
    with weights.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return f"{weights.stem}-{h.hexdigest()[:12]}"


class YoloDefectDetector(BaseDefectDetector):
    mode = "yolo"

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.5,
        image_size: int = 640,
        device: str = "cpu",
        model=None,  # injectable for tests
        class_thresholds: dict[str, float] | None = None,
        tile_size: int = 0,
        tile_overlap: float = 0.2,
        augment: bool = False,
        min_box_area_ratio: float = 0.0,
        max_detections: int = 100,
        half: bool = False,
    ):
        self.weights_path = Path(weights_path)
        meta: dict = {}
        if model is None:
            if not self.weights_path.is_file():
                raise DetectorUnavailableError(f"YOLO weights not found at {self.weights_path}")
            try:
                from ultralytics import YOLO  # noqa: PLC0415 (lazy, heavy import)
            except ImportError as exc:
                raise DetectorUnavailableError(
                    "ultralytics is not installed; pip install -r ml/requirements.txt"
                ) from exc
            model = YOLO(str(self.weights_path))
            self._version = read_model_version(self.weights_path)
            meta = read_model_metadata(self.weights_path)
        else:
            self._version = getattr(model, "runway_version", "injected-model")
            meta = getattr(model, "runway_metadata", {}) or {}
        self.model = model
        self.confidence_threshold = confidence_threshold

        # Thresholds: global default < tuned values in the sidecar < explicit overrides.
        tuned = {k: float(v) for k, v in (meta.get("tuned_thresholds") or {}).items()}
        per_class = {**tuned, **(class_thresholds or {})}
        unknown = sorted(k for k in per_class if k not in CATEGORIES)
        if unknown:
            raise ValueError(f"Class thresholds name unknown categories: {unknown}")
        self.thresholds = ClassThresholds(default=confidence_threshold, per_class=per_class)
        self.threshold_source = (
            "override" if class_thresholds else "tuned_sidecar" if tuned else "global"
        )
        if tile_size < 0:
            raise ValueError("tile_size must be >= 0")
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.augment = bool(augment)
        self.min_box_area_ratio = float(min_box_area_ratio)
        self.max_detections = int(max_detections)
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.device = device
        self.half = bool(half) and str(device).lower() not in {"cpu", ""}
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        self.class_map: dict[int, tuple[str, str | None]] = {
            int(i): (str(n), resolve_category(str(n))) for i, n in names.items()
        }
        self.unmapped_classes = sorted(n for n, cat in self.class_map.values() if cat is None)
        if self.unmapped_classes:
            log.warning("Model classes with no RunwayAI category are ignored: %s", self.unmapped_classes)

    @property
    def model_version(self) -> str | None:
        return self._version

    def describe(self) -> dict:
        return {
            **super().describe(),
            "classes": {i: n for i, (n, _) in self.class_map.items()},
            "unmapped_classes": self.unmapped_classes,
            "confidence_threshold": self.confidence_threshold,
            "class_thresholds": self.thresholds.as_dict(),
            "threshold_source": self.threshold_source,
            "tile_size": self.tile_size,
            "tile_overlap": self.tile_overlap,
            "augment": self.augment,
            "min_box_area_ratio": self.min_box_area_ratio,
            "max_detections": self.max_detections,
            "image_size": self.image_size,
            "device": self.device,
            "half": self.half,
        }

    def warmup(self) -> None:
        """Run one dummy pass so PyTorch/CUDA kernels are compiled before the first request."""
        dummy = np.zeros((min(64, self.image_size), min(64, self.image_size), 3), dtype=np.uint8)
        list(self._predict(dummy))

    def analysis_params(self) -> dict:
        """Settings that shape the output; stored with each analysis for reproducibility."""
        return {k: v for k, v in self.describe().items() if k not in {"classes", "unmapped_classes"}}

    def _predict(self, img: np.ndarray, offset: tuple[int, int] = (0, 0)):
        kwargs = {
            "conf": self.thresholds.minimum,
            "iou": self.iou_threshold,
            "imgsz": self.image_size,
            "device": self.device,
            "augment": self.augment,
            "verbose": False,
        }
        if self.half:
            kwargs["half"] = True
        results = self.model.predict(img, **kwargs)
        ox, oy = offset
        for res in results:
            boxes = res.boxes
            if boxes is None:
                continue
            for box, conf, cls in zip(_to_list(boxes.xyxy), _to_list(boxes.conf), _to_list(boxes.cls)):
                x1, y1, x2, y2 = (float(v) for v in box)
                yield (x1 + ox, y1 + oy, x2 + ox, y2 + oy), float(conf), int(cls)

    def _predict_batch(self, imgs: list[np.ndarray], offsets: list[tuple[int, int]]):
        """Run batched Ultralytics inference across full frame + tiles when supported."""
        if len(imgs) == 1:
            yield from self._predict(imgs[0], offsets[0])
            return
        kwargs = {
            "conf": self.thresholds.minimum,
            "iou": self.iou_threshold,
            "imgsz": self.image_size,
            "device": self.device,
            "augment": self.augment,
            "verbose": False,
        }
        if self.half:
            kwargs["half"] = True
        try:
            results = self.model.predict(imgs, **kwargs)
            if len(results) != len(imgs):
                raise TypeError("Model returned unexpected batch length")
        except (TypeError, ValueError, AttributeError):
            for im, off in zip(imgs, offsets):
                yield from self._predict(im, off)
            return
        for res, (ox, oy) in zip(results, offsets):
            boxes = res.boxes
            if boxes is None:
                continue
            for box, conf, cls in zip(_to_list(boxes.xyxy), _to_list(boxes.conf), _to_list(boxes.cls)):
                x1, y1, x2, y2 = (float(v) for v in box)
                yield (x1 + ox, y1 + oy, x2 + ox, y2 + oy), float(conf), int(cls)

    def detect(self, image: PreprocessedImage) -> list[Detection]:
        img = image.image_bgr
        tiled = self.tile_size > 0 and max(image.width, image.height) > self.tile_size * 1.25
        if tiled:
            tiles = make_tiles(image.width, image.height, self.tile_size, self.tile_overlap)
            batch_imgs = [img, *[np.ascontiguousarray(img[y1:y2, x1:x2]) for x1, y1, x2, y2 in tiles]]
            offsets = [(0, 0), *[(x1, y1) for x1, y1, _x2, _y2 in tiles]]
            raw = list(self._predict_batch(batch_imgs, offsets))
            keep = merge_detections(
                np.array([r[0] for r in raw]).reshape(-1, 4),
                np.array([r[1] for r in raw]),
                np.array([r[2] for r in raw]),
                self.iou_threshold,
            ) if raw else []
            raw = [raw[i] for i in keep]
        else:
            raw = list(self._predict(img))

        min_area = self.min_box_area_ratio * image.width * image.height
        out: list[Detection] = []
        for box, conf, cls in raw:
            name, category = self.class_map.get(cls, (str(cls), None))
            if category is None or not self.thresholds.accepts(category, conf):
                continue
            if (box[2] - box[0]) * (box[3] - box[1]) < min_area:
                continue
            out.append(self.make_detection(image, box, category, name, conf, is_demo=False))
        out.sort(key=lambda d: -(d.confidence or 0.0))
        return out[: self.max_detections]


def _to_list(t):
    if hasattr(t, "cpu"):
        t = t.cpu()
    if hasattr(t, "tolist"):
        return t.tolist()
    return list(t)
