# RunwayAI Inference Service (Phase 3)

Independent FastAPI service that runs OpenCV preprocessing and the defect
detector. The Vercel backend calls it with a short-lived signed URL of the
private original image. No Docker: it is a plain Python process.

## Modes (`INFERENCE_MODE`)

| Mode | Behaviour |
|---|---|
| `auto` (default) | Loads YOLO weights from `YOLO_MODEL_PATH` if present, otherwise runs the **labelled demo** detector and reports a warning. |
| `yolo` | Loads YOLO weights or refuses to start. Use this in production so a missing model can never quietly become demo output. |
| `demo` | Always the demo detector. |

Demo output is never presented as AI output: `inference_mode: "demo"`, a
`demo_notice`, `is_demo: true` and `confidence: null` on every box, `demo_`
class names, and a red "DEMO MODE - NOT AI DETECTIONS" banner on the
annotated image. The backend stores it with `defects.is_demo = true`.

Confidence is the model's visual certainty only. The service returns no
severity: the backend computes rule-based severity (Phase 5) from category,
box size, clustering and runway section, never from confidence.

## Run locally (Windows PowerShell, from the repo root)

```powershell
python -m venv ml\.venv
ml\.venv\Scripts\Activate.ps1
# Demo mode / tests only (no PyTorch):
pip install -r ml\requirements-service.txt
# Or with YOLO (GPU build of PyTorch first, see ml\requirements.txt):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# pip install -r ml\requirements.txt

cd ml
$env:INFERENCE_API_KEY = "pick-a-long-random-string"
$env:INFERENCE_MODE = "auto"
$env:YOLO_MODEL_PATH = "models\runway_defect_yolo.pt"
$env:YOLO_DEVICE = "0"   # RTX 3050; use "cpu" without CUDA
uvicorn inference.app:app --port 8001
```

Then set the backend's `.env`:

```
AI_INFERENCE_SERVICE_URL=http://localhost:8001
AI_INFERENCE_API_KEY=<same key>
AI_INFERENCE_MODE=demo        # "yolo" makes the backend reject demo results
```

For local Supabase on `http://127.0.0.1:54321`, also set
`INFERENCE_ALLOWED_IMAGE_HOSTS=*.supabase.co,127.0.0.1` and
`INFERENCE_ALLOW_HTTP_URLS=true` on the service.

## Try it without the backend

```powershell
cd ml
python -m inference.cli path\to\runway.jpg --out annotated
curl.exe -H "X-API-Key: $env:INFERENCE_API_KEY" -F "file=@path\to\runway.jpg" http://localhost:8001/v1/detect/upload
```

## API

| Method | Path | Auth | Body |
|---|---|---|---|
| GET | `/health` | none | mode and model version only |
| GET | `/v1/model` | key | detector details, class map, warnings |
| POST | `/v1/detect` | key | `{"image_url": "<signed url>", "return_annotated": true}` |
| POST | `/v1/detect/upload` | key | multipart `file`, optional `return_annotated` |

Auth is `X-API-Key: <key>` or `Authorization: Bearer <key>`. Without
`INFERENCE_API_KEY` every detect call is refused unless
`INFERENCE_ALLOW_UNAUTHENTICATED=true` (local development only).

URL fetching only accepts `https` hosts matching
`INFERENCE_ALLOWED_IMAGE_HOSTS` (default `*.supabase.co`), does not follow
redirects, and stops at `MAX_UPLOAD_SIZE_MB` (default 25).

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `INFERENCE_MODE` | `auto` | `auto`, `yolo` or `demo` |
| `INFERENCE_API_KEY` | (none) | shared secret with the backend (`AI_INFERENCE_API_KEY` also read) |
| `YOLO_MODEL_PATH` | `models/runway_defect_yolo.pt` | `.pt` or exported `.onnx` |
| `YOLO_CONFIDENCE_THRESHOLD` | `0.35` | minimum model confidence returned |
| `YOLO_IOU_THRESHOLD` | `0.5` | NMS IoU |
| `YOLO_IMAGE_SIZE` | `640` | inference size; match training `--imgsz` |
| `YOLO_DEVICE` | `cpu` | `0` for the first CUDA GPU |
| `YOLO_CLASS_THRESHOLDS` | (none) | per-category thresholds, e.g. `fod=0.25,standing_water=0.45`; overrides `tuned_thresholds` in the sidecar |
| `YOLO_TILE_SIZE` | `0` | tiled inference for small FOD on large photos (e.g. `640`); `0` = off |
| `YOLO_TILE_OVERLAP` | `0.2` | tile overlap fraction |
| `YOLO_AUGMENT` | `false` | test-time augmentation (slower, sometimes more recall) |
| `YOLO_MIN_BOX_AREA_RATIO` | `0` | drop boxes smaller than this fraction of the image |
| `YOLO_MAX_DETECTIONS` | `100` | cap per image |
| `YOLO_HALF` | `false` | FP16 half-precision on CUDA devices (ignored on CPU) |
| `INFERENCE_ALLOWED_IMAGE_HOSTS` | `*.supabase.co` | comma-separated host patterns |
| `INFERENCE_ALLOW_HTTP_URLS` | `false` | allow `http://` (local Supabase) |
| `INFERENCE_MAX_SIDE_PX` | `4096` | downscale larger images before inference |
| `INFERENCE_APPLY_CLAHE` | `false` | CLAHE illumination normalization (evaluate first) |
| `INFERENCE_CORS_ORIGINS` | (none) | only if a browser calls the service directly |

## Plugging in trained weights

Train with `ml/training/train.py`; it writes `ml/models/runway_defect_yolo.pt`
plus a `.pt.json` sidecar with `model_version`, classes, dataset hash and
validation metrics. Restart the service. Class names are mapped to RunwayAI
categories via `runway_cv/taxonomy.py` (also understands common public-dataset
names such as `D00`, `D40`, `pothole`, `crack`); unknown classes are dropped
and listed by `/v1/model`. Any other model can be added by subclassing
`runway_cv.detectors.BaseDefectDetector`.

## Hosting (Phase 10)

Production runs on **Modal**: `modal deploy ml/deploy/modal_app.py` (see the
module docstring and `docs/phase10-deployment-demonstration.md`). Weights live
on the `runwayai-weights` Modal volume, secrets in the `runwayai-inference`
Modal secret, and the app defaults to `INFERENCE_MODE=yolo`. Vercel Functions
cannot host it because PyTorch and Ultralytics exceed the bundle limit.

Any other Python host that keeps a process warm also works. Weights are
git-ignored, so either copy them to `YOLO_MODEL_PATH` or let the service
download them at startup:

| Variable | Purpose |
|---|---|
| `YOLO_MODEL_SHA256` | pin the released weights (from `release.json`); a file with another hash is never loaded |
| `YOLO_MODEL_URL` | https URL to download the weights from when `YOLO_MODEL_PATH` is missing (requires `YOLO_MODEL_SHA256`) |
| `YOLO_MODEL_METADATA_URL` / `YOLO_MODEL_METADATA_SHA256` | the `.pt.json` sidecar (model version, tuned thresholds) |
| `YOLO_MODEL_MAX_MB` / `YOLO_MODEL_DOWNLOAD_TIMEOUT_S` | download limits (default 500 MB / 300 s) |

With `INFERENCE_MODE=yolo` a failed download or hash check stops the service
from starting; with `auto` it falls back to the labelled demo detector and
reports the reason in `/v1/model` warnings.

## Phase 4: accuracy settings travel with every result

Each `/v1/detect` response carries `detector_params` (thresholds and where
they came from, tiling, TTA, size filter). The backend stores them on the image
(`inspection_images.analysis_params`), so any stored result can be reproduced.
Thresholds tuned by `ml/evaluation/error_analysis.py --tune-thresholds` live in
the weights sidecar and load on service start; `YOLO_CLASS_THRESHOLDS`
overrides them.
