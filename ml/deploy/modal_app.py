"""Deploy the RunwayAI inference service (``ml/inference``) to Modal (Phase 10).

No Docker: Modal builds the runtime from the Python definition below. You need
a Modal account and ``pip install modal`` on your own machine, then from the
repo root:

    modal setup                                   # one-time browser login
    modal volume create runwayai-weights
    modal volume put --force runwayai-weights ml/models/release/<version>/runway_defect_yolo.pt /runway_defect_yolo.pt
    modal volume put --force runwayai-weights ml/models/release/<version>/runway_defect_yolo.pt.json /runway_defect_yolo.pt.json
    modal secret create runwayai-inference INFERENCE_API_KEY=<long random> YOLO_MODEL_SHA256=<from release.json> ...
    modal deploy ml/deploy/modal_app.py

``modal deploy`` prints the public URL (``https://<workspace>--runwayai-inference-web.modal.run``):
set it as ``AI_INFERENCE_SERVICE_URL`` on Vercel. Full runbook:
``docs/phase10-deployment-demonstration.md``.

Deploy-time options (environment variables on the machine running ``modal deploy``):

* ``RUNWAYAI_MODAL_GPU``: e.g. ``T4`` for a GPU; empty (default) = CPU only.
* ``RUNWAYAI_MODAL_MIN_CONTAINERS``: ``1`` keeps one container warm (no cold
  start during a live demo, but it bills while idle). Default ``0``.
* ``RUNWAYAI_MODAL_APP``: app name, default ``runwayai-inference``.
* ``RUNWAYAI_MODAL_INFERENCE_MODE``: ``yolo`` (default) or ``demo`` for a
  rehearsal before trained weights exist (results are labelled demo).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ML_DIR = Path(__file__).resolve().parents[1]
APP_NAME = os.environ.get("RUNWAYAI_MODAL_APP", "runwayai-inference")
GPU = os.environ.get("RUNWAYAI_MODAL_GPU", "").strip() or None
MIN_CONTAINERS = int(os.environ.get("RUNWAYAI_MODAL_MIN_CONTAINERS", "0") or 0)
# "yolo" (default) refuses to start without valid weights, so production can never
# quietly serve demo output. "demo" only for a rehearsal before weights exist.
INFERENCE_MODE = os.environ.get("RUNWAYAI_MODAL_INFERENCE_MODE", "yolo").strip().lower() or "yolo"
if INFERENCE_MODE not in {"yolo", "demo"}:
    raise ValueError("RUNWAYAI_MODAL_INFERENCE_MODE must be yolo or demo")
WEIGHTS_DIR = "/weights"
REMOTE_ML_DIR = "/root/ml"

# Mirrors ml/requirements-service.txt + ml/requirements.txt (minus pytest).
# ml/tests/test_modal_app.py fails if the two drift apart.
PACKAGES = [
    "opencv-python-headless>=4.10.0",
    "pillow>=10.4.0",
    "numpy>=1.26.4",
    "fastapi>=0.115.0,<1.0.0",
    "uvicorn[standard]>=0.30.0,<1.0.0",
    "pydantic>=2.7.0,<3.0.0",
    "httpx>=0.28.0,<1.0.0",
    "python-multipart>=0.0.9,<1.0.0",
    "PyYAML>=6.0.2",
    "torch>=2.3.0",
    "torchvision>=0.18.0",
    "ultralytics>=8.3.0",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    # Ultralytics pulls in full opencv-python, which needs these shared libraries.
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(*PACKAGES)
    .env(
        {
            "PYTHONPATH": REMOTE_ML_DIR,
            "INFERENCE_MODE": INFERENCE_MODE,
            "YOLO_MODEL_PATH": f"{WEIGHTS_DIR}/runway_defect_yolo.pt",
            "YOLO_CONFIG_DIR": "/tmp/ultralytics",
        }
    )
    # Local source goes last so code edits do not rebuild the package layers.
    .add_local_dir(ML_DIR / "runway_cv", f"{REMOTE_ML_DIR}/runway_cv", ignore=["**/__pycache__/**"])
    .add_local_dir(ML_DIR / "inference", f"{REMOTE_ML_DIR}/inference", ignore=["**/__pycache__/**"])
)

app = modal.App(APP_NAME, image=image)
weights_volume = modal.Volume.from_name("runwayai-weights", create_if_missing=True)


@app.function(
    gpu=GPU,
    cpu=2.0,
    memory=4096,
    volumes={WEIGHTS_DIR: weights_volume},
    # INFERENCE_API_KEY (required), YOLO_MODEL_SHA256, YOLO_MODEL_METADATA_SHA256,
    # INFERENCE_ALLOWED_IMAGE_HOSTS and any YOLO_* tuning variables.
    secrets=[modal.Secret.from_name("runwayai-inference")],
    timeout=120,
    scaledown_window=300,
    min_containers=MIN_CONTAINERS,
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    import sys

    if REMOTE_ML_DIR not in sys.path:
        sys.path.insert(0, REMOTE_ML_DIR)
    if "YOLO_DEVICE" not in os.environ:
        import torch

        os.environ["YOLO_DEVICE"] = "0" if torch.cuda.is_available() else "cpu"
    from inference.app import create_app

    return create_app()
