"""Package trained weights as a pinned, auditable model release (Phase 10).

    python ml/training/release_model.py ^
        --dataset-licenses "RDD2022: CC BY-SA 4.0; own photos: team-owned" ^
        --min-map50 0.40 --min-recall fod=0.80

Run it after ``train.py``, ``error_analysis.py --tune-thresholds`` and
``evaluate.py`` (test split). It refuses to release when:

* the ``.pt.json`` sidecar or the TEST-split report is missing,
* the test report is older than the weights' training time (stale numbers),
* a model class has no RunwayAI category (unless ``--allow-unmapped``),
* a metric gate (``--min-map50``, ``--min-recall cls=value``) is not met,
* no dataset licence note is given (weights inherit dataset licence terms).

It writes ``ml/models/release/<model_version>/`` with the weights, sidecar,
test report and ``release.json`` (SHA-256 of every file, metrics, classes,
dataset hash, licences, git commit) plus ``release.env`` with the
``YOLO_MODEL_*`` lines for the inference host. Weights stay out of git: upload
the folder to the Modal volume, a GitHub release or Supabase Storage.

Pure Python: no PyTorch needed, so it also runs in CI and tests.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

from runway_cv.taxonomy import resolve_category  # noqa: E402

from training.common import DEFAULT_MODELS_DIR  # noqa: E402

DISCLAIMER = (
    "Dataset metrics on the held-out test split only. Not a certification of field "
    "performance; every detection requires qualified human verification."
)


class ReleaseError(Exception):
    pass


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_dt(value) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def parse_gates(items: list[str] | None) -> dict[str, float]:
    gates: dict[str, float] = {}
    for item in items or []:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ReleaseError(f"--min-recall expects class=value, got {part!r}")
            k, v = part.split("=", 1)
            gates[k.strip()] = float(v)
    return gates


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ML_DIR, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def build_release(
    weights: Path,
    test_report: Path,
    out_root: Path,
    dataset_licenses: str,
    min_map50: float | None = None,
    min_recall: dict[str, float] | None = None,
    allow_unmapped: bool = False,
    force: bool = False,
) -> Path:
    problems: list[str] = []
    if not dataset_licenses or not dataset_licenses.strip():
        problems.append("--dataset-licenses is required: trained weights inherit the dataset licences")
    if not weights.is_file():
        raise ReleaseError(f"weights not found: {weights}")
    sidecar = weights.with_suffix(weights.suffix + ".json")
    if not sidecar.is_file():
        raise ReleaseError(f"metadata sidecar not found: {sidecar} (written by train.py)")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    version = meta.get("model_version")
    if not version:
        raise ReleaseError(f"{sidecar.name} has no model_version")
    if not test_report.is_file():
        raise ReleaseError(f"test report not found: {test_report}. Run ml/evaluation/evaluate.py --split test first.")
    report = json.loads(test_report.read_text(encoding="utf-8"))
    if report.get("split") != "test":
        problems.append(f"{test_report.name} is for split {report.get('split')!r}; release numbers must come from test")
    overall = report.get("overall") or {}
    if "map50" not in overall:
        problems.append(f"{test_report.name} has no overall.map50")

    trained_at, evaluated_at = _parse_dt(meta.get("trained_at")), _parse_dt(report.get("evaluated_at"))
    if trained_at and evaluated_at and evaluated_at < trained_at:
        problems.append(
            f"test report ({evaluated_at.isoformat()}) predates training ({trained_at.isoformat()}): re-run evaluate.py"
        )

    classes = {str(k): str(v) for k, v in (meta.get("classes") or {}).items()}
    if not classes:
        problems.append(f"{sidecar.name} lists no classes")
    unmapped = sorted(n for n in classes.values() if resolve_category(n) is None)
    if unmapped and not allow_unmapped:
        problems.append(f"classes with no RunwayAI category: {unmapped} (pass --allow-unmapped to accept)")

    if min_map50 is not None and float(overall.get("map50", 0.0)) < min_map50:
        problems.append(f"test mAP@0.5 {float(overall.get('map50', 0.0)):.3f} < gate {min_map50:.3f}")
    per_class = report.get("per_class") or {}
    for cls, gate in (min_recall or {}).items():
        if cls not in per_class:
            problems.append(f"--min-recall {cls}: class not in the test report")
        elif float(per_class[cls].get("recall", 0.0)) < gate:
            problems.append(f"test recall for {cls} {float(per_class[cls]['recall']):.3f} < gate {gate:.3f}")

    if problems:
        raise ReleaseError("release refused:\n  - " + "\n  - ".join(problems))

    out_dir = out_root / version
    if out_dir.exists():
        if not force:
            raise ReleaseError(f"{out_dir} already exists (pass --force to overwrite)")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    files = {}
    for role, src in (("weights", weights), ("metadata", sidecar), ("test_report", test_report)):
        dst = out_dir / src.name
        shutil.copy2(src, dst)
        files[role] = {"file": dst.name, "sha256": _sha256(dst), "bytes": dst.stat().st_size}

    release = {
        "model_version": version,
        "released_at": datetime.now(timezone.utc).isoformat(),
        "files": files,
        "classes": classes,
        "class_categories": {n: resolve_category(n) for n in classes.values()},
        "test_metrics": {
            "overall": overall,
            "per_class": per_class,
            "speed_ms_per_image": report.get("speed_ms_per_image"),
        },
        "val_metrics": meta.get("val_metrics"),
        "tuned_thresholds": meta.get("tuned_thresholds"),
        "training": {
            k: meta.get(k) for k in ("base_model", "imgsz", "epochs", "batch", "augment_preset", "trained_at")
        },
        "dataset_manifest_sha256": meta.get("dataset_manifest_sha256"),
        "dataset_counts": meta.get("dataset_counts"),
        "dataset_licenses": dataset_licenses.strip(),
        "gates": {"min_map50": min_map50, "min_recall": min_recall or {}},
        "git_commit": _git_commit(),
        "disclaimer": DISCLAIMER,
    }
    (out_dir / "release.json").write_text(json.dumps(release, indent=2, default=str), encoding="utf-8")
    env_lines = [
        f"# RunwayAI model release {version}",
        "INFERENCE_MODE=yolo",
        f"YOLO_MODEL_SHA256={files['weights']['sha256']}",
        f"YOLO_MODEL_METADATA_SHA256={files['metadata']['sha256']}",
        f"YOLO_IMAGE_SIZE={meta.get('imgsz') or 640}",
        "# If the host downloads the weights instead of reading a volume, also set:",
        f"# YOLO_MODEL_URL=https://<host>/{files['weights']['file']}",
        f"# YOLO_MODEL_METADATA_URL=https://<host>/{files['metadata']['file']}",
    ]
    (out_dir / "release.env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    return out_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=DEFAULT_MODELS_DIR / "runway_defect_yolo.pt")
    ap.add_argument("--test-report", type=Path, help="default: <weights stem>_test_report.json next to the weights")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_MODELS_DIR / "release")
    ap.add_argument(
        "--dataset-licenses", default="", help="licence of every dataset used, e.g. 'RDD2022: CC BY-SA 4.0'"
    )
    ap.add_argument("--min-map50", type=float, help="refuse if test mAP@0.5 is below this")
    ap.add_argument("--min-recall", action="append", help="per-class recall gate, e.g. fod=0.8 (repeatable)")
    ap.add_argument("--allow-unmapped", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing release folder")
    args = ap.parse_args(argv)
    report = args.test_report or args.weights.with_name(f"{args.weights.stem}_test_report.json")
    try:
        out = build_release(
            args.weights,
            report,
            args.out_dir,
            args.dataset_licenses,
            args.min_map50,
            parse_gates(args.min_recall),
            args.allow_unmapped,
            args.force,
        )
    except ReleaseError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    rel = json.loads((out / "release.json").read_text(encoding="utf-8"))
    print(f"Release {rel['model_version']} written to {out}")
    print(f"  weights sha256: {rel['files']['weights']['sha256']}")
    print(f"  test mAP@0.5:   {rel['test_metrics']['overall'].get('map50')}")
    print("Next: upload to the inference host (docs/phase10-deployment-demonstration.md, step 4)")
    print(f"  modal volume put --force runwayai-weights {out / rel['files']['weights']['file']} /runway_defect_yolo.pt")
    print(
        f"  modal volume put --force runwayai-weights {out / rel['files']['metadata']['file']} /runway_defect_yolo.pt.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
