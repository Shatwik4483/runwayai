"""Phase 10: model release gate and manifest (no PyTorch needed)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from training.release_model import ReleaseError, build_release, main, parse_gates

CLASSES = {
    "0": "surface_crack",
    "1": "pothole_deterioration",
    "2": "fod",
    "3": "standing_water",
    "4": "marking_deterioration",
}


def make_model(
    tmp_path: Path,
    *,
    classes=None,
    trained_at="2026-12-10T10:00:00+00:00",
    evaluated_at="2026-12-11T10:00:00+00:00",
    split="test",
    map50=0.52,
    fod_recall=0.83,
):
    models = tmp_path / "models"
    models.mkdir()
    weights = models / "runway_defect_yolo.pt"
    weights.write_bytes(b"weights-bytes")
    weights.with_suffix(".pt.json").write_text(
        json.dumps(
            {
                "model_version": "yolo11n-640-20261210",
                "classes": classes or CLASSES,
                "imgsz": 640,
                "trained_at": trained_at,
                "val_metrics": {"map50": 0.55},
                "tuned_thresholds": {"fod": 0.25},
                "dataset_manifest_sha256": "abc123",
            }
        ),
        encoding="utf-8",
    )
    report = models / "runway_defect_yolo_test_report.json"
    report.write_text(
        json.dumps(
            {
                "split": split,
                "evaluated_at": evaluated_at,
                "overall": {"precision": 0.6, "recall": 0.5, "f1": 0.55, "map50": map50, "map50_95": 0.3},
                "per_class": {"fod": {"precision": 0.5, "recall": fod_recall, "map50": 0.4}},
            }
        ),
        encoding="utf-8",
    )
    return weights, report


def test_release_writes_pinned_manifest(tmp_path):
    weights, report = make_model(tmp_path)
    out = build_release(
        weights, report, tmp_path / "release", "RDD2022: CC BY-SA 4.0", min_map50=0.4, min_recall={"fod": 0.8}
    )
    rel = json.loads((out / "release.json").read_text())
    assert out.name == "yolo11n-640-20261210"
    assert rel["files"]["weights"]["sha256"] == hashlib.sha256(b"weights-bytes").hexdigest()
    assert (out / "runway_defect_yolo.pt").read_bytes() == b"weights-bytes"
    assert rel["test_metrics"]["overall"]["map50"] == 0.52
    assert rel["class_categories"]["fod"] == "fod"
    assert rel["dataset_licenses"] == "RDD2022: CC BY-SA 4.0"
    env = (out / "release.env").read_text()
    assert f"YOLO_MODEL_SHA256={rel['files']['weights']['sha256']}" in env
    assert "INFERENCE_MODE=yolo" in env


@pytest.mark.parametrize(
    ("kwargs", "gate_args", "message"),
    [
        ({"split": "val"}, {}, "must come from test"),
        ({"evaluated_at": "2026-12-09T10:00:00+00:00"}, {}, "predates training"),
        ({"classes": {"0": "banana"}}, {}, "no RunwayAI category"),
        ({"map50": 0.2}, {"min_map50": 0.4}, "mAP@0.5 0.200 < gate"),
        ({"fod_recall": 0.6}, {"min_recall": {"fod": 0.8}}, "recall for fod"),
        ({}, {"min_recall": {"standing_water": 0.5}}, "not in the test report"),
    ],
)
def test_release_refusals(tmp_path, kwargs, gate_args, message):
    weights, report = make_model(tmp_path, **kwargs)
    with pytest.raises(ReleaseError, match=message):
        build_release(weights, report, tmp_path / "release", "own photos", **gate_args)
    assert not (tmp_path / "release").exists()


def test_licence_note_is_required(tmp_path):
    weights, report = make_model(tmp_path)
    with pytest.raises(ReleaseError, match="dataset-licenses"):
        build_release(weights, report, tmp_path / "release", "  ")


def test_missing_report_and_sidecar(tmp_path):
    weights, report = make_model(tmp_path)
    report.unlink()
    with pytest.raises(ReleaseError, match="evaluate.py"):
        build_release(weights, report, tmp_path / "release", "x")
    weights.with_suffix(".pt.json").unlink()
    with pytest.raises(ReleaseError, match="sidecar"):
        build_release(weights, report, tmp_path / "release", "x")


def test_existing_release_needs_force(tmp_path):
    weights, report = make_model(tmp_path)
    build_release(weights, report, tmp_path / "release", "x")
    with pytest.raises(ReleaseError, match="already exists"):
        build_release(weights, report, tmp_path / "release", "x")
    build_release(weights, report, tmp_path / "release", "x", force=True)


def test_allow_unmapped(tmp_path):
    weights, report = make_model(tmp_path, classes={**CLASSES, "5": "banana"})
    out = build_release(weights, report, tmp_path / "release", "x", allow_unmapped=True)
    assert json.loads((out / "release.json").read_text())["class_categories"]["banana"] is None


def test_parse_gates():
    assert parse_gates(["fod=0.8,surface_crack=0.6", "standing_water=0.5"]) == {
        "fod": 0.8,
        "surface_crack": 0.6,
        "standing_water": 0.5,
    }
    with pytest.raises(ReleaseError):
        parse_gates(["fod"])


def test_cli_exit_codes(tmp_path, capsys):
    weights, _ = make_model(tmp_path)
    assert main(["--weights", str(weights), "--out-dir", str(tmp_path / "rel")]) == 1
    assert "dataset-licenses" in capsys.readouterr().err
    assert (
        main(
            [
                "--weights",
                str(weights),
                "--out-dir",
                str(tmp_path / "rel"),
                "--dataset-licenses",
                "own photos",
                "--min-recall",
                "fod=0.8",
            ]
        )
        == 0
    )
    assert "modal volume put --force runwayai-weights" in capsys.readouterr().out
