# YOLO Training & Evaluation (Phases 3-4)

Requires a prepared dataset from `ml/datasets/prepare_dataset.py` (Phase 2):
`ml/datasets/processed/data.yaml` with `train`, `val` and `test` splits.
Classes, in id order: `surface_crack`, `pothole_deterioration`, `fod`,
`standing_water`, `marking_deterioration` (the last two added in Phase 4).

## Setup on Windows with an RTX 3050 (6 GB)

```powershell
python -m venv ml\.venv
ml\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r ml\requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Train

```powershell
python ml\training\train.py --model yolo11n.pt --epochs 100 --imgsz 640 --device 0
```

* Batch size defaults to what fits in 6 GB with mixed precision: 16 at 640,
  8 at 960, 4 at 1280. Lower it with `--batch` if you hit CUDA out-of-memory.
* `--imgsz 1280` helps small FOD but trains about 4x slower.
* `--workers 2` is the default because Windows data loaders are slow to spawn.
* Early stopping after 25 epochs without improvement (`--patience`).
* Try `yolo11s.pt` once `n` works; `m` is usually too large for 6 GB at 1280.
* `--preset runway` (default) uses runway-specific augmentation: no vertical
  flips, small rotation, strong brightness jitter, tight hue (paint and water
  colour matter). `--preset ultralytics` restores library defaults for an A/B run.
* `--cos-lr`, `--cache ram`, `--freeze 10` (small datasets) and `--resume`
  (pass the run's `last.pt` as `--model`) are available.
* To add the Phase 4 classes to a Phase 3 model, fine-tune it:
  `--model ml\models\runway_defect_yolo.pt --epochs 60`.

## Tune thresholds and analyse errors (Phase 4)

```powershell
# per-class thresholds on VAL (keep FOD recall >= 0.8), saved into the .pt.json sidecar
python ml\evaluation\error_analysis.py --split val --device 0 --tune-thresholds --min-recall fod=0.8
# then the honest numbers on TEST, at those thresholds, with example images
python ml\evaluation\error_analysis.py --split test --device 0 --save-examples 25
```

The report explains every error: false positives are `duplicate`,
`class_confusion`, `localization` or `background`; false negatives are
`wrong_class`, `poor_localization` or `missed`; recall is split by object
size (small / medium / large) and a confusion table shows which class took
which. Add `--tile-size 640` to evaluate tiled inference for small FOD before
enabling `YOLO_TILE_SIZE` in the service. Never tune on the test split.

Outputs:

* `ml/runs/<model_version>/` – Ultralytics curves, confusion matrix, weights
* `ml/models/runway_defect_yolo.pt` – best weights, loaded by the service
* `ml/models/runway_defect_yolo.pt.json` – model_version, classes, dataset
  manifest hash and counts, validation P/R/mAP

Weights, runs and datasets are git-ignored. Share weights through Supabase
Storage or a release asset, not git.

## Evaluate on the held-out test split

```powershell
python ml\evaluation\evaluate.py --weights ml\models\runway_defect_yolo.pt --device 0
```

Writes `runway_defect_yolo_test_report.json` with overall and per-class
precision, recall, F1, mAP@0.5, mAP@0.5:0.95 and per-image latency. These are
dataset metrics, not proof of field performance on real runways.

## Release the final weights (Phase 10)

```powershell
python ml\training\release_model.py --dataset-licenses "<dataset>: <licence>" --min-map50 0.40 --min-recall fod=0.80
```

Refuses to release without the sidecar, a test-split report newer than the
training run, a category for every class, the metric gates and a dataset
licence note. Writes `ml/models/release/<model_version>/` with `release.json`
(SHA-256 of every file, metrics, classes, dataset hash, git commit) and
`release.env` (`YOLO_MODEL_SHA256` etc. for the inference host). Then follow
`docs/phase10-deployment-demonstration.md`, step 3.

## Optional: ONNX export for CPU-only hosting

```powershell
python ml\training\export_onnx.py --weights ml\models\runway_defect_yolo.pt
```

Point `YOLO_MODEL_PATH` at the `.onnx` file (needs `pip install onnxruntime`).
