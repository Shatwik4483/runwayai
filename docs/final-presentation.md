# RunwayAI — Final Presentation Outline

Twelve slides for a 15-minute talk plus the live demo (`docs/demo-script.md`).
Numbers in angle brackets come from `ml/models/release/<model_version>/release.json`
and must be filled in from the released model, not estimated.

---

### 1. Title

**RunwayAI: AI-assisted runway inspection and defect monitoring**
Team names, supervisor, institution, date.
*Notes:* one sentence on what the system does and that it is an academic
decision-support prototype, not a certified inspection authority.

### 2. The problem

* Runway surface defects and foreign object debris (FOD) cause aircraft damage and delays.
* Manual inspections are time-consuming, and findings live in paper forms and photos.
* Goal: faster, consistent, traceable inspections with a human always in the loop.

### 3. What RunwayAI does

Inspect → Detect → Review → Assess severity → Compare over time → Report.
Five defect classes: surface crack, pothole / deterioration, FOD, standing water,
marking deterioration.

### 4. Architecture

React + FastAPI on **Vercel** · Postgres, Auth and private Storage on **Supabase**
· YOLO inference on **Modal** · ReportLab PDFs · Recharts dashboards. No Docker.
*Notes:* browser uploads straight to Storage; the API sends the inference
service a short-lived signed URL; RLS on all 9 tables.

### 5. Dataset

Sources and their licences, image counts per class and split
(`release.json` → `dataset_counts`), labelling approach, the runway-specific
augmentation preset.

### 6. Model and training

YOLO `<base_model>` at `<imgsz>` px, `<epochs>` epochs on an RTX 3050 (6 GB),
per-class thresholds tuned on the validation split, optional tiling for small FOD.

### 7. Results (test split)

Table: precision, recall, F1, mAP@0.5, mAP@0.5:0.95, overall and per class,
and latency on CPU / GPU (`ml/evaluation/benchmark.py`).
*Notes:* say clearly that these are dataset metrics, not field validation;
show one good and one failure example from `error_analysis.py --save-examples`.

### 8. Human review and severity

Confirm / false positive / missed-defect boxes. Rule-based severity from
category, relative size, clustering and runway section; confidence is never
used. Inspector overrides need a note; criteria are "verified" only with an
admin approval reference.

### 9. Historical comparison and reports

RANSAC homography alignment with explicit uncertainty; size and severity trend
per matched defect; aviation-style PDF reports in private storage.

### 10. Engineering quality

Tests: backend `<n>`, ML `<n>`, frontend `<n>`, run in GitHub Actions on every
push. Readiness endpoint and scheduled production smoke test. Pinned model
release with SHA-256 so the deployed model is exactly the evaluated one.

### 11. Limitations and future work

Dataset size and diversity; photos rather than continuous vehicle video;
severity defaults need airport-approved criteria; no field trial yet.
Future: drone or vehicle capture, segmentation for crack length and width,
integration with maintenance systems, field validation with an airport operator.

### 12. Live demo and questions

Switch to the production app (`docs/demo-script.md`). Fallback: recorded run.
