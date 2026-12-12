# Phase 10 — Deployment & Demonstration

Phase 10 takes RunwayAI from "runs on a laptop" to a production deployment on
**Vercel + Supabase + a separate inference service on Modal**, with a pinned,
auditable model release, automated checks that the deployment is wired
correctly, and the material for the final demonstration.

> No Docker anywhere: Vercel and Supabase are managed, and Modal builds the
> inference runtime from the Python definition in `ml/deploy/modal_app.py`.

## 1. What was built

| Area | What | Where |
|---|---|---|
| Model release gate | `release_model.py` packages trained weights only when the `.pt.json` sidecar and a **test-split** report exist, the report is newer than the training run, every class maps to a RunwayAI category, optional mAP / per-class recall gates pass and a dataset licence note is given. Writes `ml/models/release/<model_version>/` with `release.json` (SHA-256 of every file, test and val metrics, classes, dataset hash, licences, git commit) and `release.env`. | `ml/training/release_model.py`, `ml/tests/test_release_model.py` |
| Pinned weights on the host | The inference service verifies `YOLO_MODEL_SHA256` before loading, or downloads `YOLO_MODEL_URL` (https only, hash required, size cap, atomic rename). A file that fails its hash is never loaded: `INFERENCE_MODE=yolo` refuses to start, `auto` falls back to the labelled demo detector with a warning. | `ml/inference/weights.py`, `ml/inference/app.py`, `ml/tests/test_weights.py` |
| Inference hosting | Modal app serving the existing FastAPI service: CPU by default or a GPU (`RUNWAYAI_MODAL_GPU=T4`), weights on a Modal volume, secrets in a Modal secret, `INFERENCE_MODE=yolo` by default. | `ml/deploy/modal_app.py`, `ml/tests/test_modal_app.py` |
| Readiness endpoint | `GET /api/v1/health/ready` checks configuration (Supabase keys, JWT verification, CORS, inference mode and key), that Supabase answers for tables from migrations 0001 and 0005, and that the inference service is up **and running the mode the backend expects**. `ready` / `degraded` → 200, `not_ready` → 503. Never returns secret values. | `backend/app/services/readiness_service.py`, `backend/app/api/v1/health.py`, `backend/tests/test_readiness.py` |
| Readiness in the UI | Settings → "Deployment Readiness" lists every check and the model actually loaded. | `frontend/src/components/DeploymentReadiness.tsx`, `frontend/src/pages/SettingsPage.tsx` |
| Smoke test | Standard-library script for any deployment: SPA served with security headers, deep-link fallback, API health, anonymous calls refused, readiness, inference `/health` and key enforcement. `--expect-yolo` / `--expect-model` fail if demo output or the wrong model is serving. | `scripts/smoke_test.py`, `backend/tests/test_smoke_script.py` |
| CI | GitHub Actions: backend pytest, ML pytest (no PyTorch), frontend Vitest + type check + build on every push/PR; scheduled production smoke test (also keeps a Free Supabase project active). | `.github/workflows/ci.yml`, `.github/workflows/production-smoke.yml` |
| Demonstration material | Step-by-step demo script with fallbacks, and the final presentation outline with speaker notes. | `docs/demo-script.md`, `docs/final-presentation.md` |

No database migration is needed for Phase 10. Migrations `0001`–`0007` must be
applied to the production project (step 2).

## 2. Production runbook

Do the steps in order. Each ends with a check.

### Step 1 — Train and release the final weights (AI/ML engineer, RTX 3050)

```powershell
ml\.venv\Scripts\Activate.ps1
python ml\training\train.py --model yolo11n.pt --epochs 100 --imgsz 640 --device 0
python ml\evaluation\error_analysis.py --split val --device 0 --tune-thresholds --min-recall fod=0.8
python ml\evaluation\evaluate.py --weights ml\models\runway_defect_yolo.pt --split test --device 0
python ml\training\release_model.py --dataset-licenses "<dataset>: <licence>; <dataset>: <licence>" --min-map50 0.40 --min-recall fod=0.80
```

The gate values above are examples: agree real ones with your supervisor and
write them in the report. The release folder is git-ignored; keep it (and
`release.json`) with the project records.

**Check:** `ml\models\release\<model_version>\release.json` exists and its
`test_metrics.overall` are the numbers you will present.

If trained weights are not ready in time, every step below still works with
`RUNWAYAI_MODAL_INFERENCE_MODE=demo` and `AI_INFERENCE_MODE=demo`. Results are
then stored and shown as labelled demo output, never as AI detections, and the
readiness check reports `degraded`.

### Step 2 — Supabase production project

1. Create a **separate** project for production (keep the dev project for development).
2. SQL Editor: run `supabase/migrations/0001_initial_schema.sql` through
   `0007_phase8_reports_storage.sql` in order (or `supabase link` + `supabase db push`).
3. Authentication → URL Configuration: Site URL = your Vercel production URL;
   Redirect URLs: `https://<your-app>.vercel.app/**` and `http://localhost:5173/**`.
4. Create the demo accounts under Authentication → Users → Add user, with
   Auto Confirm on (the built-in email sender is rate-limited and meant for testing).
5. Make the first admin (an admin cannot be self-assigned at sign-up). In the SQL Editor:
   ```sql
   update public.profiles set role = 'admin' where email = '<admin email>';
   ```
   Further role changes can then be made in Settings → Operator Role Management.

**Check:** Table Editor shows 9 tables with RLS enabled; Storage shows the 3 private buckets.

### Step 3 — Inference service on Modal

From the repo root, on your own machine (needs a Modal account):

```powershell
pip install modal
modal setup
modal volume create runwayai-weights
modal volume put --force runwayai-weights ml\models\release\<model_version>\runway_defect_yolo.pt /runway_defect_yolo.pt
modal volume put --force runwayai-weights ml\models\release\<model_version>\runway_defect_yolo.pt.json /runway_defect_yolo.pt.json
modal secret create runwayai-inference INFERENCE_API_KEY=<long random string> YOLO_MODEL_SHA256=<release.env> YOLO_MODEL_METADATA_SHA256=<release.env> INFERENCE_ALLOWED_IMAGE_HOSTS=<project-ref>.supabase.co
modal deploy ml\deploy\modal_app.py
```

* `modal deploy` prints the URL, `https://<workspace>--runwayai-inference-web.modal.run`.
* Add `YOLO_*` tuning variables (for example `YOLO_TILE_SIZE=640`) to the secret
  only if you evaluated them with `error_analysis.py`.
* GPU: set `RUNWAYAI_MODAL_GPU=T4` in your shell before `modal deploy`. CPU is
  enough for a demo; measure with `ml/evaluation/benchmark.py`.
* To replace the model later: `volume put --force` the new files, update the
  hashes in the secret (`modal secret create ... --force`), and `modal deploy` again.

**Check:** `https://<modal-url>/health` returns `"inference_mode": "yolo"` and
your `model_version`.

### Step 4 — Vercel

1. Import the repository; Root Directory `.` (the root `vercel.json` builds
   `frontend/` and routes `/api/*` to `api/index.py`).
2. Environment variables (Production):

| Variable | Value |
|---|---|
| `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY` | production project URL and anon key |
| `VITE_API_BASE_URL` | `/api/v1` |
| `APP_ENV` | `production` |
| `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY` | production project (service role is server-only, never `VITE_`) |
| `SUPABASE_JWT_SECRET` or `SUPABASE_JWKS_URL` | JWT verification |
| `AI_INFERENCE_MODE` | `yolo` (or `demo` for a rehearsal without weights) |
| `AI_INFERENCE_SERVICE_URL` | the Modal URL from step 3 |
| `AI_INFERENCE_API_KEY` | the same value as `INFERENCE_API_KEY` in the Modal secret |
| `CORS_ORIGINS` | `https://<your-app>.vercel.app` |

3. Deploy `main` to Production.

**Check:** `https://<your-app>.vercel.app/api/v1/health/ready` returns `"status": "ready"`.

### Step 5 — Smoke test and monitoring

```powershell
python scripts\smoke_test.py --app-url https://<your-app>.vercel.app --inference-url https://<modal-url> --expect-yolo --expect-model <model_version>
```

Then set the repository variables `RUNWAYAI_APP_URL`, `RUNWAYAI_INFERENCE_URL`
and `RUNWAYAI_EXPECT_YOLO=true` so `production-smoke.yml` repeats this every
second day.

**Check:** `RESULT: OK`. Then do one full run of `docs/demo-script.md` on the
production URL with the demo accounts.

## 3. Go-live checklist

- [ ] Final weights released with `release_model.py`; `release.json` archived; dataset licences recorded
- [ ] Production Supabase project, migrations 0001–0007 applied, first admin set, demo accounts created
- [ ] Modal service deployed, `/health` shows `yolo` and the released `model_version`
- [ ] Vercel production variables set; `APP_ENV=production`; `/api/v1/health/ready` is `ready`
- [ ] `scripts/smoke_test.py --expect-yolo --expect-model <version>` passes
- [ ] CI green on `main`; scheduled smoke test configured
- [ ] Demo data prepared (see `docs/demo-script.md`), full rehearsal done on production
- [ ] Day of the demo: warm the service (`--inference-url` smoke test, or deploy with `RUNWAYAI_MODAL_MIN_CONTAINERS=1`); fallback recording ready

## 4. Limits to know before the demo

* **Cold start.** With `min_containers=0`, the first request after about 5 idle
  minutes starts a container and loads PyTorch and the weights. That can take
  longer than the backend's 25 s inference timeout (Vercel functions stop at
  30 s), so the first analysis may fail with a timeout. Warm the service first
  or keep one container running during the demo (it bills while idle).
* **Supabase Free pauses** a project after a week without activity. The
  scheduled smoke test queries the database every second day; confirm in the
  dashboard that the project stays active, or upgrade for the demo period.
* **Readiness checks what the REST API can see.** It proves tables from 0001
  and 0005 exist; indexes and storage policies from 0006/0007 are not visible
  to it, so apply all migrations as listed.
* **Metrics are dataset metrics.** The released numbers come from the test
  split of the collected dataset; they are not evidence of field performance on
  real runways, and every detection still needs human verification.

## 5. Verification done for this phase

* Backend: 77 tests pass (52 before Phase 10), ML: 93 (65 before), frontend
  Vitest: 9 (6 before); type check and production build pass; workflows pass `actionlint`.
* The smoke test was run against a local stack (Vite preview + FastAPI in
  production mode + inference service in demo mode): it correctly failed
  readiness for an unreachable Supabase and for a backend in `yolo` mode
  talking to a demo service.
* `ml/deploy/modal_app.py` was imported with the Modal client (1.7.0) to check
  the app definition. It has **not** been deployed: that needs your Modal account.
* Not verifiable without your accounts and data: training the final weights, the
  Supabase production project, the Vercel production deployment and the first
  run of the GitHub Actions workflows.
