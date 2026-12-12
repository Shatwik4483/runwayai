# RunwayAI — Vercel + Supabase Setup & Deployment Guide

> **Note:** RunwayAI intentionally avoids Docker and Docker Compose. Local development and cloud deployment run natively on **Vercel**, **Supabase**, **Node.js**, and **Python**.

---

## 1. Supabase Project Setup

1. Create a new project in [Supabase](https://supabase.com/).
2. In **SQL Editor** (or via Supabase CLI `supabase db push`), execute the migrations in order:
   - `supabase/migrations/0001_initial_schema.sql`
   - `supabase/migrations/0002_rls_and_storage.sql`
   - `supabase/migrations/0003_phase3_detections.sql` (Phase 3: nullable confidence for demo rows, `unassessed` severity, `is_demo`)
   - `supabase/migrations/0004_phase4_defect_review.sql` (Phase 4: `detection_source`, review status/reviewer fields, `analysis_params`)
   - `supabase/migrations/0005_phase5_severity.sql` (Phase 5: severity score/factors/source/override columns, `severity_criteria` table with admin-only RLS)
   - `supabase/migrations/0006_phase6_rbac_and_history.sql` (Phase 6: history indexes & storage read policy aligned with inspection visibility)
   - `supabase/migrations/0007_phase8_reports_storage.sql` (Phase 8: owner/admin upload policies on `inspection-reports` bucket)
3. Verify in the Supabase Dashboard:
   - **Tables (`public`):** `profiles`, `airports`, `runways`, `inspections`, `inspection_images`, `defects`, `inspection_comparisons`, `reports`, `severity_criteria` (Phase 5).
   - **Row Level Security:** Enabled on all 9 tables.
   - **Storage Buckets (Private):** `inspection-originals`, `inspection-annotated`, `inspection-reports`.
4. Under **Authentication -> URL Configuration**:
   - Set **Site URL** to your Vercel production URL (or `http://localhost:5173` during local dev).
   - Add **Redirect URLs**: `https://*.vercel.app/**` and `http://localhost:5173/**` (required for password recovery and email confirmation redirects). For production, prefer your exact domain (`https://<your-app>.vercel.app/**`) over the wildcard.

---

## 2. Vercel Project Setup

1. Import the public GitHub repository (`RunwayAI`) into [Vercel](https://vercel.com/).
2. Leave **Root Directory** as `.` (the root `vercel.json` builds `frontend/` and routes `/api/*` to `api/index.py`).
3. Configure **Environment Variables** in Vercel Project Settings:

### Public / Frontend Build Variables (`VITE_*`)
- `VITE_SUPABASE_URL` — Project URL (`https://<ref>.supabase.co`)
- `VITE_SUPABASE_ANON_KEY` — Supabase `anon` public key
- `VITE_API_BASE_URL` — `/api/v1`

### Server-Only / Backend Variables (Never prefix with `VITE_`)
- `SUPABASE_URL`
- `SUPABASE_ANON_KEY`
- `SUPABASE_SERVICE_ROLE_KEY` *(Keep strictly server-side!)*
- `SUPABASE_JWT_SECRET` *(or `SUPABASE_JWKS_URL`)*
- `SUPABASE_BUCKET_ORIGINALS=inspection-originals`
- `SUPABASE_BUCKET_ANNOTATED=inspection-annotated`
- `SUPABASE_BUCKET_REPORTS=inspection-reports`
- `APP_ENV=production` *(enables the production checks in `GET /api/v1/health/ready`)*
- `AI_INFERENCE_MODE=demo` *(switch to `yolo` once the inference service serves released weights, Phase 10)*
- `AI_INFERENCE_SERVICE_URL` *(URL of independent YOLO inference host)*
- `AI_INFERENCE_API_KEY`
- `CORS_ORIGINS` *(comma-separated allowed origins)*

4. Enable automatic deployments:
   - `main` branch -> **Production**
   - Feature / development branches -> **Preview Deployments**

---

## 3. Independent AI Inference Service (Phase 3+)

Vercel Python functions have a 500 MB bundle limit and short execution timeouts, and PyTorch + Ultralytics do not fit. Therefore, `ml/inference/` (PyTorch + Ultralytics YOLO + OpenCV) runs as an independent service and communicates with the Vercel FastAPI backend via short-lived signed Supabase image URLs.

The supported host is **Modal** (`ml/deploy/modal_app.py`, CPU or GPU, no Dockerfile). Any other Python host that keeps a process warm also works: run `uvicorn inference.app:app` from `ml/` and provide the weights with `YOLO_MODEL_URL` + `YOLO_MODEL_SHA256`.

---

## 4. Production Go-Live (Phase 10)

Step-by-step production runbook (final weights release, separate Supabase production project, first admin, Modal deployment, Vercel variables, smoke test, scheduled monitoring) and the go-live checklist: [phase10-deployment-demonstration.md](phase10-deployment-demonstration.md).

After every production deploy:

```powershell
python scripts\smoke_test.py --app-url https://<your-app>.vercel.app --inference-url https://<modal-url> --expect-yolo
```

`GET /api/v1/health/ready` returns `ready`, `degraded` (e.g. demo mode) or `not_ready` (HTTP 503) with every check listed.
