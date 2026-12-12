# RunwayAI — Final Demonstration Script

A 12–15 minute live walkthrough of the production deployment, followed by Q&A.
Two presenters: **A** drives the app, **B** narrates and covers the AI/ML parts.
Run it end to end on production at least once before the day.

## Before the demo

**One day before**

* Production is green: `python scripts/smoke_test.py --app-url <vercel-url> --inference-url <modal-url> --expect-yolo --expect-model <model_version>`.
* Accounts (created in Supabase → Authentication → Users, Auto Confirm):
  `admin.demo@…` (admin), `inspector.demo@…` (inspector), `viewer.demo@…` (viewer).
* Data, created as the inspector:
  * Airport and runway (Runway Monitoring), e.g. a training airfield and runway `09/27`.
  * **Baseline inspection** of runway section "Touchdown zone 09" dated a few
    weeks earlier, 2–3 photos, analysed and reviewed (one defect confirmed, one
    marked false positive).
  * **Photos for the live run**: 2 test-split photos of the **same section** that
    show clear defects (a crack and a FOD item work well). Use photos you are
    allowed to show; keep them on the presenting laptop.
* A screen recording of the full run, in case the network fails.

**30 minutes before**

* Warm the inference service: run the smoke test with `--inference-url`, or
  redeploy with `RUNWAYAI_MODAL_MIN_CONTAINERS=1` for the session.
* Sign in as the inspector in one browser profile and the viewer in another.
* Open Settings → Deployment Readiness: it must say **Ready** and show the model version.

## Walkthrough

| # | Time | Screen | Presenter does | Talking points |
|---|---|---|---|---|
| 1 | 1:00 | Settings → Deployment Readiness | Show the checks and the model version | Vercel (React + FastAPI), Supabase (Auth, Postgres with RLS, private Storage), YOLO on a separate Modal service. Readiness proves each part is connected and that real model output, not demo output, is being served. |
| 2 | 1:00 | Overview | Point at the tiles and charts | Activity, defect categories, severity distribution, runway hotspots (Recharts). The header shows whether live AI mode is on. |
| 3 | 2:00 | New Inspection | Choose airport and runway, section "Touchdown zone 09", today's date; drop the 2 photos | Photos go straight from the browser to a private Supabase bucket; the API never receives the bytes (Vercel's 4.5 MB request limit). |
| 4 | 1:30 | Inspection detail → **Run AI Analysis** | Start analysis, wait for boxes | The API sends the service a 5-minute signed URL; the service runs OpenCV preprocessing and YOLO and returns boxes, confidences and an annotated image. |
| 5 | 2:30 | Defect Analysis | Zoom into a box; confirm one defect; mark a wrong one as false positive; draw one **missed defect** | Human-in-the-loop: every detection is reviewed. FP/FN chart and per-model filters feed the error analysis used to tune per-class thresholds. |
| 6 | 1:30 | Defect inspector → **Why this severity?** | Open the factor table; override one level with a note | Severity is rule-based and transparent: category baseline, size relative to the photo, clustering, runway section. Confidence is never used. Defaults are preliminary (asterisk) until an admin ties criteria to an approval reference. |
| 7 | 1:00 | Severity dashboard | Show priority table and charts | What a maintenance planner would look at first. |
| 8 | 1:30 | Historical Comparison | Baseline = earlier inspection, current = today; **Run Comparison** | ORB/AKAZE/SIFT + RANSAC homography aligns the two photos; matched defects show size and severity change. If alignment is weak the result is flagged uncertain rather than guessed. |
| 9 | 1:00 | Reports → **Generate PDF Report** | Generate and open the PDF | ReportLab PDF stored in a private bucket and opened through a signed URL. |
| 10 | 0:30 | Viewer browser | Open the same inspection | RBAC: the viewer can read, but write actions are refused by the API role guards and by RLS (try one to show the error). |

## If something goes wrong

| Symptom | What to say / do |
|---|---|
| Analysis times out on the first try | Cold start of the inference container. Click **Run AI Analysis** again; the second call is fast. (Avoid it by warming the service.) |
| Readiness shows **Degraded** with demo mode | Say so: results are labelled DEMO and are not AI detections. Continue; the rest of the workflow is identical. |
| No defects found on a photo | Expected sometimes: use the second prepared photo, and mention the model's recall from `release.json`. |
| Comparison says "uncertain" or "unreliable" | That is the honest output when photos are taken from different angles; explain why the system refuses to guess. |
| Network or Vercel down | Switch to the recording. |

## Likely questions

* **How accurate is it?** Quote the test-split numbers from `release.json`
  (overall and per class, especially FOD recall). They are dataset metrics, not
  field validation.
* **Can it decide whether a runway is safe?** No. It is a decision-support
  prototype; every detection and severity needs a qualified inspector.
* **Why is severity not based on confidence?** Confidence is how sure the model
  is about what it sees, not how dangerous it is.
* **Why a separate inference service?** PyTorch + Ultralytics exceed Vercel's
  function size limit, and a GPU is optional on Modal.
* **What about data privacy?** Private buckets, short-lived signed URLs, RLS on
  every table, service-role key only on the server.
* **Licence?** GNU AGPL-3.0; Ultralytics YOLO is AGPL-3.0 as well (see `THIRD_PARTY_NOTICES.md`).
