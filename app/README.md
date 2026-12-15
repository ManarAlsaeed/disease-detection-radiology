# app/ — Streamlit app, backend and worklist database (Member 2)

The system assists radiologists and does not replace them. It is limited by its training data.

## Files

| File | Role |
|---|---|
| `app.py` | Streamlit user interface only (pages: Dashboard, Upload & Analyze, Worklist, Export) |
| `inference.py` | Checks the uploaded file, then calls `predict()` from `model/predict.py` |
| `db.py` | SQLite database: save cases, worklist order, status flow, urgency rule, CSV export |
| `test_db.py` | Tests for `db.py` and the upload checks (no PyTorch needed) |
| `report.py` | Printable one-page report of a result (PDF or PNG), matplotlib only |
| `api.py` | REST API (FastAPI) using the same `inference.py` and `db.py`; also serves the phone page `/mobile` |
| `mobile.html` | Phone page: take a photo of the X-ray, it is uploaded and analyzed automatically |
| `start_all.ps1` | Starts the API and the Streamlit app together (Windows) |
| `test_api.py` | Tests for the API with a fake model (no checkpoint needed) |
| `auth.py` | Accounts for the online demo (sign up, log in, phone tokens); off on the laptop |
| `test_auth.py` | Tests for accounts: each user sees only their own cases |
| `seed_demo.py` | Fills the worklist with real test images for a demo |
| `pick_test_images.py` | Copies a few TEST-set images from the Kaggle dataset into a demo folder |

`app.py` never talks to SQLite or PyTorch directly, so a FastAPI API can reuse
`inference.py` and `db.py` later without rewriting them.

## Setup and run (Windows, from the repository root)

```powershell
.venv\Scripts\activate
# model checkpoint from Google Drive -> model\checkpoints\efficientnet_b0_8ep_best.pt
streamlit run app/app.py      # opens http://localhost:8501
python app/test_db.py         # runs the tests
```

## Upload rules

- PNG or JPG/JPEG only, maximum 10 MB, minimum 64x64 pixels.
- Empty, damaged or fake image files show a clear error message instead of crashing.
- `predict()` warnings (for example a colored image, which may not be an X-ray) are shown to the user.

## AI explanation (model/explain.py, Member 1)

After a result is shown (Upload page, and "Explain this result" in the Worklist case view), the app
shows a plain-language explanation and lets the user ask questions about that result. It uses only
the output of `predict()` (no image, no patient data) and refuses diagnosis/treatment questions.
Backend: environment variable `EXPLAIN_BACKEND` (default `template`, offline, works everywhere;
`ollama` needs Ollama installed on that computer). API: `GET /cases/{id}/explain`,
`POST /cases/{id}/ask` with `{"question": "..."}`.

## Phone capture (mobile web)

```powershell
pip install "qrcode[pil]"                                    # once, for the QR code
powershell -ExecutionPolicy Bypass -File app\start_all.ps1   # starts API + Streamlit
```
On the laptop, open the **Phone capture** box in the sidebar and scan the QR code with the phone
(phone and laptop on the same Wi-Fi). Or open `http://<laptop-ip>:8000/mobile` on the phone.
**Take X-ray photo** opens the camera; after the photo, the page resizes it, uploads it to
`/analyze?source=phone`, shows the prediction, heatmap, explanation and report links, and adds the
case to the worklist (marked 📱 on the laptop). The first time, Windows may ask to allow Python
through the firewall: choose **Private networks**.
If `predict()` returns a warning (for example a coloured photo, which may not be an X-ray), the
image is **not added automatically** (phone page and laptop upload page): a red message says the
prediction is not reliable and **"It is a chest X-ray: add anyway"** adds it. Priority is never
changed automatically. Test or invalid cases can be removed in the Worklist (**Remove this case**,
API `DELETE /cases/{id}`).
Limitation: the model was trained on digital images; phone photos of a screen or film were not
tested (glare, angle, colour), so results can be less reliable. The page says so.

## Printable report

After a result (Upload page) and in the Worklist case view: **Report (PDF)** for printing and
**Report (PNG)** as an image. One A4 page: case info, X-ray and heatmap, prediction, confidence,
urgency, probabilities, AI explanation, image-check warnings, radiologist review box (final label
or blank lines to fill in, signature line) and the disclaimer. No patient data is shown (the system
stores none). API: `GET /cases/{id}/report?fmt=pdf|png`.

## Worklist

- AI order (default): `urgency_score` descending, ties by `uploaded_at` ascending (oldest first).
- FIFO order (baseline): `uploaded_at` ascending.
- The Worklist page has a **Reading order** switch: AI priority, FIFO, or **Compare FIFO vs AI**,
  which shows each case's position in both orders and the average position of COVID cases.
  `db.compare_orders()` returns the same table.
- Status flow: `pending -> in_review -> done` (a case in review can go back to `pending`).
- `predict()` warnings (for example a colored image) are stored in the `warnings` column
  (joined by `; `) and shown as ⚠️ in the worklist. A warning does **not** change the priority:
  the radiologist decides.
- `done` requires the radiologist label (one of the 4 classes) and sets `read_at`. The radiologist
  can also write a short **note** (optional, max 500 characters); it is shown in the app, returned
  by the API (`POST /cases/{id}/done` with `{"radiologist_label": ..., "note": ...}`) and printed
  in the report.
- **Filters** (AI prediction, source, only flagged) hide rows from the screen only; the queue
  order is not changed.
- **waiting** column = minutes since arrival (until `read_at` for done cases), `db.waiting_minutes()`.
- **🔄 Live** switch: the table refreshes every 10 seconds and a small message pops up when a new
  case arrives (for example from the phone).
- Times are ISO 8601 with timezone, for example `2026-10-13T21:30:05+03:00`.

## Batch upload

**Upload & Analyze -> Several images**: up to 30 X-rays at once. Each one is checked and analyzed;
images with a warning (may not be an X-ray) are held and not added, and broken files show the
reason. The result table shows the prediction, urgency and case number of each file.

## Model & Study page

Shows the model test results, the cost-sensitive threshold and the simulation, read directly from
`analysis/evaluation/results/` (no numbers are typed in the app). If
`results/validation_tuned/` exists, the threshold tab lets you switch between the two versions.
Re-run the analysis scripts and the page updates by itself.

## Accounts and online demo

Accounts are **off** on the laptop (nothing changes, no login). They are turned on with the
environment variable `XRAY_AUTH=1`, which the online demo uses:

- Anyone can create an account (username + password, at least 8 characters). Passwords are
  stored only as a salted PBKDF2-SHA256 hash (`app/auth.py`).
- Every case has an `owner`; each user sees **only their own cases** (app, API and CSV).
- **Phone capture** gives a personal link with a token (valid 12 hours); the phone page sends
  it with every request. API users can get a token with `POST /login`.
- Demo limit: 100 cases per account. A banner tells users not to upload real patient data.
- Tests: `python app/test_auth.py`.

### Online demo on Streamlit Community Cloud (free, used now)

- Main file: `app/app.py`, Python 3.11. Cloud reads `app/requirements.txt` (CPU PyTorch) and
  `packages.txt` (Linux libraries for OpenCV).
- The model file is not in GitHub: it is downloaded once from `MODEL_URL` (a Hugging Face
  model repo) by `inference.ensure_checkpoint()`.
- Secrets (App -> Settings -> Secrets): see `deploy/streamlit_cloud/secrets.toml.example`
  (`XRAY_AUTH=1`, `DATABASE_URL`, `APP_ONLY=1`, `MODEL_URL`, `PUBLIC_URL`).
- With `DATABASE_URL` set to the Supabase PostgreSQL Session Pooler URI, account credentials
  (salted PBKDF2 hashes) and phone tokens are stored in Supabase and survive Streamlit Cloud
  restarts/sleep. Without it, local development uses SQLite. The hosted app deliberately fails
  at startup if `XRAY_AUTH=1` but `DATABASE_URL` is missing; it must never silently use the
  temporary Streamlit filesystem for public accounts.
- The current migration makes **accounts and tokens** persistent. The worklist cases and their
  uploaded image/heatmap files still use the existing local SQLite/filesystem storage and are
  not yet persistent across cloud restarts. Do not upload real patient images or personal data.
- Streamlit Cloud runs only Streamlit, so the separate phone page is not used there
  (`APP_ONLY=1`): the phone opens the same site, logs in, and uploads (camera) in
  **Upload & Analyze**.
- The cloud disk is temporary: accounts and cases are lost when the app restarts or sleeps.

`deploy/huggingface/` (Docker + nginx, also serves the phone page at `/api/mobile`) is kept
for a server that can run Docker; Hugging Face Docker Spaces now need a paid plan.

## Urgency rule

`urgency_score = sum(probability[class] * SEVERITY[class])`, range 0 to 1.
The weights are placeholders (COVID 1.0, Viral Pneumonia 0.7, Lung_Opacity 0.5, Normal 0.1)
and live only in `SEVERITY` in `db.py`. When Member 3 sends the final rule: edit `SEVERITY`,
then run `python -c "import sys; sys.path.insert(0,'app'); import db; print(db.recompute_urgency())"`
to update cases already stored.

## CSV export for the simulation (Member 3)

Page **Export** -> **Download worklist.csv**, or in Python `db.export_csv("worklist.csv")`.
Columns: `case_id, uploaded_at, review_started_at, read_at, predicted_class, p_covid, p_lung_opacity,
p_normal, p_viral_pneumonia, urgency_score, status`. The 4 probabilities let the simulation recompute
`urgency_score` with the same rule and check that it matches the app.
`review_started_at` = when the radiologist pressed Start review (empty if not started).
All cases are included (also `done`, which have `read_at`).

## Database columns

`case_id, image_path, heatmap_path, uploaded_at, read_at, predicted_class, p_covid,
p_lung_opacity, p_normal, p_viral_pneumonia, confidence, urgency_score, status,
radiologist_label, model_name, review_started_at, warnings, source, note, owner`.
`model_name`, `review_started_at`, `warnings`, `source`, `note` and `owner` were added later; older `cases.db` files are
upgraded automatically.

## REST API (FastAPI)

```powershell
pip install fastapi uvicorn python-multipart httpx
uvicorn app.api:app --reload        # from the repository root
python app/test_api.py              # API tests
```

Open http://127.0.0.1:8000/docs to try every endpoint in the browser.

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Check that the API is running |
| POST | `/analyze?save=true` | Upload an image (form field `file`), get the prediction, add it to the worklist |
| GET | `/cases?include_done=false&order=ai` | Worklist, `order=ai` (urgency) or `order=fifo` |
| GET | `/compare` | Position of each case in FIFO vs AI order |
| GET | `/cases/{id}` | One case |
| GET | `/cases/{id}/image`, `/cases/{id}/heatmap` | Stored images (PNG) |
| POST | `/cases/{id}/start_review` | `pending -> in_review` |
| POST | `/cases/{id}/release` | `in_review -> pending` |
| POST | `/cases/{id}/done` | `in_review -> done`, body `{"radiologist_label": "COVID"}` |
| GET | `/export.csv` | CSV for the simulation |

Errors: `400` bad upload, `404` unknown case, `409` status move not allowed, `500` model error.
The API and the Streamlit app share the same `cases.db`.

## Demo data

Get test images (only images from the test split, using the test predictions CSV from Drive):
```powershell
python app/pick_test_images.py --csv "<efficientnet_b0_test_probs.csv>" --dataset "<COVID-19_Radiography_Dataset>" --out "<demo_images>" --per-class 5
```
Then fill the worklist:

```powershell
python app/seed_demo.py "C:\path\to\demo_images" --n 20 --minutes 3 --reset
```
Analyzes each image with the real model and adds it with spread-out arrival times in random
order, so FIFO and AI orders differ. Sub-folders named after the classes let the script print
the true class next to the prediction. Use test-set images only. `--reset` deletes all cases
first (asks for confirmation).

## Privacy

`app/cases.db` and `app/storage/` (patient images) are in `.gitignore`. Never commit them.
