# Bangla Speech Emotion Recognition — Web App

Upload or record a sentence → the app predicts **Angry / Happy / Neutral / Sad / Surprise**.
Stack: **Python (Django REST) · React (Vite) · PostgreSQL · Docker Compose** · model: your fine-tuned champion (WavLM-base-plus), swappable via `artifacts/`.

## Run it (any PC with Docker)
```bash
cp .env.example .env        # edit passwords / secret key
docker compose up --build   # first build takes a few minutes (downloads PyTorch CPU)
# open http://localhost:8080
# admin panel (see all predictions/feedback):
docker compose exec backend python manage.py createsuperuser   # then open http://localhost:8080/admin/
```
Without an exported model the app starts in **DEMO MODE** (`SER_ALLOW_DUMMY=1`): a yellow banner says predictions are fake, so the team can work on UI/DB/API before the model is ready. **Set `SER_ALLOW_DUMMY=0` for any real deployment.**

## Put your real model in (your final-capstone champion + ensemble)
1. In your **final-capstone** notebook session (variables `STATES`, `TEMPS`, `CHAMPION`, `CLASSICAL`, `W_ENS`, `USE_ENSEMBLE` alive) paste `ml/export_champion_cell.py` as the **last cell** and run it.
   It exports the fine-tuned WavLM champion, the classical SVM, the ensemble weight, the confidence temperature and your reported accuracies,
   then prints **`PARITY: OK`** (the app gives the same probabilities as the notebook). If it says MISMATCH, do not deploy.
2. Unzip `ser_artifacts.zip` into `ser-app/artifacts/` (`manifest.json`, `model_state.pt`, `classical_model.joblib`, `backbone_config/`).
3. `docker compose restart backend` → DEMO banner disappears; the footer shows the model and its accuracy.

**Ensemble switch** (no rebuild needed): in `.env` set `SER_USE_ENSEMBLE=1` (champion + classical, as in the notebook), `0` (champion only), empty = follow the notebook.
Compare both on a few real recordings and use the **Feedback buttons** in the UI to measure which one is right more often on real users.

Other manifest types that load without code changes: `finetuned_ssl_ac` (v5 app-mode, `ml/export_v5_final_cell.py`) and `frozen_lr` (`ml/export_artifacts_cell.py`).

## Mobile app
A React Native (Expo) client for Android/iPhone lives in `../ser-mobile` and uses the same API (`/api/predict/`, feedback, history). See its README.

## Architecture
```
Browser (React) ──/api──▶ nginx ──▶ gunicorn + Django REST ──▶ PostgreSQL (predictions, feedback)
   MediaRecorder / upload            ffmpeg decode → preprocess (same as training) → fine-tuned WavLM (CPU)
                                     artifacts/ (read-only volume)   media/ (consented audio only)
```
## API
| Method | Path | What |
|---|---|---|
| POST | `/api/predict/` | multipart `audio` (+`save_audio=true` for consent) → emotion, probabilities, confidence |
| GET | `/api/predictions/` | your history (scoped by `X-Client-Id` header, no login) |
| POST | `/api/predictions/<id>/feedback/` | `{ "label": "Sad" }` — user correction = future training data |
| GET | `/api/health/` , `/api/model-info/` | DB + model status, version, CV accuracy |

## Production-minded details already in
- Input validation (size, decode errors, too short/long, silence) with friendly 4xx errors; rate limiting (20 predictions/min/IP)
- Privacy: audio saved **only with explicit consent**; history private per browser; admin read-only
- Low-confidence flag (< 0.45) shown in UI; model version stored with every prediction
- Feedback loop → `Prediction.user_label` rows for periodic retraining
- Non-root container, healthchecks, DB volume, secrets via `.env`, unit tests (`DB_ENGINE=sqlite python manage.py test emotions`)

## Honest accuracy (put this in the report)
The champion scored **80.0% on 4 unseen test speakers (180 clips, 95% CI 71.7–89.4%)**, 71.1% on its validation speakers, and about 65% macro-F1 in K-fold. For brand-new voices expect roughly **65–72%**. Higher numbers in earlier notebooks came from tiny 4-speaker test sets or from tricks that need many clips of the same speaker / known sentence IDs, which a real app does not have. Real microphones and spontaneous emotion will be harder than the acted studio data.

## Suggested team split
| Role | Owns |
|---|---|
| ML | notebook v5, export cell, improve accuracy (ensembles, augmentation), calibration |
| Backend | `backend/emotions`, tests, API docs |
| Frontend | `frontend/src`, UX, accessibility |
| DevOps | Docker, CI (run tests on push), deployment (VPS/Render), HTTPS (needed for mic on non-localhost) |
| Data/Docs | feedback review, report, demo video |

## Roadmap
CI pipeline · HTTPS + domain · user accounts · fine-tuned WavLM / 3-model ensemble predictor class · retraining job from feedback · Bangla UI text · mobile PWA.
