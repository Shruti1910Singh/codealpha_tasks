# 🎙️ EmotionSense AI — Emotion Recognition from Speech

A full-stack AI web app that detects human emotion from speech audio.

## What's in this ZIP

- **frontend/public/index.html** — the complete, self-contained, mobile-friendly website
  (open this directly in any browser — no build step needed for a quick preview)
- **backend/app.py** — Flask API (upload, predict, history, model-metrics endpoints)
- **ml/training/train_model.py** — CNN + BiLSTM training script for RAVDESS/TESS/EMO-DB

## Quick Start (frontend only)

Just open `frontend/public/index.html` in a browser. It works standalone:
- Upload an audio or video file (.wav .mp3 .m4a .ogg .flac .mp4 .mov)
- Or record your voice live via the microphone
- Real acoustic features (RMS, ZCR, spectral centroid/rolloff/bandwidth, pitch)
  are extracted in-browser with the Web Audio API
- Emotion is classified using Claude AI (with an automatic local fallback
  classifier if the API call fails, so the demo always works)

## Mobile Support

- Fully responsive: hamburger menu under 700px, single-column layouts,
  touch-friendly 44px+ tap targets, no iOS auto-zoom on form inputs,
  safe-area padding for notched devices, bottom-sheet style modals on mobile.

## Backend / Training (optional, for full production deployment)

```bash
cd backend
pip install -r requirements.txt   # flask, librosa, tensorflow, pymongo, etc.
python app.py

cd ../ml/training
python train_model.py --data_dir ./datasets --epochs 50
```

## Folder Structure

```
frontend/public/index.html   <- the whole working website
backend/app.py                <- Flask API
ml/training/train_model.py    <- model training script
```
