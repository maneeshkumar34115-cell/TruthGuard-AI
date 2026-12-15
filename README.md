# TruthGuard AI

AI-powered Fake News & Fake Image Detection web application built with **React.js + Tailwind CSS** and **Python + FastAPI**, backed by **Scikit-learn (TF-IDF)**, **BERT**, **PyTorch**, and **SQLite**.

---

## Project Structure

```text
truthguard-ai/
├── frontend/                   # React.js + Tailwind CSS (Vite)
├── backend/
│   ├── datasets/               # Dataset ingestion & train/val/test split scripts
│   ├── models/                 # Trained model artifacts & metadata manifests
│   ├── routes/                 # FastAPI REST endpoints (/api/v1/...)
│   ├── services/               # SQLite DB, ModelRegistry, TF-IDF/BERT/PyTorch & training scripts
│   ├── tests/                  # Pytest unit & integration tests
│   ├── utils/                  # Settings (.env), validators, custom exceptions
│   ├── .env.example            # Environment configuration template
│   ├── main.py                 # FastAPI ASGI application factory
│   └── requirements.txt        # Python dependencies
└── README.md
```

---

## Core Design Principles

1. **Zero Hardcoded or Random Predictions:** `ModelRegistry` verifies real trained artifacts on disk. Missing models return HTTP `503 MODEL_UNAVAILABLE`.
2. **Separated Image Forensics Pipelines:**
   - **AI-Generated Image Detection** (`image_ai_pytorch`, CIFAKE dataset): `REAL` vs `AI_GENERATED` (`/api/v1/detect/image/ai-generated`).
   - **Image Manipulation Detection** (`image_manipulation_pytorch`, separate tampering dataset): `AUTHENTIC` vs `MANIPULATED` (`/api/v1/detect/image/manipulated`).
   - Labels across these two tasks are never mixed.
3. **Environment-Driven Configuration:** All server hosts, CORS origins, validation bounds, database paths, and model paths load from `backend/.env` and `frontend/.env`.

---

## Setup & Running Locally

### 1. Backend Setup

From `truthguard-ai/`:

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Start the FastAPI server:

```powershell
backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### 2. Dataset Ingestion & Model Training

#### Text Fake News Models (TF-IDF + BERT)

```powershell
# Prepare WELFake/FakeNews splits
backend\.venv\Scripts\python.exe -m backend.datasets.prepare_text_dataset --source huggingface --max-samples 6000

# Train TF-IDF + Logistic Regression
backend\.venv\Scripts\python.exe -m backend.services.train_tfidf

# Fine-tune DistilBERT
backend\.venv\Scripts\python.exe -m backend.services.train_bert --epochs 2 --max-train-samples 2000
```

#### Image Forensics Models (PyTorch)

```powershell
# Prepare CIFAKE (REAL vs AI_GENERATED)
backend\.venv\Scripts\python.exe -m backend.datasets.prepare_image_dataset --task ai_generated --max-per-class 1500

# Train AI-generated image detector
backend\.venv\Scripts\python.exe -m backend.services.train_image_detector --task ai_generated --epochs 3

# Optional: Prepare & train separate manipulation detector (AUTHENTIC vs MANIPULATED)
backend\.venv\Scripts\python.exe -m backend.datasets.prepare_image_dataset --task manipulated --authentic-dir <path> --manipulated-dir <path>
backend\.venv\Scripts\python.exe -m backend.services.train_image_detector --task manipulated --epochs 3
```

### 3. Frontend Setup

From `truthguard-ai/frontend/`:

```powershell
Copy-Item .env.example .env
npm install
npm run dev
```

Frontend runs at `http://127.0.0.1:5173`.

### 4. Run Backend Tests

From `truthguard-ai/backend/`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
