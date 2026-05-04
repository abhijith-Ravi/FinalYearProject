# VQA Guider — Run Instructions

## Prerequisites

```bash
pip install -r requirements.txt
```

Place your trained checkpoint at:
```
models/vqa_model_final.pt
```

---

## 1. Start the Backend (FastAPI)

```bash
# From the project root (VQAguider/)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify it's running:
```
GET http://localhost:8000/health
GET http://localhost:8000/docs    ← Swagger UI
```

---

## 2. Start the Frontend (Streamlit)

In a **separate terminal**:

```bash
# From the project root (VQAguider/)
streamlit run frontend/app.py
```

Opens at: http://localhost:8501

---

## 3. Environment Variables (optional)

Copy `.env.example` to `.env` and set:

```
BACKEND_URL=http://localhost:8000
DEVICE_PREFERENCE=auto
FIREBASE_ENABLED=false
```

---

## Project layout (final)

```
VQAguider/
├── config.py
├── requirements.txt
├── .env.example
├── backend/
│   ├── main.py                    ← uvicorn entry point
│   ├── models/
│   │   ├── architectures.py
│   │   └── schemas.py
│   ├── routes/
│   │   ├── video.py               ← POST /api/v1/upload_video
│   │   └── query.py               ← POST /api/v1/ask_question
│   │                                 GET  /api/v1/result/{id}
│   ├── services/
│   │   ├── model_loader.py
│   │   ├── vqa_service.py
│   │   └── cache_service.py
│   ├── database/
│   │   ├── schema.sql
│   │   └── db.py
│   └── utils/
│       ├── logger.py
│       └── video_utils.py
├── frontend/
│   ├── app.py                     ← streamlit run frontend/app.py
│   └── api_client.py
├── models/
│   └── vqa_model_final.pt         ← place trained weights here
├── cache/                         ← auto-created (pickle files)
├── database/                      ← auto-created (vqaguider.db)
└── uploads/                       ← auto-created (uploaded videos)
```
