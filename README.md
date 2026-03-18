# NLP Chat Filter — Final Project (All 4 Steps)
### AI/ML Internship Project

---

## Project Overview

A full-stack AI application that monitors a live chat stream and captures
messages related to Natural Language Processing topics.

```
Chat Message → REST API → NLP Pipeline → Database → Dashboard
               (Step 1)    (Step 2)       (Step 3)   (Step 4)
```

---

## Architecture

```
nlp_chat_filter/
├── main.py           ← FastAPI: all endpoints (Steps 1, 3, 4)
├── nlp_filter.py     ← NLP pipeline: spaCy + HuggingFace (Step 2)
├── database.py       ← SQLAlchemy ORM + SQLite (Step 3)
├── requirements.txt  ← All Python dependencies
├── static/
│   ├── index.html    ← 3-tab UI: Chat / History / Dashboard
│   ├── style.css     ← Full dark-theme styles
│   └── script.js     ← All frontend logic + Chart.js
└── README.md
```

---

## Setup

### 1. Install Python packages
```bash
pip install -r requirements.txt
```

### 2. Download spaCy model
```bash
python -m spacy download en_core_web_md
```

### 3. Start the server
```bash
uvicorn main:app --reload
```

### 4. Open the app
```
http://127.0.0.1:8000/static/index.html
```

Or explore the API docs:
```
http://127.0.0.1:8000/docs
```

---

## All API Endpoints

### Core
| Method | URL                   | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | /                     | Server status + model info           |
| GET    | /health               | Health check                         |

### Step 2 — NLP Analysis
| Method | URL                   | Description                          |
|--------|-----------------------|--------------------------------------|
| POST   | /analyze              | Analyze one message                  |
| POST   | /analyze/batch        | Analyze multiple messages            |
| GET    | /inspect?text=...     | Full spaCy breakdown of any text     |
| GET    | /model-info           | Which models are loaded              |
| GET    | /keywords             | All NLP keywords being watched       |

### Step 3 — Database / History
| Method | URL                   | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | /history              | Paginated captured messages          |
| GET    | /history/search?q=... | Search through history               |
| DELETE | /history/{id}         | Delete one message                   |
| DELETE | /history              | Clear all history                    |

### Step 4 — Dashboard
| Method | URL                   | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | /dashboard/stats      | Aggregate stats + chart data         |
| GET    | /dashboard/timeline   | Daily capture counts (N days)        |

---

## NLP Pipeline

```
Text Input
    │
    ├─→ spaCy (en_core_web_md)
    │     • Tokenization
    │     • POS tagging (noun/verb/adj)
    │     • Named Entity Recognition
    │     • Noun chunk extraction
    │     • NLP verb detection
    │
    ├─→ HuggingFace (facebook/bart-large-mnli)
    │     • Zero-shot classification
    │     • Topic: "natural language processing"
    │     • Confidence score 0.0 – 1.0
    │
    ├─→ Custom Entity Lookup
    │     • BERT, spaCy, NLTK, HuggingFace...
    │     • Classified as: model / library / concept / task
    │
    └─→ Score Fusion
          Zero-shot  × 0.60 (max)
          Keywords   × 0.25 (max)
          Entities   × 0.20 (max)
          Verb bonus + 0.10
          ─────────────────
          Threshold ≥ 0.35 → captured ✅
```

---

## What Each Step Taught You

| Step | Concepts Learned |
|------|-----------------|
| 1 — REST API    | FastAPI, HTTP methods, Pydantic, CORS, JSON request/response |
| 2 — NLP Models  | spaCy pipeline, tokenization, NER, POS, zero-shot classification, score fusion |
| 3 — Database    | SQLAlchemy ORM, SQLite, sessions, CRUD operations, pagination, filtering |
| 4 — Dashboard   | Aggregate queries, Chart.js, time-series data, frontend data visualization |
