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
http://localhost:8000/ui

```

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



| Step | Concepts Learned |
|------|-----------------|
| 1 — REST API    | FastAPI, HTTP methods, Pydantic, CORS, JSON request/response |
| 2 — NLP Models  | spaCy pipeline, tokenization, NER, POS, zero-shot classification, score fusion |
| 3 — Database    | SQLAlchemy ORM, SQLite, sessions, CRUD operations, pagination, filtering |
| 4 — Dashboard   | Aggregate queries, Chart.js, time-series data, frontend data visualization |
