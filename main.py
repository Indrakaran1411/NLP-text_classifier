# ─────────────────────────────────────────────────────────────
#  main.py  —  NLP Chat Filter  |  Final (All Steps)
# ─────────────────────────────────────────────────────────────
#
#  Step 1: REST API  (FastAPI, CORS, Pydantic models)
#  Step 2: Real NLP  (spaCy + HuggingFace zero-shot)
#  Step 3: Database  (SQLite + SQLAlchemy ORM)
#  Step 4: Dashboard (stats, charts data, history endpoints)
#
#  Run:  uvicorn main:app --reload
#  Docs: http://127.0.0.1:8000/docs
#
# ─────────────────────────────────────────────────────────────

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from typing import Optional
from datetime import datetime, timedelta
import time
import logging

from nlp_filter import (
    analyze_message, NLP_KEYWORDS, NLP_TOPICS,
    KNOWN_NLP_ENTITIES, nlp_model, zero_shot
)
from database import (
    init_db, get_db, CapturedMessage, AllMessage
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Create FastAPI App ────────────────────────────────────────
app = FastAPI(
    title="NLP Chat Filter API",
    description="Live chat NLP detection — spaCy + HuggingFace + SQLite",
    version="4.0.0"
)

# ── CORS ──────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Serve frontend static files ───────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Startup ───────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    init_db()
    logger.info("=" * 50)
    logger.info("NLP Chat Filter API v4.0 — All Steps Active")
    logger.info(f"  spaCy:     {'✅' if nlp_model  else '❌ not loaded'}")
    logger.info(f"  Zero-shot: {'✅' if zero_shot   else '❌ not loaded'}")
    logger.info(f"  Database:  ✅ SQLite ready")
    logger.info("=" * 50)


# ═════════════════════════════════════════════════════════════
#  REQUEST / RESPONSE SCHEMAS
# ═════════════════════════════════════════════════════════════

class MessageRequest(BaseModel):
    text: str
    user: Optional[str] = "Anonymous"
    room: Optional[str] = "general"

class BatchRequest(BaseModel):
    messages: list[MessageRequest]

class AnalysisResponse(BaseModel):
    is_nlp_related:   bool
    matched_keywords: list
    matched_topics:   list
    confidence:       float
    entities:         list
    score_breakdown:  dict
    zero_shot:        dict
    spacy_analysis:   dict
    message:          str
    original_text:    str
    user:             str
    timestamp:        float
    db_id:            Optional[int] = None


# ═════════════════════════════════════════════════════════════
#  STEP 1 — CORE ENDPOINTS
# ═════════════════════════════════════════════════════════════

@app.get("/")
def root():
    return {
        "status": "running", "version": "4.0.0",
        "models": {
            "spacy":     "loaded" if nlp_model else "not loaded",
            "zero_shot": "loaded" if zero_shot else "not loaded",
        },
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy", "version": "4.0.0",
        "spacy_ready":     nlp_model is not None,
        "zero_shot_ready": zero_shot is not None,
    }


# ═════════════════════════════════════════════════════════════
#  STEP 2 — ANALYZE ENDPOINTS (NLP pipeline)
# ═════════════════════════════════════════════════════════════

@app.post("/analyze", response_model=AnalysisResponse)
def analyze(request: MessageRequest, db: Session = Depends(get_db)):
    """
    Analyze a chat message through the full NLP pipeline.
    Saves result to database automatically.
    """
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Message text cannot be empty")

    result = analyze_message(request.text)

    # ── Step 3: Save ALL messages to DB ──────────────────────
    all_msg = AllMessage(
        user=request.user,
        room=request.room,
        text=request.text,
        is_nlp_related=result["is_nlp_related"],
        confidence=result["confidence"],
    )
    db.add(all_msg)

    # Save NLP-matched messages separately
    db_id = None
    if result["is_nlp_related"]:
        zs = result.get("zero_shot", {})
        captured = CapturedMessage(
            user=request.user,
            room=request.room,
            text=request.text,
            confidence=result["confidence"],
            matched_keywords=result["matched_keywords"],
            entities=result["entities"],
            matched_topics=result["matched_topics"],
            zero_shot_label=zs.get("top_label", ""),
            zero_shot_score=zs.get("top_score", 0.0),
            score_breakdown=result["score_breakdown"],
            is_nlp_related=True,
        )
        db.add(captured)
        db.flush()
        db_id = captured.id

    db.commit()

    return AnalysisResponse(
        is_nlp_related=   result["is_nlp_related"],
        matched_keywords= result["matched_keywords"],
        matched_topics=   result["matched_topics"],
        confidence=       result["confidence"],
        entities=         result["entities"],
        score_breakdown=  result["score_breakdown"],
        zero_shot=        result["zero_shot"],
        spacy_analysis=   result["spacy_analysis"],
        message=          result["message"],
        original_text=    request.text,
        user=             request.user,
        timestamp=        time.time(),
        db_id=            db_id,
    )


@app.post("/analyze/batch")
def analyze_batch(request: BatchRequest, db: Session = Depends(get_db)):
    """Analyze multiple messages at once."""
    results = []
    for msg in request.messages:
        r = analyze_message(msg.text)

        db.add(AllMessage(
            user=msg.user, room=msg.room, text=msg.text,
            is_nlp_related=r["is_nlp_related"], confidence=r["confidence"]
        ))
        if r["is_nlp_related"]:
            zs = r.get("zero_shot", {})
            db.add(CapturedMessage(
                user=msg.user, room=msg.room, text=msg.text,
                confidence=r["confidence"],
                matched_keywords=r["matched_keywords"],
                entities=r["entities"],
                matched_topics=r["matched_topics"],
                zero_shot_label=zs.get("top_label",""),
                zero_shot_score=zs.get("top_score", 0.0),
                score_breakdown=r["score_breakdown"],
            ))

        results.append({
            "user": msg.user, "text": msg.text,
            "is_nlp_related": r["is_nlp_related"],
            "matched_keywords": r["matched_keywords"],
            "confidence": r["confidence"],
        })

    db.commit()
    captured_count = sum(1 for r in results if r["is_nlp_related"])
    return {
        "total": len(results),
        "nlp_related": captured_count,
        "capture_rate": round(captured_count / len(results) * 100, 1) if results else 0,
        "results": results,
    }


@app.get("/inspect")
def inspect_text(text: str):
    """Full spaCy breakdown of any text. Great for learning."""
    if not nlp_model:
        raise HTTPException(status_code=503, detail="spaCy not loaded")
    doc = nlp_model(text)
    return {
        "original_text": text,
        "token_count": len(doc),
        "sentences": [s.text for s in doc.sents],
        "tokens": [
            {"text": t.text, "lemma": t.lemma_, "pos": t.pos_,
             "tag": t.tag_, "dep": t.dep_, "is_stop": t.is_stop}
            for t in doc
        ],
        "entities": [
            {"text": e.text, "label": e.label_,
             "description": spacy.explain(e.label_) or e.label_}
            for e in doc.ents
        ],
        "noun_chunks": [
            {"text": c.text, "root": c.root.text, "root_pos": c.root.pos_}
            for c in doc.noun_chunks
        ],
    }

import spacy as _spacy_module
spacy = _spacy_module


@app.get("/model-info")
def model_info():
    spacy_info = {}
    if nlp_model:
        spacy_info = {
            "name":       nlp_model.meta.get("name","unknown"),
            "version":    nlp_model.meta.get("version","unknown"),
            "pipeline":   nlp_model.pipe_names,
            "has_vectors": nlp_model.vocab.vectors.shape[0] > 0,
        }
    return {
        "spacy":     {"loaded": nlp_model is not None, **spacy_info},
        "zero_shot": {"loaded": zero_shot is not None,
                      "model": "facebook/bart-large-mnli" if zero_shot else None},
    }


@app.get("/keywords")
def get_keywords():
    return {
        "keywords": NLP_KEYWORDS, "topics": NLP_TOPICS,
        "entities": list(KNOWN_NLP_ENTITIES.keys()),
        "total_keywords": len(NLP_KEYWORDS),
        "total_entities": len(KNOWN_NLP_ENTITIES),
    }


# ═════════════════════════════════════════════════════════════
#  STEP 3 — DATABASE ENDPOINTS (history, search, delete)
# ═════════════════════════════════════════════════════════════

@app.get("/history")
def get_history(
    limit:  int = Query(50, ge=1, le=500),
    offset: int = Query(0,  ge=0),
    user:   Optional[str] = None,
    room:   Optional[str] = None,
    min_confidence: Optional[float] = None,
    db: Session = Depends(get_db)
):
    """
    Get captured NLP messages from the database.
    Supports pagination, filtering by user/room/confidence.
    """
    query = db.query(CapturedMessage)

    if user:
        query = query.filter(CapturedMessage.user == user)
    if room:
        query = query.filter(CapturedMessage.room == room)
    if min_confidence is not None:
        query = query.filter(CapturedMessage.confidence >= min_confidence)

    total  = query.count()
    items  = query.order_by(desc(CapturedMessage.created_at)).offset(offset).limit(limit).all()

    return {
        "total": total, "limit": limit, "offset": offset,
        "items": [
            {
                "id":               m.id,
                "user":             m.user,
                "room":             m.room,
                "text":             m.text,
                "confidence":       m.confidence,
                "matched_keywords": m.matched_keywords,
                "entities":         m.entities,
                "matched_topics":   m.matched_topics,
                "zero_shot_label":  m.zero_shot_label,
                "zero_shot_score":  m.zero_shot_score,
                "created_at":       m.created_at.isoformat(),
            }
            for m in items
        ]
    }


@app.get("/history/search")
def search_history(
    q: str = Query(..., min_length=1),
    db: Session = Depends(get_db)
):
    """Full-text search through captured messages."""
    items = db.query(CapturedMessage)\
              .filter(CapturedMessage.text.ilike(f"%{q}%"))\
              .order_by(desc(CapturedMessage.created_at))\
              .limit(50).all()
    return {
        "query": q,
        "results": [
            {"id": m.id, "user": m.user, "text": m.text,
             "confidence": m.confidence, "created_at": m.created_at.isoformat()}
            for m in items
        ]
    }


@app.delete("/history/{message_id}")
def delete_message(message_id: int, db: Session = Depends(get_db)):
    """Delete a specific captured message by ID."""
    msg = db.query(CapturedMessage).filter(CapturedMessage.id == message_id).first()
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    db.delete(msg)
    db.commit()
    return {"deleted": True, "id": message_id}


@app.delete("/history")
def clear_history(db: Session = Depends(get_db)):
    """Clear ALL captured messages from the database."""
    count = db.query(CapturedMessage).count()
    db.query(CapturedMessage).delete()
    db.query(AllMessage).delete()
    db.commit()
    return {"deleted": count, "message": "All history cleared"}


# ═════════════════════════════════════════════════════════════
#  STEP 4 — DASHBOARD ENDPOINTS (stats + chart data)
# ═════════════════════════════════════════════════════════════

@app.get("/dashboard/stats")
def get_stats(db: Session = Depends(get_db)):
    """
    Aggregate stats for the dashboard.
    Returns: total messages, capture rate, top keywords, top users, activity by hour.
    """
    total_all      = db.query(AllMessage).count()
    total_captured = db.query(CapturedMessage).count()
    capture_rate   = round(total_captured / total_all * 100, 1) if total_all else 0

    # Average confidence of captured messages
    avg_conf = db.query(func.avg(CapturedMessage.confidence)).scalar() or 0

    # Messages in last 24 hours
    since = datetime.utcnow() - timedelta(hours=24)
    recent_captured = db.query(CapturedMessage)\
                        .filter(CapturedMessage.created_at >= since).count()
    recent_all = db.query(AllMessage)\
                   .filter(AllMessage.created_at >= since).count()

    # Top users by capture count
    top_users = db.query(
        CapturedMessage.user,
        func.count(CapturedMessage.id).label("count")
    ).group_by(CapturedMessage.user)\
     .order_by(desc("count")).limit(5).all()

    # Top zero-shot labels
    top_labels = db.query(
        CapturedMessage.zero_shot_label,
        func.count(CapturedMessage.id).label("count")
    ).filter(CapturedMessage.zero_shot_label != "")\
     .group_by(CapturedMessage.zero_shot_label)\
     .order_by(desc("count")).limit(5).all()

    # Keyword frequency from stored JSON lists
    all_captured = db.query(CapturedMessage.matched_keywords).all()
    kw_freq: dict = {}
    for row in all_captured:
        for kw in (row.matched_keywords or []):
            kw_freq[kw] = kw_freq.get(kw, 0) + 1
    top_keywords = sorted(kw_freq.items(), key=lambda x: x[1], reverse=True)[:10]

    # Topic frequency
    topic_freq: dict = {}
    topic_rows = db.query(CapturedMessage.matched_topics).all()
    for row in topic_rows:
        for t in (row.matched_topics or []):
            topic_freq[t] = topic_freq.get(t, 0) + 1

    # Hourly activity (last 24h) — messages per hour bucket
    hourly = []
    for h in range(24):
        hour_start = since + timedelta(hours=h)
        hour_end   = hour_start + timedelta(hours=1)
        count = db.query(CapturedMessage)\
                  .filter(CapturedMessage.created_at >= hour_start,
                          CapturedMessage.created_at <  hour_end).count()
        hourly.append({"hour": hour_start.strftime("%H:00"), "count": count})

    return {
        "overview": {
            "total_messages":    total_all,
            "total_captured":    total_captured,
            "capture_rate_pct":  capture_rate,
            "avg_confidence":    round(avg_conf, 3),
            "last_24h_total":    recent_all,
            "last_24h_captured": recent_captured,
        },
        "top_keywords": [{"keyword": k, "count": v} for k, v in top_keywords],
        "top_users":    [{"user": u, "count": c} for u, c in top_users],
        "top_labels":   [{"label": l, "count": c} for l, c in top_labels],
        "topic_distribution": [{"topic": t, "count": c} for t, c in topic_freq.items()],
        "hourly_activity": hourly,
    }


@app.get("/dashboard/timeline")
def get_timeline(
    days: int = Query(7, ge=1, le=30),
    db: Session = Depends(get_db)
):
    """Daily capture counts for the last N days — for the line chart."""
    timeline = []
    for i in range(days - 1, -1, -1):
        day_start = datetime.utcnow().replace(hour=0, minute=0, second=0) - timedelta(days=i)
        day_end   = day_start + timedelta(days=1)
        total = db.query(AllMessage)\
                  .filter(AllMessage.created_at >= day_start,
                          AllMessage.created_at <  day_end).count()
        captured = db.query(CapturedMessage)\
                     .filter(CapturedMessage.created_at >= day_start,
                             CapturedMessage.created_at <  day_end).count()
        timeline.append({
            "date":     day_start.strftime("%b %d"),
            "total":    total,
            "captured": captured,
        })
    return {"days": days, "timeline": timeline}
