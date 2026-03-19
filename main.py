# ─────────────────────────────────────────────────────────────
#  main.py  —  NLP Chat Filter  |  All Steps Integrated
# ─────────────────────────────────────────────────────────────
from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles          # ← NEW
from fastapi.responses import FileResponse           # ← NEW
from pydantic import BaseModel
from typing import Optional, List
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from datetime import datetime, timedelta
from collections import Counter
import time, logging, os                             # ← os added

from nlp_filter import (
    analyze_message, NLP_KEYWORDS, NLP_TOPICS,
    KNOWN_NLP_ENTITIES, nlp_model, zero_shot
)
from database import (
    create_tables, get_db,
    CapturedMessage, MessageLog
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="NLP Chat Filter", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files (frontend UI) ────────────────────────────────
# Mount the /static route to serve files from the "static/" folder.
# Make sure a "static/" directory exists next to main.py and contains index.html
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    logger.info("Static files mounted from: %s", STATIC_DIR)
else:
    logger.warning("No 'static/' directory found — frontend will not be served. "
                   "Create a 'static/' folder with index.html next to main.py.")


# ── Startup ───────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    create_tables()
    logger.info("DB tables created/verified")
    logger.info(f"spaCy: {'loaded' if nlp_model else 'not loaded'}")
    logger.info(f"ZeroShot: {'loaded' if zero_shot else 'not loaded'}")


# ── Models ────────────────────────────────────────────────────
class MessageRequest(BaseModel):
    text: str
    user: Optional[str] = "Anonymous"
    room: Optional[str] = "general"

class BatchRequest(BaseModel):
    messages: List[MessageRequest]


# ── Serializer ────────────────────────────────────────────────
def serialize(m: CapturedMessage) -> dict:
    return {
        "id":               m.id,
        "user":             m.user,
        "room":             m.room,
        "text":             m.text,
        "confidence":       round(m.confidence or 0, 3),
        "matched_keywords": m.matched_keywords or [],
        "matched_topics":   m.matched_topics   or [],
        "entities":         m.entities         or [],
        "zero_shot_label":  m.zero_shot_label,
        "zero_shot_score":  round(m.zero_shot_score or 0, 3),
        "score_breakdown":  m.score_breakdown  or {},
        "noun_chunks":      m.spacy_noun_chunks or [],
        "created_at":       m.created_at.isoformat() if m.created_at else None,
    }


# ════════════════════════════════════════════════════════════
#  UTILITY ENDPOINTS
# ════════════════════════════════════════════════════════════

@app.get("/")
def root():
    """
    Root endpoint — returns API status JSON.
    To serve the frontend HTML instead, visit /ui
    """
    return {
        "status":  "running",
        "version": "4.0.0",
        "spacy":     "loaded" if nlp_model else "not loaded",
        "zero_shot": "loaded" if zero_shot else "not loaded",
        "docs":    "/docs",
        "ui":      "/ui",        # ← NEW: link to the frontend
    }


@app.get("/ui", include_in_schema=False)
def serve_ui():
    """Serve the frontend dashboard (static/index.html)."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(
            status_code=404,
            detail="Frontend not found. Place index.html inside the 'static/' folder."
        )
    return FileResponse(index_path)


@app.get("/health")
def health(db: Session = Depends(get_db)):
    captured = db.query(func.count(CapturedMessage.id)).scalar() or 0
    return {
        "status":            "healthy",
        "version":           "4.0.0",
        "spacy_ready":       nlp_model is not None,
        "zero_shot_ready":   zero_shot is not None,
        "db_total_captured": captured,
    }


# ════════════════════════════════════════════════════════════
#  ANALYZE  — Step 1 + 2 + 3
# ════════════════════════════════════════════════════════════

@app.post("/analyze")
def analyze(req: MessageRequest, db: Session = Depends(get_db)):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be empty")

    result = analyze_message(req.text)

    # Always log every message
    db.add(MessageLog(
        user=req.user, room=req.room, text=req.text,
        is_nlp_related=result["is_nlp_related"],
        confidence=result["confidence"],
    ))

    db_id = None
    # Save to captured table only if NLP-related
    if result["is_nlp_related"]:
        zs = result.get("zero_shot", {})
        sp = result.get("spacy_analysis", {})
        cap = CapturedMessage(
            user             = req.user,
            room             = req.room,
            text             = req.text,
            is_nlp_related   = True,
            confidence       = result["confidence"],
            matched_keywords = result.get("matched_keywords", []),
            matched_topics   = result.get("matched_topics", []),
            entities         = result.get("entities", []),
            zero_shot_label  = zs.get("top_label"),
            zero_shot_score  = zs.get("top_score", 0.0),
            score_breakdown  = result.get("score_breakdown", {}),
            spacy_noun_chunks= sp.get("noun_chunks", []),
        )
        db.add(cap)
        db.flush()
        db_id = cap.id

    db.commit()

    return {
        **result,
        "original_text": req.text,
        "user":          req.user,
        "timestamp":     time.time(),
        "db_id":         db_id,
    }


@app.post("/analyze/batch")
def analyze_batch(req: BatchRequest, db: Session = Depends(get_db)):
    results = []
    for msg in req.messages:
        r  = analyze_message(msg.text)
        db.add(MessageLog(
            user=msg.user, room=msg.room, text=msg.text,
            is_nlp_related=r["is_nlp_related"], confidence=r["confidence"]
        ))
        if r["is_nlp_related"]:
            zs = r.get("zero_shot", {})
            db.add(CapturedMessage(
                user=msg.user, room=msg.room, text=msg.text,
                is_nlp_related=True, confidence=r["confidence"],
                matched_keywords=r.get("matched_keywords", []),
                matched_topics=r.get("matched_topics", []),
                entities=r.get("entities", []),
                zero_shot_label=zs.get("top_label"),
                zero_shot_score=zs.get("top_score", 0.0),
                score_breakdown=r.get("score_breakdown", {}),
            ))
        results.append({"user": msg.user, "text": msg.text, **r})
    db.commit()
    captured = [r for r in results if r["is_nlp_related"]]
    return {
        "total":        len(results),
        "nlp_related":  len(captured),
        "capture_rate": round(len(captured)/len(results)*100, 1) if results else 0,
        "results":      results,
    }


# ════════════════════════════════════════════════════════════
#  HISTORY  — Step 3
# ════════════════════════════════════════════════════════════

@app.get("/history")
def get_history(
    skip:  int   = Query(0,   ge=0),
    limit: int   = Query(20,  ge=1, le=100),
    user:  Optional[str] = None,
    topic: Optional[str] = None,
    db:    Session = Depends(get_db)
):
    q = db.query(CapturedMessage)
    if user:  q = q.filter(CapturedMessage.user == user)
    if topic: q = q.filter(CapturedMessage.matched_topics.contains(topic))

    total = q.count()
    items = q.order_by(desc(CapturedMessage.created_at)).offset(skip).limit(limit).all()

    return {
        "total": total,
        "skip":  skip,
        "limit": limit,
        "items": [serialize(m) for m in items],
    }


@app.get("/history/{message_id}")
def get_one(message_id: int, db: Session = Depends(get_db)):
    m = db.query(CapturedMessage).filter(CapturedMessage.id == message_id).first()
    if not m:
        raise HTTPException(status_code=404, detail="Not found")
    return serialize(m)


@app.delete("/history/{message_id}")
def delete_one(message_id: int, db: Session = Depends(get_db)):
    m = db.query(CapturedMessage).filter(CapturedMessage.id == message_id).first()
    if not m:
        raise HTTPException(status_code=404, detail="Not found")
    db.delete(m)
    db.commit()
    return {"deleted": True, "id": message_id}


@app.delete("/history")
def clear_all(db: Session = Depends(get_db)):
    count = db.query(CapturedMessage).count()
    db.query(CapturedMessage).delete()
    db.query(MessageLog).delete()
    db.commit()
    return {"deleted": count}


# ════════════════════════════════════════════════════════════
#  STATS  — Step 4
# ════════════════════════════════════════════════════════════

@app.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    all_cap = db.query(CapturedMessage).all()
    total   = len(all_cap)

    if total == 0:
        return {
            "total_captured":          0,
            "avg_confidence":          0,
            "top_keywords":            [],
            "top_topics":              [],
            "top_entities":            [],
            "top_users":               [],
            "zero_shot_labels":        [],
            "daily_counts":            _empty_daily(),
            "confidence_distribution": _empty_buckets(),
        }

    avg_conf = round(sum(m.confidence or 0 for m in all_cap) / total, 3)

    kw_counter = Counter()
    for m in all_cap:
        kw_counter.update(m.matched_keywords or [])
    top_keywords = [{"keyword": k, "count": v} for k, v in kw_counter.most_common(10)]

    tp_counter = Counter()
    for m in all_cap:
        tp_counter.update(m.matched_topics or [])
    top_topics = [{"topic": k, "count": v} for k, v in tp_counter.most_common(8)]

    ent_counter = Counter()
    for m in all_cap:
        ent_counter.update(e.get("name","") for e in (m.entities or []))
    top_entities = [{"entity": k, "count": v} for k, v in ent_counter.most_common(8) if k]

    user_counter = Counter(m.user for m in all_cap)
    top_users = [{"user": k, "count": v} for k, v in user_counter.most_common(8)]

    zs_counter = Counter(m.zero_shot_label for m in all_cap if m.zero_shot_label)
    zero_shot_labels = [{"label": k, "count": v} for k, v in zs_counter.most_common()]

    daily_counts = []
    today = datetime.utcnow().date()
    for i in range(6, -1, -1):
        day = today - timedelta(days=i)
        count = sum(
            1 for m in all_cap
            if m.created_at and m.created_at.date() == day
        )
        daily_counts.append({"date": day.isoformat(), "captured": count})

    buckets = {"0–35%": 0, "35–60%": 0, "60–80%": 0, "80–100%": 0}
    for m in all_cap:
        c = m.confidence or 0
        if   c < 0.35: buckets["0–35%"]   += 1
        elif c < 0.60: buckets["35–60%"]  += 1
        elif c < 0.80: buckets["60–80%"]  += 1
        else:          buckets["80–100%"] += 1
    confidence_distribution = [{"range": k, "count": v} for k, v in buckets.items()]

    return {
        "total_captured":          total,
        "avg_confidence":          avg_conf,
        "top_keywords":            top_keywords,
        "top_topics":              top_topics,
        "top_entities":            top_entities,
        "top_users":               top_users,
        "zero_shot_labels":        zero_shot_labels,
        "daily_counts":            daily_counts,
        "confidence_distribution": confidence_distribution,
    }


def _empty_daily():
    today = datetime.utcnow().date()
    return [{"date": (today - timedelta(days=i)).isoformat(), "captured": 0}
            for i in range(6, -1, -1)]

def _empty_buckets():
    return [{"range": r, "count": 0} for r in ["0–35%","35–60%","60–80%","80–100%"]]


# ── Other utility endpoints ───────────────────────────────────
@app.get("/keywords")
def get_keywords():
    return {
        "keywords": NLP_KEYWORDS,
        "topics":   NLP_TOPICS,
        "entities": list(KNOWN_NLP_ENTITIES.keys()),
    }

@app.get("/model-info")
def model_info():
    info = {}
    if nlp_model:
        info["spacy"] = {
            "name":     nlp_model.meta.get("name"),
            "pipeline": nlp_model.pipe_names,
        }
    info["zero_shot"] = {
        "loaded": zero_shot is not None,
        "model":  "facebook/bart-large-mnli" if zero_shot else None,
    }
    return info
