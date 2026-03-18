# ─────────────────────────────────────────────────────────────
#  database.py  —  Step 3: SQLite database with SQLAlchemy
# ─────────────────────────────────────────────────────────────
#
#  What you learn:
#    - SQLAlchemy ORM: map Python classes → database tables
#    - How to create, query, filter, and aggregate records
#    - SQLite: a lightweight file-based database (no server needed)
#
# ─────────────────────────────────────────────────────────────

from sqlalchemy import (
    create_engine, Column, Integer, String,
    Float, Boolean, DateTime, Text, JSON
)
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

# SQLite file — created automatically on first run
DATABASE_URL = "sqlite:///./nlp_chat_filter.db"

# create_engine connects to the database
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}   # needed for SQLite + FastAPI
)

# Base class — all ORM models inherit from this
Base = declarative_base()

# SessionLocal — used to open/close DB sessions per request
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# ── ORM Model: CapturedMessage ────────────────────────────────
# Each instance of this class = one row in the "captured_messages" table
class CapturedMessage(Base):
    __tablename__ = "captured_messages"

    id             = Column(Integer, primary_key=True, index=True)
    user           = Column(String,  index=True)
    room           = Column(String,  default="general")
    text           = Column(Text)
    confidence     = Column(Float)
    matched_keywords = Column(JSON)   # stored as JSON list
    entities       = Column(JSON)     # stored as JSON list
    matched_topics = Column(JSON)     # stored as JSON list
    zero_shot_label = Column(String)
    zero_shot_score = Column(Float)
    score_breakdown = Column(JSON)
    is_nlp_related  = Column(Boolean, default=True)
    created_at      = Column(DateTime, default=datetime.utcnow)


# ── ORM Model: AllMessage ─────────────────────────────────────
# Every message (NLP or not) — for capture rate stats
class AllMessage(Base):
    __tablename__ = "all_messages"

    id             = Column(Integer, primary_key=True, index=True)
    user           = Column(String,  index=True)
    room           = Column(String,  default="general")
    text           = Column(Text)
    is_nlp_related = Column(Boolean)
    confidence     = Column(Float)
    created_at     = Column(DateTime, default=datetime.utcnow)


# ── Create tables ─────────────────────────────────────────────
def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)


# ── DB session dependency (used in FastAPI routes) ────────────
def get_db():
    """
    Yield a database session, then close it when done.
    Used as a FastAPI dependency: def route(db: Session = Depends(get_db))
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
