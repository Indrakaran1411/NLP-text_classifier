# database.py — Step 3: SQLite + SQLAlchemy ORM
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, Text, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
 
DATABASE_URL = "sqlite:///./nlp_chat.db"
 
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
 
 
class CapturedMessage(Base):
    """Stores every NLP-related message with full analysis."""
    __tablename__ = "captured_messages"
    id               = Column(Integer, primary_key=True, index=True)
    user             = Column(String(100), index=True)
    room             = Column(String(100), default="general")
    text             = Column(Text, nullable=False)
    is_nlp_related   = Column(Boolean, default=False)
    confidence       = Column(Float, default=0.0)
    matched_keywords = Column(JSON, default=list)
    matched_topics   = Column(JSON, default=list)
    entities         = Column(JSON, default=list)
    zero_shot_label  = Column(String(200), nullable=True)
    zero_shot_score  = Column(Float, default=0.0)
    score_breakdown  = Column(JSON, default=dict)
    spacy_noun_chunks= Column(JSON, default=list)
    created_at       = Column(DateTime, default=datetime.utcnow, index=True)
 
 
class MessageLog(Base):
    """Logs ALL messages (captured or not) for dashboard analytics."""
    __tablename__ = "message_log"
    id             = Column(Integer, primary_key=True, index=True)
    user           = Column(String(100), index=True)
    room           = Column(String(100), default="general")
    text           = Column(Text)
    is_nlp_related = Column(Boolean, default=False, index=True)
    confidence     = Column(Float, default=0.0)
    created_at     = Column(DateTime, default=datetime.utcnow, index=True)
 
 
def create_tables():
    Base.metadata.create_all(bind=engine)
 
 
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
