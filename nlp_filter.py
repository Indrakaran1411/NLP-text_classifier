# ─────────────────────────────────────────────────────────────
#  nlp_filter.py  —  Full NLP Pipeline (Steps 1 + 2)
# ─────────────────────────────────────────────────────────────
#
#  Pipeline:
#    Text → spaCy (tokens, NER, POS) → Zero-shot (BART)
#         → Entity lookup → Score fusion → Decision
#
# ─────────────────────────────────────────────────────────────

import logging
import spacy
from transformers import pipeline

logger = logging.getLogger(__name__)

# ── Load spaCy ────────────────────────────────────────────────
try:
    nlp_model = spacy.load("en_core_web_md")
    logger.info("✅ spaCy en_core_web_md loaded")
except OSError:
    try:
        nlp_model = spacy.load("en_core_web_sm")
        logger.warning("⚠️  Using en_core_web_sm (no vectors). Run: python -m spacy download en_core_web_md")
    except OSError:
        nlp_model = None
        logger.error("❌ No spaCy model. Run: python -m spacy download en_core_web_md")

# ── Load HuggingFace Zero-shot ────────────────────────────────
try:
    zero_shot = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=-1
    )
    logger.info("✅ HuggingFace zero-shot loaded")
except Exception as e:
    zero_shot = None
    logger.warning(f"⚠️  Zero-shot unavailable: {e}")


# ── Keyword & Entity Definitions ──────────────────────────────
NLP_KEYWORDS = [
    "nlp", "natural language", "natural language processing",
    "text mining", "text analysis", "computational linguistics",
    "tokenization", "tokenizer", "tokens", "stemming",
    "lemmatization", "lemmatize", "stopwords", "stop words",
    "corpus", "vocabulary", "normalization", "text preprocessing",
    "sentiment analysis", "sentiment", "named entity recognition",
    "ner", "pos tagging", "part of speech", "parsing",
    "text classification", "intent detection", "question answering",
    "machine translation", "text summarization", "summarization",
    "information extraction", "dependency parsing", "chunking",
    "bert", "gpt", "transformer", "transformers",
    "attention mechanism", "attention", "embedding", "embeddings",
    "word2vec", "glove", "fasttext", "language model", "llm",
    "large language model", "fine-tuning", "fine tuning", "pretrained",
    "spacy", "nltk", "huggingface", "hugging face", "gensim",
    "allennlp", "stanza", "zero-shot", "few-shot",
    "training data", "annotated data", "precision", "recall",
    "f1 score", "f1", "confusion matrix", "accuracy", "benchmark",
]

NLP_TOPICS = {
    "preprocessing": ["tokenization", "stemming", "lemmatization", "stopwords", "corpus"],
    "models":        ["bert", "gpt", "transformer", "word2vec", "embedding", "llm"],
    "tasks":         ["sentiment", "ner", "pos tagging", "text classification", "summarization"],
    "tools":         ["spacy", "nltk", "huggingface", "gensim"],
    "evaluation":    ["f1 score", "precision", "recall", "accuracy", "benchmark"],
}

KNOWN_NLP_ENTITIES = {
    "spacy": "library", "nltk": "library", "gensim": "library",
    "allennlp": "library", "stanza": "library", "fasttext": "library",
    "huggingface": "platform", "hugging face": "platform",
    "bert": "model", "gpt": "model", "gpt-2": "model", "gpt-3": "model",
    "gpt-4": "model", "chatgpt": "model", "roberta": "model",
    "xlnet": "model", "t5": "model", "bart": "model", "llama": "model",
    "mistral": "model", "word2vec": "model", "glove": "model",
    "transformer": "concept", "attention mechanism": "concept",
    "embedding": "concept", "tokenizer": "concept",
    "fine-tuning": "concept", "transfer learning": "concept",
    "zero-shot": "concept", "few-shot": "concept",
    "named entity recognition": "task", "ner": "task",
    "sentiment analysis": "task", "text classification": "task",
    "machine translation": "task", "summarization": "task",
    "question answering": "task", "pos tagging": "task",
}

NLP_CANDIDATE_LABELS = [
    "natural language processing",
    "machine learning",
    "text analysis",
    "deep learning for text",
    "unrelated conversation",
]
ZERO_SHOT_THRESHOLD = 0.40


# ── Main Entry Point ──────────────────────────────────────────
def analyze_message(text: str) -> dict:
    text_lower = text.lower().strip()

    # Stage 1: spaCy
    spacy_result = run_spacy(text) if nlp_model else {
        "tokens": [], "pos_tags": [], "spacy_entities": [],
        "noun_chunks": [], "has_nlp_verbs": False
    }

    # Stage 2: Zero-shot
    zs_result = run_zero_shot(text) if zero_shot else {
        "top_label": "unknown", "top_score": 0.0,
        "all_scores": {}, "is_nlp_label": False
    }

    # Stage 3: Entity lookup
    entities = find_nlp_entities(text_lower)

    # Stage 4: Keyword match
    matched_keywords = [kw for kw in NLP_KEYWORDS if kw in text_lower]

    # Stage 5: Topic groups
    matched_topics = [
        topic for topic, kws in NLP_TOPICS.items()
        if any(kw in text_lower for kw in kws)
    ]

    # Stage 6: Score fusion
    confidence, breakdown = fuse_scores(
        keyword_matches=matched_keywords,
        entities=entities,
        zero_shot_score=zs_result["top_score"],
        zero_shot_label=zs_result["top_label"],
        has_nlp_verbs=spacy_result["has_nlp_verbs"]
    )

    is_nlp_related = confidence >= 0.35

    method = "zero-shot" if zs_result["top_score"] > ZERO_SHOT_THRESHOLD else "keyword"
    message = (
        f"NLP detected via {method} (confidence: {round(confidence*100)}%)"
        if is_nlp_related else "No NLP content detected."
    )

    return {
        "is_nlp_related":    is_nlp_related,
        "matched_keywords":  matched_keywords,
        "matched_topics":    matched_topics,
        "entities":          entities,
        "confidence":        round(confidence, 3),
        "score_breakdown":   breakdown,
        "zero_shot":         zs_result,
        "spacy_analysis":    spacy_result,
        "message":           message,
    }


def run_spacy(text: str) -> dict:
    doc = nlp_model(text)
    tokens = [
        {"text": t.text, "lemma": t.lemma_, "pos": t.pos_, "is_stop": t.is_stop}
        for t in doc if not t.is_punct
    ]
    pos_tags = [
        {"text": t.text, "pos": t.pos_, "tag": t.tag_}
        for t in doc if t.pos_ in ("NOUN","VERB","PROPN") and not t.is_stop
    ]
    spacy_entities = [
        {"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char}
        for e in doc.ents
    ]
    noun_chunks = [c.text for c in doc.noun_chunks]
    nlp_verbs = {"tokenize","embed","classify","parse","train",
                 "fine-tune","finetune","annotate","preprocess","vectorize"}
    has_nlp_verbs = any(
        t.lemma_.lower() in nlp_verbs for t in doc if t.pos_ == "VERB"
    )
    return {
        "tokens": tokens[:20], "pos_tags": pos_tags[:15],
        "spacy_entities": spacy_entities,
        "noun_chunks": noun_chunks[:10],
        "has_nlp_verbs": has_nlp_verbs,
    }


def run_zero_shot(text: str) -> dict:
    try:
        result = zero_shot(text, candidate_labels=NLP_CANDIDATE_LABELS, multi_label=False)
        top_label = result["labels"][0]
        top_score = result["scores"][0]
        is_nlp    = top_label != "unrelated conversation"
        return {
            "top_label":    top_label,
            "top_score":    round(top_score, 3) if is_nlp else 0.0,
            "all_scores":   {l: round(s, 3) for l, s in zip(result["labels"], result["scores"])},
            "is_nlp_label": is_nlp,
        }
    except Exception as e:
        logger.warning(f"Zero-shot error: {e}")
        return {"top_label": "error", "top_score": 0.0, "all_scores": {}, "is_nlp_label": False}


def find_nlp_entities(text_lower: str) -> list:
    return [
        {"name": name, "type": etype}
        for name, etype in KNOWN_NLP_ENTITIES.items()
        if name in text_lower
    ]


def fuse_scores(keyword_matches, entities, zero_shot_score, zero_shot_label, has_nlp_verbs):
    zs_score  = min(zero_shot_score * 0.80, 0.60) if zero_shot_label != "unrelated conversation" else 0.0
    kw_score  = min(len(keyword_matches) * 0.10, 0.25)
    ent_score = min(len(entities) * 0.10, 0.20)
    verb_bonus = 0.10 if has_nlp_verbs else 0.0
    total = min(zs_score + kw_score + ent_score + verb_bonus, 1.0)
    return total, {
        "zero_shot_contribution": round(zs_score, 3),
        "keyword_contribution":   round(kw_score, 3),
        "entity_contribution":    round(ent_score, 3),
        "verb_bonus":             round(verb_bonus, 3),
        "total":                  round(total, 3),
    }
