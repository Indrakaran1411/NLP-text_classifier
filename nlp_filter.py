# nlp_filter.py — Full NLP Pipeline (Steps 1+2)
# PIPELINE: Text → spaCy → ZeroShot → EntityLookup → Keywords → ScoreFusion → Decision
import logging
logger = logging.getLogger(__name__)

# Load spaCy
try:
    import spacy
    try:
        nlp_model = spacy.load("en_core_web_md")
        logger.info("spaCy loaded: en_core_web_md")
    except OSError:
        try:
            nlp_model = spacy.load("en_core_web_sm")
            logger.info("spaCy loaded: en_core_web_sm (fallback)")
        except OSError:
            nlp_model = None
            logger.warning("No spaCy model. Run: python -m spacy download en_core_web_md")
except ImportError:
    nlp_model = None

# Load HuggingFace zero-shot
try:
    from transformers import pipeline as hf_pipeline
    zero_shot = hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=-1)
    logger.info("HuggingFace zero-shot loaded")
except Exception as e:
    zero_shot = None
    logger.warning(f"HuggingFace unavailable: {e}")

NLP_CANDIDATE_LABELS = [
    "natural language processing", "machine learning for text",
    "deep learning", "text analysis", "unrelated conversation",
]
ZERO_SHOT_THRESHOLD = 0.40

KNOWN_NLP_ENTITIES = {
    "spacy":"library","nltk":"library","gensim":"library","allennlp":"library",
    "stanza":"library","fasttext":"library","huggingface":"platform","hugging face":"platform",
    "bert":"model","gpt":"model","gpt-2":"model","gpt-3":"model","gpt-4":"model",
    "chatgpt":"model","roberta":"model","xlnet":"model","t5":"model","bart":"model",
    "llama":"model","mistral":"model","word2vec":"model","glove":"model",
    "transformer":"concept","attention mechanism":"concept","embedding":"concept",
    "tokenizer":"concept","fine-tuning":"concept","transfer learning":"concept",
    "zero-shot":"concept","few-shot":"concept",
    "named entity recognition":"task","ner":"task","sentiment analysis":"task",
    "text classification":"task","machine translation":"task","summarization":"task",
    "question answering":"task","pos tagging":"task","dependency parsing":"task",
}

NLP_KEYWORDS = [
    "nlp","natural language","tokenization","stemming","lemmatization",
    "sentiment","ner","bert","gpt","transformer","embedding","corpus",
    "spacy","nltk","huggingface","attention","text classification",
    "language model","llm","word2vec","fine-tuning","zero-shot",
    "pos tagging","parsing","named entity","text mining","vectorization",
    "stop words","stopwords","tfidf","tf-idf","n-gram","ngram",
    "sequence model","rnn","lstm","crf","annotation","labeling",
]

NLP_TOPICS = {
    "preprocessing": ["tokenization","stemming","lemmatization","stopwords","corpus","tfidf"],
    "models":        ["bert","gpt","transformer","word2vec","embedding","llm","lstm","rnn"],
    "tasks":         ["sentiment","ner","pos tagging","text classification","summarization","machine translation"],
    "tools":         ["spacy","nltk","huggingface","gensim","stanza"],
    "evaluation":    ["f1 score","precision","recall","accuracy","benchmark","bleu","rouge"],
    "concepts":      ["fine-tuning","transfer learning","zero-shot","few-shot","attention"],
}

NLP_VERBS = {
    "tokenize","embed","classify","parse","train","finetune","fine-tune",
    "annotate","preprocess","vectorize","encode","decode","evaluate","benchmark",
}


def analyze_message(text: str) -> dict:
    text_lower = text.lower().strip()

    spacy_result = _run_spacy(text) if nlp_model else {
        "tokens":[],"pos_tags":[],"spacy_entities":[],"noun_chunks":[],"has_nlp_verbs":False
    }
    zs_result = _run_zero_shot(text) if zero_shot else {
        "top_label":"unknown","top_score":0.0,"all_scores":{}
    }
    entities         = _find_entities(text_lower)
    matched_keywords = [kw for kw in NLP_KEYWORDS if kw in text_lower]
    matched_topics   = [t for t, kws in NLP_TOPICS.items() if any(kw in text_lower for kw in kws)]
    confidence, breakdown = _fuse_scores(
        matched_keywords, entities,
        zs_result["top_score"], zs_result["top_label"],
        spacy_result["has_nlp_verbs"]
    )
    is_nlp = confidence >= 0.35
    method = "zero-shot" if zs_result["top_score"] > ZERO_SHOT_THRESHOLD else "keyword"
    message = (f"NLP detected via {method} (confidence: {round(confidence*100)}%)"
               if is_nlp else "No NLP content detected.")

    return {
        "is_nlp_related":   is_nlp,
        "matched_keywords": matched_keywords,
        "matched_topics":   matched_topics,
        "entities":         entities,
        "confidence":       round(confidence, 3),
        "score_breakdown":  breakdown,
        "zero_shot":        zs_result,
        "spacy_analysis":   spacy_result,
        "message":          message,
    }


def _run_spacy(text):
    doc = nlp_model(text)
    tokens = [{"text":t.text,"lemma":t.lemma_,"pos":t.pos_,"is_stop":t.is_stop}
              for t in doc if not t.is_punct]
    pos_tags = [{"text":t.text,"pos":t.pos_,"tag":t.tag_}
                for t in doc if t.pos_ in ("NOUN","VERB","PROPN") and not t.is_stop]
    spacy_entities = [{"text":e.text,"label":e.label_} for e in doc.ents]
    noun_chunks = [c.text for c in doc.noun_chunks]
    has_nlp_verbs = any(t.lemma_.lower() in NLP_VERBS for t in doc if t.pos_ == "VERB")
    return {"tokens":tokens[:20],"pos_tags":pos_tags[:15],
            "spacy_entities":spacy_entities,"noun_chunks":noun_chunks[:10],
            "has_nlp_verbs":has_nlp_verbs}


def _run_zero_shot(text):
    try:
        r = zero_shot(text, candidate_labels=NLP_CANDIDATE_LABELS, multi_label=False)
        top_label = r["labels"][0]
        top_score = r["scores"][0]
        is_nlp = top_label != "unrelated conversation"
        return {"top_label":top_label,
                "top_score": round(top_score,3) if is_nlp else 0.0,
                "all_scores":{l:round(s,3) for l,s in zip(r["labels"],r["scores"])},
                "is_nlp_label":is_nlp}
    except Exception as e:
        logger.warning(f"Zero-shot error: {e}")
        return {"top_label":"error","top_score":0.0,"all_scores":{}}


def _find_entities(text_lower):
    return [{"name":n,"type":t} for n,t in KNOWN_NLP_ENTITIES.items() if n in text_lower]


def _fuse_scores(keywords, entities, zs_score, zs_label, has_nlp_verbs):
    zs  = min(zs_score * 0.80, 0.60) if zs_label != "unrelated conversation" else 0.0
    kw  = min(len(keywords) * 0.10, 0.25)
    ent = min(len(entities) * 0.10, 0.20)
    vrb = 0.10 if has_nlp_verbs else 0.0
    total = min(zs + kw + ent + vrb, 1.0)
    return total, {
        "zero_shot_contribution": round(zs,3),
        "keyword_contribution":   round(kw,3),
        "entity_contribution":    round(ent,3),
        "verb_bonus":             round(vrb,3),
        "total":                  round(total,3),
    }