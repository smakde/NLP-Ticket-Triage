from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict
import time
from typing import Dict, Optional

from .preprocess import redact

router = APIRouter()

# ── Label maps ────────────────────────────────────────────────────────────────
TOPIC_LABELS = ["login", "billing", "bug", "feature", "shipping", "other"]
SENT_LABELS  = ["neg", "neu", "pos"]

# ── Real model (optional) ─────────────────────────────────────────────────────
import os
import json
from pathlib import Path

_REAL_MODEL   = None
_TOKENIZER    = None
ART_DIR       = Path("artifacts/model")

def _try_load_real_model():
    global _REAL_MODEL, _TOKENIZER, TOPIC_LABELS, SENT_LABELS
    if not ART_DIR.exists():
        return
    try:
        import torch
        from transformers import AutoTokenizer
        from ..models.multitask_head import MultiTask

        with open(ART_DIR / "label_maps.json") as f:
            maps = json.load(f)
        TOPIC_LABELS = maps.get("topics", TOPIC_LABELS)
        SENT_LABELS  = maps.get("sentiment", SENT_LABELS)

        with open(ART_DIR / "model_config.json") as f:
            cfg = json.load(f)

        _TOKENIZER   = AutoTokenizer.from_pretrained(ART_DIR)
        _REAL_MODEL  = MultiTask(
            enc=cfg["model_name"],
            n_topic=len(TOPIC_LABELS),
            n_sent=len(SENT_LABELS),
        )
        _REAL_MODEL.load_state_dict(
            torch.load(ART_DIR / "pytorch_model.bin", map_location="cpu")
        )
        _REAL_MODEL.eval()
    except Exception:
        _REAL_MODEL = None
        _TOKENIZER  = None

_try_load_real_model()

# ── Schemas ────────────────────────────────────────────────────────────────────
class PredictIn(BaseModel):
    text: str
    top_k: Optional[int] = None


class ClassOut(BaseModel):
    label: str
    score: float


class PredictOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    topic:         ClassOut
    sentiment:     ClassOut
    probs:         Dict[str, Dict[str, float]]
    latency_ms:    int
    model_version: str


# ── Inference helpers ─────────────────────────────────────────────────────────

def _mock_infer(text: str):
    """Deterministic keyword-based mock — used when no trained model is present."""
    t = text.lower()

    topic = "other"
    if any(k in t for k in ["login", "password", "reset", "sign in", "access"]):
        topic = "login"
    elif any(k in t for k in ["refund", "charge", "invoice", "billing", "payment"]):
        topic = "billing"
    elif any(k in t for k in ["bug", "error", "crash", "fail", "broken", "not working"]):
        topic = "bug"
    elif any(k in t for k in ["feature", "improve", "add", "suggest", "request"]):
        topic = "feature"
    elif any(k in t for k in ["ship", "delivery", "tracking", "package", "order"]):
        topic = "shipping"

    neg_terms = sum(t.count(w) for w in ["not ", "no ", "can't", "error", "fail", "broken"])
    pos_terms = sum(t.count(w) for w in ["thanks", "great", "love", "awesome", "perfect"])
    excls = t.count("!")
    raw = 0.5 + (pos_terms - neg_terms) * 0.1 + excls * 0.05
    score = max(0.05, min(0.95, raw))
    sent = "pos" if score > 0.6 else ("neg" if score < 0.4 else "neu")

    n_topics = len(TOPIC_LABELS)
    topic_probs = {
        lbl: round(0.82 if lbl == topic else 0.18 / max(n_topics - 1, 1), 4)
        for lbl in TOPIC_LABELS
    }
    n_sents = len(SENT_LABELS)
    sent_probs = {
        lbl: round(0.9 if lbl == sent else 0.1 / max(n_sents - 1, 1), 4)
        for lbl in SENT_LABELS
    }
    return topic, sent, topic_probs, sent_probs


def _real_infer(text: str):
    """Run DistilBERT fine-tuned model if loaded."""
    if _REAL_MODEL is None or _TOKENIZER is None:
        return None
    import torch
    import torch.nn.functional as F

    tok = _TOKENIZER(
        text, truncation=True, padding="max_length",
        max_length=128, return_tensors="pt"
    )
    with torch.no_grad():
        t_logits, s_logits = _REAL_MODEL(tok["input_ids"], tok["attention_mask"])
        t_prob = F.softmax(t_logits, dim=-1).squeeze(0).tolist()
        s_prob = F.softmax(s_logits, dim=-1).squeeze(0).tolist()

    topic_idx = int(max(range(len(t_prob)), key=lambda i: t_prob[i]))
    sent_idx  = int(max(range(len(s_prob)), key=lambda i: s_prob[i]))
    topic_probs = {lbl: round(float(t_prob[i]), 4) for i, lbl in enumerate(TOPIC_LABELS)}
    sent_probs  = {lbl: round(float(s_prob[i]), 4) for i, lbl in enumerate(SENT_LABELS)}
    return TOPIC_LABELS[topic_idx], SENT_LABELS[sent_idx], topic_probs, sent_probs


# ── Endpoint ───────────────────────────────────────────────────────────────────

@router.post("/predict", response_model=PredictOut)
async def predict(inp: PredictIn):
    t0 = time.time()
    red_text, _ = redact(inp.text)

    real = _real_infer(red_text)
    if real is not None:
        topic, sent, topic_probs, sent_probs = real
        model_version = "distilbert-finetuned"
    else:
        topic, sent, topic_probs, sent_probs = _mock_infer(red_text)
        model_version = "mock-keyword-0.1.0"

    latency_ms = int((time.time() - t0) * 1000)

    return PredictOut(
        topic=ClassOut(label=topic, score=topic_probs[topic]),
        sentiment=ClassOut(label=sent, score=sent_probs[sent]),
        probs={"topic": topic_probs, "sentiment": sent_probs},
        latency_ms=latency_ms,
        model_version=model_version,
    )
