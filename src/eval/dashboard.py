"""
Ticket Triage — Evaluation Dashboard
Shows live predictions from the API on seed data.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import time
import pandas as pd
import streamlit as st
from collections import Counter

st.set_page_config(page_title="Ticket Triage Eval", layout="wide", page_icon="🎫")
st.title("Ticket Triage — Evaluation Dashboard 🎫")
st.caption("Live predictions from the mock inference engine + accuracy on seed data")

SEED_CSV = Path(__file__).parent.parent.parent / "data" / "seed" / "seed.csv"
TOPIC_LABELS  = ["login", "billing", "bug", "feature", "shipping", "other"]
SENT_LABELS   = ["neg", "neu", "pos"]


# ── Load seed data ─────────────────────────────────────────────────────────────
@st.cache_data
def load_seed():
    return pd.read_csv(SEED_CSV)


# ── Run inference on seed data ─────────────────────────────────────────────────
@st.cache_data
def run_predictions(df: pd.DataFrame):
    from src.infer.service import _mock_infer
    records = []
    for _, row in df.iterrows():
        topic_pred, sent_pred, topic_probs, sent_probs = _mock_infer(row["text"])
        records.append({
            "text":         row["text"],
            "true_topic":   row["topic"],
            "pred_topic":   topic_pred,
            "topic_correct":row["topic"] == topic_pred,
            "true_sent":    row["sentiment"],
            "pred_sent":    sent_pred,
            "sent_correct": row["sentiment"] == sent_pred,
            "topic_score":  topic_probs[topic_pred],
            "sent_score":   sent_probs[sent_pred],
        })
    return pd.DataFrame(records)


if not SEED_CSV.exists():
    st.error(f"Seed data not found at {SEED_CSV}")
    st.stop()

df   = load_seed()
pred = run_predictions(df)

# ── Top metrics ───────────────────────────────────────────────────────────────
topic_acc = pred["topic_correct"].mean()
sent_acc  = pred["sent_correct"].mean()
both_acc  = (pred["topic_correct"] & pred["sent_correct"]).mean()
n         = len(pred)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Samples",         str(n))
col2.metric("Topic Accuracy",  f"{topic_acc:.1%}")
col3.metric("Sentiment Acc.",  f"{sent_acc:.1%}")
col4.metric("Both Correct",    f"{both_acc:.1%}")

st.divider()

# ── Per-class breakdown ───────────────────────────────────────────────────────
col_t, col_s = st.columns(2)

with col_t:
    st.subheader("Topic — per-class accuracy")
    rows = []
    for lbl in TOPIC_LABELS:
        sub = pred[pred["true_topic"] == lbl]
        if len(sub):
            rows.append({"Topic": lbl, "Samples": len(sub),
                         "Correct": sub["topic_correct"].sum(),
                         "Accuracy": f"{sub['topic_correct'].mean():.1%}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with col_s:
    st.subheader("Sentiment — per-class accuracy")
    rows = []
    for lbl in SENT_LABELS:
        sub = pred[pred["true_sent"] == lbl]
        if len(sub):
            rows.append({"Sentiment": lbl, "Samples": len(sub),
                         "Correct": sub["sent_correct"].sum(),
                         "Accuracy": f"{sub['sent_correct'].mean():.1%}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.divider()

# ── Errors explorer ───────────────────────────────────────────────────────────
st.subheader("Error Explorer")
errors = pred[~pred["topic_correct"] | ~pred["sent_correct"]].copy()
if errors.empty:
    st.success("No errors on seed data!")
else:
    st.write(f"{len(errors)} misclassified samples:")
    st.dataframe(
        errors[["text","true_topic","pred_topic","true_sent","pred_sent","topic_score","sent_score"]],
        use_container_width=True, hide_index=True
    )

st.divider()

# ── Live inference demo ───────────────────────────────────────────────────────
st.subheader("Live Inference Demo")
user_text = st.text_area("Enter a support ticket:", value="My card was charged twice and I need a refund urgently!")
if st.button("Classify ▶", type="primary"):
    from src.infer.service import _mock_infer
    from src.infer.preprocess import redact
    red, n_redacted = redact(user_text)
    if n_redacted:
        st.info(f"Redacted {n_redacted} PII element(s) before inference.")
    topic, sent, tp, sp = _mock_infer(red)

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Topic", topic, f"confidence {tp[topic]:.1%}")
        st.bar_chart(pd.DataFrame({"score": tp}, index=list(tp.keys())))
    with c2:
        st.metric("Sentiment", sent, f"confidence {sp[sent]:.1%}")
        st.bar_chart(pd.DataFrame({"score": sp}, index=list(sp.keys())))
