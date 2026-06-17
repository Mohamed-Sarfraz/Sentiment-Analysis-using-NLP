"""
SentiScope - Streamlit Web App
Run with: streamlit run app_sentiment.py
"""

import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from sentiment import analyze_sentiment, analyze_multiple

st.set_page_config(page_title="SentiScope", page_icon="🎭", layout="centered")

st.title("🎭 SentiScope")
st.caption("Sentiment Analysis for Movie & Product Reviews")

tab1, tab2 = st.tabs(["Single Review", "Batch Analysis"])

# ── Tab 1: Single Review ─────────────────────
with tab1:
    SAMPLES = {
        "(Paste your own)": "",
        "😊 Positive Movie": "This movie was absolutely amazing! The acting was brilliant and the story was captivating. I loved every minute of it. Highly recommend!",
        "😞 Negative Product": "Very disappointing. The quality is poor and it broke after just one week. Terrible product, complete waste of money.",
        "😐 Mixed Review": "The film had some good moments but overall it was quite boring. The acting was decent but the plot was confusing and slow.",
    }

    choice = st.selectbox("Load a sample", list(SAMPLES.keys()))
    text = st.text_area("Enter a review", value=SAMPLES[choice], height=150,
                        placeholder="Type or paste a movie/product review here...")

    if st.button("Analyze", type="primary", use_container_width=True):
        if not text.strip():
            st.warning("Please enter a review.")
        else:
            label, conf, breakdown = analyze_sentiment(text)

            # Result banner
            color = {"Positive": "green", "Negative": "red", "Neutral": "orange"}[label]
            emoji = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}[label]
            st.markdown(f"### {emoji} Sentiment: **:{color}[{label}]**")

            # Confidence bar
            st.metric("Confidence", f"{conf*100:.1f}%")
            st.progress(conf)

            # Scores breakdown
            col1, col2, col3 = st.columns(3)
            col1.metric("Lexicon Score", breakdown["lexicon_score"])
            col2.metric("NB Positive", f"{breakdown['nb_positive']*100:.1f}%")
            col3.metric("NB Negative", f"{breakdown['nb_negative']*100:.1f}%")

            # Key words
            if breakdown["positive_words"]:
                st.success("✅ Positive signals: " + ", ".join(breakdown["positive_words"]))
            if breakdown["negative_words"]:
                st.error("❌ Negative signals: " + ", ".join(breakdown["negative_words"]))
            if not breakdown["positive_words"] and not breakdown["negative_words"]:
                st.info("😐 No strong sentiment words detected.")

# ── Tab 2: Batch Analysis ────────────────────
with tab2:
    st.markdown("Enter one review per line:")
    batch_text = st.text_area("Reviews (one per line)", height=200,
        placeholder="The movie was great!\nTerrible product, broke after a day.\nIt was okay, nothing special.")

    if st.button("Analyze All", type="primary", use_container_width=True):
        reviews = [r.strip() for r in batch_text.strip().split("\n") if r.strip()]
        if not reviews:
            st.warning("Please enter at least one review.")
        else:
            results, stats = analyze_multiple(reviews)

            # Summary
            col1, col2, col3 = st.columns(3)
            col1.metric("😊 Positive", stats["positive"])
            col2.metric("😞 Negative", stats["negative"])
            col3.metric("😐 Neutral",  stats["neutral"])

            st.divider()

            # Individual results
            for r in results:
                emoji = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}[r["label"]]
                color = {"Positive": "green", "Negative": "red", "Neutral": "orange"}[r["label"]]
                with st.expander(f"{emoji} {r['label']} ({r['confidence']*100:.1f}%) — {r['text'][:60]}..."):
                    st.markdown(f"**Full review:** {r['text']}")
                    if r["breakdown"]["positive_words"]:
                        st.success("✅ " + ", ".join(r["breakdown"]["positive_words"]))
                    if r["breakdown"]["negative_words"]:
                        st.error("❌ " + ", ".join(r["breakdown"]["negative_words"]))
