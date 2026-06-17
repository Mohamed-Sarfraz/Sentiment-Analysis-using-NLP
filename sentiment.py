"""
SentiScope - Sentiment Analysis System
21CSE356T - Natural Language Processing | FT3 Project

Techniques Used:
1. Preprocessing      - Tokenization, Stopword Removal, Stemming  (Unit 1)
2. Feature Extraction - Bag of Words + TF-IDF Vectorization        (Unit 2)
3. Classification     - Naive Bayes + Lexicon-based scoring         (Unit 3)
"""

import re
import math
from collections import defaultdict

# ─────────────────────────────────────────────
# UNIT 1: Preprocessing Pipeline
# ─────────────────────────────────────────────

STOPWORDS = {
    "a","an","the","is","it","in","on","at","to","for","of","and","or",
    "but","with","this","that","was","are","be","been","by","from","as",
    "have","has","had","not","their","they","we","he","she","its","which",
    "who","will","can","could","would","should","may","might","do","does",
    "i","me","my","your","you","its","our","they","them","their","just",
    "been","also","very","so","too","than","then","when","where","how"
}

# Simple suffix-stripping stemmer
SUFFIXES = ["ing","tion","ness","ful","less","ed","er","ly","able","ive"]

def stem(word):
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) > 3:
            return word[:-len(suffix)]
    return word

def preprocess(text):
    """Lowercase, remove punctuation, tokenize, remove stopwords, stem."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    tokens = [stem(t) for t in tokens if t not in STOPWORDS and len(t) > 2]
    return tokens


# ─────────────────────────────────────────────
# UNIT 2: Sentiment Lexicon + TF-IDF Features
# ─────────────────────────────────────────────

POSITIVE_WORDS = {
    "good","great","excellent","amazing","wonderful","fantastic","superb",
    "brilliant","outstanding","perfect","love","loved","enjoy","enjoyed",
    "best","better","recommend","recommended","beautiful","awesome","nice",
    "incredible","impressive","delightful","pleasant","happy","positive",
    "worth","interesting","entertaining","fun","exciting","hilarious",
    "masterpiece","gem","solid","strong","powerful","moving","touching",
    "satisfying","pleased","glad","thrilled","captivating","engaging"
}

NEGATIVE_WORDS = {
    "bad","terrible","awful","horrible","worst","poor","boring","dull",
    "disappointing","disappointed","waste","wasted","mediocre","weak",
    "unpleasant","ugly","hate","hated","dislike","disliked","overrated",
    "slow","predictable","confusing","confused","annoying","annoyed",
    "stupid","ridiculous","pointless","forgettable","bland","flat",
    "pathetic","dreadful","unbearable","painful","tedious","frustrating"
}

NEGATION_WORDS = {"not","no","never","neither","nor","hardly","barely","scarcely"}

INTENSIFIERS = {"very","extremely","absolutely","incredibly","totally","really","so","quite"}

def lexicon_score(text):
    """
    Unit 2: Score text using sentiment lexicon with negation handling.
    Returns score > 0 (positive), < 0 (negative), ~0 (neutral).
    """
    tokens = text.lower().split()
    score = 0
    i = 0
    while i < len(tokens):
        word = re.sub(r"[^a-z]", "", tokens[i])
        multiplier = 1.0

        # Check for intensifier before this word
        if i > 0 and re.sub(r"[^a-z]", "", tokens[i-1]) in INTENSIFIERS:
            multiplier = 1.5

        # Check for negation in a 3-word window before
        negated = any(
            re.sub(r"[^a-z]", "", tokens[j]) in NEGATION_WORDS
            for j in range(max(0, i-3), i)
        )

        if word in POSITIVE_WORDS:
            score += multiplier * (-1 if negated else 1)
        elif word in NEGATIVE_WORDS:
            score += multiplier * (1 if negated else -1)
        i += 1
    return score

def compute_tfidf_features(text, corpus_idf=None):
    """Unit 2: Compute TF-IDF feature vector for the input text."""
    tokens = preprocess(text)
    tf = defaultdict(int)
    for t in tokens:
        tf[t] += 1
    total = len(tokens) if tokens else 1
    tf = {w: c / total for w, c in tf.items()}

    if corpus_idf:
        tfidf = {w: tf[w] * corpus_idf.get(w, 1.0) for w in tf}
    else:
        tfidf = tf
    return tfidf


# ─────────────────────────────────────────────
# UNIT 3: Naive Bayes Classifier (train-free)
# ─────────────────────────────────────────────

# Pre-computed log-probability tables (simplified Naive Bayes priors)
# In a real system these come from training on IMDB/product review datasets
POS_PRIOR = math.log(0.5)
NEG_PRIOR = math.log(0.5)

def naive_bayes_predict(text):
    """
    Unit 3: Naive Bayes sentiment using lexicon priors.
    P(positive|text) vs P(negative|text) via log-sum of word likelihoods.
    """
    tokens = preprocess(text)
    log_pos = POS_PRIOR
    log_neg = NEG_PRIOR

    for token in tokens:
        if token in POSITIVE_WORDS:
            log_pos += math.log(0.85)
            log_neg += math.log(0.15)
        elif token in NEGATIVE_WORDS:
            log_pos += math.log(0.15)
            log_neg += math.log(0.85)
        else:
            log_pos += math.log(0.50)
            log_neg += math.log(0.50)

    # Softmax to get probabilities
    max_log = max(log_pos, log_neg)
    pos_prob = math.exp(log_pos - max_log)
    neg_prob = math.exp(log_neg - max_log)
    total = pos_prob + neg_prob
    pos_prob /= total
    neg_prob /= total
    return pos_prob, neg_prob


# ─────────────────────────────────────────────
# UNIT 3: Combined Ensemble Classifier
# ─────────────────────────────────────────────

def analyze_sentiment(text):
    """
    Final ensemble: combines lexicon score + Naive Bayes probability.
    Returns label, confidence, breakdown.
    """
    if not text.strip():
        return "Neutral", 0.5, {}

    lex_score  = lexicon_score(text)
    pos_p, neg_p = naive_bayes_predict(text)

    # Normalize lexicon score to 0-1
    lex_norm = 1 / (1 + math.exp(-lex_score))  # sigmoid

    # Ensemble: 40% lexicon + 60% Naive Bayes
    final_pos = 0.4 * lex_norm + 0.6 * pos_p
    final_neg = 1 - final_pos

    if final_pos > 0.60:
        label = "Positive"
        confidence = final_pos
    elif final_neg > 0.60:
        label = "Negative"
        confidence = final_neg
    else:
        label = "Neutral"
        confidence = 0.5

    # Top contributing words
    tokens = text.lower().split()
    pos_words = [re.sub(r"[^a-z]", "", t) for t in tokens if re.sub(r"[^a-z]", "", t) in POSITIVE_WORDS]
    neg_words = [re.sub(r"[^a-z]", "", t) for t in tokens if re.sub(r"[^a-z]", "", t) in NEGATIVE_WORDS]

    breakdown = {
        "lexicon_score": round(lex_score, 3),
        "nb_positive":   round(pos_p, 3),
        "nb_negative":   round(neg_p, 3),
        "final_positive": round(final_pos, 3),
        "final_negative": round(final_neg, 3),
        "positive_words": list(set(pos_words)),
        "negative_words": list(set(neg_words)),
    }
    return label, round(confidence, 3), breakdown


# ─────────────────────────────────────────────
# Batch Analysis
# ─────────────────────────────────────────────

def analyze_multiple(reviews):
    """Analyze a list of reviews and return summary stats."""
    results = []
    for r in reviews:
        label, conf, breakdown = analyze_sentiment(r)
        results.append({"text": r, "label": label, "confidence": conf, "breakdown": breakdown})

    pos_count = sum(1 for r in results if r["label"] == "Positive")
    neg_count = sum(1 for r in results if r["label"] == "Negative")
    neu_count = sum(1 for r in results if r["label"] == "Neutral")

    return results, {"positive": pos_count, "negative": neg_count, "neutral": neu_count}


# ─────────────────────────────────────────────
# CLI Demo
# ─────────────────────────────────────────────

if __name__ == "__main__":
    samples = [
        "This movie was absolutely amazing! The acting was brilliant and the story was captivating.",
        "Terrible film. Boring plot, bad acting, and a complete waste of time.",
        "It was okay. Not great but not terrible either. Some parts were interesting.",
        "I loved this product! Works perfectly and arrived quickly. Highly recommend!",
        "Very disappointing. The quality is poor and it broke after one week.",
    ]

    print("=" * 65)
    print("SENTISCOPE — NLP SENTIMENT ANALYSIS")
    print("=" * 65)

    for review in samples:
        label, conf, breakdown = analyze_sentiment(review)
        emoji = "😊" if label == "Positive" else "😞" if label == "Negative" else "😐"
        print(f"\n{emoji}  [{label}] ({conf*100:.1f}% confidence)")
        print(f"   \"{review[:70]}...\"" if len(review) > 70 else f"   \"{review}\"")
        if breakdown["positive_words"]:
            print(f"   ✅ Positive signals: {', '.join(breakdown['positive_words'])}")
        if breakdown["negative_words"]:
            print(f"   ❌ Negative signals: {', '.join(breakdown['negative_words'])}")

    print("\n" + "=" * 65)
