"""Live demo: paste an airline complaint tweet, get the department that should handle it.

Run locally with:  streamlit run app.py
"""
import re

import nltk
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Same mapping, cleaning and model as the notebook's complaint-routing section
DEPARTMENT = {
    "Customer Service Issue": "Customer Care",
    "Late Flight": "Flight Operations",
    "Cancelled Flight": "Flight Operations",
    "Lost Luggage": "Baggage Services",
    "Damaged Luggage": "Baggage Services",
    "Bad Flight": "Cabin Crew & In-flight",
    "Flight Attendant Complaints": "Cabin Crew & In-flight",
    "Flight Booking Problems": "Reservations",
    "longlines": "Airport Ground Staff",
}
MIN_CONFIDENCE = 0.5

nltk.download("stopwords", quiet=True)
STOP_WORDS = set(nltk.corpus.stopwords.words("english"))


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # remove links
    text = re.sub(r"@\w+|\#", "", text)  # remove @mentions and hashtags
    text = re.sub(r"[^a-z\s]", "", text)  # keep only letters
    return " ".join(w for w in text.split() if w not in STOP_WORDS)


@st.cache_resource  # train once per server start, not on every visitor click
def load_router():
    df = pd.read_csv("Dataset/Airline-Sentiment-2-w-AA.csv", encoding="latin1")
    complaints = df[df["negativereason"].isin(list(DEPARTMENT))]
    router = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    router.fit(complaints["text"].apply(clean_text), complaints["negativereason"].map(DEPARTMENT))
    # Self-check: an obvious baggage complaint must reach Baggage Services
    lost_bag = clean_text("@united you lost my bag and nobody can find my suitcase")
    assert router.predict([lost_bag])[0] == "Baggage Services"
    return router


st.title("✈️ Airline Complaint Router")
st.write(
    "Paste a complaint tweet and the model picks the department that should handle it. "
    "If it is less than 50% sure, the tweet goes to a person instead."
)

tweet = st.text_area("Complaint tweet", "@united you lost my bag and nobody can find my suitcase")

if st.button("Route complaint"):
    cleaned = clean_text(tweet)
    if not cleaned:
        st.warning("Please type a complaint with some words in it.")
    else:
        router = load_router()
        probs = pd.Series(router.predict_proba([cleaned])[0], index=router.classes_)
        if probs.max() < MIN_CONFIDENCE:
            st.warning(f"Human Review — the model is only {probs.max():.0%} sure (best guess: {probs.idxmax()})")
        else:
            st.success(f"{probs.idxmax()} — {probs.max():.0%} confidence")
        st.bar_chart(probs)

st.caption(
    "TF-IDF + Logistic Regression trained on 7,988 human-labelled complaint tweets from February 2015. "
    "In the notebook's test on unseen complaints it was 67% accurate overall, and 83% accurate on the "
    "51% of complaints it was confident enough to route."
)
