"""
app.py  --  Streamlit interface

Run:  streamlit run app.py

Needs, in the same project folder:
  preprocessing.py
  data/processed/tfidf_vectorizer.joblib   (from prepare_data.py)
  models/logistic_regression.joblib        (from train_logistic_regression.py)
  models/naive_bayes.joblib                (from Pawandeep's training script)
"""
import json

import joblib
import streamlit as st

from baseline import keyword_score
from preprocessing import BASE_DIR, OUTPUT_DIR, clean_text, load_vectorizer

MODELS_DIR = BASE_DIR / "models"

EXAMPLES = {
    "(type your own)": "",
    "Normal message": "Hey, are we still meeting for lunch tomorrow?",
    "Obvious spam": "WINNER!! You have been selected to receive a £900 prize. Call 09061701461 now!",
    "Suspicious link": "Your parcel is waiting, confirm details at http://bit.ly/abc123",
    "Short message": "ok",
    "Unusual wording": "Dear customer, your account has been credited. Reply YES to claim your reward.",
}


@st.cache_resource
def load_assets():
    vectorizer = load_vectorizer()
    models = {}
    for name, filename in [("Logistic Regression", "logistic_regression.joblib"),
                           ("Naive Bayes", "naive_bayes.joblib")]:
        path = MODELS_DIR / filename
        models[name] = joblib.load(path) if path.exists() else None
    try:
        with open(OUTPUT_DIR / "baseline_results.json") as f:
            threshold = json.load(f)["threshold"]
    except FileNotFoundError:
        threshold = 2
    return vectorizer, models, threshold


st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")
st.title("📩 SMS Spam Detector")
st.caption("Compares Multinomial Naive Bayes, Logistic Regression and a keyword baseline.")

try:
    vectorizer, models, threshold = load_assets()
except FileNotFoundError:
    st.error("Prepared data not found. Run `python prepare_data.py` first.")
    st.stop()

choice = st.selectbox("Try an example", list(EXAMPLES))
message = st.text_area("SMS message", value=EXAMPLES[choice], height=120,
                       placeholder="Paste or type an SMS message here...")

if st.button("Classify", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        X_new = vectorizer.transform([message])  # raw text; cleaning is inside
        cols = st.columns(3)

        for col, (name, model) in zip(cols[:2], models.items()):
            with col:
                st.subheader(name)
                if model is None:
                    st.info("Model file not found yet.")
                    continue
                pred = int(model.predict(X_new)[0])
                p_spam = float(model.predict_proba(X_new)[0][1])
                (st.error if pred else st.success)("SPAM" if pred else "HAM")
                st.metric("Spam probability", f"{p_spam * 100:.1f}%")

        with cols[2]:
            st.subheader("Keyword baseline")
            score = keyword_score(message)
            is_spam = score >= threshold
            (st.error if is_spam else st.success)("SPAM" if is_spam else "HAM")
            st.metric("Keywords matched", score)

        with st.expander("How the message was processed"):
            st.write("**Cleaned text:**", clean_text(message))

with st.expander("Model performance on the test set"):
    for label, fname in [("Naive Bayes", "nb_results.json"),
                         ("Logistic Regression", "lr_results.json"),
                         ("Keyword baseline", "baseline_results.json")]:
        path = OUTPUT_DIR / fname
        if path.exists():
            with open(path) as f:
                st.write(f"**{label}**", json.load(f).get("metrics", {}))