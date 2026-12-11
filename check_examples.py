"""
check_examples.py  --  Day 3 (owner: Ishraq)

Run:  python check_examples.py
Shows how new SMS messages are cleaned, vectorized and judged by the baseline,
using the SAME pipeline the Streamlit app must use.
"""
import json

from baseline import classify_message
from preprocessing import OUTPUT_DIR, clean_text, load_vectorizer

EXAMPLES = [
    "Hey, are we still meeting for lunch tomorrow?",
    "WINNER!! You have been selected to receive a £900 prize. Call 09061701461 now!",
    "Free entry in a weekly competition! Text WIN to 80086 to claim.",
    "ok",
    "Your parcel is waiting, confirm details at http://bit.ly/abc123 or lose it",
    "can u pick up milk on ur way home",
    "URGENT! Your mobile account has been credited with $500 cash. Reply YES to claim.",
]


def main():
    vec = load_vectorizer()
    try:  # use the threshold chosen by baseline.py if it exists
        with open(OUTPUT_DIR / "baseline_results.json") as f:
            threshold = json.load(f)["threshold"]
    except FileNotFoundError:
        threshold = None

    for msg in EXAMPLES:
        X = vec.transform([msg])  # pass the RAW message
        print(f"RAW      : {msg}")
        print(f"CLEAN    : {clean_text(msg)}")
        print(f"TF-IDF   : {X.shape[1]} features, {X.nnz} non-zero")
        print(f"BASELINE : {classify_message(msg, threshold)}\n")


if __name__ == "__main__":
    main()
