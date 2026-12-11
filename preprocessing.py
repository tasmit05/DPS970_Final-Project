"""
preprocessing.py  --  SHARED by the whole team (owner: Ishraq)

Everything that touches raw text lives here so that Naive Bayes, Logistic
Regression, the baseline and the Streamlit app all clean messages EXACTLY
the same way.

Teammates only need:
    from preprocessing import load_prepared
    X_train, X_test, y_train, y_test, vectorizer = load_prepared()
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

# ----------------------------------------------------------------------------
# Paths and constants (do NOT change after Day 1, or the split will change)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "data" / "raw" / "SMSSpamCollection"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ----------------------------------------------------------------------------
# Text cleaning
# ----------------------------------------------------------------------------
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b\w+\.(?:com|net|org|co\.uk)\b\S*")
LONG_NUMBER_RE = re.compile(r"\b\d{5,}\b")  # phone numbers, short codes, etc.
CURRENCY_RE = re.compile(r"[£$€]")
NON_LETTER_RE = re.compile(r"[^a-z\s]")
SPACES_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """Lowercase a message and normalise URLs, emails, long numbers and money
    symbols into placeholder tokens (they are strong spam signals), then strip
    everything that is not a letter."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = LONG_NUMBER_RE.sub(" longnumtoken ", text)
    text = CURRENCY_RE.sub(" currencytoken ", text)
    text = NON_LETTER_RE.sub(" ", text)
    return SPACES_RE.sub(" ", text).strip()


def build_vectorizer() -> TfidfVectorizer:
    """The one and only TF-IDF configuration used in the project.
    NOTE: it takes RAW messages; cleaning happens inside via `preprocessor`."""
    return TfidfVectorizer(
        preprocessor=clean_text,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


# ----------------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------------
def load_raw_data() -> pd.DataFrame:
    """Load the UCI file (tab separated, no header: label<TAB>message)."""
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_FILE}. Run `python prepare_data.py` "
            "(it downloads it) or place the 'SMSSpamCollection' file there."
        )
    try:
        return pd.read_csv(RAW_FILE, sep="\t", header=None,
                           names=["label", "message"], encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(RAW_FILE, sep="\t", header=None,
                           names=["label", "message"], encoding="latin-1")


def load_split_dataframes():
    """Return (train_df, test_df) with columns:
    label, message, clean_message, label_num (ham=0, spam=1)."""
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv", keep_default_na=False)
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv", keep_default_na=False)
    return train_df, test_df


def load_vectorizer() -> TfidfVectorizer:
    """The TF-IDF vectorizer fitted on the TRAINING data only."""
    return joblib.load(PROCESSED_DIR / "tfidf_vectorizer.joblib")


def load_prepared():
    """Everything the model owners need, in one call.
    Returns X_train, X_test (sparse TF-IDF), y_train, y_test (0=ham, 1=spam),
    and the fitted vectorizer (use it for new messages in Streamlit)."""
    X_train = sparse.load_npz(PROCESSED_DIR / "X_train.npz")
    X_test = sparse.load_npz(PROCESSED_DIR / "X_test.npz")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    return X_train, X_test, y_train, y_test, load_vectorizer()


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
