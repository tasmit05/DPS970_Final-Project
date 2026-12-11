"""
baseline.py  --  Day 1, step 2 (owner: Ishraq)

Run:  python baseline.py   (after prepare_data.py)

A simple rule-based spam filter: count how many spam keywords/patterns a
message contains and call it spam if the count reaches a threshold. The
threshold is chosen on the TRAINING set only; results are reported on the
TEST set, which is the same test set the ML models use.
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

from preprocessing import OUTPUT_DIR, load_split_dataframes, save_json

# Regex patterns, matched against the lowercase RAW message.
SPAM_PATTERNS = [
    r"\bfree\b", r"\bwin(?:ner|ners|ning)?\b", r"\bprize\b", r"\bcash\b",
    r"\bclaim\b", r"\burgent\b", r"\bcongratulations?\b", r"\bguaranteed?\b",
    r"\boffer\b", r"\bcall now\b", r"\btxt\b", r"\btext\s+\w+\s+to\b",
    r"\breply\b", r"\bstop\b", r"\bsubscri(?:be|ption)\b", r"\bmobile\b",
    r"\bcustomer\b", r"\bawarded?\b", r"\bselected\b", r"\bbonus\b",
    r"\bcredit\b", r"\bpounds?\b", r"\bpls? call\b", r"\bcontact\b",
    r"\bhttp", r"\bwww\.", r"\.com\b", r"[£$€]", r"\b\d{5,}\b",
]
COMPILED = [re.compile(p) for p in SPAM_PATTERNS]


def keyword_score(message: str) -> int:
    msg = str(message).lower()
    return sum(1 for p in COMPILED if p.search(msg))


def predict(messages, threshold: int):
    return [1 if keyword_score(m) >= threshold else 0 for m in messages]


def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def classify_message(message: str, threshold: int = None) -> str:
    """Convenience for demos / Streamlit: returns 'spam' or 'ham'."""
    if threshold is None:
        threshold = BEST_THRESHOLD
    return "spam" if keyword_score(message) >= threshold else "ham"


# Chosen on the training set when this file is run; 2 is a sensible default.
BEST_THRESHOLD = 2


def main():
    global BEST_THRESHOLD
    train_df, test_df = load_split_dataframes()

    # Pick the threshold using TRAIN data only (no peeking at the test set).
    best_t, best_f1 = 1, -1
    print("Threshold search on training set:")
    for t in (1, 2, 3, 4):
        f1 = f1_score(train_df["label_num"], predict(train_df["message"], t))
        print(f"  threshold={t}: train F1 = {f1:.4f}")
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    BEST_THRESHOLD = best_t
    print(f"-> Using threshold = {best_t}\n")

    y_true = test_df["label_num"].to_numpy()
    y_pred = predict(test_df["message"], best_t)
    metrics = evaluate(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("KEYWORD BASELINE - TEST SET RESULTS")
    for k, v in metrics.items():
        print(f"  {k:<10}: {v:.4f}")
    print(f"  Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(cmap="Blues")
    plt.title(f"Keyword baseline (threshold={best_t})")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "baseline_confusion_matrix.png", dpi=150)
    plt.close()

    # Error analysis for the report
    errors = test_df.copy()
    errors["predicted"] = y_pred
    fps = errors[(errors.label_num == 0) & (errors.predicted == 1)]
    fns = errors[(errors.label_num == 1) & (errors.predicted == 0)]
    fps[["message"]].to_csv(OUTPUT_DIR / "baseline_false_positives.csv", index=False)
    fns[["message"]].to_csv(OUTPUT_DIR / "baseline_false_negatives.csv", index=False)
    print(f"\nSaved {len(fps)} false positives and {len(fns)} false negatives to outputs/")

    save_json({"threshold": best_t,
               "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
               "confusion_matrix": {"TN": int(tn), "FP": int(fp),
                                    "FN": int(fn), "TP": int(tp)}},
              OUTPUT_DIR / "baseline_results.json")


if __name__ == "__main__":
    main()
