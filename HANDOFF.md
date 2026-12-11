# Day 1 Handoff - Data & Preprocessing (Ishraq)

## Setup
    pip install -r requirements.txt
    python prepare_data.py     # (already run by Ishraq; outputs are in data/processed/)

## Use the prepared data (Pawandeep & Tasmi)
    from preprocessing import load_prepared
    X_train, X_test, y_train, y_test, vectorizer = load_prepared()
    # X_*: sparse TF-IDF matrices | y_*: 0 = ham, 1 = spam

Both models MUST use these exact objects so the comparison is fair.

## Predicting a NEW message (Streamlit)
    X_new = vectorizer.transform(["Free prize! Call 09061701461 now"])
    model.predict(X_new)       # pass the RAW text; cleaning happens inside

Rules:
- Keep `preprocessing.py` in the same folder as the app (the saved vectorizer needs it).
- Never re-fit the vectorizer, never change TEST_SIZE / RANDOM_STATE.
- Label meaning: ham = 0, spam = 1.

## Files
- data/processed/train.csv, test.csv  (label, message, clean_message, label_num)
- data/processed/X_train.npz, X_test.npz, y_train.npy, y_test.npy
- data/processed/tfidf_vectorizer.joblib
- outputs/baseline_results.json, baseline_confusion_matrix.png, baseline_false_*.csv
- outputs/dataset_summary.json, eda_overview.png
