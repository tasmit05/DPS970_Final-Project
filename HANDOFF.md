# Project Handoff - SMS Spam Detection (DPS970)

This file explains how the whole project fits together: the data, the three methods, the Streamlit app, and the rules everyone must follow so the results stay comparable.

| Part | Owner | Main files |
|---|---|---|
| Data, preprocessing, keyword baseline | Ishraq | `prepare_data.py`, `preprocessing.py`, `baseline.py`, `check_examples.py` |
| Multinomial Naive Bayes | Pawandeep | `train_naive_bayes.py` |
| Logistic Regression, Streamlit app | Tasmi | `train_logistic_regression.py`, `app.py` |
| Model comparison | Shared | `compare_models.py` |

## 1. Setup

Python 3.10 or newer (tested on 3.12).

    python3 -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Saved models (`.joblib`) only load reliably with the same scikit-learn version that created them. If you see version warnings or load errors, run `pip freeze | grep -i scikit-learn`, compare versions across team members, and retrain (section 2) if they differ.

## 2. Run order (rebuilding everything from scratch)

Run from the project root, in this order:

    python prepare_data.py              # downloads the dataset if missing, cleans, splits, fits TF-IDF
    python baseline.py                  # keyword baseline + chooses its threshold
    python train_naive_bayes.py         # trains and evaluates Naive Bayes
    python train_logistic_regression.py # trains and evaluates Logistic Regression
    python compare_models.py            # comparison chart of all three methods
    python check_examples.py            # optional: shows how new messages are processed
    streamlit run app.py                # launches the app at http://localhost:8501

All outputs are already committed to the repository, so you can skip straight to `streamlit run app.py` to demo the app.

## 3. The data contract (everyone must use this)

    from preprocessing import load_prepared
    X_train, X_test, y_train, y_test, vectorizer = load_prepared()
    # X_*: sparse TF-IDF matrices | y_*: 0 = ham, 1 = spam

Both machine learning models MUST use these exact objects so the comparison is fair.

Dataset facts (from `outputs/dataset_summary.json`):

| Item | Value |
|---|---|
| Raw messages | 5,572 (4,825 ham, 747 spam) |
| Missing values | 0 |
| Duplicates removed | 403 |
| Messages after cleaning | 5,166 |
| Train / test | 4,132 / 1,034 (80/20, stratified, seed 42) |
| TF-IDF features | 5,227 |

## 4. Predicting a NEW message

The models were trained on TF-IDF features, so a new message must go through the saved vectorizer first. Pass the RAW text; cleaning happens inside the vectorizer.

    import joblib
    from preprocessing import load_vectorizer

    vectorizer = load_vectorizer()
    model = joblib.load("models/logistic_regression.joblib")   # or models/naive_bayes.joblib

    X_new = vectorizer.transform(["Free prize! Call 09061701461 now"])
    model.predict(X_new)               # [1] = spam, [0] = ham
    model.predict_proba(X_new)[0][1]   # spam probability

The keyword baseline lives in `baseline.py`. It counts how many spam patterns match a message and flags spam when the count reaches the threshold stored in `outputs/baseline_results.json` (key `threshold`).

## 5. The Streamlit app (`app.py`)

- Loads the vectorizer, both models and the baseline threshold once (cached).
- The user types a message or picks one of five examples, then presses Classify.
- Three panels show Logistic Regression, Naive Bayes and the keyword baseline (SPAM or HAM, plus spam probability or matched keywords).
- Two expandable sections show the cleaned text and the test-set metrics.
- If a model file is missing, the app shows a notice instead of crashing.

## 6. Final results (test set, 1,034 messages, 131 spam)

| Method | Accuracy | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|---|
| Keyword baseline | 97.29% | 98.13% | 80.15% | 88.24% | 2 | 26 |
| Logistic Regression (C = 100) | 98.74% | 99.17% | 90.84% | 94.82% | 1 | 12 |
| Multinomial Naive Bayes (alpha = 0.1) | 99.23% | 98.43% | 95.42% | 96.90% | 2 | 6 |

Naive Bayes is best overall. Logistic Regression has the best precision and the fewest false positives.

## 7. Files

**Code**
- `prepare_data.py` - download, EDA, cleaning, split, TF-IDF fitting
- `preprocessing.py` - shared cleaning function, constants and loaders (keep next to `app.py`)
- `baseline.py` - keyword baseline
- `train_naive_bayes.py`, `train_logistic_regression.py` - models
- `compare_models.py` - comparison chart
- `check_examples.py` - shows how example messages are processed
- `app.py` - Streamlit application

**Data** (`data/`)
- `raw/SMSSpamCollection` - original UCI file
- `processed/train.csv`, `test.csv` - columns: label, message, clean_message, label_num
- `processed/X_train.npz`, `X_test.npz`, `y_train.npy`, `y_test.npy` - TF-IDF matrices and labels
- `processed/tfidf_vectorizer.joblib` - the fitted vectorizer

**Models** (`models/`)
- `naive_bayes.joblib`, `logistic_regression.joblib`

**Outputs** (`outputs/`)
- `dataset_summary.json`, `eda_overview.png`
- `baseline_results.json`, `baseline_confusion_matrix.png`, `baseline_false_positives.csv`, `baseline_false_negatives.csv`
- `nb_results.json`, `nb_confusion_matrix.png`, `nb_false_positives.csv`, `nb_false_negatives.csv`
- `lr_results.json`, `lr_confusion_matrix.png`, `lr_false_positives.csv`, `lr_false_negatives.csv`
- `model_comparison.png`

## 8. Rules

- Keep `preprocessing.py` in the same folder as `app.py`; the saved vectorizer needs it.
- Never re-fit the vectorizer and never change `TEST_SIZE` or `RANDOM_STATE`. If you do, the split changes and all results must be regenerated.
- Label meaning: ham = 0, spam = 1.
- Tune hyperparameters on training data only (cross-validation), never on the test set.
- Do not add new features after Day 3; use Day 4 for testing, the report and submission.
- Pull before you start work (`git pull origin main`) and push small, working changes.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: streamlit` | Activate the environment, or run `python3 -m streamlit run app.py` |
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| Dataset not found | Run `python prepare_data.py` |
| Model file not found | Check you are in the project root and on the right branch, or retrain the model |
| scikit-learn version warning or load error | Match versions across the team, then rerun the training scripts |
| Port already in use | `streamlit run app.py --server.port 8502` |

