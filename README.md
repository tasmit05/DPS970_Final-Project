# DPS970_Final-Project: AI-Based SMS Spam Detection

We are developing machine learning system that classifies SMS messages as **spam** or **ham** (not spam), with a Streamlit app that compares three methods side by side.

**Team:** Tasmi Binte Touhid, Ishraq Anjum Naypunya, Pawandeep Kaur Chauhan

## Overview

Spam messages can contain ads, dangerous links and scams. Checking them by hand is slow, and simple keyword filters miss unusual wording. This project trains classifiers on labelled messages and compares them:

1. **Keyword baseline** - flags a message as spam when it matches enough spam patterns
2. **Multinomial Naive Bayes**
3. **Logistic Regression**

All three are evaluated on the same test set, using the same TF-IDF features, so the comparison is fair.

## Results

Test set: 1,034 messages (131 spam).

| Method | Accuracy | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|---|
| Keyword baseline | 97.29% | 98.13% | 80.15% | 88.24% | 2 | 26 |
| Logistic Regression | 98.74% | 99.17% | 90.84% | 94.82% | 1 | 12 |
| Multinomial Naive Bayes | 99.23% | 98.43% | 95.42% | 96.90% | 2 | 6 |

Naive Bayes performs best overall. Logistic Regression is the most cautious: it has the highest precision and the fewest legitimate messages blocked. Both models clearly beat the keyword baseline.

## Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from the UCI Machine Learning Repository (Almeida and Hidalgo).

- 5,572 messages: 4,825 ham and 747 spam
- 403 duplicates removed, leaving 5,166 messages
- 80/20 stratified train/test split (4,132 / 1,034), random seed 42

## How it works

1. **Cleaning:** lowercase, replace links, emails, long numbers and currency symbols with tokens, remove punctuation.
2. **Features:** TF-IDF on single words and word pairs (5,227 features), fitted on training data only.
3. **Models:** Naive Bayes (alpha tuned) and Logistic Regression (C tuned), both using cross-validation on the training data.
4. **App:** the saved vectorizer and models classify new messages entered by the user.

## Installation

Requires Python 3.10 or newer (tested on 3.12).

    git clone https://github.com/YOUR-USERNAME/DPS970_Final-Project.git
    cd DPS970_Final-Project
    python3 -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Run the app

The trained models are included in the repository, so you can launch the app directly:

    streamlit run app.py

Open http://localhost:8501 in your browser, choose an example or type your own message, and press **Classify**.

## Rebuild everything from scratch

    python prepare_data.py               # download data, clean, split, fit TF-IDF
    python baseline.py                   # keyword baseline
    python train_naive_bayes.py          # Naive Bayes
    python train_logistic_regression.py  # Logistic Regression
    python compare_models.py             # comparison chart
    python check_examples.py             # optional: see how new messages are processed

## Project structure

    .
    ├── app.py                         # Streamlit application
    ├── preprocessing.py               # shared cleaning, constants and loaders
    ├── prepare_data.py                # data download, EDA, split, TF-IDF
    ├── baseline.py                    # keyword baseline
    ├── train_naive_bayes.py           # Model 1
    ├── train_logistic_regression.py   # Model 2
    ├── compare_models.py              # comparison chart
    ├── check_examples.py              # shows how new messages are handled
    ├── requirements.txt
    ├── HANDOFF.md                     # how the parts fit together
    ├── data/
    │   ├── raw/                       # original dataset
    │   └── processed/                 # train/test files, TF-IDF matrices, vectorizer
    ├── models/                        # saved Naive Bayes and Logistic Regression models
    └── outputs/                       # metrics, confusion matrices, error files, charts

## Team contributions

| Member | Responsibility |
|---|---|
| Ishraq Anjum Naypunya | Dataset, preprocessing, TF-IDF, keyword baseline |
| Pawandeep Kaur Chauhan | Multinomial Naive Bayes, evaluation, model comparison |
| Tasmi Binte Touhid | Logistic Regression, Streamlit app, integration |

## Limitations

- The dataset is small and mostly older English messages, so modern phishing and other languages may be handled worse.
- The test set has only 131 spam messages, so small differences between models should be read carefully.
- The app runs locally and classifies one message at a time.
- Saved models need a compatible scikit-learn version (see `HANDOFF.md`).

## Acknowledgments

SMS Spam Collection dataset: Tiago A. Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository.