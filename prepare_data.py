"""
prepare_data.py  --  Day 1, step 1 (owner: Ishraq)

Run:  python prepare_data.py

Downloads (if needed), explores, cleans, splits and vectorizes the UCI SMS
Spam Collection, then saves everything teammates need into data/processed/.
"""
import io
import urllib.request
import zipfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split

from preprocessing import (OUTPUT_DIR, PROCESSED_DIR, RANDOM_STATE, RAW_FILE,
                           TEST_SIZE, build_vectorizer, clean_text,
                           load_raw_data, save_json)

DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def ensure_dataset():
    if RAW_FILE.exists():
        return
    print("Dataset not found locally. Trying to download from UCI...")
    try:
        RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATASET_URL, timeout=30) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            with z.open("SMSSpamCollection") as src, open(RAW_FILE, "wb") as dst:
                dst.write(src.read())
        print(f"Downloaded to {RAW_FILE}")
    except Exception as e:  # network blocked, URL changed, etc.
        raise SystemExit(
            f"Automatic download failed ({e}).\n"
            "Download the zip manually from\n"
            "  https://archive.ics.uci.edu/dataset/228/sms+spam+collection\n"
            f"and put the file named 'SMSSpamCollection' at:\n  {RAW_FILE}"
        )


def explore(df):
    print("\n=== 1. DATASET OVERVIEW ===")
    print(f"Total messages      : {len(df)}")
    counts = df["label"].value_counts()
    for label, n in counts.items():
        print(f"  {label:<5}: {n}  ({n / len(df) * 100:.1f}%)")
    n_missing = int(df.isna().sum().sum())
    n_dups = int(df.duplicated().sum())
    print(f"Missing values      : {n_missing}")
    print(f"Duplicate rows      : {n_dups}")

    lengths = df["message"].str.len()
    print("Average length (chars): "
          f"ham={lengths[df.label == 'ham'].mean():.1f}, "
          f"spam={lengths[df.label == 'spam'].mean():.1f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    counts.plot(kind="bar", ax=ax[0], color=["tab:blue", "tab:red"])
    ax[0].set_title("Class distribution")
    ax[0].set_ylabel("Messages")
    ax[0].tick_params(axis="x", rotation=0)
    ax[1].hist([lengths[df.label == "ham"], lengths[df.label == "spam"]],
               bins=30, label=["ham", "spam"], color=["tab:blue", "tab:red"])
    ax[1].set_title("Message length (characters)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_overview.png", dpi=150)
    plt.close()
    return {"total_messages": int(len(df)),
            "ham": int(counts.get("ham", 0)),
            "spam": int(counts.get("spam", 0)),
            "missing_values": n_missing,
            "duplicate_rows": n_dups}


def main():
    ensure_dataset()
    df = load_raw_data()
    summary = explore(df)

    print("\n=== 2. CLEANING ===")
    before = len(df)
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].reset_index(drop=True)
    print(f"Removed {before - len(df)} missing/duplicate rows -> {len(df)} remain")
    print("(Duplicates are removed BEFORE splitting so the same message can't "
          "appear in both train and test.)")
    df["label_num"] = (df["label"] == "spam").astype(int)
    df["clean_message"] = df["message"].apply(clean_text)
    df = df[df["clean_message"] != ""].reset_index(drop=True)

    print("\nExample (before -> after cleaning):")
    for _, row in df.sample(3, random_state=1).iterrows():
        print(f"  RAW  : {row['message'][:90]}")
        print(f"  CLEAN: {row['clean_message'][:90]}\n")

    print("=== 3. TRAIN / TEST SPLIT (80/20, stratified, seed 42) ===")
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=df["label_num"])
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"Train: {len(train_df)} (spam {train_df.label_num.mean() * 100:.1f}%)")
    print(f"Test : {len(test_df)} (spam {test_df.label_num.mean() * 100:.1f}%)")

    print("\n=== 4. TF-IDF (fitted on TRAIN only) ===")
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(train_df["message"])
    X_test = vectorizer.transform(test_df["message"])
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)} features")
    print(f"X_train shape  : {X_train.shape}   X_test shape: {X_test.shape}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)
    sparse.save_npz(PROCESSED_DIR / "X_train.npz", X_train)
    sparse.save_npz(PROCESSED_DIR / "X_test.npz", X_test)
    np.save(PROCESSED_DIR / "y_train.npy", train_df["label_num"].to_numpy())
    np.save(PROCESSED_DIR / "y_test.npy", test_df["label_num"].to_numpy())
    joblib.dump(vectorizer, PROCESSED_DIR / "tfidf_vectorizer.joblib")

    summary.update({
        "after_cleaning": int(len(df)),
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "tfidf_features": int(len(vectorizer.vocabulary_)),
        "test_size_fraction": TEST_SIZE,
        "random_state": RANDOM_STATE,
    })
    save_json(summary, OUTPUT_DIR / "dataset_summary.json")
    print(f"\nSaved all files to {PROCESSED_DIR}")
    print("Next: run  python baseline.py  then send the project folder to the team.")


if __name__ == "__main__":
    main()
