"""
train_logistic_regression.py  --  

Run:  python train_logistic_regression.py   (after prepare_data.py)

Trains Logistic Regression on the shared TF-IDF features, evaluates it on the
shared test set, and saves the model, metrics, confusion matrix and errors.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV

from preprocessing import (BASE_DIR, OUTPUT_DIR, RANDOM_STATE, load_prepared,
                           load_split_dataframes, save_json)

MODELS_DIR = BASE_DIR / "models"


def main():
    X_train, X_test, y_train, y_test, vectorizer = load_prepared()
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")

    # Choose the regularisation strength C with 5-fold CV on TRAIN data only.
    grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        param_grid={"C": [0.1, 1, 10, 100]},
        scoring="f1", cv=5, n_jobs=-1)
    grid.fit(X_train, y_train)
    model = grid.best_estimator_
    print(f"Best C from cross-validation: {grid.best_params_['C']}")

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("\nLOGISTIC REGRESSION - TEST SET RESULTS")
    for k, v in metrics.items():
        print(f"  {k:<10}: {v:.4f}")
    print(f"  Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}\n")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(cmap="Blues")
    plt.title("Logistic Regression")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lr_confusion_matrix.png", dpi=150)
    plt.close()

    # Error analysis for the report
    _, test_df = load_split_dataframes()
    test_df["predicted"] = y_pred
    fps = test_df[(test_df.label_num == 0) & (test_df.predicted == 1)]
    fns = test_df[(test_df.label_num == 1) & (test_df.predicted == 0)]
    fps[["message"]].to_csv(OUTPUT_DIR / "lr_false_positives.csv", index=False)
    fns[["message"]].to_csv(OUTPUT_DIR / "lr_false_negatives.csv", index=False)
    print(f"{len(fps)} false positives, {len(fns)} false negatives saved to outputs/")

    joblib.dump(model, MODELS_DIR / "logistic_regression.joblib")
    save_json({"best_C": grid.best_params_["C"],
               "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
               "confusion_matrix": {"TN": int(tn), "FP": int(fp),
                                    "FN": int(fn), "TP": int(tp)}},
              OUTPUT_DIR / "lr_results.json")
    print("Saved models/logistic_regression.joblib")


if __name__ == "__main__":
    main()