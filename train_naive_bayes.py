
"""
Multinomial Naive Bayes
Owner: Pawandeep Kaur Chauhan

Trains and evaluates Naive Bayes using the shared TF-IDF data.
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import GridSearchCV

from preprocessing import (
    BASE_DIR,
    OUTPUT_DIR,
    load_prepared,
    load_split_dataframes,
    save_json
)

MODELS_DIR = BASE_DIR / "models"


def main():

    # Load the prepared training and testing data
    X_train, X_test, y_train, y_test, vectorizer = load_prepared()

    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)

    # Find the best alpha using training data only
    grid = GridSearchCV(
        MultinomialNB(),
        param_grid={"alpha": [0.01, 0.1, 0.5, 1.0, 2.0]},
        scoring="f1",
        cv=5,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    print("Best alpha:", grid.best_params_["alpha"])

    # Generate predictions
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0)
    }

    print("\nNAIVE BAYES - TEST SET RESULTS")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(cm)

    print(f"True Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives: {tp}")

    print(classification_report(
        y_test, y_pred,
        labels=[0, 1],
        target_names=["ham", "spam"],
        zero_division=0
    ))

    # Create output directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save confusion matrix image
    ConfusionMatrixDisplay(
        cm, display_labels=["ham", "spam"]
    ).plot(cmap="Blues")

    plt.title("Multinomial Naive Bayes")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "nb_confusion_matrix.png",
        dpi=150
    )
    plt.close()

    # Identify classification errors
    _, test_df = load_split_dataframes()
    test_df["predicted"] = y_pred

    false_positives = test_df[
        (test_df.label_num == 0) &
        (test_df.predicted == 1)
    ]

    false_negatives = test_df[
        (test_df.label_num == 1) &
        (test_df.predicted == 0)
    ]

    false_positives[["message"]].to_csv(
        OUTPUT_DIR / "nb_false_positives.csv",
        index=False
    )

    false_negatives[["message"]].to_csv(
        OUTPUT_DIR / "nb_false_negatives.csv",
        index=False
    )

    # Save the trained model
    joblib.dump(
        model,
        MODELS_DIR / "naive_bayes.joblib"
    )

    # Save evaluation results
    save_json({
        "best_alpha": grid.best_params_["alpha"],
        "metrics": {
            k: round(float(v), 4)
            for k, v in metrics.items()
        },
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        }
    }, OUTPUT_DIR / "nb_results.json")

    print("\nNaive Bayes model and results saved successfully.")


if __name__ == "__main__":
    main()
