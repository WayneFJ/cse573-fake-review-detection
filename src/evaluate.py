from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# ============================================================
# Project paths
# ============================================================

DATA_PATH = Path("data/raw/fake reviews dataset.csv")
SPLITS_DIR = Path("data/splits")

# Temporary test predictions generated on our evaluation branch
PREDICTIONS_DIR = Path("data/classical_model_artifacts/test")

RESULTS_DIR = Path("results")
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Prediction files
# ============================================================

PREDICTION_FILES = {
    "standard": PREDICTIONS_DIR / "standard_test_predictions.csv",
    "category": PREDICTIONS_DIR / "category_test_predictions.csv",
}

TEST_ID_FILES = {
    "standard": SPLITS_DIR / "standard_test_ids.csv",
    "category": SPLITS_DIR / "category_test_ids.csv",
}


# ============================================================
# Common classical-model prediction format
# ============================================================

REQUIRED_COLUMNS = [
    "review_id",
    "true_label",
    "predicted_label_model1",
    "predicted_label_model2",
]

# Model 1 = Logistic Regression
# Model 2 = Linear SVM
MODEL_COLUMNS = {
    "Logistic Regression": "predicted_label_model1",
    "Linear SVM": "predicted_label_model2",
}

# OR = 0, CG = 1
LABEL_MAP = {
    "OR": 0,
    "CG": 1,
}


# ============================================================
# Load original dataset
# ============================================================

def load_dataset():
    """
    Load the original dataset and recreate the stable review IDs
    exactly as prepare_data.py does.
    """
    df = pd.read_csv(DATA_PATH)

    # Stable IDs are assigned before duplicate removal.
    df.insert(
        0,
        "review_id",
        np.arange(len(df))
    )

    df["label_id"] = df["label"].map(LABEL_MAP)

    # Same duplicate-removal rule as prepare_data.py.
    df = df.drop_duplicates(
        subset=["text_"],
        keep="first"
    ).reset_index(drop=True)

    return df


# ============================================================
# Load prediction CSV
# ============================================================

def load_predictions(prediction_path):
    """
    Load one prediction CSV and verify its required columns,
    review IDs, and labels.
    """
    predictions = pd.read_csv(prediction_path)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{prediction_path.name} is missing columns: "
            f"{missing_columns}"
        )

    # Each review should appear only once.
    if predictions["review_id"].duplicated().any():
        duplicate_ids = predictions.loc[
            predictions["review_id"].duplicated(),
            "review_id"
        ].tolist()

        raise ValueError(
            f"{prediction_path.name} contains duplicate review IDs. "
            f"Examples: {duplicate_ids[:10]}"
        )

    # All labels must be OR or CG.
    label_columns = [
        "true_label",
        "predicted_label_model1",
        "predicted_label_model2",
    ]

    for column in label_columns:
        if not predictions[column].isin(LABEL_MAP.keys()).all():
            raise ValueError(
                f"{prediction_path.name} contains invalid labels "
                f"in {column}. Labels must be OR or CG."
            )

    return predictions


# ============================================================
# Load expected test IDs
# ============================================================

def load_test_ids(test_id_path):
    """Load expected review IDs for one test setting."""
    test_ids = pd.read_csv(test_id_path)

    if "review_id" not in test_ids.columns:
        raise ValueError(
            f"{test_id_path.name} does not contain review_id."
        )

    if test_ids["review_id"].duplicated().any():
        raise ValueError(
            f"{test_id_path.name} contains duplicate review IDs."
        )

    return test_ids


# ============================================================
# Check prediction IDs
# ============================================================

def check_test_ids(predictions, test_ids):
    """
    Check that prediction review IDs exactly match the saved
    test split IDs.
    """
    predicted_ids = set(predictions["review_id"])
    expected_ids = set(test_ids["review_id"])

    missing_ids = expected_ids - predicted_ids
    extra_ids = predicted_ids - expected_ids

    if missing_ids:
        print(
            f"Missing {len(missing_ids)} test reviews. "
            f"Examples: {sorted(missing_ids)[:10]}"
        )

    if extra_ids:
        print(
            f"Found {len(extra_ids)} unexpected reviews. "
            f"Examples: {sorted(extra_ids)[:10]}"
        )

    if missing_ids or extra_ids:
        return False

    print(
        f"Test ID check passed: "
        f"{len(expected_ids)} reviews."
    )

    return True


# ============================================================
# Verify true labels
# ============================================================

def check_true_labels(predictions, dataset):
    """
    Confirm that true_label in the prediction file agrees with
    the original dataset.
    """
    check_df = predictions[
        ["review_id", "true_label"]
    ].merge(
        dataset[["review_id", "label"]],
        on="review_id",
        how="left"
    )

    if check_df["label"].isna().any():
        raise ValueError(
            "Some prediction review IDs were not found "
            "in the original dataset."
        )

    mismatches = check_df[
        check_df["true_label"] != check_df["label"]
    ]

    if not mismatches.empty:
        raise ValueError(
            f"Found {len(mismatches)} incorrect true labels "
            "in the prediction file."
        )

    print("Ground-truth label check passed.")


# ============================================================
# Compute metrics
# ============================================================

def compute_metrics(y_true, y_pred):
    """
    Compute binary classification metrics.
    CG = 1 is the positive class.
    """
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": accuracy,
        "cg_precision": precision,
        "cg_recall": recall,
        "cg_f1": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# Save confusion matrix
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    model_name,
    setting
):
    """Create and save a confusion matrix figure."""
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["OR", "CG"]
    )

    fig, ax = plt.subplots()

    display.plot(
        ax=ax,
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"{model_name} - {setting.title()}"
    )

    safe_model_name = (
        model_name
        .lower()
        .replace(" ", "_")
    )

    output_path = (
        FIGURES_DIR
        / f"{safe_model_name}_{setting}_confusion_matrix.png"
    )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=200
    )

    plt.close(fig)

    print(
        f"Saved confusion matrix: {output_path}"
    )


# ============================================================
# Extract FP / FN errors
# ============================================================

def extract_errors(
    results,
    model_name,
    prediction_column,
    setting
):
    """
    Extract false positives and false negatives.

    FP:
        true OR, predicted CG

    FN:
        true CG, predicted OR
    """
    errors = results.copy()

    errors["model"] = model_name
    errors["setting"] = setting

    errors["error_type"] = ""

    false_positive_mask = (
        (errors["true_label"] == "OR")
        & (errors[prediction_column] == "CG")
    )

    false_negative_mask = (
        (errors["true_label"] == "CG")
        & (errors[prediction_column] == "OR")
    )

    errors.loc[
        false_positive_mask,
        "error_type"
    ] = "FP"

    errors.loc[
        false_negative_mask,
        "error_type"
    ] = "FN"

    errors = errors[
        errors["error_type"].isin(["FP", "FN"])
    ].copy()

    keep_columns = [
        "review_id",
        "model",
        "setting",
        "category",
        "true_label",
        prediction_column,
        "error_type",
        "text_",
    ]

    errors = errors[keep_columns]

    errors = errors.rename(
        columns={
            prediction_column: "predicted_label"
        }
    )

    return errors


# ============================================================
# Evaluate one setting
# ============================================================

def evaluate_setting(
    setting,
    dataset
):
    """
    Evaluate Logistic Regression and Linear SVM for one setting.
    """
    prediction_path = PREDICTION_FILES[setting]
    test_id_path = TEST_ID_FILES[setting]

    print(
        f"\n{'=' * 60}"
    )
    print(
        f"{setting.upper()} TEST"
    )
    print(
        f"{'=' * 60}"
    )

    if not prediction_path.exists():
        print(
            f"Prediction file not found: "
            f"{prediction_path}"
        )
        return [], []

    predictions = load_predictions(
        prediction_path
    )

    test_ids = load_test_ids(
        test_id_path
    )

    # Stop evaluation if predictions do not correspond
    # to the correct test set.
    if not check_test_ids(
        predictions,
        test_ids
    ):
        print(
            "Evaluation stopped because "
            "test IDs do not match."
        )

        return [], []

    check_true_labels(
        predictions,
        dataset
    )

    # Attach category and text for later category metrics
    # and error analysis.
    results = predictions.merge(
        dataset[
            [
                "review_id",
                "category",
                "text_",
            ]
        ],
        on="review_id",
        how="left"
    )

    if results["category"].isna().any():
        raise ValueError(
            "Some reviews could not be matched "
            "to the original dataset."
        )

    metric_rows = []
    error_frames = []

    # Convert true labels once.
    y_true = (
        results["true_label"]
        .map(LABEL_MAP)
    )

    for model_name, prediction_column in MODEL_COLUMNS.items():

        print(
            f"\n--- {model_name} ---"
        )

        y_pred = (
            results[prediction_column]
            .map(LABEL_MAP)
        )

        metrics = compute_metrics(
            y_true,
            y_pred
        )

        print(
            f"Accuracy:     "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"CG Precision: "
            f"{metrics['cg_precision']:.4f}"
        )

        print(
            f"CG Recall:    "
            f"{metrics['cg_recall']:.4f}"
        )

        print(
            f"CG F1:        "
            f"{metrics['cg_f1']:.4f}"
        )

        print(
            "Confusion Matrix "
            f"(TN={metrics['tn']}, "
            f"FP={metrics['fp']}, "
            f"FN={metrics['fn']}, "
            f"TP={metrics['tp']})"
        )

        metric_rows.append({
            "model": model_name,
            "setting": setting,
            **metrics,
        })

        save_confusion_matrix(
            y_true,
            y_pred,
            model_name,
            setting
        )

        errors = extract_errors(
            results,
            model_name,
            prediction_column,
            setting
        )

        error_frames.append(
            errors
        )

    return metric_rows, error_frames


# ============================================================
# Per-category metrics
# ============================================================

def compute_category_metrics(
    category_predictions,
    dataset
):
    """
    Compute separate metrics for each unseen test category.
    """
    results = category_predictions.merge(
        dataset[
            [
                "review_id",
                "category",
            ]
        ],
        on="review_id",
        how="left"
    )

    rows = []

    for category_name, category_df in results.groupby(
        "category"
    ):

        y_true = (
            category_df["true_label"]
            .map(LABEL_MAP)
        )

        for model_name, prediction_column in MODEL_COLUMNS.items():

            y_pred = (
                category_df[prediction_column]
                .map(LABEL_MAP)
            )

            metrics = compute_metrics(
                y_true,
                y_pred
            )

            rows.append({
                "model": model_name,
                "category": category_name,
                "n_reviews": len(category_df),
                **metrics,
            })

    return rows


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    dataset = load_dataset()

    all_metric_rows = []
    all_error_frames = []

    # --------------------------------------------------------
    # Standard evaluation
    # --------------------------------------------------------

    standard_metrics, standard_errors = evaluate_setting(
        "standard",
        dataset
    )

    all_metric_rows.extend(
        standard_metrics
    )

    all_error_frames.extend(
        standard_errors
    )

    # --------------------------------------------------------
    # Category-held-out evaluation
    # --------------------------------------------------------

    category_metrics, category_errors = evaluate_setting(
        "category",
        dataset
    )

    all_metric_rows.extend(
        category_metrics
    )

    all_error_frames.extend(
        category_errors
    )

    # --------------------------------------------------------
    # Save overall metrics
    # --------------------------------------------------------

    if all_metric_rows:

        overall_metrics_df = pd.DataFrame(
            all_metric_rows
        )

        overall_metrics_path = (
            METRICS_DIR
            / "classical_overall_metrics.csv"
        )

        overall_metrics_df.to_csv(
            overall_metrics_path,
            index=False
        )

        print(
            f"\nSaved overall metrics: "
            f"{overall_metrics_path}"
        )

    # --------------------------------------------------------
    # Per-category metrics
    # --------------------------------------------------------

    category_prediction_path = (
        PREDICTION_FILES["category"]
    )

    if category_prediction_path.exists():

        category_predictions = load_predictions(
            category_prediction_path
        )

        category_test_ids = load_test_ids(
            TEST_ID_FILES["category"]
        )

        if check_test_ids(
            category_predictions,
            category_test_ids
        ):

            category_metric_rows = (
                compute_category_metrics(
                    category_predictions,
                    dataset
                )
            )

            category_metrics_df = pd.DataFrame(
                category_metric_rows
            )

            category_metrics_path = (
                METRICS_DIR
                / "classical_category_metrics.csv"
            )

            category_metrics_df.to_csv(
                category_metrics_path,
                index=False
            )

            print(
                f"Saved category metrics: "
                f"{category_metrics_path}"
            )

    # --------------------------------------------------------
    # Save error analysis data
    # --------------------------------------------------------

    if all_error_frames:

        errors_df = pd.concat(
            all_error_frames,
            ignore_index=True
        )

        errors_path = (
            METRICS_DIR
            / "classical_errors.csv"
        )

        errors_df.to_csv(
            errors_path,
            index=False
        )

        print(
            f"Saved error analysis: "
            f"{errors_path}"
        )

    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    print(
        "\n==================================="
    )
    print(
        "Classical evaluation completed."
    )
    print(
        "==================================="
    )