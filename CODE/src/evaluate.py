from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.contingency_tables import mcnemar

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

DATA_PATH = Path("DATA/raw/fake_reviews.csv")
SPLITS_DIR = Path("DATA/splits")

# Classical model predictions
CLASSICAL_PREDICTIONS_DIR = Path(
    "DATA/classical_model_artifacts/test"
)

CLASSICAL_FILES = {
    "standard": (
        CLASSICAL_PREDICTIONS_DIR
        / "standard_test_predictions.csv"
    ),
    "category": (
        CLASSICAL_PREDICTIONS_DIR
        / "category_test_predictions.csv"
    ),
}

# DistilBERT predictions
DISTILBERT_FILES = {
    "standard": Path(
        "EVALUATIONS/predictions/distilbert_standard.csv"
    ),
    "category": Path(
        "EVALUATIONS/predictions/distilbert_category.csv"
    ),
}

# Saved test split IDs
TEST_ID_FILES = {
    "standard": SPLITS_DIR / "standard_test_ids.csv",
    "category": SPLITS_DIR / "category_test_ids.csv",
}

# Output folders
RESULTS_DIR = Path("EVALUATIONS")
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"




# ============================================================
# Label definitions
# ============================================================

# OR = 0
# CG = 1 (positive class)

LABEL_MAP = {
    "OR": 0,
    "CG": 1,
}


# ============================================================
# Classical prediction format
# ============================================================

CLASSICAL_REQUIRED_COLUMNS = [
    "review_id",
    "true_label",
    "predicted_label_model1",
    "predicted_label_model2",
]

CLASSICAL_MODEL_COLUMNS = {
    "Logistic Regression": "predicted_label_model1",
    "Linear SVM": "predicted_label_model2",
}


# ============================================================
# DistilBERT prediction format
# ============================================================

DISTILBERT_REQUIRED_COLUMNS = [
    "review_id",
    "true_label",
    "pred_label",
    "score_CG",
]


# ============================================================
# Load original dataset
# ============================================================

def load_dataset():
    """
    Load the original dataset and recreate stable review IDs
    exactly as prepare_data.py does.
    """
    df = pd.read_csv(DATA_PATH)

    # IDs are assigned before duplicate removal.
    df.insert(
        0,
        "review_id",
        np.arange(len(df))
    )

    df["label_id"] = df["label"].map(
        LABEL_MAP
    )

    # Same duplicate-removal rule as prepare_data.py.
    df = df.drop_duplicates(
        subset=["text_"],
        keep="first"
    ).reset_index(drop=True)

    return df


# ============================================================
# Load classical predictions
# ============================================================

def load_classical_predictions(prediction_path):
    """Load and validate one classical prediction CSV."""

    predictions = pd.read_csv(
        prediction_path
    )

    missing_columns = [
        column
        for column in CLASSICAL_REQUIRED_COLUMNS
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{prediction_path.name} is missing columns: "
            f"{missing_columns}"
        )

    if predictions["review_id"].duplicated().any():
        raise ValueError(
            f"{prediction_path.name} contains duplicate "
            "review IDs."
        )

    label_columns = [
        "true_label",
        "predicted_label_model1",
        "predicted_label_model2",
    ]

    for column in label_columns:

        if not predictions[column].isin(
            LABEL_MAP.keys()
        ).all():

            raise ValueError(
                f"{prediction_path.name} contains "
                f"invalid labels in {column}. "
                "Labels must be OR or CG."
            )

    return predictions


# ============================================================
# Load DistilBERT predictions
# ============================================================

def load_distilbert_predictions(prediction_path):
    """Load and validate one DistilBERT prediction CSV."""

    predictions = pd.read_csv(
        prediction_path
    )

    missing_columns = [
        column
        for column in DISTILBERT_REQUIRED_COLUMNS
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{prediction_path.name} is missing columns: "
            f"{missing_columns}"
        )

    if predictions["review_id"].duplicated().any():
        raise ValueError(
            f"{prediction_path.name} contains duplicate "
            "review IDs."
        )

    if not predictions["true_label"].isin(
        [0, 1]
    ).all():

        raise ValueError(
            f"{prediction_path.name} contains invalid "
            "true labels."
        )

    if not predictions["pred_label"].isin(
        [0, 1]
    ).all():

        raise ValueError(
            f"{prediction_path.name} contains invalid "
            "predicted labels."
        )

    if not predictions["score_CG"].between(
        0,
        1
    ).all():

        raise ValueError(
            f"{prediction_path.name} contains invalid "
            "CG probability scores."
        )

    return predictions


# ============================================================
# Load expected test IDs
# ============================================================

def load_test_ids(test_id_path):
    """Load the expected review IDs for one test setting."""

    test_ids = pd.read_csv(
        test_id_path
    )

    if "review_id" not in test_ids.columns:
        raise ValueError(
            f"{test_id_path.name} does not contain "
            "review_id."
        )

    if test_ids["review_id"].duplicated().any():
        raise ValueError(
            f"{test_id_path.name} contains duplicate "
            "review IDs."
        )

    return test_ids


# ============================================================
# Check test IDs
# ============================================================

def check_test_ids(predictions, test_ids):
    """
    Check that prediction review IDs exactly match
    the saved test split.
    """

    predicted_ids = set(
        predictions["review_id"]
    )

    expected_ids = set(
        test_ids["review_id"]
    )

    missing_ids = (
        expected_ids - predicted_ids
    )

    extra_ids = (
        predicted_ids - expected_ids
    )

    if missing_ids:

        print(
            f"Missing {len(missing_ids)} test reviews. "
            f"Examples: "
            f"{sorted(missing_ids)[:10]}"
        )

    if extra_ids:

        print(
            f"Found {len(extra_ids)} unexpected reviews. "
            f"Examples: "
            f"{sorted(extra_ids)[:10]}"
        )

    if missing_ids or extra_ids:
        raise ValueError("Prediction IDs do not match the official test split")

    print(
        f"Test ID check passed: "
        f"{len(expected_ids)} reviews."
    )

    return True


# ============================================================
# Ground-truth checks
# ============================================================

def check_classical_true_labels(
    predictions,
    dataset
):
    """Check classical OR/CG labels."""

    check_df = predictions[
        [
            "review_id",
            "true_label",
        ]
    ].merge(
        dataset[
            [
                "review_id",
                "label",
            ]
        ],
        on="review_id",
        how="left"
    )

    if check_df["label"].isna().any():

        raise ValueError(
            "Some classical prediction IDs were not "
            "found in the original dataset."
        )

    mismatches = check_df[
        check_df["true_label"]
        != check_df["label"]
    ]

    if not mismatches.empty:

        raise ValueError(
            f"Found {len(mismatches)} incorrect "
            "classical true labels."
        )

    print(
        "Ground-truth label check passed."
    )


def check_distilbert_true_labels(
    predictions,
    dataset
):
    """Check DistilBERT numeric labels."""

    check_df = predictions[
        [
            "review_id",
            "true_label",
        ]
    ].merge(
        dataset[
            [
                "review_id",
                "label_id",
            ]
        ],
        on="review_id",
        how="left"
    )

    if check_df["label_id"].isna().any():

        raise ValueError(
            "Some DistilBERT prediction IDs were not "
            "found in the original dataset."
        )

    mismatches = check_df[
        check_df["true_label"]
        != check_df["label_id"]
    ]

    if not mismatches.empty:

        raise ValueError(
            f"Found {len(mismatches)} incorrect "
            "DistilBERT true labels."
        )

    print(
        "Ground-truth label check passed."
    )


# ============================================================
# Metrics
# ============================================================

def compute_metrics(
    y_true,
    y_pred
):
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
# Confusion matrix
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    model_name,
    setting
):
    """Create and save a confusion matrix."""

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "OR",
            "CG",
        ]
    )

    fig, ax = plt.subplots()

    display.plot(
        ax=ax,
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"{model_name} - "
        f"{setting.title()}"
    )

    safe_model_name = (
        model_name
        .lower()
        .replace(" ", "_")
    )

    output_path = (
        FIGURES_DIR
        / (
            f"{safe_model_name}_"
            f"{setting}_"
            "confusion_matrix.png"
        )
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200
    )

    plt.close(fig)

    print(
        f"Saved confusion matrix: "
        f"{output_path}"
    )


# ============================================================
# Classical error analysis
# ============================================================

def extract_classical_errors(
    results,
    model_name,
    prediction_column,
    setting
):
    """Extract classical FP and FN examples."""

    errors = results.copy()

    errors["model"] = model_name
    errors["setting"] = setting

    errors["error_type"] = ""

    fp_mask = (
        (errors["true_label"] == "OR")
        &
        (errors[prediction_column] == "CG")
    )

    fn_mask = (
        (errors["true_label"] == "CG")
        &
        (errors[prediction_column] == "OR")
    )

    errors.loc[
        fp_mask,
        "error_type"
    ] = "FP"

    errors.loc[
        fn_mask,
        "error_type"
    ] = "FN"

    errors = errors[
        errors["error_type"].isin(
            ["FP", "FN"]
        )
    ].copy()

    errors = errors[
        [
            "review_id",
            "model",
            "setting",
            "category",
            "true_label",
            prediction_column,
            "error_type",
            "text_",
        ]
    ]

    errors = errors.rename(
        columns={
            prediction_column:
                "predicted_label"
        }
    )

    return errors


# ============================================================
# DistilBERT error analysis
# ============================================================

def extract_distilbert_errors(
    results,
    setting
):
    """Extract DistilBERT FP and FN examples."""

    errors = results[
        results["true_label"]
        != results["pred_label"]
    ].copy()

    errors["model"] = "DistilBERT"
    errors["setting"] = setting

    errors["error_type"] = np.where(
        (
            (errors["true_label"] == 0)
            &
            (errors["pred_label"] == 1)
        ),
        "FP",
        "FN"
    )

    errors = errors[
        [
            "review_id",
            "model",
            "setting",
            "category",
            "true_label",
            "pred_label",
            "score_CG",
            "error_type",
            "text_",
        ]
    ]

    errors = errors.rename(
        columns={
            "pred_label":
                "predicted_label"
        }
    )

    return errors


# ============================================================
# Evaluate classical models
# ============================================================

def evaluate_classical(
    setting,
    dataset
):
    """Evaluate LR and SVM for one setting."""

    prediction_path = (
        CLASSICAL_FILES[setting]
    )

    test_id_path = (
        TEST_ID_FILES[setting]
    )

    print(
        f"\n{'=' * 60}"
    )

    print(
        f"CLASSICAL - "
        f"{setting.upper()} TEST"
    )

    print(
        f"{'=' * 60}"
    )

    if not prediction_path.exists():

        print(
            f"Skipping classical {setting}: "
            f"{prediction_path} not found."
        )

        raise ValueError(f"Cannot evaluate {setting}: missing or invalid predictions")

    predictions = (
        load_classical_predictions(
            prediction_path
        )
    )

    test_ids = load_test_ids(
        test_id_path
    )

    if not check_test_ids(
        predictions,
        test_ids
    ):

        print(
            "Evaluation stopped because "
            "test IDs do not match."
        )

        raise ValueError(f"Cannot evaluate {setting}: missing or invalid predictions")

    check_classical_true_labels(
        predictions,
        dataset
    )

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

    y_true = (
        results["true_label"]
        .map(LABEL_MAP)
    )

    metric_rows = []
    error_frames = []

    for (
        model_name,
        prediction_column
    ) in CLASSICAL_MODEL_COLUMNS.items():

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

        print_metrics(
            metrics
        )

        save_confusion_matrix(
            y_true,
            y_pred,
            model_name,
            setting
        )

        metric_rows.append({
            "model": model_name,
            "setting": setting,
            **metrics,
        })

        errors = (
            extract_classical_errors(
                results,
                model_name,
                prediction_column,
                setting
            )
        )

        error_frames.append(
            errors
        )

    return (
        metric_rows,
        error_frames
    )


# ============================================================
# Evaluate DistilBERT
# ============================================================

def evaluate_distilbert(
    setting,
    dataset
):
    """Evaluate DistilBERT for one setting."""

    prediction_path = (
        DISTILBERT_FILES[setting]
    )

    test_id_path = (
        TEST_ID_FILES[setting]
    )

    print(
        f"\n{'=' * 60}"
    )

    print(
        f"DISTILBERT - "
        f"{setting.upper()} TEST"
    )

    print(
        f"{'=' * 60}"
    )

    if not prediction_path.exists():

        print(
            f"Skipping DistilBERT {setting}: "
            f"{prediction_path} not found."
        )

        raise ValueError(f"Cannot evaluate {setting}: missing or invalid predictions")

    predictions = (
        load_distilbert_predictions(
            prediction_path
        )
    )

    test_ids = load_test_ids(
        test_id_path
    )

    if not check_test_ids(
        predictions,
        test_ids
    ):

        print(
            "Evaluation stopped because "
            "test IDs do not match."
        )

        raise ValueError(f"Cannot evaluate {setting}: missing or invalid predictions")

    check_distilbert_true_labels(
        predictions,
        dataset
    )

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

    y_true = results["true_label"]
    y_pred = results["pred_label"]

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    print(
        "\n--- DistilBERT ---"
    )

    print_metrics(
        metrics
    )

    save_confusion_matrix(
        y_true,
        y_pred,
        "DistilBERT",
        setting
    )

    metric_row = {
        "model": "DistilBERT",
        "setting": setting,
        **metrics,
    }

    errors = (
        extract_distilbert_errors(
            results,
            setting
        )
    )

    return (
        [metric_row],
        [errors]
    )


# ============================================================
# Print metrics
# ============================================================

def print_metrics(metrics):
    """Print metrics consistently."""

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


# ============================================================
# Classical per-category metrics
# ============================================================

def compute_classical_category_metrics(
    predictions,
    dataset
):
    """Compute LR/SVM metrics per unseen category."""

    results = predictions.merge(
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

    for (
        category_name,
        category_df
    ) in results.groupby("category"):

        y_true = (
            category_df["true_label"]
            .map(LABEL_MAP)
        )

        for (
            model_name,
            prediction_column
        ) in CLASSICAL_MODEL_COLUMNS.items():

            y_pred = (
                category_df[
                    prediction_column
                ]
                .map(LABEL_MAP)
            )

            metrics = compute_metrics(
                y_true,
                y_pred
            )

            rows.append({
                "model": model_name,
                "category": category_name,
                "n_reviews": len(
                    category_df
                ),
                **metrics,
            })

    return rows


# ============================================================
# DistilBERT per-category metrics
# ============================================================

def compute_distilbert_category_metrics(
    predictions,
    dataset
):
    """Compute DistilBERT metrics per unseen category."""

    results = predictions.merge(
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

    for (
        category_name,
        category_df
    ) in results.groupby("category"):

        metrics = compute_metrics(
            category_df["true_label"],
            category_df["pred_label"]
        )

        rows.append({
            "model": "DistilBERT",
            "category": category_name,
            "n_reviews": len(
                category_df
            ),
            **metrics,
        })

    return rows

# ============================================================
# McNemar's Test for Statistical Significance
# ============================================================

def compute_mcnemars_test(dataset):
    """
    Compute McNemar's test comparing DistilBERT against 
    Logistic Regression and Linear SVM for each setting.
    """
    validate_inputs(dataset)
    mcnemar_rows = []

    for setting in ["standard", "category"]:
        test_ids = load_test_ids(TEST_ID_FILES[setting])
        classical = load_classical_predictions(CLASSICAL_FILES[setting])
        bert = load_distilbert_predictions(DISTILBERT_FILES[setting])

        merged = (
            test_ids[["review_id"]]
            .merge(classical, on="review_id", how="inner")
            .merge(bert, on="review_id", how="inner", suffixes=("_classical", "_bert"))
        )

        y_true = merged["true_label_classical"].map(LABEL_MAP).to_numpy()
        
        y_bert = merged["pred_label"].to_numpy()

        for model_name, col_name in CLASSICAL_MODEL_COLUMNS.items():
            y_classical = merged[col_name].map(LABEL_MAP).to_numpy()
            # Construct 2x2 contingency table:
            # [ [ Both Correct, Classical Correct / BERT Wrong ],
            #   [ Classical Wrong / BERT Correct, Both Incorrect ] ]
            both_correct = np.sum((y_classical == y_true) & (y_bert == y_true))
            classical_right_bert_wrong = np.sum((y_classical == y_true) & (y_bert != y_true))
            classical_wrong_bert_right = np.sum((y_classical != y_true) & (y_bert == y_true))
            both_incorrect = np.sum((y_classical != y_true) & (y_bert != y_true))

            table = [
                [int(both_correct), int(classical_right_bert_wrong)],
                [int(classical_wrong_bert_right), int(both_incorrect)]
            ]

            # Identical correctness outcomes provide no evidence of a difference.
            if classical_right_bert_wrong + classical_wrong_bert_right == 0:
                statistic, p_value = 0.0, 1.0
            else:
                result = mcnemar(table, exact=False, correction=True)
                statistic, p_value = float(result.statistic), float(result.pvalue)

            mcnemar_rows.append({
                "setting": setting,
                "model_comparison": f"DistilBERT vs {model_name}",
                "statistic": statistic,
                "p_value": p_value,
                "statistically_significant_0.05": bool(p_value < 0.05)
            })

    return mcnemar_rows


# ============================================================
# Main
# ============================================================

def validate_inputs(dataset):
    """Validate every run before any evaluation outputs are written."""
    for setting in TEST_ID_FILES:
        ids = load_test_ids(TEST_ID_FILES[setting])
        classical = load_classical_predictions(CLASSICAL_FILES[setting])
        bert = load_distilbert_predictions(DISTILBERT_FILES[setting])
        for predictions in (classical, bert):
            check_test_ids(predictions, ids)
        check_classical_true_labels(classical, dataset)
        check_distilbert_true_labels(bert, dataset)


if __name__ == "__main__":

    dataset = load_dataset()
    validate_inputs(dataset)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    all_metric_rows = []
    all_error_frames = []

    # ========================================================
    # Classical - Standard
    # ========================================================

    (
        classical_standard_metrics,
        classical_standard_errors
    ) = evaluate_classical(
        "standard",
        dataset
    )

    all_metric_rows.extend(
        classical_standard_metrics
    )

    all_error_frames.extend(
        classical_standard_errors
    )

    # ========================================================
    # Classical - Category
    # ========================================================

    (
        classical_category_metrics,
        classical_category_errors
    ) = evaluate_classical(
        "category",
        dataset
    )

    all_metric_rows.extend(
        classical_category_metrics
    )

    all_error_frames.extend(
        classical_category_errors
    )

    # ========================================================
    # DistilBERT - Standard
    # ========================================================

    (
        distilbert_standard_metrics,
        distilbert_standard_errors
    ) = evaluate_distilbert(
        "standard",
        dataset
    )

    all_metric_rows.extend(
        distilbert_standard_metrics
    )

    all_error_frames.extend(
        distilbert_standard_errors
    )

    # ========================================================
    # DistilBERT - Category
    # ========================================================

    (
        distilbert_category_metrics,
        distilbert_category_errors
    ) = evaluate_distilbert(
        "category",
        dataset
    )

    all_metric_rows.extend(
        distilbert_category_metrics
    )

    all_error_frames.extend(
        distilbert_category_errors
    )

    # ========================================================
    # Save overall metrics - all 6 runs
    # ========================================================

    if all_metric_rows:

        overall_metrics_df = (
            pd.DataFrame(
                all_metric_rows
            )
        )

        overall_metrics_path = (
            METRICS_DIR
            / "overall_metrics.csv"
        )

        overall_metrics_df.to_csv(
            overall_metrics_path,
            index=False
        )

        print(
            f"\nSaved overall metrics: "
            f"{overall_metrics_path}"
        )

    # ========================================================
    # McNemar's Test Significance Evaluation
    # ========================================================

    mcnemar_rows = compute_mcnemars_test(dataset)

    if mcnemar_rows:

        mcnemar_df = (
            pd.DataFrame(
                mcnemar_rows
            )
        )

        mcnemar_path = (
            METRICS_DIR 
            / "mcnemars_test_results.csv"
        )

        mcnemar_df.to_csv(
            mcnemar_path, 
            index=False
        )
        
        print(f"Saved McNemar's test results: {mcnemar_path}")

    # ========================================================
    # Per-category metrics
    # ========================================================

    category_metric_rows = []

    # Classical
    classical_category_path = (
        CLASSICAL_FILES["category"]
    )

    if classical_category_path.exists():

        predictions = (
            load_classical_predictions(
                classical_category_path
            )
        )

        test_ids = load_test_ids(
            TEST_ID_FILES["category"]
        )

        if check_test_ids(
            predictions,
            test_ids
        ):

            category_metric_rows.extend(
                compute_classical_category_metrics(
                    predictions,
                    dataset
                )
            )

    # DistilBERT
    distilbert_category_path = (
        DISTILBERT_FILES["category"]
    )

    if distilbert_category_path.exists():

        predictions = (
            load_distilbert_predictions(
                distilbert_category_path
            )
        )

        test_ids = load_test_ids(
            TEST_ID_FILES["category"]
        )

        if check_test_ids(
            predictions,
            test_ids
        ):

            category_metric_rows.extend(
                compute_distilbert_category_metrics(
                    predictions,
                    dataset
                )
            )

    if category_metric_rows:

        category_metrics_df = (
            pd.DataFrame(
                category_metric_rows
            )
        )

        category_metrics_path = (
            METRICS_DIR
            / "category_metrics.csv"
        )

        category_metrics_df.to_csv(
            category_metrics_path,
            index=False
        )

        print(
            f"Saved category metrics: "
            f"{category_metrics_path}"
        )

    # ========================================================
    # Save combined error analysis
    # ========================================================

    if all_error_frames:

        errors_df = pd.concat(
            all_error_frames,
            ignore_index=True
        )

        errors_path = (
            METRICS_DIR
            / "error_analysis.csv"
        )

        errors_df = errors_df.drop(columns=["text_"], errors="ignore")
        for column in ("true_label", "predicted_label"):
            errors_df[column] = errors_df[column].replace(LABEL_MAP).astype(int)
        errors_df.to_csv(
            errors_path,
            index=False
        )

        print(
            f"Saved error analysis: "
            f"{errors_path}"
        )

    print(
        "\n==================================="
    )

    print(
        "Full evaluation completed."
    )

    print(
        "==================================="
    )
