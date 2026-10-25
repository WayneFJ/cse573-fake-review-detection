from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
DATA_PATH = Path("data/raw/fake_reviews.csv")
SPLITS_DIR = Path("data/splits")
PREDICTIONS_DIR = Path("results/predictions")

# Common prediction format
REQUIRED_COLUMNS = ["review_id", "predicted_label"]

# OR = 0, CG = 1
LABEL_MAP = {"OR": 0, "CG": 1}


def load_dataset():
    """Load the original dataset and recreate the stable review IDs."""
    df = pd.read_csv(DATA_PATH)

    # This must match prepare_data.py
    df.insert(0, "review_id", np.arange(len(df)))
    df["label_id"] = df["label"].map(LABEL_MAP)

    # Remove duplicates in the same way as prepare_data.py
    df = df.drop_duplicates(
        subset=["text_"],
        keep="first"
    ).reset_index(drop=True)

    return df


def load_predictions(prediction_path):
    """Load one prediction file and check its format."""
    predictions = pd.read_csv(prediction_path)

    # Check required columns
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

    predictions = predictions[REQUIRED_COLUMNS].copy()

    # Check duplicate review IDs
    if predictions["review_id"].duplicated().any():
        raise ValueError(
            f"{prediction_path.name} contains duplicate review IDs."
        )

    # Predictions must be OR = 0 or CG = 1
    if not predictions["predicted_label"].isin([0, 1]).all():
        raise ValueError(
            f"{prediction_path.name} contains invalid predicted labels. "
            "Labels must be 0 (OR) or 1 (CG)."
        )

    return predictions


def load_test_ids(setting):
    """Load the expected test IDs for one evaluation setting."""
    if setting == "standard":
        split_path = SPLITS_DIR / "standard_test_ids.csv"

    elif setting == "category":
        split_path = SPLITS_DIR / "category_test_ids.csv"

    else:
        raise ValueError(
            "Setting must be 'standard' or 'category'."
        )

    test_ids = pd.read_csv(split_path)

    if "review_id" not in test_ids.columns:
        raise ValueError(
            f"{split_path.name} does not contain review_id."
        )

    return test_ids


def check_test_ids(predictions, test_ids):
    """Check that predictions contain exactly the expected test reviews."""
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


def evaluate_file(filename, setting):
    """Load and validate one model prediction file."""
    prediction_path = PREDICTIONS_DIR / filename

    print(f"\nChecking {filename}")

    predictions = load_predictions(prediction_path)
    test_ids = load_test_ids(setting)

    if not check_test_ids(predictions, test_ids):
        print("Evaluation stopped because test IDs do not match.")
        return

    # Attach the ground-truth information from the original dataset.
    dataset = load_dataset()

    results = predictions.merge(
        dataset[
            ["review_id", "label_id", "category", "text_"]
        ],
        on="review_id",
        how="left"
    )

    if results["label_id"].isna().any():
        raise ValueError(
            "Some prediction review IDs were not found in the dataset."
        )

    print("Prediction file is ready for evaluation.")

    return results


if __name__ == "__main__":

    runs = [
        ("logreg_standard.csv", "standard"),
        ("logreg_category.csv", "category"),
        ("svm_standard.csv", "standard"),
        ("svm_category.csv", "category"),
        ("distilbert_standard.csv", "standard"),
        ("distilbert_category.csv", "category"),
    ]

    for filename, setting in runs:

        prediction_path = PREDICTIONS_DIR / filename

        # Models may not be finished yet.
        if not prediction_path.exists():
            print(f"\nSkipping {filename}: file not found.")
            continue

        evaluate_file(filename, setting)