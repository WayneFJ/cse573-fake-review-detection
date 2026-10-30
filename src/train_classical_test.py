from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score


# ============================================================
# Paths
# ============================================================

DATA_PATH = Path("cse573-fake-review-detection\\data\\raw\\fake reviews dataset.csv")
SPLITS_DIR = Path("cse573-fake-review-detection\\data\\splits")

# Keep test outputs separate from the original teammate files.
ARTIFACT_DIR = Path("cse573-fake-review-detection\\data\\classical_model_artifacts\\test")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. Load and prepare dataset
# ============================================================

df = pd.read_csv(DATA_PATH)

# Recreate stable review IDs exactly like prepare_data.py.
# IDs must be assigned BEFORE duplicate removal.
df.insert(
    0,
    "review_id",
    np.arange(len(df))
)

# OR = 0, CG = 1
df["label_id"] = df["label"].map({
    "OR": 0,
    "CG": 1,
})

# Remove duplicates exactly like prepare_data.py.
df = df.drop_duplicates(
    subset=["text_"],
    keep="first"
).reset_index(drop=True)


# ============================================================
# 2. Load saved split IDs
# ============================================================

standard_train_ids = pd.read_csv(
    SPLITS_DIR / "standard_train_ids.csv"
)

standard_val_ids = pd.read_csv(
    SPLITS_DIR / "standard_val_ids.csv"
)

standard_test_ids = pd.read_csv(
    SPLITS_DIR / "standard_test_ids.csv"
)

category_train_ids = pd.read_csv(
    SPLITS_DIR / "category_train_ids.csv"
)

category_val_ids = pd.read_csv(
    SPLITS_DIR / "category_val_ids.csv"
)

category_test_ids = pd.read_csv(
    SPLITS_DIR / "category_test_ids.csv"
)


# ============================================================
# 3. Create partitions using stable review IDs
# ============================================================

def get_partition(data, id_df):
    return data[
        data["review_id"].isin(id_df["review_id"])
    ].copy()


standard_train = get_partition(
    df,
    standard_train_ids
)

standard_val = get_partition(
    df,
    standard_val_ids
)

standard_test = get_partition(
    df,
    standard_test_ids
)

category_train = get_partition(
    df,
    category_train_ids
)

category_val = get_partition(
    df,
    category_val_ids
)

category_test = get_partition(
    df,
    category_test_ids
)


# ============================================================
# 4. Verify partitions
# ============================================================

def verify_partition(name, partition, id_df):
    expected_ids = set(id_df["review_id"])
    actual_ids = set(partition["review_id"])

    missing_ids = expected_ids - actual_ids
    extra_ids = actual_ids - expected_ids

    if missing_ids or extra_ids:
        raise ValueError(
            f"{name} ID mismatch: "
            f"{len(missing_ids)} missing, "
            f"{len(extra_ids)} extra."
        )

    print(
        f"{name}: {len(actual_ids)} review IDs verified."
    )


verify_partition(
    "Standard train",
    standard_train,
    standard_train_ids
)

verify_partition(
    "Standard validation",
    standard_val,
    standard_val_ids
)

verify_partition(
    "Standard test",
    standard_test,
    standard_test_ids
)

verify_partition(
    "Category train",
    category_train,
    category_train_ids
)

verify_partition(
    "Category validation",
    category_val,
    category_val_ids
)

verify_partition(
    "Category test",
    category_test,
    category_test_ids
)


# ============================================================
# 5. Hyperparameter search space
# ============================================================

NGRAM_OPTIONS = [
    (1, 1),
    (1, 2),
]

MIN_DF_OPTIONS = [
    3,
    5,
]

C_OPTIONS = [
    0.1,
    1.0,
    10.0,
]


# ============================================================
# 6. Build one model
# ============================================================

def build_model(
    model_name,
    ngram_range,
    min_df,
    c_value,
):
    tfidf = TfidfVectorizer(
        lowercase=True,
        ngram_range=ngram_range,
        max_features=25000,
        min_df=min_df,
        stop_words="english",
        sublinear_tf=True,
    )

    if model_name == "Logistic Regression":

        classifier = LogisticRegression(
            C=c_value,
            max_iter=1000,
            random_state=42,
        )

        return Pipeline([
            ("tfidf", tfidf),
            ("clf", classifier),
        ])

    if model_name == "Linear SVM":

        classifier = LinearSVC(
            C=c_value,
            max_iter=1000,
            random_state=42,
        )

        return Pipeline([
            ("tfidf", tfidf),
            ("svm", classifier),
        ])

    raise ValueError(
        f"Unknown model: {model_name}"
    )


# ============================================================
# 7. Validation-based hyperparameter search
# ============================================================

def tune_model(
    model_name,
    setting_name,
    train_df,
    val_df,
):
    """
    Train each parameter combination on the training set
    and select the combination with the highest CG F1
    on the validation set.
    """

    X_train = train_df["text_"]
    y_train = train_df["label"]

    X_val = val_df["text_"]
    y_val = val_df["label"]

    search_results = []

    best_f1 = -1.0
    best_params = None

    print(
        f"\nTuning {model_name} "
        f"on {setting_name} validation set..."
    )

    for ngram_range in NGRAM_OPTIONS:

        for min_df in MIN_DF_OPTIONS:

            for c_value in C_OPTIONS:

                model = build_model(
                    model_name,
                    ngram_range,
                    min_df,
                    c_value,
                )

                start = time.time()

                model.fit(
                    X_train,
                    y_train
                )

                train_time = time.time() - start

                val_predictions = model.predict(
                    X_val
                )

                # CG is the positive class.
                val_f1 = f1_score(
                    y_val,
                    val_predictions,
                    pos_label="CG",
                    zero_division=0,
                )

                row = {
                    "setting": setting_name,
                    "model": model_name,
                    "ngram_min": ngram_range[0],
                    "ngram_max": ngram_range[1],
                    "min_df": min_df,
                    "C": c_value,
                    "validation_cg_f1": val_f1,
                    "train_time": train_time,
                }

                search_results.append(row)

                print(
                    f"ngram={ngram_range}, "
                    f"min_df={min_df}, "
                    f"C={c_value} "
                    f"-> Val CG F1={val_f1:.4f}"
                )

                if val_f1 > best_f1:

                    best_f1 = val_f1

                    best_params = {
                        "ngram_range": ngram_range,
                        "min_df": min_df,
                        "C": c_value,
                    }

    print(
        f"\nBest {model_name} / {setting_name}: "
        f"{best_params}, "
        f"Val CG F1={best_f1:.4f}"
    )

    return (
        best_params,
        best_f1,
        search_results,
    )


# ============================================================
# 8. Train selected model and predict FINAL test set
# ============================================================

def train_final_model(
    model_name,
    setting_name,
    train_df,
    test_df,
    best_params,
):
    """
    Train the selected parameter configuration using the
    training set and evaluate only once on the final test set.
    """

    model = build_model(
        model_name,
        best_params["ngram_range"],
        best_params["min_df"],
        best_params["C"],
    )

    X_train = train_df["text_"]
    y_train = train_df["label"]

    X_test = test_df["text_"]

    start = time.time()

    model.fit(
        X_train,
        y_train
    )

    train_time = time.time() - start

    start = time.time()

    test_predictions = model.predict(
        X_test
    )

    inference_time = time.time() - start

    timing = {
        "model": model_name,
        "setting": setting_name,
        "train_time": train_time,
        "inference_time": inference_time,
    }

    return (
        model,
        test_predictions,
        timing,
    )


# ============================================================
# 9. Run one experimental setting
# ============================================================

def run_setting(
    setting_name,
    train_df,
    val_df,
    test_df,
):
    print(
        f"\n{'=' * 70}"
    )

    print(
        f"{setting_name.upper()} SETTING"
    )

    print(
        f"{'=' * 70}"
    )

    # --------------------------------------------------------
    # Tune Logistic Regression
    # --------------------------------------------------------

    (
        lr_params,
        lr_val_f1,
        lr_search,
    ) = tune_model(
        "Logistic Regression",
        setting_name,
        train_df,
        val_df,
    )

    # --------------------------------------------------------
    # Tune Linear SVM
    # --------------------------------------------------------

    (
        svm_params,
        svm_val_f1,
        svm_search,
    ) = tune_model(
        "Linear SVM",
        setting_name,
        train_df,
        val_df,
    )

    # --------------------------------------------------------
    # Train selected LR and predict TEST
    # --------------------------------------------------------

    (
        lr_model,
        lr_test_predictions,
        lr_timing,
    ) = train_final_model(
        "Logistic Regression",
        setting_name,
        train_df,
        test_df,
        lr_params,
    )

    # --------------------------------------------------------
    # Train selected SVM and predict TEST
    # --------------------------------------------------------

    (
        svm_model,
        svm_test_predictions,
        svm_timing,
    ) = train_final_model(
        "Linear SVM",
        setting_name,
        train_df,
        test_df,
        svm_params,
    )

    # --------------------------------------------------------
    # Export final TEST predictions
    # --------------------------------------------------------

    predictions_df = pd.DataFrame({
        "review_id": test_df["review_id"].values,
        "true_label": test_df["label"].values,
        "predicted_label_model1": lr_test_predictions,
        "predicted_label_model2": svm_test_predictions,
    })

    prediction_path = (
        ARTIFACT_DIR
        / f"{setting_name}_test_predictions.csv"
    )

    predictions_df.to_csv(
        prediction_path,
        index=False
    )

    print(
        f"\nSaved final test predictions: "
        f"{prediction_path}"
    )

    # --------------------------------------------------------
    # Best-parameter summary
    # --------------------------------------------------------

    best_parameter_rows = [
        {
            "setting": setting_name,
            "model": "Logistic Regression",
            "ngram_min": lr_params["ngram_range"][0],
            "ngram_max": lr_params["ngram_range"][1],
            "min_df": lr_params["min_df"],
            "C": lr_params["C"],
            "validation_cg_f1": lr_val_f1,
        },
        {
            "setting": setting_name,
            "model": "Linear SVM",
            "ngram_min": svm_params["ngram_range"][0],
            "ngram_max": svm_params["ngram_range"][1],
            "min_df": svm_params["min_df"],
            "C": svm_params["C"],
            "validation_cg_f1": svm_val_f1,
        },
    ]

    search_results = (
        lr_search
        + svm_search
    )

    timing_rows = [
        lr_timing,
        svm_timing,
    ]

    return {
        "lr_model": lr_model,
        "svm_model": svm_model,
        "search_results": search_results,
        "best_parameters": best_parameter_rows,
        "timing": timing_rows,
    }


# ============================================================
# 10. Run STANDARD setting
# ============================================================

standard_results = run_setting(
    "standard",
    standard_train,
    standard_val,
    standard_test,
)


# ============================================================
# 11. Run CATEGORY-HELD-OUT setting
# ============================================================

category_results = run_setting(
    "category",
    category_train,
    category_val,
    category_test,
)


# ============================================================
# 12. Export hyperparameter search results
# ============================================================

all_search_results = (
    standard_results["search_results"]
    + category_results["search_results"]
)

search_df = pd.DataFrame(
    all_search_results
)

search_df.to_csv(
    ARTIFACT_DIR / "validation_search_results.csv",
    index=False
)


# ============================================================
# 13. Export selected parameters
# ============================================================

best_parameters = (
    standard_results["best_parameters"]
    + category_results["best_parameters"]
)

best_parameters_df = pd.DataFrame(
    best_parameters
)

best_parameters_df.to_csv(
    ARTIFACT_DIR / "selected_hyperparameters.csv",
    index=False
)


# ============================================================
# 14. Export final training / inference times
# ============================================================

all_timing = (
    standard_results["timing"]
    + category_results["timing"]
)

timing_df = pd.DataFrame(
    all_timing
)

timing_df.to_csv(
    ARTIFACT_DIR / "training_inference_times.csv",
    index=False
)


# ============================================================
# 15. Save final models
# ============================================================

joblib.dump(
    standard_results["lr_model"],
    ARTIFACT_DIR
    / "standard_logistic_regression.joblib"
)

joblib.dump(
    standard_results["svm_model"],
    ARTIFACT_DIR
    / "standard_linear_svm.joblib"
)

joblib.dump(
    category_results["lr_model"],
    ARTIFACT_DIR
    / "category_logistic_regression.joblib"
)

joblib.dump(
    category_results["svm_model"],
    ARTIFACT_DIR
    / "category_linear_svm.joblib"
)


# ============================================================
# Finish
# ============================================================

print(
    "\n=============================================="
)

print(
    "Validation tuning and final test runs complete."
)

print(
    "=============================================="
)