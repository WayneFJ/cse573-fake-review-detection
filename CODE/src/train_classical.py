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

DATA_PATH = Path("DATA/raw/fake_reviews.csv")

SPLITS_DIR = Path("DATA/splits")

ARTIFACT_DIR = Path("DATA/classical_model_artifacts/test")

def get_partition(data, id_df):
    return data[
        data["review_id"].isin(id_df["review_id"])
    ].copy()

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

def recover_models(allow_prediction_drift=False):
    """Recover frozen configurations without changing reference predictions or timings."""
    import hashlib
    import json
    import platform
    import sklearn

    data = pd.read_csv(DATA_PATH)
    data.insert(0, "review_id", np.arange(len(data)))
    data = data.drop_duplicates("text_", keep="first")
    selected = pd.read_csv(ARTIFACT_DIR / "selected_hyperparameters.csv")
    expected = {(s, m) for s in ("standard", "category")
                for m in ("Logistic Regression", "Linear SVM")}
    if len(selected) != 4 or set(zip(selected.setting, selected.model)) != expected:
        raise ValueError("Expected four unique selected configurations")
    recovered, terms, metadata = [], [], []
    for row in selected.itertuples(index=False):
        train_ids = pd.read_csv(SPLITS_DIR / f"{row.setting}_train_ids.csv")
        test_ids = pd.read_csv(SPLITS_DIR / f"{row.setting}_test_ids.csv")
        train = get_partition(data, train_ids)
        test = get_partition(data, test_ids).sort_values("review_id")
        verify_partition("train", train, train_ids)
        verify_partition("test", test, test_ids)
        model = build_model(row.model, (row.ngram_min, row.ngram_max), row.min_df, row.C)
        model.fit(train.text_, train.label)
        column = "predicted_label_model1" if row.model == "Logistic Regression" else "predicted_label_model2"
        reference = pd.read_csv(ARTIFACT_DIR / f"{row.setting}_test_predictions.csv").set_index("review_id")
        if not reference.index.is_unique or set(reference.index) != set(test.review_id):
            raise ValueError("Reference test IDs do not match")
        predicted = model.predict(test.text_)
        mismatches = int((predicted != reference.loc[test.review_id, column].to_numpy()).sum())
        drift = []
        if mismatches:
            mask = predicted != reference.loc[test.review_id, column].to_numpy()
            scores = model.decision_function(test.loc[mask, "text_"])
            for review_id, label, score in zip(test.loc[mask, "review_id"], predicted[mask], scores):
                drift.append(dict(review_id=int(review_id), recovered_label=str(label),
                                  reference_label=reference.loc[review_id, column], decision_function=float(score)))
        if mismatches and not allow_prediction_drift:
            raise ValueError(f"{row.setting}/{row.model}: {mismatches} reference label mismatches; no artifacts published")
        slug = "logistic_regression" if row.model == "Logistic Regression" else "linear_svm"
        path = ARTIFACT_DIR / f"{row.setting}_{slug}.joblib"
        recovered.append((path, model))
        classifier = model.steps[-1][1]
        weights = classifier.coef_[0] * (1 if classifier.classes_[1] == "CG" else -1)
        vocabulary = model.named_steps["tfidf"].get_feature_names_out()
        for label, indices in (("OR", np.argsort(weights)[:20]), ("CG", np.argsort(weights)[-20:][::-1])):
            for rank, i in enumerate(indices, 1):
                terms.append(dict(model=row.model, setting=row.setting, associated_label=label,
                                  rank=rank, term=vocabulary[i], weight_toward_CG=float(weights[i])))
        metadata.append(dict(path=path.as_posix(), model=row.model, setting=row.setting,
                             n_train=len(train), n_test=len(test), reference_label_mismatches=mismatches,
                             discrepancies=drift,
                             classes=classifier.classes_.tolist()))
    # Validate every model first; any explicitly allowed drift stays in the manifest.
    for (path, model), record in zip(recovered, metadata):
        joblib.dump(model, path)
        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    pd.DataFrame(terms).to_csv(ARTIFACT_DIR / "important_tfidf_terms.csv", index=False)
    info = dict(source="Frozen selected_hyperparameters.csv; train-only refit; reference predictions preserved",
                python=platform.python_version(), machine=platform.machine(), sklearn=sklearn.__version__,
                models=metadata)
    (ARTIFACT_DIR / "recovery_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Recovered four classical models; {sum(r['reference_label_mismatches'] for r in metadata)} reference differences recorded in recovery_manifest.json.")


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    df.insert(
        0,
        "review_id",
        np.arange(len(df))
    )

    df["label_id"] = df["label"].map({
        "OR": 0,
        "CG": 1,
    })

    df = df.drop_duplicates(
        subset=["text_"],
        keep="first"
    ).reset_index(drop=True)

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

    standard_results = run_setting(
        "standard",
        standard_train,
        standard_val,
        standard_test,
    )

    category_results = run_setting(
        "category",
        category_train,
        category_val,
        category_test,
    )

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

    print(
        "\n=============================================="
    )

    print(
        "Validation tuning and final test runs complete."
    )

    print(
        "=============================================="
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover", action="store_true", help="Fit only frozen selected parameters and verify reference predictions")
    parser.add_argument("--allow-prediction-drift", action="store_true", help="Publish recovered models with explicit mismatch provenance; never rewrite reference predictions")
    args = parser.parse_args()
    recover_models(args.allow_prediction_drift) if args.recover else main()
