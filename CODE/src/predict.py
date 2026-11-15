"""Local inference for the six experiment artifacts; never trains or downloads."""
import json
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"lr": "Logistic Regression", "svm": "Linear SVM", "distilbert": "DistilBERT"}
SETTINGS = ("standard", "category")


def artifact_path(model, setting, root=ROOT):
    if model not in MODELS or setting not in SETTINGS:
        raise ValueError("Choose lr, svm, or distilbert and standard or category")
    if model == "distilbert":
        return Path(root) / "DATA/models" / f"distilbert_{setting}"
    name = "logistic_regression" if model == "lr" else "linear_svm"
    return Path(root) / "DATA/classical_model_artifacts/test" / f"{setting}_{name}.joblib"


def load_model(model, setting="standard", root=ROOT):
    path = artifact_path(model, setting, root)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Follow README model setup/recovery instructions.")
    try:
        if model != "distilbert":
            estimator = joblib.load(path)  # Only load trusted team artifacts.
            if set(estimator.classes_) != {"OR", "CG"}:
                raise ValueError("Classical artifact must have OR and CG classes")
            return {"model": model, "setting": setting, "estimator": estimator}
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        config = json.loads((path / "inference_config.json").read_text())
        if config["labels"] != {"0": "OR", "1": "CG"} or config["threshold"] != 0.5:
            raise ValueError("Unexpected transformer labels or threshold")
        estimator = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
        if estimator.config.id2label != {0: "OR", 1: "CG"}:
            raise ValueError("Transformer checkpoint label mapping disagrees")
        if not isinstance(config["max_length"], int) or not 2 <= config["max_length"] <= estimator.config.max_position_embeddings:
            raise ValueError("Invalid transformer maximum length")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        estimator.to("cpu").eval()
        return {"model": model, "setting": setting, "estimator": estimator,
                "tokenizer": tokenizer, "max_length": config["max_length"]}
    except Exception as exc:
        raise RuntimeError(f"Cannot load {path.name}: {exc}. Check README dependencies and artifact provenance.") from exc


def predict_review(text, loaded):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a nonblank review.")
    model, estimator = loaded["model"], loaded["estimator"]
    started = time.perf_counter()
    truncated = False
    if model == "distilbert":
        import torch

        tokenizer = loaded["tokenizer"]
        tokens = tokenizer(text, truncation=False, verbose=False)
        truncated = len(tokens["input_ids"]) > loaded["max_length"]
        batch = tokenizer(text, truncation=True, max_length=loaded["max_length"], return_tensors="pt")
        with torch.inference_mode():
            score = float(estimator(**batch).logits.softmax(dim=-1)[0, 1])
        label = "CG" if score >= 0.5 else "OR"
    else:
        label = str(estimator.predict([text])[0])
        if model == "lr":
            cg = list(estimator.classes_).index("CG")
            score = float(estimator.predict_proba([text])[0, cg])
        else:
            score = float(estimator.decision_function([text])[0])
            score *= 1 if estimator.classes_[1] == "CG" else -1
    if label not in ("OR", "CG") or not np.isfinite(score):
        raise ValueError("Model returned an invalid prediction")
    return {"model": MODELS[model], "setting": loaded["setting"], "label": label,
            "label_id": int(label == "CG"), "score_CG": score,
            "score_type": "decision_margin" if model == "svm" else "probability",
            "inference_ms": 1000 * (time.perf_counter() - started), "truncated": truncated}
