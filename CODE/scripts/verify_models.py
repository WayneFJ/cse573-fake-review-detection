"""Offline artifact acceptance: hashes, frozen predictions, token lengths and new text."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "CODE/src"))

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from predict import load_model, predict_review


def main():
    import torch
    torch.set_num_threads(4)
    raw = pd.read_csv(ROOT / "DATA/raw/fake_reviews.csv")
    raw.insert(0, "review_id", range(len(raw)))
    reviews = raw.drop_duplicates("text_").set_index("review_id")
    manifests = [json.loads((ROOT / "EVALUATIONS/metrics/distilbert_artifacts.json").read_text()),
                 json.loads((ROOT / "DATA/classical_model_artifacts/test/recovery_manifest.json").read_text())]
    for manifest in manifests:
        for record in manifest.get("files", manifest.get("models", [])):
            with (ROOT / record["path"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError(f"Artifact hash mismatch: {record['path']}")
    tokenizer = Tokenizer.from_file(str(ROOT / "DATA/models/distilbert_standard/tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    audit, runs = {}, []
    for setting in ("standard", "category"):
        train_ids = pd.read_csv(ROOT / f"DATA/splits/{setting}_train_ids.csv").review_id
        lengths = np.array([len(e.ids) for e in tokenizer.encode_batch(reviews.loc[train_ids, "text_"].tolist())])
        chosen = min(512, 32 * math.ceil(np.percentile(lengths, 99) / 32))
        saved = json.loads((ROOT / f"DATA/models/distilbert_{setting}/inference_config.json").read_text())["max_length"]
        audit[setting] = dict(source=f"{setting}_train_ids.csv only", n_reviews=len(train_ids),
                              p99=float(np.percentile(lengths, 99)), chosen_max_length=chosen,
                              pct_truncated_at_chosen=float((lengths > chosen).mean() * 100),
                              saved_max_length=saved, matches_saved=chosen == saved)
        if chosen != saved:
            raise ValueError(f"{setting}: training-only length {chosen} differs from checkpoint {saved}; rerun required")
        ids = pd.read_csv(ROOT / f"DATA/splits/{setting}_test_ids.csv").review_id
        reference = pd.read_csv(ROOT / f"DATA/classical_model_artifacts/test/{setting}_test_predictions.csv").set_index("review_id")
        for model, column in (("lr", "predicted_label_model1"), ("svm", "predicted_label_model2")):
            loaded = load_model(model, setting)
            predicted = loaded["estimator"].predict(reviews.loc[ids, "text_"])
            mismatches = ids[predicted != reference.loc[ids, column].to_numpy()].tolist()
            record = next(r for r in manifests[1]["models"] if r["setting"] == setting and r["model"] == ("Logistic Regression" if model == "lr" else "Linear SVM"))
            if mismatches != [r["review_id"] for r in record["discrepancies"]]:
                raise ValueError(f"Unrecorded prediction drift: {model}/{setting}")
            for text in ("Works well and arrived on time.", "Café — excellent! 非常好", "good " * 600):
                predict_review(text, loaded)
            try:
                predict_review(" \n\t", loaded)
            except ValueError:
                pass
            else:
                raise AssertionError("Blank review accepted")
            runs.append(dict(model=model, setting=setting, n_reference=len(ids), mismatch_ids=mismatches))
            print(model, setting, "checked", len(ids), "references; recorded drift", mismatches, flush=True)
        loaded = load_model("distilbert", setting)
        reference = pd.read_csv(ROOT / f"EVALUATIONS/predictions/distilbert_{setting}.csv").set_index("review_id")
        # Two lowest IDs per category and label, chosen independently of model errors/scores.
        sample = reviews.loc[ids].sort_index().groupby(["category", "label"], sort=True).head(2)
        differences, label_mismatches = [], []
        for review_id, row in sample.iterrows():
            result = predict_review(row.text_, loaded)
            differences.append(abs(result["score_CG"] - reference.loc[review_id, "score_CG"]))
            if result["label_id"] != reference.loc[review_id, "pred_label"]:
                label_mismatches.append(int(review_id))
        # Original predictions used A100 BF16; local demo uses CPU float32.
        if label_mismatches or max(differences) > 0.02:
            raise ValueError(f"Transformer parity failed: {setting}, labels={label_mismatches}, max probability delta={max(differences)}")
        for text in ("Works well and arrived on time.", "Café — excellent! 非常好"):
            predict_review(text, loaded)
        if not predict_review("good " * 600, loaded)["truncated"]:
            raise AssertionError("Long transformer input was not marked truncated")
        runs.append(dict(model="distilbert", setting=setting, sample_ids=sample.index.tolist(),
                         label_mismatch_ids=label_mismatches, max_probability_difference=max(differences),
                         probability_absolute_tolerance=0.02))
        print("distilbert", setting, "sample parity passed; max probability delta", max(differences), flush=True)
        del loaded
    output = ROOT / "EVALUATIONS/metrics"
    (output / "token_length_audit.json").write_text(json.dumps({
        "rule": "p99 rounded up to multiple of 32, capped at 512",
        "provenance": "Retrospective audit; original run chose 416 from standard training text for both experiments. This does not change the original provenance.",
        "results": audit}, indent=2) + "\n")
    (output / "inference_verification.json").write_text(json.dumps({
        "device": "CPU float32", "torch": torch.__version__,
        "sample_rule": "two lowest IDs per category/label; no model-score-based sampling",
        "runs": runs}, indent=2) + "\n")
    print("All six artifacts verified offline, including ordinary, Unicode and long inputs.")


if __name__ == "__main__":
    main()
