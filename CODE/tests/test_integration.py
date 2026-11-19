"""Small regression checks for the shared evaluation/inference/demo boundary."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "CODE/src"))
import evaluate
from compare_results import load_tables, validate_metrics, load_mcnemar
from predict import artifact_path, load_model, predict_review


def test_six_run_metrics_and_reference_predictions():
    dataset = evaluate.load_dataset()
    evaluate.validate_inputs(dataset)
    overall, category = load_tables()
    for setting in ("standard", "category"):
        classical = evaluate.load_classical_predictions(evaluate.CLASSICAL_FILES[setting])
        bert = evaluate.load_distilbert_predictions(evaluate.DISTILBERT_FILES[setting])
        for name, column in evaluate.CLASSICAL_MODEL_COLUMNS.items():
            calculated = evaluate.compute_metrics(classical.true_label.map(evaluate.LABEL_MAP), classical[column].map(evaluate.LABEL_MAP))
            row = overall[(overall.model == name) & (overall.setting == setting)].iloc[0]
            assert all(np.isclose(row[k], v, atol=1e-12, rtol=0) for k, v in calculated.items())
        calculated = evaluate.compute_metrics(bert.true_label, bert.pred_label)
        row = overall[(overall.model == "DistilBERT") & (overall.setting == setting)].iloc[0]
        assert all(np.isclose(row[k], v, atol=1e-12, rtol=0) for k, v in calculated.items())
    assert "text_" not in pd.read_csv(ROOT / "EVALUATIONS/metrics/error_analysis.csv").columns


def test_invalid_predictions_fail(tmp_path):
    original = pd.read_csv(evaluate.DISTILBERT_FILES["standard"])
    ids = evaluate.load_test_ids(evaluate.TEST_ID_FILES["standard"])
    path = tmp_path / "bad.csv"
    for bad in (pd.concat([original, original.iloc[:1]]),
                original.assign(pred_label=2), original.assign(score_CG=np.nan)):
        bad.to_csv(path, index=False)
        with pytest.raises(ValueError):
            evaluate.load_distilbert_predictions(path)
    for bad in (original.iloc[1:], original.assign(review_id=original.review_id + 100000)):
        with pytest.raises(ValueError):
            evaluate.check_test_ids(bad, ids)
    with pytest.raises(ValueError):
        evaluate.check_distilbert_true_labels(original.assign(true_label=1-original.true_label), evaluate.load_dataset())
    with pytest.raises(FileNotFoundError):
        evaluate.load_distilbert_predictions(tmp_path / "missing.csv")


def test_missing_run_and_inconsistent_metrics_rejected(monkeypatch):
    overall, _ = load_tables()
    broken = overall.copy()
    broken.loc[0, "cg_f1"] = 0
    with pytest.raises(ValueError):
        validate_metrics(broken)
    read = pd.read_csv
    def missing_row(path, *args, **kwargs):
        frame = read(path, *args, **kwargs)
        return frame.iloc[1:] if str(path).endswith("overall_metrics.csv") else frame
    monkeypatch.setattr(pd, "read_csv", missing_row)
    with pytest.raises(ValueError, match="six"):
        load_tables()


@pytest.mark.parametrize("classes", [["CG", "OR"], ["OR", "CG"]])
def test_cg_score_orientation(classes):
    cg = classes.index("CG")
    estimator = SimpleNamespace(classes_=np.array(classes), predict=lambda texts: np.array(["CG"]),
                                predict_proba=lambda texts: np.array([[.8, .2] if cg == 0 else [.2, .8]]),
                                decision_function=lambda texts: np.array([-2.0 if cg == 0 else 2.0]))
    for model, score in (("lr", .8), ("svm", 2.0)):
        result = predict_review("A review", {"model": model, "setting": "standard", "estimator": estimator})
        assert result["score_CG"] == score and result["label_id"] == 1
        assert result["score_type"] == ("probability" if model == "lr" else "decision_margin")


def test_blank_and_unavailable_artifacts(tmp_path):
    for text in ("", " \n\t", None):
        with pytest.raises(ValueError, match="nonblank"):
            predict_review(text, {})
    with pytest.raises(FileNotFoundError, match="README"):
        load_model("lr", root=tmp_path)
    path = artifact_path("lr", "standard", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a model")
    with pytest.raises(RuntimeError, match="Cannot load"):
        load_model("lr", root=tmp_path)


def test_archive_paths_rejected(tmp_path):
    import zipfile
    spec = importlib.util.spec_from_file_location("setup_models", ROOT / "CODE/scripts/setup_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError):
        module.install(archive, tmp_path / "target")
    assert not (tmp_path / "escape.txt").exists()


def test_transformer_length_stats_are_per_experiment(tmp_path):
    from train_distilbert import token_length_analysis

    tokenizer = lambda texts, **kwargs: {"input_ids": [list(range(n)) for n in texts]}
    for setting, lengths, expected in (("standard", [100] * 100, 128), ("category", [300] * 100, 320)):
        chosen, stats = token_length_analysis(tokenizer, lengths, tmp_path, 512, setting)
        assert chosen == expected and stats["pct_truncated_at_chosen"] == 0
        assert stats["source"].startswith(setting)
        assert (tmp_path / f"token_length_stats_{setting}.json").exists()


def test_smoke_training_cannot_replace_final_models(tmp_path, monkeypatch):
    import train_distilbert

    output, models = tmp_path / "results", tmp_path / "final_models"
    models.mkdir()
    sentinel = models / "unchanged.txt"
    sentinel.write_text("final checkpoint")
    monkeypatch.setattr(sys, "argv", ["train_distilbert.py", "--limit", "1", "--out_dir", str(output), "--models_dir", str(models)])
    monkeypatch.setattr(train_distilbert.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="No GPU"):
        train_distilbert.main()
    assert (output / "smoke/models").is_dir()
    assert list(models.iterdir()) == [sentinel]
    assert sentinel.read_text() == "final checkpoint"


def test_streamlit_controls_and_results():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "CODE/demo/app.py"), default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert any("nonblank" in warning.value for warning in app.warning)
    app.multiselect[0].set_value(["lr"])
    app.text_area[0].set_value("It works well and the packaging was intact.")
    app.button[0].click().run()
    assert not app.exception and app.metric[0].value in ("OR", "CG")
    previous = app.session_state["last_prediction"]
    app.run()
    assert app.session_state["last_prediction"] == previous
    app.selectbox[0].set_value("category").run()
    assert not app.metric  # Stale predictions must not appear under a different setting.
    app.button[0].click().run()
    assert not app.exception and app.metric
    app.sidebar.radio[0].set_value("Explore results").run()
    assert not app.exception and len(app.dataframe) >= 3


def test_mcnemar_reference_values_and_alignment(tmp_path, monkeypatch):
    from scipy.stats import chi2

    dataset = evaluate.load_dataset()
    actual = pd.DataFrame(evaluate.compute_mcnemars_test(dataset))
    expected = load_mcnemar()
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=0)
    for row, (b, c) in zip(actual.itertuples(), [(65, 551), (69, 550), (144, 1380), (146, 1401)]):
        statistic = (abs(b - c) - 1) ** 2 / (b + c)
        assert np.isclose(row.statistic, statistic)
        assert np.isclose(row.p_value, chi2.sf(statistic, 1), rtol=1e-12, atol=0)
    path = tmp_path / "missing_review.csv"
    pd.read_csv(evaluate.DISTILBERT_FILES["standard"]).iloc[1:].to_csv(path, index=False)
    monkeypatch.setitem(evaluate.DISTILBERT_FILES, "standard", path)
    with pytest.raises(ValueError, match="IDs"):
        evaluate.compute_mcnemars_test(dataset)


def test_mcnemar_identical_correctness(monkeypatch):
    monkeypatch.setattr(evaluate, "validate_inputs", lambda dataset: None)
    monkeypatch.setattr(evaluate, "load_test_ids", lambda path: pd.DataFrame({"review_id": [0, 1]}))
    monkeypatch.setattr(evaluate, "load_classical_predictions", lambda path: pd.DataFrame({
        "review_id": [0, 1], "true_label": ["OR", "CG"],
        "predicted_label_model1": ["OR", "OR"], "predicted_label_model2": ["OR", "OR"]}))
    monkeypatch.setattr(evaluate, "load_distilbert_predictions", lambda path: pd.DataFrame({
        "review_id": [0, 1], "true_label": [0, 1], "pred_label": [0, 0], "score_CG": [.1, .2]}))
    rows = evaluate.compute_mcnemars_test(None)
    assert all(r["statistic"] == 0 and r["p_value"] == 1 and not r["statistically_significant_0.05"] for r in rows)


def test_demo_all_models_and_optional_file_failures(monkeypatch):
    import torch
    import streamlit as st
    import predict
    from streamlit.testing.v1 import AppTest

    torch.set_num_threads(4)
    st.cache_data.clear()
    original_predict = predict.predict_review
    calls = []
    def counted(text, loaded):
        calls.append((loaded["model"], loaded["setting"]))
        return original_predict(text, loaded)
    monkeypatch.setattr(predict, "predict_review", counted)
    app = AppTest.from_file(str(ROOT / "CODE/demo/app.py"), default_timeout=120).run()
    for setting in ("standard", "category"):
        app.selectbox[0].set_value(setting)
        app.multiselect[0].set_value(["lr", "svm", "distilbert"])
        app.text_area[0].set_value("Caf\u00e9 headphones: clear calls, but tight after an hour. \u975e\u5e38\u597d")
        app.button[0].click().run()
        assert not app.exception and not app.error and len(app.metric) == 3
        count = len(calls)
        app.run()
        assert len(calls) == count
    assert len(calls) == 6
    app.multiselect[0].set_value([])
    app.button[0].click().run()
    assert any("Select at least" in w.value for w in app.warning) and len(calls) == 6
    app.multiselect[0].set_value(["distilbert"])
    app.text_area[0].set_value("good " * 600)
    app.button[0].click().run()
    assert not app.exception and any("truncated" in w.value for w in app.warning)
    # A malformed optional manifest must not take down the prediction page.
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *a, **kw: "{" if path.name == "recovery_manifest.json" else read_text(path, *a, **kw))
    app.run()
    assert not app.exception and any("Recovery metadata" in w.value for w in app.warning)
    read_csv = pd.read_csv
    def malformed_raw(path, *a, **kw):
        return pd.DataFrame({"wrong_column": [1]}) if Path(path).name == "fake_reviews.csv" else read_csv(path, *a, **kw)
    monkeypatch.setattr(pd, "read_csv", malformed_raw)
    app.sidebar.radio[0].set_value("Explore results").run()
    assert not app.exception and not app.error
    assert any("Local review text" in w.value for w in app.warning)
    paired = next(frame.value for frame in app.dataframe if "p_value" in frame.value.columns)
    assert paired.p_value.str.contains("e-").all()  # Never round tiny p-values to zero.
    st.cache_data.clear()
    def missing_examples(path, *a, **kw):
        if Path(path).name == "representative_errors.csv":
            raise FileNotFoundError("missing example file")
        return read_csv(path, *a, **kw)
    monkeypatch.setattr(pd, "read_csv", missing_examples)
    app.run()
    assert not app.exception and not app.error
    assert any("Error examples are unavailable" in w.value for w in app.warning)
    st.cache_data.clear()
