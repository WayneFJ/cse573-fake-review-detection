"""Run from the repository root: python -m streamlit run CODE/demo/app.py"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "CODE/src"))

import pandas as pd
import streamlit as st

from compare_results import load_tables, cost_table, load_mcnemar
from predict import MODELS, SETTINGS, artifact_path, load_model, predict_review

st.set_page_config(page_title="Review Lab | Group 21", page_icon="🔎", layout="wide")


@st.cache_resource
def cached_model(model, setting):
    return load_model(model, setting)


@st.cache_data
def error_examples():
    errors = pd.read_csv(ROOT / "EVALUATIONS/metrics/representative_errors.csv")
    raw = ROOT / "DATA/raw/fake_reviews.csv"
    if raw.exists():
        try:
            reviews = pd.read_csv(raw)
            reviews.insert(0, "review_id", range(len(reviews)))
            errors = errors.merge(reviews[["review_id", "text_"]], on="review_id", how="left", validate="many_to_one")
        except (OSError, ValueError, KeyError):
            st.warning("Local review text could not be read. Error IDs and labels are still available; check DATA/raw/fake_reviews.csv.")
    return errors


st.title("Review Lab")
st.caption("CSE 573 · Group 21 · Classical models and DistilBERT")
st.info("This benchmark compares original Amazon reviews (OR) with GPT-2-generated reviews (CG). Predictions are not proof of fraud or a reliable test of all modern AI writing.")
view = st.sidebar.radio("View", ["Try a review", "Explore results"])
st.sidebar.caption("Local inference · No review is sent to an external service")

if view == "Try a review":
    st.header("One review, three perspectives")
    setting = st.selectbox("Training experiment", SETTINGS,
                           format_func=lambda s: "Standard split" if s == "standard" else "Unseen-category split")
    available = [m for m in MODELS if artifact_path(m, setting).exists()]
    missing = [MODELS[m] for m in MODELS if m not in available]
    if missing:
        st.warning("Models not installed: " + ", ".join(missing) + ". Follow the README model setup instructions.")
    selected = st.multiselect("Models to compare", available, default=available, format_func=MODELS.get)
    text = st.text_area("Review text", height=180, placeholder="Paste or write a product review…")
    signature = (text, setting, tuple(selected))
    if st.button("Predict", type="primary"):
        if not text.strip():
            st.warning("Enter a nonblank review.")
        elif not selected:
            st.warning("Select at least one available model.")
        else:
            predictions, failures = [], []
            with st.spinner("Loading selected models and classifying your review…"):
                for model in selected:
                    try:
                        predictions.append(predict_review(text, cached_model(model, setting)))
                    except (ValueError, RuntimeError, FileNotFoundError) as exc:
                        failures.append(f"{MODELS[model]}: {exc}")
            st.session_state["last_prediction"] = (signature, predictions, failures)
    saved = st.session_state.get("last_prediction")
    if saved and saved[0] == signature:
        _, predictions, failures = saved
        for failure in failures:
            st.error(failure)
        if predictions:
            for column, result in zip(st.columns(len(predictions)), predictions):
                with column:
                    st.subheader(result["model"])
                    st.metric("Predicted class", result["label"])
                    if result["score_type"] == "probability":
                        st.write(f"**CG probability:** {result['score_CG']:.2%}")
                    else:
                        st.write(f"**CG decision margin:** {result['score_CG']:+.4f}")
                        st.caption("Positive points toward CG; negative toward OR. This is not a probability.")
                    st.caption(f"Inference: {result['inference_ms']:.1f} ms · CPU · excludes model loading")
                    if result["truncated"]:
                        st.warning("Review exceeds this checkpoint's token limit; DistilBERT used a truncated review.")
            st.download_button("Download these predictions", pd.DataFrame(predictions).to_csv(index=False),
                               file_name="review_predictions.csv", mime="text/csv")
    st.caption("Models use review text only. Selecting an experiment selects its separately trained models.")
    manifest = ROOT / "DATA/classical_model_artifacts/test/recovery_manifest.json"
    if manifest.exists():
        try:
            drift = sum(r["reference_label_mismatches"] for r in json.loads(manifest.read_text())["models"])
            if drift:
                st.caption(f"Reproduction note: recovered classical pipelines differ from published reference labels on {drift} test review(s). Published benchmark results remain unchanged; see README.")
        except (OSError, ValueError, KeyError, TypeError):
            st.warning("Recovery metadata could not be read. Predictions remain available, but check the recovery manifest before reporting reproduction parity.")
else:
    st.header("The six-run benchmark")
    try:
        overall, category = load_tables()
        st.caption("CG is the positive class. Scores below are fractions from the shared evaluator.")
        st.dataframe(overall, hide_index=True, width="stretch")
        for filename in ("comparison_f1", "comparison_accuracy", "comparison_gap", "comparison_categories"):
            path = ROOT / f"EVALUATIONS/figures/{filename}.png"
            if path.exists():
                st.image(str(path), width="stretch")
            else:
                st.warning("Comparison charts are missing. Run python CODE/src/compare_results.py.")
                break
        with st.expander("Per-category metrics and confusion matrices"):
            st.dataframe(category, hide_index=True, width="stretch")
            for model in MODELS.values():
                for setting in SETTINGS:
                    path = ROOT / f"EVALUATIONS/figures/{model.lower().replace(' ', '_')}_{setting}_confusion_matrix.png"
                    if path.exists():
                        st.image(str(path), caption=f"{model} · {setting}")
        with st.expander("Paired error-rate comparisons (McNemar)"):
            st.caption("Continuity-corrected tests compare DistilBERT with each baseline on the same test reviews. These are error-rate tests, not tests of F1 or the standard-versus-category gap. P-values are unadjusted; alpha = 0.05.")
            try:
                paired = load_mcnemar().copy()
                paired["p_value"] = paired.p_value.map(lambda p: f"{p:.3e}")
                st.dataframe(paired, hide_index=True, width="stretch")
            except (OSError, ValueError, KeyError) as exc:
                st.warning(f"Paired comparison results are unavailable: {exc}. Run python CODE/src/evaluate.py.")
        with st.expander("Computational cost"):
            st.warning("Classical hardware was not recorded. DistilBERT used an A100 GPU and batched inference. These measurements are not a controlled speed comparison or live-demo latency.")
            st.dataframe(cost_table(overall), hide_index=True, width="stretch")
            for name in ("comparison_training", "comparison_inference"):
                path = ROOT / f"EVALUATIONS/figures/{name}.png"
                if path.exists():
                    st.image(str(path), width="stretch")
        with st.expander("Inspect errors"):
            st.caption("First two review IDs per model/setting/error type. FP: OR predicted CG; FN: CG predicted OR. These examples are deterministic, not statistically representative.")
            try:
                examples = error_examples()
                if "text_" not in examples:
                    st.info("Review text is unavailable. IDs and labels remain available; see README dataset setup.")
                st.dataframe(examples, hide_index=True, width="stretch")
            except (OSError, ValueError, KeyError) as exc:
                st.warning(f"Error examples are unavailable: {exc}. Run the evaluation and comparison commands in README.")
        with st.expander("Interpretation and limitations"):
            findings = ROOT / "docs/findings.md"
            if findings.exists():
                st.markdown(findings.read_text(encoding="utf-8"))
        st.download_button("Download benchmark table", overall.to_csv(index=False),
                           file_name="model_comparison.csv", mime="text/csv")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Results are missing or inconsistent: {exc}. Follow README evaluation and comparison commands.")
