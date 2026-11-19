"""Validate and chart the authoritative evaluation outputs (no training)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["Logistic Regression", "Linear SVM", "DistilBERT"]
METRICS = ["accuracy", "cg_precision", "cg_recall", "cg_f1"]


def validate_metrics(table):
    values = table[METRICS].to_numpy(dtype=float)
    counts = table[["tn", "fp", "fn", "tp"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Metrics must be finite fractions in [0, 1]")
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError("Confusion counts must be nonnegative integers")
    tn, fp, fn, tp = counts.T
    def ratio(n, d):
        return np.divide(n, d, out=np.zeros_like(n), where=d != 0)
    expected = np.array([ratio(tn + tp, counts.sum(axis=1)), ratio(tp, tp + fp),
                         ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)]).T
    if (counts.sum(axis=1) == 0).any() or not np.allclose(values, expected, atol=1e-12, rtol=0):
        raise ValueError("Metrics disagree with confusion counts")


def load_tables(root=ROOT):
    root = Path(root)
    overall = pd.read_csv(root / "EVALUATIONS/metrics/overall_metrics.csv")
    category = pd.read_csv(root / "EVALUATIONS/metrics/category_metrics.csv")
    pairs = {(m, s) for m in MODELS for s in ("standard", "category")}
    if len(overall) != 6 or set(zip(overall.model, overall.setting)) != pairs:
        raise ValueError("Expected exactly six unique model/setting rows")
    assignment = pd.read_csv(root / "DATA/splits/category_assignment.csv")
    held_out = set(assignment.loc[assignment.partition == "test", "category"])
    if len(held_out) != 2 or len(category) != 6 or set(zip(category.model, category.category)) != {(m,c) for m in MODELS for c in held_out}:
        raise ValueError("Expected all three models on each of the two held-out categories")
    for table in (overall, category):
        validate_metrics(table)
    overall["n_test"] = overall[["tn", "fp", "fn", "tp"]].sum(axis=1)
    for setting in ("standard", "category"):
        ids = pd.read_csv(root / f"DATA/splits/{setting}_test_ids.csv").review_id
        if not ids.is_unique or ids.isna().any() or not overall.loc[overall.setting == setting, "n_test"].eq(len(ids)).all():
            raise ValueError("Evaluation counts disagree with saved test IDs")
    if not category.n_reviews.eq(category[["tn", "fp", "fn", "tp"]].sum(axis=1)).all():
        raise ValueError("Category support disagrees with confusion counts")
    for model in MODELS:
        total = category.loc[category.model == model, ["tn", "fp", "fn", "tp"]].sum()
        combined = overall[(overall.model == model) & (overall.setting == "category")].iloc[0]
        if not np.array_equal(total.to_numpy(), combined[total.index].to_numpy()):
            raise ValueError("Per-category counts do not sum to category experiment counts")
    return overall, category


def load_mcnemar(root=ROOT):
    table = pd.read_csv(Path(root) / "EVALUATIONS/metrics/mcnemars_test_results.csv")
    expected = {(s, f"DistilBERT vs {m}") for s in ("standard", "category") for m in MODELS[:2]}
    if len(table) != 4 or set(zip(table.setting, table.model_comparison)) != expected:
        raise ValueError("Expected four unique McNemar comparisons")
    values = table[["statistic", "p_value"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (table.p_value > 1).any():
        raise ValueError("Invalid McNemar statistic or p-value")
    if not table["statistically_significant_0.05"].eq(table.p_value < .05).all():
        raise ValueError("McNemar significance flags disagree with p-values")
    return table


def cost_table(overall, root=ROOT):
    root = Path(root)
    classical = pd.read_csv(root / "DATA/classical_model_artifacts/test/training_inference_times.csv")
    expected = {(m,s) for m in MODELS[:2] for s in ("standard", "category")}
    if len(classical) != 4 or set(zip(classical.model, classical.setting)) != expected:
        raise ValueError("Expected four unique classical timing rows")
    search = pd.read_csv(root / "DATA/classical_model_artifacts/test/validation_search_results.csv")
    info = json.loads((root / "EVALUATIONS/metrics/distilbert_run_info.json").read_text())
    rows = []
    for row in overall.itertuples(index=False):
        if row.model == "DistilBERT":
            run = info["results"][row.setting]
            train = run["train_seconds_selected_config"]
            inference = run["test_inference_seconds"]
            tuning = run["tuning_train_seconds_all_lrs"]
            hardware = info["environment"]["gpu"]
            scope = "selected checkpoint training epochs; tuning includes validation and overhead"
        else:
            run = classical[(classical.model == row.model) & (classical.setting == row.setting)].iloc[0]
            train, inference = run.train_time, run.inference_time
            tuning = search.loc[(search.model == row.model) & (search.setting == row.setting), "train_time"].sum()
            hardware = "not recorded"
            scope = "final pipeline fit; tuning is sum of candidate fit times"
        rows.append(dict(model=row.model, setting=row.setting, train_seconds=train,
                         inference_seconds=inference, inference_ms_per_review=1000 * inference / row.n_test,
                         tuning_seconds=tuning, hardware=hardware, measurement_scope=scope))
    table = pd.DataFrame(rows)
    values = table[["train_seconds", "inference_seconds", "inference_ms_per_review", "tuning_seconds"]]
    if not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError("Invalid runtime measurements")
    return table


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overall, category = load_tables()
    costs = cost_table(overall)
    output = ROOT / "EVALUATIONS/metrics"
    figures = ROOT / "EVALUATIONS/figures"
    figures.mkdir(parents=True, exist_ok=True)
    overall.to_csv(output / "model_comparison.csv", index=False)
    costs.to_csv(output / "cost_comparison.csv", index=False)
    f1 = overall.pivot(index="model", columns="setting", values="cg_f1").reindex(MODELS)
    gap = ((f1.standard - f1.category) * 100).rename("f1_drop_percentage_points")
    gap.to_csv(output / "generalization_gap.csv")
    charts = [
        (overall.pivot(index="model", columns="setting", values="cg_f1").reindex(MODELS) * 100,
         "comparison_f1", "CG F1 (%)", "Standard vs. unseen-category F1"),
        (overall.pivot(index="model", columns="setting", values="accuracy").reindex(MODELS) * 100,
         "comparison_accuracy", "Accuracy (%)", "Standard vs. unseen-category accuracy"),
        (gap.to_frame(), "comparison_gap", "F1 decrease (percentage points)", "Standard F1 minus category F1"),
        (category.pivot(index="model", columns="category", values="cg_f1").reindex(MODELS) * 100,
         "comparison_categories", "CG F1 (%)", "Two unseen product categories"),
        (costs.pivot(index="model", columns="setting", values="train_seconds").reindex(MODELS),
         "comparison_training", "Seconds", "Recorded selected-model training time*"),
        (costs.pivot(index="model", columns="setting", values="inference_ms_per_review").reindex(MODELS),
         "comparison_inference", "Milliseconds per review", "Recorded batch inference time*"),
    ]
    for table, name, ylabel, title in charts:
        ax = table.plot.bar(figsize=(9, 5), rot=0, color=["#315b8a", "#b25a24"])
        ax.set(xlabel="", ylabel=ylabel, title=title)
        if ylabel.endswith("(%)"):
            ax.set_ylim(0, 100)
        ax.figure.tight_layout()
        if name in ("comparison_training", "comparison_inference"):
            ax.figure.subplots_adjust(bottom=.19)
            ax.figure.text(.5, .025, "*Classical hardware unrecorded; DistilBERT: A100 GPU. Different workloads; not a controlled speed benchmark.", ha="center", fontsize=8)
        ax.figure.savefig(figures / f"{name}.png", dpi=150)
        plt.close(ax.figure)
    errors = pd.read_csv(output / "error_analysis.csv")
    examples = errors.sort_values("review_id").groupby(["model", "setting", "error_type"], sort=True).head(2)
    examples.drop(columns=["text_"], errors="ignore").to_csv(output / "representative_errors.csv", index=False)
    findings = ["# Comparison findings", "", "All metrics below come from the shared evaluator, using CG as the positive class.", ""]
    for model in MODELS:
        findings.append(f"- {model}: standard F1 {f1.loc[model, 'standard']:.2%}; category F1 {f1.loc[model, 'category']:.2%}; decrease {gap.loc[model]:.2f} percentage points.")
    findings += ["", "DistilBERT has the highest observed F1 in both settings. All three decline on the held-out categories. F1 differences are descriptive; McNemar's tests separately compare paired correctness within each test partition, not F1 or the cross-setting gap.",
                 "", "The category gap is descriptive: training/test composition differs between experiments. This benchmark covers original Amazon versus GPT-2-generated text, not universal fraud detection.",
                 "", "## Errors and interpretation", "",
                 "Representative errors use the first two review IDs per model/setting/FP-or-FN group; selection is deterministic, not a claim of typicality. Join IDs to local text to inspect wording. Classical category errors are dominated by missed CG reviews (false negatives).",
                 "", "Term coefficients describe associations learned by each linear model, not causal proof of authorship. Positive exported weights point toward CG; negative weights toward OR.",
                 "", "## Cost and provenance", "",
                 "Training charts compare classical final fits against transformer selected-checkpoint epochs. Tuning time is separate in cost_comparison.csv. Classical hardware was not recorded; transformer timings used an A100 and batched inference. Live CPU latency is measured separately in the demo.",
                 "", "See README and the recovery, artifact, token-length, and inference verification manifests for reproduction limitations. Original transformer length selection used standard-training text for both experiments; the retrospective per-experiment audit records whether the same choice follows from category-training text alone."]
    terms_path = ROOT / "DATA/classical_model_artifacts/test/important_tfidf_terms.csv"
    if (output / "mcnemars_test_results.csv").exists():
        paired = load_mcnemar()
        findings += ["", "## Paired error-rate comparisons", "",
                     "Continuity-corrected asymptotic McNemar tests on the reference predictions (unadjusted p-values; alpha = 0.05):", ""]
        for row in paired.itertuples(index=False):
            findings.append(f"- {row.setting}, {row.model_comparison}: chi-square {row.statistic:.3f}; p = {row.p_value:.3e}.")
        findings += ["", "These tests concern equal marginal error rates on paired test reviews. They do not establish significance of CG F1 differences, generalization gaps, or performance across repeated training runs."]
    if terms_path.exists():
        terms = pd.read_csv(terms_path)
        findings += ["", "## Highest-weight terms", ""]
        for (model, setting, label), group in terms.groupby(["model", "setting", "associated_label"]):
            findings.append(f"- {model}, {setting}, toward {label}: " + ", ".join(group.sort_values("rank").head(5).term) + ".")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/findings.md").write_text("\n".join(findings) + "\n", encoding="utf-8")
    print("Validated six runs; wrote comparison tables, six charts, representative errors, and docs/findings.md")


if __name__ == "__main__":
    main()
