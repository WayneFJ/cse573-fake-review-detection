# Comparison findings

All metrics below come from the shared evaluator, using CG as the positive class.

- Logistic Regression: standard F1 89.94%; category F1 78.41%; decrease 11.53 percentage points.
- Linear SVM: standard F1 90.04%; category F1 77.97%; decrease 12.07 percentage points.
- DistilBERT: standard F1 98.02%; category F1 97.30%; decrease 0.72 percentage points.

DistilBERT has the highest observed F1 in both settings. All three decline on the held-out categories. F1 differences are descriptive; McNemar's tests separately compare paired correctness within each test partition, not F1 or the cross-setting gap.

The category gap is descriptive: training/test composition differs between experiments. This benchmark covers original Amazon versus GPT-2-generated text, not universal fraud detection.

## Errors and interpretation

Representative errors use the first two review IDs per model/setting/FP-or-FN group; selection is deterministic, not a claim of typicality. Join IDs to local text to inspect wording. Classical category errors are dominated by missed CG reviews (false negatives).

Term coefficients describe associations learned by each linear model, not causal proof of authorship. Positive exported weights point toward CG; negative weights toward OR.

## Cost and provenance

Training charts compare classical final fits against transformer selected-checkpoint epochs. Tuning time is separate in cost_comparison.csv. Classical hardware was not recorded; transformer timings used an A100 and batched inference. Live CPU latency is measured separately in the demo.

See README and the recovery, artifact, token-length, and inference verification manifests for reproduction limitations. Original transformer length selection used standard-training text for both experiments; the retrospective per-experiment audit records whether the same choice follows from category-training text alone.

## Paired error-rate comparisons

Continuity-corrected asymptotic McNemar tests on the reference predictions (unadjusted p-values; alpha = 0.05):

- standard, DistilBERT vs Logistic Regression: chi-square 381.859; p = 4.901e-85.
- standard, DistilBERT vs Linear SVM: chi-square 372.213; p = 6.170e-83.
- category, DistilBERT vs Logistic Regression: chi-square 1000.804; p = 1.201e-219.
- category, DistilBERT vs Linear SVM: chi-square 1016.494; p = 4.668e-223.

These tests concern equal marginal error rates on paired test reviews. They do not establish significance of CG F1 differences, generalization gaps, or performance across repeated training runs.

## Highest-weight terms

- Linear SVM, category, toward CG: reason, wide, couple, problem, admit.
- Linear SVM, category, toward OR: end, far, really, quite, actually.
- Linear SVM, standard, toward CG: reason gave, downside, admit, did need, problem really.
- Linear SVM, standard, toward OR: instead, hasn, plus, maybe, far.
- Logistic Regression, category, toward CG: wide, reason, problem, couple, admit.
- Logistic Regression, category, toward OR: end, far, actually, quite, really.
- Logistic Regression, standard, toward CG: reason gave, admit, couple, downside, problem really.
- Logistic Regression, standard, toward OR: instead, end, plus, far, hasn.
