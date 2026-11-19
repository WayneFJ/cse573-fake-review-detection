# Cross-Category Fake Review Detection Using Classical and Transformer Models

**ASU CSE 573 · Group 21 · Project 11**  
**Group members:** Chuyu Chen, Duy Tran, FengZhang Tang, Youyu Chen, Wayne Johnson

## Abstract

We compare Logistic Regression, linear Support Vector Machine, and fine-tuned DistilBERT for distinguishing original Amazon reviews from GPT-2-generated reviews. After removing duplicate review text, the dataset contains 40,412 reviews across ten product categories. We evaluate each model under a stratified random split and a category-held-out split that reserves Electronics and Toys/Games for testing. DistilBERT achieves CG F1 scores of 98.02% and 97.30%, respectively, compared with 89.94% and 78.41% for Logistic Regression and 90.04% and 77.97% for linear SVM. The classical models’ main weakness on held-out categories is reduced recall for generated reviews. A local Streamlit application supports inference with all three models and presents the saved evaluation results. These findings apply to this dataset and category assignment; they do not establish general detection of deceptive reviews or text from other generators. We document preprocessing provenance, hardware differences, and a one-review discrepancy in the recovered category SVM artifact.

## Introduction

Online product reviews can influence purchase decisions, so generated review text is a useful classification problem. A random train/test split may allow a classifier to rely on vocabulary associated with product categories it has already seen. Holding out whole categories provides a more demanding test of transfer to different product topics.

The project tests whether review classifiers continue to work when the product categories at test time differ from those used in training. It compares two inexpensive text baselines with a pretrained transformer, using the same saved partitions and a common evaluator. The contribution is the controlled comparison, category-held-out analysis, reproducible outputs, and working local interface; the model architectures themselves are established methods.

## Problem Statement

**Task:** Given one review’s text, predict `OR` (original review) or `CG` (computer-generated review). In evaluation and the common inference output, `OR = 0` and `CG = 1`. CG is the positive class. The input is text alone; product category and rating are not prediction features.

The dataset’s “original” label does not independently prove honesty, and its “generated” label does not prove fraudulent intent. The software identifies patterns associated with this benchmark’s two sources of text. It does not investigate reviewer identities, purchase records, coordinated campaigns, or factual truth.

The experiments answer three questions:

1. How do the three models compare when training and testing draw from the same pool of categories?
2. How much does performance change when the test categories are excluded from training and validation?
3. What do error counts, individual examples, important terms, and recorded computation times reveal about their practical tradeoffs?

## Related Works

| Source | Relevant idea | Relationship to this project |
|---|---|---|
| Salminen et al. (2022), [creating and detecting fake reviews](https://doi.org/10.1016/j.jretconser.2021.102771) | Studies generated product reviews and their detection, including GPT-2 generation. | Provides the research background for the original/generated review dataset. Our exact counts and partitions come from the downloaded CSV and repository scripts, not the paper’s headline totals. |
| Joachims (1998), [SVM text categorization](https://www.cs.cornell.edu/people/tj/publications/joachims_98a.pdf) | Establishes SVMs as a method for classification with large text feature sets. | Motivates a linear SVM baseline over TF-IDF features. We use scikit-learn’s implementation, not the paper’s experimental setup. |
| Devlin et al. (2019), [BERT](https://aclanthology.org/N19-1423/) | Learns contextual text representations through pretraining, followed by task-specific fine-tuning. | Background for the transformer approach. This project fine-tunes DistilBERT rather than training BERT from scratch. |
| Sanh et al. (2019), [DistilBERT](https://arxiv.org/abs/1910.01108) | Uses knowledge distillation to obtain a smaller pretrained language model. | Supplies the model family used for the transformer experiment. Published speed and size comparisons are not measurements from our hardware. |
| Gulrajani and Lopez-Paz (2020), [domain generalization and model selection](https://arxiv.org/abs/2007.01434) | Examines prediction on unseen distributions and the importance of a stated model-selection procedure. | Supports separating training, validation, and held-out domains. Our study uses a fixed category split; it does not implement their DomainBed benchmark or specialized domain-generalization algorithms. |

The proposal also drew on Gupta et al.’s review of fake-review detection, Salton and Buckley’s work on term weighting, and Mohawesh et al.’s transformer/LSTM review classifier. These place the project within the progression from weighted word features to contextual neural models. RoBERTa, described by Liu et al., and LSTM-based methods provide related-work context; they are not additional models evaluated in this project. These sources are retained in the references below.

Salminen et al.’s original experiments included NBSVM and fine-tuned RoBERTa with an 80/20 split. Our study instead compares LR, linear SVM, and DistilBERT under a standard 70/15/15 split and a separate category-held-out experiment. Its contribution is that comparison and transfer analysis, rather than reproducing the original paper’s model scores.

## System Architecture & Algorithms

The repository separates executable code, data and model artifacts, and evaluation outputs into `CODE`, `DATA`, and `EVALUATIONS`. Documentation and dependency configuration remain at the root or in `docs`.

```mermaid
flowchart TD
    A[Local review CSV] --> B[Validate rows and assign stable review IDs]
    B --> C[Remove duplicate text and save partitions]
    C --> D[Standard experiment]
    C --> E[Category-held-out experiment]
    D --> F[Train and select LR, SVM, DistilBERT]
    E --> F
    F --> G[Saved model artifacts]
    F --> H[Reference test predictions]
    H --> I[Validate IDs and labels; evaluate six runs]
    I --> J[Tables, charts, errors, comparison findings]
    G --> K[Common local inference interface]
    K --> L[Streamlit: Try a review]
    J --> M[Streamlit: Explore results]
    A -. optional error text lookup .-> M
```

| Component | Responsibility | Main files |
|---|---|---|
| Data inspection and preparation | Check data, deduplicate, preserve IDs, and save deterministic partitions | `CODE/src/inspect_data.py`, `prepare_data.py` |
| Classical training and recovery | Validation search or recovery of selected configurations; predictions, timing, terms | `CODE/src/train_classical.py` |
| Transformer training | Training-only token analysis, validation search, checkpoints, probabilities, metadata | `CODE/src/train_distilbert.py`, `CODE/scripts/sol/` |
| Shared evaluation | Require complete, aligned predictions; calculate metrics and error records | `CODE/src/evaluate.py` |
| Comparison | Validate six result rows and held-out categories; generate comparison tables and figures | `CODE/src/compare_results.py` |
| Inference | Load a selected artifact locally and predict one review with consistent labels and score meanings | `CODE/src/predict.py` |
| Demo | Display live predictions and saved experimental evidence | `CODE/demo/app.py` |
| Artifact setup and checks | Validate checkpoint ZIP paths, hashes, loading, token limits, and prediction compatibility | `CODE/scripts/setup_models.py`, `verify_models.py` |
| Regression checks | Saved splits, invalid predictions, score orientation, artifact errors, and app controls | `CODE/tests/` |

Training and evaluation are separate from live inference. Opening the app does not train a model or regenerate the benchmark. Live predictions need the saved artifacts; raw reviews are additionally needed for reproduction and for viewing error text.

### Logistic Regression and linear SVM

Both classical classifiers use a scikit-learn pipeline combining TF-IDF and a linear classifier. TF-IDF uses lowercase text, English stop-word removal, sublinear term frequency, and at most 25,000 features. Unigrams represent individual tokens; bigrams add adjacent token pairs. `min_df` discards terms appearing in fewer than the specified number of training documents. `C` controls regularization strength; smaller values apply stronger regularization.

The validation grid is two n-gram ranges, `(1,1)` and `(1,2)`; two `min_df` values, 3 and 5; and three `C` values, 0.1, 1, and 10. That is **12 candidates per model per experiment, 48 candidate fits total**. Selection uses validation CG F1. The selected pipelines are fit on training data only, not training plus validation. Both classifiers use `max_iter=1000` and `random_state=42`.

| Model | Experiment | N-grams | min_df | C | Selected validation CG F1 |
|---|---|---|---:|---:|---:|
| Logistic Regression | Standard | 1–2 | 3 | 10 | 89.955% |
| Linear SVM | Standard | 1–2 | 3 | 1 | 89.827% |
| Logistic Regression | Category | 1–2 | 5 | 1 | 76.343% |
| Linear SVM | Category | 1–2 | 5 | 0.1 | 75.501% |

The earlier presentation showed `min_df=3` as the planned feature-filter setting. The completed validation search selected 3 for the standard models and 5 for the category models, while retaining the 25,000-feature cap. These are the final validation-selected settings.

Logistic Regression models a probability through a linear score and logistic function. Linear SVM learns a separating boundary and returns a signed distance-like decision margin. The implementation orients both outputs toward CG by checking the fitted class order. In particular, a positive SVM margin displayed by the app means CG; it is **not** a probability.

The original four classical weight files were unavailable locally. Recovery refits the recorded configurations without repeating tuning and compares every test label with the reference predictions. The resulting category SVM discrepancy is documented in the evaluation section; it does not replace the benchmark rows below.

### DistilBERT

Each experiment independently fine-tunes `distilbert-base-uncased` for two-label sequence classification. The validation search tries learning rates `2e-5`, `3e-5`, and `5e-5`, with three epochs per candidate. Checkpoint selection uses validation CG F1, with validation accuracy as a tie-breaker. This is three learning-rate runs per experiment, not nine independently initialized runs.

| Setting | Value |
|---|---|
| Selected learning rate | Standard: `5e-5`; category: `2e-5` |
| Selected epoch | 3 in both experiments |
| Selected validation CG F1 | Standard: 97.963%; category: 97.950% |
| Training / evaluation batch size | 32 / 128 |
| Optimizer | AdamW, weight decay 0.01 |
| Schedule | Linear learning-rate schedule; warmup ratio 0.06 |
| Gradient clipping | Maximum norm 1.0 |
| Seed | 123 |
| Maximum sequence length | 416 tokens, including tokenizer special tokens |
| Original training precision | BF16 on an NVIDIA A100-SXM4-80GB |
| Live demo inference | CPU, float32, saved local tokenizer and checkpoint |

The token-length rule takes the training-text 99th percentile, rounds up to a multiple of 32, and caps the result at 512. A review exceeding the selected length is truncated. Separate training-only analysis gives 416 in both experiments; the corresponding training truncation rates are approximately 0.513% and 0.521%. The checkpoint returns two logits; softmax class 1 is the CG probability. The saved label configuration is checked before inference.

## Datasets: Descriptions, Sizes and Preprocessing Steps

The local input is the [Mexwell Fake Reviews Dataset on Kaggle](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset), stored as `DATA/raw/fake_reviews.csv`. It contains `category`, `rating`, `label`, and `text_` columns. Ratings range from 1 to 5. IDs refer to original row positions in the source CSV. The original paper describes a 40,000-review benchmark; the Kaggle version used here contains 40,432 rows before cleaning.

### Cleaning and feature preparation

1. Assign a zero-based `review_id` before filtering or deduplication.
2. Check required fields and labels. The audited input has no missing or blank review texts.
3. Remove exact duplicate review text, retaining its first occurrence. This removes 20 rows: 40,432 input rows become 40,412 reviews. This is exact-text deduplication, not a near-duplicate or semantic similarity check.
4. Save split IDs with seed 123. All models use these saved IDs; none creates its own test partition.
5. Fit TF-IDF on the applicable training partition only. DistilBERT uses its pretrained uncased tokenizer and the configured maximum length; it does not use the TF-IDF stop-word filter.

Before deduplication, OR and CG each have 20,216 rows. After deduplication, there are **20,215 OR and 20,197 CG** reviews. Rating is retained in the dataset but not used to train the classifiers. There is no stemming, manual rewriting, oversampling, or added synthetic training data in this pipeline.

| Category | OR | CG | Total | Category experiment role |
| --- | --- | --- | --- | --- |
| Books_5 | 2185 | 2184 | 4369 | Training |
| Clothing_Shoes_and_Jewelry_5 | 1924 | 1921 | 3845 | Training |
| Electronics_5 | 1994 | 1994 | 3988 | Test |
| Home_and_Kitchen_5 | 2028 | 2027 | 4055 | Training |
| Kindle_Store_5 | 2365 | 2362 | 4727 | Training |
| Movies_and_TV_5 | 1794 | 1791 | 3585 | Training |
| Pet_Supplies_5 | 2126 | 2125 | 4251 | Validation |
| Sports_and_Outdoors_5 | 1973 | 1970 | 3943 | Training |
| Tools_and_Home_Improvement_5 | 1929 | 1929 | 3858 | Training |
| Toys_and_Games_5 | 1897 | 1894 | 3791 | Test |

### Standard experiment

The standard experiment uses a label-stratified 70% training / 15% validation / 15% test split across the ten categories. Stratification preserves the label balance approximately; it is not a category-held-out design.

### Category-held-out experiment

Seven entire categories are used for training: Books, Clothing/Shoes/Jewelry, Home/Kitchen, Kindle Store, Movies/TV, Sports/Outdoors, and Tools/Home Improvement. Pet Supplies is used only for validation. Electronics and Toys/Games are used only for testing. The category counts determine the partition sizes; these are not another 70/15/15 split.

| Experiment | Partition | Total | OR | CG |
| --- | --- | --- | --- | --- |
| standard | train | 28,288 | 14,150 | 14,138 |
| standard | val | 6,062 | 3,032 | 3,030 |
| standard | test | 6,062 | 3,033 | 3,029 |
| category | train | 28,382 | 14,198 | 14,184 |
| category | val | 4,251 | 2,126 | 2,125 |
| category | test | 7,779 | 3,891 | 3,888 |

Within each experiment, training, validation, and test IDs are disjoint. The two experiments deliberately reuse the same underlying dataset, so overlap between a standard partition and a category partition is expected. The original shared token-length selection is discussed in the evaluation limitations.

## Evaluations: Metrics, Experiments and Findings

### Metric definitions and validation

For CG as positive: TP is a generated review correctly classified CG; FN is a generated review classified OR; FP is an original review classified CG; TN is an original review correctly classified OR.

- **Accuracy** = `(TP + TN) / total`: fraction of all reviews classified correctly.
- **CG precision** = `TP / (TP + FP)`: fraction of CG predictions that are generated reviews.
- **CG recall** = `TP / (TP + FN)`: fraction of generated reviews detected.
- **CG F1** = `2TP / (2TP + FP + FN)`: balances precision and recall.

The evaluator checks unique IDs, exact membership in the saved test partition, and agreement of true labels with the local dataset. All three models use the same 6,062 standard-test reviews and the same 7,779 category-test reviews. Missing or invalid runs must fail validation rather than produce a partial final comparison. The classical prediction files each contain two model columns, so four input CSVs represent six model/experiment runs.

The following tables show **percentages**, rounded to two decimal places. Source CSVs store fractions with higher precision. CG F1 is neither macro F1 nor weighted F1.

CG is the positive class because detecting generated reviews is the task of interest. The cleaned benchmark is nearly balanced, with 20,197 CG and 20,215 OR reviews; it is not an evaluation of an imbalanced deployment. Precision, recall, and F1 are reported for CG, while accuracy and confusion matrices retain information about both classes. Precision measured on this benchmark does not establish the precision expected in a deployment with a different class distribution.

| Model | Experiment | Accuracy (%) | CG precision (%) | CG recall (%) | CG F1 (%) |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | standard | 89.99 | 90.31 | 89.57 | 89.94 |
| Linear SVM | standard | 90.07 | 90.28 | 89.80 | 90.04 |
| Logistic Regression | category | 81.37 | 93.20 | 67.67 | 78.41 |
| Linear SVM | category | 81.13 | 93.59 | 66.82 | 77.97 |
| DistilBERT | standard | 98.00 | 97.12 | 98.94 | 98.02 |
| DistilBERT | category | 97.26 | 95.90 | 98.74 | 97.30 |

### Main findings

DistilBERT has the highest accuracy and CG F1 in both experiments. On the standard split, LR and SVM are close: their CG F1 scores differ by about 0.10 percentage points. On the category split, LR is slightly ahead of SVM, while DistilBERT leads LR by **18.89 F1 percentage points** and SVM by **19.33 points**.

Define the generalization gap as **standard CG F1 minus category CG F1**, expressed in percentage points:

| Model | F1 decrease |
|---|---:|
| Logistic Regression | 11.53 percentage points |
| Linear SVM | 12.07 percentage points |
| DistilBERT | 0.72 percentage points |

This comparison describes two separately trained models evaluated on different test sets. It is not a paired before/after measurement on identical examples, and it does not isolate category shift as the only possible cause. No repeated-seed confidence intervals or significance tests of the F1 gap were computed. Paired error-rate tests within each setting are reported below.

### Paired error-rate comparisons (McNemar)

McNemar's test compares whether two classifiers have equal marginal error rates when evaluated on the same reviews. The added evaluation compares DistilBERT with LR and SVM separately in each setting, using the original reference predictions aligned by review ID. It uses the asymptotic chi-square test with continuity correction (`exact=False`, `correction=True`), as documented by [statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html).

| Setting | Baseline | Baseline correct / DistilBERT wrong | Baseline wrong / DistilBERT correct | Chi-square | Unadjusted p-value |
|---|---|---:|---:|---:|---:|
| Standard | Logistic Regression | 65 | 551 | 381.859 | 4.901e-85 |
| Standard | Linear SVM | 69 | 550 | 372.213 | 6.170e-83 |
| Category | Logistic Regression | 144 | 1,380 | 1000.804 | 1.201e-219 |
| Category | Linear SVM | 146 | 1,401 | 1016.494 | 4.668e-223 |

All four comparisons reject equal marginal error rates at alpha = 0.05. The discordant counts favor DistilBERT: it correctly classifies substantially more reviews missed by each baseline than the reverse. The exported p-values are unadjusted; all four also fall below a Bonferroni threshold of 0.0125 for these four comparisons. These results concern paired correctness on the fixed test sets, not statistical significance of CG F1 differences or of the standard-minus-category F1 gap. They do not measure variation across training seeds or category assignments. Source: [mcnemars_test_results.csv](../EVALUATIONS/metrics/mcnemars_test_results.csv).

### Held-out category results

| Model | Category | Reviews | Accuracy (%) | CG precision (%) | CG recall (%) | CG F1 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | Electronics_5 | 3,988 | 82.47 | 94.44 | 69.01 | 79.75 |
| Linear SVM | Electronics_5 | 3,988 | 82.55 | 94.76 | 68.91 | 79.79 |
| Logistic Regression | Toys_and_Games_5 | 3,791 | 80.22 | 91.87 | 66.26 | 76.99 |
| Linear SVM | Toys_and_Games_5 | 3,791 | 79.64 | 92.31 | 64.63 | 76.02 |
| DistilBERT | Electronics_5 | 3,988 | 97.62 | 96.38 | 98.95 | 97.65 |
| DistilBERT | Toys_and_Games_5 | 3,791 | 96.89 | 95.40 | 98.52 | 96.94 |

All three models perform better on Electronics than Toys/Games in this split. DistilBERT remains strongest on both. The classical models maintain high precision but miss many CG reviews: category recall is only 67.67% for LR and 66.82% for SVM. Thus, their primary failure is accepting generated reviews as original, not indiscriminately labeling original reviews as generated. The data does not establish why Toys/Games is harder; a claim about language style or product vocabulary would require additional analysis.

### Confusion counts

| Model | Experiment | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | standard | 2,742 | 291 | 316 | 2,713 |
| Linear SVM | standard | 2,740 | 293 | 309 | 2,720 |
| Logistic Regression | category | 3,699 | 192 | 1,257 | 2,631 |
| Linear SVM | category | 3,713 | 178 | 1,290 | 2,598 |
| DistilBERT | standard | 2,944 | 89 | 32 | 2,997 |
| DistilBERT | category | 3,727 | 164 | 49 | 3,839 |

The category LR and SVM miss 1,257 and 1,290 generated reviews, respectively, compared with 49 for DistilBERT. DistilBERT’s category false positives (164) exceed its false negatives (49), so its remaining mistakes have a different balance. These counts are more informative than accuracy alone when explaining which kind of error a user would encounter.

### Error records and examples

The full error table contains **4,460 model-specific error records across all six runs**. This is not 4,460 unique reviews: one review may be misclassified by multiple models or experiments. The shareable table contains IDs, categories, true and predicted labels, error type, and scores when available. Review text is joined locally for inspection and is not included in the current tracked error export.

Representative examples are selected by ID within model/experiment/error groups, not by searching for unusually persuasive examples. They illustrate individual failures; they are not a random sample or an estimate of error prevalence.

| Review ID | Experiment | Observed error | What it can demonstrate |
|---:|---|---|---|
| 27 | Standard | LR and SVM label a CG Home/Kitchen review as OR | A shared classical false negative |
| 41 | Standard | DistilBERT labels a CG Home/Kitchen review as OR; recorded CG score 0.000269 | A highly confident prediction can still be wrong |
| 90 | Standard | All three classify an OR Home/Kitchen review as CG; DistilBERT CG score 0.996116 | Shared mistakes and the limits of confidence |

Additional category examples are recorded in [representative_errors.csv](../EVALUATIONS/metrics/representative_errors.csv), with local text available through `Explore results`. Classical reference files do not contain comparable CG probabilities, so missing scores remain missing rather than being reconstructed from different recovered artifacts.

### Classical term interpretation

The export contains the 20 strongest OR-associated and 20 strongest CG-associated terms for each of four pipelines, **160 rows total**. Coefficient direction is derived from the actual fitted class order. These are global model weights, not explanations of an individual prediction.

| Pipeline | Examples associated with CG | Examples associated with OR |
|---|---|---|
| Standard LR | `reason gave`, `admit`, `couple`, `downside`, `problem really` | `instead`, `end`, `plus`, `far`, `hasn` |
| Standard SVM | `reason gave`, `downside`, `admit`, `did need`, `problem really` | `instead`, `hasn`, `plus`, `maybe`, `far` |
| Category LR | `wide`, `reason`, `problem`, `couple`, `admit` | `end`, `far`, `actually`, `quite`, `really` |
| Category SVM | `reason`, `wide`, `couple`, `problem`, `admit` | `end`, `far`, `really`, `quite`, `actually` |

These terms reflect the training sample, tokenization, and fitted model. For example, `hasn` is a tokenizer fragment, not a meaningful standalone fraud rule. The classical models’ reliance on weighted word patterns is consistent with sensitivity to changing vocabulary, but these lists do not prove the cause of the category performance drop. No transformer attention explanation or attribution analysis has been performed.

### Training and inference costs

| Model | Experiment | Selected training (s) | Tuning (s) | Test inference (s) | Batch-derived ms/review |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | standard | 7.358 | 51.786 | 0.997 | 0.164 |
| Linear SVM | standard | 7.364 | 69.974 | 0.820 | 0.135 |
| Logistic Regression | category | 6.588 | 63.756 | 0.890 | 0.114 |
| Linear SVM | category | 5.770 | 56.175 | 0.942 | 0.121 |
| DistilBERT | standard | 96.061 | 303.526 | 1.144 | 0.189 |
| DistilBERT | category | 96.689 | 297.489 | 1.186 | 0.153 |

Training and tuning times are **seconds**. Test inference time covers the recorded test batch; milliseconds per review is batch time divided by test count. It is not a measured interactive response time.

The classical training column measures the final pipeline fit; its tuning column sums candidate fit times. Transformer training measures the selected configuration’s training epochs, while its tuning time includes validation and other overhead across candidates.

Classical hardware was not recorded. Transformer training and recorded batch inference used an NVIDIA A100-SXM4-80GB. Consequently, these timings describe the supplied runs and do not establish a controlled CPU-versus-GPU speed ranking or monetary cost. The app’s local CPU timer is a separate measurement around preprocessing and prediction, excluding model loading. No paid inference API is required for the app.

### Artifact recovery and numerical compatibility

The recovered standard LR, standard SVM, and category LR reproduce every committed reference label. The recovered category SVM differs on **review 11076**, one of 7,779 category-test reviews: recovered OR versus reference CG. Its OR-oriented decision value is about `6.89326705e-06`, very close to the boundary. Its validation CG F1 matches the recorded value. Numerical differences are a plausible explanation, but the original library versions and hardware are unavailable, so the cause is not proven.

The recovery manifest records this discrepancy. Benchmark tables retain the original reference predictions; live predictions use the recovered pipeline.

Transformer compatibility was checked on a fixed sample: the two lowest test IDs per category and true-label group, giving 40 standard examples and eight category examples. All sampled labels match. The largest absolute CG-probability differences are approximately **0.01508** and **0.00006288**, respectively, within the documented absolute tolerance of **0.02**. Local float32 CPU inference differs from the original A100 BF16 environment. This is a sample compatibility check, not proof that all test probabilities or labels are identical.

### Original token-length selection

The original transformer code selected 416 from standard-training text and reused it for the category experiment. Those source reviews included **5,400 category-test** and **2,992 category-validation** examples. That exposed held-out text lengths during preprocessing selection, even though these reviews were not used as category-training examples.

Retrospective application of the same percentile/rounding/cap rule to each experiment’s training partition independently selects **416 for both**. The standard training p99 is 390.13 tokens; category training p99 is 390. Thus the checkpoints’ selected lengths do not need to change under the corrected rule, and no replacement result was chosen by test performance. The current training code uses each experiment’s own training texts. The original provenance remains a limitation; the retrospective agreement does not undo the original exposure to held-out text lengths.

### Study limitations

- The dataset represents one source of original reviews and one generator family. No result here establishes detection of newer generators, human-written deceptive reviews, other languages, or other platforms.
- Exact-text duplicates were removed, but near-duplicate similarity and product/reviewer-level overlap were not audited as grouping constraints.
- One seed and one category assignment were evaluated. McNemar tests compare model error rates within each fixed test partition; no repeated-seed uncertainty or leave-one-category-out study is available.
- No probability calibration study was performed. A probability-looking output is not a verified real-world likelihood of deception; SVM margins are not probabilities at all.
- The category experiment uses different validation and test categories. Its lower classical scores may reflect several distribution differences, not a single demonstrated causal mechanism.
- Historical timing measurements have different hardware and measurement scopes. Interactive CPU latency cannot be inferred from GPU batch averages.

The verified local runtime is Python 3.12.10 AMD64 on Windows with pinned dependencies in `requirements.txt`. Original transformer metadata records Python 3.11.18, PyTorch 2.15.0+cu132, CUDA 13.2, and Transformers 4.57.6.

## UI / Visualization Interface Designs

### Try a review

The user enters review text, chooses standard or category-held-out training, selects available models, and explicitly presses **Predict**. Standard is the default experiment, and all available models are initially selected. The interface presents each selected model’s label, correctly named score, and inference time side by side. A downloadable table contains prediction results rather than the submitted review text.

Models are cached across ordinary Streamlit reruns. Typing or changing controls does not independently start prediction. Blank input produces a useful message. Missing artifacts are shown as unavailable, and loading or prediction failures are displayed. DistilBERT reports input truncation. The benchmark’s original-versus-GPT-2 scope is visible to prevent interpreting the result as proof of fraud.

The experiment selector changes which trained checkpoint is used. It does not tell the classifier the input review’s product category. The app does not need the raw CSV for live prediction, does not train during use, and loads transformer assets locally without a network fallback.

### Explore results

The second view presents the verified six-run table, standard/category accuracy and F1 charts, generalization gaps, separate held-out category results, confusion matrices, and cost measurements with context. Error examples show text only when the local raw dataset is available. The display distinguishes frozen reference results from live predictions made by the recovered demo artifacts.

Native Streamlit controls keep the interface straightforward: readable labels, explicit submission, tables for exact values, and charts for comparison. There is no account system, database, remote inference endpoint, or public deployment in the delivered scope.

### Visualizations

| Figure | File under `EVALUATIONS/figures/` | Content |
|---|---|---|
| Main F1 comparison | `comparison_f1.png` | Three model families, two experiments, CG-positive F1 |
| Accuracy comparison | `comparison_accuracy.png` | Same tests within each experiment; percentage scale |
| F1 gap | `comparison_gap.png` | Standard minus category, in percentage points |
| Held-out categories | `comparison_categories.png` | Electronics and Toys/Games, not all ten categories |
| Training cost | `comparison_training.png` | Final classical fit versus selected transformer configuration; hardware differs |
| Inference cost | `comparison_inference.png` | Recorded batch-derived ms/review, not live CPU latency |
| Confusion matrix | `distilbert_category_confusion_matrix.png` or a classical category matrix | True versus predicted labels, count units, meaning of FP/FN |

## Division of Work and Team Members’ Contributions

Primary responsibilities from the implementation plan and their corresponding work products:

| Member | Primary responsibility | Work products |
|---|---|---|
| Chuyu Chen | Data preparation and saved partitions | Inspection/preparation scripts, split files, split tests |
| Duy Tran | TF-IDF Logistic Regression and linear SVM | Classical trainer, validation search, selected parameters, reference predictions, timings |
| FengZhang Tang | DistilBERT experiments and model handoff | Transformer trainer, SOL scripts, checkpoints, prediction files, run metadata |
| Youyu Chen | Shared evaluation and error analysis | Evaluator, six-run metrics, per-category metrics, confusion matrices, error records |
| Wayne Johnson | Model comparison, inference integration, demo, reproducibility, and documentation | Comparison and inference modules, Streamlit app, setup/verification scripts, recovery checks, README, findings |

### Project plan and deadlines

The project proceeds from data preparation and saved splits, through classical and transformer training, to shared evaluation, comparison, and demo integration. The code and reference results for these stages are available. The remaining deliverables are the demo slides and final report.

| Deliverable | Team deadline | Remaining work |
|---|---|---|
| Live demo | November 30, 2026 | Assemble slides from the completed results and interface; rehearse the demo |
| Final report | December 9, 2026 | Write the report from the methods, evaluations, and contributions |

These dates come from the team’s project note.

The implementation plan and presentation used the following target windows. They describe the planned schedule, not verified completion dates.

| Target | Milestone |
|---|---|
| October 15–19 | Clean data and save both experimental splits |
| October 16–22 | Build evaluation, comparison, and demo foundations |
| October 19–25 | Train classical and transformer models |
| October 23–27 | Complete initial evaluation, errors, and comparison charts |
| October 28–November 18 | Course presentation window |
| By November 22 | Finish integration and test the live demo |
| November 23–December 2 | Course demo window; team demo scheduled for November 30 |
| December 3–8 | Finalize report, figures, references, and reproducibility checks |
| December 9 | Final report due |

## Conclusions

For these saved partitions, DistilBERT gives the strongest classification results and the smallest difference between standard and category-held-out CG F1. LR and SVM remain useful, simple baselines, but lose substantial recall for generated reviews on unseen categories. The local demo makes those differences inspectable and supports genuine predictions with saved models.

The study supports choosing DistilBERT for accuracy on this benchmark. It does not establish universal superiority under equal compute budgets, reliable detection of fraud, or robustness to every unseen category or generator.

## References

1. J. Salminen, C. Kandpal, A. M. Kamel, S.-g. Jung, and B. J. Jansen. “Creating and detecting fake reviews of online products.” *Journal of Retailing and Consumer Services*, 64, 102771, 2022. [DOI](https://doi.org/10.1016/j.jretconser.2021.102771).
2. Mexwell. *Fake Reviews Dataset*. Kaggle distribution used by this repository. [Dataset page](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset).
3. T. Joachims. “Text Categorization with Support Vector Machines: Learning with Many Relevant Features.” *European Conference on Machine Learning*, 1998, pp. 137–142. [Author-hosted paper](https://www.cs.cornell.edu/people/tj/publications/joachims_98a.pdf).
4. J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova. “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.” *NAACL-HLT*, 2019, pp. 4171–4186. [ACL Anthology](https://aclanthology.org/N19-1423/).
5. V. Sanh, L. Debut, J. Chaumond, and T. Wolf. “DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.” 2019. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108).
6. I. Gulrajani and D. Lopez-Paz. “In Search of Lost Domain Generalization.” 2020 preprint. [arXiv:2007.01434](https://arxiv.org/abs/2007.01434).
7. R. Gupta, V. Jindal, and I. Kashyap. “Recent state-of-the-art of fake review detection: A comprehensive review.” *The Knowledge Engineering Review*, 39, e8, 2024. [DOI](https://doi.org/10.1017/S0269888924000067).
8. G. Salton and C. Buckley. “Term-weighting approaches in automatic text retrieval.” *Information Processing & Management*, 24(5), pp. 513–523, 1988. [DOI](https://doi.org/10.1016/0306-4573(88)90021-0).
9. R. Mohawesh, H. B. Salameh, Y. Jararweh, M. Alkhalaileh, and S. Maqsood. “Fake review detection using transformer-based enhanced LSTM and RoBERTa.” *International Journal of Cognitive Computing in Engineering*, 5, pp. 250–258, 2024. [DOI](https://doi.org/10.1016/j.ijcce.2024.06.001).
10. Y. Liu et al. “RoBERTa: A Robustly Optimized BERT Pretraining Approach.” 2019. [arXiv:1907.11692](https://arxiv.org/abs/1907.11692).
