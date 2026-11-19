# Cross-Category Fake Review Detection

ASU CSE 573 · Group 21

This project compares TF-IDF with Logistic Regression, TF-IDF with linear SVM, and fine-tuned DistilBERT on original Amazon reviews and GPT-2-generated reviews. It measures classification performance on a standard random split and on product categories excluded from training. A local Streamlit app lets users try the trained models and explore the experimental results.

## Contents

- [Run the demo](#run-the-demo)
- [Project findings](docs/project-findings.md)
- [Project scope](#project-scope)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Dataset and experiments](#dataset-and-experiments)
- [Models and inference interface](#models-and-inference-interface)
- [Results and output formats](#results-and-output-formats)
- [Reproduce the experiments](#reproduce-the-experiments)
- [Tests and artifact verification](#tests-and-artifact-verification)
- [Reproduction limits](#reproduction-limits)
- [Troubleshooting](#troubleshooting)
- [Team and contributions](#team-and-contributions)

## Run the demo

**Already set up?** From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run CODE/demo/app.py
```

Open the local URL printed in the terminal, normally **http://127.0.0.1:8501**. Stop the server with `Ctrl+C`. The app runs on CPU; no GPU or API key is required.

### First-time setup

The repository includes code, split IDs, predictions, metrics, and charts. **The raw dataset and trained model weights are not included in Git.** Complete the following steps to run all three models.

**1. Clone the repository and install dependencies.**

```powershell
git clone https://github.com/WayneFJ/cse573-fake-review-detection.git
cd cse573-fake-review-detection
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The demo is included in `main`. Access to the repository requires the appropriate GitHub permissions.

The verified local environment is **Python 3.12.10, Windows AMD64**. Use an interpreter architecture supported by the pinned packages; an ARM-based computer does not necessarily run an ARM Python interpreter. On Linux/macOS, create the environment with `python3.12 -m venv .venv` and substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`. Those platforms have not been separately verified for the demo.

**2. Download the dataset.**

Download the [Mexwell Fake Reviews Dataset](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset), extract the CSV, and save it as:

```text
DATA/raw/fake_reviews.csv
```

Preserve its row order and contents. The expected columns are `category,rating,label,text_`, with 40,432 rows. The dataset is needed to recover the classical models; afterward, live predictions do not require it.

**3. Recover the four classical pipelines.**

```powershell
.\.venv\Scripts\python.exe CODE/src/train_classical.py --recover
```

This fits the four previously selected configurations on their saved training partitions and compares their predictions with the reference CSVs. It does not repeat the parameter search or replace benchmark predictions.

Strict recovery stops if any labels differ. The verified environment produces one documented difference in the category SVM. To create the demo artifacts with differences recorded explicitly, run:

```powershell
.\.venv\Scripts\python.exe CODE/src/train_classical.py --recover --allow-prediction-drift
```

Check `DATA/classical_model_artifacts/test/recovery_manifest.json` afterward. The documented difference is review **11076**; investigate additional differences before treating the recovered artifacts as equivalent. See [reproduction limits](#reproduction-limits) for the details.

**4. Install the trained DistilBERT checkpoints.**

Download [distilbert_models.zip](https://drive.google.com/file/d/1LslvdgwC4s97uyqjSQSyQocYM7XizB7L/view), provided with the DistilBERT contribution. If access is restricted, request access from the file owner. With the ZIP in your Downloads folder:

```powershell
.\.venv\Scripts\python.exe CODE/scripts/setup_models.py "$env:USERPROFILE\Downloads\distilbert_models.zip"
```

The installer checks archive paths and contents, refuses to overwrite different existing files, installs both checkpoint folders under `DATA/models/`, and records SHA-256 hashes. Each checkpoint includes its tokenizer and inference configuration. Use the fine-tuned checkpoints from this project, not the untrained classification head of the base model.

**5. Launch the app.**

Use the command at the top of this section. The first prediction loads the selected models; subsequent predictions reuse them. Setup requires internet access for downloads, but inference works offline once dependencies and model files are installed.

### What the app shows

| View | Purpose | Output |
|---|---|---|
| **Try a review** | Paste new review text, select the training experiment and models, then click **Predict**. | Each model's OR/CG label, CG-oriented score, CPU inference time, and a downloadable prediction table. |
| **Explore results** | Inspect the saved six-run benchmark. | Accuracy/F1 charts, category results, confusion matrices, cost tables, error examples, and interpretation notes. |

`OR` means original human-written review; `CG` means computer-generated review. Logistic Regression and DistilBERT return CG probabilities. The SVM returns a signed margin: positive points toward CG, negative toward OR. **An SVM margin is not a probability and cannot be compared numerically with the other models' probabilities.**

The experiment selector chooses separately trained standard or category-held-out models. It does not supply a product category as an input feature. DistilBERT uses the saved 416-token limit and reports when a review is truncated. Displayed inference time excludes loading and includes preprocessing and prediction work.

The app reports unavailable models and can run those already installed. Review text is not sent to an external service or written to disk by the app. Model instances are cached in the server process; current predictions are held in the browser session's server-side state. Local configuration binds the server to `127.0.0.1` and disables Streamlit usage statistics.

## Project scope

The two research questions are:

1. How do classical TF-IDF classifiers compare with DistilBERT for distinguishing original and generated reviews?
2. How does performance change when test reviews belong to product categories absent from training?

Only review text is used as a predictor. Category defines the held-out experiment and supports analysis; rating is descriptive metadata. The dataset has no reviewer histories, interaction graph, or behavioral signals.

This is a controlled benchmark of original Amazon reviews versus **GPT-2-generated** reviews. Its predictions do not establish whether a real-world review is fraudulent, and the results do not establish detection performance for other generators or human-written deception.

## Architecture

The repository has two connected workflows: an offline experiment pipeline and a local inference app. There is no separate API server, database, or external inference service.

```mermaid
flowchart TD
    Raw[Local raw CSV] --> Prepare[prepare_data.py]
    Prepare --> Splits[Six saved split-ID files]
    Raw --> Train[Classical and DistilBERT trainers]
    Splits --> Train
    Train --> Predictions[Saved test predictions]
    Train --> Weights[Local model artifacts]
    Predictions --> Evaluate[evaluate.py]
    Raw --> Evaluate
    Splits --> Evaluate
    Evaluate --> Metrics[Metrics, confusion matrices, error IDs]
    Metrics --> Compare[compare_results.py]
    Costs[Training and inference logs] --> Compare
    Compare --> Reports[Comparison tables, charts, findings]
    Weights --> Predict[predict.py]
    Input[New review text] --> Predict
    Predict --> Demo[Streamlit: Try a review]
    Metrics --> Results[Streamlit: Explore results]
    Reports --> Results
```

| Component | Responsibility |
|---|---|
| Data preparation | Assign original-row IDs, deduplicate exact text, generate the two experiments, and save IDs/category assignments. |
| Training | Fit each algorithm separately for each experiment; use validation data to select settings and export final test predictions. |
| Evaluation | Validate prediction IDs and true labels before producing CG-positive metrics, category breakdowns, confusion matrices, and error records. |
| Comparison | Consume evaluation outputs and timing logs; validate table consistency and create comparative charts and findings. |
| Inference | Load trusted local artifacts and convert their different label/score formats into one prediction result. No training or downloads occur here. |
| Streamlit UI | Cache loaded models, accept review text, display predictions, and present existing experiment results. It does not retrain or recalculate the benchmark on each interaction. |

The raw CSV is read separately by preparation, training, and evaluation. These scripts recreate the same IDs and deduplication in memory. `DATA/processed/` is reserved for local data; a generated cleaned CSV is not required by the current pipeline.

## Repository layout

The submission is organized into **CODE**, **DATA**, and **EVALUATIONS**, with the README at the root. Classical reference outputs remain beside their model artifacts under DATA; the shared six-run evaluation and all comparison figures are under EVALUATIONS.

Commands below use this layout. Historical paths in `EVALUATIONS/metrics/distilbert_run_info.json` are preserved as a record of the original training run; current artifact manifests point to the new locations.

```text
.
├── README.md
├── requirements.txt
├── .streamlit/config.toml            # Local server and telemetry settings
├── CODE/
│   ├── src/                         # Preparation, training, evaluation, comparison, inference
│   ├── demo/app.py                  # Streamlit application
│   ├── scripts/                     # Model installation and verification
│   │   └── sol/                     # ASU Sol setup, runner, and Slurm job
│   └── tests/                       # Split and integration tests
├── DATA/
│   ├── raw/fake_reviews.csv          # Local source CSV; ignored by Git
│   ├── processed/                   # Reserved for local processed data
│   ├── splits/                      # Six ID CSVs and category assignment
│   ├── classical_model_artifacts/test/
│   │   ├── *.csv                    # Classical predictions, tuning, timing, terms
│   │   ├── recovery_manifest.json   # Hashes and reproduction differences
│   │   └── *.joblib                 # Local pipelines; ignored by Git
│   └── models/                      # Local DistilBERT checkpoints; ignored by Git
│       ├── distilbert_standard/
│       └── distilbert_category/
├── EVALUATIONS/
│   ├── predictions/                 # DistilBERT reference predictions
│   ├── metrics/                     # Shared evaluation, comparisons, and verification
│   └── figures/                     # Confusion matrices and comparison charts
└── docs/
    ├── project-findings.md           # Detailed findings by report section
    └── findings.md                   # Short generated comparison summary
```

Version control contains source, split IDs, small predictions, metrics, figures, and documentation. Raw/processed review text, environments, secrets, and trained weights remain local. The current error-analysis export omits review text; earlier Git history still contains the former full-text export.

## Dataset and experiments

The dataset is distributed by Mexwell on Kaggle and is based on the Amazon-review benchmark introduced by Salminen et al. The CSV contains 40,432 reviews, with 20,216 in each class across ten product categories. Keeping the first occurrence of each exact review text removes 20 duplicates, leaving 40,412 reviews: 20,215 OR and 20,197 CG.

| Field | Use |
|---|---|
| `text_` | Original review text; sole model input. |
| `label` | `OR` or `CG`; numeric evaluation mapping is OR=0, CG=1. |
| `category` | Whole-category allocation and per-category reporting. |
| `rating` | Dataset description only. |
| `review_id` | Derived zero-based row position in the original CSV, assigned before deduplication. |

Changing source row order changes IDs. All models must use the same unmodified source CSV and saved partitions.

| Experiment | Train | Validation | Test | Allocation |
|---|---:|---:|---:|---|
| `standard` | 28,288 | 6,062 | 6,062 | Approximately 70/15/15, stratified by label. |
| `category` | 28,382 | 4,251 | 7,779 | Seven complete training categories, one validation category, two test categories. |

Seed **123** determines both splits. `DATA/splits/{standard,category}_{train,val,test}_ids.csv` contains one `review_id` column per file. `category_assignment.csv` records:

| Partition | Categories |
|---|---|
| Train | Books; Clothing, Shoes and Jewelry; Home and Kitchen; Kindle Store; Movies and TV; Sports and Outdoors; Tools and Home Improvement. |
| Validation | Pet Supplies. |
| Test | Electronics (3,988 reviews); Toys and Games (3,791 reviews). |

Deduplication precedes splitting. Partitions are disjoint within each experiment; category partitions are also disjoint by category. Overlap between the two separate experiments is expected. TF-IDF is fitted on training text, and model/checkpoint selection uses validation data. Final test outcomes must not determine settings or category allocation.

## Models and inference interface

### Classical pipelines

Each artifact stores both its TF-IDF vectorizer and classifier. Vectorization uses lowercase text, English stop words, sublinear TF, and at most 25,000 features. The validation search considers unigrams or unigrams/bigrams, `min_df` of 3 or 5, and `C` of 0.1, 1, or 10. Classifiers use seed 42 and `max_iter=1000`.

| Model | Experiment | Selected n-grams | `min_df` | `C` |
|---|---|---|---:|---:|
| Logistic Regression | Standard | 1â€“2 | 3 | 10 |
| Linear SVM | Standard | 1â€“2 | 3 | 1 |
| Logistic Regression | Category | 1â€“2 | 5 | 1 |
| Linear SVM | Category | 1â€“2 | 5 | 0.1 |

Artifacts are stored as `{standard,category}_{logistic_regression,linear_svm}.joblib` under `DATA/classical_model_artifacts/test/`. Only load joblib files from trusted sources.

### DistilBERT

The base checkpoint is `distilbert-base-uncased`. The recorded search tries learning rates `2e-5`, `3e-5`, and `5e-5` over three epochs, selecting by validation CG F1 with accuracy as a tie-breaker. Standard selects `5e-5`, epoch 3; category selects `2e-5`, epoch 3. Both supplied checkpoints use 416 tokens, including special tokens.

Each model folder contains `model.safetensors`, `config.json`, `inference_config.json`, and tokenizer files. The inference configuration records label mapping, sequence length, and threshold. Full training settings and runtime information are in `EVALUATIONS/metrics/distilbert_run_info.json`.

### Python interface

From the repository root:

```python
from CODE.src.predict import load_model, predict_review

model = load_model("lr", "standard")
result = predict_review("The headphones are comfortable, but the cable is short.", model)
print(result)
```

Model keys are `lr`, `svm`, and `distilbert`; settings are `standard` and `category`. `load_model` loads one artifact. The app caches this call; callers using the Python interface should retain the returned model for repeated predictions.

| Result field | Meaning |
|---|---|
| `model`, `setting` | Display name and experiment. |
| `label`, `label_id` | OR/CG and its 0/1 encoding. |
| `score_CG` | CG probability or CG-oriented SVM margin. |
| `score_type` | `probability` or `decision_margin`. |
| `inference_ms` | Elapsed preprocessing/prediction time, excluding artifact loading. |
| `truncated` | Whether DistilBERT input exceeded the saved token limit; false for classical models. |

The adapter inspects classical `classes_` to select the correct probability column and margin direction. Transformer labels come from the checked checkpoint configuration. Blank input raises `ValueError`; absent artifacts raise `FileNotFoundError`; incompatible or unreadable artifacts raise `RuntimeError` with setup guidance.

## Results and output formats

The [project findings](docs/project-findings.md) groups the detailed methods, results, interface design, contributions, and references in the required report-section order. It is maintained separately from the generated `docs/findings.md` summary.

The saved benchmark reports the following values, rounded to two decimal places:

| Model | Standard accuracy | Standard CG F1 | Category accuracy | Category CG F1 | F1 decrease (percentage points) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 89.99% | 89.94% | 81.37% | 78.41% | 11.53 |
| Linear SVM | 90.07% | 90.04% | 81.13% | 77.97% | 12.07 |
| DistilBERT | 98.00% | 98.02% | 97.26% | 97.30% | 0.72 |

DistilBERT has the highest observed F1 in both experiments. All three models decline on the held-out categories. See [findings](docs/findings.md) for category comparisons, errors, and weighted terms. McNemar tests additionally found different paired error rates between DistilBERT and each baseline in both settings (all four unadjusted p-values below 0.05). Those tests concern correctness on the same test reviews, not significance of F1 differences or generalization gaps.

### Prediction inputs

Six logical model runs are stored in four CSVs because each classical file contains both classifiers:

| Location | Columns and semantics |
|---|---|
| `DATA/classical_model_artifacts/test/{standard,category}_test_predictions.csv` | `review_id,true_label,predicted_label_model1,predicted_label_model2`; labels are OR/CG, model1 is LR, model2 is SVM. These historical files do not contain scores. |
| `EVALUATIONS/predictions/distilbert_{standard,category}.csv` | `review_id,true_label,pred_label,score_CG`; labels are 0/1 and the score is CG probability. |

The evaluator supports both formats. Every file must contain exactly the appropriate saved test IDs with no duplicates, and true labels must agree with the local dataset.

### Generated outputs

Unless noted otherwise, these files are under `EVALUATIONS/metrics/`.

| Output | Contents |
|---|---|
| `overall_metrics.csv` | Six rows: model, setting, accuracy, CG precision/recall/F1, and TN/FP/FN/TP. Metrics are fractions in [0,1]. |
| `mcnemars_test_results.csv` | Four paired DistilBERT-versus-baseline error-rate comparisons: continuity-corrected chi-square statistic, unadjusted p-value, and significance at 0.05. |
| `category_metrics.csv` | Three models Ã— two unseen categories, including review counts and the same metrics. |
| `error_analysis.csv` | Misclassified review IDs, model/setting, category, labels, error type, and available CG scores. Classical scores are absent. |
| `model_comparison.csv` | Validated overall metrics with test counts. |
| `generalization_gap.csv` | Standard CG F1 minus category CG F1, in percentage points. |
| `cost_comparison.csv` | Selected-model training, test inference, per-review inference, tuning cost, hardware, and measurement scope. |
| `representative_errors.csv` | First two IDs per model/setting/FP-or-FN group; deterministic examples, not a statistical sample of error types. |
| `distilbert_run_info.json`, `distilbert_val_tuning.csv` | Historical transformer configuration, checkpoint selection, validation logs, and runtime. |
| `distilbert_artifacts.json` | Shared ZIP source and checkpoint-file hashes. |
| `token_length_audit.json` | Retrospective training-only length analysis for each experiment. |
| `inference_verification.json` | Artifact prediction checks and cross-device probability differences. |
| `DATA/classical_model_artifacts/test/recovery_manifest.json` | Classical recovery environment, hashes, and mismatched reference IDs. |
| `DATA/classical_model_artifacts/test/important_tfidf_terms.csv` | Top 20 terms toward each label per classical run; positive weights point toward CG. |
| `EVALUATIONS/figures/` | Six confusion matrices and comparison charts for accuracy, F1, F1 decrease, unseen categories, training, and inference. |
| `docs/findings.md` | Generated explanation of the comparisons and limitations. |

CG is the positive class. Confusion matrices use `[[TN, FP], [FN, TP]]`: a false positive is OR predicted as CG; a false negative is CG predicted as OR. The results view joins error IDs to local raw text when available.

## Reproduce the experiments

All commands below run from the repository root with the environment activated:

```powershell
.\.venv\Scripts\Activate.ps1
```

If activation is unavailable, replace `python` with `.\.venv\Scripts\python.exe`. Setup and demo launch do not require full training.

### Inspect or regenerate data splits

```powershell
python CODE/src/inspect_data.py
python CODE/src/prepare_data.py
python -m pytest -q CODE/tests/test_splits.py
```

Preparation rewrites the six split-ID CSVs and category assignment. With the same source data and environment, their contents should be unchanged. It does not write a cleaned text CSV.

### Recalculate evaluation and comparisons

```powershell
python CODE/src/evaluate.py
python CODE/src/compare_results.py
```

Evaluation needs the raw CSV, official split IDs, and all four prediction CSVs. It validates all six runs before writing metrics, error records, and confusion matrices. Comparison needs the evaluation tables, split files, classical timing/search logs, and transformer run metadata; it does not need the trained models. Both commands overwrite their generated outputs.

### Train classical models from scratch

```powershell
python CODE/src/train_classical.py
```

This repeats validation-based tuning, refits the selected configurations on training data only, and replaces classical test predictions, search results, selected parameters, timing logs, and joblib artifacts. It is different from `--recover`, which preserves the reference experiment outputs. After new training, rerun evaluation and comparison. Recovery manifests and inference-verification reports describe their original artifacts; do not present them as verification of newly trained replacements.

### Train DistilBERT on ASU Sol

On an allocated GPU node, from the repository root:

```bash
bash CODE/scripts/sol/run_all.sh
```

Alternatively, submit the supplied Slurm job:

```bash
sbatch CODE/scripts/sol/sol_job.sbatch
```

The runner creates/reuses a separate environment, checks GPU access, downloads the pretrained base checkpoint, trains both experiments, stores models under `DATA/models/`, and copies final predictions, logs, and token-analysis outputs to `EVALUATIONS/`. Full run folders use `EVALUATIONS/distilbert_run_<timestamp>/` and are ignored by Git. This environment uses the package ranges in `CODE/scripts/sol/setup_env.sh`; it is separate from the pinned local demo environment.

For a small pipeline check:

```bash
SMOKE=1 bash CODE/scripts/sol/run_all.sh
```

Smoke runs use limited data and isolated output/model directories. Their metrics are not experimental results, and their checkpoints do not replace final models. After full training, regenerate evaluation/comparison outputs and record the provenance of any replacement checkpoints.

## Tests and artifact verification

After completing model and dataset setup:

```powershell
python -m pytest -q
python CODE/scripts/verify_models.py
```

The current suite has **17 tests** covering cleaning, split balance/coverage/determinism, category isolation, prediction validation, metric consistency, CG score orientation, missing/corrupt artifacts, unsafe ZIP paths, per-experiment token analysis, smoke-output isolation, and Streamlit interactions. The full suite requires the local raw CSV, classical artifacts, generated comparison outputs, and installed dependencies. UI tests require local loopback sockets.

The separate artifact verifier checks hashes against the manifests, checks all classical test labels against recorded differences, audits token lengths, and runs ordinary, Unicode, and long inputs. It compares DistilBERT with a fixed reference sample: the two lowest review IDs per category/label, giving 40 standard and 8 category examples. Sampled labels must match exactly; probability differences must be at most 0.02. Successful verification writes the token-length and inference-verification reports.

## Reproduction limits

### Classical model recovery

Three recovered pipelines match every historical test label. The category SVM differs on review **11076**: recovered OR versus reference CG, with an OR-oriented margin of approximately `0.000006893`. Its validation F1 matches the recorded `0.755011135857461`.

The original classical environment and hardware were not recorded, so the precise cause is unconfirmed. The difference is consistent with numerical variation near the decision boundary. The recovery manifest records it, and the app discloses it. Published metrics remain based on the original prediction files. Exact historical parity requires the original final category-SVM artifact; changing a threshold to match a test label would invalidate the evaluation procedure.

### Transformer length selection

The original run chose length 416 from standard-training text and reused it for the category experiment. That source included 5,400 category-test reviews and 2,992 category-validation reviews. This exposed held-out text lengths during preprocessing selection; it is not evidence that those reviews were used to fit the category model.

A retrospective audit applied the same p99/rounding/cap rule independently to each experiment's training partition. Both select **416**, with training truncation rates of **0.5126%** standard and **0.5215%** category. The supplied checkpoints are retained, and the original selection provenance remains disclosed. The current trainer performs length selection separately for each experiment.

### Cross-device inference and timing

Historical DistilBERT predictions used an NVIDIA A100-SXM4-80GB with BF16; the demo uses CPU float32. All 48 audited labels matched. The largest sampled probability differences were approximately 0.015080 standard and 0.000063 category. This is sampled verification, not full-test or bitwise equivalence.

Classical historical hardware is unknown. Cost charts compare classical final fits with transformer selected-checkpoint training epochs; tuning cost is listed separately, with its measurement scope. Batch GPU timings are not directly comparable with local interactive latency. F1 decreases also reflect different training/test compositions, so they describe this experiment rather than isolating category shift as the only cause.

## Troubleshooting

| Problem | Action |
|---|---|
| `ModuleNotFoundError` or the wrong Python version | Use the repository's explicit `.venv` interpreter and install `requirements.txt` with that interpreter. |
| PowerShell blocks activation | Use `.\.venv\Scripts\python.exe` directly; activation is optional. |
| A model is unavailable | Complete checkpoint installation or classical recovery. Existing model folders alone do not prove that all files are valid. |
| Recovery reports prediction differences | Inspect the IDs and environment. The known case is documented above; do not change test labels or thresholds to force agreement. |
| Checkpoint installation refuses an overwrite | Compare the existing artifact provenance before replacing anything. The installer intentionally preserves different files. |
| Drive model download is inaccessible | Request access from the shared file owner. Do not substitute the base DistilBERT model. |
| Raw CSV is missing or IDs do not match | Restore the unmodified dataset at `DATA/raw/fake_reviews.csv`; preserve source row order. |
| Error examples have no review text | Install the raw CSV locally. Other app views do not require it after model setup. |
| Results or charts are missing/inconsistent | Run evaluation and comparison in that order and fix the reported input mismatch. |
| Port 8501 is occupied | Launch with `--server.port 8502` and open the printed URL. |
| UI tests hang in a restricted environment | Allow local loopback sockets for the test process; Streamlit's test runner uses them. |

## Team and contributions

| Member | Technical responsibility |
|---|---|
| Chuyu Chen | Data cleaning, stable IDs, saved partitions, and split tests. |
| Duy Tran | TF-IDF pipelines, Logistic Regression, linear SVM, tuning, and predictions. |
| FengZhang Tang | DistilBERT tokenization, fine-tuning, checkpoints, and predictions. |
| Youyu Chen | Shared evaluation, confusion matrices, and error analysis. |
| Wayne Johnson | Model comparison, inference interface, Streamlit app, integration, and reproducibility documentation. |
