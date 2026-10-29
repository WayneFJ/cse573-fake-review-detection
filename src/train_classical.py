import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report
import time
import os
import numpy as np
import joblib

# Load the dataset
reviews_df_standard = pd.read_csv("fake reviews dataset.csv")
reviews_df_category = pd.read_csv("fake reviews dataset.csv")

# Load the standard train, test, and validation IDs from CSV files
standard_train_id_df = pd.read_csv("cse573-fake-review-detection\\data\\splits\\standard_train_ids.csv")
standard_test_id_df = pd.read_csv("cse573-fake-review-detection\\data\\splits\\standard_test_ids.csv")
standard_val_id_df = pd.read_csv("cse573-fake-review-detection\\data\\splits\\standard_val_ids.csv")

category_train_id_df = pd.read_csv("cse573-fake-review-detection\\data\\splits\\category_train_ids.csv")
category_test_id_df = pd.read_csv("cse573-fake-review-detection\\data\\splits\\category_test_ids.csv")
category_val_id_df = pd.read_csv("cse573-fake-review-detection\\data\\splits\\category_val_ids.csv")


# Add a new column "partition" to assign the partition (train, val, test) for each review in the datasets
reviews_df_standard.loc[reviews_df_standard.index.isin(standard_train_id_df['review_id']), 'partition'] = 'train'
reviews_df_standard.loc[reviews_df_standard.index.isin(standard_val_id_df['review_id']), 'partition'] = 'val'
reviews_df_standard.loc[reviews_df_standard.index.isin(standard_test_id_df['review_id']), 'partition'] = 'test'

reviews_df_category.loc[reviews_df_category.index.isin(category_train_id_df['review_id']), 'partition'] = 'train'
reviews_df_category.loc[reviews_df_category.index.isin(category_val_id_df['review_id']), 'partition'] = 'val'
reviews_df_category.loc[reviews_df_category.index.isin(category_test_id_df['review_id']), 'partition'] = 'test'

# ===========================================================================================
# Build TF-IDF + Logistic Regression and TF-IDF + linear SVM pipelines using review text only
# Choose the vocabulary and appropriate hyperparameters
# ===========================================================================================
model1 = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2), # Use unigrams and bigrams to capture adequate context (single words, phrases, etc)
        max_features=25000, # Limit the number of features or vocabularies to 25,000 to reduce memory usage and overfitting
        min_df=3, # Ignore words that appear in less than 3 documents to reduce noise and improve generalization
        stop_words='english', # Remove common English stop words to focus on more meaningful words
        sublinear_tf=True, # Use sublinear term frequency scaling to reduce the impact of very frequent words
    )),
    ("clf", LogisticRegression(
        C=1.0, # Regularization strength (smaller values specify stronger regularization)
        max_iter=1000, # Increase the maximum number of iterations to ensure convergence
        random_state=42, # Set a random seed for reproducibility of results
        class_weight='balanced' # Since there are way more 5-star reviews than 1-star reviews, we can use class weights to balance the classes and improve model performance
    ))
])

model2 = Pipeline([
     ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2), # Use unigrams and bigrams to capture adequate context (single words, phrases, etc)
            max_features=25000, # Limit the number of features or vocabularies to 25,000 to reduce memory usage and overfitting
            min_df=3, # Ignore words that appear in less than 3 documents to reduce noise and improve generalization
            stop_words='english', # Remove common English stop words to focus on more meaningful words
            sublinear_tf=True, # Use sublinear term frequency scaling to reduce the impact of very frequent words
        )),
    ("svm", LinearSVC(
        C=1.0, # Regularization strength (smaller values specify stronger regularization)
        max_iter=1000, # Increase the maximum number of iterations to ensure convergence
        random_state=42, # Set a random seed for reproducibility of results
        class_weight='balanced' # Since there are way more 5-star reviews than 1-star reviews, we can use class weights to balance the classes and improve model performance
    ))
])

# ===========================================================================================
# Train each model on both splits (4 runs); fit TF-IDF on training text only
# Export test predictions, train/inference times, and important TF-IDF terms to CSV files
# Save inference-ready classical model artifacts locally
# ===========================================================================================
X_train_standard = reviews_df_standard[reviews_df_standard['partition'] == 'train']['text_']
y_train_standard = reviews_df_standard[reviews_df_standard['partition'] == 'train']['label']
X_train_category = reviews_df_category[reviews_df_category['partition'] == 'train']['text_']
y_train_category = reviews_df_category[reviews_df_category['partition'] == 'train']['label']
X_val_standard = reviews_df_standard[reviews_df_standard['partition'] == 'val']['text_']
y_val_standard = reviews_df_standard[reviews_df_standard['partition'] == 'val']['label']
X_val_category = reviews_df_category[reviews_df_category['partition'] == 'val']['text_']
y_val_category = reviews_df_category[reviews_df_category['partition'] == 'val']['label']

time_records = []

artifact_dir = "cse573-fake-review-detection\\data\\classical_model_artifacts"
os.makedirs(artifact_dir, exist_ok=True)

# Train models and predict on validation sets, recording training and inference times
# Model 1, Standard Dataset
t_start = time.time()
model1.fit(X_train_standard, y_train_standard)
t_time = time.time() - t_start
i_start = time.time()
y_pred_standard_model1 = model1.predict(X_val_standard)
i_time = time.time() - i_start
time_records.append({"model": "Logistic Regression", "dataset": "Standard", "train_time": t_time, "inference_time": i_time})

# Model 2, Standard Dataset
t_start = time.time()
model2.fit(X_train_standard, y_train_standard)
t_time = time.time() - t_start
i_start = time.time()
y_pred_standard_model2 = model2.predict(X_val_standard)
i_time = time.time() - i_start
time_records.append({"model": "Linear SVM", "dataset": "Standard", "train_time": t_time, "inference_time": i_time})

# Model 1, Category-Specific Dataset
t_start = time.time()
model1.fit(X_train_category, y_train_category)
t_time = time.time() - t_start
i_start = time.time()
y_pred_category_model1 = model1.predict(X_val_category)
i_time = time.time() - i_start
time_records.append({"model": "Logistic Regression", "dataset": "Category-Specific", "train_time": t_time, "inference_time": i_time})

# Model 2, Category-Specific Dataset
t_start = time.time()
model2.fit(X_train_category, y_train_category)
t_time = time.time() - t_start
i_start = time.time()
y_pred_category_model2 = model2.predict(X_val_category)
i_time = time.time() - i_start
time_records.append({"model": "Linear SVM", "dataset": "Category-Specific", "train_time": t_time, "inference_time": i_time})

# Export to CSV
time_records_df = pd.DataFrame(time_records)
time_records_df.to_csv(os.path.join(artifact_dir, "training_inference_times.csv"), index=False)

# Export test predictions to CSV
standard_preds_df = pd.DataFrame({
    "review_id": X_val_standard.index,
    "true_label": y_val_standard,
    "predicted_label_model1": y_pred_standard_model1,
    "predicted_label_model2": y_pred_standard_model2
})
standard_preds_df.to_csv(os.path.join(artifact_dir, "standard_test_predictions.csv"), index=False)

category_preds_df = pd.DataFrame({
    "review_id": X_val_category.index,
    "true_label": y_val_category,
    "predicted_label_model1": y_pred_category_model1,
    "predicted_label_model2": y_pred_category_model2
})
category_preds_df.to_csv(os.path.join(artifact_dir, "category_test_predictions.csv"), index=False)

# Export important TF-IDF terms to CSV
vectorizer1 = model1.named_steps['tfidf']
classifier = model1.named_steps['clf']
feature_names = vectorizer1.get_feature_names_out()

important_terms = []
# Binary classification are 1D arrays, so start from index 0
coefs1 = classifier.coef_[0]

# Get the top 10 most important terms for the OR class in Model 1
top_or_indices1 = np.argsort(coefs1)[-10:][::-1]  # Get indices of top 10 features for each class
for idx in top_or_indices1:
    important_terms.append({
        "class_label": classifier.classes_[1], # Track the explicit label target, since there are only 2 labels
        "term": feature_names[idx],
        "coefficient": coefs1[idx]
    })

# Get the top 10 most important terms for the CG class in Model 1
top_cg_indices1 = np.argsort(coefs1)[:10]
for idx in top_cg_indices1:
    important_terms.append({
        "class_label": classifier.classes_[0], # Track the explicit label target, since there are only 2 labels
        "term": feature_names[idx],
        "coefficient": coefs1[idx]
    })

terms_df = pd.DataFrame(important_terms)
terms_df.to_csv(os.path.join(artifact_dir, "important_tfidf_terms_model1.csv"), index=False)

vectorizer2 = model2.named_steps['tfidf']
classifier2 = model2.named_steps['svm']
feature_names2 = vectorizer2.get_feature_names_out()

important_terms2 = []
coefs2 = classifier2.coef_[0]

top_or_indices2 = np.argsort(coefs2)[-10:][::-1]  # Get indices of top 10 features for each class
for idx in top_or_indices2:
    important_terms2.append({
        "class_label": classifier2.classes_[1],
        "term": feature_names2[idx],
        "coefficient": coefs2[idx]
    })

top_cg_indices2 = np.argsort(coefs2)[:10]
for idx in top_cg_indices2:
    important_terms2.append({
        "class_label": classifier2.classes_[0],
        "term": feature_names2[idx],
        "coefficient": coefs2[idx]
    })

terms_df2 = pd.DataFrame(important_terms2)
terms_df2.to_csv(os.path.join(artifact_dir, "important_tfidf_terms_model2.csv"), index=False)

# ===========================================================================================
# Evaluate the models using accuracy, precision, recall, and F1-score
# ===========================================================================================
print("================ LOGISTIC REGRESSION ALL-CLASS REPORT ================")
print("Standard Dataset - Model 1 (Logistic Regression):")
print(classification_report(y_val_standard, y_pred_standard_model1))
print("Category-Specific Dataset - Model 1 (Logistic Regression):")
print(classification_report(y_val_category, y_pred_category_model1))

print("================ LINEAR SVM ALL-CLASS REPORT ================")
print("Standard Dataset - Model 2 (Linear SVM):")
print(classification_report(y_val_standard, y_pred_standard_model2))
print("Category-Specific Dataset - Model 2 (Linear SVM):")
print(classification_report(y_val_category, y_pred_category_model2))
print(classification_report(y_val_category, y_pred_category_model2))

# ===========================================================================================
# Save inference-ready classical model artifacts locally
# ===========================================================================================

# We save the models trained on the category-specific dataset as they represent 
# the final domain-isolated baseline iterations
joblib.dump(model1, os.path.join(artifact_dir, "tfidf_logistic_regression_model.joblib"))
joblib.dump(model2, os.path.join(artifact_dir, "tfidf_linear_svm_model.joblib"))

print(f"All classical artifacts, predictions, and model files saved to: {artifact_dir}")
