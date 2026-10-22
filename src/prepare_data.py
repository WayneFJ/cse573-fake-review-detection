from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Load the CSV file
RAW_PATH = Path("data/raw/fake_reviews.csv")
df = pd.read_csv(RAW_PATH)

SEED = 123

# 1. Load the Kaggle CSV, remove 20 duplicate review texts, and assign stable review IDs; encode OR = 0 and CG = 1
# 1.1. Assign a stable ID to each review
df.insert(0, "review_id", np.arange(len(df)))
# 1.2. OR (human-written) = 0, CG (computer-generated) = 1
df["label_id"] = df["label"].map({"OR": 0, "CG": 1})
# 1.3. Remove duplicates: keep only the first occurrence of each text_
df = df.drop_duplicates(subset=["text_"], keep="first").reset_index(drop=True)

# 2. Create a stratified 70/15/15 train/validation/test split with a fixed seed
# 2.1. Split into 70% training and 30% temporary data
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label_id"]
)
# 2.2. Split the remaining 30% equally into 15% validation and 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label_id"]
)

# 3. Create a cross-category split with 7 training categories, 1 validation category, and 2 unseen test categories; record the category assignments
# 3.1. Get all unique product categories
categories = sorted(df["category"].unique())
# 3.2. Shuffle categories using a fixed seed
rng = np.random.RandomState(SEED)
shuffled = rng.permutation(categories).tolist()
# 3.3. Assign categories to each split
train_category = shuffled[:7]
val_category = shuffled[7:8]
test_category = shuffled[8:]
# 3.4. Create DataFrames based on category assignments
cat_train_df = df[df["category"].isin(train_category)].copy()
cat_val_df = df[df["category"].isin(val_category)].copy()
cat_test_df = df[df["category"].isin(test_category)].copy()

# 4.  Save the six split-ID files, add checks for overlap and category leakage, and document how to reproduce them
# 4.1. Create the output folder
SPLITS_DIR = Path("data/splits")
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
# 4.2. Save only review_id for each partition
split_files = {
    "standard_train_ids.csv": train_df,
    "standard_val_ids.csv": val_df,
    "standard_test_ids.csv": test_df,
    "category_train_ids.csv": cat_train_df,
    "category_val_ids.csv": cat_val_df,
    "category_test_ids.csv": cat_test_df,
}
for filename, part in split_files.items():
    part[["review_id"]].sort_values("review_id").to_csv(SPLITS_DIR / filename, index=False)
# 4.3. Record the category assignments
assignment = pd.DataFrame(
    [(c, "train") for c in train_category]
    + [(c, "val") for c in val_category]
    + [(c, "test") for c in test_category],
    columns=["category", "partition"],
)
assignment.to_csv(SPLITS_DIR / "category_assignment.csv", index=False)