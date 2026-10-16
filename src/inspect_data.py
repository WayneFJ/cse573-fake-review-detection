
from pathlib import Path
import pandas as pd

# Path to our original Kaggle CSV
DATA_PATH = Path("data/raw/fake_reviews.csv")

# Read the dataset
df = pd.read_csv(DATA_PATH)

print("=== CSE 573 Fake Review Dataset ===")
print(f"Total reviews: {len(df):,}")
print(f"Columns: {df.columns.tolist()}")

print("\nLabels:")
print(df["label"].value_counts())

print("\nProduct categories:")
print(df["category"].value_counts())

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate review texts:")
print(df["text_"].duplicated().sum())

print("\nUnique review texts:")
print(df["text_"].nunique())

print("\nFirst review preview:")
print(df["text_"].iloc[0][:300])
