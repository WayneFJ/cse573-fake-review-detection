from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# File paths and basic settings
ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "DATA" / "raw" / "fake_reviews.csv"
SPLITS_DIR = ROOT / "DATA" / "splits"
SETTINGS = ["standard", "category"]
PARTS = ["train", "val", "test"]


# Check that the original CSV file exists
@pytest.fixture(scope="module")
def raw_df():
    assert RAW_PATH.exists(), "Original CSV file not found"
    return pd.read_csv(RAW_PATH)

# Rebuild the cleaned dataset using the same steps as prepare_data.py
@pytest.fixture(scope="module")
def clean_df(raw_df):
    df = raw_df.copy()
    df.insert(0, "review_id", np.arange(len(df)))
    df["label_id"] = df["label"].map({"OR": 0, "CG": 1})
    df = df.drop_duplicates(
        subset=["text_"], keep="first"
    ).reset_index(drop=True)
    return df

# Load the six saved split-ID files and check their format
@pytest.fixture(scope="module")
def splits():
    result = {}
    for setting in SETTINGS:
        result[setting] = {}
        for part in PARTS:
            filename = f"{setting}_{part}_ids.csv"
            path = SPLITS_DIR / filename
            assert path.exists(), f"Missing file: {filename}"
            saved = pd.read_csv(path)
            # CSV files must contain only the review_id column
            assert saved.columns.tolist() == ["review_id"], \
                f"{filename} contains unexpected columns!"
            # IDs must not be missing and must be integers
            assert saved["review_id"].notna().all()
            assert pd.api.types.is_integer_dtype(saved["review_id"])
            result[setting][part] = saved["review_id"].tolist()
    return result


# Check whether data cleaning was performed correctly
def test_cleaning(raw_df, clean_df):
    # The original dataset should contain 40432 reviews
    assert len(raw_df) == 40432
    # The original dataset should contain 20 duplicate review texts
    assert raw_df["text_"].duplicated().sum() == 20
    # After removing duplicates, 40412 reviews should remain
    assert len(clean_df) == 40412
    # Review texts and review IDs must be unique
    assert clean_df["text_"].is_unique
    assert clean_df["review_id"].is_unique
    # Important columns must not contain missing values
    assert clean_df[["category", "text_", "label_id"]].notna().all().all()
    # Labels must contain only 0 and 1 and be encoded correctly
    assert set(clean_df["label_id"]) == {0, 1}
    expected_labels = clean_df["label"].map({"OR": 0, "CG": 1})
    assert (clean_df["label_id"] == expected_labels).all()


# Check both Standard and Cross-Category splits
def test_id_leakage(clean_df, splits):
    all_ids = set(clean_df["review_id"])
    for setting in SETTINGS:
        train = splits[setting]["train"]
        val = splits[setting]["val"]
        test = splits[setting]["test"]
        # No duplicate IDs within each partition
        assert len(train) == len(set(train))
        assert len(val) == len(set(val))
        assert len(test) == len(set(test))
        # No overlapping IDs between Train, Val, and Test
        assert set(train).isdisjoint(val)
        assert set(train).isdisjoint(test)
        assert set(val).isdisjoint(test)
        # All reviews must be assigned without omissions
        combined = set(train) | set(val) | set(test)
        assert combined == all_ids
        # Saved IDs should be sorted in ascending order
        assert train == sorted(train)
        assert val == sorted(val)
        assert test == sorted(test)


# Check whether the Standard Split meets the requirements
def test_standard_split(clean_df, splits):
    train = splits["standard"]["train"]
    val = splits["standard"]["val"]
    test = splits["standard"]["test"]
    total = len(clean_df)
    # Check the 70% / 15% / 15% split proportions
    assert abs(len(train) / total - 0.70) < 0.005
    assert abs(len(val) / total - 0.15) < 0.005
    assert abs(len(test) / total - 0.15) < 0.005
    # Check Stratification
    labels = clean_df.set_index("review_id")["label_id"]
    original_ratio = clean_df["label_id"].mean()
    for part in PARTS:
        ids = splits["standard"][part]
        ratio = labels.loc[ids].mean()
        assert abs(ratio - original_ratio) < 0.01


# Check whether the Cross-Category Split meets the requirements
def test_category_split(clean_df, splits):
    # Find the category of each review using review_id
    category_by_id = clean_df.set_index("review_id")["category"]
    # Get the product categories included in each partition
    train_ids = splits["category"]["train"]
    val_ids = splits["category"]["val"]
    test_ids = splits["category"]["test"]
    train_cats = set(category_by_id.loc[train_ids])
    val_cats = set(category_by_id.loc[val_ids])
    test_cats = set(category_by_id.loc[test_ids])
    # Check the number of categories: 7 / 1 / 2
    assert len(train_cats) == 7
    assert len(val_cats) == 1
    assert len(test_cats) == 2
    # Check for Category Leakage
    assert train_cats.isdisjoint(val_cats)
    assert train_cats.isdisjoint(test_cats)
    assert val_cats.isdisjoint(test_cats)
    # Ensure all 10 categories are assigned
    all_cats = train_cats | val_cats | test_cats
    assert all_cats == set(clean_df["category"])
    # Ensure all reviews from the same category belong to one partition
    groups = {
        "train": train_cats,
        "val": val_cats,
        "test": test_cats
    }
    for part in PARTS:
        # Find all review IDs belonging to the categories in this partition
        expected_ids = set(
            clean_df.loc[
                clean_df["category"].isin(groups[part]),
                "review_id"
            ]
        )
        # Compare with the actual saved IDs
        actual_ids = set(splits["category"][part])
        assert actual_ids == expected_ids


# Check whether category_assignment.csv is correct
def test_category_assignment(clean_df, splits):
    path = SPLITS_DIR / "category_assignment.csv"
    # Check that the file exists
    assert path.exists(), "category_assignment.csv not found!"
    saved = pd.read_csv(path)
    # Check the file format
    assert saved.columns.tolist() == ["category", "partition"]
    assert len(saved) == 10
    assert saved["category"].is_unique
    # Check category names and partition names
    assert set(saved["category"]) == set(clean_df["category"])
    assert set(saved["partition"]) == {"train", "val", "test"}
    # Check that saved category assignments match the actual split
    category_by_id = clean_df.set_index("review_id")["category"]
    for part in PARTS:
        ids = splits["category"][part]
        actual_cats = set(category_by_id.loc[ids])
        saved_cats = set(
            saved.loc[saved["partition"] == part, "category"]
        )
        assert actual_cats == saved_cats


# Check label distributions in both Standard and Cross-Category splits
def test_label_balance(clean_df, splits):
    # OR and CG each account for approximately 50% of the current dataset
    # Check for significant label imbalance across all six partitions
    labels = clean_df.set_index("review_id")["label_id"]
    for setting in SETTINGS:
        for part in PARTS:
            ids = splits[setting][part]
            cg_ratio = labels.loc[ids].mean()
            # The CG proportion must be between 48% and 52%
            assert abs(cg_ratio - 0.5) < 0.02, \
                f"Abnormal CG proportion in {setting}/{part}: {cg_ratio:.3f}"


def test_saved_splits_reproduce_seed(clean_df, splits):
    from sklearn.model_selection import train_test_split

    train, rest = train_test_split(clean_df, test_size=.30, random_state=123,
                                   stratify=clean_df.label_id)
    val, test = train_test_split(rest, test_size=.50, random_state=123,
                                stratify=rest.label_id)
    for part, frame in (("train", train), ("val", val), ("test", test)):
        assert sorted(frame.review_id) == splits["standard"][part]
    categories = np.random.RandomState(123).permutation(sorted(clean_df.category.unique()))
    for part, names in (("train", categories[:7]), ("val", categories[7:8]), ("test", categories[8:])):
        assert sorted(clean_df.loc[clean_df.category.isin(names), "review_id"]) == splits["category"][part]
