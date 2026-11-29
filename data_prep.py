"""
Name: Nina Zhang
Course: ACAD 191 - Data Visualization, Fall 2026
Email: your_email@usc.edu
Final Project - Stage 1: Prepare and organize the LA Airbnb listings data
"""

import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


RAW_FILE = "listings 4.csv"
CLEAN_FILE = "listings_clean.csv"
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"

DROP_COLUMNS = ["id", "name", "host_id", "host_name", "license"]
TRUE_FALSE_COLUMNS = ["host_is_superhost", "instant_bookable"]
PRICE_CAP_QUANTILE = 0.99
MIN_PRICE = 10
MAX_MIN_NIGHTS = 365
RARE_PROPERTY_LIMIT = 100

NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
    "minimum_nights", "availability_365", "number_of_reviews",
    "review_scores_rating", "host_response_rate", "host_years",
    "host_is_superhost", "instant_bookable",
]
CATEGORICAL_FEATURES = [
    "room_type", "property_type", "neighbourhood_group_cleansed",
    "neighbourhood_cleansed", "host_response_time",
]
TARGET = "log_price"


# ------------------------------------------------------------
# Function: load_data
# Purpose: Read the raw Airbnb CSV, stopping cleanly if the file
#          is missing or unreadable.
# Input:   path (str) - location of the CSV file
# Output:  pandas DataFrame with the raw listings
# ------------------------------------------------------------
def load_data(path):
    try:
        df = pd.read_csv(path, low_memory=False)
        print(f"Loaded {path}: {df.shape[0]:,} rows x {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"Error: could not find '{path}'. Put it in the same folder as this script.")
        sys.exit(1)
    except pd.errors.ParserError as err:
        print(f"Error: '{path}' is not a readable CSV ({err}).")
        sys.exit(1)


# ------------------------------------------------------------
# Function: explore_data
# Purpose: Print info, describe and value_counts, and save
#          histograms of the numeric columns.
# Input:   df (DataFrame), title (str), image_name (str)
# Output:  None (prints to screen, saves a PNG)
# ------------------------------------------------------------
def explore_data(df, title, image_name):
    print(f"\n===== {title} =====")
    df.info()
    print("\n--- describe() ---")
    print(df.describe().round(2).to_string())
    print("\n--- missing values (share of rows) ---")
    print(df.isna().mean().round(3).sort_values(ascending=False).head(10).to_string())
    for col in ["room_type", "neighbourhood_group_cleansed", "host_response_time"]:
        if col in df.columns:
            print(f"\n--- value_counts: {col} ---")
            print(df[col].value_counts(dropna=False).to_string())
    df.hist(bins=50, figsize=(16, 12))
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(image_name, dpi=120)
    plt.close()
    print(f"\nSaved histograms to {image_name}")


# ------------------------------------------------------------
# Function: parse_host_since
# Purpose: Turn the mixed host_since column (Excel day numbers
#          and dd/mm/yy text) into real dates.
# Input:   series (Series) - raw host_since values
# Output:  Series of datetimes
# ------------------------------------------------------------
def parse_host_since(series):
    text = series.astype(str).str.strip()
    as_number = pd.to_numeric(text, errors="coerce")
    from_excel = pd.to_datetime(as_number, unit="D", origin="1899-12-30", errors="coerce")
    from_text = pd.to_datetime(text, format="%d/%m/%y", errors="coerce")
    return from_excel.fillna(from_text)


# ------------------------------------------------------------
# Function: clean_data
# Purpose: Drop unhelpful columns and rows, fix data types,
#          handle price outliers and build new features.
# Input:   df (DataFrame) - raw listings
# Output:  cleaned DataFrame ready for modeling
# ------------------------------------------------------------
def clean_data(df):
    df = df.copy()
    start_rows = len(df)

    df = df.drop(columns=DROP_COLUMNS)

    df = df.dropna(subset=["price"])
    print(f"\nDropped {start_rows - len(df):,} rows with no price")

    price_cap = df["price"].quantile(PRICE_CAP_QUANTILE)
    before = len(df)
    df = df[(df["price"] >= MIN_PRICE) & (df["price"] <= price_cap)]
    print(f"Dropped {before - len(df):,} price outliers (kept ${MIN_PRICE} to ${price_cap:,.0f} per night)")

    df[TARGET] = np.log1p(df["price"])

    dates = parse_host_since(df["host_since"])
    reference_date = dates.max()
    df["host_years"] = ((reference_date - dates).dt.days / 365.25).round(2)
    df = df.drop(columns=["host_since"])

    for col in TRUE_FALSE_COLUMNS:
        df[col] = df[col].map({"t": 1, "f": 0})

    df["minimum_nights"] = df["minimum_nights"].clip(upper=MAX_MIN_NIGHTS)

    counts = df["property_type"].value_counts()
    rare = counts[counts < RARE_PROPERTY_LIMIT].index
    df["property_type"] = df["property_type"].where(~df["property_type"].isin(rare), "Other")

    df = df.reset_index(drop=True)
    print(f"Clean data: {len(df):,} rows x {df.shape[1]} columns")
    return df


# ------------------------------------------------------------
# Function: split_data
# Purpose: Hold back 20% of listings as a test set the models
#          never see until the final evaluation.
# Input:   df (DataFrame) - cleaned listings
# Output:  X_train, X_test, y_train, y_test
# ------------------------------------------------------------
def split_data(df):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=df["room_type"]
    )
    print(f"\nTrain set: {len(X_train):,} rows | Test set: {len(X_test):,} rows")
    return X_train, X_test, y_train, y_test


# ------------------------------------------------------------
# Function: build_preprocessor
# Purpose: Build the ColumnTransformer that fills missing values,
#          scales numbers and one-hot encodes categories.
# Input:   None
# Output:  ColumnTransformer (unfitted)
# ------------------------------------------------------------
def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


# ------------------------------------------------------------
# Function: plot_price
# Purpose: Show the price distribution before and after the
#          log transform, side by side.
# Input:   df (DataFrame) - cleaned listings, image_name (str)
# Output:  None (saves a PNG)
# ------------------------------------------------------------
def plot_price(df, image_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(df["price"], bins=60, color="#4C72B0")
    axes[0].set_title("Nightly price (capped)")
    axes[0].set_xlabel("Price (USD)")
    axes[0].set_ylabel("Number of listings")
    axes[1].hist(df[TARGET], bins=60, color="#DD8452")
    axes[1].set_title("log(1 + price)")
    axes[1].set_xlabel("log price")
    plt.tight_layout()
    plt.savefig(image_name, dpi=120)
    plt.close()
    print(f"Saved price plot to {image_name}")


# ------------------------------------------------------------
# Function: main
# Purpose: Run the full data-prep stage from raw file to a
#          fitted preprocessing pipeline and saved CSVs.
# Input:   None
# Output:  None
# ------------------------------------------------------------
def main():
    raw = load_data(RAW_FILE)
    explore_data(raw, "Raw LA Airbnb listings", "hist_raw.png")

    clean = clean_data(raw)
    explore_data(clean, "Cleaned LA Airbnb listings", "hist_clean.png")
    plot_price(clean, "price_vs_log_price.png")
    clean.to_csv(CLEAN_FILE, index=False)
    print(f"Saved cleaned data to {CLEAN_FILE}")

    X_train, X_test, y_train, y_test = split_data(clean)
    X_train.assign(**{TARGET: y_train}).to_csv(TRAIN_FILE, index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(TEST_FILE, index=False)
    print(f"Saved {TRAIN_FILE} and {TEST_FILE}")

    preprocessor = build_preprocessor()
    X_train_ready = preprocessor.fit_transform(X_train)
    print(f"\nPipeline check: training features become a {X_train_ready.shape[0]:,} x {X_train_ready.shape[1]} matrix")
    print("Data is ready for modeling.")


if __name__ == "__main__":
    main()
