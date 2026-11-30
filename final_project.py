'''
Nina Zhang & Ellie Lin-Stevens
ACAD 191, Fall 2026
nzhang21@usc.edu & elinstev@usc.edu
Final Project
'''

# LA Airbnb Price Prediction (Regression)

'''
Plan:
1. Load the cleaned LA Airbnb listings CSV (inside a try block)
2. Take a quick look at the data: info(), describe(), value_counts(), hist()
3. Look for correlations: scatter_matrix() and corr()
4. Create a stratified training set and test set (StratifiedShuffleSplit on room_type)
5. Separate the predictors and the labels
6. Prepare the data with a Pipeline and a ColumnTransformer
   (SimpleImputer + StandardScaler for numbers, OneHotEncoder for categories)
7. Cross-validate two models: Ridge and RandomForestRegressor
8. Train the Random Forest with the best hyperparameters from our 3 grid searches
9. Evaluate the final model on the test set and compare it to the cross-validation

AI use: see the AI disclosure section in the report.
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# constants
DATA_FILE = "listings_clean.csv"
RAND_STATE = 42
TARGET = "log_price"

NUM_ATTRIBS = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
    "minimum_nights", "availability_365", "number_of_reviews",
    "review_scores_rating", "host_response_rate", "host_years",
    "host_is_superhost", "instant_bookable",
]
CAT_ATTRIBS = [
    "room_type", "property_type", "neighbourhood_group_cleansed",
    "neighbourhood_cleansed", "host_response_time",
]


# ------------------------------------------------------------
# Function: load_data
# Purpose: Read the CSV inside a try block so a missing or
#          broken file prints a message instead of crashing
# Input:   path (str) - location of the CSV file
# Output:  pandas DataFrame, or None if the file could not be read
# ------------------------------------------------------------
def load_data(path):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print("Could not find " + path + ". Put it in the same folder as this script.")
    except pd.errors.ParserError:
        print(path + " is not a readable CSV file.")
    except Exception as e:
        print("Problems: " + str(e))
    else:
        print("Loaded", path, "-", df.shape[0], "rows x", df.shape[1], "columns")
        return df
    return None


# ------------------------------------------------------------
# Function: explore_data
# Purpose: Take a quick look at the data and look for correlations
# Input:   df (DataFrame)
# Output:  None (prints to screen, saves hist_clean.png and scatter_matrix.png)
# ------------------------------------------------------------
def explore_data(df):
    print("\n--- info() ---")
    df.info()

    print("\n--- describe() ---")
    print(df.describe().round(2).to_string())

    print("\n--- value_counts(): room_type ---")
    print(df["room_type"].value_counts())

    # histograms of every numeric attribute
    df.hist(bins=50, figsize=(16, 12))
    plt.suptitle("Cleaned LA Airbnb listings")
    plt.tight_layout()
    plt.savefig("hist_clean.png", dpi=120)
    plt.close()

    # scatter plots of the attributes most correlated with price
    attributes = ["log_price", "accommodates", "bedrooms", "bathrooms", "beds"]
    pd.plotting.scatter_matrix(df[attributes], figsize=(12, 10), alpha=0.2)
    plt.savefig("scatter_matrix.png")
    plt.close()

    # linear correlation of each numeric attribute with the target
    corr_matrix = df.corr(numeric_only=True)
    print("\n--- corr() with log_price ---")
    print(corr_matrix[TARGET].sort_values(ascending=False).round(3))
    print("\nSaved hist_clean.png and scatter_matrix.png")


# ------------------------------------------------------------
# Function: split_data
# Purpose: Stratified sampling so the train and test sets have
#          the same mix of room types as the full dataset
# Input:   df (DataFrame)
# Output:  strat_train_set, strat_test_set (DataFrames)
# ------------------------------------------------------------
def split_data(df):
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RAND_STATE)
    for train_index, test_index in split.split(df, df["room_type"]):
        strat_train_set = df.loc[train_index]
        strat_test_set = df.loc[test_index]
    print("\nTrain set:", len(strat_train_set), "rows | Test set:", len(strat_test_set), "rows")
    return strat_train_set, strat_test_set


# ------------------------------------------------------------
# Function: build_full_pipeline
# Purpose: ColumnTransformer that fills missing values and scales
#          the numeric attributes, and one-hot encodes the categories
# Input:   None
# Output:  ColumnTransformer (not fitted yet)
# ------------------------------------------------------------
def build_full_pipeline():
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("std_scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("one_hot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)),
    ])
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, NUM_ATTRIBS),
        ("cat", cat_pipeline, CAT_ATTRIBS),
    ])
    return full_pipeline


# ------------------------------------------------------------
# Function: display_scores
# Purpose: Print the RMSE of each cross-validation fold, the mean,
#          and the standard deviation
# Input:   name (str), scores (array of RMSE values)
# Output:  None (prints to screen)
# ------------------------------------------------------------
def display_scores(name, scores):
    print("\n" + name)
    print("Scores:", scores.round(4))
    print("Mean:", round(scores.mean(), 4))
    print("Standard deviation:", round(scores.std(), 4))


# ------------------------------------------------------------
# Function: main
# Purpose: Run the full project from loading the data to the
#          final test set results
# Input:   None
# Output:  None
# ------------------------------------------------------------
def main():

    # load and explore the data
    listings = load_data(DATA_FILE)
    if listings is None:
        return
    explore_data(listings)

    # create the training set and test set
    strat_train_set, strat_test_set = split_data(listings)

    # separate the predictors and the labels
    listings_train = strat_train_set[NUM_ATTRIBS + CAT_ATTRIBS]
    listings_labels = strat_train_set[TARGET].copy()

    # prepare the data
    full_pipeline = build_full_pipeline()
    listings_prepared = full_pipeline.fit_transform(listings_train)
    print("Prepared training data:", listings_prepared.shape[0], "rows x",
          listings_prepared.shape[1], "columns")

    # model 1: ridge regression (linear regression with regularization)
    ridge_reg = Ridge(alpha=1.0)
    ridge_scores = cross_val_score(ridge_reg, listings_prepared, listings_labels,
                                 scoring="neg_mean_squared_error", cv=5)
    display_scores("Ridge Regression (RMSE of log price)", np.sqrt(-ridge_scores))

    # model 2: random forest with default hyperparameters
    forest_reg = RandomForestRegressor(random_state=RAND_STATE, n_jobs=-1)
    forest_scores = cross_val_score(forest_reg, listings_prepared, listings_labels,
                                    scoring="neg_mean_squared_error", cv=5)
    display_scores("Random Forest (RMSE of log price)", np.sqrt(-forest_scores))

    # final model: random forest with the best hyperparameters
    # from our 3 grid searches (see the report for each search)
    final_model = RandomForestRegressor(n_estimators=300, max_depth=None,
                                        max_features=0.3, min_samples_leaf=1,
                                        random_state=RAND_STATE, n_jobs=-1)
    final_scores = cross_val_score(final_model, listings_prepared, listings_labels,
                                   scoring="neg_mean_squared_error", cv=5)
    final_cv_rmse = np.sqrt(-final_scores)
    display_scores("Tuned Random Forest (RMSE of log price)", final_cv_rmse)

    # train the final model on the whole training set
    final_model.fit(listings_prepared, listings_labels)

    # which attributes matter most?
    feature_importances = pd.Series(final_model.feature_importances_,
                                    index=full_pipeline.get_feature_names_out())
    print("\n--- Top 10 feature importances ---")
    print(feature_importances.sort_values(ascending=False).head(10).round(3))

    # evaluate on the test set (transform, not fit_transform)
    X_test = strat_test_set[NUM_ATTRIBS + CAT_ATTRIBS]
    y_test = strat_test_set[TARGET].copy()
    X_test_prepared = full_pipeline.transform(X_test)
    final_predictions = final_model.predict(X_test_prepared)

    final_rmse = np.sqrt(mean_squared_error(y_test, final_predictions))
    final_r2 = r2_score(y_test, final_predictions)
    print("\n--- Test set results ---")
    print("Test RMSE (log price):", round(final_rmse, 4))
    print("Test R^2:", round(final_r2, 4))

    # median error in dollars, easier to explain than log RMSE
    dollar_error = np.abs(np.expm1(final_predictions) - np.expm1(y_test))
    print("Median error: $" + str(round(np.median(dollar_error), 2)) + " per night")

    print("\nCV RMSE", round(final_cv_rmse.mean(), 4), "vs Test RMSE", round(final_rmse, 4))


if __name__ == '__main__':
    main()
