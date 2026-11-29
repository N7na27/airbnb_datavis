# Data preparation: what we did and why

Dataset: Inside Airbnb, Los Angeles listings (`listings 4.csv`), 45,533 rows x 25 columns.
Goal: predict a listing's nightly **price** (regression).
After cleaning: **36,932 rows**, split into 29,545 training rows and 7,387 test rows.

## Cleaning choices (use these in the report)

1. **Dropped ID and text columns** (`id`, `name`, `host_id`, `host_name`). They identify a listing or host but say nothing general about price, and a model could just memorise them.
2. **Dropped `license`.** 72% of the values are missing, and the license number itself is a unique code, not a measurable feature.
3. **Dropped the 8,237 listings with no price (18%).** Price is what we are predicting, so a row without it can't be used to train or test. Guessing a price for them would mean training the model on made-up answers.
4. **Removed extreme prices (364 listings).** Prices go from $5 up to $56,425 a night. We kept listings from $10 to $2,500 (the 99th percentile). Anything below $10 is almost certainly a data entry error, and the few listings above $2,500 are luxury mansions or typos that would pull the model's errors way up while representing under 1% of the market.
5. **Predict log(price) instead of price.** Even after capping, prices are heavily right-skewed (most listings are $100-$250, with a long tail up to $2,500). Taking the log makes the distribution close to a bell curve (see `price_vs_log_price.png`), which helps the models treat a $20 error on a $100 room and a $200 error on a $1,000 villa as similar mistakes. Predictions can be turned back into dollars with `exp(x) - 1`.
6. **Turned `host_since` into `host_years`.** The column mixed two formats (Excel day numbers like `42720` and text dates like `20/01/13`). We converted both to real dates, then to "years the host has been on Airbnb", which a model can use as a number.
7. **Converted t/f columns to 1/0** (`host_is_superhost`, `instant_bookable`) so they work as numeric features.
8. **Capped `minimum_nights` at 365.** A few listings require up to 1,124 nights, which is effectively the same as "one year or more".
9. **Grouped rare property types into "Other".** There are 103 property types, many with only a handful of listings. Types with fewer than 100 listings became "Other" so the model isn't learning from tiny groups.
10. **Kept missing values in the other columns for the pipeline to handle** (for example 24% of listings have no review score because they have no reviews yet). Dropping those rows would throw away a quarter of the data.

## Train / test split

20% of listings are set aside as the test set (`random_state=42`), stratified by `room_type` so both sets have the same mix of entire homes, private rooms, shared rooms and hotel rooms. The test set is not touched again until the final evaluation.

## Preprocessing pipeline (ColumnTransformer)

- **Numeric columns** (14): missing values filled with the median, then scaled with `StandardScaler` so features measured in very different units (latitude vs. number of reviews) are comparable.
- **Categorical columns** (5: room type, property type, neighbourhood group, neighbourhood, host response time): missing values filled with the word "missing", then one-hot encoded. Categories with fewer than 30 listings are combined into an "infrequent" group, and categories seen only in the test set are handled safely.
- Fitted on the training set only, which turns it into a 29,545 x 211 feature matrix. Because it lives inside a Pipeline, the same steps run during cross-validation without leaking test information.

## Files

| File | What it is |
|---|---|
| `data_prep.py` | The script (run it in the same folder as `listings 4.csv`) |
| `listings_clean.csv` | All cleaned rows, including `price` and `log_price` |
| `train.csv` / `test.csv` | The 80/20 split, features + `log_price` |
| `hist_raw.png` / `hist_clean.png` | Histograms of every numeric column before and after cleaning |
| `price_vs_log_price.png` | Price distribution before and after the log transform |
