"""
Feature engineering in one place.

From step 4 on, every notebook builds its model inputs with build_features(),
so the train rows, the evaluation rows and every model see exactly the same columns.
The two final feature sets at the bottom were decided in notebooks/03_features.ipynb.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


# 1. the 21 raw candidate features in five groups (the ablation in 03_features works group by group)
FEATURE_GROUPS = {
    "loyalty_history": ["customer_type", "breuninger_card", "app_user", "newsletter",
                        "past_orders_12m", "return_rate"],
    "demographics": ["gender", "age", "near_store"],
    "engagement": ["sessions_7d", "pages_viewed", "time_on_site_min", "days_since_last_visit"],
    "cart": ["cart_abandoned", "cart_items", "cart_value"],
    "context": ["device", "traffic_source", "category", "brand_tier", "sale_items_viewed"],
}


# 2. derived features, one small function each

def is_returning(df):
    return (df["customer_type"] == "Returning").astype(int)


def log_cart_value(df):
    # log(1 + x) squeezes the long tail (skew 3.0 among carts -> 0.1), 0 stays 0
    return np.log1p(df["cart_value"])


def loyalty_score(df):
    # 0-4: card + app + newsletter + returning. These four travel together (EDA, A5)
    return df["breuninger_card"] + df["app_user"] + df["newsletter"] + is_returning(df)


def owned_channel(df):
    # came in on their own (typed the URL or clicked our email) rather than through paid / third-party traffic
    return df["traffic_source"].isin(["Direct", "Email"]).astype(int)


def avg_item_value(df):
    # EUR per item in the cart; no cart -> 0 (dividing by 0 items would give NaN)
    per_item = df["cart_value"] / df["cart_items"].replace(0, np.nan)
    return per_item.fillna(0)


def log_avg_item_value(df):
    return np.log1p(avg_item_value(df))


def sessions_per_day(df):
    # many sessions AND a recent last visit = a shopper in the middle of a buying streak
    return df["sessions_7d"] / (df["days_since_last_visit"] + 1)


def recent_visit(df):
    return (df["days_since_last_visit"] <= 1).astype(int)


def sale_premium(df):
    # bargain hunting on expensive brands: looked at sale items while browsing premium or luxury
    is_premium = df["brand_tier"].isin(["Premium", "Luxury"])
    return (df["sale_items_viewed"].eq(1) & is_premium).astype(int)


def minutes_per_page(df):
    return df["time_on_site_min"] / df["pages_viewed"]


DERIVED_FEATURES = {
    "is_returning": is_returning,
    "log_cart_value": log_cart_value,
    "loyalty_score": loyalty_score,
    "owned_channel": owned_channel,
    "avg_item_value": avg_item_value,
    "log_avg_item_value": log_avg_item_value,
    "sessions_per_day": sessions_per_day,
    "recent_visit": recent_visit,
    "sale_premium": sale_premium,
    "minutes_per_page": minutes_per_page,
}


# a derived column that stands in for a raw one (so the group ablation still knows where it belongs)
REPLACES = {
    "is_returning": "customer_type",
    "log_cart_value": "cart_value",
}


def columns_in_group(columns, group):
    """The columns of `columns` that belong to `group`, renamed columns included."""
    raw_names = FEATURE_GROUPS[group]
    return [col for col in columns if REPLACES.get(col, col) in raw_names]


# 3. building the model input

def check_no_leak(columns):
    """Stop right away if a post-treatment column (or the id, or the treatment) sneaks into the features."""
    leaks = [col for col in columns if col in config.NEVER_FEATURES]
    if leaks:
        raise ValueError(f"these columns can never be features: {leaks}")


def build_features(df, columns):
    """
    Model input for `columns`, computed from the clean data.
    Raw columns are taken as they are, derived ones (log_cart_value, loyalty_score, ...) are computed.
    Linear and tree models get their own column lists, e.g. log_cart_value vs cart_value.
    """
    check_no_leak(columns)
    X = df.copy()
    for col in columns:
        if col in DERIVED_FEATURES:
            X[col] = DERIVED_FEATURES[col](df)
    return X[list(columns)]


def make_preprocessor(columns, kind):
    """
    Encoding that is fitted inside each fold (never on the full data).
    linear: text columns -> dummies (one level dropped as baseline), numbers -> standardised
    tree:   text columns -> one dummy per level, numbers as they are
    """
    text_cols = [col for col in columns if col in config.CATEGORY_COLS]
    number_cols = [col for col in columns if col not in text_cols]
    if kind == "linear":
        steps = [
            ("text", OneHotEncoder(drop="first", sparse_output=False), text_cols),
            ("numbers", StandardScaler(), number_cols),
        ]
    else:
        steps = [
            ("text", OneHotEncoder(sparse_output=False), text_cols),
            ("numbers", "passthrough", number_cols),
        ]
    return ColumnTransformer(steps, verbose_feature_names_out=False)


# 4. final feature sets (decided in notebooks/03_features.ipynb, see docs/modelling_journal.md)

# logistic regression and friends: 19 columns
# raw 21 - time_on_site_min (near-copy of pages_viewed) - category (noise in B - C, confirmed on fresh folds)
# customer_type -> is_returning (same information as a 0/1), cart_value -> log_cart_value (skew 3.6)
FEATURES_LINEAR = [
    "gender", "age", "is_returning", "breuninger_card", "past_orders_12m", "return_rate",
    "newsletter", "app_user", "near_store", "device", "traffic_source", "brand_tier",
    "sale_items_viewed", "sessions_7d", "pages_viewed", "days_since_last_visit",
    "cart_abandoned", "cart_items", "log_cart_value",
]

# decision tree, random forest, XGBoost: 19 columns
# raw 21 - customer_type (= past_orders_12m > 0) - cart_abandoned (= cart_items > 0), everything else as it came
FEATURES_TREE = [
    "gender", "age", "breuninger_card", "past_orders_12m", "return_rate", "newsletter",
    "app_user", "near_store", "device", "traffic_source", "category", "brand_tier",
    "sale_items_viewed", "sessions_7d", "pages_viewed", "time_on_site_min",
    "days_since_last_visit", "cart_items", "cart_value",
]
