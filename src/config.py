"""
Project settings in one place.
Change a number here and every notebook picks it up on the next run.
"""

from pathlib import Path


# 1. paths
# everything hangs off the repo root, so the notebooks run on any laptop
ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = ROOT / "data" / "raw" / "breuninger_retargeting.csv"
CLEAN_FILE = ROOT / "data" / "processed" / "breuninger_clean.csv"

FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
EXPORT_DIR = ROOT / "outputs" / "export"
DOCS_DIR = ROOT / "docs"
FONT_DIR = ROOT / "assets" / "fonts"


# 2. campaign economics (from the codebook)
COST_PER_SHOPPER = 1.50     # EUR per targeted shopper, media + ad-tech, 14-day window
MARGIN_PER_ORDER = 45.0     # EUR contribution margin of one order, after returns

# the ad has to lift a shopper's buying probability by this much just to pay for itself
BREAK_EVEN_UPLIFT = COST_PER_SHOPPER / MARGIN_PER_ORDER    # 0.0333 = 3.33 percentage points


# 3. reproducibility
SEED = 42


# 4. column groups by role
# full description of every column lives in src/data_dictionary.py
ID_COL = "customer_id"

# who the shopper is (known before the test)
PROFILE_COLS = [
    "gender",
    "age",
    "customer_type",
    "breuninger_card",
    "past_orders_12m",
    "return_rate",
    "newsletter",
    "app_user",
    "near_store",
]

# what the shopper did before entering the retargeting pool
BEHAVIOUR_COLS = [
    "device",
    "traffic_source",
    "category",
    "brand_tier",
    "sale_items_viewed",
    "sessions_7d",
    "pages_viewed",
    "time_on_site_min",
    "days_since_last_visit",
    "cart_abandoned",
    "cart_items",
    "cart_value",
]

# the random assignment: 1 = saw retargeting ads, 0 = control group
TREATMENT_COL = "retargeted"

# what happened in the 14 days after assignment
OUTCOME_COLS = ["clicked", "organic_revisit", "converted"]

# the only columns a targeting model is allowed to learn from:
# things we know about a shopper at the moment we decide to retarget them
CANDIDATE_FEATURES = PROFILE_COLS + BEHAVIOUR_COLS

# never use these as features
# id is a label, retargeted is the experiment itself,
# clicked / organic_revisit / converted happen after the decision (post-treatment)
NEVER_FEATURES = [ID_COL, TREATMENT_COL] + OUTCOME_COLS


# 5. data types
# yes/no columns are stored as 1/0 in the clean file, so .mean() gives a rate straight away
YES_NO_COLS = [
    "breuninger_card",
    "newsletter",
    "app_user",
    "sale_items_viewed",
    "cart_abandoned",
    "near_store",
    "retargeted",
    "clicked",
    "organic_revisit",
    "converted",
]

# text columns with a handful of levels
CATEGORY_COLS = ["gender", "customer_type", "device", "traffic_source", "category", "brand_tier"]

# real numbers and counts
NUMERIC_COLS = [
    "age",
    "past_orders_12m",
    "return_rate",
    "sessions_7d",
    "pages_viewed",
    "time_on_site_min",
    "days_since_last_visit",
    "cart_items",
    "cart_value",
]


# 6. display settings
ARM_LABELS = {1: "Retargeted", 0: "Control"}

# fixed level order so every chart and table reads the same way
LEVEL_ORDER = {
    "gender": ["Female", "Male"],
    "customer_type": ["New", "Returning"],
    "device": ["Mobile", "Desktop", "Tablet"],
    "traffic_source": ["Direct", "Organic search", "Paid search", "Social", "Email", "Affiliate"],
    "category": ["Womenswear", "Menswear", "Shoes", "Bags & Accessories", "Beauty", "Home & Living"],
    "brand_tier": ["Contemporary", "Premium", "Luxury"],
}

# default segments for the dashboard export (the export center lets you change this)
DEFAULT_SEGMENT_COLS = [
    "customer_type",
    "breuninger_card",
    "app_user",
    "newsletter",
    "traffic_source",
    "brand_tier",
    "device",
    "category",
]

# smallest group we still report a rate for (smaller groups are too noisy to read)
MIN_GROUP_SIZE = 100


# 7. modelling (step 4 onwards)
# Shane's train / evaluation split, shared by the whole team.
# Everything is fitted and tuned on train; the 5,999 evaluation shoppers are scored once, at the end.
SPLIT_FILE = ROOT / "outputs" / "experiment_validation" / "policy_evaluation_split.csv"

# 5-fold CV inside train, repeated with 3 different shuffles, frozen in a file
# (sklearn versions can shuffle differently, the file never changes)
FOLDS_FILE = ROOT / "data" / "processed" / "folds.csv"
N_FOLDS = 5
FOLD_SEEDS = [42, 43, 44]
CONFIRM_SEEDS = [101, 102, 103]    # fresh folds, only to re-check a lead before we act on it
