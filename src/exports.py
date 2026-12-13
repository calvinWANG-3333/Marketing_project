"""
Everything the export center can produce.

Each table and figure has a short name. The export center notebook picks names
from the two catalogues below, builds them from the clean data and saves them to outputs/export/.
New steps of the project add their own entries here.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, helpers, plots


TABLE_CATALOGUE = {
    "data_dictionary": "Every column: role, meaning, allowed values, how the models may use it",
    "health_checks": "Data quality tests with PASS / FAIL (saved by 01_eda, Part 0)",
    "shares": "Share of shoppers in each level of every profile and behaviour column",
    "numeric_summary": "Mean, median, min, max, skew and share of zeros for every numeric column",
    "outcomes_by_arm": "Click, organic revisit and order rates: retargeted vs control",
    "purchase_paths": "Where every shopper ended up after 14 days, per arm",
    "segment_outcomes": "Outcomes per arm for every level of SEGMENT_COLS (rates are live Excel formulas)",
    "loyalty_overlap": "New vs returning: share with each loyalty flag, traffic source mix",
    "rate_by_level": "Click rate (retargeted) and buy-anyway rate (control) per group of every feature",
    "signal_auc": "Single-feature AUC for clicking and for buying anyway",
    "vif": "Variance inflation factor per feature",
}

FIGURE_CATALOGUE = {
    "variable_roles": "Map of the 26 columns by role and by when they are known",
    "profile_shares": "Who the shoppers are: yes/no and text columns",
    "profile_numeric": "Age, past orders, return rate",
    "behaviour_shares": "Device, channel, category, brand tier, sale items, cart",
    "behaviour_numeric": "Sessions, pages, time on site, recency, cart items, cart value",
    "outcomes_by_arm": "Click / organic revisit / order rates by arm",
    "purchase_paths": "Where everyone went in the 14 days, by arm",
    "loyalty_overlap": "New vs returning shoppers: loyalty flags and traffic sources",
    "segment_charts": "One chart per column in SEGMENT_COLS: order rate by arm + click rate",
    "signal_ranking": "Which features separate clickers, and buyers-anyway",
    "correlation": "Correlation heatmap of the numeric and yes/no columns",
    "vif": "Variance inflation factor bars",
    "leakage": "Leakage scan: why organic_revisit can never be a feature",
}


# 1. small builders shared by tables and figures

def split_cols(cols):
    """Text and yes/no columns go to share panels, numeric ones to histograms."""
    share_cols = [col for col in cols if col not in config.NUMERIC_COLS]
    numeric_cols = [col for col in cols if col in config.NUMERIC_COLS]
    return share_cols, numeric_cols


def signal_auc(clean):
    treated = clean[clean[config.TREATMENT_COL] == 1]
    control = clean[clean[config.TREATMENT_COL] == 0]
    click_auc = helpers.single_feature_auc(treated, config.CANDIDATE_FEATURES, "clicked")
    conv_auc = helpers.single_feature_auc(control, config.CANDIDATE_FEATURES, "converted")
    return click_auc, conv_auc


def all_rates_by_level(clean):
    treated = clean[clean[config.TREATMENT_COL] == 1]
    control = clean[clean[config.TREATMENT_COL] == 0]
    pieces = []
    for col in config.CANDIDATE_FEATURES:
        pieces.append(helpers.rate_by_level(treated, col, "clicked"))
        pieces.append(helpers.rate_by_level(control, col, "converted"))
    return pd.concat(pieces, ignore_index=True)


def correlation_frame(clean):
    """Numeric and yes/no features plus two text columns turned into flags."""
    frame = clean[config.NUMERIC_COLS + [c for c in helpers.OVERLAP_FLAGS]].copy()
    frame["is_returning"] = (clean["customer_type"] == "Returning").astype(int)
    frame["is_female"] = (clean["gender"] == "Female").astype(int)
    return frame


# 2. tables

def build_table(name, clean, segment_cols):
    if name == "data_dictionary":
        return helpers.dictionary_table()
    if name == "health_checks":
        return pd.read_csv(config.TABLE_DIR / "health_checks.csv")
    if name == "shares":
        share_cols, _ = split_cols(config.CANDIDATE_FEATURES)
        return helpers.share_table(clean, share_cols)
    if name == "numeric_summary":
        return helpers.numeric_summary(clean, config.NUMERIC_COLS)
    if name == "outcomes_by_arm":
        return helpers.outcome_table(clean)
    if name == "purchase_paths":
        return helpers.purchase_paths(clean)
    if name == "segment_outcomes":
        return helpers.segment_outcomes(clean, segment_cols)
    if name == "loyalty_overlap":
        flag_table, source_table = helpers.loyalty_overlap(clean)
        return helpers.overlap_long(flag_table, source_table)
    if name == "rate_by_level":
        return all_rates_by_level(clean)
    if name == "signal_auc":
        click_auc, conv_auc = signal_auc(clean)
        merged = click_auc.rename(columns={"auc": "auc_click_retargeted"}).merge(
            conv_auc.rename(columns={"auc": "auc_buy_anyway_control"}), on="feature")
        return merged
    if name == "vif":
        return helpers.vif_table(clean, config.CANDIDATE_FEATURES)
    raise ValueError(f"unknown table: {name}. Pick one from TABLE_CATALOGUE.")


# 3. figures (a name can produce more than one figure, e.g. segment_charts)

def build_figures(name, clean, segment_cols):
    """Returns a list of (file name, figure)."""
    dictionary = helpers.dictionary_table()
    units = dict(zip(dictionary["column"], dictionary["unit"]))

    if name == "variable_roles":
        return [("variable_roles", plots.plot_variable_roles(dictionary))]
    if name == "profile_shares":
        share_cols, _ = split_cols(config.PROFILE_COLS)
        shares = helpers.share_table(clean, share_cols)
        return [(name, plots.plot_share_panels(shares, share_cols, "PART A · WHO THEY ARE", "WHO ARE THE SHOPPERS"))]
    if name == "profile_numeric":
        _, numeric_cols = split_cols(config.PROFILE_COLS)
        return [(name, plots.plot_histograms(clean, numeric_cols, "PART A · WHO THEY ARE", "AGE, ORDERS, RETURNS", units))]
    if name == "behaviour_shares":
        share_cols, _ = split_cols(config.BEHAVIOUR_COLS)
        shares = helpers.share_table(clean, share_cols)
        return [(name, plots.plot_share_panels(shares, share_cols, "PART A · THE LAST SESSION", "WHAT THEY LOOKED AT"))]
    if name == "behaviour_numeric":
        _, numeric_cols = split_cols(config.BEHAVIOUR_COLS)
        return [(name, plots.plot_histograms(clean, numeric_cols, "PART A · BEFORE THE POOL", "HOW HARD THEY SHOPPED", units))]
    if name == "outcomes_by_arm":
        return [(name, plots.plot_outcomes_by_arm(helpers.outcome_table(clean)))]
    if name == "purchase_paths":
        return [(name, plots.plot_purchase_paths(helpers.purchase_paths(clean)))]
    if name == "loyalty_overlap":
        flag_table, source_table = helpers.loyalty_overlap(clean)
        return [(name, plots.plot_overlap(flag_table, source_table))]
    if name == "segment_charts":
        segments = helpers.segment_outcomes(clean, segment_cols)
        return [(f"segment_{col}", plots.plot_segment_outcomes(segments, col)) for col in segment_cols]
    if name == "signal_ranking":
        click_auc, conv_auc = signal_auc(clean)
        return [(name, plots.plot_signal_ranking(click_auc, conv_auc))]
    if name == "correlation":
        corr = correlation_frame(clean).corr()
        return [(name, plots.plot_corr_heatmap(corr))]
    if name == "vif":
        return [(name, plots.plot_vif(helpers.vif_table(clean, config.CANDIDATE_FEATURES)))]
    if name == "leakage":
        control = clean[clean[config.TREATMENT_COL] == 0]
        auc = helpers.single_feature_auc(control, config.CANDIDATE_FEATURES + ["organic_revisit"], "converted")
        return [(name, plots.plot_leakage(auc, leak_cols=["organic_revisit"]))]
    raise ValueError(f"unknown figure: {name}. Pick one from FIGURE_CATALOGUE.")


# 4. one call does the whole export

def run_export(tables, figures, segment_cols, transparent=False, folder=None):
    """Build the chosen tables and figures and save everything into outputs/export/."""
    folder = folder or config.EXPORT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    clean = helpers.load_clean()
    saved = []

    sheets = {}
    for name in tables:
        table = build_table(name, clean, segment_cols)
        sheets[name] = table
        saved.append(helpers.save_table(table, name, folder))
    if sheets:
        saved.append(helpers.write_excel(sheets, folder / "dashboard_export.xlsx"))

    for name in figures:
        for file_name, fig in build_figures(name, clean, segment_cols):
            saved.append(plots.save_fig(fig, file_name, folder, transparent=transparent))
            plt.close(fig)     # keep the notebook light, the PNGs are on disk

    return saved
