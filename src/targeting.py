"""
Step 7: from scores to a targeting rule, priced in euros.

* decision tables for a classifier: accuracy vs the naive model, confusion matrix at any threshold
* cannibalisation: how many of the retargeted shoppers' orders the ads really caused, and what the reports claim
* the profit curve of a ranking with bootstrap intervals, and the one-standard-error choice of where to stop
* strategy values with Shane's formula, their intervals, and paired bootstrap comparisons
* the sensitivity workbook with live formulas (cost and margin are input cells)
"""

from datetime import datetime

import numpy as np
import pandas as pd
from xlsxwriter.utility import xl_rowcol_to_cell

from src import config, evaluation

MARGIN = config.MARGIN_PER_ORDER
COST = config.COST_PER_SHOPPER


# 1. a classifier at a threshold

def naive_accuracy(y):
    """Accuracy of always predicting the most common answer (here: nobody clicks / nobody buys)."""
    return max(y.mean(), 1 - y.mean())


def confusion_row(y, p, threshold):
    """Flag everyone with p >= threshold, then count hits and misses."""
    flag = p >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    tn = int((~flag & (y == 0)).sum())
    return {
        "threshold": threshold,
        "flagged_share": flag.mean(),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": (tp + tn) / len(y),
        "precision": tp / (tp + fp) if tp + fp > 0 else np.nan,
        "recall": tp / (tp + fn),
    }


# 2. cannibalisation

def incremental_share(y, t):
    """
    Share of the retargeted shoppers' orders that the ads caused: (rate with ads - rate without) / rate with ads.
    95% interval from the delta method (each arm's rate has its own sampling noise).
    """
    rate_with = y[t == 1].mean()
    rate_without = y[t == 0].mean()
    var_with = rate_with * (1 - rate_with) / (t == 1).sum()
    var_without = rate_without * (1 - rate_without) / (t == 0).sum()
    share = 1 - rate_without / rate_with
    # derivative of 1 - p0/p1: d/dp1 = p0/p1^2, d/dp0 = -1/p1
    se = np.sqrt((rate_without / rate_with ** 2) ** 2 * var_with + (1 / rate_with) ** 2 * var_without)
    return {"rate_with_ads": rate_with, "rate_without_ads": rate_without,
            "share_caused": share, "low": share - 1.96 * se, "high": share + 1.96 * se}


def attribution_table(y, t, clicked, margin=MARGIN, cost=COST):
    """
    Margin per EUR 1 spent on the retargeted shoppers, three ways of counting orders:
    * every order of a retargeted shopper (what view-through attribution claims)
    * orders of shoppers who clicked an ad (what last-click attribution claims)
    * orders the ads caused (retargeted minus control, scaled to the retargeted shoppers): the truth
    """
    treated = t == 1
    spend = cost * treated.sum()
    rate_with = y[treated].mean()
    rate_without = y[~treated].mean()
    se = np.sqrt(rate_with * (1 - rate_with) / treated.sum() + rate_without * (1 - rate_without) / (~treated).sum())
    orders = {
        "every order of a retargeted shopper": y[treated].sum(),
        "orders after a click": (y[treated] * clicked[treated]).sum(),
        "orders the ads caused": (rate_with - rate_without) * treated.sum(),
    }
    rows = []
    for name, count in orders.items():
        row = {"counting": name, "orders": count, "margin_per_euro": margin * count / spend}
        if name == "orders the ads caused":
            row["low"] = margin * (rate_with - rate_without - 1.96 * se) * treated.sum() / spend
            row["high"] = margin * (rate_with - rate_without + 1.96 * se) * treated.sum() / spend
        rows.append(row)
    return pd.DataFrame(rows)


# 3. the profit curve of a ranking

def coverage_and_uplift(y, t, score, ids, shares):
    """
    For each share: coverage (top k / n) and the uplift inside the top k, ranked by score (ties by id).
    Same top-k rule as evaluation.top_share, same uplift as Shane's evaluator, sorted once for speed.
    """
    order = evaluation.rank_order(score, ids)
    y_sorted = y[order]
    t_sorted = t[order]
    n_treated = np.cumsum(t_sorted)
    n_control = np.cumsum(1 - t_sorted)
    buyers_treated = np.cumsum(y_sorted * t_sorted)
    buyers_control = np.cumsum(y_sorted * (1 - t_sorted))
    coverage = []
    uplift = []
    for share in shares:
        k = int(round(share * len(y)))
        coverage.append(k / len(y))
        uplift.append(buyers_treated[k - 1] / n_treated[k - 1] - buyers_control[k - 1] / n_control[k - 1])
    return np.array(coverage), np.array(uplift)


def net_per_1000(coverage, uplift, margin=MARGIN, cost=COST):
    """Shane's formula: net EUR per 1,000 shoppers in the pool."""
    return 1000 * coverage * (margin * uplift - cost)


def profit_curve(y, t, score, ids, shares, margin=MARGIN, cost=COST):
    """Spend, extra orders, net and return per euro at every share targeted, plus the return of each extra step."""
    coverage, uplift = coverage_and_uplift(y, t, score, ids, shares)
    table = pd.DataFrame({"share_targeted": shares, "coverage": coverage, "uplift_in_target": uplift})
    table["extra_orders_per_1000"] = 1000 * coverage * uplift
    table["spend_per_1000"] = 1000 * cost * coverage
    table["net_per_1000"] = net_per_1000(coverage, uplift, margin, cost)
    table["margin_per_euro"] = margin * table["extra_orders_per_1000"] / table["spend_per_1000"]
    # the step from the previous share to this one: what the extra shoppers bring back per euro
    step_orders = table["extra_orders_per_1000"].diff().fillna(table["extra_orders_per_1000"])
    step_spend = table["spend_per_1000"].diff().fillna(table["spend_per_1000"])
    table["step_margin_per_euro"] = margin * step_orders / step_spend
    return table


def bootstrap_curve(y, t, score, ids, shares, n_boot=1000, seed=config.SEED):
    """Coverage and uplift at every share on n_boot resamples of the shoppers. Returns two (n_boot x shares) arrays."""
    rng = np.random.default_rng(seed)
    n = len(y)
    coverages = np.zeros((n_boot, len(shares)))
    uplifts = np.zeros((n_boot, len(shares)))
    for b in range(n_boot):
        pick = rng.integers(0, n, n)
        coverages[b], uplifts[b] = coverage_and_uplift(y[pick], t[pick], score[pick], ids[pick], shares)
    return coverages, uplifts


def one_se_choice(net, net_boot, shares):
    """
    The one-standard-error rule: find the share with the highest net, take the bootstrap SD of its net,
    then pick the SMALLEST share whose net is within one SD of the best. Same money, less spend.
    """
    best = int(np.argmax(net))
    se = net_boot[:, best].std()
    within = np.where(net >= net[best] - se)[0]
    choice = int(within.min())
    return {"best_share": shares[best], "best_net": net[best], "se": se,
            "chosen_share": shares[choice], "chosen_net": net[choice], "chosen_index": choice}


# 4. strategies, priced with Shane's formula

def strategy_value(y, t, target, margin=MARGIN, cost=COST):
    """
    Net EUR per 1,000 shoppers if we retarget `target`, with a 95% interval
    (within-arm variance, conditional on the observed coverage, like Shane's evaluator).
    """
    in_treated = target & (t == 1)
    in_control = target & (t == 0)
    rate_with = y[in_treated].mean()
    rate_without = y[in_control].mean()
    uplift = rate_with - rate_without
    se = np.sqrt(rate_with * (1 - rate_with) / in_treated.sum() + rate_without * (1 - rate_without) / in_control.sum())
    coverage = target.mean()
    return {
        "coverage": coverage,
        "retargeted_in_target": int(in_treated.sum()),
        "control_in_target": int(in_control.sum()),
        "rate_with_ads": rate_with,
        "rate_without_ads": rate_without,
        "uplift": uplift,
        "uplift_low": uplift - 1.96 * se,
        "uplift_high": uplift + 1.96 * se,
        "extra_orders_per_1000": 1000 * coverage * uplift,
        "spend_per_1000": 1000 * cost * coverage,
        "net_per_1000": net_per_1000(coverage, uplift, margin, cost),
        "net_low": net_per_1000(coverage, uplift - 1.96 * se, margin, cost),
        "net_high": net_per_1000(coverage, uplift + 1.96 * se, margin, cost),
        "margin_per_euro": margin * uplift / cost,
    }


def bootstrap_strategies(y, t, targets, n_boot=1000, seed=config.SEED, margin=MARGIN, cost=COST):
    """
    Net per 1,000 of every strategy on the same n_boot resamples of the shoppers (so comparisons are paired).
    Each strategy's audience stays the one decided before the resampling. targets: name -> 0/1 array.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        y_b = y[pick]
        t_b = t[pick]
        row = {}
        for name, target in targets.items():
            target_b = target[pick]
            if target_b.sum() == 0:
                row[name] = 0.0
                continue
            uplift = y_b[target_b & (t_b == 1)].mean() - y_b[target_b & (t_b == 0)].mean()
            row[name] = net_per_1000(target_b.mean(), uplift, margin, cost)
        rows.append(row)
    return pd.DataFrame(rows)


# 5. the sensitivity workbook

def write_sensitivity_workbook(path, curves, strategies, grid, margin=MARGIN, cost=COST):
    """
    Excel file for the dashboard. Cost and margin are input cells on the first sheet; every euro figure
    on the other sheets is a live formula pointing at them (the computed value is cached, so tools that
    only read values still get numbers).
    """
    import xlsxwriter

    path.parent.mkdir(parents=True, exist_ok=True)
    book = xlsxwriter.Workbook(str(path))
    book.set_properties({"created": datetime(2026, 12, 15)})   # fixed date: the file only changes when the numbers do (no noise in git)
    mono = {"font_name": "JetBrains Mono", "font_size": 10}
    header = book.add_format({**mono, "bold": True, "font_color": "#F7F7F5", "bg_color": "#0B0B0B"})
    body = book.add_format(mono)
    euro = book.add_format({**mono, "num_format": "#,##0"})
    euro2 = book.add_format({**mono, "num_format": "0.00"})
    share = book.add_format({**mono, "num_format": "0.0%"})
    points = book.add_format({**mono, "num_format": "0.00%"})
    input_cell = book.add_format({**mono, "bold": True, "bg_color": "#E4E4E1", "num_format": "0.00"})

    # sheet 1: the two inputs
    inputs = book.add_worksheet("inputs")
    inputs.set_column(0, 0, 44)
    inputs.set_column(1, 1, 14)
    inputs.write(0, 0, "assumption", header)
    inputs.write(0, 1, "value", header)
    inputs.write(1, 0, "cost of retargeting one shopper (EUR)", body)
    inputs.write(1, 1, cost, input_cell)
    inputs.write(2, 0, "contribution margin of one order (EUR)", body)
    inputs.write(2, 1, margin, input_cell)
    inputs.write(3, 0, "break-even uplift = cost / margin", body)
    inputs.write_formula(3, 1, "=B2/B3", points, cost / margin)
    inputs.write(5, 0, "change B2 or B3: every euro on the other sheets follows", body)
    cost_ref = "inputs!$B$2"
    margin_ref = "inputs!$B$3"

    def write_table(name, table, static_formats, formulas):
        """static_formats: column -> format. formulas: column -> (function(row_cells) -> formula, format, cached column)."""
        sheet = book.add_worksheet(name)
        columns = list(static_formats) + list(formulas)
        for j, col in enumerate(columns):
            sheet.write(0, j, col, header)
            sheet.set_column(j, j, max(len(col) + 2, 12))
        for i, row in enumerate(table.itertuples(index=False), start=1):
            values = row._asdict()
            cells = {col: xl_rowcol_to_cell(i, columns.index(col)) for col in columns}
            for col, fmt in static_formats.items():
                sheet.write(i, columns.index(col), values[col], fmt)
            for col, (make_formula, fmt, cached_col) in formulas.items():
                sheet.write_formula(i, columns.index(col), make_formula(cells), fmt, float(values[cached_col]))
        sheet.freeze_panes(1, 0)

    # sheets 2+: the profit curve of the uplift ranking (curves: sheet name -> table)
    for sheet_name, curve in curves.items():
        write_table(
            sheet_name,
            curve,
            {"share_targeted": share, "coverage": share, "uplift_in_target": points},
            {
                "extra_orders_per_1000": (lambda c: f"=1000*{c['coverage']}*{c['uplift_in_target']}", euro2, "extra_orders_per_1000"),
                "spend_per_1000": (lambda c: f"=1000*{cost_ref}*{c['coverage']}", euro, "spend_per_1000"),
                "net_per_1000": (lambda c: f"={margin_ref}*{c['extra_orders_per_1000']}-{c['spend_per_1000']}", euro, "net_per_1000"),
                "margin_per_euro": (lambda c: f"={margin_ref}*{c['extra_orders_per_1000']}/{c['spend_per_1000']}", euro2, "margin_per_euro"),
            },
        )

    # sheet 3: every strategy on the evaluation shoppers
    write_table(
        "strategies_evaluation",
        strategies,
        {"strategy": body, "coverage": share, "uplift": points, "uplift_low": points, "uplift_high": points},
        {
            "extra_orders_per_1000": (lambda c: f"=1000*{c['coverage']}*{c['uplift']}", euro2, "extra_orders_per_1000"),
            "spend_per_1000": (lambda c: f"=1000*{cost_ref}*{c['coverage']}", euro, "spend_per_1000"),
            "net_per_1000": (lambda c: f"=1000*{c['coverage']}*({margin_ref}*{c['uplift']}-{cost_ref})", euro, "net_per_1000"),
            "net_low": (lambda c: f"=1000*{c['coverage']}*({margin_ref}*{c['uplift_low']}-{cost_ref})", euro, "net_low"),
            "net_high": (lambda c: f"=1000*{c['coverage']}*({margin_ref}*{c['uplift_high']}-{cost_ref})", euro, "net_high"),
        },
    )

    # sheet 4: the scenario grid (static: each cell is its own optimisation)
    sheet = book.add_worksheet("scenario_grid")
    columns = list(grid.columns)
    for j, col in enumerate(columns):
        sheet.write(0, j, col, header)
        sheet.set_column(j, j, max(len(col) + 2, 12))
    for i, row in enumerate(grid.itertuples(index=False), start=1):
        for j, value in enumerate(row):
            fmt = share if "share" in columns[j] else euro2 if columns[j] in ("cost", "margin") else euro
            if columns[j] in ("break_even",):
                fmt = points
            sheet.write(i, j, value, fmt)
    sheet.freeze_panes(1, 0)

    book.close()
    return path
