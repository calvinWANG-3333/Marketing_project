"""
Chart style and chart functions.

The look: monochrome on paper, one extra-wide heavy headline in caps,
JetBrains Mono for numbers, ticks and captions, 1px rules as structure, square corners.
Red (#C8102E) is kept for the one state that needs an alarm, always with a word next to it.
Fonts ship with the repo (assets/fonts), so charts look the same on every laptop.
"""

import logging
import math
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from src import config


# 1. palette
INK = "#0B0B0B"
PAPER = "#F7F7F5"
CONCRETE = "#E4E4E1"
HAIRLINE = "#C2C2BD"
GREY = "#9A9A98"
MUTED = "#6E6E68"
ALARM = "#C8102E"

TREATED_COLOR = INK
CONTROL_COLOR = GREY

# paper -> ink, for heatmaps; empty cells stay paper
INK_RAMP = LinearSegmentedColormap.from_list("paper_to_ink", [PAPER, INK]).with_extremes(bad=PAPER)

SOURCE_NOTE = "SOURCE · BREUNINGER RETARGETING TEST · 20,000 SHOPPERS · SIMULATED TEACHING DATA"


# 2. fonts
HEADLINE_FONT_FILE = config.FONT_DIR / "ArchivoExpanded-Black.ttf"
MONO_FONT_FILES = [config.FONT_DIR / "JetBrainsMono-Regular.ttf", config.FONT_DIR / "JetBrainsMono-Bold.ttf"]
MONO_FAMILY = ["JetBrains Mono", "DejaVu Sans Mono"]
SANS_FAMILY = ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]


def set_style():
    """Register the bundled fonts and set matplotlib defaults. Call once at the top of a notebook."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # quiet when Helvetica isn't installed
    for path in MONO_FONT_FILES + [HEADLINE_FONT_FILE]:
        if path.exists():
            font_manager.fontManager.addfont(str(path))

    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "font.family": MONO_FAMILY,
        "font.size": 8.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 3,
        "xtick.major.width": 0.8,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "figure.dpi": 100,
        "savefig.dpi": 200,
    })


def headline_font(size=22):
    if HEADLINE_FONT_FILE.exists():
        return FontProperties(fname=str(HEADLINE_FONT_FILE), size=size)
    return FontProperties(family=SANS_FAMILY, weight="bold", size=size)


def mono(size=8.5, bold=False):
    return FontProperties(family=MONO_FAMILY, size=size, weight="bold" if bold else "normal")


def sans(size=10, bold=False):
    return FontProperties(family=SANS_FAMILY, size=size, weight="bold" if bold else "normal")


# 3. layout helpers
HEADER_IN = 1.55    # inches on top for rule + kicker + headline
FOOTER_IN = 0.85    # inches at the bottom for tick labels + the source line
EDGE_IN = 0.35      # where the header text starts on the left


def new_figure(width, height, nrows=1, ncols=1, left_in=1.2, right_in=0.4,
               hspace=0.5, wspace=0.35, bottom_extra_in=0.0, top_extra_in=0.0, height_ratios=None):
    """Empty figure with room reserved for the header and the source line."""
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(
        nrows, ncols,
        left=left_in / width,
        right=1 - right_in / width,
        top=1 - (HEADER_IN + top_extra_in) / height,
        bottom=(FOOTER_IN + bottom_extra_in) / height,
        hspace=hspace,
        wspace=wspace,
        height_ratios=height_ratios,
    )
    axes = [fig.add_subplot(grid[row, col]) for row in range(nrows) for col in range(ncols)]
    return fig, axes


def add_header(fig, kicker, headline, note=SOURCE_NOTE, size=22):
    """1px rule, small mono kicker, heavy wide headline, source line at the bottom."""
    width, height = fig.get_size_inches()
    x = EDGE_IN / width
    rule_y = 1 - 0.25 / height
    fig.add_artist(Line2D([x, 1 - EDGE_IN / width], [rule_y, rule_y], color=INK, linewidth=1.2))
    fig.text(x, rule_y - 0.12 / height, kicker.upper(), fontproperties=mono(8), color=MUTED, va="top")
    fig.text(x, rule_y - 0.36 / height, headline.upper(), fontproperties=headline_font(size), color=INK, va="top")
    if note:
        fig.text(x, 0.18 / height, note.upper(), fontproperties=mono(6.5), color=MUTED, va="bottom")


def panel_title(ax, text):
    ax.set_title(text.upper(), fontproperties=mono(8.5, bold=True), loc="left", pad=10, color=INK)


def hide_spines(ax, keep_bottom=False):
    for side, spine in ax.spines.items():
        spine.set_visible(keep_bottom and side == "bottom")


def wrap(text, width):
    return "\n".join(textwrap.wrap(str(text), width))


def pct(value, digits=1):
    return f"{value * 100:.{digits}f}%"


def save_fig(fig, name, folder=None, transparent=False):
    """Save as PNG (200 dpi). transparent=True drops the paper background, handy for slides."""
    folder = folder or config.FIG_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    if transparent:
        fig.savefig(path, transparent=True)
    else:
        fig.savefig(path, facecolor=fig.get_facecolor())
    return path


# 4. Part A charts

ROLE_BLOCKS = [
    # (block title, when it's known, role in the dictionary, share of the width)
    ("ID", "LABEL ONLY", "ID", 0.12),
    ("WHO THEY ARE", "BEFORE THE TEST", "Profile", 0.22),
    ("WHAT THEY DID", "BEFORE THE TEST", "Behaviour", 0.24),
    ("EXPERIMENT", "RANDOM ASSIGNMENT", "Treatment", 0.16),
    ("WHAT HAPPENED", "14 DAYS AFTER", "Outcome", 0.26),
]

OUTCOME_TAGS = {
    "clicked": "CLICK MODEL TARGET",
    "organic_revisit": "LEAK IF USED",
    "converted": "MAIN TARGET",
}


def plot_variable_roles(dictionary):
    """Every column, sorted by role and by when it becomes known."""
    fig = plt.figure(figsize=(13, 7.0))
    width, height = fig.get_size_inches()
    bottom_in = FOOTER_IN + 0.55
    ax = fig.add_axes([
        EDGE_IN / width,
        bottom_in / height,
        1 - 2 * EDGE_IN / width,
        1 - (HEADER_IN + bottom_in) / height,
    ])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    gap = 0.012
    x0 = 0.0
    block_edges = {}
    for title, timing, role, block_width in ROLE_BLOCKS:
        cols = dictionary.loc[dictionary["role"] == role, "column"].tolist()
        is_outcome = role == "Outcome"
        text_color = PAPER if is_outcome else INK
        sub_color = GREY if is_outcome else MUTED
        pad = 0.012 if is_outcome else 0.0
        right = x0 + block_width - gap

        if is_outcome:
            ax.add_patch(Rectangle((x0, 0), block_width - gap, 1.02, facecolor=INK, edgecolor="none", clip_on=False))
        ax.plot([x0, right], [1.02, 1.02], color=INK, linewidth=1.4, clip_on=False)

        ax.text(x0 + pad, 0.965, title, fontproperties=mono(9.5, bold=True), color=text_color, va="top")
        ax.text(x0 + pad, 0.905, f"{timing} · {len(cols)}", fontproperties=mono(7.5), color=sub_color, va="top")

        y = 0.80
        for col in cols:
            ax.text(x0 + pad, y, col, fontproperties=mono(9), color=text_color, va="top")
            if is_outcome:
                ax.text(right - pad, y, OUTCOME_TAGS.get(col, ""), fontproperties=mono(7), color=GREY,
                        va="top", ha="right")
            y -= 0.062

        if is_outcome:
            # the one alarm state on this chart, with its word
            ax.text(x0 + pad, 0.05, " NEVER A FEATURE ", fontproperties=mono(8.5, bold=True), color=PAPER,
                    va="bottom", bbox=dict(facecolor=ALARM, edgecolor="none", boxstyle="square,pad=0.4"))

        block_edges[role] = (x0, right)
        x0 += block_width

    # brackets under the blocks: what a model may learn from vs what only exists afterwards
    brackets = [
        (block_edges["Profile"][0], block_edges["Behaviour"][1], "KNOWN WHEN WE DECIDE WHO TO RETARGET  ·  MODEL INPUTS"),
        (block_edges["Treatment"][0], block_edges["Treatment"][1], "THE DECISION ITSELF"),
        (block_edges["Outcome"][0], block_edges["Outcome"][1], "ONLY KNOWN AFTERWARDS"),
    ]
    for start, end, label in brackets:
        ax.plot([start, end], [-0.06, -0.06], color=INK, linewidth=1, clip_on=False)
        ax.plot([start, start], [-0.06, -0.035], color=INK, linewidth=1, clip_on=False)
        ax.plot([end, end], [-0.06, -0.035], color=INK, linewidth=1, clip_on=False)
        ax.text(start, -0.09, label, fontproperties=mono(7.5), color=MUTED, va="top", clip_on=False)

    add_header(fig, "DATA DICTIONARY · 26 COLUMNS · 5 ROLES", "KNOWN BEFORE. KNOWN AFTER.")
    return fig


def plot_share_panels(shares, cols, kicker, headline, ncols=3):
    """One small panel per column: share of shoppers in each level, as filled bars on a 100% track."""
    nrows = math.ceil(len(cols) / ncols)
    n_levels = {col: len(shares[shares["column"] == col]) for col in cols}
    row_levels = [max(n_levels[col] for col in cols[r * ncols:(r + 1) * ncols]) for r in range(nrows)]
    row_heights = [0.30 * levels + 0.35 for levels in row_levels]
    gap_in = 0.8
    height = HEADER_IN + FOOTER_IN + sum(row_heights) + (nrows - 1) * gap_in
    mean_row = sum(row_heights) / nrows
    fig, axes = new_figure(13, height, nrows, ncols, left_in=1.65, right_in=0.5,
                           hspace=gap_in / mean_row, wspace=0.75, height_ratios=row_heights)

    for i, (ax, col) in enumerate(zip(axes, cols)):
        max_levels = row_levels[i // ncols]
        part = shares[shares["column"] == col]
        levels = part["level"].tolist()
        values = part["share"].to_numpy()
        positions = np.arange(len(levels))

        ax.barh(positions, np.ones(len(levels)), color=CONCRETE, height=0.62)
        ax.barh(positions, values, color=INK, height=0.62)
        for pos, value in zip(positions, values):
            ax.text(1.04, pos, pct(value), va="center", fontproperties=mono(8))

        ax.set_yticks(positions, labels=levels)
        ax.set_ylim(max_levels - 0.5, -0.5)    # same bar thickness in every panel, first level on top
        ax.set_xlim(0, 1.32)
        ax.set_xticks([])
        hide_spines(ax)
        panel_title(ax, col)

    for ax in axes[len(cols):]:
        ax.axis("off")

    add_header(fig, kicker, headline)
    return fig


def plot_histograms(df, cols, kicker, headline, units=None, ncols=3):
    """One histogram per numeric column, median marked, share of zeros called out when it's big."""
    units = units or {}
    nrows = math.ceil(len(cols) / ncols)
    panel_in = 1.9
    gap_in = 0.95
    height = HEADER_IN + FOOTER_IN + nrows * panel_in + (nrows - 1) * gap_in
    fig, axes = new_figure(13, height, nrows, ncols, left_in=0.5, right_in=0.5,
                           hspace=gap_in / panel_in, wspace=0.18)

    for ax, col in zip(axes, cols):
        values = df[col]
        is_whole = pd.api.types.is_integer_dtype(values)
        if is_whole:
            # bars sit on whole numbers; wide ranges (age) get 2-year bars instead of uneven ones
            step = max(1, math.ceil((values.max() - values.min() + 1) / 40))
            bins = np.arange(values.min(), values.max() + step + 1, step) - 0.5
        else:
            bins = 30
        ax.hist(values, bins=bins, color=INK, edgecolor=PAPER, linewidth=0.4)
        if is_whole:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        median = values.median()
        top = ax.get_ylim()[1]
        ax.set_ylim(0, top * 1.22)      # headroom so the labels never sit on a bar
        ax.axvline(median, color=MUTED, linestyle=(0, (3, 2)), linewidth=1)
        median_text = f"{median:.0f}" if median >= 10 or median == int(median) else f"{median:.2f}"
        ax.text(median, top * 1.20, f" MEDIAN {median_text}", fontproperties=mono(7.5), color=MUTED, va="top")

        zero_share = (values == 0).mean()
        if zero_share >= 0.2:
            ax.text(0.98, 0.98, f"{pct(zero_share, 0)} ARE 0", transform=ax.transAxes, ha="right", va="top",
                    fontproperties=mono(7.5), color=MUTED)

        ax.set_yticks([])
        hide_spines(ax, keep_bottom=True)
        unit = units.get(col, "")
        panel_title(ax, f"{col} · {unit}" if unit else col)

    for ax in axes[len(cols):]:
        ax.axis("off")

    add_header(fig, kicker, headline)
    return fig


OUTCOME_METRICS = [
    ("click_rate", "CLICKED AN AD"),
    ("organic_revisit_rate", "CAME BACK\nON THEIR OWN"),
    ("conversion_rate", "PLACED\nAN ORDER"),
]


def plot_outcomes_by_arm(table):
    """Click, organic revisit and order rates, retargeted next to control."""
    fig, axes = new_figure(10, 6.0, left_in=0.5, right_in=0.5, bottom_extra_in=0.3)
    ax = axes[0]
    x = np.arange(len(OUTCOME_METRICS))
    bar_width = 0.36

    for offset, arm, color in [(-bar_width / 2, "Retargeted", TREATED_COLOR), (bar_width / 2, "Control", CONTROL_COLOR)]:
        row = table[table["arm"] == arm].iloc[0]
        values = [row[metric] for metric, _ in OUTCOME_METRICS]
        ax.bar(x + offset, values, width=bar_width * 0.92, color=color, label=arm.upper())
        for xi, value, (metric, _) in zip(x + offset, values, OUTCOME_METRICS):
            label = "NO ADS" if (arm == "Control" and metric == "click_rate") else pct(value)
            ax.text(xi, value + 0.006, label, ha="center", va="bottom", fontproperties=mono(8.5))

    ax.set_xticks(x, [label for _, label in OUTCOME_METRICS])
    ax.set_yticks([])
    hide_spines(ax, keep_bottom=True)
    ax.legend(loc="upper left", prop=mono(8), handlelength=1, handleheight=1)
    add_header(fig, "PART A · WHAT HAPPENED IN THE 14 DAYS AFTER", "AFTER THE ADS",
               note="DESCRIPTIVE ONLY · THE GAP GETS ITS CONFIDENCE INTERVAL IN STEP 3 · " + SOURCE_NOTE)
    return fig


PATH_STYLE = [
    # (path name, colour, text colour on top of it)
    ("Bought after an ad click", INK, PAPER),
    ("Bought after coming back on their own", MUTED, PAPER),
    ("Clicked, no order", GREY, INK),
    ("Came back on their own, no order", HAIRLINE, INK),
    ("Did not come back", CONCRETE, INK),
]


def plot_purchase_paths(paths):
    """100% bar per arm: every shopper lands on exactly one of the five paths."""
    fig, axes = new_figure(12.5, 4.9, left_in=1.4, right_in=1.6, bottom_extra_in=0.75)
    ax = axes[0]
    arms = ["Retargeted", "Control"]

    for row, arm in enumerate(arms):
        part = paths[paths["arm"] == arm].set_index("path")
        start = 0.0
        for path, color, text_color in PATH_STYLE:
            share = part.loc[path, "share"]
            ax.barh(row, share, left=start, color=color, height=0.6, edgecolor=PAPER, linewidth=0.8)
            if share >= 0.04:
                ax.text(start + share / 2, row, pct(share), ha="center", va="center",
                        fontproperties=mono(8), color=text_color)
            start += share
        orders = part.loc[["Bought after an ad click", "Bought after coming back on their own"], "share"].sum()
        ax.text(1.015, row, f"ORDERS {pct(orders)}", va="center", fontproperties=mono(8.5, bold=True))

    ax.set_yticks(range(len(arms)), labels=[arm.upper() for arm in arms])
    ax.set_ylim(len(arms) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    hide_spines(ax)

    handles = [Rectangle((0, 0), 1, 1, facecolor=color, edgecolor=HAIRLINE, linewidth=0.5) for _, color, _ in PATH_STYLE]
    labels = [path.upper() for path, _, _ in PATH_STYLE]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, prop=mono(7.5),
              handlelength=1, handleheight=1, columnspacing=1.6)
    add_header(fig, "PART A · 100% OF EACH GROUP · 14 DAYS", "WHERE EVERYONE WENT",
               note="DESCRIPTIVE ONLY · CLICKING AND COMING BACK ON YOUR OWN NEVER OVERLAP · " + SOURCE_NOTE)
    return fig


def heat_panel(ax, table, title, vmax=0.7, digits=0):
    """Small greyscale heatmap with the value written in each cell."""
    values = table.to_numpy(dtype=float)
    ax.imshow(values, cmap=INK_RAMP, vmin=0, vmax=vmax, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            color = PAPER if value > vmax * 0.5 else INK
            shown = pct(value, 1) if 0 < value < 0.01 else pct(value, digits)    # 0.4% must not read as 0%
            ax.text(j, i, shown, ha="center", va="center", fontproperties=mono(8.5), color=color)
    ax.set_xticks(range(values.shape[1]), labels=[str(c).upper() for c in table.columns])
    ax.set_yticks(range(values.shape[0]), labels=list(table.index))
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0)
    hide_spines(ax)
    ax.set_title(title.upper(), fontproperties=mono(8.5, bold=True), loc="left", pad=28)


def plot_overlap(flag_table, source_table):
    """How loyalty flags and traffic sources split between new and returning shoppers."""
    fig, axes = new_figure(12, 6.0, 1, 2, left_in=1.8, right_in=0.5, wspace=0.9, top_extra_in=0.55)
    heat_panel(axes[0], flag_table, "SHARE WITH EACH FLAG")
    heat_panel(axes[1], source_table, "TRAFFIC SOURCE MIX")
    add_header(fig, "PART A · NEW VS RETURNING SHOPPERS", "LOYALTY TRAVELS TOGETHER")
    return fig


# 5. Part B charts

def plot_stat_tiles(tiles, kicker, headline):
    """Big number, one short line, small mono note. One tile per dict in `tiles`."""
    fig = plt.figure(figsize=(13, 4.6))
    width, height = fig.get_size_inches()
    ax = fig.add_axes([EDGE_IN / width, FOOTER_IN / height, 1 - 2 * EDGE_IN / width, 1 - (HEADER_IN + FOOTER_IN) / height])
    ax.set_xlim(0, len(tiles))
    ax.set_ylim(0, 1)
    ax.axis("off")

    for i, tile in enumerate(tiles):
        ax.plot([i, i + 0.92], [1, 1], color=HAIRLINE, linewidth=1)
        ax.text(i, 0.90, tile["number"], fontproperties=headline_font(36), color=INK, va="top")
        ax.text(i, 0.46, wrap(tile["line"], 28), fontproperties=sans(10.5), color=INK, va="top", linespacing=1.3)
        ax.text(i, 0.12, wrap(tile["note"].upper(), 34), fontproperties=mono(7), color=MUTED, va="top", linespacing=1.4)

    add_header(fig, kicker, headline)
    return fig


def auc_bars(ax, auc, features, title, leak_cols=(), xmax=None):
    """Horizontal bars starting at 0.5 (coin flip). Leak columns in red with a word."""
    auc = auc.set_index("feature").reindex(features)["auc"]
    positions = np.arange(len(features))
    colors = [ALARM if f in leak_cols else INK for f in features]
    ax.barh(positions, auc - 0.5, left=0.5, color=colors, height=0.62)
    for pos, feature, value in zip(positions, features, auc):
        label = f" {value:.3f}"
        if feature in leak_cols:
            label += "  LEAK · ONLY KNOWN AFTER"
        ax.text(value, pos, label, va="center", fontproperties=mono(7.5),
                color=ALARM if feature in leak_cols else INK)
    xmax = xmax or (auc.max() + 0.08)
    ax.set_xlim(0.5, xmax)
    ax.set_ylim(len(features) - 0.5, -0.5)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9][: int((xmax - 0.5) / 0.1) + 1])
    hide_spines(ax, keep_bottom=True)
    panel_title(ax, title)


def plot_signal_ranking(click_auc, conv_auc):
    """Single-feature AUC for clicking (retargeted group) and for buying anyway (control group)."""
    features = conv_auc["feature"].tolist()     # ordered by signal for buying anyway
    height = HEADER_IN + FOOTER_IN + 0.27 * len(features) + 0.5
    fig, axes = new_figure(13, height, 1, 2, left_in=1.9, right_in=0.6, wspace=0.1)
    xmax = max(click_auc["auc"].max(), conv_auc["auc"].max()) + 0.06
    auc_bars(axes[0], click_auc, features, "WHO CLICKS · RETARGETED GROUP", xmax=xmax)
    auc_bars(axes[1], conv_auc, features, "WHO BUYS ANYWAY · CONTROL GROUP", xmax=xmax)
    axes[0].set_yticks(range(len(features)), labels=features)
    axes[1].set_yticks([])
    add_header(fig, "PART B · ONE FEATURE AT A TIME · AUC 0.5 = COIN FLIP", "WHERE THE SIGNAL IS")
    return fig


def plot_rate_panels(rates, features, overall, kicker, headline, ncols=3):
    """Target rate per group for a few features. Pale bars = group too small to read."""
    nrows = math.ceil(len(features) / ncols)
    panel_in = 2.0
    gap_in = 1.0
    height = HEADER_IN + FOOTER_IN + nrows * panel_in + (nrows - 1) * gap_in + 0.3
    fig, axes = new_figure(13, height, nrows, ncols, left_in=0.5, right_in=0.5,
                           hspace=gap_in / panel_in, wspace=0.15, bottom_extra_in=0.3)
    top = rates[rates["feature"].isin(features)]["rate"].max() * 1.3

    for ax, feature in zip(axes, features):
        part = rates[rates["feature"] == feature]
        x = np.arange(len(part))
        colors = [INK if ok else HAIRLINE for ok in part["reportable"]]
        ax.bar(x, part["rate"], color=colors, width=0.7)
        ax.axhline(overall, color=MUTED, linestyle=(0, (3, 2)), linewidth=1, zorder=1)
        for xi, value in zip(x, part["rate"]):
            # paper backing so the dashed average line never cuts through a number
            ax.text(xi, value + top * 0.015, pct(value), ha="center", va="bottom", fontproperties=mono(7),
                    bbox=dict(facecolor=PAPER, edgecolor="none", pad=0.6), zorder=3)
        ax.set_xticks(x, labels=[wrap(level, 10) for level in part["level"]], fontproperties=mono(7))
        ax.set_ylim(0, top)
        ax.set_yticks([])
        hide_spines(ax, keep_bottom=True)
        panel_title(ax, feature)

    for ax in axes[len(features):]:
        ax.axis("off")

    add_header(fig, f"{kicker} · DASHED LINE = AVERAGE {pct(overall)}", headline)
    return fig


def plot_skew(raw, logged, raw_skew, log_skew):
    """Cart value before and after log(1 + x)."""
    fig, axes = new_figure(12, 4.8, 1, 2, left_in=0.5, right_in=0.5, wspace=0.12)
    panels = [
        (axes[0], raw, raw_skew, "CART VALUE · EUR"),
        (axes[1], logged, log_skew, "LOG(1 + CART VALUE)"),
    ]
    for ax, values, skew, title in panels:
        ax.hist(values, bins=40, color=INK, edgecolor=PAPER, linewidth=0.4)
        ax.text(0.98, 0.96, f"SKEW {skew:.2f}", transform=ax.transAxes, ha="right", va="top", fontproperties=mono(8.5))
        ax.set_yticks([])
        hide_spines(ax, keep_bottom=True)
        panel_title(ax, title)
    add_header(fig, "PART B · ABANDONED CARTS ONLY · 0 OTHERWISE BY DESIGN", "ONE LONG TAIL")
    return fig


def plot_corr_heatmap(corr):
    """Lower triangle of the correlation matrix. Darker = stronger, the sign is in the number."""
    names = list(corr.columns)
    values = corr.to_numpy(dtype=float)
    # rows 2..n against columns 1..n-1: the diagonal and the empty corner are gone
    sub = values[1:, :-1]
    upper = np.triu(np.ones_like(sub, dtype=bool), k=1)
    shown = np.where(upper, np.nan, np.abs(sub))

    fig, axes = new_figure(11, 10.0, left_in=2.0, right_in=0.4, bottom_extra_in=1.2)
    ax = axes[0]
    ax.imshow(shown, cmap=INK_RAMP, vmin=0, vmax=1)
    for i in range(sub.shape[0]):
        for j in range(i + 1):
            r = sub[i, j]
            if abs(r) >= 0.3:
                ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontproperties=mono(7),
                        color=PAPER if abs(r) > 0.55 else INK)
    ax.set_xticks(range(sub.shape[1]), labels=names[:-1], rotation=90)
    ax.set_yticks(range(sub.shape[0]), labels=names[1:])
    ax.tick_params(length=0)
    hide_spines(ax)
    add_header(fig, "PART B · PEARSON CORRELATION · VALUES SHOWN WHEN |R| ≥ 0.30", "SAME SIGNAL, TWICE")
    return fig


def plot_vif(vif, top_n=15):
    """Top VIF values. Red with a word once a column is mostly a copy of the others."""
    part = vif.head(top_n)
    features = part["feature"].tolist()
    values = part["vif"].to_numpy()
    height = HEADER_IN + FOOTER_IN + 0.3 * len(features) + 0.6
    fig, axes = new_figure(11, height, left_in=2.4, right_in=0.6)
    ax = axes[0]
    positions = np.arange(len(features))
    colors = [ALARM if v >= 10 else INK for v in values]
    ax.barh(positions, values, color=colors, height=0.62)
    for pos, value in zip(positions, values):
        label = f" {value:.1f}" + ("  SEVERE" if value >= 10 else "")
        ax.text(value, pos, label, va="center", fontproperties=mono(7.5), color=ALARM if value >= 10 else INK)
    for line, text in [(5, "5 · WORTH A LOOK"), (10, "10 · SEVERE")]:
        ax.axvline(line, color=GREY, linestyle=(0, (3, 2)), linewidth=1)
        ax.text(line, -0.9, f" {text}", fontproperties=mono(7), color=MUTED, va="bottom")
    ax.set_yticks(positions, labels=features)
    ax.set_ylim(len(features) - 0.5, -1.2)
    ax.set_xlim(0, max(values.max() * 1.25, 12))
    hide_spines(ax, keep_bottom=True)
    add_header(fig, "PART B · VARIANCE INFLATION FACTOR · TOP " + str(len(features)), "TWO COLUMNS. ONE STORY.")
    return fig


def plot_leakage(auc_table, leak_cols):
    """Single-feature AUC for buying anyway, with the post-treatment column in red."""
    features = auc_table["feature"].tolist()
    height = HEADER_IN + FOOTER_IN + 0.27 * len(features) + 0.5
    fig, axes = new_figure(11.5, height, left_in=1.9, right_in=0.6)
    auc_bars(axes[0], auc_table, features, "WHO BUYS ANYWAY · CONTROL GROUP", leak_cols=leak_cols,
             xmax=auc_table["auc"].max() + 0.12)
    axes[0].set_yticks(range(len(features)), labels=features)
    add_header(fig, "PART B · LEAKAGE SCAN · ONE FEATURE AT A TIME", "TOO GOOD TO BE TRUE")
    return fig


# 6. export charts

def plot_segment_outcomes(segments, col):
    """For one segment column: order rate per arm and click rate (retargeted only), per level."""
    part = segments[segments["segment"] == col]
    levels = list(dict.fromkeys(part["level"]))     # keeps the table's order
    fig, axes = new_figure(12.5, 6.0, 1, 2, left_in=0.5, right_in=0.5, wspace=0.12, bottom_extra_in=0.3)
    x = np.arange(len(levels))
    bar_width = 0.36

    ax = axes[0]
    top = part["conversion_rate"].max() * 1.3
    for offset, arm, color in [(-bar_width / 2, "Retargeted", TREATED_COLOR), (bar_width / 2, "Control", CONTROL_COLOR)]:
        values = part[part["arm"] == arm].set_index("level").reindex(levels)["conversion_rate"]
        ax.bar(x + offset, values, width=bar_width * 0.92, color=color, label=arm.upper())
        for xi, value in zip(x + offset, values):
            ax.text(xi, value + top * 0.015, pct(value), ha="center", va="bottom", fontproperties=mono(6.5))
    ax.set_ylim(0, top)
    ax.legend(loc="upper left", prop=mono(7.5), handlelength=1, handleheight=1)
    panel_title(ax, "ORDER RATE")

    ax = axes[1]
    clicks = part[part["arm"] == "Retargeted"].set_index("level").reindex(levels)["click_rate"]
    top = clicks.max() * 1.3
    ax.bar(x, clicks, width=bar_width, color=INK)
    for xi, value in zip(x, clicks):
        ax.text(xi, value + top * 0.015, pct(value), ha="center", va="bottom", fontproperties=mono(6.5))
    ax.set_ylim(0, top)
    panel_title(ax, "CLICK RATE · RETARGETED ONLY")

    for ax in axes:
        ax.set_xticks(x, labels=[wrap(level, 12) for level in levels], fontproperties=mono(7))
        ax.set_yticks([])
        hide_spines(ax, keep_bottom=True)

    add_header(fig, f"EXPORT · SEGMENT · {col}", f"BY {col.replace('_', ' ')}",
               note="DESCRIPTIVE · THE GAP BETWEEN BARS IS AN ESTIMATE, NOT YET A VERDICT · " + SOURCE_NOTE)
    return fig


# 7. step 4 charts (feature engineering)

KIND_TITLES = {
    "linear": "LOGISTIC REGRESSION · LINEAR SET",
    "tree": "XGBOOST · TREE SET",
}
AUUC_LABEL = "AUUC GAIN · EXTRA ORDERS PER 1,000 SHOPPERS VS RANDOM"
DELTA_LABEL = "CHANGE IN AUUC GAIN VS THE CURRENT SET"


def plot_uplift_curves(curves, rule_points):
    """
    Uplift curve per model kind: extra orders per 1,000 shoppers if we retarget the top x% by predicted uplift.
    curves: kind, label (raw_21 / final), share_targeted, model, random, auuc_gain
    rule_points: kind -> (share targeted, extra orders per 1,000) for the no-card rule
    The shaded area between the final curve and random targeting is the AUUC gain.
    """
    kinds = list(dict.fromkeys(curves["kind"]))
    fig, axes = new_figure(13, 6.6, 1, len(kinds), left_in=0.9, right_in=0.4, wspace=0.15, bottom_extra_in=0.3)
    top = curves[["model", "random"]].to_numpy().max() * 1.22

    for ax, kind in zip(axes, kinds):
        part = curves[curves["kind"] == kind]
        final = part[part["label"] == "final"]
        raw = part[part["label"] == "raw_21"]
        # every curve starts at 0 targeted = 0 extra orders
        x = np.r_[0, final["share_targeted"]]
        y_final = np.r_[0, final["model"]]
        y_raw = np.r_[0, raw["model"]]
        y_random = np.r_[0, final["random"]]

        ax.fill_between(x, y_random, y_final, color=CONCRETE, linewidth=0, zorder=1)
        ax.plot(x, y_random, color=MUTED, linestyle=(0, (3, 2)), linewidth=1, zorder=2,
                label="RANDOM TARGETING")
        ax.plot(x, y_raw, color=GREY, linewidth=1.2, zorder=3,
                label=f"RAW 21 · AUUC GAIN {raw['auuc_gain'].iloc[0]:.1f}")
        ax.plot(x, y_final, color=INK, linewidth=2, marker="o", markersize=3, zorder=4,
                label=f"FINAL SET · AUUC GAIN {final['auuc_gain'].iloc[0]:.1f}")

        share, orders = rule_points[kind]
        ax.plot([share], [orders], marker="s", markersize=7, markerfacecolor=PAPER, markeredgecolor=INK,
                markeredgewidth=1.5, linestyle="none", zorder=5,
                label=f"NO-CARD RULE · {share * 100:.0f}% TARGETED · {orders:.1f}")

        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, top)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("SHARE OF SHOPPERS RETARGETED · BEST PREDICTED UPLIFT FIRST", fontproperties=mono(7.5), labelpad=8)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="y", length=3)
        ax.legend(loc="upper left", prop=mono(7.5), handlelength=2)
        panel_title(ax, KIND_TITLES[kind])

    axes[0].set_ylabel("EXTRA ORDERS PER 1,000 SHOPPERS", fontproperties=mono(7.5), labelpad=8)
    add_header(fig, "STEP 4 · OUT-OF-FOLD · TRAIN SPLIT · FIRST SEED · SHADED = AUUC GAIN", "THE AREA IS THE SCORE")
    return fig


def plot_group_ablation(scores):
    """
    scores: kind, config, auuc_gain (mean over the 3 seeds) from the ablation stage.
    Per group: the set without it (ink) and the group on its own (grey). Dashed line = all groups.
    """
    kinds = list(dict.fromkeys(scores["kind"]))
    groups = [name.removeprefix("drop_") for name in dict.fromkeys(scores["config"]) if name.startswith("drop_")]
    height = HEADER_IN + FOOTER_IN + 0.62 * len(groups) + 0.9
    fig, axes = new_figure(13, height, 1, len(kinds), left_in=1.9, right_in=0.5, wspace=0.08, bottom_extra_in=0.3)
    xmax = scores["auuc_gain"].max() * 1.32
    xmin = min(0, scores["auuc_gain"].min() * 1.2)

    for ax, kind in zip(axes, kinds):
        part = scores[scores["kind"] == kind].set_index("config")["auuc_gain"]
        full = part["hygiene"]
        positions = np.arange(len(groups))
        without = [part[f"drop_{g}"] for g in groups]
        alone = [part[f"only_{g}"] for g in groups]
        ax.barh(positions - 0.18, without, height=0.32, color=INK, label="WITHOUT THE GROUP")
        ax.barh(positions + 0.18, alone, height=0.32, color=GREY, label="GROUP ALONE")
        backing = dict(facecolor=PAPER, edgecolor="none", pad=0.4)
        gap = (xmax - xmin) * 0.012    # small gap so the paper backing never nicks the bar
        for pos, value in zip(positions - 0.18, without):
            ax.text(max(value, 0) + gap, pos, f"{value:.1f}", va="center", fontproperties=mono(7), bbox=backing, zorder=3)
        for pos, value in zip(positions + 0.18, alone):
            ax.text(max(value, 0) + gap, pos, f"{value:.1f}", va="center", fontproperties=mono(7), color=MUTED,
                    bbox=backing, zorder=3)
        ax.axvline(full, color=INK, linestyle=(0, (3, 2)), linewidth=1, zorder=2)
        ax.text(full, -0.75, f" ALL GROUPS {full:.1f}", fontproperties=mono(7), va="bottom")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(len(groups) - 0.45, -0.85)
        ax.set_xlabel(AUUC_LABEL, fontproperties=mono(7), labelpad=8)
        hide_spines(ax, keep_bottom=True)
        panel_title(ax, KIND_TITLES[kind])

    axes[0].set_yticks(range(len(groups)), labels=[g.replace("_", " ").upper() for g in groups])
    for ax in axes[1:]:
        ax.set_yticks([])
    axes[-1].legend(loc="lower right", prop=mono(7.5), handlelength=1, handleheight=1)
    add_header(fig, "STEP 4 · GROUP ABLATION · MEAN OF 3 SEEDS · OUT-OF-FOLD", "LIGHTS OFF. LIGHTS ON.")
    return fig


def delta_panel(ax, labels, values, noise, strong=(), notes=None, xlim=None):
    """
    Horizontal bars of a paired change in AUUC gain. Ink = passed the rule, grey = didn't.
    Dashed line at +noise: the bar a change has to clear.
    """
    positions = np.arange(len(labels))
    colors = [INK if label in strong else GREY for label in labels]
    ax.barh(positions, values, color=colors, height=0.62)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.axvline(noise, color=MUTED, linestyle=(0, (3, 2)), linewidth=1, zorder=2)
    ax.text(noise, -0.9, f" NOISE {noise:.2f}", fontproperties=mono(7), color=MUTED, va="bottom")
    notes = notes or {}
    span = (xlim[1] - xlim[0]) if xlim else (max(values) - min(min(values), 0))
    gap = span * 0.012    # small gap so the paper backing never nicks the bar
    for pos, label, value in zip(positions, labels, values):
        text = f"{value:+.2f}"
        if label in notes and value >= 0:
            text += f"  {notes[label]}"
        x = value + gap if value >= 0 else value - gap
        ax.text(x, pos, text, va="center", ha="left" if value >= 0 else "right",
                fontproperties=mono(7, bold=label in strong), zorder=3,
                bbox=dict(facecolor=PAPER, edgecolor="none", pad=0.4))
    ax.set_yticks(positions, labels=labels)
    ax.set_ylim(len(labels) - 0.5, -1.2)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(DELTA_LABEL, fontproperties=mono(7), labelpad=8)
    hide_spines(ax, keep_bottom=True)


def plot_lofo(table, noise, notes):
    """
    Leave one feature out: change in AUUC gain when a column is removed, one panel per model kind.
    Right of the dashed line in ink = a lead (passed the rule); notes says what the confirmation run found.
    """
    kinds = list(dict.fromkeys(table["kind"]))
    n_rows = table.groupby("kind").size().max()
    height = HEADER_IN + FOOTER_IN + 0.27 * n_rows + 1.1
    fig, axes = new_figure(13, height, 1, len(kinds), left_in=2.0, right_in=0.5, wspace=0.5, bottom_extra_in=0.3)
    low = table["d_auuc_gain"].min() * 1.35
    high = max(table["d_auuc_gain"].max(), noise.max()) * 1.9

    for ax, kind in zip(axes, kinds):
        part = table[table["kind"] == kind].sort_values("d_auuc_gain", ascending=False)
        labels = part["feature"].tolist()
        strong = part.loc[part["passes"], "feature"].tolist()
        delta_panel(ax, labels, part["d_auuc_gain"].to_numpy(), noise[kind], strong,
                    notes=notes.get(kind, {}), xlim=(low, high))
        panel_title(ax, KIND_TITLES[kind])

    add_header(fig, "STEP 4 · LEAVE ONE FEATURE OUT · RIGHT = BETTER WITHOUT IT · LEFT = THE MODEL NEEDS IT",
               "WHO EARNS THEIR SEAT")
    return fig


def plot_candidates(table, noise, headline):
    """Change in AUUC gain when each new feature is added, one panel per model kind."""
    kinds = list(dict.fromkeys(table["kind"]))
    n_rows = table.groupby("kind").size().max()
    height = HEADER_IN + FOOTER_IN + 0.34 * n_rows + 1.1
    fig, axes = new_figure(13, height, 1, len(kinds), left_in=2.0, right_in=0.5, wspace=0.5, bottom_extra_in=0.3)
    low = min(table["d_auuc_gain"].min() * 1.5, -0.3)
    high = max(table["d_auuc_gain"].max(), noise.max()) * 1.6

    for ax, kind in zip(axes, kinds):
        part = table[table["kind"] == kind]
        labels = part["feature"].tolist()
        strong = part.loc[part["passes"], "feature"].tolist()
        delta_panel(ax, labels, part["d_auuc_gain"].to_numpy(), noise[kind], strong, xlim=(low, high))
        panel_title(ax, KIND_TITLES[kind])

    add_header(fig, "STEP 4 · NEW FEATURES · ONE AT A TIME ON TOP OF THE CURRENT SET · MEAN OF 3 SEEDS", headline)
    return fig
