#!/usr/bin/env python
"""
build_param_pair_heatmaps_btc.py
--------------------------------

BTC version: build param-pair heatmaps over the GLOBAL leaderboard.

Design:
- Load global_grid_leaderboard_ALL*.csv (BTC project).
- Filter to:
    * direction_mode_folder == "inverse"   (default)
    * spread_tag_folder     == "spread_off" (default)
    * optionally filter by exit_tag_folder.
- Use PARAM_COLS as axes (X & Y).
- For every unordered pair of PARAM_COLS, build heatmaps where colour = one
  metric from HEATMAP_METRICS.

Colour scheme:
- Green = better, red = worse.
- Metrics where HIGH is good -> 'RdYlGn'
- Metrics where LOW is good  -> 'RdYlGn_r'
"""

import os
import sys
import time
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# CONFIG – UPDATE PATHS IF NEEDED
# =============================================================================

# Path to the BTC global leaderboard (latest one)
INPUT_CSV = (
    r"C:\Users\anish\PycharmProjects\ClusterOrderflow-Backtest-BTC"
    r"\output\reports\summaries\global_grid_leaderboard_ALL_003.csv"
)

# Base output folder for BTC heatmaps
BASE_OUT_DIR = (
    r"C:\Users\anish\PycharmProjects\ClusterOrderflow-Backtest-BTC"
    r"\output\figures\param_pair_heatmaps_btc"
)

# ----- Filtering knobs -----
# Use "inverse" for BTC (you can set to None to see both).
DIRECTION_MODE_FILTER: str | None = "inverse"  # "inverse", "directional", or None

# Exit tag filter; e.g. "tp1_time0", "tp1_time1", or None for all.
EXIT_TAG_FILTER: str | None = None

# Spread filter: BTC grid is spread_off by design
SPREAD_TAG_FILTER: str | None = "spread_off"   # "spread_on", "spread_off", or None

# BTC uses APPLY_SPREAD = False, so do NOT enforce True
ENFORCE_APPLY_SPREAD_TRUE: bool = False

# ----- Axes: param columns (these form X/Y grid) -----
PARAM_COLS: List[str] = [
    "T_seconds",
    "K_unique",
    "hold_minutes",
    "sl_distance",
    "tp_R_multiple",
    "atr_period",
    "atr_init_mult",
    "atr_trail_mult",
    "chandelier_lookback",
]

# ----- Colour metrics: what the heatmap shows -----
# "Good" metrics (higher is better)
POSITIVE_METRICS: List[str] = [
    "percent_return",
    "percent_return_risk_0_5pc",
    "percent_return_risk_1_0pc",
    "avg_R",
    "profit_factor",
    "win_rate",
    "final_equity",
    "total_R",
    "gross_profit_cash",
    "avg_win_R",
    "median_R",
    "risk_score",
]

# Risk / drawdown metrics
RISK_METRICS: List[str] = [
    "max_drawdown_pct",
    "max_drawdown_R",
    "max_drawdown_cash",
    "dd_per_return_pct",
    "dd_per_return",
    "sl_rate",
    "gross_loss_cash",
    "longest_loss_streak",
    "std_R",
]

HEATMAP_METRICS: List[str] = POSITIVE_METRICS + RISK_METRICS

# Metrics where LOWER is better (we want green at low values on the colour bar)
# NOTE: we deliberately EXCLUDE drawdown fields here because they are negative:
#   - for drawdowns, "less negative" (e.g. -20%) is better than "more negative" (-70%),
#   so we treat HIGHER values as good and use the normal RdYlGn for them.
RISK_LOW_GOOD = {
    "dd_per_return",
    "dd_per_return_pct",
    "sl_rate",
    "gross_loss_cash",
    "longest_loss_streak",
    "std_R",
}
# The rest in RISK_METRICS (including drawdowns) are treated as HIGH = good for colour purposes
RISK_HIGH_GOOD = set(RISK_METRICS) - RISK_LOW_GOOD

# Only generate heatmaps when there are at least this many grouped cells
MIN_GROUP_CELLS = 3


# =============================================================================
# UTIL: ensure directory
# =============================================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# =============================================================================
# LOAD + NORMALISE
# =============================================================================

def normalise_bool_column(df: pd.DataFrame, col: str) -> None:
    """Map various truthy/falsey representations into real bool dtype, in-place."""
    if col not in df.columns:
        return

    original = df[col]
    mapping = {
        "True": True,
        "true": True,
        "1": True,
        1: True,
        True: True,
        "False": False,
        "false": False,
        "0": False,
        0: False,
        False: False,
    }
    mapped = original.map(mapping)
    mapped = mapped.where(~mapped.isna(), original)

    try:
        df[col] = mapped.astype("bool")
    except Exception:
        df[col] = mapped

    print(f"[DEBUG] Normalised boolean column '{col}', unique values: {df[col].unique().tolist()}")


def load_and_filter() -> tuple[pd.DataFrame, str]:
    print(f"[INFO] Loading BTC global leaderboard from: {INPUT_CSV}")
    if not os.path.exists(INPUT_CSV):
        print(f"[ERROR] Input CSV not found: {INPUT_CSV}")
        sys.exit(1)

    df = pd.read_csv(INPUT_CSV)
    print(f"[INFO] Loaded {len(df):,} rows")

    # Normalise boolean-like columns if present
    for bcol in ["use_tp_exit", "use_time_exit", "apply_spread"]:
        if bcol in df.columns:
            normalise_bool_column(df, bcol)

    # Direction filter (folder-based)
    if DIRECTION_MODE_FILTER and "direction_mode_folder" in df.columns:
        before = len(df)
        df = df[df["direction_mode_folder"] == DIRECTION_MODE_FILTER]
        print(
            f"[INFO] After direction_mode_folder filter ({DIRECTION_MODE_FILTER}): "
            f"{len(df):,} / {before:,} rows"
        )
    else:
        print("[INFO] No direction_mode_folder filter applied (ALL directions kept).")

    # Exit tag filter
    if EXIT_TAG_FILTER and "exit_tag_folder" in df.columns:
        before = len(df)
        df = df[df["exit_tag_folder"] == EXIT_TAG_FILTER]
        print(
            f"[INFO] After exit_tag_folder filter ({EXIT_TAG_FILTER}): "
            f"{len(df):,} / {before:,} rows"
        )
    else:
        print("[INFO] No exit_tag_folder filter applied (ALL exit tags kept).")

    # Spread-tag filter
    spread_tag_summary = "ALLspread"
    if SPREAD_TAG_FILTER and "spread_tag_folder" in df.columns:
        before = len(df)
        df = df[df["spread_tag_folder"] == SPREAD_TAG_FILTER]
        spread_tag_summary = SPREAD_TAG_FILTER
        print(
            f"[INFO] After spread_tag_folder filter ({SPREAD_TAG_FILTER}): "
            f"{len(df):,} / {before:,} rows"
        )
    else:
        print("[INFO] No spread_tag_folder filter applied (ALL spreads kept).")

    # apply_spread filter (for XAU style); for BTC we leave it off
    if ENFORCE_APPLY_SPREAD_TRUE and "apply_spread" in df.columns:
        before = len(df)
        df = df[df["apply_spread"] == True]  # noqa: E712
        print(
            f"[INFO] After apply_spread == True filter: "
            f"{len(df):,} / {before:,} rows"
        )

    print(f"[INFO] Final filtered row count: {len(df):,}")

    if len(df) == 0:
        print("[WARN] No rows left after filtering; exiting.")
        sys.exit(0)

    return df, spread_tag_summary


# =============================================================================
# HEATMAP BUILDING
# =============================================================================

def is_valid_numeric_column(df: pd.DataFrame, col: str) -> bool:
    """Check if column exists, is numeric, and has >1 unique non-NaN value."""
    if col not in df.columns:
        return False

    if not pd.api.types.is_numeric_dtype(df[col]):
        # try to coerce
        try:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        except Exception:
            return False

    non_na = df[col].dropna()
    return non_na.nunique() > 1


def get_cmap_for_metric(metric_col: str) -> str:
    """
    Decide which colormap to use based on metric semantics.

    - Default: 'RdYlGn' → low = red, high = green.
    - For metrics where LOWER is better (RISK_LOW_GOOD): 'RdYlGn_r' → low = green, high = red.
    """
    if metric_col in RISK_LOW_GOOD:
        return "RdYlGn_r"
    return "RdYlGn"


def build_heatmap(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    metric_col: str,
    out_path: str,
) -> bool:
    """
    Group df by (y_col, x_col) and compute mean(metric_col),
    then save a seaborn heatmap to out_path.
    Returns True if a heatmap was created, False otherwise.
    """
    grouped = (
        df[[y_col, x_col, metric_col]]
        .dropna(subset=[y_col, x_col, metric_col])
        .groupby([y_col, x_col])[metric_col]
        .mean()
    )

    if grouped.empty or grouped.index.nlevels != 2:
        return False

    pivot = grouped.unstack(x_col)

    if pivot.size < MIN_GROUP_CELLS:
        return False

    # Sort axes
    pivot = pivot.sort_index(axis=0)  # Y
    pivot = pivot.sort_index(axis=1)  # X

    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return False

    cmap = get_cmap_for_metric(metric_col)

    plt.figure(figsize=(10, 7))
    ax = sns.heatmap(
        pivot,
        annot=False,
        cmap=cmap,
        cbar=True,
        linewidths=0.1,
        linecolor="grey",
    )

    cbar = ax.collections[0].colorbar
    cbar.set_label(metric_col, fontsize=12)

    plt.title(f"{y_col} (Y) vs {x_col} (X)", fontsize=12)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.tight_layout()

    ensure_dir(os.path.dirname(out_path))
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"[INFO] Saved heatmap: {out_path}")
    return True


def main() -> None:
    start_time = time.time()
    df, spread_tag_summary = load_and_filter()

    # Determine valid param axes and metrics based on actual data
    valid_params = [c for c in PARAM_COLS if is_valid_numeric_column(df, c)]
    print(f"[INFO] Valid PARAM_COLS (axes) after checks: {valid_params}")

    valid_metrics = [m for m in HEATMAP_METRICS if is_valid_numeric_column(df, m)]
    print(f"[INFO] Valid HEATMAP_METRICS (colour) after checks: {valid_metrics}")

    if len(valid_params) < 2:
        print("[WARN] Fewer than 2 valid parameter columns; no pairwise heatmaps possible.")
        sys.exit(0)

    if not valid_metrics:
        print("[WARN] No valid metric columns for heatmaps; exiting.")
        sys.exit(0)

    # Build output folder name describing the filtering
    dir_tag = []
    if DIRECTION_MODE_FILTER:
        dir_tag.append(DIRECTION_MODE_FILTER)
    else:
        dir_tag.append("ALLdir")

    dir_tag.append(spread_tag_summary)

    if EXIT_TAG_FILTER:
        dir_tag.append(EXIT_TAG_FILTER)
    else:
        dir_tag.append("ALLexit")

    out_dir = os.path.join(BASE_OUT_DIR, "_".join(dir_tag))
    ensure_dir(out_dir)
    print(f"[INFO] Saving BTC param-pair heatmaps to: {out_dir}")

    # All unique unordered param pairs
    total_plots = 0
    for i in range(len(valid_params)):
        for j in range(i + 1, len(valid_params)):
            y_col = valid_params[i]
            x_col = valid_params[j]

            for metric in valid_metrics:
                filename = f"heatmap_{metric}__y_{y_col}__x_{x_col}.png"
                out_path = os.path.join(out_dir, filename)

                created = build_heatmap(df, y_col, x_col, metric, out_path)
                if created:
                    total_plots += 1

    print(f"[DONE] Total heatmaps created: {total_plots}")

    elapsed = time.time() - start_time
    print(f"[TIMER] Elapsed time: {elapsed:.1f} seconds ({elapsed/60:.2f} minutes)")


if __name__ == "__main__":
    main()
