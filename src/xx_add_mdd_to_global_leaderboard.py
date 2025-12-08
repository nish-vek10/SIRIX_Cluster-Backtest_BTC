#!/usr/bin/env python

"""
xx_add_mdd_to_global_leaderboard.py
-----------------------------------

Post-process an EXISTING global_grid_leaderboard_*.csv and:

- Add a portfolio-style max drawdown percentage vs starting equity:
      max_drawdown_pct_start = abs(max_drawdown_cash) / START_EQUITY * 100

- Keep it compatible with BOTH:
    * dynamic risk (e.g. 2% of equity per trade)
    * static risk (fixed cash per trade)

- Reorder key risk/return fields so they sit together:

    ... profit_factor,
        max_drawdown_cash,
        max_drawdown_R,
        max_drawdown_pct_start,
        final_equity,
        percent_return,
        ...

Usage:
    - Edit INPUT_PATH and OUTPUT_PATH below.
    - Set START_EQUITY if needed (default 10000).
    - Run:

        python xx_add_mdd_to_global_leaderboard.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ======== EDIT THESE PATHS ========

INPUT_PATH = Path(
    r"C:\Users\ravil\PycharmProjects\ClusterOrderflow-Backtest-BTC (new)\output\reports\summaries\global_grid_leaderboard_ALL.csv"
)

OUTPUT_PATH = Path(
    r"C:\Users\ravil\PycharmProjects\ClusterOrderflow-Backtest-BTC (new)\output\reports\summaries\global_grid_leaderboard_ALL_with_mdd_pct.csv"
)

# Starting equity used in your backtest (we verified from your sample row)
START_EQUITY = 10_000.0

# ==================================


def add_mdd_percent_and_reorder(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Add max_drawdown_pct_start (portfolio-style MDD vs starting balance).
    - Reorder so the core risk/return fields sit together:

          max_drawdown_cash,
          max_drawdown_R,
          max_drawdown_pct_start,
          final_equity,
          percent_return
    """
    if "max_drawdown_cash" not in df.columns:
        raise ValueError(
            "Column 'max_drawdown_cash' not found in dataframe. "
            "Cannot compute max_drawdown_pct_start."
        )

    # --- 1) Add MDD % vs starting equity ---
    dd_cash = pd.to_numeric(df["max_drawdown_cash"], errors="coerce")

    df = df.copy()
    df["max_drawdown_pct_start"] = np.where(
        dd_cash.notna(),
        dd_cash.abs() / float(START_EQUITY) * 100.0,
        np.nan,
    )

    # --- 2) Reorder columns so the risk/return block is grouped together ---

    # Block we want together
    block = [
        "max_drawdown_cash",
        "max_drawdown_R",
        "max_drawdown_pct_start",
        "final_equity",
        "percent_return",
    ]

    # Existing columns
    cols = list(df.columns)

    # Remove any of the block that already exist so we can reinsert them cleanly
    base_cols = [c for c in cols if c not in block]

    # We want the block to appear after 'profit_factor' if present,
    # otherwise we just append it at the end.
    insert_after = "profit_factor"

    new_cols: list[str] = []
    inserted = False

    for c in base_cols:
        new_cols.append(c)
        if c == insert_after:
            # Insert block here, but only those actually present in df
            for b in block:
                if b in df.columns and b not in new_cols:
                    new_cols.append(b)
            inserted = True

    if not inserted:
        # If 'profit_factor' not found, append block at the end
        for b in block:
            if b in df.columns and b not in new_cols:
                new_cols.append(b)

    # Safety: if we somehow missed any original col, append it
    for c in df.columns:
        if c not in new_cols:
            new_cols.append(c)

    return df[new_cols]


def main():
    print(f"[INFO] Loading global leaderboard from: {INPUT_PATH}")
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file does not exist: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    print(f"[INFO] Loaded {len(df):,} rows and {len(df.columns)} columns.")

    df_out = add_mdd_percent_and_reorder(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_PATH, index=False)

    print(f"[INFO] Saved updated leaderboard with MDD% to: {OUTPUT_PATH}")
    print("[INFO] Columns in output (ordered):")
    print("       " + ", ".join(df_out.columns))


if __name__ == "__main__":
    main()
