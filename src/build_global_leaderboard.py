#!/usr/bin/env python

"""
build_global_leaderboard.py
---------------------------

BTC version: ClusterOrderflow-Backtest-BTC

Aggregate ALL grid_scenarios*.csv files across:

- stop modes: no-stops legacy, stops, etc.
- direction modes: directional / inverse
- spread tags: spread_on / spread_off / legacy
- exit configs: tp0_time0, tp0_time1, tp1_time0, tp1_time1, ...

and build a single combined leaderboard:

- Saves: SUMMARY_REPORTS_DIR / "global_grid_leaderboard_ALL*.csv"
- Prints top-N scenarios, default ranking:
    * primary: highest percent_return
    * secondary: lowest max_drawdown_R (if available)

Extra derived metrics (when data available):
- max_drawdown_pct        (from per-scenario script)
- dd_per_return           = abs(max_drawdown_R)   / percent_return
- dd_per_return_pct       = abs(max_drawdown_pct) / percent_return
- risk_score              = percent_return / abs(max_drawdown_pct)
"""

from pathlib import Path

import pandas as pd

from config import (
    ensure_directories,
    SUMMARY_REPORTS_DIR,
)


# =========================================================
# RANKED PRINT
# =========================================================

def print_top_global(
    df: pd.DataFrame,
    n: int = 50,
    sort_by: str = "percent_return",
) -> None:
    """
    Print the top-N scenarios globally across all grid runs.

    Default ranking:
      - primary: sort_by (default: percent_return), descending
      - secondary: max_drawdown_R ascending (lower DD is better), if available
    """
    if df.empty:
        print("[WARN] Global leaderboard is empty.")
        return

    if sort_by not in df.columns:
        print(f"[WARN] sort_by='{sort_by}' not in leaderboard columns; cannot rank.")
        print(f"       Available columns: {list(df.columns)}")
        return

    ranked = df.dropna(subset=[sort_by]).copy()
    if ranked.empty:
        print(f"[WARN] No non-NaN values for metric '{sort_by}' in global leaderboard.")
        return

    # Sort keys:
    sort_cols = [sort_by]
    ascending = [False]  # main metric: higher is better

    if "max_drawdown_R" in ranked.columns:
        sort_cols.append("max_drawdown_R")
        ascending.append(True)  # lower drawdown is better

    ranked = ranked.sort_values(by=sort_cols, ascending=ascending).head(n)

    cols_to_show = [
        "scenario_name",
        "stop_tag_folder",
        "run_tag_folder",
        "direction_mode",
        "direction_mode_folder",
        "spread_tag_folder",
        "exit_tag_folder",
        "summary_file_name",
        "apply_spread",
        "spread_dollars",
        "T_seconds",
        "K_unique",
        "hold_minutes",
        "sl_distance",
        "tp_R_multiple",
        "entry_mode",
        "use_tp_exit",
        "use_time_exit",

        # Core performance block
        "percent_return",
        "percent_return_risk_0_5pc",
        "percent_return_risk_1_0pc",
        "avg_R",
        "win_rate",
        "profit_factor",
        "max_drawdown_cash",
        "max_drawdown_R",
        "max_drawdown_pct",
        "dd_per_return",
        "dd_per_return_pct",
        "risk_score",
        "longest_win_streak",
        "longest_loss_streak",
        "n_trades",
    ]

    cols_present = [c for c in cols_to_show if c in ranked.columns]

    print(
        "\n=== GLOBAL TOP SCENARIOS "
        "(sorted by '{}', desc; then max_drawdown_R asc when available) ===".format(sort_by)
    )
    print(ranked[cols_present].to_string(index=False))
    print("=== END GLOBAL TOP SCENARIOS ===\n")


# =========================================================
# PATH METADATA
# =========================================================

def parse_path_metadata(base: Path, csv_path: Path) -> dict:
    """
    Infer stop_tag_folder, run_tag_folder, direction_mode_folder,
    spread_tag_folder, exit_tag_folder from the relative path
    under SUMMARY_REPORTS_DIR.

    Supports layouts like:

    Legacy / no-stops:
      summaries/directional/tp1_time0/grid_scenarios_summary.csv
      summaries/inverse/spread_on/tp0_time1/grid_scenarios_summary.csv

    Stops (old style, no RUN_TAG):
      summaries/stops/inverse/spread_on/tp0_time1/grid_scenarios_stops_summary.csv

    Stops (new style with RUN_TAG, BTC):
      summaries/stops/btc_v10/inverse/spread_off/tp1_time0/grid_scenarios_stops_btc_v10_tp1_time0.csv
    """
    rel = csv_path.relative_to(base)
    parts = rel.parts  # tuple of path components

    meta = {
        "stop_tag_folder": "no_stops_legacy",
        "run_tag_folder": "no_run_tag_legacy",
        "direction_mode_folder": "unknown",
        "spread_tag_folder": "spread_unknown",
        "exit_tag_folder": "exit_unknown",
        "summary_file_name": csv_path.name,
    }

    if len(parts) < 2:
        print(f"[WARN] Skipping unexpected summary path (too short): {csv_path}")
        return meta

    # 1) Find direction folder
    direction_idx = None
    for i, p in enumerate(parts[:-1]):  # exclude .csv file
        if p in ("directional", "inverse"):
            direction_idx = i
            break

    if direction_idx is None:
        print(f"[WARN] Could not find direction folder in path: {csv_path}")
        return meta

    direction_mode_folder = parts[direction_idx]

    # 2) stop_tag_folder + optional run_tag_folder
    if direction_idx == 0:
        stop_tag_folder = "no_stops_legacy"
        run_tag_folder = "no_run_tag_legacy"
    elif direction_idx == 1:
        stop_tag_folder = parts[0]
        run_tag_folder = "no_run_tag_legacy"
    else:
        stop_tag_folder = parts[0]
        run_tag_folder = parts[1]

    meta["stop_tag_folder"] = stop_tag_folder
    meta["run_tag_folder"] = run_tag_folder
    meta["direction_mode_folder"] = direction_mode_folder

    # 3) Remaining bits → spread_tag + exit_tag
    remaining = parts[direction_idx + 1 : -1]

    if len(remaining) == 1:
        meta["exit_tag_folder"] = remaining[0]
        meta["spread_tag_folder"] = "spread_off_legacy"
    elif len(remaining) >= 2:
        meta["spread_tag_folder"] = remaining[0]
        meta["exit_tag_folder"] = remaining[1]

    return meta


# =========================================================
# EXTRA METRICS
# =========================================================

def _ensure_and_compute_additional_metrics(global_df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure extra metric columns exist and compute where possible:

    - dd_per_return      = abs(max_drawdown_R)   / percent_return
    - dd_per_return_pct  = abs(max_drawdown_pct) / percent_return
    - risk_score         = percent_return        / abs(max_drawdown_pct)
    """
    if "percent_return" not in global_df.columns:
        return global_df

    # Cast relevant columns to numeric where present
    for col in [
        "percent_return",
        "max_drawdown_R",
        "max_drawdown_pct",
        "dd_per_return",
        "dd_per_return_pct",
        "risk_score",
    ]:
        if col in global_df.columns:
            global_df[col] = pd.to_numeric(global_df[col], errors="coerce")

    # Ensure target columns exist
    for col in ["dd_per_return", "dd_per_return_pct", "risk_score"]:
        if col not in global_df.columns:
            global_df[col] = pd.NA

    # R-based dd_per_return
    if "max_drawdown_R" in global_df.columns:
        mask_ddR = (
            global_df["dd_per_return"].isna()
            & global_df["max_drawdown_R"].notna()
            & global_df["percent_return"].notna()
            & (global_df["percent_return"] != 0)
        )
        global_df.loc[mask_ddR, "dd_per_return"] = (
            global_df.loc[mask_ddR, "max_drawdown_R"].abs()
            / global_df.loc[mask_ddR, "percent_return"].astype(float)
        )

    # Percent-based metrics using max_drawdown_pct
    if "max_drawdown_pct" in global_df.columns:
        mask_pct = (
            global_df["max_drawdown_pct"].notna()
            & global_df["percent_return"].notna()
            & (global_df["percent_return"] != 0)
        )

        # dd_per_return_pct
        mask_ddpct = mask_pct & global_df["dd_per_return_pct"].isna()
        global_df.loc[mask_ddpct, "dd_per_return_pct"] = (
            global_df.loc[mask_ddpct, "max_drawdown_pct"].abs()
            / global_df.loc[mask_ddpct, "percent_return"].astype(float)
        )

        # risk_score = %return / 1% max DD
        mask_risk = mask_pct & global_df["risk_score"].isna()
        global_df.loc[mask_risk, "risk_score"] = (
            global_df.loc[mask_risk, "percent_return"].astype(float)
            / global_df.loc[mask_risk, "max_drawdown_pct"].abs()
        )

    return global_df


def _reorder_columns(global_df: pd.DataFrame) -> pd.DataFrame:
    """
    Re-order columns so the key DD/equity fields sit together:

        max_drawdown_cash, max_drawdown_R, max_drawdown_pct, final_equity, percent_return

    Everything else keeps its original relative order.
    """
    desired_block = [
        "max_drawdown_cash",
        "max_drawdown_R",
        "max_drawdown_pct",
        "final_equity",
        "percent_return",
    ]

    cols = list(global_df.columns)
    block_present = [c for c in desired_block if c in cols]
    others = [c for c in cols if c not in block_present]

    # Put "others" first, then the block at the end (but contiguous)
    new_order = others + block_present
    global_df = global_df[new_order]
    return global_df


# =========================================================
# MAIN
# =========================================================

def main():
    ensure_directories()

    base = Path(SUMMARY_REPORTS_DIR)

    print(f"[INFO] Scanning for grid_scenarios*.csv under: {base}")

    all_dfs = []

    # Look for ALL scenario summaries (basic + stops etc.)
    for csv_path in base.rglob("grid_scenarios_stops_*.csv"):
        meta = parse_path_metadata(base, csv_path)

        print(
            f"[INFO] Loading summary from: {csv_path} "
            f"(stop_tag_folder={meta['stop_tag_folder']}, "
            f"run_tag_folder={meta['run_tag_folder']}, "
            f"direction_mode_folder={meta['direction_mode_folder']}, "
            f"spread_tag_folder={meta['spread_tag_folder']}, "
            f"exit_tag_folder={meta['exit_tag_folder']})"
        )

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[WARN] Failed to read {csv_path}: {e}")
            continue

        for key, value in meta.items():
            df[key] = value

        all_dfs.append(df)

    if not all_dfs:
        print(
            "[WARN] No grid_scenarios*.csv files found. "
            "Have you run the grid backtests yet?"
        )
        return

    global_df = pd.concat(all_dfs, ignore_index=True)

    # direction_mode fallback (if not present in CSV)
    if "direction_mode" not in global_df.columns:
        global_df["direction_mode"] = global_df.get("direction_mode_folder", "unknown")

    # Compute extra metrics
    global_df = _ensure_and_compute_additional_metrics(global_df)

    # Reorder columns: group DD/equity
    global_df = _reorder_columns(global_df)

    # ---- Save combined leaderboard ----
    base_name = "global_grid_leaderboard_ALL"
    ext = ".csv"
    out_path = base / f"{base_name}{ext}"

    if out_path.exists():
        counter = 1
        while True:
            candidate = base / f"{base_name}_{counter:03d}{ext}"
            if not candidate.exists():
                out_path = candidate
                break
            counter += 1

    global_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved global leaderboard to: {out_path}")

    # Print global top scenarios
    print_top_global(global_df, n=50, sort_by="percent_return")


if __name__ == "__main__":
    main()
