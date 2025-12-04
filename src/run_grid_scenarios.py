"""
run_grid_scenarios.py (BTC smoke-test)
--------------------------------------

Light GRID backtester (but now with STOP MODES) for the inverse BTC herding model.

Runs a grid over:

- T_seconds      (cluster window)
- K_unique       (unique traders)
- hold_minutes   (time-based exit horizon)
- sl_distance    (defines 1R in BTCUSD price units)
- tp_R_multiple  (TP distance in R multiples)
- entry_mode     ("prop", "oanda_open", "oanda_close")
- stop_mode      (see STOP_MODES below)
- ATR / Chandelier params (depending on stop_mode)

Global toggles:

- DIRECTION_MODE : "directional" or "inverse"
- USE_TP_EXIT    : True / False
- USE_TIME_EXIT  : True / False

STOP_MODES options (edit this list to choose which ones to test):

    "fixed"             : fixed SL at entry +/- sl_distance
    "atr_static"        : ATR-based stop, fixed after entry
    "atr_trailing"      : ATR-based stop, trailing (close +/- ATR*trail_mult)
    "chandelier"        : Chandelier-style trailing stop (high/low +/- ATR*trail_mult)
    "atr_trailing_only" : SAME as atr_trailing, but forces NO TP and NO time exit
                          (pure trailing-stop exit regardless of USE_TP_EXIT/USE_TIME_EXIT)

Outputs:

- SUMMARY_REPORTS_DIR / "basic" / RUN_TAG / <mode> / <spread_tag> / <exit_tag> /
    grid_scenarios_basic_<RUN_TAG>.csv

Optional (controlled by toggles):

- Per-scenario trades CSVs
- Equity+drawdown plots
- Heatmaps
- Distributions
"""

from pathlib import Path
from itertools import product

import matplotlib.pyplot as plt
import pandas as pd

from config import (
    ensure_directories,
    SUMMARY_REPORTS_DIR,
    SCENARIO_REPORTS_DIR,
    EQUITY_FIG_DIR,
)
from load_data import load_trades, load_candles
from clustering import find_cluster_signals
from mapping import map_signals_to_candles, prepare_candles_for_mapping
from backtest import backtest_time_exit, BacktestConfig


# =========================
# USER CONFIG — GRID (BTC)
# =========================

RUN_TAG = "btc_smoke3"

# Ranges (small, fast to run — edit freely):
GRID_T_SECONDS = [70, 120]                # cluster window (seconds)
GRID_K_UNIQUE = [2]                      # unique traders
GRID_HOLD_MINUTES = [30]
GRID_SL_DISTANCE = [50.0, 100.0, 150.0]  # BTCUSD price distance (1R)
GRID_TP_R_MULTIPLE = [1.0, 2.0, 3.0]        # 1R, 2R, 3R

ENTRY_MODES = ["prop"]  # can later add "oanda_open", "oanda_close"


# =========================
# USER CONFIG — STOP MODES
# =========================

# Choose which stop styles you want to include in this smoke grid:
#
# Available options:
#   "fixed"
#   "atr_static"
#   "atr_trailing"
#   "chandelier"
#   "atr_trailing_only"  # ATR trailing but forces NO TP and NO time exit
#
STOP_MODES = ["chandelier"]

# ATR / Chandelier param ranges (kept tight for smoke testing)
MIN_ATR_PERIOD = 7
MAX_ATR_PERIOD = 14
ATR_PERIOD_STEP = 7          # 7, 14

MIN_ATR_INIT_MULT = 2
MAX_ATR_INIT_MULT = 3
ATR_INIT_MULT_STEP = 1       # 2, 3

MIN_ATR_TRAIL_MULT = 2
MAX_ATR_TRAIL_MULT = 3
ATR_TRAIL_MULT_STEP = 1      # 2, 3

MIN_CHAN_LOOKBACK = 20
MAX_CHAN_LOOKBACK = 40
CHAN_LOOKBACK_STEP = 20      # 20, 40

GRID_ATR_PERIOD = list(range(MIN_ATR_PERIOD, MAX_ATR_PERIOD + 1, ATR_PERIOD_STEP))
GRID_ATR_INIT_MULT = [float(x) for x in range(MIN_ATR_INIT_MULT, MAX_ATR_INIT_MULT + 1, ATR_INIT_MULT_STEP)]
GRID_ATR_TRAIL_MULT = [float(x) for x in range(MIN_ATR_TRAIL_MULT, MAX_ATR_TRAIL_MULT + 1, ATR_TRAIL_MULT_STEP)]
GRID_CHAN_LOOKBACK = list(range(MIN_CHAN_LOOKBACK, MAX_CHAN_LOOKBACK + 1, CHAN_LOOKBACK_STEP))


# =========================
# USER CONFIG — GLOBAL TOGGLES
# =========================

# Direction: inverse by default (fade the crowd)
DIRECTION_MODE = "inverse"   # "directional" or "inverse"

# Exit logic:
USE_TP_EXIT = True           # if False, TP ignored
USE_TIME_EXIT = False        # if False, no time exit, only SL/TP/FORCED

# Spread modelling (in BTCUSD price units)
APPLY_SPREAD = False         # for BTC we keep spread OFF in this smoke test
SPREAD_DOLLARS = 0.0         # ignored when APPLY_SPREAD is False

# Per-scenario outputs
SAVE_TRADES_PER_SCENARIO = False
PLOT_EQUITY_PER_SCENARIO = False   # You can flip to True once you like specific scenarios

# Aggregated visuals
GENERATE_HEATMAPS = False
GENERATE_DISTRIBUTIONS = False


# =========================
# USER CONFIG — HEATMAPS
# =========================

HEATMAP_METRICS = [
    "avg_R",
    "win_rate",
    "max_drawdown_R",
    "final_equity",
    "profit_factor",
    "tp_rate",
    "sl_rate",
    "percent_return",
    "longest_win_streak",
    "longest_loss_streak",
]


# =========================
# INTERNAL HELPERS
# =========================

def get_entry_price_source(entry_mode: str) -> str:
    """
    For mapping/QC only.
    Prop uses trigger price, but we still attach candle open for QC.
    """
    if entry_mode == "oanda_open":
        return "open"
    elif entry_mode == "oanda_close":
        return "close"
    else:  # "prop"
        return "open"


def add_atr_columns(candles: pd.DataFrame, periods) -> pd.DataFrame:
    """
    Add ATR columns (e.g. ATR_7, ATR_14) to the candles DataFrame.

    Expects columns: 'open_time', 'high', 'low', 'close'.
    """
    candles = candles.sort_values("open_time").reset_index(drop=True).copy()

    high = candles["high"]
    low = candles["low"]
    close = candles["close"]

    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    candles["TR"] = tr

    for p in periods:
        col = f"ATR_{p}"
        candles[col] = candles["TR"].rolling(window=p, min_periods=p).mean()

    return candles


def iter_stop_param_combos():
    """
    Generate (stop_mode, atr_period, atr_init_mult, atr_trail_mult, chandelier_lookback) combos.

    - fixed             => no ATR params (all None)
    - atr_static        => atr_period x atr_init_mult
    - atr_trailing      => atr_period x atr_init_mult x atr_trail_mult
    - chandelier        => atr_period x atr_init_mult x atr_trail_mult x chan_lookback
    - atr_trailing_only => SAME params as atr_trailing, but used to enforce
                           "trailing stop only" behaviour (no TP/time exit).
    """
    for stop_mode in STOP_MODES:
        if stop_mode == "fixed":
            yield stop_mode, None, None, None, None

        elif stop_mode == "atr_static":
            for atr_period, atr_init in product(GRID_ATR_PERIOD, GRID_ATR_INIT_MULT):
                yield stop_mode, atr_period, atr_init, None, None

        elif stop_mode in ("atr_trailing", "atr_trailing_only"):
            for atr_period, atr_init, atr_trail in product(
                GRID_ATR_PERIOD, GRID_ATR_INIT_MULT, GRID_ATR_TRAIL_MULT
            ):
                yield stop_mode, atr_period, atr_init, atr_trail, None

        elif stop_mode == "chandelier":
            for atr_period, atr_init, atr_trail, chan_lb in product(
                GRID_ATR_PERIOD, GRID_ATR_INIT_MULT, GRID_ATR_TRAIL_MULT, GRID_CHAN_LOOKBACK
            ):
                yield stop_mode, atr_period, atr_init, atr_trail, chan_lb

        else:
            raise ValueError(f"Unknown stop_mode: {stop_mode}")


def generate_all_param_heatmaps(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """
    Generate heatmaps for EACH metric in HEATMAP_METRICS and for EACH
    combination of:
      - K_unique
      - sl_distance
      - tp_R_multiple
      - entry_mode

    X axis: T_seconds
    Y axis: hold_minutes
    Colour: that metric (e.g. avg_R, win_rate, ...).
    """
    if summary_df.empty:
        print("[WARN] No summary data for heatmaps.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    unique_K = sorted(summary_df["K_unique"].unique())
    unique_SL = sorted(summary_df["sl_distance"].unique())
    unique_TP = sorted(summary_df["tp_R_multiple"].unique())
    unique_entry = sorted(summary_df["entry_mode"].unique())

    x_param = "T_seconds"
    y_param = "hold_minutes"

    n_plots = 0

    for metric in HEATMAP_METRICS:
        if metric not in summary_df.columns:
            print(f"[WARN] Metric '{metric}' not found in summary_df; skipping it.")
            continue

        for K in unique_K:
            for SL in unique_SL:
                for TP in unique_TP:
                    for entry_mode in unique_entry:
                        df = summary_df[
                            (summary_df["K_unique"] == K)
                            & (summary_df["sl_distance"] == SL)
                            & (summary_df["tp_R_multiple"] == TP)
                            & (summary_df["entry_mode"] == entry_mode)
                        ]

                        if df.empty:
                            continue

                        if x_param not in df.columns or y_param not in df.columns:
                            print(
                                f"[WARN] Missing {x_param}/{y_param} for "
                                f"K={K}, SL={SL}, TP={TP}, entry_mode={entry_mode}"
                            )
                            continue

                        pivot = df.pivot_table(
                            index=y_param,
                            columns=x_param,
                            values=metric,
                            aggfunc="mean",
                        )

                        pivot = pivot.sort_index(axis=0).sort_index(axis=1)

                        fig, ax = plt.subplots(figsize=(8, 6))
                        im = ax.imshow(
                            pivot.values,
                            aspect="auto",
                            origin="lower",
                            interpolation="nearest",
                            cmap="coolwarm",
                        )

                        ax.set_yticks(range(len(pivot.index)))
                        ax.set_yticklabels(pivot.index)
                        ax.set_ylabel(y_param)

                        ax.set_xticks(range(len(pivot.columns)))
                        ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
                        ax.set_xlabel(x_param)

                        title = (
                            f"{metric} — K={K}, SL={SL}, TP_R={TP}, "
                            f"entry_mode={entry_mode}"
                        )
                        ax.set_title(title)

                        cbar = fig.colorbar(im, ax=ax)
                        cbar.set_label(metric)

                        fig.tight_layout()

                        filename = (
                            f"grid_heatmap_{metric}_"
                            f"K{K}_SL{SL}_TP{TP}_{entry_mode}.png"
                        )
                        out_path = out_dir / filename
                        fig.savefig(out_path, dpi=150)
                        plt.close(fig)

                        print(f"[INFO] Saved heatmap: {out_path}")
                        n_plots += 1

    if n_plots == 0:
        print("[WARN] No heatmaps were generated (no valid combinations).")
    else:
        print(f"[INFO] Generated {n_plots} heatmaps in {out_dir}")


def generate_distributions(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """
    Generate distribution-style plots from the GRID summary:

    1) Global histograms:
       - percent_return across all scenarios
       - avg_R across all scenarios

    2) Per-SL histograms of percent_return
    3) Per-TP histograms of percent_return
    4) Scatter diagnostics.
    """
    if summary_df.empty:
        print("[WARN] No summary data for distributions.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    if "percent_return" in summary_df.columns:
        vals = summary_df["percent_return"].dropna()
        if not vals.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(vals, bins=50, density=True)
            ax.set_title("Distribution of Percent Return Across Scenarios")
            ax.set_xlabel("Percent Return")
            ax.set_ylabel("Density")
            fig.tight_layout()
            path = out_dir / "distribution_percent_return_all_scenarios.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"[INFO] Saved: {path}")

    if "avg_R" in summary_df.columns:
        vals = summary_df["avg_R"].dropna()
        if not vals.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(vals, bins=50, density=True)
            ax.set_title("Distribution of Avg R Across Scenarios")
            ax.set_xlabel("Average R")
            ax.set_ylabel("Density")
            fig.tight_layout()
            path = out_dir / "distribution_avg_R_all_scenarios.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"[INFO] Saved: {path}")

    if "percent_return" in summary_df.columns and "sl_distance" in summary_df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(summary_df["sl_distance"], summary_df["percent_return"])
        ax.set_title("SL Distance vs Percent Return (per scenario)")
        ax.set_xlabel("SL Distance")
        ax.set_ylabel("Percent Return")
        fig.tight_layout()
        path = out_dir / "scatter_SL_vs_percent_return.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[INFO] Saved: {path}")

    if "percent_return" in summary_df.columns and "tp_R_multiple" in summary_df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(summary_df["tp_R_multiple"], summary_df["percent_return"])
        ax.set_title("TP_R Multiple vs Percent Return (per scenario)")
        ax.set_xlabel("TP_R Multiple")
        ax.set_ylabel("Percent Return")
        fig.tight_layout()
        path = out_dir / "scatter_TP_vs_percent_return.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[INFO] Saved: {path}")


def plot_equity_and_drawdown(
    trades: pd.DataFrame,
    scenario_name: str,
    out_dir: Path,
) -> None:
    """
    Plot equity and drawdown in one figure:

    - Top: equity curve
    - Bottom: drawdown curve

    Uses:
      - trades['entry_time']
      - trades['equity']
      - trades['drawdown']
    """
    if trades.empty:
        return

    if not {"entry_time", "equity", "drawdown"}.issubset(trades.columns):
        print(f"[WARN] Missing columns for equity/drawdown plot for {scenario_name}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    df = trades.sort_values("entry_time")

    ax_eq.plot(df["entry_time"], df["equity"])
    ax_eq.set_title(f"Equity & Drawdown — {scenario_name}")
    ax_eq.set_ylabel("Equity")
    ax_eq.grid(True)

    ax_dd.plot(df["entry_time"], df["drawdown"])
    ax_dd.set_ylabel("Drawdown")
    ax_dd.set_xlabel("Time")
    ax_dd.grid(True)

    fig.tight_layout()

    out_path = out_dir / f"equity_dd_{scenario_name}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"[INFO] Saved equity+drawdown curve to: {out_path}")


def print_top_scenarios(
    summary_df: pd.DataFrame,
    n: int = 30,
    sort_by: str = "percent_return",
) -> None:
    """
    Print the top-N scenarios sorted by a chosen metric (default: percent_return).
    """
    if summary_df.empty:
        print("[WARN] No summary data to rank scenarios.")
        return

    if sort_by not in summary_df.columns:
        print(f"[WARN] sort_by='{sort_by}' not in summary_df columns; cannot rank.")
        print(f"       Available columns: {list(summary_df.columns)}")
        return

    df = summary_df.dropna(subset=[sort_by]).copy()
    if df.empty:
        print(f"[WARN] No non-NaN values for metric '{sort_by}'.")
        return

    df = df.sort_values(sort_by, ascending=False).head(n)

    cols_to_show = [
        "scenario_name",
        "stop_mode",
        "atr_period",
        "atr_init_mult",
        "atr_trail_mult",
        "chandelier_lookback",
        "T_seconds",
        "K_unique",
        "hold_minutes",
        "sl_distance",
        "tp_R_multiple",
        "entry_mode",
        "direction_mode",
        "use_tp_exit",
        "use_time_exit",
        "percent_return",
        "avg_R",
        "win_rate",
        "max_drawdown_R",
        "profit_factor",
        "longest_win_streak",
        "longest_loss_streak",
        "n_trades",
    ]

    cols_present = [c for c in cols_to_show if c in df.columns]

    print("\n=== TOP SCENARIOS (sorted by '{}', desc) ===".format(sort_by))
    print(df[cols_present].to_string(index=False))
    print("=== END TOP SCENARIOS ===\n")


# =========================
# MAIN GRID RUNNER
# =========================

def main():
    ensure_directories()

    mode_tag = DIRECTION_MODE.lower()
    exit_tag = f"tp{int(USE_TP_EXIT)}_time{int(USE_TIME_EXIT)}"
    spread_tag = "spread_on" if APPLY_SPREAD else "spread_off"

    # Namespaced dirs (similar style to stops script, but under "basic")
    scenario_dir = SCENARIO_REPORTS_DIR / "basic" / RUN_TAG / mode_tag / spread_tag / exit_tag
    summary_dir = SUMMARY_REPORTS_DIR / "basic" / RUN_TAG / mode_tag / spread_tag / exit_tag
    heatmap_dir = EQUITY_FIG_DIR.parent / "grid_heatmaps_basic" / RUN_TAG / mode_tag / spread_tag / exit_tag
    distrib_dir = EQUITY_FIG_DIR.parent / "distributions_basic" / RUN_TAG / mode_tag / spread_tag / exit_tag
    equity_dir = EQUITY_FIG_DIR / "basic" / RUN_TAG / mode_tag / spread_tag / exit_tag

    scenario_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    distrib_dir.mkdir(parents=True, exist_ok=True)
    equity_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading trades & candles...")
    trades = load_trades()
    candles = load_candles()
    candles = prepare_candles_for_mapping(candles)
    candles = add_atr_columns(candles, periods=GRID_ATR_PERIOD)
    print(f"[INFO] Trades: {len(trades)}, Candles: {len(candles)}")
    print(f"[INFO] ATR columns added: {[f'ATR_{p}' for p in GRID_ATR_PERIOD]}")

    signals_cache = {}
    mapped_cache = {}
    stop_param_combos = list(iter_stop_param_combos())
    n_stop_combos = len(stop_param_combos)

    summary_rows = []

    total_scenarios = (
        len(GRID_T_SECONDS)
        * len(GRID_K_UNIQUE)
        * len(GRID_HOLD_MINUTES)
        * len(GRID_SL_DISTANCE)
        * len(GRID_TP_R_MULTIPLE)
        * len(ENTRY_MODES)
        * n_stop_combos
    )
    scenario_counter = 0

    for T_seconds, K_unique in product(GRID_T_SECONDS, GRID_K_UNIQUE):
        key_sig = (T_seconds, K_unique)
        if key_sig not in signals_cache:
            print(f"[INFO] Building signals for T={T_seconds}s, K={K_unique}...")
            sig_df = find_cluster_signals(trades, T_seconds=T_seconds, K_unique=K_unique)
            signals_cache[key_sig] = sig_df
            print(f"[INFO]   Signals found: {len(sig_df)}")
        else:
            sig_df = signals_cache[key_sig]

        if sig_df.empty:
            print(f"[WARN] No signals for T={T_seconds}, K={K_unique}; skipping all combos.")
            continue

        for entry_mode in ENTRY_MODES:
            key_map = (T_seconds, K_unique, entry_mode)
            if key_map not in mapped_cache:
                entry_price_source = get_entry_price_source(entry_mode)
                print(
                    f"[INFO] Mapping signals to candles for "
                    f"T={T_seconds}, K={K_unique}, entry_mode={entry_mode} "
                    f"(entry_price_source={entry_price_source})..."
                )
                sig_mapped, qc_summary = map_signals_to_candles(
                    sig_df,
                    candles,
                    entry_price_source=entry_price_source,
                )
                mapped_cache[key_map] = sig_mapped
                print(f"[INFO]   Mapped signals: {len(sig_mapped)}")

                if sig_mapped.empty:
                    print(
                        f"[WARN] No mapped signals for T={T_seconds}, "
                        f"K={K_unique}, entry_mode={entry_mode}; skipping."
                    )
                    continue
            else:
                sig_mapped = mapped_cache[key_map]

            if sig_mapped.empty:
                continue

            for stop_mode, atr_period, atr_init, atr_trail, chan_lb in stop_param_combos:
                for hold_minutes, sl_distance, tp_R_multiple in product(
                    GRID_HOLD_MINUTES, GRID_SL_DISTANCE, GRID_TP_R_MULTIPLE
                ):
                    scenario_counter += 1

                    # Effective exit flags and stop_mode fed to backtest
                    if stop_mode == "atr_trailing_only":
                        effective_use_tp_exit = False
                        effective_use_time_exit = False
                        actual_stop_mode = "atr_trailing"
                    else:
                        effective_use_tp_exit = USE_TP_EXIT
                        effective_use_time_exit = USE_TIME_EXIT
                        actual_stop_mode = stop_mode

                    print(
                        f"[INFO] Scenario {scenario_counter}/{total_scenarios}: "
                        f"T={T_seconds}, K={K_unique}, H={hold_minutes}, "
                        f"SL={sl_distance}, TP_R={tp_R_multiple}, "
                        f"entry_mode={entry_mode}, DIR={DIRECTION_MODE}, "
                        f"stop_mode={stop_mode} (actual={actual_stop_mode}), "
                        f"ATR_P={atr_period}, ATR_I={atr_init}, ATR_T={atr_trail}, "
                        f"CH_LB={chan_lb}, use_tp_exit={effective_use_tp_exit}, "
                        f"use_time_exit={effective_use_time_exit}"
                    )

                    cfg = BacktestConfig(
                        hold_minutes=hold_minutes,
                        sl_distance=sl_distance,
                        entry_mode=entry_mode,
                        direction_mode=DIRECTION_MODE,
                        tp_R_multiple=tp_R_multiple,
                        use_tp_exit=effective_use_tp_exit,
                        use_time_exit=effective_use_time_exit,
                        apply_spread=APPLY_SPREAD,
                        spread_dollars=SPREAD_DOLLARS,
                        stop_mode=actual_stop_mode,
                        atr_period=atr_period,
                        atr_init_mult=atr_init,
                        atr_trail_mult=atr_trail,
                        chandelier_lookback=chan_lb,
                    )

                    trades_bt, summary = backtest_time_exit(sig_mapped, candles, cfg)

                    stop_tag = stop_mode
                    if atr_period is not None and atr_init is not None:
                        stop_tag += f"_ATR{atr_period}_I{atr_init}"
                    if atr_trail is not None:
                        stop_tag += f"_T{atr_trail}"
                    if chan_lb is not None:
                        stop_tag += f"_CH{chan_lb}"

                    scenario_name = (
                        f"T{T_seconds}_K{K_unique}_H{hold_minutes}_"
                        f"SL{sl_distance}_TP{tp_R_multiple}_"
                        f"{entry_mode}_{DIRECTION_MODE}_{stop_tag}_"
                        f"{spread_tag}_{exit_tag}"
                    )

                    if PLOT_EQUITY_PER_SCENARIO and not trades_bt.empty:
                        plot_equity_and_drawdown(trades_bt, scenario_name, equity_dir)

                    if SAVE_TRADES_PER_SCENARIO and not trades_bt.empty:
                        trades_path = scenario_dir / f"trades_{scenario_name}.csv"
                        trades_bt.to_csv(trades_path, index=False)
                        print(f"[INFO]   Saved trades to: {trades_path}")

                    row = {
                        "scenario_name": scenario_name,
                        "T_seconds": T_seconds,
                        "K_unique": K_unique,
                        "hold_minutes": hold_minutes,
                        "sl_distance": sl_distance,
                        "tp_R_multiple": tp_R_multiple,
                        "entry_mode": entry_mode,
                        "direction_mode": DIRECTION_MODE,
                        "use_tp_exit": effective_use_tp_exit,
                        "use_time_exit": effective_use_time_exit,
                        "apply_spread": APPLY_SPREAD,
                        "spread_dollars": SPREAD_DOLLARS,
                        "stop_mode": stop_mode,
                        "atr_period": atr_period,
                        "atr_init_mult": atr_init,
                        "atr_trail_mult": atr_trail,
                        "chandelier_lookback": chan_lb,
                    }
                    row.update(summary)

                    summary_rows.append(row)

    if not summary_rows:
        print("[WARN] No scenarios produced any results. Nothing to save.")
        return

    summary_df = pd.DataFrame(summary_rows)

    summary_filename = f"grid_scenarios_basic_{RUN_TAG}.csv"
    summary_path = summary_dir / summary_filename
    summary_df.to_csv(summary_path, index=False)
    print(f"[INFO] Saved grid summary to: {summary_path}")

    if GENERATE_HEATMAPS:
        generate_all_param_heatmaps(summary_df, heatmap_dir)

    if GENERATE_DISTRIBUTIONS:
        generate_distributions(summary_df, distrib_dir)

    print_top_scenarios(summary_df, n=30, sort_by="percent_return")

    print("[INFO] Grid run complete.")


if __name__ == "__main__":
    main()
