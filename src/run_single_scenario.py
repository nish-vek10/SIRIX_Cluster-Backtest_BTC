#!/usr/bin/env python
"""
run_single_scenario.py (aligned with STOP-grid, BTC-ready)
---------------------------------------------------------

Run ONE concrete backtest scenario end-to-end, aligned with the STOP-grid:

- Uses the SAME BacktestConfig fields as run_grid_scenarios_stops.py
- Supports stop modes:
    * "fixed"
    * "atr_static"
    * "atr_trailing"
    * "chandelier"
    * "atr_trailing_only"        # alias: atr_trailing with NO TP and NO time exit
    * "chandelier_trailing_only" # alias: chandelier with NO TP and NO time exit

- Idea:
    You can paste values from any row in grid_scenarios_stops_*.csv
    (or experiment manually), and see the detailed trade log, equity,
    drawdown, and distributions for that exact configuration.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import hashlib

from matplotlib.colors import TwoSlopeNorm

from config import (
    ensure_directories,
    SUMMARY_REPORTS_DIR,
    SCENARIO_REPORTS_DIR,
    EQUITY_FIG_DIR,
)
from load_data import load_trades, load_candles
# NOTE: Backtest is risk-style agnostic; 2% dynamic risk vs static
# is handled inside backtest_time_exit via its config.
from clustering import find_cluster_signals
from mapping import map_signals_to_candles, prepare_candles_for_mapping
from backtest import backtest_time_exit, BacktestConfig


# =========================
# HELPERS — MAX DRAWDOWN % + RISK-SCALED RETURNS
# =========================

def compute_max_drawdown_pct(equity: pd.Series) -> float:
    """
    Classical portfolio-style Maximum Drawdown (MDD %) from an equity curve.

    MDD% = min_t (Equity_t - Peak_t) / Peak_t * 100

    Returns a negative percentage (e.g. -25.3 for -25.3%).
    This is independent of whether your risk model is dynamic (2%/trade)
    or static, because it only looks at the equity curve.
    """
    if equity is None or equity.empty:
        return np.nan

    eq = equity.astype(float).reset_index(drop=True)
    rolling_max = eq.cummax()
    valid = rolling_max > 0
    if not valid.any():
        return np.nan

    dd_pct = pd.Series(np.nan, index=eq.index, dtype=float)
    dd_pct[valid] = (eq[valid] - rolling_max[valid]) / rolling_max[valid]

    if dd_pct.notna().any():
        return float(dd_pct.min() * 100.0)
    return np.nan


# Risk scaling levels: 0.5% and 1.0% per trade
RISK_FRACTIONS_FOR_SCALING = [0.005, 0.01]  # 0.5%, 1.0%


def simulate_percent_returns_for_risk_levels(
    r_series: pd.Series,
    risk_fracs,
    starting_equity: float = 10000.0,
) -> dict:
    """
    Given a per-trade R series (pnl_R) and a list of risk fractions
    (e.g. 0.005 = 0.5% per trade), replay the equity curve for each
    risk level and return percent returns for each.

    This is independent of how the original backtest sized trades:
    we only use the sequence of R's.
    """
    out = {}
    if r_series is None or r_series.empty:
        return out

    r_vals = r_series.dropna().astype(float).values

    for f in risk_fracs:
        eq = starting_equity
        for r in r_vals:
            eq *= (1.0 + f * r)
        pct = (eq / starting_equity - 1.0) * 100.0

        # e.g. 0.5 -> "0_5", 1.0 -> "1_0"
        label = f"{f * 100:.1f}".replace(".", "_")
        key = f"percent_return_risk_{label}pc"
        out[key] = pct

    return out


# =========================
# USER CONFIG — SCENARIO
# =========================
# Paste values from a chosen grid row here.

# Cluster params
T_seconds = 120
K_unique = 2

# Exit / risk params
hold_minutes = 30
sl_distance = 50.0    # baseline SL in price units (defines 1R for fixed mode)

# Entry mode (same as grid)
entry_mode = "prop"  # "prop", "oanda_open", "oanda_close"

# Direction logic
# "directional" = follow the cluster signal (BUY->BUY, SELL->SELL)
# "inverse"     = fade the signal        (BUY->SELL, SELL->BUY)
direction_mode = "inverse"  # "directional" or "inverse"

# TP in R-multiples of SL
# Example: sl_distance=2.0, tp_R_multiple=2.0 -> TP distance=4.0
tp_R_multiple = 2.0  # set to None to disable TP entirely (except special stop modes)

# Exit toggles (BEFORE any special handling like atr_trailing_only)
use_tp_exit = True     # matches the grid EXIT_CONFIGS semantics
use_time_exit = False   # True to enable time-based exit at hold_minutes


# =========================
# USER CONFIG — STOP MODE
# =========================
# These fields mirror run_grid_scenarios_stops*.py exactly.
#
# Available STOP_MODE values:
#   "fixed"
#   "atr_static"
#   "atr_trailing"
#   "chandelier"
#   "atr_trailing_only"        # alias: atr_trailing with NO TP and NO time exit
#   "chandelier_trailing_only" # alias: chandelier with NO TP and NO time exit
#
STOP_MODE = "chandelier"

# ATR/chandelier parameters (only used if relevant for STOP_MODE)
ATR_PERIOD = 5             # same range as GRID_ATR_PERIOD in grid script
ATR_INIT_MULT = 3.0        # X * ATR initial
ATR_TRAIL_MULT = 2.0       # X * ATR trail (for trailing / chandelier)
CHANDELIER_LOOKBACK = 10   # lookback window for chandelier highs/lows


# =========================
# USER CONFIG — SPREAD
# =========================

APPLY_SPREAD = False        # True to include spread, False to ignore
SPREAD_DOLLARS = 0.0        # size of the spread in price units


# =========================
# USER CONFIG — OUTPUT TOGGLES
# =========================

SAVE_TRADES_CSV = True          # save detailed trades log
PLOT_EQUITY = True              # plot equity + drawdown
PLOT_HEATMAP = False             # plot time-of-day heatmaps
PLOT_DISTRIBUTIONS = False       # per-trade distributions

# If True, save under the same "stops" namespace as run_grid_scenarios_stops.py
USE_STOPS_NAMESPACE = True
RUN_TAG = "btc_v2_single_chandelier2"           # align with your BTC grid RUN_TAG


def make_safe_scenario_dir(base_dir: Path, scenario_name: str, max_len: int = 80) -> Path:
    """
    Create a reasonably short, filesystem-safe subfolder for this scenario.

    - Replaces spaces with underscores.
    - Truncates to max_len characters.
    - Appends a short hash so different long names don't collide.
    """
    slug = scenario_name.replace(" ", "_")

    # Attach a short hash for uniqueness
    h = hashlib.md5(slug.encode("utf-8")).hexdigest()[:6]

    if len(slug) > max_len:
        # Leave room for "__" + hash
        slug = slug[: max_len - 8] + "__" + h
    else:
        slug = f"{slug}__{h}"

    scenario_dir = base_dir / slug
    scenario_dir.mkdir(parents=True, exist_ok=True)
    return scenario_dir


# =========================
# PLOTTING HELPERS
# =========================

def plot_equity_and_drawdown(
    trades: pd.DataFrame,
    scenario_name: str,
    out_dir: Path,
) -> None:
    """
    Plot equity and drawdown:

    - Smoothed equity line + light shaded area to starting equity (top)
    - Smoothed drawdown line + light shaded area (bottom)
    - Zero line added for reference on drawdown
    """
    if trades.empty:
        print(f"[WARN] No trades for equity/drawdown plot: {scenario_name}")
        return

    required_cols = {"entry_time", "equity", "drawdown"}
    if not required_cols.issubset(trades.columns):
        print(f"[WARN] Missing columns {required_cols - set(trades.columns)} "
              f"for equity/drawdown plot for {scenario_name}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    df = trades.sort_values("entry_time").copy()

    def _smooth(series: pd.Series, window: int = 3) -> pd.Series:
        if len(series) < window:
            return series
        return (
            series.rolling(window=window, center=True)
            .mean()
            .bfill()
            .ffill()
        )

    t = df["entry_time"]
    equity = df["equity"].astype(float)
    drawdown = df["drawdown"].astype(float)

    equity_smooth = _smooth(equity, window=3)
    drawdown_smooth = _smooth(drawdown, window=3)

    equity_baseline = float(equity_smooth.iloc[0])

    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1,
        figsize=(10, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    # Equity (top)
    ax_eq.fill_between(
        t,
        equity_baseline,
        equity_smooth,
        where=equity_smooth >= equity_baseline,
        alpha=0.10,
        color="blue",
    )
    ax_eq.plot(
        t,
        equity_smooth,
        color="blue",
        linewidth=1.8,
    )
    ax_eq.set_title(f"Equity & Drawdown — {scenario_name}")
    ax_eq.set_ylabel("Equity")
    ax_eq.grid(True, alpha=0.3)

    # Drawdown (bottom)
    ax_dd.fill_between(
        t,
        drawdown_smooth,
        0,
        where=(drawdown_smooth < 0),
        color="red",
        alpha=0.15,
    )
    ax_dd.plot(
        t,
        drawdown_smooth,
        color="red",
        linewidth=1.6,
    )
    ax_dd.axhline(0, color="black", linewidth=0.8)

    ax_dd.set_ylabel("Drawdown")
    ax_dd.set_xlabel("Time")
    ax_dd.grid(True, alpha=0.3)

    fig.tight_layout()

    out_path = out_dir / f"equity_dd_{scenario_name}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"[INFO] Saved equity+drawdown curve to: {out_path}")


def _plot_hour_side_metric_heatmap(
    trades: pd.DataFrame,
    scenario_name: str,
    out_dir: Path,
    value_col: str,
    metric_name: str,
    aggfunc,
    center_at_zero: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """
    Generic helper: Hour-of-day (UK) vs trade_side heatmap for a given metric.
    """
    if trades.empty:
        print(f"[WARN] No trades for {metric_name} heatmap.")
        return

    required_cols = {"entry_hour", "trade_side", value_col}
    if not required_cols.issubset(trades.columns):
        print(f"[WARN] Missing columns {required_cols - set(trades.columns)} "
              f"for {metric_name} heatmap in {scenario_name}")
        return

    pivot = trades.pivot_table(
        index="entry_hour",
        columns="trade_side",
        values=value_col,
        aggfunc=aggfunc,
    )

    full_idx = pd.Index(range(24), name="entry_hour")
    pivot = pivot.reindex(full_idx)

    if pivot.empty or pivot.shape[1] == 0:
        print(f"[WARN] No data for {metric_name} heatmap in {scenario_name}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    data = pivot.values.astype(float)

    norm = None
    if center_at_zero:
        data_min = np.nanmin(data)
        data_max = np.nanmax(data)
        if np.isfinite(data_min) and np.isfinite(data_max) and data_min != data_max:
            max_abs = max(abs(data_min), abs(data_max))
            norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
    else:
        if vmin is None:
            vmin = np.nanmin(data)
        if vmax is None:
            vmax = np.nanmax(data)
        if not (np.isfinite(vmin) and np.isfinite(vmax)):
            vmin = vmax = None

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        data,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="RdYlGn",
        norm=norm,
        vmin=None if center_at_zero else vmin,
        vmax=None if center_at_zero else vmax,
    )

    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_ylabel("Hour of day (UK)")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_xlabel("Trade side")

    ax.set_title(f"{metric_name} by Hour & Side — {scenario_name}")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(metric_name)

    fig.tight_layout()

    safe_metric = metric_name.lower().replace(" ", "_")
    out_path = out_dir / f"heatmap_hour_side_{safe_metric}_{scenario_name}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved {metric_name} heatmap to: {out_path}")


def plot_time_of_day_heatmap(
    trades: pd.DataFrame,
    scenario_name: str,
    out_dir: Path,
) -> None:
    """
    Build a small "pack" of time-of-day heatmaps for this scenario.
    """
    if trades.empty:
        print("[WARN] No trades for time-of-day heatmaps.")
        return

    # Use a shortened, hash-tagged subfolder to avoid Windows path issues
    scenario_dir = make_safe_scenario_dir(out_dir, scenario_name)

    _plot_hour_side_metric_heatmap(
        trades=trades,
        scenario_name=scenario_name,
        out_dir=scenario_dir,
        value_col="pnl_R",
        metric_name="Avg R",
        aggfunc="mean",
        center_at_zero=True,
    )

    _plot_hour_side_metric_heatmap(
        trades=trades,
        scenario_name=scenario_name,
        out_dir=scenario_dir,
        value_col="pnl_R",
        metric_name="Median R",
        aggfunc="median",
        center_at_zero=True,
    )

    trades_win_flag = trades.copy()
    trades_win_flag["is_win"] = trades_win_flag["pnl_R"] > 0

    _plot_hour_side_metric_heatmap(
        trades=trades_win_flag,
        scenario_name=scenario_name,
        out_dir=scenario_dir,
        value_col="is_win",
        metric_name="Win rate",
        aggfunc="mean",
        center_at_zero=False,
        vmin=0.0,
        vmax=1.0,
    )

    _plot_hour_side_metric_heatmap(
        trades=trades,
        scenario_name=scenario_name,
        out_dir=scenario_dir,
        value_col="pnl_R",
        metric_name="Trade count",
        aggfunc="count",
        center_at_zero=False,
    )

    _plot_hour_side_metric_heatmap(
        trades=trades,
        scenario_name=scenario_name,
        out_dir=scenario_dir,
        value_col="drawdown",
        metric_name="Avg drawdown",
        aggfunc="mean",
        center_at_zero=True,
    )

    _plot_hour_side_metric_heatmap(
        trades=trades,
        scenario_name=scenario_name,
        out_dir=scenario_dir,
        value_col="price_move",
        metric_name="Avg price move",
        aggfunc="mean",
        center_at_zero=True,
    )

    _plot_hour_side_metric_heatmap(
        trades=trades,
        scenario_name=scenario_name,
        out_dir=scenario_dir,
        value_col="pnl_cash",
        metric_name="Avg PnL (cash)",
        aggfunc="mean",
        center_at_zero=True,
    )


def plot_distributions_for_single(
    trades: pd.DataFrame,
    scenario_name: str,
    out_dir: Path,
) -> None:
    """
    Build a small pack of distribution plots for this scenario.

    We KEEP a subfolder per scenario_name (so you can easily refer back),
    but we keep the *filenames* short to avoid Windows path length issues.
    """
    if trades.empty:
        print(f"[WARN] No trades for distributions: {scenario_name}")
        return

    # Short, hashed subfolder for this scenario
    scenario_dir = make_safe_scenario_dir(out_dir, scenario_name)

    DIST_METRICS = [
        ("pnl_R", "R multiple"),
        ("pnl_cash", "PnL (cash)"),
        ("hold_minutes", "Hold minutes"),
        ("price_move", "Price move"),
        ("drawdown", "Drawdown"),
    ]

    for col, label in DIST_METRICS:
        if col not in trades.columns:
            print(f"[INFO] Column '{col}' not in trades; skipping distribution.")
            continue

        vals = trades[col].dropna()
        if vals.empty:
            print(f"[INFO] Column '{col}' has no non-NaN values; skipping distribution.")
            continue

        try:
            vals = vals.astype(float)
        except Exception:
            print(f"[WARN] Column '{col}' could not be cast to float; skipping distribution.")
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(vals, bins=40, density=True)
        ax.set_title(f"Distribution of {label} — {scenario_name}")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        fig.tight_layout()

        # 🔹 Short filename: metric only, scenario is in the folder name
        filename = f"dist_{col}.png"
        out_path = scenario_dir / filename

        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        print(f"[INFO] Saved distribution for '{col}' to: {out_path}")


def ensure_atr_and_chandelier_columns(
    candles: pd.DataFrame,
    cfg: BacktestConfig,
) -> pd.DataFrame:
    """
    Make sure the candles DataFrame has the ATR / chandelier columns that
    backtest_time_exit() expects, based on cfg.stop_mode and parameters.
    """

    required_cols = {"high", "low", "close"}
    if not required_cols.issubset(candles.columns):
        missing = required_cols - set(candles.columns)
        raise ValueError(
            f"Candles are missing required OHLC columns for ATR/chandelier calc: {missing}"
        )

    # ATR (used by atr_static, atr_trailing, chandelier)
    if cfg.stop_mode in ("atr_static", "atr_trailing", "chandelier"):
        if cfg.atr_period is None:
            raise ValueError("cfg.atr_period is None but ATR-based stop_mode was requested.")

        atr_period = int(cfg.atr_period)
        atr_col = f"ATR_{atr_period}"

        if atr_col not in candles.columns:
            high = candles["high"]
            low = candles["low"]
            close = candles["close"]

            prev_close = close.shift(1)

            tr1 = high - low
            tr2 = (high - prev_close).abs()
            tr3 = (low - prev_close).abs()

            true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()
            candles[atr_col] = atr

    # Chandelier high/low (only needed for chandelier stop_mode)
    if cfg.stop_mode == "chandelier":
        if cfg.chandelier_lookback is None:
            raise ValueError(
                "cfg.chandelier_lookback is None but chandelier stop_mode was requested."
            )

        lb = int(cfg.chandelier_lookback)
        ch_high_col = f"CH_high_{lb}"
        ch_low_col = f"CH_low_{lb}"

        if ch_high_col not in candles.columns:
            candles[ch_high_col] = candles["high"].rolling(
                window=lb, min_periods=lb
            ).max()

        if ch_low_col not in candles.columns:
            candles[ch_low_col] = candles["low"].rolling(
                window=lb, min_periods=lb
            ).min()

    return candles


# =========================
# MAIN
# =========================

def main():
    ensure_directories()

    # ---- Handle special alias stop modes (e.g. atr_trailing_only, chandelier_trailing_only) ----
    engine_stop_mode = STOP_MODE
    eff_tp_R_multiple = tp_R_multiple
    eff_use_tp_exit = use_tp_exit
    eff_use_time_exit = use_time_exit

    if STOP_MODE == "atr_trailing_only":
        # Internally it's pure ATR trailing:
        engine_stop_mode = "atr_trailing"
        # And we force NO TP and NO TIME EXIT, regardless of user toggles
        eff_tp_R_multiple = None
        eff_use_tp_exit = False
        eff_use_time_exit = False

    elif STOP_MODE == "chandelier_trailing_only":
        # Internally it's pure Chandelier trailing:
        engine_stop_mode = "chandelier"
        # And we force NO TP and NO TIME EXIT, regardless of user toggles
        eff_tp_R_multiple = None
        eff_use_tp_exit = False
        eff_use_time_exit = False

    mode_tag = direction_mode.lower()
    exit_tag = f"tp{int(eff_use_tp_exit)}_time{int(eff_use_time_exit)}"
    spread_tag = "spread_on" if APPLY_SPREAD else "spread_off"
    run_tag = RUN_TAG

    # Build stop_tag the SAME WAY as the grid script (user-facing STOP_MODE)
    stop_tag = STOP_MODE
    if ATR_PERIOD is not None and ATR_INIT_MULT is not None:
        stop_tag += f"_ATR{int(ATR_PERIOD)}_I{float(ATR_INIT_MULT)}"
    if ATR_TRAIL_MULT is not None:
        stop_tag += f"_T{float(ATR_TRAIL_MULT)}"
    # include CHxx for both chandelier & chandelier_trailing_only
    if CHANDELIER_LOOKBACK is not None and STOP_MODE in ("chandelier", "chandelier_trailing_only"):
        stop_tag += f"_CH{int(CHANDELIER_LOOKBACK)}"

    # Scenario name identical pattern to run_grid_scenarios_stops (plus alias)
    scenario_name = (
        f"T{T_seconds}_K{K_unique}_H{hold_minutes}_"
        f"SL{sl_distance}_TP{eff_tp_R_multiple}_"
        f"{entry_mode}_{direction_mode}_{stop_tag}_"
        f"{spread_tag}_{exit_tag}"
    )

    print(f"[INFO] Running single scenario: {scenario_name}")

    # --------- DIRECTORY STRUCTURE (aligned with stops grid) ---------
    if USE_STOPS_NAMESPACE:
        scenario_dir = SCENARIO_REPORTS_DIR / "stops" / run_tag / mode_tag / spread_tag / exit_tag / "single"
        summary_dir = SUMMARY_REPORTS_DIR / "stops" / run_tag / mode_tag / spread_tag / exit_tag / "single"
        equity_dir = EQUITY_FIG_DIR / "stops" / run_tag / mode_tag / spread_tag / exit_tag / "single"
        heatmap_dir = EQUITY_FIG_DIR.parent / "heatmaps_stops" / run_tag / mode_tag / spread_tag / exit_tag / "single"
        distrib_dir = EQUITY_FIG_DIR.parent / "distributions_stops" / run_tag / mode_tag / spread_tag / exit_tag / "single"
    else:
        scenario_dir = SCENARIO_REPORTS_DIR / mode_tag / spread_tag / exit_tag / "single"
        summary_dir = SUMMARY_REPORTS_DIR / mode_tag / spread_tag / exit_tag / "single"
        equity_dir = EQUITY_FIG_DIR / mode_tag / spread_tag / exit_tag / "single"
        heatmap_dir = EQUITY_FIG_DIR.parent / "heatmaps" / mode_tag / spread_tag / exit_tag / "single"
        distrib_dir = EQUITY_FIG_DIR.parent / "distributions" / mode_tag / spread_tag / exit_tag / "single"

    scenario_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    equity_dir.mkdir(parents=True, exist_ok=True)
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    distrib_dir.mkdir(parents=True, exist_ok=True)

    # --------- ENTRY PRICE SOURCE (QC) ---------
    if entry_mode == "oanda_open":
        entry_price_source = "open"
    elif entry_mode == "oanda_close":
        entry_price_source = "close"
    else:  # "prop"
        entry_price_source = "open"

    # 1) Load data
    print("[INFO] Loading trades & candles...")
    trades = load_trades()
    candles = load_candles()
    candles = prepare_candles_for_mapping(candles)
    print(f"[INFO] Trades: {len(trades)}, Candles: {len(candles)}")

    # 2) Cluster signals
    print(f"[INFO] Building signals (T={T_seconds}s, K={K_unique})...")
    signals = find_cluster_signals(trades, T_seconds=T_seconds, K_unique=K_unique)
    print(f"[INFO] Signals found: {len(signals)}")
    if signals.empty:
        print("[WARN] No signals found for this configuration. Exiting.")
        return

    # 3) Map to candles
    print(f"[INFO] Mapping signals to candles (entry_price_source={entry_price_source})...")
    signals_with_entries, qc_summary = map_signals_to_candles(
        signals,
        candles,
        entry_price_source=entry_price_source,
    )
    print(f"[INFO] Mapped signals: {len(signals_with_entries)}")

    if qc_summary is not None and not qc_summary.empty:
        print("\n=== QC SUMMARY ===")
        print(qc_summary.to_string(index=False))

    if signals_with_entries.empty:
        print("[WARN] No mapped signals after QC. Exiting.")
        return

    # 4) Backtest with full exit logic
    cfg = BacktestConfig(
        hold_minutes=hold_minutes,
        sl_distance=sl_distance,
        entry_mode=entry_mode,
        direction_mode=direction_mode,
        tp_R_multiple=eff_tp_R_multiple,
        use_tp_exit=eff_use_tp_exit,
        use_time_exit=eff_use_time_exit,
        apply_spread=APPLY_SPREAD,
        spread_dollars=SPREAD_DOLLARS,
        stop_mode=engine_stop_mode,
        atr_period=ATR_PERIOD,
        atr_init_mult=ATR_INIT_MULT,
        atr_trail_mult=ATR_TRAIL_MULT,
        chandelier_lookback=CHANDELIER_LOOKBACK,
    )

    print(
        f"[INFO] Backtesting with: "
        f"hold={hold_minutes}m, SL={sl_distance}, TP_R={eff_tp_R_multiple}, "
        f"entry_mode={entry_mode}, direction_mode={direction_mode}, "
        f"use_tp_exit={eff_use_tp_exit}, use_time_exit={eff_use_time_exit}, "
        f"spread={APPLY_SPREAD} ({SPREAD_DOLLARS}), "
        f"stop_mode={engine_stop_mode} (alias={STOP_MODE}), ATR_P={ATR_PERIOD}, "
        f"ATR_I={ATR_INIT_MULT}, ATR_T={ATR_TRAIL_MULT}, "
        f"CH_LB={CHANDELIER_LOOKBACK}"
    )

    candles = ensure_atr_and_chandelier_columns(candles, cfg)

    trades_bt, summary = backtest_time_exit(signals_with_entries, candles, cfg)

    print(f"[INFO] Backtest produced {len(trades_bt)} trades.")

    # Extra summary fields (risk + extremes + classical MDD%)
    max_risk_per_trade = np.nan
    min_risk_per_trade = np.nan
    largest_profit_cash = np.nan
    largest_loss_cash = np.nan
    max_drawdown_pct = np.nan  # classical portfolio-style MDD%

    if not trades_bt.empty:
        if "risk_per_trade" in trades_bt.columns:
            max_risk_per_trade = float(trades_bt["risk_per_trade"].max())
            min_risk_per_trade = float(trades_bt["risk_per_trade"].min())

        if "pnl_cash" in trades_bt.columns:
            largest_profit_cash = float(trades_bt["pnl_cash"].max())
            largest_loss_cash = float(trades_bt["pnl_cash"].min())

        if "equity" in trades_bt.columns:
            max_drawdown_pct = compute_max_drawdown_pct(trades_bt["equity"])

    summary.update(
        {
            "max_risk_per_trade": max_risk_per_trade,
            "min_risk_per_trade": min_risk_per_trade,
            "largest_profit_cash": largest_profit_cash,
            "largest_loss_cash": largest_loss_cash,
            "max_drawdown_pct": max_drawdown_pct,
        }
    )

    # ---- Risk-scaled returns (0.5% and 1.0% per trade) ----
    if not trades_bt.empty and "pnl_R" in trades_bt.columns:
        scaled_returns = simulate_percent_returns_for_risk_levels(
            trades_bt["pnl_R"],
            RISK_FRACTIONS_FOR_SCALING,
        )
        summary.update(scaled_returns)

    # ---- dd_per_return & risk_score ----
    max_dd_R = summary.get("max_drawdown_R")
    max_dd_pct = summary.get("max_drawdown_pct")
    pct_ret = summary.get("percent_return")

    dd_per_return = np.nan
    dd_per_return_pct = np.nan
    risk_score = np.nan

    if (
        max_dd_R is not None
        and pct_ret is not None
        and pd.notna(max_dd_R)
        and pd.notna(pct_ret)
        and pct_ret != 0
    ):
        dd_per_return = abs(float(max_dd_R)) / float(pct_ret)

    if (
        max_dd_pct is not None
        and pct_ret is not None
        and pd.notna(max_dd_pct)
        and pd.notna(pct_ret)
        and pct_ret != 0
    ):
        dd_per_return_pct = abs(float(max_dd_pct)) / float(pct_ret)
        risk_score = float(pct_ret) / abs(float(max_dd_pct))

    summary.update(
        {
            "dd_per_return": dd_per_return,          # R per 1% return
            "dd_per_return_pct": dd_per_return_pct,  # % DD per 1% return
            "risk_score": risk_score,                # % return per 1% max DD
        }
    )

    # 5) Save detailed trades CSV
    if SAVE_TRADES_CSV:
        scenario_csv = scenario_dir / f"trades_{scenario_name}.csv"
        trades_bt.to_csv(scenario_csv, index=False)
        print(f"[INFO] Saved trades to: {scenario_csv}")

    # 6) Save summary metrics CSV (WIDE format, one row per scenario)
    combined_summary = {
        "scenario_name": scenario_name,
        "T_seconds": T_seconds,
        "K_unique": K_unique,
        "hold_minutes": hold_minutes,
        "sl_distance": sl_distance,
        "tp_R_multiple": eff_tp_R_multiple,
        "entry_mode": entry_mode,
        "direction_mode": direction_mode,
        "use_tp_exit": eff_use_tp_exit,
        "use_time_exit": eff_use_time_exit,
        "apply_spread": APPLY_SPREAD,
        "spread_dollars": SPREAD_DOLLARS,
        "stop_mode_alias": STOP_MODE,         # what you chose
        "stop_mode_engine": engine_stop_mode, # what backtest sees
        "atr_period": ATR_PERIOD,
        "atr_init_mult": ATR_INIT_MULT,
        "atr_trail_mult": ATR_TRAIL_MULT,
        "chandelier_lookback": CHANDELIER_LOOKBACK,
    }
    combined_summary.update(summary)

    summary_row_df = pd.DataFrame([combined_summary])

    summary_file = summary_dir / "single_scenarios_summary.csv"
    if summary_file.exists():
        existing = pd.read_csv(summary_file)
        combined_df = pd.concat([existing, summary_row_df], ignore_index=True)
    else:
        combined_df = summary_row_df

    # Reorder so these key fields sit next to each other:
    # max_drawdown_cash, max_drawdown_R, max_drawdown_pct, final_equity, percent_return
    cols = list(combined_df.columns)
    block = [
        c
        for c in [
            "max_drawdown_cash",
            "max_drawdown_R",
            "max_drawdown_pct",
            "final_equity",
            "percent_return",
        ]
        if c in cols
    ]
    others = [c for c in cols if c not in block]
    combined_df = combined_df[others + block]

    combined_df.to_csv(summary_file, index=False)
    print(f"[INFO] Updated summary file: {summary_file}")

    # 7) Plots
    if PLOT_EQUITY:
        plot_equity_and_drawdown(trades_bt, scenario_name, equity_dir)

    if PLOT_HEATMAP:
        plot_time_of_day_heatmap(trades_bt, scenario_name, heatmap_dir)

    if PLOT_DISTRIBUTIONS:
        plot_distributions_for_single(trades_bt, scenario_name, distrib_dir)

    print("[INFO] Single scenario run complete.")


if __name__ == "__main__":
    main()
