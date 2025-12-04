"""
config.py
---------

Central configuration for the ClusterOrderflow-Backtest-BTC project.

- File paths for input/output.
- Global risk/equity settings.
- Default parameter grids for T (sec), K (cluster size), exit times, SL ranges, etc.

Notes:
- This version is wired to BTCUSD data:
    * btcusd_trades.csv
    * btcusd_oanda_m1.csv
"""

from pathlib import Path

# ====== BASE PATHS ======

# Root directory of the project (this file lives in src/, so parent.parent is project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data folders
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
INTERMEDIATE_DIR = DATA_DIR / "intermediate"
SIGNALS_DIR = INTERMEDIATE_DIR / "signals"
BACKTESTS_DIR = INTERMEDIATE_DIR / "backtests"

# Output folders
OUTPUT_DIR = PROJECT_ROOT / "output"
REPORTS_DIR = OUTPUT_DIR / "reports"
SUMMARY_REPORTS_DIR = REPORTS_DIR / "summaries"
SCENARIO_REPORTS_DIR = REPORTS_DIR / "scenarios"

FIGURES_DIR = OUTPUT_DIR / "figures"
EQUITY_FIG_DIR = FIGURES_DIR / "equity_curves"
HEATMAP_FIG_DIR = FIGURES_DIR / "heatmaps"
DIST_FIG_DIR = FIGURES_DIR / "distributions"

# ====== INPUT FILE NAMES (BTC VERSION) ======

# These MUST match the files you have in data/input/
TRADES_FILE = INPUT_DIR / "btcusd_trades.csv"
CANDLES_FILE = INPUT_DIR / "btcusd_oanda_m1.csv"

# ====== GLOBAL RISK SETTINGS ======

INITIAL_EQUITY = 10_000.0       # starting equity

# --- RISK MODE TOGGLE ---
# "static"         -> use ABS_RISK_PER_TRADE (e.g. always $200 risk)
# "percent_equity" -> risk a fixed percentage of CURRENT equity (e.g. 2% per trade)
RISK_MODE = "percent_equity"            # dynamic 2% risk based on current equity

# Static risk (used when RISK_MODE == "static")
ABS_RISK_PER_TRADE = 200.0      # $ risk per trade (legacy behaviour)

# Dynamic risk (used when RISK_MODE == "percent_equity")
RISK_PERCENT_PER_TRADE = 0.02   # 2% of current equity per trade


# ====== PARAMETER GRIDS (DEFAULTS) ======
# These are *defaults*; grid scripts like run_grid_scenarios_stops.py
# can override them as needed.

# SL ranges in price (BTCUSD dollars / points)
# BTC is much more volatile than XAU, so we start with wider defaults.
SL_DISTANCE_GRID = [50.0, 100.0, 150.0, 200.0, 300.0]

# Entry clustering parameters
T_SECONDS_GRID = [10, 15, 20, 30, 40, 50]      # time window in seconds
K_CLUSTER_GRID = [3, 4, 5]                     # required unique traders in the window

# Time-based exit grid (in minutes)
EXIT_HOLD_MINUTES_GRID = [5, 10, 15, 20, 25]

# Price-based TP grid (BTCUSD dollars) — we’ll mostly use tp_R_multiple,
# but keep this for compatibility / exploratory runs if needed.
TP_DISTANCE_GRID = [50.0, 100.0, 150.0, 200.0, 300.0]


# ====== ENSURE DIRECTORIES EXIST ======

def ensure_directories() -> None:
    """
    Create all required directories if they don't exist.
    Call this once at the start of any main script.
    """
    for path in [
        DATA_DIR,
        INPUT_DIR,
        INTERMEDIATE_DIR,
        SIGNALS_DIR,
        BACKTESTS_DIR,
        OUTPUT_DIR,
        REPORTS_DIR,
        SUMMARY_REPORTS_DIR,
        SCENARIO_REPORTS_DIR,
        FIGURES_DIR,
        EQUITY_FIG_DIR,
        HEATMAP_FIG_DIR,
        DIST_FIG_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
