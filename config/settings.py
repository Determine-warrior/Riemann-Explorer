import os
from datetime import datetime

# ------------------------------------------------------------------
# Core numerical configuration
# ------------------------------------------------------------------
# Precision (decimal places) for the low‑precision scan. 25‑30 digits is plenty
# to locate sign‑changes robustly while keeping the scan fast.
SCAN_DPS = 30

# Precision for the high‑precision refinement stage. 80‑100 digits gives
# machine‑precision accurate zeros.
REFINE_DPS = 80

# Global scan interval on the critical line (σ = 1/2).
# Adjust these values for larger experiments.
SCAN_START = 0.0
SCAN_END = 1000.0  # default; can be overridden at runtime

# Number of points per batch for the low‑precision scan.  The total points
# in a batch will be ``POINTS_PER_BATCH``; more points give finer detection.
POINTS_PER_BATCH = 5000

# ------------------------------------------------------------------
# Batching configuration – explicit width for deterministic batches.
# ------------------------------------------------------------------
# Width of each batch (in the t‑parameter).  Using a fixed width makes
# the batch boundaries transparent and reproducible.
BATCH_WIDTH = 50.0  # e.g. 0‑50, 50‑100, …

# Number of worker processes for parallel execution.
NUM_WORKERS = max(1, os.cpu_count() - 1)

# ------------------------------------------------------------------
# Paths – all relative to the repository root.  The ``config`` module is
# imported from anywhere in the code base, so these constants are only
# defined once.
# ------------------------------------------------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(ROOT_DIR, "datasets")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")
LOGS_DIR = os.path.join(ROOT_DIR, "logs")
LOG_LEVEL = "INFO"

# Output locations for Phase 3
ZERO_DATASET = os.path.join(DATASET_DIR, "zeros_phase3.csv")
BATCH_DIR = os.path.join(LOGS_DIR, "batches")
CHECKPOINT_DIR = os.path.join(LOGS_DIR, "checkpoints")

# ------------------------------------------------------------------
# Logging configuration
# ------------------------------------------------------------------
# Default log level for the central logger. Change to DEBUG for more
# verbose output during development.
# LOG_LEVEL defined above

# ------------------------------------------------------------------
# Miscellaneous helper
# ------------------------------------------------------------------
def format_float(val: float, precision: int = 12) -> str:
    """Return a consistently formatted string for floating‑point values.
    Used when writing CSVs or logs to avoid representation drift.
    """
    return f"{val:.{precision}f}"
