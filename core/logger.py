import logging
import os
import time
from config.settings import LOGS_DIR, LOG_LEVEL

def get_logger(name, experiment_id=None):
    """
    Returns a configured logger that writes to both console and a log file.
    If experiment_id is provided, a separate experiment-specific log is also created.
    """
    os.makedirs(LOGS_DIR, exist_ok=True)

    logger = logging.getLogger(name)
    
    # Avoid adding duplicate handlers if logger is already configured
    if logger.handlers:
        return logger

    level = getattr(logging, LOG_LEVEL, logging.INFO)
    logger.setLevel(level)
    
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Main log file (append)
    main_log = os.path.join(LOGS_DIR, "riemann_explorer.log")
    fh = logging.FileHandler(main_log, mode='a', encoding='utf-8')
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Experiment-specific log file (if experiment_id provided)
    if experiment_id:
        exp_log = os.path.join(LOGS_DIR, f"{experiment_id}.log")
        efh = logging.FileHandler(exp_log, mode='a', encoding='utf-8')
        efh.setLevel(logging.DEBUG)  # Always full detail for experiments
        efh.setFormatter(formatter)
        logger.addHandler(efh)

    return logger


class Timer:
    """
    Simple context manager for timing operations.
    Usage:
        with Timer("zeta evaluation", logger):
            ...
    """
    def __init__(self, label, logger=None):
        self.label = label
        self.logger = logger

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start
        msg = f"[TIMER] {self.label}: {self.elapsed:.4f}s"
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)
