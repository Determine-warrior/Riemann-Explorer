import os
import json
import time
from datetime import datetime
from config.settings import EXPERIMENTS_DIR

class ExperimentTracker:
    """
    Manages experiment lifecycle: creates unique experiment IDs,
    output directories, and saves metadata (params, results, timing).
    """
    def __init__(self, name, params=None):
        """
        Args:
            name: Human-readable experiment name (e.g. 'spacing_scan')
            params: dict of parameters used for this experiment
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Generate sequential experiment number
        self.experiment_id = f"EXP_{timestamp}_{name}"
        self.name = name
        self.params = params or {}
        self.results = {}
        self.start_time = None
        self.end_time = None

        # Create experiment output directory
        self.output_dir = os.path.join(EXPERIMENTS_DIR, self.experiment_id)
        os.makedirs(self.output_dir, exist_ok=True)

    def start(self):
        """Mark the start of an experiment."""
        self.start_time = time.perf_counter()
        self._save_metadata()
        return self

    def record_result(self, key, value):
        """Store a named result."""
        self.results[key] = value

    def finish(self):
        """Mark the end of an experiment and persist all metadata."""
        self.end_time = time.perf_counter()
        self._save_metadata()

    def get_elapsed(self):
        """Return elapsed time in seconds."""
        if self.start_time is None:
            return 0
        end = self.end_time if self.end_time else time.perf_counter()
        return end - self.start_time

    def _save_metadata(self):
        """Persist experiment metadata to a JSON file."""
        meta = {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "params": self.params,
            "results": _make_serializable(self.results),
            "elapsed_seconds": self.get_elapsed(),
            "output_dir": self.output_dir,
            "timestamp": datetime.now().isoformat(),
        }
        path = os.path.join(self.output_dir, "metadata.json")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)


def _make_serializable(obj):
    """Recursively convert numpy/mpmath types to JSON-safe Python types."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, complex):
        return {"real": obj.real, "imag": obj.imag}
    else:
        return obj
