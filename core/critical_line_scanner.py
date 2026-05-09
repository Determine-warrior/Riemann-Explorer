import numpy as np
import mpmath
from core.riemann_siegel import RiemannSiegelZ

class CriticalLineScanner:
    """
    Phase 3 - High-throughput sign-change scanner.
    Uses the real-valued Riemann-Siegel Z-function to locate sign changes on the critical line.
    """
    def __init__(self, start, end, points_per_batch, dps=30, logger=None):
        self.start = start
        self.end = end
        self.points_per_batch = points_per_batch
        self.dps = dps
        self.logger = logger
        self.rs = RiemannSiegelZ()

    def scan(self):
        """
        Scans the interval [start, end] for sign changes in Z(t).
        Returns a list of (t_left, t_right) intervals.
        """
        with mpmath.workdps(self.dps):
            t_values = np.linspace(self.start, self.end, self.points_per_batch)
            z_values = self.rs.evaluate_array(t_values)
            
            brackets = self.rs.find_sign_changes(t_values, z_values)
            
            if self.logger:
                self.logger.info(f"Scanner: [{self.start}, {self.end}] - Found {len(brackets)} brackets.")
                
            return brackets
