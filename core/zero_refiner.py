import mpmath
from core.riemann_siegel import RiemannSiegelZ

class ZeroRefiner:
    """
    Phase 3 - High-precision zero refiner.
    Refines sign-change brackets into high-precision zeros using Riemann-Siegel Z.
    """
    def __init__(self, dps=80, logger=None):
        self.dps = dps
        self.logger = logger
        self.rs = RiemannSiegelZ()

    def refine_interval(self, a, b):
        """
        Takes a bracket [a, b] where Z(t) changes sign and finds the zero
        to the precision specified by dps.
        """
        with mpmath.workdps(self.dps):
            # We use the robust refinement from the RS engine
            # We pass the target dps tolerance
            root = self.rs.refine_sign_change(a, b, tol=10**(-self.dps + 5))
            return root

    def refine_zeros(self, brackets):
        """
        Batch refinement of multiple brackets.
        """
        refined = []
        for a, b in brackets:
            try:
                root = self.refine_interval(a, b)
                refined.append(root)
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Refiner failed for bracket [{a}, {b}]: {e}")
        return refined
