import mpmath
import numpy as np
from core.zeta_engine import ZetaEngine

class RiemannSiegelZ:
    """
    Module 7 — Riemann-Siegel Z-Function
    
    The Z-function is a REAL-valued function whose zeros on the real line
    correspond exactly to the zeros of zeta(s) on the critical line.
    
    Definition:
        Z(t) = e^{i*theta(t)} * zeta(1/2 + i*t)
    
    where theta(t) is the Riemann-Siegel theta function:
        theta(t) = arg(Gamma(1/4 + i*t/2)) - (t/2)*log(pi)
    
    Key property:
        Z(t) is REAL for real t.
        Zeros of Z(t) = nontrivial zeros of zeta on the critical line.
        Sign changes of Z(t) indicate zeros.
    
    Why this matters:
        - Real-valued → easier to detect sign changes than complex magnitude dips
        - Numerically cleaner for zero localization
        - Standard tool in computational analytic number theory
    """
    def __init__(self, engine=None):
        self.engine = engine if engine else ZetaEngine()

    def siegeltheta(self, t):
        """
        Compute the Riemann-Siegel theta function:
        theta(t) = Im(log(Gamma(1/4 + it/2))) - (t/2)*log(pi)
        
        Uses mpmath for precision.
        """
        t_mp = mpmath.mpf(t)
        val = mpmath.siegeltheta(t_mp)
        return float(val)

    def Z(self, t):
        """
        Compute Z(t) using mpmath's built-in siegelz.
        Returns a real value.
        """
        t_mp = mpmath.mpf(t)
        val = mpmath.siegelz(t_mp)
        return float(val)

    def evaluate_array(self, t_array):
        """Evaluate Z(t) over an array of t values."""
        return np.array([self.Z(t) for t in t_array])

    def find_sign_changes(self, t_values, z_values):
        """
        Detects sign changes in Z(t), which indicate zeros.
        Returns list of (t_left, t_right) bracketing intervals.
        """
        sign_changes = []
        for i in range(len(z_values) - 1):
            if z_values[i] * z_values[i+1] < 0:
                sign_changes.append((t_values[i], t_values[i+1]))
        return sign_changes

    def refine_sign_change(self, t_left, t_right, tol=1e-14):
        """
        Bisection refinement on a sign-change bracket to find the zero precisely.
        This is numerically very robust because Z(t) is real.
        """
        # Use mpmath bisection for maximum precision
        def f(t):
            return mpmath.siegelz(t)
        
        try:
            root = mpmath.findroot(f, (mpmath.mpf(t_left), mpmath.mpf(t_right)), 
                                   solver='illinois')
            return float(root)
        except Exception:
            # Fallback: manual bisection
            a, b = mpmath.mpf(t_left), mpmath.mpf(t_right)
            for _ in range(200):  # enough iterations for ~1e-60 precision
                mid = (a + b) / 2
                if f(a) * f(mid) < 0:
                    b = mid
                else:
                    a = mid
                if abs(b - a) < tol:
                    break
            return float((a + b) / 2)

    def scan_and_find_zeros(self, t_start, t_end, num_points):
        """
        Full pipeline: scan Z(t), detect sign changes, refine each to high precision.
        Returns a list of refined zero locations.
        """
        t_values = np.linspace(t_start, t_end, num_points)
        z_values = self.evaluate_array(t_values)
        
        brackets = self.find_sign_changes(t_values, z_values)
        
        refined_zeros = []
        for t_left, t_right in brackets:
            t_zero = self.refine_sign_change(t_left, t_right)
            refined_zeros.append(t_zero)
        
        return t_values, z_values, refined_zeros
