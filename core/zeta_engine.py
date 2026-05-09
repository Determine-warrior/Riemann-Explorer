import mpmath
import numpy as np

class ZetaEngine:
    """
    Module 1 - Zeta Engine
    Computes the Riemann Zeta function for complex values s = sigma + i*t
    using high-precision numerical evaluation.
    """
    def __init__(self, dps=50):
        """
        Initialize the Zeta Engine with a specified precision.
        dps: decimal places of precision (default 50)
        """
        mpmath.mp.dps = dps

    def evaluate_zeta(self, s):
        """
        Evaluate the Riemann Zeta function at a complex number s.
        s: standard python complex number or string/floats
        Returns: complex evaluation of zeta(s)
        """
        # Ensure s is evaluated with mpmath precision
        if isinstance(s, complex):
            s_mpc = mpmath.mpc(s.real, s.imag)
        else:
            s_mpc = s
            
        result = mpmath.zeta(s_mpc)
        # Return as python complex for easier handling by other modules
        return complex(result)

    def evaluate_zeta_array(self, s_array):
        """
        Evaluate the zeta function over an array of complex numbers.
        """
        return np.array([self.evaluate_zeta(s) for s in s_array])

if __name__ == "__main__":
    engine = ZetaEngine(dps=50)
    
    # Test on the first known non-trivial zero on the critical line
    # The first zero is approx at 1/2 + i * 14.134725141734693
    s_test = complex(0.5, 14.134725141734693)
    val = engine.evaluate_zeta(s_test)
    
    print(f"Evaluating Zeta at first non-trivial zero approx: {s_test}")
    print(f"Result: {val}")
    print(f"Magnitude (Distance from 0): {abs(val)}")
