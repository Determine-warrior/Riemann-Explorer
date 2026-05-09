import numpy as np
import matplotlib.pyplot as plt
import os

class Delta3Analyzer:
    """
    v4.2 - Stable Dyson-Mehta Delta3.
    Uses direct integration of the staircase function for numerical stability.
    """
    
    def __init__(self, unfolded_zeros, logger=None):
        self.u = np.sort(unfolded_zeros)
        self.logger = logger

    def stable_delta3_single(self, L, start):
        """
        Calculates Delta3 for a SINGLE interval [start, start + L].
        Uses exact integral of (N(t) - (at+b))^2.
        """
        end = start + L
        subset = self.u[(self.u >= start) & (self.u <= end)]
        n = len(subset)
        
        if n < 2: return None
        
        # Center the coordinates for numerical stability
        x = subset - start
        
        # We need to find a, b that minimize Integral_0^L (N(x) - (ax+b))^2 dx
        # This is a standard least squares problem.
        # N(x) is a staircase: N(x) = i for x in [x_i, x_{i+1}]
        
        # Define the jump points including boundaries
        pts = np.concatenate(([0], x, [L]))
        
        # Matrix elements for the normal equations:
        # M * [a, b]^T = Y
        # M = [ [Int x^2, Int x], [Int x, Int 1] ] = [ [L^3/3, L^2/2], [L^2/2, L] ]
        # Y = [ [Int x*N(x)], [Int N(x)] ]
        
        int_n = 0
        int_xn = 0
        for i in range(len(pts) - 1):
            val_n = i # value of N(x) on this segment
            # Integral from pts[i] to pts[i+1]
            int_n += val_n * (pts[i+1] - pts[i])
            int_xn += val_n * 0.5 * (pts[i+1]**2 - pts[i]**2)
            
        M = np.array([[L**3/3, L**2/2], [L**2/2, L]])
        Y = np.array([int_xn, int_n])
        
        try:
            a, b = np.linalg.solve(M, Y)
        except np.linalg.LinAlgError:
            return None
            
        # Calculate the residual integral: 
        # Int (N^2) - 2*a*Int(xN) - 2*b*Int(N) + a^2*Int(x^2) + 2*ab*Int(x) + b^2*Int(1)
        int_n2 = 0
        for i in range(len(pts)-1):
            int_n2 += (i**2) * (pts[i+1] - pts[i])
            
        res = int_n2 - 2*a*int_xn - 2*b*int_n + (a**2)*L**3/3 + a*b*L**2 + (b**2)*L
        return res / L

    def compute_stable_delta3(self, L, num_samples=100):
        z_min, z_max = np.min(self.u), np.max(self.u)
        vals = []
        for _ in range(num_samples):
            start = np.random.uniform(z_min, z_max - L)
            d3 = self.stable_delta3_single(L, start)
            if d3 is not None and d3 > 0:
                vals.append(d3)
        
        if not vals: return 0, 0
        return np.mean(vals), np.std(vals)

    def plot_stable_rigidity(self, L_max=15, save_path=None):
        L_vals = np.linspace(1, L_max, 20)
        results = [self.compute_stable_delta3(L) for L in L_vals]
        means = np.array([r[0] for r in results])
        stds = np.array([r[1] for r in results])
        
        theory_gue = (1/np.pi**2) * (np.log(L_vals + 1e-9) - 0.0687)
        theory_poisson = L_vals / 15.0
        
        plt.figure(figsize=(10, 6))
        plt.errorbar(L_vals, means, yerr=stds/np.sqrt(100), fmt='ko', capsize=3, label='Observed (v4.2 Stable)')
        plt.plot(L_vals, theory_gue, 'r-', label='GUE Prediction')
        plt.plot(L_vals, theory_poisson, 'b--', label='Poisson (Random)')
        
        plt.title("v4.2 Spectral Rigidity: Dyson-Mehta $\Delta_3(L)$")
        plt.xlabel("L")
        plt.ylabel("$\Delta_3(L)$")
        plt.ylim(0, max(means)*1.5)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        plt.close()
        
        return {
            "L_vals": L_vals.tolist(),
            "Delta3": means.tolist(),
            "Uncertainty": stds.tolist()
        }
