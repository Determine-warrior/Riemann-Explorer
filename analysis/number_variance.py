import numpy as np
import matplotlib.pyplot as plt
import os

class NumberVarianceAnalyzer:
    """
    Module 4.1.3 - Number Variance Sigma^2(L).
    Measures the variance in the number of zeros contained in 
    intervals of length L.
    """
    
    def __init__(self, unfolded_zeros):
        self.u = np.sort(unfolded_zeros)

    def compute_variance(self, L, num_samples=1000):
        z_min, z_max = np.min(self.u), np.max(self.u)
        counts = []
        for _ in range(num_samples):
            start = np.random.uniform(z_min, z_max - L)
            count = np.sum((self.u >= start) & (self.u <= start + L))
            counts.append(count)
        return np.var(counts)

    def plot_variance(self, L_max=10, save_path=None):
        L_vals = np.linspace(0.5, L_max, 30)
        obs_var = [self.compute_variance(L) for L in L_vals]
        
        # GUE Variance: (2/pi^2) * (log(2*pi*L) + gamma + 1 - ...)
        # Simple asymptotic: (2/pi^2) * log(L) + constant
        theory_gue = (2/np.pi**2) * (np.log(2 * np.pi * L_vals) + 0.577 + 1)
        theory_poisson = L_vals
        
        plt.figure(figsize=(10, 6))
        plt.plot(L_vals, obs_var, 'ks', label='Observed')
        plt.plot(L_vals, theory_gue, 'r-', label='GUE Prediction')
        plt.plot(L_vals, theory_poisson, 'b--', label='Poisson (Random)')
        
        plt.title("Spectral Rigidity: Number Variance $\Sigma^2(L)$")
        plt.xlabel("L")
        plt.ylabel("Variance")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        plt.close()
        return obs_var
