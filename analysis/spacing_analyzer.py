import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import kstest

class SpacingAnalyzer:
    """
    Phase 3 - Statistical Analyzer.
    Computes normalized spacings and compares against GUE theory.
    """
    def __init__(self, zeros):
        """
        Args:
            zeros: list or array of high-precision imaginary parts (t)
        """
        self.zeros = np.sort(np.array(zeros))
        
    def compute_spacings(self):
        """
        Normalized spacing formula: s_n = (gamma_{n+1} - gamma_n) * density(gamma_n)
        where density(t) = log(t / 2*pi) / 2*pi
        """
        # Exclude small t (near 0) where density formula is unstable
        valid_zeros = self.zeros[self.zeros > 2 * np.pi + 1]
        raw_spacings = np.diff(valid_zeros)
        
        self.normalized_spacings = []
        for i in range(len(valid_zeros) - 1):
            gamma = valid_zeros[i]
            delta = raw_spacings[i]
            density = np.log(gamma / (2 * np.pi)) / (2 * np.pi)
            self.normalized_spacings.append(delta * density)
            
        self.normalized_spacings = np.array(self.normalized_spacings)
        return self.normalized_spacings
        
    def plot_spacing_histogram(self, save_path=None):
        """
        Plots normalized spacings vs GUE and returns KS-test results.
        """
        if not hasattr(self, 'normalized_spacings'):
            self.compute_spacings()
            
        if len(self.normalized_spacings) == 0:
            return None

        plt.figure(figsize=(10, 6))
        plt.hist(self.normalized_spacings, bins=30, density=True, 
                 alpha=0.6, color='skyblue', edgecolor='black', label='Observed')
        
        # GUE PDF: p(s) = (32 / pi^2) * s^2 * exp(-4s^2 / pi)
        s_vals = np.linspace(0, 3.5, 200)
        gue_pdf = (32 / np.pi**2) * (s_vals**2) * np.exp(-(4 / np.pi) * s_vals**2)
        plt.plot(s_vals, gue_pdf, 'r-', lw=2, label='GUE Prediction')
        
        plt.title(f'Normalized Spacing vs GUE (N={len(self.zeros)})')
        plt.xlabel('Normalized Spacing (s)')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        plt.close()

        # KS Test against GUE CDF
        # GUE CDF (approximate): 1 - exp(-4s^2 / pi) * (1 + 4s^2 / pi)
        def gue_cdf(s):
            return 1 - np.exp(-(4 / np.pi) * s**2) * (1 + (4 / np.pi) * s**2)
            
        ks_res = kstest(self.normalized_spacings, gue_cdf)
        return ks_res
