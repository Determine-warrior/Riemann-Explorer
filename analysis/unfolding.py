import numpy as np
from scipy.stats import gaussian_kde

class Unfolder:
    """
    v4.2 - Advanced Unfolding Module.
    Provides multiple strategies for normalizing zero density.
    """
    
    @staticmethod
    def rvm_unfold(zeros):
        """Riemann-von Mangoldt (RVM) Global Unfolding."""
        z = np.sort(np.array(zeros))
        z = z[z > 10.0]
        # Unfolded values
        return (z / (2 * np.pi)) * (np.log(z / (2 * np.pi)) - 1) + 7/8

    @staticmethod
    def poly_unfold(zeros, degree=5):
        """Unfolding using a polynomial fit to the counting function."""
        z = np.sort(np.array(zeros))
        ranks = np.arange(1, len(z) + 1)
        coeffs = np.polyfit(z, ranks, degree)
        return np.polyval(coeffs, z)

    @staticmethod
    def kde_unfold(zeros, bandwidth=None):
        """Unfolding using Kernel Density Estimation."""
        z = np.sort(np.array(zeros))
        kde = gaussian_kde(z, bw_method=bandwidth)
        # N(T) is the integral of the density
        # We compute the cumulative integral
        counts = [kde.integrate_box_1d(0, t) * len(z) for t in z]
        return np.array(counts)

    @staticmethod
    def validate_unfolding(zeros, unfolded, save_path=None):
        """Check for uniformity and local spacing stability."""
        import matplotlib.pyplot as plt
        spacings = np.diff(unfolded)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(unfolded, '.', markersize=2)
        ax1.set_title("Unfolded Zero Index")
        ax1.set_xlabel("Normalized Value")
        ax1.set_ylabel("Index")
        
        ax2.hist(spacings, bins=30, density=True, alpha=0.6)
        ax2.axvline(1.0, color='r', linestyle='--', label='Target Mean=1.0')
        ax2.set_title("Normalized Spacing Distribution")
        ax2.set_xlabel("Spacing (s)")
        ax2.legend()
        
        if save_path:
            plt.savefig(save_path)
        plt.close()
        
        return {
            "mean_spacing": float(np.mean(spacings)),
            "std_spacing": float(np.std(spacings))
        }
