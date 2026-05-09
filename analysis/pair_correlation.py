import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime
from scipy.stats import wasserstein_distance

class SpectralAnalyzer:
    """
    v4.0 - Advanced Spectral Analysis Engine.
    
    This module implements deeper statistical probes into the zero distribution:
    1. Montgomery's Pair Correlation (R2 correlation)
    2. Windowed Analysis (Asymptotic Convergence)
    3. Number Variance (Spectral Rigidity)
    4. Wasserstein Distance (Statistical Quality Metric)
    """
    
    def __init__(self, zeros_path):
        self.df = pd.read_csv(zeros_path)
        self.zeros = np.sort(self.df['t'].values)
        # Filter transient region
        self.zeros = self.zeros[self.zeros > 10.0]
        self.n_zeros = len(self.zeros)
        
    def unfold(self, t_values):
        """
        Integrated density N(T) = (T/2pi) * (log(T/2pi) - 1)
        Converts zeros to a sequence with mean spacing 1.
        """
        return (t_values / (2 * np.pi)) * (np.log(t_values / (2 * np.pi)) - 1)

    def get_pair_diffs(self, normalized_zeros, max_u=4.0):
        """Compute all pairwise differences within a window."""
        diffs = []
        for i in range(len(normalized_zeros)):
            for j in range(i + 1, len(normalized_zeros)):
                d = normalized_zeros[j] - normalized_zeros[i]
                if d <= max_u:
                    diffs.append(d)
                else:
                    break
        return np.array(diffs)

    def compute_number_variance(self, normalized_zeros, L_vals):
        """
        Sigma^2(L): Variance of the number of zeros in an interval of length L.
        For GUE: Sigma^2(L) ~ (1/pi^2) * (log(2*pi*L) + gamma + 1 - cosint(2*pi*L) ...)
        For Poisson (random): Sigma^2(L) = L
        """
        variances = []
        # Sample many random windows of length L
        num_samples = 500
        z_min, z_max = np.min(normalized_zeros), np.max(normalized_zeros)
        
        for L in L_vals:
            counts = []
            for _ in range(num_samples):
                start = np.random.uniform(z_min, z_max - L)
                count = np.sum((normalized_zeros >= start) & (normalized_zeros <= start + L))
                counts.append(count)
            variances.append(np.var(counts))
        return np.array(variances)

    def run_comprehensive_analysis(self, exp_dir):
        """Runs windowed correlation and rigidity analysis."""
        normalized_all = self.unfold(self.zeros)
        
        # Split into two windows for comparison
        mid_idx = self.n_zeros // 2
        win1_t = self.zeros[:mid_idx]
        win2_t = self.zeros[mid_idx:]
        
        norm1 = self.unfold(win1_t)
        norm2 = self.unfold(win2_t)
        
        # 1. Pair Correlation Data
        diffs1 = self.get_pair_diffs(norm1)
        diffs2 = self.get_pair_diffs(norm2)
        
        # 2. Number Variance Data
        L_vals = np.linspace(0.1, 3.0, 20)
        var_obs = self.compute_number_variance(normalized_all, L_vals)
        # GUE Rigidity (approx): (1/pi^2) * (log(2*pi*L) + 1.57)
        var_gue = (1/np.pi**2) * (np.log(2 * np.pi * L_vals + 0.01) + 1.57)
        var_poisson = L_vals
        
        # 3. Metrics
        # Theoretical density for Wasserstein distance comparison
        u_bins = np.linspace(0, 4, 100)
        theory_pdf = 1 - (np.sin(np.pi * u_bins + 1e-9) / (np.pi * u_bins + 1e-9))**2
        # Normalize theory_pdf to sum to 1 for a proper comparison if needed, 
        # but wasserstein_distance takes samples. 
        # We generate a sample from theory for the metric.
        theory_samples = np.random.choice(u_bins, size=2000, p=theory_pdf/np.sum(theory_pdf))
        w_dist = wasserstein_distance(self.get_pair_diffs(normalized_all), theory_samples)

        # --- Visualization ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Windowed Pair Correlation
        u_theory = np.linspace(0.01, 4, 200)
        r2_theory = 1 - (np.sin(np.pi * u_theory) / (np.pi * u_theory))**2
        
        ax1.hist(diffs1, bins=40, density=True, alpha=0.3, color='blue', label=f't < {self.zeros[mid_idx]:.0f}')
        ax1.hist(diffs2, bins=40, density=True, alpha=0.3, color='green', label=f't > {self.zeros[mid_idx]:.0f}')
        ax1.plot(u_theory, r2_theory, 'r-', lw=2, label='Montgomery Prediction')
        ax1.set_title("Windowed Pair Correlation (Asymptotic Check)")
        ax1.set_xlabel("u")
        ax1.set_ylabel("R2(u)")
        ax1.legend()
        ax1.grid(True, alpha=0.2)

        # Plot 2: Number Variance (Rigidity)
        ax2.plot(L_vals, var_obs, 'ko-', label='Observed')
        ax2.plot(L_vals, var_gue, 'r--', label='GUE (Rigid)')
        ax2.plot(L_vals, var_poisson, 'b:', label='Poisson (Random)')
        ax2.set_title("Spectral Rigidity: Number Variance $\Sigma^2(L)$")
        ax2.set_xlabel("L (Normalized length)")
        ax2.set_ylabel("Variance")
        ax2.legend()
        ax2.grid(True, alpha=0.2)
        
        plt.suptitle(f"Riemann Explorer v4.0 - Spectral Analysis (N={self.n_zeros})\nWasserstein Distance to Theory: {w_dist:.4f}", fontsize=14)
        
        plot_path = os.path.join(exp_dir, "v4_spectral_analysis.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save summary JSON
        summary = {
            "n_zeros": int(self.n_zeros),
            "wasserstein_distance": float(w_dist),
            "t_range": [float(np.min(self.zeros)), float(np.max(self.zeros))],
            "timestamp": datetime.now().isoformat()
        }
        import json
        with open(os.path.join(exp_dir, "spectral_summary.json"), "w") as f:
            json.dump(summary, f, indent=4)
            
        return plot_path, summary

if __name__ == "__main__":
    dataset_path = "datasets/zeros_phase3.csv"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found.")
    else:
        print("--- Running Riemann Explorer v4.0 Spectral Engine ---")
        analyzer = SpectralAnalyzer(dataset_path)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = f"experiments/EXP_{timestamp}_v4_spectral"
        os.makedirs(exp_dir, exist_ok=True)
        
        plot_path, summary = analyzer.run_comprehensive_analysis(exp_dir)
        print(f"Success! Comprehensive spectral analysis saved to: {exp_dir}")
        print(f"Wasserstein distance to GUE: {summary['wasserstein_distance']:.4f}")
