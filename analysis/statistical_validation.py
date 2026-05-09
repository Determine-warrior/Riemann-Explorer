import numpy as np
import matplotlib.pyplot as plt
import os
from analysis.delta3_rigidity import Delta3Analyzer
from analysis.unfolding import Unfolder

class StatisticalValidator:
    """
    v4.2 - Monte Carlo Validation.
    Generates synthetic spectra (GUE and Poisson) to validate 
    observed results and quantify uncertainty.
    """
    
    @staticmethod
    def generate_gue_spectrum(n):
        """
        Generates eigenvalues of a GUE matrix (Random Matrix Theory).
        """
        # Create a complex random matrix
        A = (np.random.randn(n, n) + 1j * np.random.randn(n, n)) / np.sqrt(2)
        # Symmetrize to make it Hermitian
        H = (A + A.conj().T) / 2
        # Eigenvalues
        ev = np.linalg.eigvalsh(H)
        # Normalize/Unfold (Semicircle law is the global density for GUE)
        # For simplicity, we just use local unfolding to get mean spacing 1
        return Unfolder.poly_unfold(ev, degree=7)

    @staticmethod
    def generate_poisson_spectrum(n):
        """
        Generates a random (Poisson) spectrum.
        """
        pts = np.sort(np.random.uniform(0, n, n))
        return pts

    def run_validation(self, observed_unfolded, exp_dir):
        n = len(observed_unfolded)
        L_vals = np.linspace(1, 10, 15)
        
        # 1. Generate Synthetic
        gue_syn = self.generate_gue_spectrum(n)
        poisson_syn = self.generate_poisson_spectrum(n)
        
        # 2. Analyze Rigidity for all three
        obs_analyzer = Delta3Analyzer(observed_unfolded)
        gue_analyzer = Delta3Analyzer(gue_syn)
        poi_analyzer = Delta3Analyzer(poisson_syn)
        
        obs_d3 = [obs_analyzer.compute_stable_delta3(L)[0] for L in L_vals]
        gue_d3 = [gue_analyzer.compute_stable_delta3(L)[0] for L in L_vals]
        poi_d3 = [poi_analyzer.compute_stable_delta3(L)[0] for L in L_vals]
        
        # 3. Plot Comparison
        plt.figure(figsize=(10, 6))
        plt.plot(L_vals, obs_d3, 'ko-', label='Observed (Riemann)')
        plt.plot(L_vals, gue_d3, 'r--', label='Synthetic GUE')
        plt.plot(L_vals, poi_d3, 'b:', label='Synthetic Poisson')
        
        plt.title(f"Monte Carlo Validation (N={n})")
        plt.xlabel("L")
        plt.ylabel("Delta3(L)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = os.path.join(exp_dir, "monte_carlo_validation.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        
        return {
            "observed": obs_d3,
            "synthetic_gue": gue_d3,
            "synthetic_poisson": poi_d3
        }
