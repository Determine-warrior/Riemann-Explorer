import numpy as np
import matplotlib.pyplot as plt
import os

class HigherOrderAnalyzer:
    """
    Module 4.1.4 - Higher-Order Correlations.
    Investigates 3-point correlations between zeros.
    """
    
    def __init__(self, unfolded_zeros):
        self.u = np.sort(unfolded_zeros)

    def compute_3point_correlation(self, max_dist=2.0, num_samples=10000):
        """
        Samples triples of nearby zeros and computes (u, v) distances.
        u = z2 - z1
        v = z3 - z2
        """
        u_coords = []
        v_coords = []
        
        # We sample consecutive triples
        for i in range(len(self.u) - 2):
            u_val = self.u[i+1] - self.u[i]
            v_val = self.u[i+2] - self.u[i+1]
            if u_val < max_dist and v_val < max_dist:
                u_coords.append(u_val)
                v_coords.append(v_val)
                
        return np.array(u_coords), np.array(v_coords)

    def plot_3point_heatmap(self, save_path=None):
        u, v = self.compute_3point_correlation()
        
        plt.figure(figsize=(8, 7))
        plt.hist2d(u, v, bins=30, cmap='magma')
        plt.colorbar(label='Density')
        
        plt.title("3-Point Correlation Heatmap ($u=z_2-z_1, v=z_3-z_2$)")
        plt.xlabel("Spacing $u$")
        plt.ylabel("Spacing $v$")
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        plt.close()
