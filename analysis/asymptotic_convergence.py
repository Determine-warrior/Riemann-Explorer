import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

from analysis.unfolding import Unfolder
from analysis.delta3_rigidity import Delta3Analyzer
from analysis.number_variance import NumberVarianceAnalyzer
from analysis.higher_order_correlations import HigherOrderAnalyzer
from analysis.spacing_analyzer import SpacingAnalyzer

class AsymptoticAnalyzer:
    """
    Module 4.1.5 - Asymptotic Convergence Study.
    Analyzes how spectral statistics evolve as t increases.
    """
    
    def __init__(self, dataset_path):
        self.df = pd.read_csv(dataset_path)
        self.zeros = np.sort(self.df['t'].values)
        self.zeros = self.zeros[self.zeros > 10.0]

    def run_full_suite(self, exp_dir):
        # 1. Define windows
        windows = [
            (0, 500),
            (500, 1000)
        ]
        
        report = {}
        
        for start_t, end_t in windows:
            win_name = f"window_{start_t}_{end_t}"
            win_dir = os.path.join(exp_dir, win_name)
            os.makedirs(win_dir, exist_ok=True)
            
            # Subset zeros
            subset = self.zeros[(self.zeros >= start_t) & (self.zeros < end_t)]
            if len(subset) < 50:
                print(f"Skipping {win_name}: insufficient zeros.")
                continue
                
            print(f"Analyzing {win_name} (N={len(subset)})")
            
            # Unfold
            unfolded = Unfolder.global_riemann_unfold(subset)
            
            # 2. Spacing Analysis (from existing module)
            sa = SpacingAnalyzer(subset)
            ks_res = sa.plot_spacing_histogram(save_path=os.path.join(win_dir, "spacing.png"))
            
            # 3. Delta3 Rigidity
            da = Delta3Analyzer(unfolded)
            da.plot_rigidity(save_path=os.path.join(win_dir, "delta3.png"))
            
            # 4. Number Variance
            na = NumberVarianceAnalyzer(unfolded)
            na.plot_variance(save_path=os.path.join(win_dir, "number_variance.png"))
            
            # 5. 3-Point Correlation
            ha = HigherOrderAnalyzer(unfolded)
            ha.plot_3point_heatmap(save_path=os.path.join(win_dir, "heatmap_3point.png"))
            
            report[win_name] = {
                "n_zeros": len(subset),
                "ks_stat": float(ks_res.statistic) if ks_res else None,
                "ks_pvalue": float(ks_res.pvalue) if ks_res else None
            }

        # Save master report
        with open(os.path.join(exp_dir, "asymptotic_report.json"), "w") as f:
            json.dump(report, f, indent=4)
            
        return report

if __name__ == "__main__":
    dataset_path = "datasets/zeros_phase3.csv"
    if not os.path.exists(dataset_path):
        print("Dataset not found.")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = f"experiments/EXP_{timestamp}_v4_1_full_suite"
        os.makedirs(exp_dir, exist_ok=True)
        
        print("--- Launching Riemann Explorer v4.1 Full Analysis Suite ---")
        analyzer = AsymptoticAnalyzer(dataset_path)
        analyzer.run_full_suite(exp_dir)
        print(f"Suite complete. Results in: {exp_dir}")
