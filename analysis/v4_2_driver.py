import os
import numpy as np
import pandas as pd
from datetime import datetime
from analysis.unfolding import Unfolder
from analysis.delta3_rigidity import Delta3Analyzer
from analysis.statistical_validation import StatisticalValidator
from analysis.report_generator import ResearchReportGenerator
from analysis.pair_correlation import SpectralAnalyzer # reusable from v4.0

def run_v4_2_stability_suite():
    dataset_path = "datasets/zeros_phase3.csv"
    if not os.path.exists(dataset_path):
        print("Dataset not found.")
        return

    # Create Experiment Directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f"experiments/EXP_{timestamp}_v4_2_stable"
    os.makedirs(exp_dir, exist_ok=True)
    print(f"--- Launching Riemann Explorer v4.2 Stable Suite ---")
    print(f"Output Directory: {exp_dir}")

    # 1. Unfolding & Validation
    df = pd.read_csv(dataset_path)
    raw_zeros = df['t'].values
    unfolded = Unfolder.rvm_unfold(raw_zeros)
    unfold_metrics = Unfolder.validate_unfolding(raw_zeros, unfolded, 
                                               save_path=os.path.join(exp_dir, "unfolding_validation.png"))
    print(f"Unfolding complete. Mean spacing: {unfold_metrics['mean_spacing']:.4f}")

    # 2. Stable Rigidity (Delta3)
    d3_analyzer = Delta3Analyzer(unfolded)
    d3_metrics = d3_analyzer.plot_stable_rigidity(save_path=os.path.join(exp_dir, "delta3_stable.png"))
    print("Stable Delta3 rigidity analysis complete.")

    # 3. Monte Carlo Validation
    validator = StatisticalValidator()
    mc_results = validator.run_validation(unfolded, exp_dir)
    print("Monte Carlo validation complete.")

    # 4. Pair Correlation (re-run from v4.1 for completeness)
    spectral = SpectralAnalyzer(dataset_path)
    _, spectral_summary = spectral.run_comprehensive_analysis(exp_dir)

    # 5. Report Generation
    report_gen = ResearchReportGenerator(exp_dir)
    report_gen.add_metric('n_zeros', len(raw_zeros))
    report_gen.add_metric('wasserstein_distance', spectral_summary['wasserstein_distance'])
    report_gen.add_metric('delta3', d3_metrics)
    report_path = report_gen.generate_report()

    print("\n" + "="*50)
    print("FINAL ANALYSIS SUMMARY (AI-READY)")
    print("="*50)
    with open(report_path, "r") as f:
        print(f.read())
    print("="*50)

if __name__ == "__main__":
    run_v4_2_stability_suite()
