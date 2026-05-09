import os
import pandas as pd
import numpy as np
from config.settings import (
    PRECISION_DPS, SCAN_T_START, SCAN_T_END, SCAN_NUM_POINTS,
    ZERO_MAGNITUDE_THRESHOLD, DATASET_DIR
)
from core.zeta_engine import ZetaEngine
from core.riemann_siegel import RiemannSiegelZ
from core.experiment_tracker import ExperimentTracker
from core.logger import get_logger, Timer
from analysis.spacing_analyzer import SpacingAnalyzer
from visualization.basic_plotter import BasicPlotter

# ============================================================
# Known first 20 nontrivial zeros of zeta (for validation)
# Source: LMFDB / Andrew Odlyzko's tables
# ============================================================
KNOWN_ZEROS = [
    14.134725141734693, 21.022039638771554, 25.010857580145688,
    30.424876125859513, 32.935061587739189, 37.586178158825671,
    40.918719012147495, 43.327073280914999, 48.005150881167159,
    49.773832477672302, 52.970321477714460, 56.446247697063394,
    59.347044002602353, 60.831778524609809, 65.112544048081606,
    67.079810529494173, 69.546401711173979, 72.067157674481907,
    75.704690699083933, 77.144840068874805,
]


def main():
    # --- Setup Experiment ---
    params = {
        "precision_dps": PRECISION_DPS,
        "t_start": SCAN_T_START,
        "t_end": SCAN_T_END,
        "num_points": SCAN_NUM_POINTS,
        "method": "Riemann-Siegel Z-function (sign change + Illinois refinement)",
    }
    exp = ExperimentTracker("phase2_full_pipeline", params)
    log = get_logger("phase2", experiment_id=exp.experiment_id)
    exp.start()

    print("=" * 60)
    print("  Riemann Explorer v2.0 — Full Research Pipeline")
    print("=" * 60)

    # ── Step 1: Z-function scan ──────────────────────────────
    log.info("Step 1: Riemann-Siegel Z-function scan")
    zrs = RiemannSiegelZ(ZetaEngine(dps=PRECISION_DPS))

    with Timer("Z-function scan", log):
        t_vals, z_vals, refined_zeros = zrs.scan_and_find_zeros(
            SCAN_T_START, SCAN_T_END, SCAN_NUM_POINTS
        )

    log.info(f"Detected {len(refined_zeros)} zeros via sign-change method.")

    # ── Step 2: Validation against known zeros ───────────────
    log.info("Step 2: Validation against known reference zeros")
    print(f"\n{'─'*60}")
    print(f"  {'#':<4} {'Computed t':<26} {'Known t':<26} {'Error':<14}")
    print(f"{'─'*60}")

    max_error = 0
    for i, t_computed in enumerate(refined_zeros):
        if i < len(KNOWN_ZEROS):
            err = abs(t_computed - KNOWN_ZEROS[i])
            max_error = max(max_error, err)
            marker = "✓" if err < 1e-6 else "✗"
            print(f"  {i+1:<4} {t_computed:<26.15f} {KNOWN_ZEROS[i]:<26.15f} {err:<14.2e} {marker}")
        else:
            print(f"  {i+1:<4} {t_computed:<26.15f} {'(no ref)':<26}")

    exp.record_result("num_zeros_found", len(refined_zeros))
    exp.record_result("max_validation_error", max_error)
    log.info(f"Max validation error: {max_error:.2e}")

    # ── Step 3: Save dataset ─────────────────────────────────
    log.info("Step 3: Saving refined zeros dataset")
    os.makedirs(DATASET_DIR, exist_ok=True)
    dataset_path = os.path.join(DATASET_DIR, "zeros_phase2.csv")

    df = pd.DataFrame({
        "zero_index": range(1, len(refined_zeros) + 1),
        "t_value": refined_zeros,
    })
    df.to_csv(dataset_path, index=False)
    log.info(f"Dataset saved: {dataset_path}")

    # Also overwrite the phase1 dataset so the spacing analyzer picks it up
    phase1_path = os.path.join(DATASET_DIR, "zeros_phase1.csv")
    df_compat = pd.DataFrame({
        "approximate_t": refined_zeros,
        "magnitude": [abs(zrs.Z(t)) for t in refined_zeros],
    })
    df_compat.to_csv(phase1_path, index=False)

    # ── Step 4: Spacing Analysis ─────────────────────────────
    log.info("Step 4: Spacing analysis")
    analyzer = SpacingAnalyzer(phase1_path)
    raw_spacings, norm_spacings = analyzer.compute_spacings()

    print(f"\n{'─'*60}")
    print(f"  Zero Spacing Analysis ({len(raw_spacings)} gaps)")
    print(f"{'─'*60}")
    print(f"  {'Gap':<6} {'Δt (raw)':<14} {'Normalized s':<14}")
    print(f"  {'─'*34}")
    for i in range(min(10, len(raw_spacings))):
        print(f"  {i+1}->{i+2:<3} {raw_spacings[i]:<14.6f} {norm_spacings[i]:<14.6f}")

    print(f"\n  Mean raw spacing:       {np.mean(raw_spacings):.6f}")
    print(f"  Std dev raw spacing:    {np.std(raw_spacings):.6f}")
    print(f"  Mean normalized:        {np.mean(norm_spacings):.6f}")
    print(f"  Std dev normalized:     {np.std(norm_spacings):.6f}")

    exp.record_result("mean_raw_spacing", float(np.mean(raw_spacings)))
    exp.record_result("std_raw_spacing", float(np.std(raw_spacings)))
    exp.record_result("mean_norm_spacing", float(np.mean(norm_spacings)))
    exp.record_result("std_norm_spacing", float(np.std(norm_spacings)))

    # ── Step 5: Visualizations ───────────────────────────────
    log.info("Step 5: Generating visualizations")
    viz_dir = exp.output_dir

    # Z-function plot
    import matplotlib.pyplot as plt

    plt.figure(figsize=(14, 5))
    plt.plot(t_vals, z_vals, color='navy', linewidth=0.8, label='Z(t)')
    plt.axhline(0, color='red', linewidth=0.5, alpha=0.7)
    for tz in refined_zeros:
        plt.axvline(tz, color='orange', linewidth=0.3, alpha=0.6)
    plt.scatter(refined_zeros, [0]*len(refined_zeros), color='red', s=20, zorder=5, label='Zeros')
    plt.title('Riemann-Siegel Z(t) on the Critical Line')
    plt.xlabel('t')
    plt.ylabel('Z(t)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    z_plot_path = os.path.join(viz_dir, "z_function_plot.png")
    plt.savefig(z_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    log.info(f"Z-function plot saved: {z_plot_path}")

    # Spacing distribution vs GUE
    spacing_plot_path = os.path.join(viz_dir, "spacing_distribution.png")
    analyzer.plot_spacing_distribution(save_path=spacing_plot_path)

    # ── Finish ───────────────────────────────────────────────
    exp.finish()
    log.info(f"Experiment complete in {exp.get_elapsed():.2f}s")
    log.info(f"All outputs saved to: {exp.output_dir}")

    print(f"\n{'='*60}")
    print(f"  Experiment: {exp.experiment_id}")
    print(f"  Duration:   {exp.get_elapsed():.2f}s")
    print(f"  Outputs:    {exp.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
