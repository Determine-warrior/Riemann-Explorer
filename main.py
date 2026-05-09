import os
import pandas as pd
from core.zeta_engine import ZetaEngine
from core.critical_line_scanner import CriticalLineScanner
from core.zero_refiner import ZeroRefiner
from visualization.basic_plotter import BasicPlotter

def main():
    print("="*50)
    print("Riemann Explorer v1.5 - Precision Update")
    print("="*50)

    # 1. Initialize Engine
    print("\n[1] Initializing Zeta Engine (Module 1)...")
    engine = ZetaEngine(dps=50)

    # 2. Run Scanner (Coarse Search)
    print("[2] Initializing Critical Line Scanner (Module 2)...")
    scanner = CriticalLineScanner(engine)
    
    t_start, t_end = 0, 50
    num_points = 2000
    
    print(f"    Scanning critical line Re(s)=1/2 from t={t_start} to {t_end} with {num_points} points...")
    t_vals, z_vals, mags = scanner.scan(t_start, t_end, num_points)
    
    # 3. Detect Approximate Zeros
    print("[3] Detecting Approximate Zeros...")
    approx_zeros = scanner.find_approximate_zeros(t_vals, mags, threshold=0.1)
    print(f"    Found {len(approx_zeros)} approximate zeros in this range.")

    # 4. Refine Zeros (Precision Search)
    print("\n[4] Initializing Zero Refiner (Module 2.5)...")
    refiner = ZeroRefiner(engine)
    print("    Refining zeros using high-precision root finding...")
    
    refined_zeros = refiner.refine_zeros(approx_zeros)
    
    print("\n    --- Refined Zeros vs Known Values ---")
    # Comparing against the first 5 known zeros for validation
    known_zeros = [14.13472514, 21.02203963, 25.01085758, 30.42487612, 32.93506158]
    
    for i, z in enumerate(refined_zeros[:5]):
        known = known_zeros[i] if i < len(known_zeros) else "N/A"
        diff = abs(z[0] - known) if known != "N/A" else "N/A"
        print(f"      {i+1}. t = {z[0]:.15f} | Known: {known} | Diff: {diff}")

    # 5. Dataset Storage
    print("\n[5] Saving Datasets (Module 5)...")
    os.makedirs("datasets", exist_ok=True)
    dataset_path = "datasets/zeros_phase1.csv"
    
    df = pd.DataFrame(refined_zeros, columns=["approximate_t", "magnitude"])
    df.index.name = "index"
    df.to_csv(dataset_path)
    print(f"    Dataset saved to '{dataset_path}'")

    # 6. Visualization
    print("\n[6] Generating Visualizations (Module 3)...")
    output_dir = "experiments/phase1_results"
    os.makedirs(output_dir, exist_ok=True)
    
    mag_plot_path = os.path.join(output_dir, "magnitude_plot.png")
    BasicPlotter.plot_magnitude(t_vals, mags, approximate_zeros=refined_zeros, save_path=mag_plot_path)
    
    traj_plot_path = os.path.join(output_dir, "complex_trajectory.png")
    BasicPlotter.plot_complex_trajectory(z_vals, save_path=traj_plot_path)
    
    print(f"\nPhase 1.5 is ready. Check '{dataset_path}' and '{output_dir}'.")

if __name__ == "__main__":
    main()
