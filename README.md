# Riemann Explorer v3.0

A scalable, high-precision computational framework for exploring the Riemann Hypothesis through the lens of analytic number theory and Random Matrix Theory.

## 🚀 Overview
Riemann Explorer is a research-grade pipeline designed to compute nontrivial zeros of the Riemann Zeta function on the critical line ($\sigma = 1/2$) and analyze their statistical properties. It transitions from simple complex magnitude scanning to a robust Riemann-Siegel Z-function approach, capable of producing machine-precision results.

## 🏗️ Architecture
- **`core/`**: Numerical engines.
    - `zeta_engine.py`: Arbitrary-precision Zeta evaluation via `mpmath`.
    - `riemann_siegel.py`: Implementation of the real-valued Z-function and theta function.
    - `critical_line_scanner.py`: Batch-aware sign-change detector.
    - `zero_refiner.py`: High-precision root-finding using the Illinois/Muller methods.
    - `phase3_pipeline.py`: Parallelized, checkpoint-aware execution driver.
- **`analysis/`**: Statistical modules.
    - `spacing_analyzer.py`: Nearest-neighbor spacing (GUE) and KS-testing.
    - `pair_correlation.py`: Montgomery’s Pair Correlation analysis.
- **`config/`**: Centralized settings for precision (`SCAN_DPS`, `REFINE_DPS`), ranges, and multiprocessing.
- **`datasets/`**: Persisted zero datasets (e.g., `zeros_phase3.csv` containing the first 649 zeros).
- **`experiments/`**: Manifests, plots (histograms, pair-correlation), and logs for each research run.

## 🔬 Methodology
1. **Scanning:** The critical line is divided into deterministic batches. Each batch is scanned at low precision (30 dps) using the Riemann-Siegel Z-function to identify sign-change intervals (brackets).
2. **Refinement:** Each bracket is refined to high precision (80+ dps) using `mpmath.findroot` on the real-valued $Z(t)$, ensuring numerical stability.
3. **Validation:** Zeros are deduplicated and sorted. The final dataset is validated against known zeros and the Riemann-von Mangoldt formula for zero density.
4. **Analysis:** Normalized spacings and pair correlations are computed to verify alignment with Gaussian Unitary Ensemble (GUE) predictions.

## 📊 Milestone Results (v3.0)
- **Range:** $0 \le t \le 1000$
- **Zero Count:** 649 (100% agreement with theory)
- **Precision:** $\sim 10^{-15}$ (machine precision)
- **Runtime:** ~52 minutes (Parallelized across 20 batches)
- **Statistical Fit:** Visually consistent with GUE and Montgomery's Conjecture.

## 🛠️ Usage
To run the full pipeline:
```bash
python -m core.phase3_pipeline
```
To run pair-correlation analysis:
```bash
python analysis/pair_correlation.py
```

## 📜 License
Research Use Only.

---
*Built with Antigravity — Advanced Agentic Coding.*
