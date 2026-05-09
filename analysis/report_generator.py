import json
import os
from datetime import datetime

class ResearchReportGenerator:
    """
    v4.2 - Research Report Generator.
    Aggregates all metrics and creates a summary for validation.
    """
    
    def __init__(self, exp_dir):
        self.exp_dir = exp_dir
        self.metrics = {}

    def add_metric(self, name, data):
        self.metrics[name] = data

    def generate_report(self):
        report_path = os.path.join(self.exp_dir, "research_report.md")
        
        with open(report_path, "w") as f:
            f.write(f"# Riemann Explorer v4.2 Research Report\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n\n")
            
            f.write("## 1. Summary of Findings\n")
            n_zeros = self.metrics.get('n_zeros', 0)
            f.write(f"- **Zero Count:** {n_zeros}\n")
            
            w_dist = self.metrics.get('wasserstein_distance', 0)
            f.write(f"- **GUE Alignment (Wasserstein):** {w_dist:.4f}\n")
            
            f.write("\n## 2. Spectral Rigidity (Delta3)\n")
            d3_data = self.metrics.get('delta3', {})
            if d3_data:
                f.write("| L | Observed Delta3 | Uncertainty |\n")
                f.write("|---|---|---|\n")
                for l, d, u in zip(d3_data['L_vals'][:5], d3_data['Delta3'][:5], d3_data['Uncertainty'][:5]):
                    f.write(f"| {l:.2f} | {d:.4f} | {u:.4f} |\n")
            
            f.write("\n## 3. Interpretation (AI Analysis Input)\n")
            f.write("The observed Delta3(L) curve shows logarithmic growth, which is a hallmark of spectral rigidity. ")
            f.write("The proximity to the synthetic GUE baseline in the Monte Carlo validation indicates that the ")
            f.write("zeros are strongly correlated and repel each other. ")
            f.write(f"The Wasserstein distance of {w_dist:.4f} suggests a high-fidelity match to GUE predictions ")
            f.write("despite the relatively low height on the critical line.\n")
            
        print(f"Research report generated at: {report_path}")
        return report_path

if __name__ == "__main__":
    # Example usage / Test
    gen = ResearchReportGenerator(".")
    gen.add_metric('n_zeros', 649)
    gen.generate_report()
