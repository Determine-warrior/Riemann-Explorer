import matplotlib.pyplot as plt
import os

class BasicPlotter:
    """
    Module 3 - Visualization Engine (Phase 1)
    Provides basic plotting capabilities to visualize the behavior of the zeta function.
    """
    
    @staticmethod
    def plot_magnitude(t_values, magnitudes, approximate_zeros=None, save_path=None):
        """
        Plots the magnitude |zeta(1/2 + it)| against t.
        Optionally highlights approximate zeros and saves the plot.
        """
        plt.figure(figsize=(12, 6))
        plt.plot(t_values, magnitudes, label='|ζ(1/2 + it)|', color='blue', linewidth=1.5)
        plt.axhline(0, color='black', linewidth=1, alpha=0.5)
        
        if approximate_zeros:
            zero_t = [z[0] for z in approximate_zeros]
            zero_mags = [z[1] for z in approximate_zeros]
            plt.scatter(zero_t, zero_mags, color='red', zorder=5, label='Approx. Zeros')
            
            # Annotate a few of the zeros
            for i, (t, mag) in enumerate(approximate_zeros[:5]):
                plt.annotate(f't≈{t:.1f}', (t, mag), textcoords="offset points", xytext=(0,10), ha='center')

        plt.title('Magnitude of Riemann Zeta Function on the Critical Line')
        plt.xlabel('Imaginary Component (t)')
        plt.ylabel('Magnitude |ζ|')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()
            
        plt.close()

    @staticmethod
    def plot_complex_trajectory(z_values, save_path=None):
        """
        Plots the trajectory of zeta(1/2 + it) in the complex plane.
        The curve passing through the origin indicates a zero.
        """
        reals = [z.real for z in z_values]
        imags = [z.imag for z in z_values]
        
        plt.figure(figsize=(8, 8))
        plt.plot(reals, imags, color='purple', alpha=0.7, linewidth=1)
        plt.scatter([0], [0], color='red', zorder=5, label='Origin (Zero)')
        
        plt.axhline(0, color='black', linewidth=0.5, alpha=0.5)
        plt.axvline(0, color='black', linewidth=0.5, alpha=0.5)
        
        plt.title('Trajectory of ζ(1/2 + it) in the Complex Plane')
        plt.xlabel('Real Part')
        plt.ylabel('Imaginary Part')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.axis('equal')
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()
            
        plt.close()
