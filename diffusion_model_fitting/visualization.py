"""
Visualization module for diffusion fitting results.
Generates publication-quality plots and exports.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.figure import Figure

# Configure matplotlib fonts: Arial for main text, DejaVu Sans for µ/² glyphs
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.default'] = 'regular'
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ResultVisualizer:
    """Generate visualization plots for fitting results."""
    
    def __init__(self):
        self.dpi = 300
        self.figsize = (10, 8)
        
    def plot_radial_profiles(self, radii: np.ndarray,
                             times: np.ndarray,
                             intensities: np.ndarray,
                             predictions: Optional[np.ndarray] = None,
                             time_indices: Optional[List[int]] = None,
                             ax: Optional[plt.Axes] = None) -> Figure:
        """
        Plot radial intensity profiles at selected time points.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            intensities: 2D array (T, R) of experimental intensities
            predictions: 2D array (T, R) of model predictions (optional)
            time_indices: Indices of time points to plot (default: 5 evenly spaced)
            ax: Matplotlib axes to plot on (creates new figure if None)
            
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=self.dpi)
        else:
            fig = ax.get_figure()
            
        if time_indices is None:
            # Show all time points instead of just 5
            n_times = len(times)
            time_indices = np.arange(n_times, dtype=int)
            
        colors = plt.cm.viridis(np.linspace(0, 1, len(time_indices)))
        
        for i, (idx, color) in enumerate(zip(time_indices, colors)):
            t = times[idx]
            label = f't = {t:.1f}s'
            
            # Plot experimental data
            ax.plot(radii, intensities[idx], 'o', color=color, 
                   markersize=4, alpha=0.7, label=label)
            
            # Plot model prediction
            if predictions is not None:
                ax.plot(radii, predictions[idx], '-', color=color, 
                       linewidth=2, alpha=0.9)
                
        ax.set_xlabel('Radial Distance r (µm)', fontsize=12)
        ax.set_ylabel('Fluorescence Intensity', fontsize=12)
        ax.set_title('Radial Intensity Profiles', fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def plot_residual_map(self, radii: np.ndarray,
                          times: np.ndarray,
                          residuals: np.ndarray,
                          ax: Optional[plt.Axes] = None) -> Figure:
        """
        Plot 2D residual map (r, t).
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            residuals: 2D array (T, R) of residuals
            ax: Matplotlib axes to plot on
            
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=self.dpi)
        else:
            fig = ax.get_figure()
            
        # Create meshgrid for plotting
        R, T = np.meshgrid(radii, times)
        
        # Symmetric colormap centered at zero
        vmax = np.nanmax(np.abs(residuals))
        
        im = ax.pcolormesh(R, T, residuals, cmap='RdBu_r', 
                          vmin=-vmax, vmax=vmax, shading='auto')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Residual (Exp - Model)', fontsize=10)
        
        ax.set_xlabel('Radial Distance r (µm)', fontsize=12)
        ax.set_ylabel('Time t (s)', fontsize=12)
        ax.set_title('Residual Map', fontsize=14)
        
        return fig
    
    def plot_flux_decay(self, times: np.ndarray,
                        S0: float, alpha: float,
                        ax: Optional[plt.Axes] = None) -> Figure:
        """
        Plot time-varying source flux.
        
        Args:
            times: 1D array of time values
            S0: Initial flux
            alpha: Decay rate
            ax: Matplotlib axes to plot on
            
        Returns:
            Matplotlib Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=self.dpi)
        else:
            fig = ax.get_figure()
            
        flux = S0 * np.exp(-alpha * times)
        
        ax.plot(times, flux, 'b-', linewidth=2)
        ax.fill_between(times, 0, flux, alpha=0.3)
        
        # Mark characteristic time
        tau = 1 / alpha if alpha > 0 else times[-1]
        if tau < times[-1]:
            ax.axvline(tau, color='r', linestyle='--', alpha=0.7,
                      label=f'τ = 1/α = {tau:.1f}s')
            ax.legend(fontsize=10)
            
        ax.set_xlabel('Time t (s)', fontsize=12)
        ax.set_ylabel('Source Flux S(t)', fontsize=12)
        ax.set_title('Source Flux Decay', fontsize=14)
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def plot_r_eff_time_course(self, times: np.ndarray, 
                               r_effs: np.ndarray,
                               analysis_result: dict,
                               ax: Optional[plt.Axes] = None) -> Figure:
        """
        Plot r_effective vs time with phase analysis.
        
        Args:
            times: Array of time points
            r_effs: Array of r_optimal values
            analysis_result: Dictionary from PointSourceFitter.analyze_r_eff_evolution
            ax: Matplotlib axes
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=self.dpi)
        else:
            fig = ax.get_figure()
            
        # Plot data points
        ax.plot(times, r_effs, 'o-', color='navy', alpha=0.6, label='r_optimal')
        
        # Plot phases if valid step found
        if analysis_result.get('is_valid_step'):
            t_reseal = analysis_result['t_resealing']
            r1 = analysis_result['r_source']
            r2 = analysis_result['r_resealed']
            split_idx = analysis_result['split_index']
            
            # Phase 1
            if split_idx > 0:
                t1 = times[:split_idx]
                ax.hlines(r1, t1[0], t1[-1], colors='green', linestyles='--', 
                         linewidth=2, label=f'Open Phase: r={r1:.2f}µm')
            
            # Phase 2
            if split_idx < len(times):
                t2 = times[split_idx:]
                ax.hlines(r2, t2[0], t2[-1], colors='orange', linestyles='--', 
                         linewidth=2, label=f'Resealed Phase: r={r2:.2f}µm')
                
            # Transition line
            ax.axvline(t_reseal, color='red', linestyle='-', alpha=0.5,
                      label=f'Resealing: t={t_reseal:.1f}s')
            
            # Annotate
            y_range = max(r_effs) - min(r_effs)
            y_text = min(r_effs) + y_range * 0.8
            ax.text(times[0], y_text, 
                   f"r_source: {r1:.2f} µm\nt_reseal: {t_reseal:.1f} s",
                   fontsize=10, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
                   
        else:
            # Just mean value
            r_mean = analysis_result.get('r_source', np.median(r_effs))
            ax.axhline(r_mean, color='green', linestyle='--', label=f'Mean r={r_mean:.2f}µm')

        ax.set_xlabel('Time t (s)', fontsize=12)
        ax.set_ylabel('Effective Radius r_eff (µm)', fontsize=12)
        ax.set_title('Pore Dynamics: r_eff Evolution', fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return fig

    def plot_summary(self, radii: np.ndarray,
                     times: np.ndarray,
                     intensities: np.ndarray,
                     predictions: np.ndarray,
                     result) -> Figure:
        """
        Create a summary figure with multiple subplots.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            intensities: 2D array (T, R) of experimental intensities
            predictions: 2D array (T, R) of model predictions
            result: FittingResult object
            
        Returns:
            Matplotlib Figure object
        """
        fig = plt.figure(figsize=(14, 10), dpi=self.dpi)
        
        # 2x2 layout
        ax1 = fig.add_subplot(2, 2, 1)
        ax2 = fig.add_subplot(2, 2, 2)
        ax3 = fig.add_subplot(2, 2, 3)
        ax4 = fig.add_subplot(2, 2, 4)
        
        # 1. Radial profiles
        self.plot_radial_profiles(radii, times, intensities, predictions, ax=ax1)
        
        # 2. Residual map
        residuals = intensities - predictions
        self.plot_residual_map(radii, times, residuals, ax=ax2)
        
        # 3. Flux decay
        self.plot_flux_decay(times, result.S0, result.alpha, ax=ax3)
        
        # 4. Parameter summary text
        ax4.axis('off')
        text = f"""
Fitting Results
═══════════════════════════════

Source Radius (r_source): {result.r_source:.2f} pixels
Diffusion Coefficient (D): {result.D:.4f} px²/s
Initial Flux (S0): {result.S0:.2e}
Decay Rate (α): {result.alpha:.4f} s⁻¹

Quality Metrics
───────────────────────────────
R²: {result.r_squared:.4f}
RMSE: {result.rmse:.4f}

Derived Quantities
───────────────────────────────
Effective Area: {result.effective_area():.2f} px²
Characteristic Time (τ): {1/result.alpha if result.alpha > 0 else 'N/A':.1f} s
"""
        ax4.text(0.1, 0.9, text, transform=ax4.transAxes, 
                fontsize=11, verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        fig.tight_layout()
        return fig
    
    def save_figure(self, fig: Figure, filepath: str, 
                    format: str = 'png', dpi: int = 300):
        """Save figure to file."""
        fig.savefig(filepath, format=format, dpi=dpi, 
                   bbox_inches='tight', facecolor='white')
        logger.info(f"Saved figure to {filepath}")


class PlotWidget(FigureCanvas):
    """Matplotlib canvas widget for PyQt6."""
    
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        
    def clear(self):
        """Clear the axes."""
        self.axes.clear()
        self.draw()
        
    def update_plot(self):
        """Refresh the canvas."""
        self.draw()
