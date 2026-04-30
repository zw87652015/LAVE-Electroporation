"""
Data export module for saving results in various formats.
Supports CSV, JSON, and image exports.
"""

import json
import csv
import os
import numpy as np
from typing import Dict, Any, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class DataExporter:
    """Export experimental data and fitting results."""
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def export_radial_profiles(self, radii: np.ndarray,
                                times: np.ndarray,
                                intensities: np.ndarray,
                                filename: str = "radial_profiles.csv"):
        """
        Export radial intensity profiles to CSV.
        Also exports individual time point profiles to a subfolder.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            intensities: 2D array (T, R) of intensities
            filename: Output filename for aggregated data
        """
        # 1. Export aggregated file
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header row with radii
            header = ['time_s'] + [f'r_{r:.2f}' for r in radii]
            writer.writerow(header)
            
            # Data rows
            for i, t in enumerate(times):
                row = [f'{t:.4f}'] + [f'{intensities[i, j]:.6f}' 
                                      for j in range(len(radii))]
                writer.writerow(row)
                
        logger.info(f"Exported aggregated radial profiles to {filepath}")
        
        # 2. Export individual time point files
        profiles_dir = os.path.join(self.output_dir, "radial_profiles")
        os.makedirs(profiles_dir, exist_ok=True)
        
        for i, t in enumerate(times):
            # Create timestamp string matching original file sequence if possible, 
            # or just use formatted time
            t_str = f"{t:.4f}".replace('.', '_')
            profile_path = os.path.join(profiles_dir, f"t{t_str}.csv")
            
            with open(profile_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['radius_um', 'intensity'])
                
                for j, r in enumerate(radii):
                    writer.writerow([f'{r:.6f}', f'{intensities[i, j]:.6f}'])
                    
        logger.info(f"Exported {len(times)} individual radial profiles to {profiles_dir}")
    
    def export_radial_profile_plots(self, radii: np.ndarray,
                                     times: np.ndarray,
                                     intensities: np.ndarray,
                                     point_source_results: Optional[list] = None):
        """
        Export individual radial profile plots for each time point.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            intensities: 2D array (T, R) of intensities
            point_source_results: Optional list of point source fit results
        """
        try:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("Matplotlib not available, skipping profile plots export")
            return
        
        profiles_dir = os.path.join(self.output_dir, "radial_profiles")
        os.makedirs(profiles_dir, exist_ok=True)
        
        # Create a mapping from time to fit result if available
        fit_by_time = {}
        if point_source_results:
            for res in point_source_results:
                fit_by_time[res['time']] = res
        
        for i, t in enumerate(times):
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # Plot experimental data (points only, no connecting lines)
            ax.plot(radii, intensities[i, :], 'o', color='blue', 
                   label='Experimental', markersize=5)
            
            # Plot fitted curve if available
            if t in fit_by_time:
                fit_res = fit_by_time[t]
                D = fit_res.get('D', 0)
                N = fit_res.get('N', 0)
                r_eff = fit_res.get('r_effective', 0)
                
                if D > 0 and t > 1e-9:
                    # Generate fitted curve
                    r_fit = np.linspace(max(r_eff, 1e-6), radii.max(), 200)
                    I_fit = (N / (4 * np.pi * D * t)) * np.exp(-r_fit**2 / (4 * D * t))
                    
                    ax.plot(r_fit, I_fit, '-', color='red', linewidth=2, 
                           label=f'Point Source Fit\nD={D:.4f} µm²/s', alpha=0.7)
            
            ax.set_xlabel('Radial Distance r (µm)', fontsize=12)
            ax.set_ylabel('Intensity', fontsize=12)
            ax.set_title(f'Radial Profile at t = {t:.4f} s', fontsize=14)
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Save figure as both PNG and SVG
            t_str = f"{t:.4f}".replace('.', '_')
            fig_path_png = os.path.join(profiles_dir, f"profile_t{t_str}.png")
            fig_path_svg = os.path.join(profiles_dir, f"profile_t{t_str}.svg")
            fig.savefig(fig_path_png, dpi=150, bbox_inches='tight')
            fig.savefig(fig_path_svg, format='svg', bbox_inches='tight')
            plt.close(fig)
        
        logger.info(f"Exported {len(times)} radial profile plots to {profiles_dir}")
        
    def export_fitting_result(self, result, 
                               filename: str = "fitting_result.json"):
        """
        Export fitting result to JSON.
        
        Args:
            result: FittingResult object
            filename: Output filename
        """
        filepath = os.path.join(self.output_dir, filename)
        
        data = {
            'timestamp': datetime.now().isoformat(),
            'parameters': {
                'r_source': result.r_source,
                'D': result.D,
                'S0': result.S0,
                'alpha': result.alpha
            },
            'quality_metrics': {
                'r_squared': result.r_squared,
                'rmse': result.rmse
            },
            'derived': {
                'effective_area_px2': result.effective_area(),
                'characteristic_time_s': 1.0 / result.alpha if result.alpha > 0 else None
            },
            'success': result.success,
            'message': result.message
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Exported fitting result to {filepath}")
        
    def export_model_prediction(self, radii: np.ndarray,
                                 times: np.ndarray,
                                 predictions: np.ndarray,
                                 filename: str = "model_predictions.csv"):
        """
        Export model predictions to CSV.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            predictions: 2D array (T, R) of predicted intensities
            filename: Output filename
        """
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header row with radii
            header = ['time_s'] + [f'r_{r:.2f}' for r in radii]
            writer.writerow(header)
            
            # Data rows
            for i, t in enumerate(times):
                row = [f'{t:.4f}'] + [f'{predictions[i, j]:.6f}' 
                                      for j in range(len(radii))]
                writer.writerow(row)
                
        logger.info(f"Exported model predictions to {filepath}")
        
    def export_residuals(self, radii: np.ndarray,
                         times: np.ndarray,
                         residuals: np.ndarray,
                         filename: str = "residuals.csv"):
        """
        Export residuals to CSV.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            residuals: 2D array (T, R) of residuals
            filename: Output filename
        """
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header row with radii
            header = ['time_s'] + [f'r_{r:.2f}' for r in radii]
            writer.writerow(header)
            
            # Data rows
            for i, t in enumerate(times):
                row = [f'{t:.4f}'] + [f'{residuals[i, j]:.6f}' 
                                      for j in range(len(radii))]
                writer.writerow(row)
                
        logger.info(f"Exported residuals to {filepath}")
        
    def export_flux_curve(self, times: np.ndarray,
                          S0: float, alpha: float,
                          filename: str = "flux_curve.csv"):
        """
        Export time-varying flux to CSV.
        
        Args:
            times: 1D array of time values
            S0: Initial flux
            alpha: Decay rate
            filename: Output filename
        """
        filepath = os.path.join(self.output_dir, filename)
        
        flux = S0 * np.exp(-alpha * times)
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['time_s', 'flux'])
            
            for t, f_val in zip(times, flux):
                writer.writerow([f'{t:.4f}', f'{f_val:.6f}'])
                
        logger.info(f"Exported flux curve to {filepath}")
        
    def export_point_source_results(self, point_results: list, analysis: dict,
                                  filename_json: str = "point_source_analysis.json",
                                  filename_csv: str = "point_source_timeseries.csv",
                                  roi_mean_values: np.ndarray = None):
        """
        Export point source fitting analysis results.
        
        Args:
            point_results: List of dictionaries containing point source fit results per frame
            analysis: Dictionary containing phase analysis (r_source, t_resealing, etc.)
            filename_json: Output filename for analysis summary
            filename_csv: Output filename for time series data
            roi_mean_values: Optional array of ROI mean intensity values per frame
        """
        # 1. Export Analysis Summary (JSON)
        json_path = os.path.join(self.output_dir, filename_json)
        
        # Convert numpy types to python native types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
            
        summary_data = {
            'timestamp': datetime.now().isoformat(),
            'analysis_metrics': {k: convert_numpy(v) for k, v in analysis.items() if k not in ['phase1_indices', 'phase2_indices']},
            'statistics': {
                'n_frames': len(point_results),
                'D_median': float(np.median([r['D'] for r in point_results])) if point_results else 0,
                'N_median': float(np.median([r['N'] for r in point_results])) if point_results else 0,
                'r_eff_median': float(np.median([r['r_effective'] for r in point_results])) if point_results else 0
            }
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Exported point source analysis to {json_path}")
        
        # 2. Export Time Series Data (CSV)
        csv_path = os.path.join(self.output_dir, filename_csv)
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Add ROI mean intensity column if data is provided
            if roi_mean_values is not None:
                writer.writerow(['frame_index', 'time_s', 'r_effective_um', 'D_um2_s', 'N_molecules', 'roi_mean_intensity'])
            else:
                writer.writerow(['frame_index', 'time_s', 'r_effective_um', 'D_um2_s', 'N_molecules'])
            
            for i, res in enumerate(point_results):
                row = [
                    i,
                    f"{res['time']:.4f}",
                    f"{res['r_effective']:.4f}",
                    f"{res['D']:.6f}",
                    f"{res['N']:.6e}"
                ]
                
                # Add ROI mean intensity if available
                if roi_mean_values is not None and i < len(roi_mean_values):
                    row.append(f"{roi_mean_values[i]:.6f}")
                
                writer.writerow(row)
                
        logger.info(f"Exported point source time series to {csv_path}")

    def export_all(self, radii: np.ndarray,
                   times: np.ndarray,
                   intensities: np.ndarray,
                   predictions: np.ndarray,
                   result):
        """
        Export all data and results.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            intensities: 2D array (T, R) of experimental intensities
            predictions: 2D array (T, R) of model predictions
            result: FittingResult object
        """
        self.export_radial_profiles(radii, times, intensities)
        self.export_fitting_result(result)
        self.export_model_prediction(radii, times, predictions)
        self.export_residuals(radii, times, intensities - predictions)
        self.export_flux_curve(times, result.S0, result.alpha)
        
        logger.info(f"Exported all results to {self.output_dir}")


def load_fitting_result(filepath: str) -> Dict[str, Any]:
    """Load fitting result from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)
