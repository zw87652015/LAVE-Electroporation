"""
Fitting engine for diffusion model optimization.
Uses scipy for nonlinear least squares fitting.
"""

import numpy as np
from scipy.optimize import least_squares, curve_fit
from typing import Tuple, Dict, Optional, Callable
import logging

from diffusion_models import DiffusionModels, PointSourceFitter

logger = logging.getLogger(__name__)


class FittingResult:
    """Container for fitting results."""
    
    def __init__(self):
        self.r_source: float = 0.0
        self.D: float = 0.0
        self.S0: float = 0.0
        self.alpha: float = 0.0
        self.r_squared: float = 0.0
        self.rmse: float = 0.0
        self.residuals: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None
        self.success: bool = False
        self.message: str = ""
        
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON export."""
        return {
            'r_source': self.r_source,
            'D': self.D,
            'S0': self.S0,
            'alpha': self.alpha,
            'r_squared': self.r_squared,
            'rmse': self.rmse,
            'success': self.success,
            'message': self.message
        }
        
    def effective_area(self) -> float:
        """Calculate effective poration area."""
        return np.pi * self.r_source**2
        
    def flux_at_time(self, t: np.ndarray) -> np.ndarray:
        """Calculate source flux at given times."""
        return self.S0 * np.exp(-self.alpha * t)


class FittingEngine:
    """Engine for fitting diffusion models to experimental data."""
    
    def __init__(self):
        self.models = DiffusionModels()
        self.point_fitter = PointSourceFitter()
        self.progress_callback: Optional[Callable[[int, str], None]] = None
        
    def set_progress_callback(self, callback: Callable[[int, str], None]):
        """Set callback for progress updates: callback(percent, message)"""
        self.progress_callback = callback
        
    def _report_progress(self, percent: int, message: str):
        """Report progress to callback if set."""
        if self.progress_callback:
            self.progress_callback(percent, message)
        logger.info(f"[{percent}%] {message}")
        
    def estimate_initial_params(self, radii: np.ndarray, 
                                 times: np.ndarray,
                                 intensities: np.ndarray,
                                 theoretical_r_source: float = 10.0) -> Dict[str, float]:
        """
        Estimate initial parameters using point source fits.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            intensities: 2D array (T, R) of intensities
            theoretical_r_source: Theoretical source radius
            
        Returns:
            Dictionary of initial parameter estimates
        """
        self._report_progress(10, "Estimating initial parameters...")
        
        n_times = len(times)
        D_estimates = []
        N_estimates = []
        r_eff_estimates = []
        
        # Test different effective radii
        r_candidates = np.linspace(theoretical_r_source * 0.5, 
                                   theoretical_r_source * 2.0, 10)
        
        for i, t in enumerate(times):
            if t < 1e-6:
                continue
                
            r_eff, D, N = self.point_fitter.estimate_effective_radius(
                radii, intensities[i], t, r_candidates
            )
            
            if D > 1e-10:
                D_estimates.append(D)
                N_estimates.append(N)
                r_eff_estimates.append(r_eff)
                
            if (i + 1) % max(1, n_times // 5) == 0:
                self._report_progress(10 + int(20 * i / n_times), 
                                     f"Analyzing time point {i+1}/{n_times}")
        
        # Calculate averages
        D_avg = np.median(D_estimates) if D_estimates else 1.0
        N_avg = np.median(N_estimates) if N_estimates else 1000.0
        r_eff_avg = np.median(r_eff_estimates) if r_eff_estimates else theoretical_r_source
        
        # Estimate S0 from N and decay
        # N(t) ≈ S0 / α * (1 - exp(-α * t)) * source_area
        # For small t: N ≈ S0 * t * source_area
        # So S0 ≈ N / (t * source_area)
        source_area = np.pi * r_eff_avg**2
        t_median = np.median(times[times > 0])
        S0_estimate = N_avg / (t_median * source_area) if t_median > 0 else 1.0
        
        # Estimate alpha from decay of N over time
        alpha_estimate = 0.01  # Default: 100s decay time
        if len(N_estimates) > 2:
            valid_times = times[times > 0][:len(N_estimates)]
            if len(valid_times) == len(N_estimates):
                try:
                    log_N = np.log(np.array(N_estimates) + 1e-10)
                    coeffs = np.polyfit(valid_times, log_N, 1)
                    alpha_estimate = max(-coeffs[0], 0.001)
                except:
                    pass
        
        initial_params = {
            'r_source': r_eff_avg,
            'D': D_avg,
            'S0': S0_estimate,
            'alpha': alpha_estimate
        }
        
        self._report_progress(30, f"Initial estimates: r={r_eff_avg:.2f}, D={D_avg:.4f}, "
                             f"S0={S0_estimate:.2f}, α={alpha_estimate:.4f}")
        
        return initial_params
    
    def fit_model(self, radii: np.ndarray,
                  times: np.ndarray,
                  intensities: np.ndarray,
                  initial_params: Optional[Dict[str, float]] = None,
                  bounds: Optional[Dict[str, Tuple[float, float]]] = None,
                  theoretical_r_source: float = 10.0) -> FittingResult:
        """
        Fit the circular source diffusion model to experimental data.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            intensities: 2D array (T, R) of intensities
            initial_params: Initial parameter guesses
            bounds: Parameter bounds {name: (min, max)}
            theoretical_r_source: Theoretical source radius for init estimation
            
        Returns:
            FittingResult object with optimized parameters
        """
        result = FittingResult()
        
        # Estimate initial parameters if not provided
        if initial_params is None:
            initial_params = self.estimate_initial_params(
                radii, times, intensities, theoretical_r_source
            )
        
        # Set default bounds (updated for µm units and physical constraints)
        if bounds is None:
            bounds = {
                'r_source': (1.0, 50.0),  # At least 1 µm based on electrode size
                'D': (1e-3, 20.0),  # Typical diffusion coefficients in µm²/s
                'S0': (0.0, 1e12),
                'alpha': (1e-5, 5.0)  # Decay rate in s⁻¹
            }
        
        self._report_progress(35, "Preparing data for optimization...")
        
        # Flatten data for optimization
        # Create meshgrid for (t, r) combinations
        T, R = np.meshgrid(times, radii, indexing='ij')
        t_flat = T.flatten()
        r_flat = R.flatten()
        I_flat = intensities.flatten()
        
        # Remove NaN values
        valid_mask = ~np.isnan(I_flat)
        t_fit = t_flat[valid_mask]
        r_fit = r_flat[valid_mask]
        I_fit = I_flat[valid_mask]
        
        # Remove t=0 points (singular)
        time_mask = t_fit > 1e-6
        t_fit = t_fit[time_mask]
        r_fit = r_fit[time_mask]
        I_fit = I_fit[time_mask]
        
        # Apply r >= r_eff mask (use r_source from initial params as r_eff estimate)
        # This focuses fitting on the region where point source approximation is valid
        r_eff_estimate = initial_params.get('r_source', theoretical_r_source) * 0.8
        r_mask = r_fit >= r_eff_estimate
        t_fit = t_fit[r_mask]
        r_fit = r_fit[r_mask]
        I_fit = I_fit[r_mask]
        
        logger.info(f"Fitting {len(I_fit)} data points (r >= {r_eff_estimate:.2f} µm)")
        
        # Update masks to include r_mask
        # Create combined mask for later use
        combined_mask = valid_mask.copy()
        combined_mask[combined_mask] = time_mask
        temp_mask = combined_mask.copy()
        temp_mask[temp_mask] = r_mask
        combined_mask = temp_mask
        
        # Initial parameter array
        p0 = [
            initial_params['r_source'],
            initial_params['D'],
            initial_params['S0'],
            initial_params['alpha']
        ]
        
        # Bounds arrays
        lower_bounds = [
            bounds['r_source'][0],
            bounds['D'][0],
            bounds['S0'][0],
            bounds['alpha'][0]
        ]
        upper_bounds = [
            bounds['r_source'][1],
            bounds['D'][1],
            bounds['S0'][1],
            bounds['alpha'][1]
        ]
        
        self._report_progress(40, "Running optimization...")
        
        def residual_func(params):
            """Residual function for least_squares."""
            r_source, D, S0, alpha = params

            # Evaluate model on full (T,R) grid, then apply the same flatten+mask
            I_grid = DiffusionModels.circular_source_steady(
                radii, times, r_source, D, S0, alpha
            )
            I_model_flat = I_grid.flatten()
            I_model_fit = I_model_flat[combined_mask]

            if I_model_fit.shape != I_fit.shape:
                raise ValueError(
                    f"Model/data size mismatch: model={I_model_fit.shape}, data={I_fit.shape}. "
                    f"Check radii/times/intensities shapes and masking."
                )

            return I_model_fit - I_fit
        
        try:
            # Run optimization
            opt_result = least_squares(
                residual_func,
                p0,
                bounds=(lower_bounds, upper_bounds),
                method='trf',
                ftol=1e-8,
                xtol=1e-8,
                max_nfev=1000,
                verbose=0
            )
            
            self._report_progress(80, "Optimization complete, calculating statistics...")
            
            # Extract results
            result.r_source = opt_result.x[0]
            result.D = opt_result.x[1]
            result.S0 = opt_result.x[2]
            result.alpha = opt_result.x[3]
            result.success = opt_result.success
            result.message = opt_result.message
            result.residuals = opt_result.fun
            
            # Calculate R² and RMSE using the same combined mask
            I_pred_grid = DiffusionModels.circular_source_steady(
                radii, times, result.r_source, result.D, result.S0, result.alpha
            )
            I_pred_flat = I_pred_grid.flatten()
            I_pred = I_pred_flat[combined_mask]

            if I_pred.shape != I_fit.shape:
                raise ValueError(
                    f"Prediction/data size mismatch: pred={I_pred.shape}, data={I_fit.shape}."
                )
            
            ss_res = np.sum((I_fit - I_pred)**2)
            ss_tot = np.sum((I_fit - np.mean(I_fit))**2)
            
            result.r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            result.rmse = np.sqrt(np.mean((I_fit - I_pred)**2))
            
            # Estimate covariance (approximation using Jacobian)
            try:
                J = opt_result.jac
                cov = np.linalg.inv(J.T @ J) * (ss_res / (len(I_fit) - 4))
                result.covariance = cov
            except:
                result.covariance = None
                
            self._report_progress(100, f"Fitting complete! R² = {result.r_squared:.4f}")
            
        except Exception as e:
            result.success = False
            result.message = str(e)
            logger.error(f"Fitting failed: {e}")
            self._report_progress(100, f"Fitting failed: {e}")
            
        return result
    
    def calculate_model_prediction(self, radii: np.ndarray,
                                    times: np.ndarray,
                                    result: FittingResult) -> np.ndarray:
        """
        Calculate model prediction using fitted parameters.
        
        Args:
            radii: 1D array of radial distances
            times: 1D array of time values
            result: FittingResult with fitted parameters
            
        Returns:
            2D array (T, R) of predicted intensities
        """
        return DiffusionModels.circular_source_steady(
            radii, times, result.r_source, result.D, result.S0, result.alpha
        )
    
    def calculate_residual_map(self, radii: np.ndarray,
                               times: np.ndarray,
                               intensities: np.ndarray,
                               result: FittingResult) -> np.ndarray:
        """
        Calculate residual map (experiment - model).
        
        Returns:
            2D array (T, R) of residuals
        """
        I_pred = self.calculate_model_prediction(radii, times, result)
        return intensities - I_pred
