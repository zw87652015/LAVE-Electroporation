"""
Diffusion models for fluorescence intensity fitting.
Implements point source and circular source diffusion models.
"""

import numpy as np
from scipy.special import erf, i0, i1
from scipy.integrate import quad, simpson
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DiffusionModels:
    """Collection of diffusion models for fluorescence intensity fitting."""
    
    @staticmethod
    def point_source(r: np.ndarray, t: np.ndarray, 
                     D: float, N: float) -> np.ndarray:
        """
        Point source diffusion model (Gaussian solution).
        
        I(r, t) = N / (4π D t) * exp(-r² / (4 D t))
        
        Args:
            r: Radial distances (pixels or µm)
            t: Time values (seconds)
            D: Diffusion coefficient
            N: Total released molecules
            
        Returns:
            Intensity values at (r, t)
        """
        # Ensure arrays and handle t=0
        r = np.atleast_1d(r)
        t = np.atleast_1d(t)
        
        # Handle broadcasting
        if r.ndim == 1 and t.ndim == 1:
            r = r[np.newaxis, :]  # (1, R)
            t = t[:, np.newaxis]  # (T, 1)
            
        # Avoid division by zero
        t_safe = np.maximum(t, 1e-10)
        
        intensity = (N / (4 * np.pi * D * t_safe)) * np.exp(-r**2 / (4 * D * t_safe))
        
        return intensity
    
    @staticmethod
    def circular_source_steady(r: np.ndarray, t: np.ndarray,
                                r_source: float, D: float,
                                S0: float, alpha: float) -> np.ndarray:
        """
        Circular source diffusion model with time-varying flux.
        
        Uses a continuous Gaussian source approximation to avoid discontinuities.
        The source is modeled as a Gaussian profile with effective width related to r_source.
        The intensity is the time convolution of the source flux S(t) with the diffusion kernel.
        
        S(t) = S0 * exp(-alpha * t)
        
        Args:
            r: Radial distances
            t: Time values
            r_source: Source radius (effective size)
            D: Diffusion coefficient
            S0: Initial source flux
            alpha: Decay rate of source
            
        Returns:
            Intensity values at (r, t)
        """
        r = np.atleast_1d(r).astype(np.float64)
        t = np.atleast_1d(t).astype(np.float64)
        
        # Ensure positive parameters
        r_source = max(r_source, 1e-3)
        D = max(D, 1e-6)
        
        # Effective width squared for the Gaussian source
        # Matching second moment of uniform disk: w^2 = R^2 / 2
        w2 = r_source**2 / 2.0
        
        intensity = np.zeros((len(t), len(r)))
        
        # Numerical convolution for each time point
        # I(r, t) = Integral_0^t [ S(tau) * G(r, t-tau) ] dtau
        # G(r, dt) = 1/(pi*(4D*dt + w2)) * exp(-r^2 / (4D*dt + w2))
        
        for i, ti in enumerate(t):
            if ti < 1e-6:
                continue
                
            # Create adaptive time grid for integration
            # More points near tau=ti (where kernel is sharpest) and tau=0
            if ti < 0.1:
                n_steps = 50
            elif ti < 1.0:
                n_steps = 100
            else:
                n_steps = 200
                
            # Logarithmic spacing for better resolution near t=0 and t=ti?
            # Linear is safer for general convolution
            taus = np.linspace(0, ti, n_steps)
            
            # Source flux at past times
            S_taus = S0 * np.exp(-alpha * taus)
            
            # Diffusion time intervals
            dt = ti - taus
            dt[dt < 1e-10] = 1e-10  # Avoid division by zero
            
            # Kernel width at current time
            # 4D*dt + w2
            sigma2_t = 4 * D * dt + w2
            
            # Pre-calculate spatial term
            # Shape: (n_steps, n_radii)
            # exp(-r^2 / sigma2)
            r2 = r**2
            # Broadcasting: (n_steps, 1) / (n_steps, 1) -> (n_steps, 1)
            norm_factor = 1.0 / (np.pi * sigma2_t)
            
            # Broadcasting: (1, n_radii) / (n_steps, 1) -> (n_steps, n_radii)
            exp_factor = np.exp(-r2[np.newaxis, :] / sigma2_t[:, np.newaxis])
            
            integrand = S_taus[:, np.newaxis] * norm_factor[:, np.newaxis] * exp_factor
            
            # Integrate over tau
            # Result shape: (n_radii,)
            intensity[i, :] = simpson(integrand, x=taus, axis=0)
            
        return intensity
    
    @staticmethod
    def circular_source_integral(r: float, t: float,
                                  r_source: float, D: float,
                                  S0: float, alpha: float) -> float:
        """
        Circular source model using numerical integration.
        More accurate but slower than the approximate method.
        
        Uses convolution of point source Green's function with disk source.
        
        Args:
            r: Radial distance (scalar)
            t: Time value (scalar)
            r_source: Source radius
            D: Diffusion coefficient
            S0: Initial flux
            alpha: Decay rate
            
        Returns:
            Intensity at (r, t)
        """
        if t < 1e-10:
            return 0.0
            
        def integrand(r_prime, theta_prime, t_prime):
            """Green's function convolution integrand."""
            # Position of source element
            x_prime = r_prime * np.cos(theta_prime)
            y_prime = r_prime * np.sin(theta_prime)
            
            # Distance from source element to observation point
            dist_sq = (r - x_prime)**2 + y_prime**2
            
            # Time-dependent source
            S_t = S0 * np.exp(-alpha * t_prime)
            
            # Green's function
            tau = t - t_prime
            if tau < 1e-10:
                return 0.0
                
            G = 1 / (4 * np.pi * D * tau) * np.exp(-dist_sq / (4 * D * tau))
            
            # Jacobian for polar coordinates
            return S_t * G * r_prime
            
        # Numerical integration (simplified: integrate over source disk and time)
        # This is computationally expensive, use sparingly
        from scipy.integrate import dblquad, quad
        
        def time_integrand(t_prime):
            def spatial_integrand(theta, r_p):
                return integrand(r_p, theta, t_prime)
            result, _ = dblquad(spatial_integrand, 0, r_source, 
                               lambda x: 0, lambda x: 2*np.pi,
                               epsabs=1e-6, epsrel=1e-4)
            return result
            
        try:
            result, _ = quad(time_integrand, 0, t, epsabs=1e-6, epsrel=1e-4)
            return result
        except Exception as e:
            logger.warning(f"Integration failed: {e}")
            return 0.0
    
    @staticmethod
    def model_vectorized(params: Tuple[float, float, float, float],
                         r: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Vectorized model function for optimization.
        
        Args:
            params: (r_source, D, S0, alpha)
            r: Radial distances (1D array)
            t: Time values (1D array)
            
        Returns:
            Flattened intensity array
        """
        r_source, D, S0, alpha = params
        
        # Ensure positive parameters
        r_source = max(r_source, 0.1)
        D = max(D, 1e-6)
        S0 = max(S0, 0.0)
        alpha = max(alpha, 1e-6)
        
        intensity = DiffusionModels.circular_source_steady(
            r, t, r_source, D, S0, alpha
        )
        
        return intensity.flatten()


class PointSourceFitter:
    """Helper class for fitting point source model to estimate initial parameters."""
    
    def __init__(self):
        self.D_estimates: list = []
        self.N_estimates: list = []
        
    def fit_single_time(self, r: np.ndarray, intensity: np.ndarray, 
                        t: float, r_min: float = 0) -> Tuple[float, float]:
        """
        Fit point source model to data at a single time point.
        
        Args:
            r: Radial distances
            intensity: Intensity values
            t: Time value
            r_min: Minimum radius to include in fit
            
        Returns:
            (D, N) - fitted diffusion coefficient and molecule count
        """
        from scipy.optimize import curve_fit
        
        # Filter by minimum radius
        mask = r >= r_min
        r_fit = r[mask]
        I_fit = intensity[mask]
        
        # Remove NaN values
        valid = ~np.isnan(I_fit)
        r_fit = r_fit[valid]
        I_fit = I_fit[valid]
        
        if len(r_fit) < 3:
            return (1.0, 1.0)
            
        def model(r, D, N):
            if t < 1e-10 or D < 1e-10:
                return np.zeros_like(r)
            return (N / (4 * np.pi * D * t)) * np.exp(-r**2 / (4 * D * t))
            
        try:
            # Initial guesses
            D0 = np.max(r_fit)**2 / (4 * t) if t > 0 else 1.0
            N0 = np.max(I_fit) * 4 * np.pi * D0 * t
            
            popt, _ = curve_fit(model, r_fit, I_fit, 
                               p0=[D0, N0],
                               bounds=([1e-6, 0], [np.inf, np.inf]),
                               maxfev=1000)
            return tuple(popt)
        except Exception as e:
            logger.warning(f"Point source fit failed at t={t}: {e}")
            return (1.0, 1.0)
            
    def estimate_effective_radius(self, r: np.ndarray, intensity: np.ndarray,
                                   t: float, 
                                   r_candidates: np.ndarray) -> Tuple[float, float, float]:
        """
        Estimate effective source radius by finding the smallest radius where point source model fits well.
        
        Args:
            r: Radial distances
            intensity: Intensity values
            t: Time value
            r_candidates: Candidate minimum radii to test
            
        Returns:
            (r_effective, D, N) - best effective radius and fitted parameters
        """
        # Store results: (r_min, r2, D, N)
        results = []
        
        for r_min in r_candidates:
            D, N = self.fit_single_time(r, intensity, t, r_min)
            
            # Calculate R² for this fit
            mask = r >= r_min
            r_fit = r[mask]
            I_fit = intensity[mask]
            valid = ~np.isnan(I_fit)
            
            # Need enough points for meaningful R²
            if valid.sum() < 5:
                continue
                
            r_fit = r_fit[valid]
            I_fit = I_fit[valid]
            
            r2 = -np.inf
            if t > 1e-10 and D > 1e-10:
                I_pred = (N / (4 * np.pi * D * t)) * np.exp(-r_fit**2 / (4 * D * t))
                ss_res = np.sum((I_fit - I_pred)**2)
                ss_tot = np.sum((I_fit - I_fit.mean())**2)
                
                if ss_tot > 1e-10:
                    r2 = 1 - ss_res / ss_tot
                else:
                    r2 = 0.0 # Constant signal, r2 undefined/0
            
            results.append((r_min, r2, D, N))
            
        if not results:
            # Fallback if no fits worked
            return r_candidates[0], 1.0, 1.0
            
        # Strategy: Find smallest r_min that gives a "good" fit (R² > 0.99)
        # This prevents R² from artificially increasing just by removing data
        results.sort(key=lambda x: x[0]) # Sort by radius ascending
        
        # 1. Look for first radius with excellent fit
        threshold = 0.99
        for res in results:
            if res[1] > threshold:
                return res[0], res[2], res[3]
                
        # 2. If no excellent fit, relax threshold slightly
        threshold = 0.95
        for res in results:
            if res[1] > threshold:
                return res[0], res[2], res[3]
        
        # 3. If still no good fit, pick the one with max R² (fallback to old behavior)
        best = max(results, key=lambda x: x[1])
        return best[0], best[2], best[3]

    def analyze_r_eff_evolution(self, times: np.ndarray, r_effs: np.ndarray) -> dict:
        """
        Analyze the time evolution of effective radius.
        
        Args:
            times: Array of time points
            r_effs: Array of corresponding effective radii
            
        Returns:
            Dictionary containing basic statistics
        """
        if len(r_effs) == 0:
            return {
                'median_r_eff': 0,
                'mean_r_eff': 0,
                'std_r_eff': 0
            }
            
        return {
            'median_r_eff': np.median(r_effs),
            'mean_r_eff': np.mean(r_effs),
            'std_r_eff': np.std(r_effs)
        }
