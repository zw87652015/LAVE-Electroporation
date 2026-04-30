"""
Diffusion-Source Model Solver.
Implements the forward model (PDE solver) and inverse problem (parameter optimization)
for electroporation diffusion analysis.

Based on the governing equation:
∂I/∂t = D * (∂²I/∂r² + 1/r * ∂I/∂r) + S(r,t)

Where S(r,t) = J0 * exp(-t/τh) for r ≤ Rp, else 0
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from typing import Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DiffusionSourceSolver:
    """
    Solves the radial diffusion equation with a time-decaying source term.
    Uses finite difference method (Crank-Nicolson scheme) for stability.
    """
    
    def __init__(self, r_max: float = 25.0, n_r: int = 100):
        """
        Initialize solver.
        
        Args:
            r_max: Maximum radius (µm)
            n_r: Number of radial grid points
        """
        self.r_max = r_max
        self.n_r = n_r
        self.dr = r_max / (n_r - 1)
        self.r = np.linspace(0, r_max, n_r)
        
    def source_term(self, r: np.ndarray, t: float, 
                    R_p: float, J0: float, tau_h: float) -> np.ndarray:
        """
        Compute source term S(r, t).
        
        S(r,t) = J0 * exp(-t/τh) for r ≤ Rp, else 0
        """
        S = np.zeros_like(r)
        mask = r <= R_p
        S[mask] = J0 * np.exp(-t / tau_h)
        return S
    
    def solve_forward(self, times: np.ndarray, 
                      D: float, R_p: float, J0: float, tau_h: float,
                      method: str = 'crank_nicolson') -> np.ndarray:
        """
        Solve the forward problem: compute I(r, t) given parameters.
        
        Args:
            times: Array of time points
            D: Diffusion coefficient (µm²/s)
            R_p: Pore radius (µm)
            J0: Initial flux density
            tau_h: Healing time constant (s)
            method: 'explicit' or 'crank_nicolson'
            
        Returns:
            I_model: 2D array (n_times, n_r) of intensity values
        """
        n_t = len(times)
        I = np.zeros((n_t, self.n_r))
        
        # Initial condition: I(r, 0) = 0
        I_current = np.zeros(self.n_r)
        
        # Time stepping
        for i in range(1, n_t):
            dt = times[i] - times[i-1]
            if dt <= 0:
                I[i] = I_current.copy()
                continue
                
            t_mid = (times[i] + times[i-1]) / 2  # For source term evaluation
            
            if method == 'explicit':
                I_current = self._step_explicit(I_current, dt, D, R_p, J0, tau_h, t_mid)
            else:
                I_current = self._step_crank_nicolson(I_current, dt, D, R_p, J0, tau_h, t_mid)
            
            I[i] = I_current.copy()
            
        return I
    
    def _step_explicit(self, I: np.ndarray, dt: float, 
                       D: float, R_p: float, J0: float, tau_h: float, t: float) -> np.ndarray:
        """
        Explicit Euler time step.
        Stability requires: dt <= dr² / (2D)
        """
        dr = self.dr
        r = self.r
        n = self.n_r
        
        I_new = I.copy()
        
        # Interior points (i = 1 to n-2)
        for i in range(1, n - 1):
            d2I_dr2 = (I[i+1] - 2*I[i] + I[i-1]) / dr**2
            dI_dr = (I[i+1] - I[i-1]) / (2 * dr)
            
            if r[i] > 1e-10:
                laplacian = d2I_dr2 + dI_dr / r[i]
            else:
                # At r=0, use L'Hopital: 1/r * dI/dr -> d²I/dr²
                laplacian = 2 * d2I_dr2
            
            S = self.source_term(np.array([r[i]]), t, R_p, J0, tau_h)[0]
            I_new[i] = I[i] + dt * (D * laplacian + S)
        
        # Boundary at r=0: symmetry (dI/dr = 0)
        # Use ghost point: I[-1] = I[1], so d²I/dr² = 2*(I[1] - I[0])/dr²
        d2I_dr2_0 = 2 * (I[1] - I[0]) / dr**2
        S_0 = self.source_term(np.array([0.0]), t, R_p, J0, tau_h)[0]
        I_new[0] = I[0] + dt * (D * 2 * d2I_dr2_0 + S_0)
        
        # Boundary at r=r_max: zero flux (dI/dr = 0)
        I_new[-1] = I_new[-2]
        
        return I_new
    
    def _step_crank_nicolson(self, I: np.ndarray, dt: float,
                              D: float, R_p: float, J0: float, tau_h: float, t: float) -> np.ndarray:
        """
        Crank-Nicolson (implicit) time step for unconditional stability.
        """
        dr = self.dr
        r = self.r
        n = self.n_r
        
        # Build tridiagonal matrix for implicit solve
        # (I - 0.5*dt*L) * I_new = (I + 0.5*dt*L) * I_old + dt*S
        
        alpha = D * dt / (2 * dr**2)
        
        # Coefficients for interior points
        lower = np.zeros(n)
        main = np.zeros(n)
        upper = np.zeros(n)
        
        for i in range(1, n - 1):
            if r[i] > 1e-10:
                beta = D * dt / (4 * dr * r[i])
            else:
                beta = 0
            
            lower[i] = -alpha + beta
            main[i] = 1 + 2 * alpha
            upper[i] = -alpha - beta
        
        # Boundary at r=0: symmetry
        # d²I/dr² ≈ 2*(I[1] - I[0])/dr², and 1/r * dI/dr -> d²I/dr²
        # So Laplacian = 4*(I[1] - I[0])/dr² at r=0
        main[0] = 1 + 4 * alpha
        upper[0] = -4 * alpha
        
        # Boundary at r=r_max: zero flux (I[n-1] = I[n-2])
        main[-1] = 1
        lower[-1] = -1
        
        # Build sparse matrix A (left side)
        A = diags([lower[1:], main, upper[:-1]], [-1, 0, 1], format='csr')
        
        # Build right-hand side
        rhs = np.zeros(n)
        
        for i in range(1, n - 1):
            if r[i] > 1e-10:
                beta = D * dt / (4 * dr * r[i])
            else:
                beta = 0
            
            rhs[i] = (alpha - beta) * I[i-1] + (1 - 2*alpha) * I[i] + (alpha + beta) * I[i+1]
        
        # r=0 boundary
        rhs[0] = (1 - 4*alpha) * I[0] + 4*alpha * I[1]
        
        # r=r_max boundary (will be overwritten by BC)
        rhs[-1] = 0
        
        # Add source term
        S = self.source_term(r, t, R_p, J0, tau_h)
        rhs += dt * S
        
        # Solve
        I_new = spsolve(A, rhs)
        
        # Enforce non-negativity
        I_new = np.maximum(I_new, 0)
        
        return I_new


class DiffusionSourceFitter:
    """
    Fits the diffusion-source model to experimental data.
    Estimates parameters: D, R_p, J0, tau_h
    """
    
    def __init__(self, r_max: float = 25.0, n_r: int = 100):
        self.solver = DiffusionSourceSolver(r_max, n_r)
        self.fit_result = None
        
    def fit(self, radii_exp: np.ndarray, times_exp: np.ndarray, 
            I_exp: np.ndarray, initial_guess: Dict[str, float],
            bounds: Optional[Dict[str, Tuple[float, float]]] = None) -> Dict:
        """
        Fit model to experimental data.
        
        Args:
            radii_exp: Experimental radii (µm)
            times_exp: Experimental times (s)
            I_exp: Experimental intensity matrix (n_times, n_radii)
            initial_guess: Dict with keys 'D', 'R_p', 'J0', 'tau_h'
            bounds: Optional bounds for each parameter
            
        Returns:
            Dict with optimized parameters and fit statistics
        """
        # Default bounds (aligned with UI ranges in DiffusionSourceTab)
        if bounds is None:
            bounds = {
                'D': (0.01, 100.0),
                'R_p': (0.1, 50.0),
                'J0': (1e-6, 1e8),
                'tau_h': (1.0, 1000.0)
            }
        
        # Store experimental data for residual function
        self._radii_exp = radii_exp
        self._times_exp = times_exp
        # Sanitize experimental data to avoid NaN/Inf residuals
        self._I_exp = np.nan_to_num(I_exp, nan=0.0, posinf=1e6, neginf=-1e6)
        # Explicit finite check for experimental data
        if not np.all(np.isfinite(self._I_exp)):
            bad_idx = np.argwhere(~np.isfinite(self._I_exp))
            logger.error(f"Non-finite I_exp at indices (t_idx, r_idx): {bad_idx[:5]} ... total={len(bad_idx)}")
            raise ValueError("Experimental data contains non-finite values")
        
        # Bounds
        lb = [bounds['D'][0], bounds['R_p'][0], bounds['J0'][0], bounds['tau_h'][0]]
        ub = [bounds['D'][1], bounds['R_p'][1], bounds['J0'][1], bounds['tau_h'][1]]
        
        # Initial parameter vector (clamped into bounds to avoid least_squares error)
        p0 = [
            np.clip(initial_guess.get('D', 1.0), lb[0], ub[0]),
            np.clip(initial_guess.get('R_p', 2.0), lb[1], ub[1]),
            np.clip(initial_guess.get('J0', 100.0), lb[2], ub[2]),
            np.clip(initial_guess.get('tau_h', 50.0), lb[3], ub[3])
        ]
        
        logger.info(f"Starting optimization with initial guess: D={p0[0]:.3f}, R_p={p0[1]:.3f}, "
                   f"J0={p0[2]:.2e}, tau_h={p0[3]:.1f}")
        
        # Run optimization
        result = least_squares(
            self._residual_func,
            p0,
            bounds=(lb, ub),
            method='trf',
            verbose=1,
            max_nfev=200
        )
        
        D_opt, R_p_opt, J0_opt, tau_h_opt = result.x
        
        # Compute final model prediction
        I_model = self._compute_model(D_opt, R_p_opt, J0_opt, tau_h_opt)
        
        # Compute fit statistics
        residuals = I_exp.flatten() - I_model.flatten()
        SSR = np.sum(residuals**2)
        SST = np.sum((I_exp.flatten() - np.mean(I_exp))**2)
        R2 = 1 - SSR / SST if SST > 0 else 0
        RMSE = np.sqrt(np.mean(residuals**2))
        
        self.fit_result = {
            'D': D_opt,
            'R_p': R_p_opt,
            'J0': J0_opt,
            'tau_h': tau_h_opt,
            'R2': R2,
            'RMSE': RMSE,
            'SSR': SSR,
            'success': result.success,
            'message': result.message,
            'I_model': I_model,
            'pore_area': np.pi * R_p_opt**2
        }
        
        logger.info(f"Optimization complete: D={D_opt:.3f}, R_p={R_p_opt:.3f}, "
                   f"tau_h={tau_h_opt:.1f}, R²={R2:.4f}")
        
        return self.fit_result
    
    def _residual_func(self, params: np.ndarray) -> np.ndarray:
        """Compute residuals for optimization."""
        D, R_p, J0, tau_h = params
        I_model = self._compute_model(D, R_p, J0, tau_h)
        # Safeguard against non-finite model outputs
        if not np.all(np.isfinite(I_model)):
            bad_idx = np.argwhere(~np.isfinite(I_model))
            logger.warning(f"Non-finite I_model at (t_idx, r_idx): {bad_idx[:5]} ... total={len(bad_idx)}; "
                           f"params D={D:.4g}, Rp={R_p:.4g}, J0={J0:.4g}, tau_h={tau_h:.4g}")
            I_model = np.nan_to_num(I_model, nan=1e6, posinf=1e6, neginf=-1e6)
        residuals = self._I_exp.flatten() - I_model.flatten()
        if not np.all(np.isfinite(residuals)):
            bad_idx = np.argwhere(~np.isfinite(residuals))
            logger.error(f"Non-finite residuals at flat indices: {bad_idx[:5]} ... total={len(bad_idx)}; "
                         f"params D={D:.4g}, Rp={R_p:.4g}, J0={J0:.4g}, tau_h={tau_h:.4g}")
            residuals = np.nan_to_num(residuals, nan=1e6, posinf=1e6, neginf=-1e6)
        return residuals
    
    def _compute_model(self, D: float, R_p: float, J0: float, tau_h: float) -> np.ndarray:
        """Compute model prediction and interpolate to experimental grid."""
        # Solve on solver grid
        I_solver = self.solver.solve_forward(self._times_exp, D, R_p, J0, tau_h)
        # Replace any non-finite values to keep optimizer stable
        I_solver = np.nan_to_num(I_solver, nan=1e6, posinf=1e6, neginf=-1e6)
        
        # Interpolate to experimental radii
        I_model = np.zeros_like(self._I_exp)
        for i in range(len(self._times_exp)):
            I_model[i] = np.interp(self._radii_exp, self.solver.r, I_solver[i])
        
        return I_model
    
    def compute_flux_curve(self, times: np.ndarray, J0: float, tau_h: float) -> np.ndarray:
        """Compute the flux decay curve J(t) = J0 * exp(-t/tau_h)."""
        return J0 * np.exp(-times / tau_h)
