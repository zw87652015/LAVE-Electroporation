"""
Radial intensity extraction module.
Extracts I(r, t) from fluorescence images using sector/annular binning.
"""

import numpy as np
from typing import Tuple, Optional, List
import logging
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)


def gaussian_2d(xy, A, x0, y0, sigma_x, sigma_y, theta, offset):
    """
    2D Elliptical Gaussian function.
    """
    x, y = xy
    a = (np.cos(theta)**2)/(2*sigma_x**2) + (np.sin(theta)**2)/(2*sigma_y**2)
    b = -(np.sin(2*theta))/(4*sigma_x**2) + (np.sin(2*theta))/(4*sigma_y**2)
    c = (np.sin(theta)**2)/(2*sigma_x**2) + (np.cos(theta)**2)/(2*sigma_y**2)
    
    g = offset + A * np.exp( - (a*((x-x0)**2) + 2*b*(x-x0)*(y-y0) + c*((y-y0)**2)) )
    return g.ravel()


class IntensityExtractor:
    """Extract radial intensity profiles from fluorescence images."""
    
    DEFAULT_PIXEL_SIZE = 0.2569  # µm/px
    
    def __init__(self):
        self.center: Tuple[float, float] = (0, 0)  # (x, y) in pixels
        self.sector_start_angle: float = 0.0  # degrees
        self.sector_end_angle: float = 360.0  # degrees
        self.max_radius_um: float = 25.0  # µm (not pixels)
        self.n_radial_bins: int = 50
        self.pixel_size: float = self.DEFAULT_PIXEL_SIZE  # µm/px
    
    def set_pixel_size(self, pixel_size_um_per_px: float):
        """Set the pixel size for unit conversion."""
        self.pixel_size = pixel_size_um_per_px
        logger.info(f"Pixel size set to {pixel_size_um_per_px:.4f} µm/px")
        
    def set_center(self, x: float, y: float):
        """Set the center point for radial analysis."""
        self.center = (x, y)
        logger.info(f"Center set to ({x:.2f}, {y:.2f})")
        
    def set_sector(self, start_angle: float, end_angle: float, max_radius_um: float):
        """
        Set the sector parameters for intensity extraction.
        
        Args:
            start_angle: Starting angle in degrees (0 = right, 90 = up)
            end_angle: Ending angle in degrees
            max_radius_um: Maximum radius in µm
        """
        self.sector_start_angle = start_angle
        self.sector_end_angle = end_angle
        self.max_radius_um = max_radius_um
        logger.info(f"Sector: {start_angle}° to {end_angle}°, max_r = {max_radius_um} µm")
    
    @property
    def max_radius_px(self) -> float:
        """Get max radius in pixels."""
        return self.max_radius_um / self.pixel_size
    
    def um_to_px(self, um: float) -> float:
        """Convert µm to pixels."""
        return um / self.pixel_size
    
    def px_to_um(self, px: float) -> float:
        """Convert pixels to µm."""
        return px * self.pixel_size
        
    def find_max_intensity_center(self, image: np.ndarray, 
                                   roi: Tuple[int, int, int, int],
                                   source_radius_px: float) -> Tuple[float, float]:
        """
        Find the center that maximizes average intensity within a circular mask.
        
        Args:
            image: 2D image array
            roi: (x, y, width, height) of the search region
            source_radius_px: Radius of the circular mask in pixels
            
        Returns:
            (x, y) coordinates of the optimal center
        """
        x, y, w, h = roi
        
        # Create coordinate grids for the ROI
        yy, xx = np.ogrid[y:y+h, x:x+w]
        
        best_center = (x + w/2, y + h/2)
        best_intensity = 0.0
        
        # Search grid within ROI
        step = max(1, int(source_radius_px / 4))
        
        for cy in range(y + int(source_radius_px), y + h - int(source_radius_px), step):
            for cx in range(x + int(source_radius_px), x + w - int(source_radius_px), step):
                # Create circular mask
                dist_sq = (xx - cx)**2 + (yy - cy)**2
                mask = dist_sq <= source_radius_px**2
                
                if mask.sum() > 0:
                    mean_intensity = image[y:y+h, x:x+w][mask].mean()
                    if mean_intensity > best_intensity:
                        best_intensity = mean_intensity
                        best_center = (float(cx), float(cy))
        
        # Refine with sub-pixel search
        cx, cy = best_center
        for _ in range(3):
            for dcx in np.linspace(-step, step, 5):
                for dcy in np.linspace(-step, step, 5):
                    new_cx, new_cy = cx + dcx, cy + dcy
                    if (new_cx < x + source_radius_px or new_cx > x + w - source_radius_px or
                        new_cy < y + source_radius_px or new_cy > y + h - source_radius_px):
                        continue
                        
                    dist_sq = (xx - new_cx)**2 + (yy - new_cy)**2
                    mask = dist_sq <= source_radius_px**2
                    
                    if mask.sum() > 0:
                        mean_intensity = image[y:y+h, x:x+w][mask].mean()
                        if mean_intensity > best_intensity:
                            best_intensity = mean_intensity
                            best_center = (new_cx, new_cy)
            cx, cy = best_center
            step = step / 2
            
        self.center = best_center
        logger.info(f"Found optimal center at ({best_center[0]:.2f}, {best_center[1]:.2f}), "
                   f"mean intensity = {best_intensity:.2f}")
        return best_center
    
    def fit_gaussian_center(self, image: np.ndarray, 
                           roi: Tuple[int, int, int, int]) -> Tuple[Tuple[float, float], dict]:
        """
        Fit a 2D Gaussian to the image within the ROI to find the center.
        
        Args:
            image: 2D image array
            roi: (x, y, width, height)
            
        Returns:
            ((x0, y0), fit_params_dict)
        """
        x, y, w, h = roi
        # Extract ROI data
        roi_img = image[y:y+h, x:x+w]
        
        # Create coordinate grid
        xx, yy = np.meshgrid(np.arange(x, x+w), np.arange(y, y+h))
        
        # Initial guesses
        A_init = roi_img.max() - roi_img.min()
        offset_init = roi_img.min()
        # Use center of mass or max location for initial x0, y0
        max_loc = np.unravel_index(np.argmax(roi_img), roi_img.shape)
        x0_init = x + max_loc[1]
        y0_init = y + max_loc[0]
        sigma_init = min(w, h) / 4.0
        theta_init = 0
        
        p0 = [A_init, x0_init, y0_init, sigma_init, sigma_init, theta_init, offset_init]
        
        # Bounds
        bounds = (
            [0, x, y, 0.1, 0.1, -np.pi, 0], # Lower
            [np.inf, x+w, y+h, w, h, np.pi, np.inf] # Upper
        )
        
        try:
            popt, pcov = curve_fit(gaussian_2d, (xx, yy), roi_img.ravel(), p0=p0, bounds=bounds)
            x0_fit, y0_fit = popt[1], popt[2]
            
            fit_params = {
                'A': popt[0],
                'x0': popt[1],
                'y0': popt[2],
                'sigma_x': popt[3],
                'sigma_y': popt[4],
                'theta': popt[5],
                'offset': popt[6],
                'success': True
            }
            logger.info(f"Gaussian fit successful: center=({x0_fit:.2f}, {y0_fit:.2f})")
            return (x0_fit, y0_fit), fit_params
            
        except RuntimeError:
            logger.warning("Gaussian fit failed")
            return (x0_init, y0_init), {'success': False}
    
    def extract_radial_profile(self, image: np.ndarray,
                                n_bins: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract radial intensity profile from a single image.
        
        Args:
            image: 2D image array
            n_bins: Number of radial bins (default: self.n_radial_bins)
            
        Returns:
            (radii, intensities) - center of each bin and mean intensity
        """
        if n_bins is None:
            n_bins = self.n_radial_bins
            
        h, w = image.shape
        cx, cy = self.center
        
        # Create coordinate grids
        yy, xx = np.mgrid[0:h, 0:w]
        
        # Calculate polar coordinates
        dx = xx - cx
        dy = yy - cy
        r = np.sqrt(dx**2 + dy**2)
        theta = np.degrees(np.arctan2(-dy, dx)) % 360  # 0=right, 90=up
        
        # Create sector mask
        if self.sector_end_angle > self.sector_start_angle:
            sector_mask = (theta >= self.sector_start_angle) & (theta <= self.sector_end_angle)
        else:
            # Handle wrap-around (e.g., 350° to 10°)
            sector_mask = (theta >= self.sector_start_angle) | (theta <= self.sector_end_angle)
            
        # Apply radius constraint (use max_radius_px for pixel-based operations)
        max_r_px = self.max_radius_px
        radius_mask = r <= max_r_px
        valid_mask = sector_mask & radius_mask
        
        # Bin edges in pixels, but return radii in µm
        bin_edges_px = np.linspace(0, max_r_px, n_bins + 1)
        bin_edges_um = bin_edges_px * self.pixel_size
        bin_centers_um = (bin_edges_um[:-1] + bin_edges_um[1:]) / 2
        
        # Calculate mean intensity in each bin
        intensities = np.zeros(n_bins)
        for i in range(n_bins):
            bin_mask = valid_mask & (r >= bin_edges_px[i]) & (r < bin_edges_px[i+1])
            if bin_mask.sum() > 0:
                intensities[i] = image[bin_mask].mean()
            else:
                intensities[i] = np.nan
        
        # Return radii in µm
        return bin_centers_um, intensities
    
    def extract_all_profiles(self, image_stack: np.ndarray,
                             timestamps: Optional[List[float]] = None,
                             n_bins: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract radial profiles from all frames in the stack.
        
        Args:
            image_stack: 3D array (T, H, W)
            timestamps: List of time values (default: frame indices)
            n_bins: Number of radial bins
            
        Returns:
            (radii, times, intensities) - 1D radii, 1D times, 2D intensity matrix (T, R)
        """
        n_frames = image_stack.shape[0]
        
        if timestamps is None:
            timestamps = np.arange(n_frames, dtype=np.float32)
        else:
            timestamps = np.array(timestamps, dtype=np.float32)
            
        if n_bins is None:
            n_bins = self.n_radial_bins
            
        # Extract first profile to get radii
        radii, _ = self.extract_radial_profile(image_stack[0], n_bins)
        
        # Pre-allocate intensity matrix
        intensities = np.zeros((n_frames, n_bins), dtype=np.float32)
        
        for t in range(n_frames):
            _, intensities[t] = self.extract_radial_profile(image_stack[t], n_bins)
            if (t + 1) % 10 == 0:
                logger.info(f"Extracted profile {t+1}/{n_frames}")
                
        return radii, timestamps, intensities
    
    def get_sector_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        """
        Generate a boolean mask for the current sector settings.
        
        Args:
            shape: (height, width) of the image
            
        Returns:
            2D boolean mask
        """
        h, w = shape
        cx, cy = self.center
        
        yy, xx = np.mgrid[0:h, 0:w]
        dx = xx - cx
        dy = yy - cy
        r = np.sqrt(dx**2 + dy**2)
        theta = np.degrees(np.arctan2(-dy, dx)) % 360
        
        if self.sector_end_angle > self.sector_start_angle:
            sector_mask = (theta >= self.sector_start_angle) & (theta <= self.sector_end_angle)
        else:
            sector_mask = (theta >= self.sector_start_angle) | (theta <= self.sector_end_angle)
            
        radius_mask = r <= self.max_radius
        return sector_mask & radius_mask
