import numpy as np
import cv2
import logging
from typing import List, Tuple, Dict, Optional

logger = logging.getLogger(__name__)

class ImageAligner:
    """
    Image alignment with multiple algorithm choices:
    - 'phase': Phase correlation (fast, works well on high-contrast images)
    - 'ecc': Enhanced Correlation Coefficient (robust to noise, slower)
    - 'crosscorr': Normalized cross-correlation (good for noisy/dim images)
    """
    
    ALGORITHMS = ['phase', 'ecc', 'crosscorr']
    
    # Guardrails for noisy frames (ECC can occasionally converge to a wrong local optimum)
    ECC_MIN_CC = 0.3  # Relaxed: only reject truly bad convergence
    MAX_JUMP_PX = 100.0  # Relaxed: allow large motion, only reject absurd jumps
    
    # Motion constraint: max allowed shift between adjacent frames
    MAX_FRAME_MOTION_PX = 5.0  # Cells don't move more than ±5px between adjacent frames
    
    def __init__(self, algorithm: str = 'phase'):
        self.offsets: Dict[int, Tuple[float, float]] = {}  # frame_idx -> (dx, dy)
        self.reference_frame: Optional[np.ndarray] = None
        self.reference_index: int = 0
        self.algorithm = algorithm if algorithm in self.ALGORITHMS else 'phase'
        self.downsample_factor: int = 1
        self.enable_motion_constraint: bool = True  # Enable ±5px motion constraint

    def set_downsample(self, factor: int):
        if factor in (1, 2):
            self.downsample_factor = factor

    def set_motion_constraint(self, enabled: bool, max_motion_px: float = 5.0):
        """Enable/disable motion constraint between adjacent frames."""
        self.enable_motion_constraint = enabled
        if max_motion_px > 0:
            ImageAligner.MAX_FRAME_MOTION_PX = max_motion_px

    def _apply_motion_constraint(self, dx: float, dy: float, index: int) -> Tuple[float, float, bool]:
        """
        Apply motion constraint: if shift from previous frame exceeds ±MAX_FRAME_MOTION_PX,
        use the previous frame's offset instead.
        
        Returns: (constrained_dx, constrained_dy, was_constrained)
        """
        if not self.enable_motion_constraint:
            return dx, dy, False
        
        # Get previous frame's offset (for adjacent frame comparison)
        prev_index = index - 1
        if prev_index not in self.offsets:
            # No previous frame to compare, accept the offset
            return dx, dy, False
        
        prev_dx, prev_dy = self.offsets[prev_index]
        
        # Calculate motion from previous frame
        motion_x = abs(dx - prev_dx)
        motion_y = abs(dy - prev_dy)
        
        # Check if motion exceeds constraint
        if motion_x > self.MAX_FRAME_MOTION_PX or motion_y > self.MAX_FRAME_MOTION_PX:
            logger.warning(
                f"Frame {index}: Motion constraint violated (dx={motion_x:.2f}, dy={motion_y:.2f} > ±{self.MAX_FRAME_MOTION_PX}px). "
                f"Using previous position ({prev_dx:.2f}, {prev_dy:.2f}) instead of ({dx:.2f}, {dy:.2f})."
            )
            return prev_dx, prev_dy, True
        
        return dx, dy, False

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        img = frame.astype(np.float32)
        if self.downsample_factor == 2:
            h, w = img.shape[:2]
            img = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        return img
        
    def set_algorithm(self, algorithm: str):
        """Set alignment algorithm: 'phase', 'ecc', or 'crosscorr'"""
        if algorithm in self.ALGORITHMS:
            self.algorithm = algorithm
        
    def set_reference_frame(self, frame: np.ndarray, index: int):
        """Set the reference frame for alignment."""
        self.reference_frame = self._preprocess(frame)
        self.reference_index = index
        self.offsets = {index: (0.0, 0.0)}

    def calculate_offset(self, frame: np.ndarray, index: int) -> Tuple[float, float, float]:
        """
        Calculate offset of frame relative to reference frame.
        Applies motion constraint: if shift from previous frame exceeds ±5px,
        uses the previous frame's position instead.
        
        Returns: (dx, dy, response/confidence)
        """
        if self.reference_frame is None:
            raise ValueError("Reference frame not set.")
            
        current = self._preprocess(frame)
        
        try:
            if self.algorithm == 'phase':
                dx, dy, resp = self._align_phase_correlation(current, index)
            elif self.algorithm == 'ecc':
                dx, dy, resp = self._align_ecc(current, index)
            elif self.algorithm == 'crosscorr':
                dx, dy, resp = self._align_cross_correlation(current, index)
            else:
                dx, dy, resp = self._align_phase_correlation(current, index)
            
            # Apply motion constraint: reject large jumps between adjacent frames
            dx, dy, was_constrained = self._apply_motion_constraint(dx, dy, index)
            if was_constrained:
                # Update the stored offset with the constrained value
                self.offsets[index] = (dx, dy)
 
            return dx, dy, resp
        except Exception as e:
            logger.exception(f"Alignment failed for frame {index} ({self.algorithm})")
            self.offsets[index] = (0.0, 0.0)
            return 0.0, 0.0, 0.0
    
    def _align_phase_correlation(self, current: np.ndarray, index: int) -> Tuple[float, float, float]:
        """Phase correlation - fast but sensitive to noise."""
        (dx_ds, dy_ds), response = cv2.phaseCorrelate(self.reference_frame, current)
        dx = float(dx_ds) * float(self.downsample_factor)
        dy = float(dy_ds) * float(self.downsample_factor)
        self.offsets[index] = (dx, dy)
        return dx, dy, response
    
    def _align_ecc(self, current: np.ndarray, index: int) -> Tuple[float, float, float]:
        """
        Enhanced Correlation Coefficient - more robust to noise and illumination changes.
        Uses iterative optimization.
        """
        # Normalize images for better ECC performance
        ref_norm = cv2.normalize(self.reference_frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cur_norm = cv2.normalize(current, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        # Define motion model (translation only)
        warp_mode = cv2.MOTION_TRANSLATION
        warp_matrix = np.eye(2, 3, dtype=np.float32)
 
        # Warm start from previous frame to reduce chance of converging to wrong local optimum
        prev_dx_full, prev_dy_full = self.offsets.get(index - 1, (0.0, 0.0))
        prev_dx = float(prev_dx_full) / float(self.downsample_factor)
        prev_dy = float(prev_dy_full) / float(self.downsample_factor)
        warp_matrix[0, 2] = prev_dx
        warp_matrix[1, 2] = prev_dy
        
        # ECC parameters
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1000, 1e-6)
        
        try:
            cc, warp_matrix = cv2.findTransformECC(ref_norm, cur_norm, warp_matrix, warp_mode, criteria)
            dx_ds = float(warp_matrix[0, 2])
            dy_ds = float(warp_matrix[1, 2])
            dx = dx_ds * float(self.downsample_factor)
            dy = dy_ds * float(self.downsample_factor)
 
            # Outlier rejection: if ECC converges to a bad solution, fall back.
            jump = max(abs(dx - float(prev_dx_full)), abs(dy - float(prev_dy_full)))
            if (cc < self.ECC_MIN_CC) or (jump > self.MAX_JUMP_PX):
                return self._align_cross_correlation(current, index)
 
            self.offsets[index] = (dx, dy)
            return dx, dy, float(cc)
        except cv2.error:
            # ECC failed to converge, fall back
            return self._align_cross_correlation(current, index)
    
    def _align_cross_correlation(self, current: np.ndarray, index: int) -> Tuple[float, float, float]:
        """
        Normalized cross-correlation with Gaussian smoothing.
        Best for noisy/dim fluorescence images.
        """
        # Apply Gaussian smoothing to reduce noise impact
        ref_smooth = cv2.GaussianBlur(self.reference_frame, (0, 0), 2.0)
        cur_smooth = cv2.GaussianBlur(current, (0, 0), 2.0)
        
        # Normalize
        ref_norm = (ref_smooth - ref_smooth.mean()) / (ref_smooth.std() + 1e-8)
        cur_norm = (cur_smooth - cur_smooth.mean()) / (cur_smooth.std() + 1e-8)
        
        # Compute cross-correlation using FFT
        f_ref = np.fft.fft2(ref_norm)
        f_cur = np.fft.fft2(cur_norm)
        cross_power = f_ref * np.conj(f_cur)
        cross_corr = np.fft.ifft2(cross_power)
        cross_corr = np.abs(cross_corr)
        
        # Find peak
        max_idx = np.unravel_index(np.argmax(cross_corr), cross_corr.shape)
        h, w = cross_corr.shape
        
        # Convert to signed offset
        dy = max_idx[0] if max_idx[0] < h // 2 else max_idx[0] - h
        dx = max_idx[1] if max_idx[1] < w // 2 else max_idx[1] - w
        
        # Subpixel refinement using parabolic fit
        dx, dy = self._subpixel_refine(cross_corr, max_idx, dx, dy)
        
        response = cross_corr[max_idx]
        dx_full = float(dx) * float(self.downsample_factor)
        dy_full = float(dy) * float(self.downsample_factor)
        self.offsets[index] = (dx_full, dy_full)
        return dx_full, dy_full, float(response)
    
    def _subpixel_refine(self, corr: np.ndarray, peak: Tuple[int, int], dx: int, dy: int) -> Tuple[float, float]:
        """Subpixel refinement using parabolic interpolation."""
        h, w = corr.shape
        y, x = peak
        
        # Refine x
        if 0 < x < w - 1:
            denom = 2 * corr[y, x] - corr[y, x-1] - corr[y, x+1]
            if abs(denom) > 1e-8:
                dx_sub = (corr[y, x-1] - corr[y, x+1]) / (2 * denom)
                dx = dx + dx_sub
        
        # Refine y
        if 0 < y < h - 1:
            denom = 2 * corr[y, x] - corr[y-1, x] - corr[y+1, x]
            if abs(denom) > 1e-8:
                dy_sub = (corr[y-1, x] - corr[y+1, x]) / (2 * denom)
                dy = dy + dy_sub
        
        return dx, dy

    def get_offset(self, index: int) -> Tuple[float, float]:
        return self.offsets.get(index, (0.0, 0.0))
        
    def get_shifted_coordinates(self, x: float, y: float, frame_index: int) -> Tuple[float, float]:
        """
        Adjust coordinates (e.g. ROI center) based on frame alignment.
        If frame shifted by (dx, dy), the feature at (x, y) in ref frame
        is now at (x - dx, y - dy) in current frame?
        
        Wait, if phaseCorrelate returns (dx, dy) such that Ref(x,y) ~ Current(x+dx, y+dy)
        Then the feature in Current is at (x+dx, y+dy).
        
        Let's verify sign convention of cv2.phaseCorrelate.
        It detects translation between two images.
        If src2 is shifted by (tx, ty) relative to src1: src2(x,y) = src1(x-tx, y-ty)
        cv2.phaseCorrelate(src1, src2) returns (tx, ty).
        So the feature at (x,y) in src1 is at (x+tx, y+ty) in src2.
        
        Yes. So we ADD the offset to the ROI coordinates to find it in the current frame.
        """
        dx, dy = self.get_offset(frame_index)
        return x + dx, y + dy

    def apply_alignment(self, frame: np.ndarray, index: int) -> np.ndarray:
        """
        Apply alignment shift to frame, returning the aligned image.
        """
        dx, dy = self.get_offset(index)
        if dx == 0.0 and dy == 0.0:
            return frame
        
        # Create translation matrix
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        h, w = frame.shape[:2]
        aligned = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return aligned

    def clear(self):
        self.offsets = {}
        self.reference_frame = None
        self.reference_index = 0
