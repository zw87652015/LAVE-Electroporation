"""
Image alignment module for diffusion model fitting.
Implements feature-based alignment with RANSAC outlier rejection to handle
static cells, changing fluorescence patterns, and floating dust particles.
"""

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
    - 'feature_ransac': Feature-based with RANSAC (best for moving artifacts/dust)
    """
    
    ALGORITHMS = ['phase', 'ecc', 'crosscorr', 'feature_ransac']
    
    # Guardrails for noisy frames
    ECC_MIN_CC = 0.3
    MAX_JUMP_PX = 100.0
    MAX_FRAME_MOTION_PX = 5.0
    
    # Feature detection parameters
    FEATURE_MAX_FEATURES = 500
    FEATURE_RATIO_TEST = 0.75
    FEATURE_MIN_MATCHES = 10
    RANSAC_THRESHOLD = 3.0
    RANSAC_MIN_INLIER_RATIO = 0.5
    
    def __init__(self, algorithm: str = 'ecc'):
        self.offsets: Dict[int, Tuple[float, float]] = {}
        self.reference_frame: Optional[np.ndarray] = None
        self.reference_index: int = 0
        self.algorithm = algorithm if algorithm in self.ALGORITHMS else 'ecc'
        self.downsample_factor: int = 1
        self.enable_motion_constraint: bool = False
        
        # Feature detector (ORB - fast, patent-free, rotation invariant)
        self.feature_detector = cv2.ORB_create(nfeatures=self.FEATURE_MAX_FEATURES)
        self.feature_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        # Reference frame features
        self.ref_keypoints = None
        self.ref_descriptors = None
        
        # Statistics
        self.alignment_stats: Dict[int, Dict] = {}
        
    def set_downsample(self, factor: int):
        if factor in (1, 2):
            self.downsample_factor = factor
            
    def set_motion_constraint(self, enabled: bool, max_motion_px: float = 5.0):
        self.enable_motion_constraint = enabled
        if max_motion_px > 0:
            ImageAligner.MAX_FRAME_MOTION_PX = max_motion_px
            
    def set_algorithm(self, algorithm: str):
        if algorithm in self.ALGORITHMS:
            self.algorithm = algorithm
            logger.info(f"Alignment algorithm set to: {algorithm}")
            
    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        img = frame.astype(np.float32)
        if self.downsample_factor == 2:
            h, w = img.shape[:2]
            img = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        return img
    
    def _preprocess_for_features(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess dim fluorescence images for feature detection.
        Uses CLAHE to enhance contrast and reveal static plate features.
        """
        # Convert to 8-bit
        img = frame.astype(np.float32)
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
        else:
            img = np.zeros_like(img, dtype=np.uint8)
        
        # Apply CLAHE to enhance dim features
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        
        # Slight Gaussian blur to reduce noise
        img = cv2.GaussianBlur(img, (3, 3), 0.5)
        
        return img
        
    def set_reference_frame(self, frame: np.ndarray, index: int):
        """Set the reference frame for alignment."""
        self.reference_frame = self._preprocess(frame)
        self.reference_index = index
        self.offsets = {index: (0.0, 0.0)}
        
        # Extract features from reference frame if using feature-based alignment
        if self.algorithm == 'feature_ransac':
            ref_preprocessed = self._preprocess_for_features(self.reference_frame)
            self.ref_keypoints, self.ref_descriptors = self.feature_detector.detectAndCompute(
                ref_preprocessed, None
            )
            logger.info(f"Reference frame features: {len(self.ref_keypoints) if self.ref_keypoints else 0} keypoints")
            
    def calculate_offset(self, frame: np.ndarray, index: int) -> Tuple[float, float, float]:
        """
        Calculate offset of frame relative to reference frame.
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
            elif self.algorithm == 'feature_ransac':
                dx, dy, resp = self._align_feature_ransac(current, index)
            else:
                dx, dy, resp = self._align_feature_ransac(current, index)
            
            # Apply motion constraint
            dx, dy, was_constrained = self._apply_motion_constraint(dx, dy, index)
            if was_constrained:
                self.offsets[index] = (dx, dy)
            
            return dx, dy, resp
            
        except Exception as e:
            logger.exception(f"Alignment failed for frame {index} ({self.algorithm})")
            self.offsets[index] = (0.0, 0.0)
            return 0.0, 0.0, 0.0
    
    def _apply_motion_constraint(self, dx: float, dy: float, index: int) -> Tuple[float, float, bool]:
        """Apply motion constraint between adjacent frames."""
        if not self.enable_motion_constraint:
            return dx, dy, False
        
        prev_index = index - 1
        if prev_index not in self.offsets:
            return dx, dy, False
        
        prev_dx, prev_dy = self.offsets[prev_index]
        motion_x = abs(dx - prev_dx)
        motion_y = abs(dy - prev_dy)
        
        if motion_x > self.MAX_FRAME_MOTION_PX or motion_y > self.MAX_FRAME_MOTION_PX:
            logger.warning(
                f"Frame {index}: Motion constraint violated (dx={motion_x:.2f}, dy={motion_y:.2f} > "
                f"±{self.MAX_FRAME_MOTION_PX}px). Using previous position."
            )
            return prev_dx, prev_dy, True
        
        return dx, dy, False
    
    def _align_feature_ransac(self, current: np.ndarray, index: int) -> Tuple[float, float, float]:
        """
        Feature-based alignment with RANSAC outlier rejection.
        Best for images with moving artifacts (dust) and changing fluorescence.
        """
        if self.ref_keypoints is None or self.ref_descriptors is None:
            logger.warning(f"Frame {index}: No reference features, falling back to cross-correlation")
            return self._align_cross_correlation(current, index)
        
        # Preprocess current frame for feature detection
        cur_preprocessed = self._preprocess_for_features(current)
        
        # Detect features in current frame
        cur_keypoints, cur_descriptors = self.feature_detector.detectAndCompute(cur_preprocessed, None)
        
        if cur_keypoints is None or len(cur_keypoints) < self.FEATURE_MIN_MATCHES:
            logger.warning(f"Frame {index}: Too few features ({len(cur_keypoints) if cur_keypoints else 0}), "
                          f"falling back to cross-correlation")
            return self._align_cross_correlation(current, index)
        
        # Match features using Hamming distance
        matches = self.feature_matcher.knnMatch(self.ref_descriptors, cur_descriptors, k=2)
        
        # Apply ratio test (Lowe's ratio)
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.FEATURE_RATIO_TEST * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < self.FEATURE_MIN_MATCHES:
            logger.warning(f"Frame {index}: Too few good matches ({len(good_matches)}), "
                          f"falling back to cross-correlation")
            return self._align_cross_correlation(current, index)
        
        # Extract matched point coordinates
        ref_pts = np.float32([self.ref_keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        cur_pts = np.float32([cur_keypoints[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Estimate affine transform with RANSAC
        M, inliers = cv2.estimateAffinePartial2D(
            ref_pts, cur_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.RANSAC_THRESHOLD,
            maxIters=2000,
            confidence=0.99
        )
        
        if M is None or inliers is None:
            logger.warning(f"Frame {index}: RANSAC failed, falling back to cross-correlation")
            return self._align_cross_correlation(current, index)
        
        # Check inlier ratio
        inlier_count = np.sum(inliers)
        inlier_ratio = inlier_count / len(good_matches)
        
        if inlier_ratio < self.RANSAC_MIN_INLIER_RATIO:
            logger.warning(f"Frame {index}: Low inlier ratio ({inlier_ratio:.2f}), "
                          f"falling back to cross-correlation")
            return self._align_cross_correlation(current, index)
        
        # Extract translation from affine matrix
        dx = float(M[0, 2]) * float(self.downsample_factor)
        dy = float(M[1, 2]) * float(self.downsample_factor)
        
        # Check for reasonable transform magnitude
        shift_magnitude = np.sqrt(dx**2 + dy**2)
        if shift_magnitude > self.MAX_JUMP_PX:
            logger.warning(f"Frame {index}: Unreasonable shift magnitude ({shift_magnitude:.2f}px), "
                          f"falling back to cross-correlation")
            return self._align_cross_correlation(current, index)
        
        # Store statistics
        self.alignment_stats[index] = {
            'total_matches': len(good_matches),
            'inliers': inlier_count,
            'inlier_ratio': inlier_ratio,
            'shift_magnitude': shift_magnitude,
            'method': 'feature_ransac'
        }
        
        self.offsets[index] = (dx, dy)
        confidence = inlier_ratio
        
        logger.debug(f"Frame {index}: Feature alignment - {inlier_count}/{len(good_matches)} inliers, "
                    f"shift=({dx:.2f}, {dy:.2f})px")
        
        return dx, dy, confidence
    
    def _align_phase_correlation(self, current: np.ndarray, index: int) -> Tuple[float, float, float]:
        """Phase correlation - fast but sensitive to noise."""
        (dx_ds, dy_ds), response = cv2.phaseCorrelate(self.reference_frame, current)
        dx = float(dx_ds) * float(self.downsample_factor)
        dy = float(dy_ds) * float(self.downsample_factor)
        self.offsets[index] = (dx, dy)
        self.alignment_stats[index] = {'method': 'phase', 'response': float(response)}
        return dx, dy, response
    
    def _align_ecc(self, current: np.ndarray, index: int) -> Tuple[float, float, float]:
        """Enhanced Correlation Coefficient - robust to illumination changes."""
        ref_norm = cv2.normalize(self.reference_frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cur_norm = cv2.normalize(current, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        warp_mode = cv2.MOTION_TRANSLATION
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        
        prev_dx_full, prev_dy_full = self.offsets.get(index - 1, (0.0, 0.0))
        prev_dx = float(prev_dx_full) / float(self.downsample_factor)
        prev_dy = float(prev_dy_full) / float(self.downsample_factor)
        warp_matrix[0, 2] = prev_dx
        warp_matrix[1, 2] = prev_dy
        
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1000, 1e-6)
        
        try:
            cc, warp_matrix = cv2.findTransformECC(ref_norm, cur_norm, warp_matrix, warp_mode, criteria)
            dx_ds = float(warp_matrix[0, 2])
            dy_ds = float(warp_matrix[1, 2])
            dx = dx_ds * float(self.downsample_factor)
            dy = dy_ds * float(self.downsample_factor)
            
            jump = max(abs(dx - float(prev_dx_full)), abs(dy - float(prev_dy_full)))
            if (cc < self.ECC_MIN_CC) or (jump > self.MAX_JUMP_PX):
                return self._align_cross_correlation(current, index)
            
            self.offsets[index] = (dx, dy)
            self.alignment_stats[index] = {'method': 'ecc', 'cc': float(cc)}
            return dx, dy, float(cc)
            
        except cv2.error:
            return self._align_cross_correlation(current, index)
    
    def _align_cross_correlation(self, current: np.ndarray, index: int) -> Tuple[float, float, float]:
        """Normalized cross-correlation - good for noisy/dim images."""
        ref_smooth = cv2.GaussianBlur(self.reference_frame, (0, 0), 2.0)
        cur_smooth = cv2.GaussianBlur(current, (0, 0), 2.0)
        
        ref_norm = (ref_smooth - ref_smooth.mean()) / (ref_smooth.std() + 1e-8)
        cur_norm = (cur_smooth - cur_smooth.mean()) / (cur_smooth.std() + 1e-8)
        
        f_ref = np.fft.fft2(ref_norm)
        f_cur = np.fft.fft2(cur_norm)
        cross_power = f_ref * np.conj(f_cur)
        cross_corr = np.fft.ifft2(cross_power)
        cross_corr = np.abs(cross_corr)
        
        max_idx = np.unravel_index(np.argmax(cross_corr), cross_corr.shape)
        h, w = cross_corr.shape
        
        dy = max_idx[0] if max_idx[0] < h // 2 else max_idx[0] - h
        dx = max_idx[1] if max_idx[1] < w // 2 else max_idx[1] - w
        
        dx, dy = self._subpixel_refine(cross_corr, max_idx, dx, dy)
        
        response = cross_corr[max_idx]
        dx_full = float(dx) * float(self.downsample_factor)
        dy_full = float(dy) * float(self.downsample_factor)
        self.offsets[index] = (dx_full, dy_full)
        self.alignment_stats[index] = {'method': 'crosscorr', 'response': float(response)}
        return dx_full, dy_full, float(response)
    
    def _subpixel_refine(self, corr: np.ndarray, peak: Tuple[int, int], dx: int, dy: int) -> Tuple[float, float]:
        """Subpixel refinement using parabolic interpolation."""
        h, w = corr.shape
        y, x = peak
        
        if 0 < x < w - 1:
            denom = 2 * corr[y, x] - corr[y, x-1] - corr[y, x+1]
            if abs(denom) > 1e-8:
                dx_sub = (corr[y, x-1] - corr[y, x+1]) / (2 * denom)
                dx = dx + dx_sub
        
        if 0 < y < h - 1:
            denom = 2 * corr[y, x] - corr[y-1, x] - corr[y+1, x]
            if abs(denom) > 1e-8:
                dy_sub = (corr[y-1, x] - corr[y+1, x]) / (2 * denom)
                dy = dy + dy_sub
        
        return dx, dy
    
    def get_offset(self, index: int) -> Tuple[float, float]:
        """Get the calculated offset for a specific frame."""
        return self.offsets.get(index, (0.0, 0.0))
    
    def get_alignment_stats(self, index: int) -> Dict:
        """Get alignment statistics for a specific frame."""
        return self.alignment_stats.get(index, {})
    
    def apply_alignment(self, frame: np.ndarray, index: int) -> np.ndarray:
        """Apply alignment shift to frame, returning the aligned image."""
        dx, dy = self.get_offset(index)
        if dx == 0.0 and dy == 0.0:
            return frame
        
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        h, w = frame.shape[:2]
        aligned = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return aligned
    
    def align_stack(self, image_stack: np.ndarray, reference_index: int = 0, 
                    progress_callback=None) -> np.ndarray:
        """
        Align an entire image stack.
        
        Args:
            image_stack: 3D array (T, H, W)
            reference_index: Index of reference frame
            progress_callback: Optional callback(current, total)
            
        Returns:
            Aligned image stack
        """
        n_frames = image_stack.shape[0]
        aligned_stack = np.zeros_like(image_stack)
        
        # Set reference frame
        self.set_reference_frame(image_stack[reference_index], reference_index)
        aligned_stack[reference_index] = image_stack[reference_index]
        
        # Align all frames
        for i in range(n_frames):
            if i == reference_index:
                if progress_callback:
                    progress_callback(i + 1, n_frames)
                continue
            
            self.calculate_offset(image_stack[i], i)
            aligned_stack[i] = self.apply_alignment(image_stack[i], i)
            
            if progress_callback:
                progress_callback(i + 1, n_frames)
        
        logger.info(f"Stack alignment complete: {n_frames} frames aligned to reference frame {reference_index}")
        return aligned_stack
    
    def get_alignment_summary(self) -> str:
        """Get a summary of alignment statistics."""
        if not self.alignment_stats:
            return "No alignment performed yet."
        
        methods = {}
        for stats in self.alignment_stats.values():
            method = stats.get('method', 'unknown')
            methods[method] = methods.get(method, 0) + 1
        
        summary = f"Alignment Summary:\n"
        summary += f"  Algorithm: {self.algorithm}\n"
        summary += f"  Total frames: {len(self.offsets)}\n"
        summary += f"  Methods used:\n"
        for method, count in methods.items():
            summary += f"    {method}: {count} frames\n"
        
        if self.algorithm == 'feature_ransac':
            inlier_ratios = [s.get('inlier_ratio', 0) for s in self.alignment_stats.values() 
                           if 'inlier_ratio' in s]
            if inlier_ratios:
                summary += f"  Mean inlier ratio: {np.mean(inlier_ratios):.3f}\n"
        
        return summary
    
    def clear(self):
        """Clear all alignment data."""
        self.offsets = {}
        self.reference_frame = None
        self.reference_index = 0
        self.ref_keypoints = None
        self.ref_descriptors = None
        self.alignment_stats = {}
