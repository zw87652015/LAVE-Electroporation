"""
Image loading and preprocessing module for diffusion model fitting.
Handles TIFF time-series loading and ARW timestamp extraction.
"""

import os
import sys
import numpy as np
import tifffile
import cv2
from datetime import datetime
from typing import Optional, Tuple, List
import logging

# Import shooting_time utility from shared_utils
_shared_utils_path = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'shared_utils'))
if _shared_utils_path not in sys.path:
    sys.path.insert(0, _shared_utils_path)
from shooting_time import get_best_shooting_datetime

from image_aligner import ImageAligner

logger = logging.getLogger(__name__)


class ImageLoader:
    """Load and preprocess time-series fluorescence images."""
    
    def __init__(self):
        self.image_stack: Optional[np.ndarray] = None  # (T, H, W)
        self.aligned_stack: Optional[np.ndarray] = None  # (T, H, W) - aligned version
        self.timestamps: List[float] = []  # Elapsed time in seconds
        self.file_paths: List[str] = []
        self.pixel_size_um: float = 1.0  # Microns per pixel
        self.aligner: Optional[ImageAligner] = None
        self.alignment_enabled: bool = False
        
    def load_tiff_stack(self, file_path: str) -> np.ndarray:
        """
        Load a multi-frame TIFF file as 3D array (T, H, W).
        
        Args:
            file_path: Path to TIFF file
            
        Returns:
            3D numpy array with shape (T, H, W)
        """
        logger.info(f"Loading TIFF stack from: {file_path}")
        
        with tifffile.TiffFile(file_path) as tif:
            self.image_stack = tif.asarray()
            
        # Ensure 3D array
        if self.image_stack.ndim == 2:
            self.image_stack = self.image_stack[np.newaxis, :, :]
        elif self.image_stack.ndim == 4:
            # Convert RGB to grayscale if needed
            self.image_stack = np.mean(self.image_stack, axis=-1).astype(self.image_stack.dtype)
            
        logger.info(f"Loaded stack shape: {self.image_stack.shape}")
        return self.image_stack
    
    def load_image_folder(self, folder_path: str, pattern: str = "*.tif") -> np.ndarray:
        """
        Load multiple TIFF files from a folder as time series.
        
        Args:
            folder_path: Path to folder containing TIFF files
            pattern: Glob pattern for file matching
            
        Returns:
            3D numpy array with shape (T, H, W)
        """
        import glob
        
        file_paths = sorted(glob.glob(os.path.join(folder_path, pattern)))
        if not file_paths:
            # Try other extensions
            for ext in ["*.tiff", "*.TIF", "*.TIFF"]:
                file_paths = sorted(glob.glob(os.path.join(folder_path, ext)))
                if file_paths:
                    break
                    
        if not file_paths:
            raise FileNotFoundError(f"No TIFF files found in {folder_path}")
            
        self.file_paths = file_paths
        logger.info(f"Found {len(file_paths)} TIFF files")
        
        # Load first image to get dimensions
        first_img = tifffile.imread(file_paths[0])
        if first_img.ndim == 3:
            first_img = np.mean(first_img, axis=-1)
            
        h, w = first_img.shape
        n_frames = len(file_paths)
        
        # Pre-allocate array
        self.image_stack = np.zeros((n_frames, h, w), dtype=np.float32)
        self.image_stack[0] = first_img
        
        for i, fp in enumerate(file_paths[1:], 1):
            img = tifffile.imread(fp)
            if img.ndim == 3:
                img = np.mean(img, axis=-1)
            self.image_stack[i] = img
            
        logger.info(f"Loaded stack shape: {self.image_stack.shape}")
        return self.image_stack
    
    def extract_arw_timestamps(self, arw_folder: str) -> List[float]:
        """
        Extract timestamps from ARW files matching the TIFF filenames.
        Uses exiftool for accurate shooting time extraction with fallback to modification time.
        
        Args:
            arw_folder: Folder containing ARW files
            
        Returns:
            List of elapsed times in seconds
        """
        if not self.file_paths:
            logger.warning("No file paths stored, using sequential timestamps")
            return self._generate_sequential_timestamps()
            
        timestamps = []
        base_time = None
        
        for tiff_path in self.file_paths:
            # Find matching ARW file
            base_name = os.path.splitext(os.path.basename(tiff_path))[0]
            
            # Possible ARW file name patterns
            possible_arw_names = [
                f"{base_name}.ARW",
                f"{base_name}.arw",
            ]
            
            # If TIFF filename contains suffix (like _RAWcomposite), try removing it
            if '_' in base_name:
                clean_name = base_name.split('_')[0]
                possible_arw_names.extend([
                    f"{clean_name}.ARW",
                    f"{clean_name}.arw",
                ])
            elif '-' in base_name:
                clean_name = base_name.split('-')[0]
                possible_arw_names.extend([
                    f"{clean_name}.ARW",
                    f"{clean_name}.arw",
                ])
            
            # Find ARW file
            arw_path = None
            for arw_name in possible_arw_names:
                candidate_path = os.path.join(arw_folder, arw_name)
                if os.path.exists(candidate_path):
                    arw_path = candidate_path
                    break
            
            if arw_path is not None:
                try:
                    # Use shooting_time utility to extract timestamp (exiftool preferred, fallback to mtime)
                    arw_datetime = get_best_shooting_datetime(arw_path)
                    arw_timestamp = arw_datetime.timestamp()
                    
                    if base_time is None:
                        base_time = arw_timestamp
                        timestamps.append(0.0)
                        logger.info(f"Base time set from: {os.path.basename(arw_path)} -> {arw_datetime}")
                    else:
                        elapsed = arw_timestamp - base_time
                        timestamps.append(elapsed)
                    
                    logger.info(f"Found ARW: {os.path.basename(arw_path)} -> t={timestamps[-1]:.3f}s")
                    
                except Exception as e:
                    logger.warning(f"Error reading ARW {arw_path}: {e}")
                    timestamps.append(len(timestamps) * 1.0)
            else:
                logger.warning(f"No ARW found for {base_name}, tried: {possible_arw_names}")
                timestamps.append(len(timestamps) * 1.0)
                
        self.timestamps = timestamps
        logger.info(f"Extracted {len(timestamps)} timestamps, range: 0.0 to {max(timestamps):.3f}s")
        return timestamps
    
    def _generate_sequential_timestamps(self, interval: float = 1.0) -> List[float]:
        """Generate sequential timestamps with given interval."""
        if self.image_stack is None:
            return []
        n_frames = self.image_stack.shape[0]
        self.timestamps = [i * interval for i in range(n_frames)]
        return self.timestamps
    
    def set_pixel_size(self, pixel_size_um: float):
        """Set the pixel size in microns."""
        self.pixel_size_um = pixel_size_um
        logger.info(f"Pixel size set to {pixel_size_um} µm/pixel")
        
    def um_to_pixels(self, um: float) -> float:
        """Convert microns to pixels."""
        return um / self.pixel_size_um
    
    def pixels_to_um(self, pixels: float) -> float:
        """Convert pixels to microns."""
        return pixels * self.pixel_size_um
    
    def get_frame(self, index: int, use_aligned: bool = None) -> np.ndarray:
        """
        Get a single frame from the stack.
        
        Args:
            index: Frame index
            use_aligned: If True, return aligned frame. If None, use self.alignment_enabled
            
        Returns:
            Frame as 2D array
        """
        if self.image_stack is None:
            raise ValueError("No image stack loaded")
        
        if use_aligned is None:
            use_aligned = self.alignment_enabled
        
        if use_aligned and self.aligned_stack is not None:
            return self.aligned_stack[index]
        return self.image_stack[index]
    
    def get_frame_count(self) -> int:
        """Get the number of frames in the stack."""
        if self.image_stack is None:
            return 0
        return self.image_stack.shape[0]
    
    def enable_alignment(self, algorithm: str = 'feature_ransac'):
        """
        Enable alignment for the loaded image stack.
        
        Args:
            algorithm: Alignment algorithm ('phase', 'ecc', 'crosscorr', 'feature_ransac')
        """
        if self.aligner is None:
            self.aligner = ImageAligner(algorithm=algorithm)
        else:
            self.aligner.set_algorithm(algorithm)
        self.alignment_enabled = True
        logger.info(f"Alignment enabled with algorithm: {algorithm}")
    
    def disable_alignment(self):
        """Disable alignment and use original images."""
        self.alignment_enabled = False
        logger.info("Alignment disabled")
    
    def run_alignment(self, reference_index: int = 0, progress_callback=None) -> bool:
        """
        Run alignment on the loaded image stack.
        
        Args:
            reference_index: Index of reference frame
            progress_callback: Optional callback(current, total)
            
        Returns:
            True if alignment succeeded, False otherwise
        """
        if self.image_stack is None:
            logger.error("No image stack loaded")
            return False
        
        if self.aligner is None:
            self.enable_alignment()
        
        try:
            logger.info(f"Starting alignment with reference frame {reference_index}")
            self.aligned_stack = self.aligner.align_stack(
                self.image_stack, 
                reference_index=reference_index,
                progress_callback=progress_callback
            )
            logger.info("Alignment completed successfully")
            logger.info(self.aligner.get_alignment_summary())
            return True
            
        except Exception as e:
            logger.exception(f"Alignment failed: {e}")
            self.aligned_stack = None
            return False
    
    def get_alignment_offset(self, index: int) -> Tuple[float, float]:
        """Get the alignment offset for a specific frame."""
        if self.aligner is None:
            return (0.0, 0.0)
        return self.aligner.get_offset(index)
    
    def get_alignment_stats(self, index: int) -> dict:
        """Get alignment statistics for a specific frame."""
        if self.aligner is None:
            return {}
        return self.aligner.get_alignment_stats(index)
    
    def clear_alignment(self):
        """Clear alignment data."""
        self.aligned_stack = None
        if self.aligner is not None:
            self.aligner.clear()
        logger.info("Alignment data cleared")
    
    def normalize_for_display(self, image: np.ndarray, 
                              contrast_min: float = 0.0,
                              contrast_max: float = 1.0) -> np.ndarray:
        """
        Normalize image for display with contrast adjustment.
        
        Args:
            image: Input image
            contrast_min: Minimum percentile for contrast
            contrast_max: Maximum percentile for contrast
            
        Returns:
            8-bit image for display
        """
        img = image.astype(np.float32)
        
        # Apply contrast percentiles
        p_low = np.percentile(img, contrast_min * 100)
        p_high = np.percentile(img, contrast_max * 100)
        
        if p_high > p_low:
            img = (img - p_low) / (p_high - p_low)
        else:
            img = img - img.min()
            if img.max() > 0:
                img = img / img.max()
                
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
        return img
