"""
Module to save sector overlay visualizations for verification of extraction positions.
"""

import os
import numpy as np
import cv2
import logging
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)


def save_sector_overlays(image_stack: np.ndarray, 
                         extractor,
                         output_folder: str,
                         image_source_name: str = "aligned") -> bool:
    """
    Save sector overlay visualizations for all frames to verify extraction positions.
    
    Args:
        image_stack: 3D array (T, H, W) - the stack being used for extraction
        extractor: IntensityExtractor instance with configured center and sector
        output_folder: Base output folder path
        image_source_name: Name to indicate source ("aligned" or "original")
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Create output directory
        overlay_dir = Path(output_folder) / f"sector_overlays_{image_source_name}"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        
        n_frames = image_stack.shape[0]
        logger.info(f"Saving sector overlays to: {overlay_dir}")
        
        # Calculate global intensity range across all frames for consistent visualization
        global_min = float(np.min(image_stack))
        global_max = float(np.max(image_stack))
        logger.info(f"Using global intensity range: [{global_min:.2f}, {global_max:.2f}]")
        
        for i in range(n_frames):
            frame = image_stack[i]
            
            # Create overlay with global intensity range
            overlay = create_sector_overlay(frame, extractor, 
                                           global_min=global_min, 
                                           global_max=global_max)
            
            # Save as PNG (using imencode to support Chinese paths)
            output_path = overlay_dir / f"frame_{i:04d}_{image_source_name}.png"
            is_success, im_buf_arr = cv2.imencode(".png", overlay)
            if is_success:
                im_buf_arr.tofile(str(output_path))
            else:
                logger.error(f"Failed to encode image for {output_path}")
            
            if (i + 1) % 5 == 0:
                logger.info(f"Saved overlay {i+1}/{n_frames}")
        
        logger.info(f"Successfully saved {n_frames} sector overlay images")
        return True
        
    except Exception as e:
        logger.exception(f"Failed to save sector overlays: {e}")
        return False


def create_sector_overlay(image: np.ndarray, extractor, 
                          global_min: Optional[float] = None,
                          global_max: Optional[float] = None) -> np.ndarray:
    """
    Create an RGB overlay image showing the sector and radial bins.
    
    Args:
        image: 2D grayscale image
        extractor: IntensityExtractor with configured parameters
        global_min: Global minimum intensity for consistent normalization (optional)
        global_max: Global maximum intensity for consistent normalization (optional)
        
    Returns:
        RGB image with sector overlay (BGR format for cv2.imwrite)
    """
    # Normalize image to 8-bit for display
    # Handle both uint8 and float32 input (float32 from brightness normalization)
    img_norm = image.astype(np.float32)
    
    # Clip any values that exceed valid range (can happen with brightness sync)
    img_norm = np.clip(img_norm, 0, None)
    
    # Use global intensity range if provided, otherwise use per-image range
    if global_min is not None and global_max is not None:
        img_min, img_max = global_min, global_max
    else:
        img_min, img_max = img_norm.min(), img_norm.max()
    
    if img_max > img_min:
        img_norm = ((img_norm - img_min) / (img_max - img_min) * 255)
        # Ensure proper clipping before uint8 conversion to avoid overflow artifacts
        img_norm = np.clip(img_norm, 0, 255).astype(np.uint8)
    else:
        img_norm = np.zeros_like(img_norm, dtype=np.uint8)
    
    # Convert to RGB (actually BGR for OpenCV)
    overlay = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2BGR)
    
    h, w = image.shape
    cx, cy = extractor.center
    max_r_px = extractor.max_radius_px
    
    # Create coordinate grids
    yy, xx = np.mgrid[0:h, 0:w]
    dx = xx - cx
    dy = yy - cy
    r = np.sqrt(dx**2 + dy**2)
    theta = np.degrees(np.arctan2(-dy, dx)) % 360
    
    # Create sector mask
    if extractor.sector_end_angle > extractor.sector_start_angle:
        sector_mask = (theta >= extractor.sector_start_angle) & (theta <= extractor.sector_end_angle)
    else:
        sector_mask = (theta >= extractor.sector_start_angle) | (theta <= extractor.sector_end_angle)
    
    radius_mask = r <= max_r_px
    valid_mask = sector_mask & radius_mask
    
    # Highlight sector region with very transparent green fill (matching UI style)
    overlay[valid_mask, 2] = overlay[valid_mask, 2]  # Keep red as is (BGR format)
    overlay[valid_mask, 1] = np.minimum(255, overlay[valid_mask, 1] + 30)  # Slight green tint
    overlay[valid_mask, 0] = overlay[valid_mask, 0]  # Keep blue as is
    
    # Draw center marker (small green dot)
    cx_int, cy_int = int(cx), int(cy)
    cv2.circle(overlay, (cx_int, cy_int), 3, (0, 255, 0), -1)
    
    # Draw sector boundary lines (green, thick)
    for angle in [extractor.sector_start_angle, extractor.sector_end_angle]:
        angle_rad = np.radians(angle)
        end_x = int(cx + max_r_px * np.cos(angle_rad))
        end_y = int(cy - max_r_px * np.sin(angle_rad))
        cv2.line(overlay, (cx_int, cy_int), (end_x, end_y), (0, 255, 0), 2)
    
    # Draw sector arc (green border)
    # Calculate arc points
    angles = np.linspace(np.radians(extractor.sector_start_angle), 
                         np.radians(extractor.sector_end_angle), 100)
    arc_points = []
    for a in angles:
        x = int(cx + max_r_px * np.cos(a))
        y = int(cy - max_r_px * np.sin(a))
        arc_points.append([x, y])
    
    if len(arc_points) > 1:
        arc_points = np.array(arc_points, dtype=np.int32)
        cv2.polylines(overlay, [arc_points], False, (0, 255, 0), 2)
    
    # Add text annotation
    text = f"Center: ({cx:.1f}, {cy:.1f})"
    cv2.putText(overlay, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (0, 255, 255), 2)
    text2 = f"Sector: {extractor.sector_start_angle:.0f}-{extractor.sector_end_angle:.0f}deg"
    cv2.putText(overlay, text2, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (0, 255, 255), 2)
    text3 = f"Max R: {extractor.max_radius_um:.1f}um ({max_r_px:.1f}px)"
    cv2.putText(overlay, text3, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (0, 255, 255), 2)
    
    return overlay
