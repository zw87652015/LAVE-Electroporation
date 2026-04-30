import numpy as np
from typing import List, Dict, Optional, Any
from .image_loader import ImageLoader
from .image_aligner import ImageAligner
from .roi_manager import ROIManager, ROI

class MeasurementEngine:
    def __init__(self, loader: ImageLoader, aligner: ImageAligner, roi_manager: ROIManager):
        self.loader = loader
        self.aligner = aligner
        self.roi_manager = roi_manager
        self.background_subtraction = False
        self.enable_alignment = True  # Enable/disable alignment in measurements
        
    def measure_frame(self, frame_index: int, background_subtraction: bool = False, bg_annulus_width: float = 0.5) -> Dict[str, Any]:
        """
        Measure all ROIs in a single frame.
        If enable_alignment is True, ROI positions are adjusted by the alignment offset.
        If enable_alignment is False, ROI positions remain at their original coordinates.
        """
        frame = self.loader.get_frame(frame_index)
        if frame is None:
            return {}
            
        results = {}
        rois = self.roi_manager.get_all_rois()
        
        # Get alignment offset for this frame (only use if alignment is enabled)
        if self.enable_alignment:
            dx, dy = self.aligner.get_offset(frame_index)
        else:
            dx, dy = 0.0, 0.0
        
        # Create grid for mask generation (could be optimized to only ROI bounding box)
        h, w = frame.shape
        y_grid, x_grid = np.ogrid[:h, :w]
        
        for roi in rois:
            # Adjust ROI center based on alignment (if enabled)
            # If frame shifted by (dx, dy) relative to ref, feature at (x,y) in ref is at (x+dx, y+dy) in current
            cx = roi.center_x + dx
            cy = roi.center_y + dy
            
            # Generate mask
            # distance squared
            dist_sq = (x_grid - cx)**2 + (y_grid - cy)**2
            mask = dist_sq <= roi.radius**2
            
            # Check if ROI is fully within image (optional, or just measure what's there)
            # Mask might be empty if ROI moved out of frame
            roi_pixels = frame[mask]
            
            if roi_pixels.size == 0:
                results[roi.id] = {
                    'mean': np.nan,
                    'integral': np.nan,
                    'std': np.nan,
                    'count': 0,
                    'dx': dx,
                    'dy': dy,
                    'cx': cx,
                    'cy': cy
                }
                continue
                
            mean_val = np.mean(roi_pixels)
            integral_val = np.sum(roi_pixels)
            std_val = np.std(roi_pixels)
            count = roi_pixels.size
            
            # Background subtraction
            bg_val = 0.0
            if background_subtraction:
                # Annulus: from radius to radius * (1 + width)
                outer_radius = roi.radius * (1.0 + bg_annulus_width)
                bg_mask = (dist_sq > roi.radius**2) & (dist_sq <= outer_radius**2)
                bg_pixels = frame[bg_mask]
                
                if bg_pixels.size > 0:
                    bg_val = np.median(bg_pixels)
                    # Correct mean and integral
                    # Mean corrected = Mean raw - BG
                    # Integral corrected = Sum(pixel - BG) = Sum(pixel) - Count * BG
                    mean_val = mean_val - bg_val
                    integral_val = integral_val - (count * bg_val)
            
            results[roi.id] = {
                'mean': float(mean_val),
                'integral': float(integral_val),
                'std': float(std_val),
                'count': int(count),
                'bg': float(bg_val),
                'dx': float(dx),
                'dy': float(dy),
                'cx': float(cx),
                'cy': float(cy)
            }
            
        return results

    def process_all_frames(self, progress_callback=None) -> List[Dict[str, Any]]:
        """
        Process all frames and return a list of results (one dict per frame, containing roi_id -> metrics).
        """
        all_results = []
        total_frames = self.loader.get_total_frames()
        
        # Store initial frame measurements for delta calculation
        initial_measurements = {}
        
        for i in range(total_frames):
            frame_results = self.measure_frame(i, background_subtraction=self.background_subtraction)
            
            # Calculate deltas relative to first frame (frame 0)
            if i == 0:
                initial_measurements = frame_results
                # Set deltas to 0 for first frame
                for roi_id, metrics in frame_results.items():
                    metrics['delta_mean'] = 0.0
                    metrics['delta_integral'] = 0.0
            else:
                for roi_id, metrics in frame_results.items():
                    if roi_id in initial_measurements:
                        init_metrics = initial_measurements[roi_id]
                        # Calculate deltas
                        if not np.isnan(metrics['mean']) and not np.isnan(init_metrics['mean']):
                            metrics['delta_mean'] = metrics['mean'] - init_metrics['mean']
                        else:
                            metrics['delta_mean'] = np.nan
                            
                        if not np.isnan(metrics['integral']) and not np.isnan(init_metrics['integral']):
                            metrics['delta_integral'] = metrics['integral'] - init_metrics['integral']
                        else:
                            metrics['delta_integral'] = np.nan
                    else:
                        metrics['delta_mean'] = np.nan
                        metrics['delta_integral'] = np.nan
            
            # Get timestamp and elapsed time
            timestamp = self.loader.get_timestamp(i)
            elapsed_time = self.loader.get_elapsed_time(i)
            
            # Add metadata about frame
            frame_data = {
                'frame_index': i,
                'filename': self.loader.get_filename(i),
                'timestamp': timestamp,
                'elapsed_time': elapsed_time,
                'measurements': frame_results
            }
            all_results.append(frame_data)
            
            if progress_callback:
                progress_callback(i + 1, total_frames)
                
        return all_results
