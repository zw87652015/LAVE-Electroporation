import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
from typing import List, Dict, Any, Tuple
from scipy import stats
from .roi_manager import ROIManager

class ResultExporter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def export_csv(self, results: List[Dict[str, Any]], roi_manager: ROIManager, time_interval: float = 1.0):
        """
        Export measurements to CSV.
        Note: time_interval parameter is kept for backward compatibility but is now optional.
        Real timestamps are used if available.
        """
        csv_path = os.path.join(self.output_dir, 'measurements.csv')
        
        # Flatten results for CSV
        rows = []
        rois = roi_manager.get_all_rois()
        
        for frame_data in results:
            frame_idx = frame_data['frame_index']
            timestamp = frame_data.get('timestamp')
            elapsed_time = frame_data.get('elapsed_time')
            
            # Use real elapsed time if available, otherwise fall back to frame-based time
            if elapsed_time is not None:
                time_s = elapsed_time
            else:
                time_s = frame_idx * time_interval
            
            measurements = frame_data['measurements']
            
            for roi in rois:
                if roi.id in measurements:
                    m = measurements[roi.id]
                    row = {
                        'Frame': frame_idx,
                        'Time_s': time_s,
                        'Timestamp': timestamp.isoformat() if timestamp else '',
                        'ROI_ID': f"ROI_{roi.id}",
                        'Center_X': m['cx'],
                        'Center_Y': m['cy'],
                        'Radius': roi.radius,
                        'Mean_Intensity': m['mean'],
                        'Delta_Mean': m.get('delta_mean', 0.0),
                        'Integral_Intensity': m['integral'],
                        'Delta_Integral': m.get('delta_integral', 0.0),
                        'StdDev': m['std'],
                        'Pixel_Count': m['count'],
                        'Background': m.get('bg', 0.0),
                        'Alignment_DX': m['dx'],
                        'Alignment_DY': m['dy']
                    }
                    rows.append(row)
        
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False)
            return csv_path
        return None

    def calculate_initial_slope(self, results: List[Dict[str, Any]], roi_manager: ROIManager, 
                                  start_frame: int = 1, end_frame: int = 5) -> Dict[int, Dict[str, float]]:
        """
        Calculate linear fit slope using frames 2-6 (indices 1-5) for each ROI.
        This captures the initial rate of intensity change.
        
        Args:
            results: List of frame measurement results
            roi_manager: ROI manager with ROI definitions
            start_frame: Start frame index (default 1, i.e., 2nd frame)
            end_frame: End frame index inclusive (default 5, i.e., 6th frame)
            
        Returns:
            Dict mapping roi_id -> {'slope_mean': float, 'slope_integral': float, 
                                    'r_squared_mean': float, 'r_squared_integral': float}
        """
        rois = roi_manager.get_all_rois()
        slopes = {}
        
        # Check if we have enough frames
        if len(results) < end_frame + 1:
            # Not enough frames, use what we have (at least 2 points needed)
            end_frame = min(end_frame, len(results) - 1)
            if end_frame - start_frame < 1:
                return {}
        
        for roi in rois:
            times = []
            means = []
            integrals = []
            
            for i in range(start_frame, end_frame + 1):
                if i >= len(results):
                    break
                    
                frame_data = results[i]
                elapsed_time = frame_data.get('elapsed_time')
                if elapsed_time is None:
                    elapsed_time = float(i)  # Fallback to frame index
                
                measurements = frame_data['measurements']
                if roi.id in measurements:
                    m = measurements[roi.id]
                    if not np.isnan(m['mean']) and not np.isnan(m['integral']):
                        times.append(elapsed_time)
                        means.append(m['mean'])
                        integrals.append(m['integral'])
            
            # Need at least 2 points for linear fit
            if len(times) >= 2:
                times_arr = np.array(times)
                means_arr = np.array(means)
                integrals_arr = np.array(integrals)
                
                # Linear regression for mean intensity
                slope_mean, intercept_mean, r_mean, p_mean, se_mean = stats.linregress(times_arr, means_arr)
                
                # Linear regression for integral intensity
                slope_integral, intercept_integral, r_integral, p_integral, se_integral = stats.linregress(times_arr, integrals_arr)
                
                slopes[roi.id] = {
                    'slope_mean': float(slope_mean),
                    'slope_integral': float(slope_integral),
                    'r_squared_mean': float(r_mean ** 2),
                    'r_squared_integral': float(r_integral ** 2),
                    'n_points': len(times)
                }
            else:
                slopes[roi.id] = {
                    'slope_mean': np.nan,
                    'slope_integral': np.nan,
                    'r_squared_mean': np.nan,
                    'r_squared_integral': np.nan,
                    'n_points': len(times)
                }
        
        return slopes

    def export_slope_summary(self, results: List[Dict[str, Any]], roi_manager: ROIManager,
                              start_frame: int = 1, end_frame: int = 5) -> str:
        """
        Export linear fit slope summary to a separate CSV file.
        Uses frames 2-6 (indices 1-5) by default.
        
        Returns: Path to the exported CSV file
        """
        slopes = self.calculate_initial_slope(results, roi_manager, start_frame, end_frame)
        
        if not slopes:
            return None
        
        csv_path = os.path.join(self.output_dir, 'slope_summary.csv')
        
        rows = []
        rois = roi_manager.get_all_rois()
        for roi in rois:
            if roi.id in slopes:
                s = slopes[roi.id]
                rows.append({
                    'ROI_ID': f"ROI_{roi.id}",
                    'Center_X': roi.center_x,
                    'Center_Y': roi.center_y,
                    'Radius': roi.radius,
                    'Slope_Mean_Intensity': s['slope_mean'],
                    'Slope_Integral_Intensity': s['slope_integral'],
                    'R_Squared_Mean': s['r_squared_mean'],
                    'R_Squared_Integral': s['r_squared_integral'],
                    'Fit_Points': s['n_points'],
                    'Fit_Frames': f"{start_frame + 1}-{end_frame + 1}"  # Human-readable (1-indexed)
                })
        
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False)
            return csv_path
        return None

    def export_plots(self, results: List[Dict[str, Any]], roi_manager: ROIManager, time_interval: float = 1.0):
        """
        Generate plots for Mean and Integral Intensity.
        Note: time_interval parameter is kept for backward compatibility but is now optional.
        Real timestamps are used if available.
        """
        if not results:
            return

        # Prepare data - use real elapsed time if available
        frames = [d['frame_index'] for d in results]
        
        # Check if we have real timestamps
        has_timestamps = results[0].get('elapsed_time') is not None
        if has_timestamps:
            times = [d.get('elapsed_time', 0.0) for d in results]
        else:
            times = [f * time_interval for f in frames]
        
        rois = roi_manager.get_all_rois()
        
        # Mean Intensity Plot
        plt.figure(figsize=(12, 6))
        for roi in rois:
            means = []
            for d in results:
                if roi.id in d['measurements']:
                    means.append(d['measurements'][roi.id]['mean'])
                else:
                    means.append(np.nan)
            
            plt.plot(times, means, label=f"ROI {roi.id}", color=roi.color, marker='.', markersize=4)
            
        plt.title("Mean Intensity vs Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Mean Intensity")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'mean_intensity.png'), dpi=300)
        plt.savefig(os.path.join(self.output_dir, 'mean_intensity.pdf'))
        plt.close()

        # Integral Intensity Plot
        plt.figure(figsize=(12, 6))
        for roi in rois:
            integrals = []
            for d in results:
                if roi.id in d['measurements']:
                    integrals.append(d['measurements'][roi.id]['integral'])
                else:
                    integrals.append(np.nan)
            
            plt.plot(times, integrals, label=f"ROI {roi.id}", color=roi.color, marker='.', markersize=4)
            
        plt.title("Integral Intensity vs Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Integral Intensity")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'integral_intensity.png'), dpi=300)
        plt.savefig(os.path.join(self.output_dir, 'integral_intensity.pdf'))
        plt.close()

        # Delta Mean Intensity Plot
        plt.figure(figsize=(12, 6))
        for roi in rois:
            delta_means = []
            for d in results:
                if roi.id in d['measurements']:
                    delta_means.append(d['measurements'][roi.id].get('delta_mean', np.nan))
                else:
                    delta_means.append(np.nan)
            
            plt.plot(times, delta_means, label=f"ROI {roi.id}", color=roi.color, marker='.', markersize=4)
            
        plt.title("Delta Mean Intensity (vs Frame 0)")
        plt.xlabel("Time (s)")
        plt.ylabel("Delta Mean Intensity")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'delta_mean_intensity.png'), dpi=300)
        plt.savefig(os.path.join(self.output_dir, 'delta_mean_intensity.pdf'))
        plt.close()

        # Delta Integral Intensity Plot
        plt.figure(figsize=(12, 6))
        for roi in rois:
            delta_integrals = []
            for d in results:
                if roi.id in d['measurements']:
                    delta_integrals.append(d['measurements'][roi.id].get('delta_integral', np.nan))
                else:
                    delta_integrals.append(np.nan)
            
            plt.plot(times, delta_integrals, label=f"ROI {roi.id}", color=roi.color, marker='.', markersize=4)
            
        plt.title("Delta Integral Intensity (vs Frame 0)")
        plt.xlabel("Time (s)")
        plt.ylabel("Delta Integral Intensity")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'delta_integral_intensity.png'), dpi=300)
        plt.savefig(os.path.join(self.output_dir, 'delta_integral_intensity.pdf'))
        plt.close()

    def export_thumbnails(self, loader, aligner, roi_manager, enable_alignment=True, progress_callback=None):
        """
        Generate thumbnails with ROI overlays.
        If enable_alignment is True: image is aligned (shifted) so ROIs stay at original positions.
        If enable_alignment is False: raw image is shown with ROIs at their original positions.
        """
        thumb_dir = os.path.join(self.output_dir, 'thumbnails')
        if not os.path.exists(thumb_dir):
            os.makedirs(thumb_dir)
            
        rois = roi_manager.get_all_rois()
        total = loader.get_total_frames()
        
        for i in range(total):
            frame = loader.get_frame(i)
            if frame is None:
                continue
            
            # Apply alignment to the image if enabled
            if enable_alignment:
                # Shift image so features align with reference
                # This makes ROIs appear at fixed positions, demonstrating alignment is working
                aligned_frame = aligner.apply_alignment(frame, i)
            else:
                # Use raw unaligned image
                aligned_frame = frame
            
            # Normalize to 8-bit for display
            # Robust normalization: 1% - 99% percentile
            p1, p99 = np.percentile(aligned_frame, (1, 99))
            if p99 > p1:
                norm = np.clip((aligned_frame - p1) / (p99 - p1), 0, 1) * 255
            else:
                norm = aligned_frame  # Fallback
            
            img_rgb = cv2.cvtColor(norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)
            
            # Get alignment offset for display info
            dx, dy = aligner.get_offset(i)
            
            # Draw ROIs at their ORIGINAL positions (since image is now aligned)
            for roi in rois:
                cx = int(roi.center_x)
                cy = int(roi.center_y)
                r = int(roi.radius)
                
                # Parse hex color to BGR
                hex_color = roi.color.lstrip('#')
                rgb = tuple(int(hex_color[j:j+2], 16) for j in (0, 2, 4))
                bgr = (rgb[2], rgb[1], rgb[0])
                
                # Draw circle
                cv2.circle(img_rgb, (cx, cy), r, bgr, 2)
                # Draw label
                cv2.putText(img_rgb, str(roi.id), (cx - 10, cy - r - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1)
            
            # Add alignment info text at top-left corner
            info_text = f"Frame {i} | Align: dx={dx:.1f}, dy={dy:.1f}"
            cv2.putText(img_rgb, info_text, (10, 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            # Add shadow for readability
            cv2.putText(img_rgb, info_text, (11, 21), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(img_rgb, info_text, (10, 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                            
            # Save
            cv2.imwrite(os.path.join(thumb_dir, f"frame_{i:04d}.png"), img_rgb)
            
            if progress_callback:
                progress_callback(i + 1, total)
