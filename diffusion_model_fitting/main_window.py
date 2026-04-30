"""
Main PyQt6 window for diffusion model fitting application.
Provides tabbed interface for data extraction and model fitting.
"""

import sys
import os
import numpy as np
from PyQt6.QtWidgets import (QMainWindow, QApplication, QWidget, QVBoxLayout, 
                              QHBoxLayout, QTabWidget, QPushButton, QLabel,
                              QSpinBox, QDoubleSpinBox, QGroupBox, QFormLayout,
                              QFileDialog, QMessageBox, QProgressBar, QTextEdit,
                              QSplitter, QSlider, QComboBox, QCheckBox, QStatusBar,
                              QScrollArea, QGridLayout, QLineEdit)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QColor
import matplotlib
matplotlib.use('Qt5Agg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import logging

# Clear font cache and configure fonts for Arial with µ/² support
try:
    fm._load_fontmanager(try_read_cache=False)
except:
    pass

# Configure matplotlib fonts: Arial for main text, fallback ensures µ/² render
matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'mathtext.default': 'regular'  # Use regular font for math text
})

from image_loader import ImageLoader
from intensity_extractor import IntensityExtractor
from fitting_engine import FittingEngine, FittingResult
from roi_tools import ImageCanvas
from visualization import ResultVisualizer, PlotWidget
from data_export import DataExporter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataExtractionTab(QWidget):
    """Tab for experimental data extraction."""
    
    data_extracted = pyqtSignal(np.ndarray, np.ndarray, np.ndarray)  # radii, times, intensities
    roi_mean_extracted = pyqtSignal(np.ndarray, np.ndarray, float)  # times, mean_intensity, radius_um
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.loader = ImageLoader()
        self.extractor = IntensityExtractor()
        self.current_frame_idx = 0
        self._last_center = None
        self._bg_roi = None  # (x, y, w, h)
        self._bg_intensity_per_frame = None  # Array of background intensities
        
        self._init_ui()
        
    def _init_ui(self):
        layout = QHBoxLayout(self)
        
        # Left panel: Image display
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        self.canvas = ImageCanvas()
        self.canvas.mouse_moved.connect(self._on_mouse_move)
        self.canvas.roi_created.connect(self._on_roi_created)
        self.canvas.center_selected.connect(self._on_center_selected)
        left_layout.addWidget(self.canvas, 1)
        
        # Frame slider
        frame_layout = QHBoxLayout()
        frame_layout.addWidget(QLabel("Frame:"))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.valueChanged.connect(self._on_frame_changed)
        frame_layout.addWidget(self.frame_slider, 1)
        self.frame_label = QLabel("0/0")
        frame_layout.addWidget(self.frame_label)
        left_layout.addLayout(frame_layout)
        
        # Status bar
        self.coord_label = QLabel("X: 0, Y: 0, I: 0")
        left_layout.addWidget(self.coord_label)
        
        # Right panel: Controls (wrapped in scroll area)
        right_panel_content = QWidget()
        right_layout = QVBoxLayout(right_panel_content)
        
        # Load section
        load_group = QGroupBox("1. Load Images")
        load_layout = QVBoxLayout(load_group)
        
        self.btn_load_stack = QPushButton("Load TIFF Stack")
        self.btn_load_stack.clicked.connect(self._load_tiff_stack)
        load_layout.addWidget(self.btn_load_stack)
        
        self.btn_load_folder = QPushButton("Load Image Folder")
        self.btn_load_folder.clicked.connect(self._load_folder)
        load_layout.addWidget(self.btn_load_folder)
        
        self.btn_load_timestamps = QPushButton("Load ARW Timestamps")
        self.btn_load_timestamps.clicked.connect(self._load_timestamps)
        load_layout.addWidget(self.btn_load_timestamps)
        
        # Pixel size - preset 0.2569 µm/px
        pixel_layout = QFormLayout()
        self.pixel_size_spin = QDoubleSpinBox()
        self.pixel_size_spin.setRange(0.001, 100.0)
        self.pixel_size_spin.setDecimals(4)
        self.pixel_size_spin.setValue(0.2569)  # Preset value
        self.pixel_size_spin.setSuffix(" µm/px")
        self.pixel_size_spin.valueChanged.connect(
            lambda v: self.loader.set_pixel_size(v)
        )
        pixel_layout.addRow("Pixel Size:", self.pixel_size_spin)
        load_layout.addLayout(pixel_layout)
        
        # Set default pixel size on loader
        self.loader.set_pixel_size(0.2569)
        
        right_layout.addWidget(load_group)
        
        # Alignment section
        align_group = QGroupBox("2. Image Alignment (Optional)")
        align_layout = QVBoxLayout(align_group)
        
        self.align_check = QCheckBox("Enable Image Alignment")
        self.align_check.setChecked(False)
        self.align_check.toggled.connect(self._on_alignment_toggled)
        align_layout.addWidget(self.align_check)
        
        # Algorithm selection
        algo_layout = QHBoxLayout()
        algo_layout.addWidget(QLabel("Algorithm:"))
        self.align_algo_combo = QComboBox()
        self.align_algo_combo.addItems([
            "ECC (Recommended - Robust)",
            "Feature+RANSAC (Dust Robust)",
            "Cross-Corr (Dark Images)",
            "Phase Corr (Fast)"
        ])
        self.align_algo_combo.setCurrentIndex(1)
        self.align_algo_combo.setToolTip(
            "ECC: Recommended for dim fluorescence images, most robust\n"
            "Feature+RANSAC: Suitable for images with floating dust but stable features\n"
            "Cross-Corr: Suitable for dim but static scenes\n"
            "Phase Corr: Fast but sensitive to noise"
        )
        algo_layout.addWidget(self.align_algo_combo)
        align_layout.addLayout(algo_layout)
        
        # Reference frame
        ref_layout = QHBoxLayout()
        ref_layout.addWidget(QLabel("Reference Frame:"))
        self.ref_frame_spin = QSpinBox()
        self.ref_frame_spin.setRange(0, 0)
        self.ref_frame_spin.setValue(0)
        ref_layout.addWidget(self.ref_frame_spin)
        align_layout.addLayout(ref_layout)
        
        self.btn_run_alignment = QPushButton("Run Alignment")
        self.btn_run_alignment.clicked.connect(self._run_alignment)
        self.btn_run_alignment.setEnabled(False)
        align_layout.addWidget(self.btn_run_alignment)
        
        self.align_status_label = QLabel("Status: Not Aligned")
        self.align_status_label.setStyleSheet("color: gray;")
        align_layout.addWidget(self.align_status_label)
        
        self.align_preview_check = QCheckBox("Show Aligned Images")
        self.align_preview_check.setChecked(False)
        self.align_preview_check.setEnabled(False)
        self.align_preview_check.toggled.connect(self._on_alignment_preview_toggled)
        align_layout.addWidget(self.align_preview_check)
        
        right_layout.addWidget(align_group)
        
        # ROI section
        roi_group = QGroupBox("3. Select ROI Region")
        roi_layout = QVBoxLayout(roi_group)
        
        self.btn_draw_rect = QPushButton("Draw Rectangle ROI")
        self.btn_draw_rect.clicked.connect(self._start_rect_roi)
        roi_layout.addWidget(self.btn_draw_rect)
        
        # Source radius
        source_layout = QFormLayout()
        self.source_radius_spin = QDoubleSpinBox()
        self.source_radius_spin.setRange(0.1, 100.0)
        self.source_radius_spin.setValue(10.0)
        self.source_radius_spin.setSuffix(" µm")
        source_layout.addRow("Theoretical Source Radius:", self.source_radius_spin)
        roi_layout.addLayout(source_layout)
        
        self.btn_find_center = QPushButton("Auto Find Center (Max Intensity & Gaussian Fit)")
        self.btn_find_center.clicked.connect(self._find_center)
        roi_layout.addWidget(self.btn_find_center)
        
        # Center results area
        results_group = QGroupBox("Center Results")
        results_layout = QGridLayout(results_group)
        
        # Max Intensity Result
        results_layout.addWidget(QLabel("Max Intensity:"), 0, 0)
        self.max_center_label = QLabel("-")
        results_layout.addWidget(self.max_center_label, 0, 1)
        self.btn_use_max = QPushButton("Use")
        self.btn_use_max.clicked.connect(self._use_max_center)
        self.btn_use_max.setEnabled(False)
        results_layout.addWidget(self.btn_use_max, 0, 2)
        
        # Gaussian Fit Result
        results_layout.addWidget(QLabel("Gaussian Fit:"), 1, 0)
        self.gaussian_center_label = QLabel("-")
        results_layout.addWidget(self.gaussian_center_label, 1, 1)
        self.btn_use_gaussian = QPushButton("Use")
        self.btn_use_gaussian.clicked.connect(self._use_gaussian_center)
        self.btn_use_gaussian.setEnabled(False)
        results_layout.addWidget(self.btn_use_gaussian, 1, 2)
        
        roi_layout.addWidget(results_group)
        
        self.btn_manual_center = QPushButton("Manual Select Center")
        self.btn_manual_center.clicked.connect(self._manual_center)
        roi_layout.addWidget(self.btn_manual_center)
        
        self.center_label = QLabel("Current Center: Not Set")
        self.center_label.setStyleSheet("font-weight: bold; color: blue;")
        roi_layout.addWidget(self.center_label)
        
        right_layout.addWidget(roi_group)
        
        # Background ROI section
        bg_group = QGroupBox("4. Background Region Selection")
        bg_layout = QVBoxLayout(bg_group)
        
        self.btn_draw_bg_rect = QPushButton("Draw Background Rectangle ROI")
        self.btn_draw_bg_rect.clicked.connect(self._start_bg_roi)
        bg_layout.addWidget(self.btn_draw_bg_rect)
        
        self.bg_roi_label = QLabel("Background ROI: Not Set")
        bg_layout.addWidget(self.bg_roi_label)
        
        self.bg_intensity_label = QLabel("Background Intensity: -")
        bg_layout.addWidget(self.bg_intensity_label)
        
        self.brightness_sync_check = QCheckBox("Auto-sync brightness across timestamps")
        self.brightness_sync_check.setChecked(False)
        self.brightness_sync_check.setToolTip(
            "Normalize brightness using background ROI.\n"
            "Uses 1st timestamp as reference and linearly adjusts\n"
            "all other timestamps to match background intensity."
        )
        bg_layout.addWidget(self.brightness_sync_check)
        
        right_layout.addWidget(bg_group)
        
        # Sector section
        sector_group = QGroupBox("5. Sector Region Settings")
        sector_layout = QFormLayout(sector_group)
        
        self.start_angle_spin = QDoubleSpinBox()
        self.start_angle_spin.setRange(0, 360)
        self.start_angle_spin.setValue(0)
        self.start_angle_spin.setSuffix("°")
        self.start_angle_spin.valueChanged.connect(self._update_sector_preview)
        sector_layout.addRow("Start Angle:", self.start_angle_spin)
        
        self.end_angle_spin = QDoubleSpinBox()
        self.end_angle_spin.setRange(0, 360)
        self.end_angle_spin.setValue(360)
        self.end_angle_spin.setSuffix("°")
        self.end_angle_spin.valueChanged.connect(self._update_sector_preview)
        sector_layout.addRow("End Angle:", self.end_angle_spin)
        
        self.max_radius_spin = QDoubleSpinBox()
        self.max_radius_spin.setRange(0.1, 500)
        self.max_radius_spin.setValue(25.0)  # ~100 px at 0.2569 µm/px
        self.max_radius_spin.setSuffix(" µm")
        self.max_radius_spin.valueChanged.connect(self._update_sector_preview)
        sector_layout.addRow("Max Radius:", self.max_radius_spin)
        
        self.n_bins_spin = QSpinBox()
        self.n_bins_spin.setRange(10, 200)
        self.n_bins_spin.setValue(50)
        sector_layout.addRow("Radial Bins:", self.n_bins_spin)
        
        right_layout.addWidget(sector_group)
        
        # Extract section
        extract_group = QGroupBox("6. Extract Radial Profile")
        extract_layout = QVBoxLayout(extract_group)
        
        self.btn_extract = QPushButton("Extract Radial Intensity Profile")
        self.btn_extract.clicked.connect(self._extract_profiles)
        extract_layout.addWidget(self.btn_extract)
        
        self.progress_bar = QProgressBar()
        extract_layout.addWidget(self.progress_bar)
        
        right_layout.addWidget(extract_group)
        
        right_layout.addStretch()
        
        # Wrap content in scroll area
        right_scroll = QScrollArea()
        right_scroll.setWidget(right_panel_content)
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setMaximumWidth(370)
        
        # Add to splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_scroll)
        splitter.setSizes([700, 300])
        
        layout.addWidget(splitter)
        
    def _on_mouse_move(self, x, y, intensity):
        # Update coordinate display with time info if available
        time_str = ""
        if self.loader.timestamps and self.current_frame_idx < len(self.loader.timestamps):
            t = self.loader.timestamps[self.current_frame_idx]
            time_str = f", t: {t:.1f}s"
        self.coord_label.setText(f"X: {x:.1f}, Y: {y:.1f}, I: {intensity:.1f}{time_str}")
        
    def _on_frame_changed(self, idx):
        self.current_frame_idx = idx
        if self.loader.image_stack is not None:
            frame = self.loader.get_frame(idx)
            self.canvas.set_image(frame)
            n_frames = self.loader.get_frame_count()
            
            # Add time info to frame label if available
            time_str = ""
            if self.loader.timestamps and idx < len(self.loader.timestamps):
                t = self.loader.timestamps[idx]
                time_str = f" (t={t:.1f}s)"
            
            self.frame_label.setText(f"{idx+1}/{n_frames}{time_str}")
            self._update_sector_preview()
            
            # Update coordinate label to show current frame time
            if self.loader.timestamps and idx < len(self.loader.timestamps):
                t = self.loader.timestamps[idx]
                current_text = self.coord_label.text()
                # Extract X, Y, I if present, otherwise use placeholder
                if "X:" in current_text:
                    parts = current_text.split(", t:")[0]  # Remove old time if present
                    self.coord_label.setText(f"{parts}, t: {t:.1f}s")
                else:
                    self.coord_label.setText(f"X: 0, Y: 0, I: 0, t: {t:.1f}s")
            
    def _load_tiff_stack(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Select TIFF File", "", "TIFF Files (*.tif *.tiff)"
        )
        if filepath:
            try:
                self.loader.load_tiff_stack(filepath)
                self._update_after_load()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Loading failed: {e}")
                
    def _load_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if folder:
            try:
                self.loader.load_image_folder(folder)
                self._update_after_load()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Loading failed: {e}")
                
    def _update_after_load(self):
        n_frames = self.loader.get_frame_count()
        self.frame_slider.setMaximum(n_frames - 1)
        self.frame_slider.setValue(0)
        self._on_frame_changed(0)
        
        # Generate default timestamps
        self.loader._generate_sequential_timestamps(1.0)
        
        # Update alignment controls
        self.ref_frame_spin.setRange(0, n_frames - 1)
        self.btn_run_alignment.setEnabled(True)
        
    def _load_timestamps(self):
        folder = QFileDialog.getExistingDirectory(self, "Select ARW Folder")
        if folder:
            timestamps = self.loader.extract_arw_timestamps(folder)
            if timestamps:
                QMessageBox.information(self, "Success", 
                    f"Extracted {len(timestamps)} timestamps")
    
    def _on_alignment_toggled(self, checked):
        """Handle alignment checkbox toggle."""
        if checked:
            algo_map = {0: 'ecc', 1: 'feature_ransac', 2: 'crosscorr', 3: 'phase'}
            algo = algo_map.get(self.align_algo_combo.currentIndex(), 'ecc')
            self.loader.enable_alignment(algo)
        else:
            self.loader.disable_alignment()
            self.align_preview_check.setChecked(False)
            self.align_preview_check.setEnabled(False)
            self._on_frame_changed(self.current_frame_idx)
    
    def _run_alignment(self):
        """Run alignment on the loaded image stack."""
        if self.loader.image_stack is None:
            QMessageBox.warning(self, "Warning", "Please load images first")
            return
        
        # Enable alignment if not already enabled
        if not self.align_check.isChecked():
            self.align_check.setChecked(True)
        
        # Get algorithm
        algo_map = {0: 'ecc', 1: 'feature_ransac', 2: 'crosscorr', 3: 'phase'}
        algo = algo_map.get(self.align_algo_combo.currentIndex(), 'ecc')
        self.loader.enable_alignment(algo)
        
        # Get reference frame
        ref_idx = self.ref_frame_spin.value()
        
        # Disable controls during alignment
        self.btn_run_alignment.setEnabled(False)
        self.align_status_label.setText("Status: Aligning...")
        self.align_status_label.setStyleSheet("color: orange;")
        
        # Create worker thread for alignment
        class AlignmentWorker(QThread):
            finished = pyqtSignal(bool)
            progress = pyqtSignal(int, int)
            
            def __init__(self, loader, ref_idx):
                super().__init__()
                self.loader = loader
                self.ref_idx = ref_idx
                
            def run(self):
                def progress_callback(current, total):
                    self.progress.emit(current, total)
                
                success = self.loader.run_alignment(
                    reference_index=self.ref_idx,
                    progress_callback=progress_callback
                )
                self.finished.emit(success)
        
        self.alignment_worker = AlignmentWorker(self.loader, ref_idx)
        self.alignment_worker.progress.connect(self._on_alignment_progress)
        self.alignment_worker.finished.connect(self._on_alignment_finished)
        self.alignment_worker.start()
    
    def _on_alignment_progress(self, current, total):
        """Update progress bar during alignment."""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
    
    def _on_alignment_finished(self, success):
        """Handle alignment completion."""
        self.btn_run_alignment.setEnabled(True)
        self.progress_bar.setValue(0)
        
        if success:
            self.align_status_label.setText("Status: Alignment Complete ✓")
            self.align_status_label.setStyleSheet("color: green;")
            self.align_preview_check.setEnabled(True)
            
            # Show summary
            if self.loader.aligner:
                summary = self.loader.aligner.get_alignment_summary()
                QMessageBox.information(self, "Alignment Complete", summary)
        else:
            self.align_status_label.setText("Status: Alignment Failed ✗")
            self.align_status_label.setStyleSheet("color: red;")
            QMessageBox.critical(self, "Error", "Image alignment failed, please check logs")
    
    def _on_alignment_preview_toggled(self, checked):
        """Toggle between aligned and original images."""
        self.loader.alignment_enabled = checked
        self._on_frame_changed(self.current_frame_idx)
                    
    def _start_rect_roi(self):
        self.canvas.set_drawing_mode('rect')
    
    def _start_bg_roi(self):
        """Start drawing background ROI."""
        self.canvas.set_drawing_mode('rect')
        # Temporarily connect to background ROI handler
        try:
            self.canvas.roi_created.disconnect(self._on_roi_created)
        except:
            pass
        self.canvas.roi_created.connect(self._on_bg_roi_created)
        
    def _on_roi_created(self, roi):
        coords = roi.get_coords()
        logger.info(f"ROI created: {coords}")
        self.canvas.set_drawing_mode(None)
    
    def _on_bg_roi_created(self, roi):
        """Handle background ROI creation."""
        coords = roi.get_coords()
        self._bg_roi = coords
        logger.info(f"Background ROI created: {coords}")
        self.bg_roi_label.setText(f"Background ROI: ({coords[0]}, {coords[1]}, {coords[2]}x{coords[3]})")
        
        # Calculate background intensity for current frame
        if self.loader.image_stack is not None:
            self._calculate_background_intensity()
        
        self.canvas.set_drawing_mode(None)
        # Reconnect to normal ROI handler
        try:
            self.canvas.roi_created.disconnect(self._on_bg_roi_created)
        except:
            pass
        self.canvas.roi_created.connect(self._on_roi_created)
    
    def _calculate_background_intensity(self):
        """Calculate mean background intensity for all frames."""
        if self._bg_roi is None:
            return
        
        x, y, w, h = self._bg_roi
        n_frames = self.loader.get_frame_count()
        self._bg_intensity_per_frame = np.zeros(n_frames)
        
        for i in range(n_frames):
            frame = self.loader.get_frame(i)
            bg_region = frame[y:y+h, x:x+w]
            self._bg_intensity_per_frame[i] = np.mean(bg_region)
        
        # Display average background
        avg_bg = np.mean(self._bg_intensity_per_frame)
        self.bg_intensity_label.setText(f"Background Intensity: {avg_bg:.2f} (average)")
        logger.info(f"Background intensity calculated: mean={avg_bg:.2f}")
    
    def _apply_brightness_normalization(self, image_stack: np.ndarray) -> np.ndarray:
        """Apply brightness normalization using background ROI.
        
        Uses the 1st timestamp's background ROI mean intensity as reference,
        and linearly scales all other timestamps to match.
        
        Args:
            image_stack: Input image stack (T, H, W)
            
        Returns:
            Normalized image stack
        """
        if self._bg_roi is None or self._bg_intensity_per_frame is None:
            logger.warning("Background ROI not set, skipping brightness normalization")
            return image_stack
        
        # Use first frame's background as reference
        ref_bg = self._bg_intensity_per_frame[0]
        if ref_bg <= 0:
            logger.warning("Reference background intensity is zero or negative, skipping normalization")
            return image_stack
        
        # Create normalized stack
        normalized_stack = np.zeros_like(image_stack, dtype=np.float32)
        
        for i in range(image_stack.shape[0]):
            current_bg = self._bg_intensity_per_frame[i]
            if current_bg > 0:
                # Linear scaling factor
                scale_factor = ref_bg / current_bg
                normalized_stack[i] = image_stack[i].astype(np.float32) * scale_factor
            else:
                # If current background is zero, keep original
                normalized_stack[i] = image_stack[i].astype(np.float32)
        
        logger.info(f"Brightness normalization applied: reference bg={ref_bg:.2f}")
        return normalized_stack
        
    def _find_center(self):
        if self.loader.image_stack is None:
            QMessageBox.warning(self, "Warning", "Please load images first")
            return
            
        roi_coords = self.canvas.get_current_roi_coords()
        if roi_coords is None:
            QMessageBox.warning(self, "Warning", "Please draw ROI region first")
            return
            
        # Get source radius in pixels
        source_radius_um = self.source_radius_spin.value()
        source_radius_px = self.loader.um_to_pixels(source_radius_um)
        
        frame = self.loader.get_frame(self.current_frame_idx)
        
        # 1. Max Intensity Search
        max_center = self.extractor.find_max_intensity_center(
            frame, roi_coords, source_radius_px
        )
        self.max_center_label.setText(f"({max_center[0]:.1f}, {max_center[1]:.1f})")
        self.btn_use_max.setEnabled(True)
        # Store for retrieval
        self._max_center_candidate = max_center
        
        # Visualize Max Intensity Center (Magenta)
        self.canvas.set_max_marker(max_center[0], max_center[1], source_radius_px)
        
        # 2. Gaussian Fit
        gaussian_center, fit_params = self.extractor.fit_gaussian_center(
            frame, roi_coords
        )
        if fit_params['success']:
            self.gaussian_center_label.setText(f"({gaussian_center[0]:.1f}, {gaussian_center[1]:.1f})")
            self.btn_use_gaussian.setEnabled(True)
            self._gaussian_center_candidate = gaussian_center
            
            # Visualize Gaussian Center (Cyan)
            # Use a slightly smaller marker to distinguish if they overlap
            self.canvas.set_gaussian_marker(gaussian_center[0], gaussian_center[1], source_radius_px * 0.8)
        else:
            self.gaussian_center_label.setText("Fit failed")
            self.btn_use_gaussian.setEnabled(False)
            self.canvas.clear_gaussian_marker()
            
        # Default to Max Intensity initially if Gaussian fails or logic dictates
        # But let user choose. For now, we don't auto-select to avoid confusion, 
        # or we auto-select Gaussian if successful? 
        # Let's auto-select Gaussian if successful, else Max.
        if fit_params['success']:
            self._use_gaussian_center()
        else:
            self._use_max_center()
            
    def _use_max_center(self):
        if hasattr(self, '_max_center_candidate'):
            center = self._max_center_candidate
            self._set_selected_center(center, "Max Intensity")
            
    def _use_gaussian_center(self):
        if hasattr(self, '_gaussian_center_candidate'):
            center = self._gaussian_center_candidate
            self._set_selected_center(center, "Gaussian Fit")
            
    def _set_selected_center(self, center, method_name):
        self.extractor.set_center(center[0], center[1])
        self._last_center = center
        
        # Update UI
        self.center_label.setText(f"Current Selection: {method_name} ({center[0]:.1f}, {center[1]:.1f})")
        
        # Visualize final selected center (Yellow - Standard Center Marker)
        # We might want to keep the candidates visible or clear them?
        # Requirement: "将该点和圆心都标注在图中，让我选择使用哪一个"
        # So we keep candidate markers (Magenta/Cyan) and show Yellow as the "Active" one?
        # Or maybe the "Active" one is just indicated by text, and we keep markers distinct.
        # Let's update the main center marker (Yellow) to match selection.
        source_radius_um = self.source_radius_spin.value()
        source_radius_px = self.loader.um_to_pixels(source_radius_um)
        self.canvas.set_center_marker(center[0], center[1], source_radius_px)
        self._update_sector_preview()

    def _manual_center(self):
        self.canvas.set_drawing_mode('center')
        
    def _on_center_selected(self, x, y):
        self.extractor.set_center(x, y)
        self.center_label.setText(f"Center: ({x:.1f}, {y:.1f})")
        self._last_center = (x, y)
        self._update_sector_preview()

    def _update_sector_preview(self):
        if self._last_center is None:
            self.canvas.clear_sector_preview()
            return
        cx, cy = self._last_center
        # Convert max_radius from µm to px for preview
        max_radius_px = self.max_radius_spin.value() / self.pixel_size_spin.value()
        self.canvas.set_sector_preview(
            cx, cy,
            self.start_angle_spin.value(),
            self.end_angle_spin.value(),
            max_radius_px
        )
        
    def _extract_profiles(self):
        if self.loader.image_stack is None:
            QMessageBox.warning(self, "Warning", "Please load images first")
            return
            
        if self.extractor.center == (0, 0):
            QMessageBox.warning(self, "Warning", "Please set center first")
            return
        
        # Calculate background if not already done
        if self._bg_roi is not None and self._bg_intensity_per_frame is None:
            self._calculate_background_intensity()
            
        # Set pixel size and sector parameters (max_radius is now in µm)
        self.extractor.set_pixel_size(self.pixel_size_spin.value())
        self.extractor.set_sector(
            self.start_angle_spin.value(),
            self.end_angle_spin.value(),
            self.max_radius_spin.value()  # Already in µm
        )
        self.extractor.n_radial_bins = self.n_bins_spin.value()
        
        # Get the appropriate image stack (aligned if enabled, original otherwise)
        if self.loader.alignment_enabled and self.loader.aligned_stack is not None:
            image_stack_to_use = self.loader.aligned_stack
            logger.info("Using ALIGNED images for intensity extraction")
        else:
            image_stack_to_use = self.loader.image_stack
            logger.info("Using ORIGINAL images for intensity extraction")
        
        # Apply brightness normalization if enabled
        if self.brightness_sync_check.isChecked():
            if self._bg_roi is not None and self._bg_intensity_per_frame is not None:
                image_stack_to_use = self._apply_brightness_normalization(image_stack_to_use)
                logger.info("Brightness sync enabled and applied")
            else:
                QMessageBox.warning(self, "Warning", 
                    "Brightness sync is enabled but background ROI is not set.\n"
                    "Please draw background ROI first or disable brightness sync.")
                return
        
        # Extract profiles
        self.progress_bar.setValue(0)
        radii, times, intensities = self.extractor.extract_all_profiles(
            image_stack_to_use,
            self.loader.timestamps
        )
        self.progress_bar.setValue(100)

        # Compute ideal circular ROI mean intensity vs time (using selected center and Tab1 radius)
        roi_mean = None
        roi_radius_um = float(self.source_radius_spin.value())
        try:
            cx, cy = self.extractor.center
            roi_radius_px = self.loader.um_to_pixels(roi_radius_um)
            h, w = image_stack_to_use.shape[1], image_stack_to_use.shape[2]
            yy, xx = np.ogrid[:h, :w]
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= roi_radius_px ** 2
            roi_mean = np.array([np.mean(frame[mask]) for frame in image_stack_to_use], dtype=float)
        except Exception:
            roi_mean = None
        
        # Apply background subtraction if background ROI was set
        if self._bg_intensity_per_frame is not None:
            # Subtract background from each time point
            for t in range(intensities.shape[0]):
                intensities[t, :] -= self._bg_intensity_per_frame[t]
            
            # Clip negative values to zero
            intensities = np.maximum(intensities, 0)

            # Apply background subtraction to ROI mean as well
            if roi_mean is not None:
                roi_mean = roi_mean - self._bg_intensity_per_frame
                roi_mean = np.maximum(roi_mean, 0)
            
            QMessageBox.information(self, "Background Calibration", 
                f"Background calibration applied, average background={np.mean(self._bg_intensity_per_frame):.2f}")
        
        # Save sector overlay visualizations to verify extraction positions
        try:
            from sector_overlay_saver import save_sector_overlays
            from pathlib import Path
            
            # Determine output folder
            if self.loader.file_paths:
                base_folder = Path(self.loader.file_paths[0]).parent
            else:
                base_folder = Path.cwd()
            
            output_folder = base_folder / "extraction_verification"
            
            # Determine which stack was used
            if self.loader.alignment_enabled and self.loader.aligned_stack is not None:
                image_source = "aligned"
            else:
                image_source = "original"
            
            logger.info(f"Saving sector overlays to verify extraction from {image_source.upper()} images...")
            success = save_sector_overlays(
                image_stack_to_use,
                self.extractor,
                str(output_folder),
                image_source
            )
            
            if success:
                logger.info(f"Sector overlays saved to: {output_folder / f'sector_overlays_{image_source}'}")
        except Exception as e:
            logger.warning(f"Failed to save sector overlays: {e}")
        
        # Export radial profile data
        try:
            from data_export import DataExporter
            
            # Determine output folder
            if self.loader.file_paths:
                base_folder = Path(self.loader.file_paths[0]).parent
            else:
                base_folder = Path.cwd()
            
            output_folder = base_folder / "extraction_verification"
            
            # Export radial profiles (aggregated + individual files)
            exporter = DataExporter(str(output_folder))
            exporter.export_radial_profiles(radii, times, intensities)
            
            logger.info(f"Radial profiles exported to: {output_folder}")
        except Exception as e:
            logger.warning(f"Failed to export radial profiles: {e}")
        
        # Emit signal
        self.data_extracted.emit(radii, times, intensities)
        if roi_mean is not None:
            self.roi_mean_extracted.emit(times, roi_mean, roi_radius_um)
        
        msg = f"Extracted radial intensity profiles for {len(times)} time points\n\n"
        msg += f"Data source: {image_source.upper()} images\n"
        msg += f"Sector overlays saved to: extraction_verification/sector_overlays_{image_source}/\n"
        msg += f"Radial profile data saved to: extraction_verification/radial_profiles/"
        QMessageBox.information(self, "Complete", msg)


class ModelFittingTab(QWidget):
    """Tab for diffusion model fitting."""
    
    # Signal emitted when point source fitting completes with parameters
    point_params_ready = pyqtSignal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.visualizer = ResultVisualizer()
        
        self.radii = None
        self.times = None
        self.intensities = None
        self.point_source_results = None  # Store point source fit results
        self.point_analysis = None
        self.ideal_roi_radius_um = None
        self.roi_mean_times = None
        self.roi_mean_values = None
        
        self._init_ui()

    def set_ideal_roi_radius(self, radius_um: float):
        """Set the ideal circular ROI radius (µm) from Tab1."""
        self.ideal_roi_radius_um = float(radius_um)
        self._plot_point_source_fit_refresh()

    def set_roi_mean_timecourse(self, times: np.ndarray, mean_values: np.ndarray, radius_um: float):
        """Set true circular ROI mean intensity (computed from image pixels in Tab1)."""
        self.roi_mean_times = np.array(times, copy=True)
        self.roi_mean_values = np.array(mean_values, copy=True)
        self.ideal_roi_radius_um = float(radius_um)
        self._plot_point_source_fit_refresh()
        
    def _init_ui(self):
        layout = QHBoxLayout(self)
        
        # Left panel: Plot with scroll
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        self.plot_scroll = QScrollArea()
        # Important: keep widgetResizable disabled so the content can exceed viewport
        # and scrollbars will actually appear.
        self.plot_scroll.setWidgetResizable(False)
        self.plot_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.plot_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self._plot_container = QWidget()
        plot_container_layout = QVBoxLayout(self._plot_container)
        plot_container_layout.setContentsMargins(0, 0, 0, 0)

        # Parent the canvas to the container, otherwise the scroll area may not
        # compute content size correctly.
        self.plot_widget = PlotWidget(self._plot_container, width=8, height=12, dpi=100)
        plot_container_layout.addWidget(self.plot_widget)

        self.plot_scroll.setWidget(self._plot_container)
        left_layout.addWidget(self.plot_scroll, 1)

        self._sync_plot_widget_min_size()
        
        # Right panel: Controls (wrapped in scroll area)
        right_panel_content = QWidget()
        right_layout = QVBoxLayout(right_panel_content)
        
        # Point source fitting group
        point_group = QGroupBox("1. Point Source Analysis")
        point_layout = QVBoxLayout(point_group)
        
        # Parameter settings for point source fit
        param_layout = QFormLayout()
        self.r_source_spin = QDoubleSpinBox()
        self.r_source_spin.setRange(0.1, 100)
        self.r_source_spin.setValue(2.5)
        self.r_source_spin.setSuffix(" µm")
        param_layout.addRow("Estimated Source Radius:", self.r_source_spin)
        self.r_search_max_spin = QDoubleSpinBox()
        self.r_search_max_spin.setRange(0.1, 100)
        self.r_search_max_spin.setValue(10)
        self.r_search_max_spin.setSuffix(" µm")
        param_layout.addRow("Max Search Radius (µm):", self.r_search_max_spin)
        
        self.btn_point_fit = QPushButton("Run Point Source Fitting")
        self.btn_point_fit.clicked.connect(self._run_point_source_fit)
        param_layout.addRow(self.btn_point_fit)

        # Display options for point-source curves
        self.ps_time_select_edit = QLineEdit()
        self.ps_time_select_edit.setPlaceholderText("Example: 0,3,5 (frame indices), leave empty=all")
        self.ps_plot_style_combo = QComboBox()
        self.ps_plot_style_combo.addItems(["Scatter", "Scatter+Line", "Line"])
        self.chk_show_exp = QCheckBox("Show Experimental Data")
        self.chk_show_exp.setChecked(True)
        self.chk_show_model = QCheckBox("Show Fitted Curves")
        self.chk_show_model.setChecked(True)
        self.ps_time_select_edit.editingFinished.connect(self._plot_point_source_fit_refresh)
        self.ps_plot_style_combo.currentIndexChanged.connect(self._plot_point_source_fit_refresh)
        self.chk_show_exp.stateChanged.connect(self._plot_point_source_fit_refresh)
        self.chk_show_model.stateChanged.connect(self._plot_point_source_fit_refresh)

        param_layout.addRow("Display Times (frame indices):", self.ps_time_select_edit)
        param_layout.addRow("Curve Style:", self.ps_plot_style_combo)
        param_layout.addRow(self.chk_show_exp)
        param_layout.addRow(self.chk_show_model)
        
        point_layout.addLayout(param_layout)
        
        self.point_result_text = QTextEdit()
        self.point_result_text.setReadOnly(True)
        self.point_result_text.setPlaceholderText("Analysis results will be displayed here...")
        point_layout.addWidget(self.point_result_text)
        
        right_layout.addWidget(point_group)
        
        # Plot settings group
        plot_group = QGroupBox("2. Plot Settings")
        plot_layout = QFormLayout(plot_group)
        
        self.plot_height_spin = QSpinBox()
        self.plot_height_spin.setRange(6, 24)
        self.plot_height_spin.setValue(12)
        self.plot_height_spin.setSuffix(" inches")
        self.plot_height_spin.valueChanged.connect(self._update_plot_height)
        plot_layout.addRow("Plot Height:", self.plot_height_spin)
        
        right_layout.addWidget(plot_group)
        
        # Export group
        export_group = QGroupBox("3. Export Results")
        export_layout = QVBoxLayout(export_group)
        
        self.btn_export = QPushButton("Export Analysis Report & Plots")
        self.btn_export.clicked.connect(self._export_point_results)
        export_layout.addWidget(self.btn_export)
        
        right_layout.addWidget(export_group)
        
        right_layout.addStretch()
        
        # Wrap content in scroll area
        right_scroll = QScrollArea()
        right_scroll.setWidget(right_panel_content)
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setMaximumWidth(370)
        
        # Add to splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_scroll)
        splitter.setSizes([800, 300])
        
        layout.addWidget(splitter)
        
    def _update_plot_height(self, height: int):
        """Update the plot widget height."""
        self.plot_widget.fig.set_size_inches(8, height)
        self._sync_plot_widget_min_size()
        self.plot_widget.update_plot()

    def _sync_plot_widget_min_size(self):
        """Sync PlotWidget minimum size from Matplotlib figure size to enable scrolling."""
        try:
            dpi = float(self.plot_widget.fig.get_dpi())
            w_in, h_in = self.plot_widget.fig.get_size_inches()
            w_px = int(w_in * dpi)
            h_px = int(h_in * dpi)
            self.plot_widget.setMinimumSize(w_px, h_px)
            if hasattr(self, '_plot_container') and self._plot_container is not None:
                self._plot_container.setMinimumSize(w_px, h_px)
        except Exception:
            pass
        
    def set_data(self, radii: np.ndarray, times: np.ndarray, 
                 intensities: np.ndarray):
        """Set experimental data for fitting."""
        self.radii = radii
        self.times = times
        self.intensities = intensities
        
        # Plot raw data
        self.plot_widget.axes.clear()
        self.visualizer.plot_radial_profiles(
            radii, times, intensities, ax=self.plot_widget.axes
        )
        self.plot_widget.update_plot()

        
    def _run_point_source_fit(self):
        """Run point source model fitting for each time point."""
        if self.radii is None:
            QMessageBox.warning(self, "Warning", "Please extract intensity data first")
            return
        
        from diffusion_models import PointSourceFitter
        
        self.btn_point_fit.setEnabled(False)
        self.point_result_text.clear()
        self.point_result_text.append("Running point source fitting...")
        QApplication.processEvents()
        
        fitter = PointSourceFitter()
        results = []
        
        # Get theoretical r_source from spin box
        theoretical_r = self.r_source_spin.value()
        r_candidates = np.linspace(theoretical_r * 0.3, theoretical_r * 2.0, 15)
        
        for i, t in enumerate(self.times):
            if t < 1e-6:
                self.point_result_text.append(f"Skip frame {i+1}: t={t:.3f}s (t≈0)")
                QApplication.processEvents()
                continue
            
            intensity = self.intensities[i]
            r_eff, D, N = fitter.estimate_effective_radius(
                self.radii, intensity, t, r_candidates
            )
            
            if D > 1e-10:
                results.append({
                    'time': t,
                    'r_effective': r_eff,
                    'D': D,
                    'N': N
                })
                self.point_result_text.append(
                    f"Frame {i+1}/{len(self.times)}: t={t:.1f}s, r_eff={r_eff:.2f}µm, D={D:.4f}µm²/s"
                )
            else:
                self.point_result_text.append(f"Frame {i+1}: t={t:.1f}s fitting failed (D={D:.2e})")
            
            QApplication.processEvents()
        
        self.point_source_results = results
        
        # Analyze r_eff evolution to find phases
        times_arr = np.array([r['time'] for r in results])
        r_effs_arr = np.array([r['r_effective'] for r in results])
        analysis = fitter.analyze_r_eff_evolution(times_arr, r_effs_arr)
        self.point_analysis = analysis  # Store for plotting
        
        # Display results
        self.point_result_text.clear()
        if len(results) > 0:
            D_values = [r['D'] for r in results]
            N_values = [r['N'] for r in results]
            
            # Calculate median values
            D_avg = np.median(D_values)
            N_avg = np.median(N_values)
            
            self.point_result_text.append(f"Fitted frames: {len(results)}")
            self.point_result_text.append(f"Diffusion coefficient D: {D_avg:.4f} µm²/s")

            # Estimate alpha from N decay
            alpha_est = 0.01
            try:
                if len(results) > 2:
                    valid_times = times_arr
                    log_N = np.log(np.array(N_values) + 1e-10)
                    coeffs = np.polyfit(valid_times, log_N, 1)
                    alpha_est = max(-coeffs[0], 0.001)
                
                self.point_result_text.append(f"Decay rate α: {alpha_est:.4f} s⁻¹")
            except:
                pass
            
            # Estimate S0 using theoretical r_source from spinbox
            r_source_val = self.r_source_spin.value()
            source_area = np.pi * r_source_val**2
            t_median = np.median(times_arr)
                
            S0_est = N_avg / (t_median * source_area) if t_median > 0 else 1.0
            self.point_result_text.append(f"Initial flux S0: {S0_est:.2e}")
            
            # Store for later use
            self._point_params = {
                'r_source': r_source_val,
                'D': D_avg,
                'S0': S0_est,
                'alpha': alpha_est
            }
            
            # Emit signal for DiffusionSourceTab
            self.point_params_ready.emit(self._point_params)
            
            # Plot point source fit curves on the figure
            self._plot_point_source_fit(results, analysis)
        else:
            self.point_result_text.append("Point source fitting failed, no valid results")
        
        self.btn_point_fit.setEnabled(True)
    
    def _plot_point_source_fit(self, results, analysis):
        """
        Plot point source fit curves, r_eff evolution, and D evolution.
        Uses 3 subplots: 
        1. Radial Profiles (Top)
        2. r_eff vs Time (Middle)
        3. D vs Time (Bottom)
        """
        fig = self.plot_widget.fig
        fig.clear()
        
        # Create subplots with adjusted height ratios (add ROI mean panel)
        gs = fig.add_gridspec(4, 1, height_ratios=[2, 1, 1, 1], hspace=0.45)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])
        ax3 = fig.add_subplot(gs[2])
        ax4 = fig.add_subplot(gs[3])
        
        # --- Plot 1: Radial Profiles with selection/style/toggles ---
        t_idx = self._ps_get_time_indices()
        times_sel = self.times[t_idx]
        intensities_sel = self.intensities[t_idx]
        n_times = len(times_sel)
        # Map time->result dict for quick lookup
        res_by_time = {r['time']: r for r in results}
        model_curves = []
        for t in times_sel:
            # pick nearest result time
            best = min(res_by_time.keys(), key=lambda tt: abs(tt - t))
            model_curves.append(res_by_time.get(best))
        self._ps_plot_profiles_with_style(ax1, self.radii, times_sel, intensities_sel, model_curves)
        
        ax1.set_xlabel('Radial Distance r (µm)')
        ax1.set_ylabel('Intensity I')
        ax1.set_title('Point Source Model Fit (Radial Profiles)')
        if n_times < 10:
            ax1.legend(loc='upper right', fontsize=8, ncol=2)
        ax1.set_xlim(0, self.radii.max())
        
        # --- Plot 2: r_eff Time Evolution ---
        times_arr = np.array([r['time'] for r in results])
        r_effs_arr = np.array([r['r_effective'] for r in results])
        
        self.visualizer.plot_r_eff_time_course(times_arr, r_effs_arr, analysis, ax=ax2)
        
        # --- Plot 3: D Time Evolution ---
        D_arr = np.array([r['D'] for r in results])
        
        ax3.plot(times_arr, D_arr, 'o-', color='purple', alpha=0.6, label='D_fitted')
        
        D_median = np.median(D_arr)
        ax3.axhline(D_median, color='green', linestyle='--', label=f'Median D={D_median:.2f}')
            
        ax3.set_xlabel('Time t (s)')
        ax3.set_ylabel('Diffusion Coefficient D (µm²/s)')
        ax3.set_title('Diffusion Coefficient Stability Analysis')
        ax3.legend(loc='best', fontsize=8)
        ax3.grid(True, alpha=0.3)
        # Set y-axis to log scale if D spans orders of magnitude
        if D_arr.max() / (D_arr.min() + 1e-10) > 100:
            ax3.set_yscale('log')

        # --- Plot 4: ROI mean intensity vs time (ideal circular ROI) ---
        R_roi = self.ideal_roi_radius_um if self.ideal_roi_radius_um is not None else self.r_source_spin.value()
        if self.roi_mean_times is not None and self.roi_mean_values is not None:
            ax4.plot(self.roi_mean_times, self.roi_mean_values, 'o-', color='teal', alpha=0.8,
                     label=f'Mean ROI (R={R_roi:.2f} µm)')
        else:
            mean_curve = self._compute_roi_mean_timecourse(self.intensities, self.radii, R_roi=R_roi)
            ax4.plot(self.times, mean_curve, 'o-', color='teal', alpha=0.8,
                     label=f'Mean ROI (R={R_roi:.2f} µm)')
        ax4.set_xlabel('Time t (s)')
        ax4.set_ylabel('Mean Intensity')
        ax4.set_title('ROI Mean Intensity vs Time (circular ROI)')
        ax4.grid(True, alpha=0.3)
        ax4.legend(fontsize=8)

        # Adjust layout
        fig.tight_layout()
        self.plot_widget.update_plot()

    def _plot_point_source_fit_refresh(self):
        """Refresh point-source plot using stored results/analysis."""
        if getattr(self, "point_source_results", None) and getattr(self, "point_analysis", None):
            self._plot_point_source_fit(self.point_source_results, self.point_analysis)

    def _ps_get_time_indices(self) -> np.ndarray:
        """Parse frame indices (comma-separated) for point-source plot."""
        if self.times is None:
            return np.arange(0)
        text = self.ps_time_select_edit.text().strip()
        if not text:
            return np.arange(len(self.times))
        try:
            idx_list = []
            for part in text.split(','):
                val = part.strip()
                if not val:
                    continue
                idx = int(float(val))
                if 0 <= idx < len(self.times):
                    idx_list.append(idx)
            if len(idx_list) == 0:
                return np.arange(len(self.times))
            return np.unique(idx_list)
        except Exception:
            return np.arange(len(self.times))

    def _ps_plot_profiles_with_style(self, ax, radii, times, intensities, model_results):
        """Plot point-source experimental/model curves with toggles and style."""
        if intensities is None or len(times) == 0:
            return
        show_exp = self.chk_show_exp.isChecked()
        show_model = self.chk_show_model.isChecked()
        style = self.ps_plot_style_combo.currentText()
        colors = plt.cm.viridis(np.linspace(0, 1, len(times)))
        for i, t in enumerate(times):
            color = colors[i]
            label = f"t={t:.1f}s"
            if show_exp:
                if style == "Scatter":
                    ax.plot(radii, intensities[i], 'o', color=color, markersize=4, alpha=0.7, label=label)
                elif style == "Scatter+Line":
                    ax.plot(radii, intensities[i], 'o-', color=color, markersize=4, linewidth=1.4, alpha=0.8, label=label)
                else:  # Line
                    ax.plot(radii, intensities[i], '-', color=color, linewidth=1.6, alpha=0.9, label=label)
            if show_model and model_results is not None and i < len(model_results):
                fr = model_results[i]
                if fr is not None and fr.get('time', 0) > 1e-9 and fr.get('D', 0) > 0:
                    D = fr['D']; N = fr['N']; r_eff = fr['r_effective']; t_fit = fr['time']
                    r_fit = np.linspace(max(r_eff, 1e-6), self.radii.max(), 120)
                    I_fit = (N / (4 * np.pi * D * t_fit)) * np.exp(-r_fit**2 / (4 * D * t_fit))
                    ax.plot(r_fit, I_fit, '-', color=color, linewidth=2.0, alpha=0.6)
        ax.set_xlabel('Radial Distance r (µm)')
        ax.set_ylabel('Intensity I')
        ax.set_title('Point Source Model Fit (Radial Profiles)')
        ax.legend(fontsize=8)

    def _compute_roi_mean_timecourse(self, intensities, radii, R_roi=None):
        """Compute mean intensity inside circular ROI up to R_roi for each time."""
        if intensities is None or radii is None:
            return np.array([])
        if R_roi is None:
            R_roi = radii.max()
        mask = radii <= R_roi
        if not np.any(mask):
            return np.zeros(intensities.shape[0])
        r_sel = radii[mask]
        I_sel = intensities[:, mask]
        # ring widths
        dr = np.gradient(r_sel)
        area_weights = 2 * np.pi * r_sel * dr
        denom = np.sum(area_weights)
        if denom <= 0:
            return np.zeros(intensities.shape[0])
        mean_vals = (I_sel * area_weights).sum(axis=1) / denom
        return mean_vals

    def _export_point_results(self):
        """Export point source analysis results and plots."""
        if self.point_source_results is None or len(self.point_source_results) == 0:
            QMessageBox.warning(self, "Warning", "Please run point source fitting first")
            return
        
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if not folder:
            return
        
        try:
            exporter = DataExporter(folder)
            
            # Export analysis data (JSON + CSV)
            # Compute ROI mean intensity if not already available
            roi_mean_for_export = None
            if self.roi_mean_values is not None:
                roi_mean_for_export = self.roi_mean_values
            elif self.radii is not None and self.intensities is not None:
                # Compute from radial profiles
                R_roi = self.ideal_roi_radius_um if self.ideal_roi_radius_um is not None else self.r_source_spin.value()
                roi_mean_for_export = self._compute_roi_mean_timecourse(self.intensities, self.radii, R_roi=R_roi)
            
            exporter.export_point_source_results(
                self.point_source_results,
                self.point_analysis,
                roi_mean_values=roi_mean_for_export
            )
            
            # Export individual radial profile plots
            if self.radii is not None and self.times is not None and self.intensities is not None:
                exporter.export_radial_profile_plots(
                    self.radii,
                    self.times,
                    self.intensities,
                    self.point_source_results
                )
            
            # Export the current figure (4-panel plot)
            fig = self.plot_widget.fig
            fig_path_png = os.path.join(folder, "point_source_analysis.png")
            
            # Save combined PNG
            self.visualizer.save_figure(fig, fig_path_png, dpi=300)
            
            # Save each subplot as separate SVG
            axes = fig.get_axes()
            subplot_names = [
                "radial_profiles",
                "r_eff_evolution", 
                "D_stability",
                "roi_mean_intensity"
            ]
            
            for i, (ax, name) in enumerate(zip(axes, subplot_names)):
                # Create a new figure for this subplot
                extent = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
                subplot_fig = plt.figure(figsize=(extent.width, extent.height))
                subplot_ax = subplot_fig.add_subplot(111)
                
                # Copy all elements from original axis to new axis
                for line in ax.get_lines():
                    subplot_ax.plot(line.get_xdata(), line.get_ydata(), 
                                   color=line.get_color(), 
                                   linestyle=line.get_linestyle(),
                                   marker=line.get_marker(),
                                   markersize=line.get_markersize(),
                                   linewidth=line.get_linewidth(),
                                   alpha=line.get_alpha(),
                                   label=line.get_label())
                
                # Copy axis properties
                subplot_ax.set_xlabel(ax.get_xlabel())
                subplot_ax.set_ylabel(ax.get_ylabel())
                subplot_ax.set_title(ax.get_title())
                subplot_ax.set_xlim(ax.get_xlim())
                subplot_ax.set_ylim(ax.get_ylim())
                subplot_ax.set_xscale(ax.get_xscale())
                subplot_ax.set_yscale(ax.get_yscale())
                
                # Copy grid
                if ax.get_xgridlines()[0].get_visible():
                    subplot_ax.grid(True, alpha=0.3)
                
                # Copy legend if present
                legend = ax.get_legend()
                if legend is not None:
                    subplot_ax.legend(loc='best', fontsize=8)
                
                # Save subplot as SVG
                svg_path = os.path.join(folder, f"point_source_{name}.svg")
                subplot_fig.savefig(svg_path, format='svg', bbox_inches='tight')
                plt.close(subplot_fig)
            
            QMessageBox.information(self, "Complete", 
                f"Analysis results exported to:\n{folder}\n\nFiles included:\n"
                "- point_source_analysis.json (Analysis summary)\n"
                "- point_source_timeseries.csv (Time series data)\n"
                "- point_source_analysis.png (Combined figure)\n"
                "- point_source_*.svg (4 separate SVG plots)\n"
                "- radial_profiles/ (Individual plots per time point)")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")


class DiffusionSourceTab(QWidget):
    """Tab for Diffusion-Source PDE model fitting."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.radii = None
        self.times = None
        self.intensities = None
        self.fit_result = None
        self.initial_params = {}  # From point source fitting
        
        self.visualizer = ResultVisualizer()
        self._init_ui()
        
    def _init_ui(self):
        layout = QHBoxLayout(self)
        
        # Left panel: Plot with scroll
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        self.plot_scroll = QScrollArea()
        # Important: keep widgetResizable disabled so the content can exceed viewport
        # and scrollbars will actually appear.
        self.plot_scroll.setWidgetResizable(False)
        self.plot_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.plot_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self._plot_container = QWidget()
        plot_container_layout = QVBoxLayout(self._plot_container)
        plot_container_layout.setContentsMargins(0, 0, 0, 0)

        self.plot_widget = PlotWidget(self._plot_container, width=8, height=10, dpi=100)
        plot_container_layout.addWidget(self.plot_widget)

        self.plot_scroll.setWidget(self._plot_container)
        left_layout.addWidget(self.plot_scroll, 1)

        self._sync_plot_widget_min_size()

        # Right panel: Controls
        right_panel = QWidget()
        right_panel.setMaximumWidth(400)
        right_layout = QVBoxLayout(right_panel)
        
        # Initial parameters group
        init_group = QGroupBox("1. Initial Parameter Settings")
        init_layout = QFormLayout(init_group)
        
        self.D_spin = QDoubleSpinBox()
        self.D_spin.setRange(0.01, 100.0)
        self.D_spin.setValue(1.0)
        self.D_spin.setDecimals(3)
        self.D_spin.setSuffix(" µm²/s")
        init_layout.addRow("Diffusion Coefficient D:", self.D_spin)
        # Lock D checkbox
        self.chk_lock_D = QCheckBox("Lock D during fitting (use current value)")
        self.chk_lock_D.setChecked(False)
        init_layout.addRow(self.chk_lock_D)

        self.chk_baseline_subtract = QCheckBox("Subtract t=0 baseline before fitting (and clip to non-negative)")
        self.chk_baseline_subtract.setChecked(True)
        init_layout.addRow(self.chk_baseline_subtract)
        
        # Display options
        self.time_select_edit = QLineEdit()
        self.time_select_edit.setPlaceholderText("Example: 0,3,5 (frame indices), leave empty=all")
        self.plot_style_combo = QComboBox()
        self.plot_style_combo.addItems(["Scatter", "Scatter+Line", "Line"])
        
        display_group = QGroupBox("Display Options")
        display_layout = QFormLayout(display_group)
        display_layout.addRow("Display Times (frame indices):", self.time_select_edit)
        display_layout.addRow("Curve Style:", self.plot_style_combo)
        right_layout.addWidget(display_group)
        # Refresh plot on changes
        self.time_select_edit.editingFinished.connect(self._plot_experimental_data)
        self.plot_style_combo.currentIndexChanged.connect(self._plot_experimental_data)
        self.chk_baseline_subtract.stateChanged.connect(self._plot_experimental_data)
        
        self.Rp_spin = QDoubleSpinBox()
        self.Rp_spin.setRange(0.1, 50.0)
        self.Rp_spin.setValue(2.0)
        self.Rp_spin.setDecimals(2)
        self.Rp_spin.setSuffix(" µm")
        init_layout.addRow("Pore Radius Rp:", self.Rp_spin)
        
        self.J0_spin = QDoubleSpinBox()
        self.J0_spin.setRange(1e-6, 1e8)
        self.J0_spin.setValue(100.0)
        self.J0_spin.setDecimals(2)
        init_layout.addRow("Initial Flux J0:", self.J0_spin)
        
        self.tau_spin = QDoubleSpinBox()
        self.tau_spin.setRange(1.0, 1000.0)
        self.tau_spin.setValue(50.0)
        self.tau_spin.setDecimals(1)
        self.tau_spin.setSuffix(" s")
        init_layout.addRow("Healing Time τh:", self.tau_spin)
        
        self.btn_use_point_params = QPushButton("Use Point Source Fitting Results")
        self.btn_use_point_params.clicked.connect(self._use_point_source_params)
        init_layout.addRow(self.btn_use_point_params)
        
        right_layout.addWidget(init_group)
        
        # Fitting group
        fit_group = QGroupBox("2. Model Fitting")
        fit_layout = QVBoxLayout(fit_group)
        
        self.btn_run_fit = QPushButton("Run Diffusion-Source Model Fitting")
        self.btn_run_fit.clicked.connect(self._run_fitting)
        fit_layout.addWidget(self.btn_run_fit)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        fit_layout.addWidget(self.progress_bar)
        
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("Fitting results will be displayed here...")
        self.result_text.setMaximumHeight(200)
        fit_layout.addWidget(self.result_text)
        
        right_layout.addWidget(fit_group)
        
        # Export group
        export_group = QGroupBox("3. Export Results")
        export_layout = QVBoxLayout(export_group)
        
        self.btn_export = QPushButton("Export Analysis Report & Plots")
        self.btn_export.clicked.connect(self._export_results)
        export_layout.addWidget(self.btn_export)
        
        right_layout.addWidget(export_group)
        right_layout.addStretch()
        
        # Add to splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([800, 400])
        
        layout.addWidget(splitter)

    def _sync_plot_widget_min_size(self):
        """Sync PlotWidget minimum size from Matplotlib figure size to enable scrolling."""
        try:
            dpi = float(self.plot_widget.fig.get_dpi())
            w_in, h_in = self.plot_widget.fig.get_size_inches()
            w_px = int(w_in * dpi)
            h_px = int(h_in * dpi)
            self.plot_widget.setMinimumSize(w_px, h_px)
            if hasattr(self, '_plot_container') and self._plot_container is not None:
                self._plot_container.setMinimumSize(w_px, h_px)
        except Exception:
            pass
        
    def set_data(self, radii: np.ndarray, times: np.ndarray, intensities: np.ndarray):
        """Set experimental data for fitting."""
        self.radii = radii
        self.times = times
        self.intensities = intensities
        
        # Plot raw data
        self._plot_experimental_data()
        
    def set_initial_params(self, params: dict):
        """Set initial parameters from point source fitting."""
        self.initial_params = params
        if 'D' in params:
            self.D_spin.setValue(params['D'])
        if 'r_source' in params:
            self.Rp_spin.setValue(params['r_source'])
        if 'S0' in params:
            self.J0_spin.setValue(params['S0'])
        if 'alpha' in params and params['alpha'] > 0:
            self.tau_spin.setValue(1.0 / params['alpha'])
            
    def _use_point_source_params(self):
        """Load parameters from point source fitting results."""
        if self.initial_params:
            self.set_initial_params(self.initial_params)
            QMessageBox.information(self, "Parameters Loaded", "Initial parameters loaded from point source fitting results")
        else:
            QMessageBox.warning(self, "Warning", "Please run point source fitting in Tab 2 first")
            
    def _plot_experimental_data(self):
        """Plot the experimental radial profiles."""
        if self.radii is None:
            return
            
        fig = self.plot_widget.fig
        fig.clear()
        ax = fig.add_subplot(111)
        
        intensities = self._get_intensities_for_fit()
        t_idx = self._get_selected_time_indices()
        radii = self.radii
        times = self.times[t_idx]
        intensities_sel = intensities[t_idx]
        self._plot_profiles_with_style(ax, radii, times, intensities_sel, None)
        
        self.plot_widget.update_plot()
        
    def _run_fitting(self):
        """Run the diffusion-source model fitting."""
        if self.radii is None:
            QMessageBox.warning(self, "Warning", "Please extract experimental data first")
            return
            
        from diffusion_source_solver import DiffusionSourceFitter
        
        self.btn_run_fit.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate
        self.result_text.clear()
        self.result_text.append("Running diffusion-source model fitting...")
        QApplication.processEvents()
        
        try:
            # Get initial guess from UI
            initial_guess = {
                'D': self.D_spin.value(),
                'R_p': self.Rp_spin.value(),
                'J0': self.J0_spin.value(),
                'tau_h': self.tau_spin.value()
            }
            
            # Create fitter with appropriate grid
            r_max = self.radii.max()
            fitter = DiffusionSourceFitter(r_max=r_max, n_r=100)

            # Use baseline-corrected intensities if enabled
            intensities_fit = self._get_intensities_for_fit()
            
            # Bounds (optionally lock D)
            bounds = None
            if self.chk_lock_D.isChecked():
                d_val = self.D_spin.value()
                eps = max(1e-6, d_val * 1e-6)  # tiny cushion to satisfy lb < ub
                d_lb = max(0.01, d_val - eps)
                d_ub = min(100.0, d_val + eps)
                # Ensure strictly increasing
                if d_lb >= d_ub:
                    d_lb = max(0.01, d_val - 1e-4)
                    d_ub = min(100.0, d_val + 1e-4)
                bounds = {
                    'D': (d_lb, d_ub),
                    'R_p': (0.1, 50.0),
                    'J0': (1e-6, 1e8),
                    'tau_h': (1.0, 1000.0)
                }
            
            # Run fitting
            self.fit_result = fitter.fit(
                self.radii, self.times, intensities_fit,
                initial_guess,
                bounds=bounds
            )
            
            # Display results
            self.result_text.clear()
            self.result_text.append("=== Diffusion-Source Model Fitting Results ===\n")
            self.result_text.append(f"Diffusion Coefficient D: {self.fit_result['D']:.4f} µm²/s")
            self.result_text.append(f"Pore Radius Rp: {self.fit_result['R_p']:.3f} µm")
            self.result_text.append(f"Pore Area: {self.fit_result['pore_area']:.3f} µm²")
            self.result_text.append(f"Initial Flux J0: {self.fit_result['J0']:.2e}")
            self.result_text.append(f"Healing Time τh: {self.fit_result['tau_h']:.1f} s")
            self.result_text.append(f"\nR²: {self.fit_result['R2']:.4f}")
            self.result_text.append(f"RMSE: {self.fit_result['RMSE']:.4f}")
            
            # Plot results
            self._plot_fit_results()
            
        except Exception as e:
            self.result_text.append(f"\nFitting failed: {e}")
            logger.error(f"Diffusion-source fitting failed: {e}")
            
        finally:
            self.btn_run_fit.setEnabled(True)
            self.progress_bar.setVisible(False)
            
    def _plot_fit_results(self):
        """Plot the fitting results: experimental vs model."""
        if self.fit_result is None:
            return
            
        fig = self.plot_widget.fig
        fig.clear()
        
        gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 0])
        ax4 = fig.add_subplot(gs[1, 1])
        
        I_model = self.fit_result['I_model']
        I_exp_plot = self._get_intensities_for_fit()
        
        # Plot 1: Experimental radial profiles
        t_idx = self._get_selected_time_indices()
        times_sel = self.times[t_idx]
        I_exp_sel = I_exp_plot[t_idx]
        I_model_sel = I_model[t_idx]
        self._plot_profiles_with_style(ax1, self.radii, times_sel, I_exp_sel, I_model_sel)
        
        ax1.axvline(self.fit_result['R_p'], color='red', linestyle='--', 
                   label=f"Rp = {self.fit_result['R_p']:.2f} µm")
        ax1.set_xlabel('Radial Distance r (µm)')
        ax1.set_ylabel('Intensity I')
        ax1.set_title('Experimental (dots) vs Model (lines)')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Residual map
        residuals = I_exp_plot - I_model
        im = ax2.imshow(residuals, aspect='auto', cmap='RdBu_r',
                       extent=[self.radii[0], self.radii[-1], self.times[-1], self.times[0]])
        ax2.set_xlabel('Radial Distance r (µm)')
        ax2.set_ylabel('Time t (s)')
        ax2.set_title('Residuals (Exp - Model)')
        fig.colorbar(im, ax=ax2, shrink=0.8)
        
        # Plot 3: Flux decay curve
        t_plot = np.linspace(0, self.times.max(), 100)
        J = self.fit_result['J0'] * np.exp(-t_plot / self.fit_result['tau_h'])
        ax3.plot(t_plot, J, 'b-', linewidth=2)
        ax3.axvline(self.fit_result['tau_h'], color='red', linestyle='--',
                   label=f"τh = {self.fit_result['tau_h']:.1f} s")
        ax3.set_xlabel('Time t (s)')
        ax3.set_ylabel('Flux J(t)')
        ax3.set_title('Source Flux Decay')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Parameter summary text
        ax4.axis('off')
        summary_text = (
            f"Diffusion-Source Model Results\n"
            f"{'='*35}\n\n"
            f"Diffusion Coefficient D:\n  {self.fit_result['D']:.4f} µm²/s\n\n"
            f"Pore Radius Rp:\n  {self.fit_result['R_p']:.3f} µm\n\n"
            f"Pore Area:\n  {self.fit_result['pore_area']:.3f} µm²\n\n"
            f"Healing Time τh:\n  {self.fit_result['tau_h']:.1f} s\n\n"
            f"Initial Flux J0:\n  {self.fit_result['J0']:.2e}\n\n"
            f"Fit Quality:\n  R² = {self.fit_result['R2']:.4f}\n  RMSE = {self.fit_result['RMSE']:.4f}"
        )
        ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        fig.tight_layout()
        self.plot_widget.update_plot()
        
    def _get_intensities_for_fit(self) -> np.ndarray:
        """Return intensities with optional baseline subtraction (t=0) and non-negative clipping."""
        if self.intensities is None:
            return None
        intensities = np.array(self.intensities, copy=True)
        if self.chk_baseline_subtract.isChecked() and len(self.times) > 0:
            # Use the first frame as baseline (t≈0). Subtract per-radius baseline.
            baseline = intensities[0].copy()
            intensities = intensities - baseline[None, :]
            intensities = np.maximum(intensities, 0.0)
        return intensities

    def _get_selected_time_indices(self) -> np.ndarray:
        """Parse frame indices (comma-separated) and return indices into self.times."""
        if self.times is None:
            return np.arange(0)
        text = self.time_select_edit.text().strip()
        if not text:
            return np.arange(len(self.times))
        try:
            idx_list = []
            for part in text.split(','):
                val = part.strip()
                if not val:
                    continue
                idx = int(float(val))
                if 0 <= idx < len(self.times):
                    idx_list.append(idx)
            if len(idx_list) == 0:
                return np.arange(len(self.times))
            return np.unique(idx_list)
        except Exception:
            return np.arange(len(self.times))

    def _plot_profiles_with_style(self, ax, radii, times, intensities, I_model=None):
        """Plot radial profiles with chosen style (scatter / point-line / line)."""
        if intensities is None or len(times) == 0:
            return
        style = self.plot_style_combo.currentText()
        colors = plt.cm.viridis(np.linspace(0, 1, len(times)))
        for i, t in enumerate(times):
            y = intensities[i]
            label = f"t={t:.1f}s"
            if style == "Scatter":
                ax.plot(radii, y, 'o', color=colors[i], markersize=4, alpha=0.7, label=label)
            elif style == "Scatter+Line":
                ax.plot(radii, y, 'o-', color=colors[i], markersize=4, linewidth=1.4, alpha=0.8, label=label)
            else:  # Line
                ax.plot(radii, y, '-', color=colors[i], linewidth=1.6, alpha=0.9, label=label)
            if I_model is not None:
                ax.plot(radii, I_model[i], '-', color=colors[i], linewidth=2.0, alpha=0.6)
        ax.legend(fontsize=8)
        ax.set_xlabel('Radial Distance r (µm)')
        ax.set_ylabel('Intensity I')

    def _export_results(self):
        """Export diffusion-source model results."""
        if self.fit_result is None:
            QMessageBox.warning(self, "Warning", "Please run model fitting first")
            return
            
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if not folder:
            return
            
        try:
            import json
            
            # Export parameters to JSON
            result_dict = {
                'D': float(self.fit_result['D']),
                'R_p': float(self.fit_result['R_p']),
                'pore_area': float(self.fit_result['pore_area']),
                'J0': float(self.fit_result['J0']),
                'tau_h': float(self.fit_result['tau_h']),
                'R2': float(self.fit_result['R2']),
                'RMSE': float(self.fit_result['RMSE'])
            }
            
            json_path = os.path.join(folder, "diffusion_source_results.json")
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, indent=2, ensure_ascii=False)
            
            # Export figure
            fig = self.plot_widget.fig
            fig_path_png = os.path.join(folder, "diffusion_source_analysis.png")
            fig_path_svg = os.path.join(folder, "diffusion_source_analysis.svg")
            
            self.visualizer.save_figure(fig, fig_path_png, dpi=300)
            self.visualizer.save_figure(fig, fig_path_svg, format='svg')
            
            QMessageBox.information(self, "Complete",
                f"Results exported to:\n{folder}\n\nFiles included:\n"
                "- diffusion_source_results.json\n"
                "- diffusion_source_analysis.png\n"
                "- diffusion_source_analysis.svg")
                
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")


class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Diffusion Model Fitting Tool")
        self.setMinimumSize(1200, 800)
        
        self._init_ui()
        
    def _init_ui(self):
        # Create central widget with tabs
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        
        # Tab widget
        self.tabs = QTabWidget()
        
        # Data extraction tab
        self.data_tab = DataExtractionTab()
        self.tabs.addTab(self.data_tab, "1. Data Extraction")
        
        # Model fitting tab (Point Source)
        self.fitting_tab = ModelFittingTab()
        self.tabs.addTab(self.fitting_tab, "2. Point Source Fitting")
        
        # Connect tabs
        self.data_tab.data_extracted.connect(self._on_data_extracted)
        self.data_tab.roi_mean_extracted.connect(self.fitting_tab.set_roi_mean_timecourse)
        
        layout.addWidget(self.tabs)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")
        
    def _on_data_extracted(self, radii, times, intensities):
        """Handle extracted data."""
        self.fitting_tab.set_data(radii, times, intensities)
        self.tabs.setCurrentIndex(1)  # Switch to fitting tab
        self.status_bar.showMessage("Data extracted, please proceed with fitting")


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Set font
    font = QFont("Microsoft YaHei", 9)
    app.setFont(font)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
