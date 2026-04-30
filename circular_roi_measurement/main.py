import sys
import os
import time
import logging
import json
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QFileDialog, QProgressBar, QCheckBox, 
                             QSpinBox, QDoubleSpinBox, QComboBox, QListWidget, QGroupBox, 
                             QMessageBox, QSplitter, QFrame, QSlider)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QAction, QIcon

from core.image_loader import ImageLoader
from core.image_aligner import ImageAligner
from core.roi_manager import ROIManager
from core.measurement_engine import MeasurementEngine
from core.result_exporter import ResultExporter
from ui.zoomable_canvas import ZoomableCanvas

# Worker Thread for Alignment
class AlignmentWorker(QThread):
    progress = pyqtSignal(int, int) # current, total
    finished = pyqtSignal(str) # message
    
    def __init__(self, loader, aligner, reference_idx):
        super().__init__()
        self.loader = loader
        self.aligner = aligner
        self.reference_idx = reference_idx
        self.is_cancelled = False
        self.elapsed_s = 0.0
        
    def run(self):
        t0 = time.perf_counter()
        total = self.loader.get_total_frames()
        ref_frame = self.loader.get_frame(self.reference_idx)
        if ref_frame is None:
            self.finished.emit("Failed to load reference frame.")
            return
            
        self.aligner.set_reference_frame(ref_frame, self.reference_idx)
        
        for i in range(total):
            if self.is_cancelled:
                break
                
            frame = self.loader.get_frame(i)
            if frame is not None:
                self.aligner.calculate_offset(frame, i)
            
            self.progress.emit(i + 1, total)

        self.elapsed_s = time.perf_counter() - t0
        if self.is_cancelled:
            self.finished.emit(f"Alignment cancelled. ({self.elapsed_s:.2f}s)")
        else:
            self.finished.emit(f"Alignment completed. ({self.elapsed_s:.2f}s)")

    def cancel(self):
        self.is_cancelled = True

# Worker Thread for Measurement
class MeasurementWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object) # results list
    
    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.is_cancelled = False
        
    def run(self):
        def callback(current, total):
            self.progress.emit(current, total)
            
        results = self.engine.process_all_frames(progress_callback=callback)
        self.finished.emit(results)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Circular ROI Fluorescence Measurement")
        self.resize(1200, 800)
        
        # Components
        self.loader = ImageLoader()
        self.aligner = ImageAligner()
        self.roi_manager = ROIManager()
        self.engine = MeasurementEngine(self.loader, self.aligner, self.roi_manager)
        
        # State
        self.current_frame_idx = 0
        self.is_aligned = False
        self.arw_folder_path = None  # Path to ARW files folder
        self.image_folder_path = None  # Path to image directory
        
        self.setup_ui()
        
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Left Control Panel
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_panel.setFixedWidth(300)
        
        # 1. File Management
        file_group = QGroupBox("File Management")
        file_layout = QVBoxLayout()
        self.load_btn = QPushButton("Load Images")
        self.load_btn.clicked.connect(self.load_images)
        self.file_info_label = QLabel("No images loaded")
        
        # ARW folder selection
        arw_folder_layout = QHBoxLayout()
        arw_folder_label = QLabel("ARW Folder:")
        self.arw_folder_display = QLabel("Not selected")
        self.arw_folder_display.setStyleSheet("color: gray;")
        arw_browse_btn = QPushButton("Browse...")
        arw_browse_btn.clicked.connect(self.select_arw_folder)
        arw_clear_btn = QPushButton("Clear")
        arw_clear_btn.clicked.connect(self.clear_arw_folder)
        
        arw_folder_layout.addWidget(arw_folder_label)
        arw_folder_layout.addWidget(self.arw_folder_display, 1)
        arw_folder_layout.addWidget(arw_browse_btn)
        arw_folder_layout.addWidget(arw_clear_btn)
        
        file_layout.addWidget(self.load_btn)
        file_layout.addLayout(arw_folder_layout)
        file_layout.addWidget(self.file_info_label)
        
        # Project save/load/new buttons
        project_btns_layout = QHBoxLayout()
        self.new_project_btn = QPushButton("New Project")
        self.new_project_btn.clicked.connect(self.new_project)
        self.save_project_btn = QPushButton("Save Project")
        self.save_project_btn.clicked.connect(self.save_project)
        self.load_project_btn = QPushButton("Load Project")
        self.load_project_btn.clicked.connect(self.load_project)
        project_btns_layout.addWidget(self.new_project_btn)
        project_btns_layout.addWidget(self.save_project_btn)
        project_btns_layout.addWidget(self.load_project_btn)
        file_layout.addLayout(project_btns_layout)
        
        file_group.setLayout(file_layout)
        control_layout.addWidget(file_group)
        
        # 2. Alignment Settings
        align_group = QGroupBox("Alignment")
        align_layout = QVBoxLayout()
        self.align_check = QCheckBox("Enable Alignment")
        self.align_check.setChecked(True)
        
        # Algorithm selection
        algo_layout = QHBoxLayout()
        algo_layout.addWidget(QLabel("Algorithm:"))
        self.align_algo_combo = QComboBox()
        self.align_algo_combo.addItems([
            "Phase Corr (fast)",
            "ECC (robust)",
            "Cross-Corr (noisy)"
        ])
        self.align_algo_combo.setCurrentIndex(2)  # Default to Cross-Corr for noisy images
        self.align_algo_combo.setToolTip(
            "Phase Corr: Fast, good for high-contrast images\n"
            "ECC: Robust to illumination changes, slower\n"
            "Cross-Corr: Best for noisy/dim fluorescence images"
        )
        algo_layout.addWidget(self.align_algo_combo)

        # Downsample option
        ds_layout = QHBoxLayout()
        ds_layout.addWidget(QLabel("Downsample:"))
        self.align_downsample_combo = QComboBox()
        self.align_downsample_combo.addItems(["Off (1x)", "2x"])
        self.align_downsample_combo.setCurrentIndex(1)  # Default 2x for speed
        ds_layout.addWidget(self.align_downsample_combo)
        
        ref_layout = QHBoxLayout()
        ref_layout.addWidget(QLabel("Ref Frame:"))
        self.ref_frame_spin = QSpinBox()
        self.ref_frame_spin.setRange(0, 0)
        ref_layout.addWidget(self.ref_frame_spin)
        
        self.align_btn = QPushButton("Run Alignment")
        self.align_btn.clicked.connect(self.run_alignment)
        self.align_status_label = QLabel("Not aligned")
        
        self.align_preview_check = QCheckBox("Show Alignment Preview")
        self.align_preview_check.setChecked(False)
        self.align_preview_check.setEnabled(False)  # Disabled until alignment is done
        self.align_preview_check.toggled.connect(self.toggle_alignment_preview)
        
        align_layout.addWidget(self.align_check)
        align_layout.addLayout(algo_layout)
        align_layout.addLayout(ds_layout)
        align_layout.addLayout(ref_layout)
        align_layout.addWidget(self.align_btn)
        align_layout.addWidget(self.align_status_label)
        align_layout.addWidget(self.align_preview_check)
        align_group.setLayout(align_layout)
        control_layout.addWidget(align_group)
        
        # 3. ROI Management
        roi_group = QGroupBox("ROI Management")
        roi_layout = QVBoxLayout()
        
        # Radius preset selector
        radius_layout = QHBoxLayout()
        radius_layout.addWidget(QLabel("Radius:"))
        self.radius_preset_combo = QComboBox()
        self.radius_preset_combo.addItems(["5 px", "10 px", "15 px", "20 px", "Custom"])
        self.radius_preset_combo.setCurrentIndex(1)  # Default 10px
        self.radius_preset_combo.currentIndexChanged.connect(self.on_radius_preset_changed)
        radius_layout.addWidget(self.radius_preset_combo)
        
        self.custom_radius_spin = QSpinBox()
        self.custom_radius_spin.setRange(1, 500)
        self.custom_radius_spin.setValue(10)
        self.custom_radius_spin.setEnabled(False)
        self.custom_radius_spin.valueChanged.connect(self.on_custom_radius_changed)
        radius_layout.addWidget(self.custom_radius_spin)
        
        self.roi_list = QListWidget()
        self.roi_list.itemClicked.connect(self.on_roi_list_click)
        
        roi_btns_layout = QHBoxLayout()
        self.draw_roi_btn = QPushButton("Draw ROI")
        self.draw_roi_btn.setCheckable(True)
        self.draw_roi_btn.clicked.connect(self.toggle_drawing_mode)
        self.delete_roi_btn = QPushButton("Delete ROI")
        self.delete_roi_btn.clicked.connect(self.delete_selected_roi)
        roi_btns_layout.addWidget(self.draw_roi_btn)
        roi_btns_layout.addWidget(self.delete_roi_btn)
        
        roi_layout.addLayout(radius_layout)
        roi_layout.addWidget(self.roi_list)
        roi_layout.addLayout(roi_btns_layout)
        roi_group.setLayout(roi_layout)
        control_layout.addWidget(roi_group)
        
        # 4. Measurement
        measure_group = QGroupBox("Measurement")
        measure_layout = QVBoxLayout()
        
        self.bg_sub_check = QCheckBox("Background Subtraction")
        
        # Timestamp status indicator
        self.timestamp_status_label = QLabel("Timestamps: Not loaded")
        self.timestamp_status_label.setStyleSheet("color: gray;")
        
        # Fallback interval (only used when timestamps unavailable)
        fallback_layout = QHBoxLayout()
        self.time_interval_spin = QDoubleSpinBox()
        self.time_interval_spin.setPrefix("Fallback Interval: ")
        self.time_interval_spin.setSuffix(" s")
        self.time_interval_spin.setValue(1.0)
        self.time_interval_spin.setToolTip("Used only when image timestamps are unavailable")
        self.time_interval_spin.setEnabled(False)  # Disabled by default, enabled when no timestamps
        fallback_layout.addWidget(self.time_interval_spin)
        
        self.measure_btn = QPushButton("Run Measurement")
        self.measure_btn.clicked.connect(self.run_measurement)
        
        measure_layout.addWidget(self.bg_sub_check)
        measure_layout.addWidget(self.timestamp_status_label)
        measure_layout.addLayout(fallback_layout)
        measure_layout.addWidget(self.measure_btn)
        measure_group.setLayout(measure_layout)
        control_layout.addWidget(measure_group)
        
        # 5. Contrast Control
        contrast_group = QGroupBox("Display Contrast")
        contrast_layout = QVBoxLayout()
        
        self.auto_contrast_check = QCheckBox("Auto-Scale (Per Frame)")
        self.auto_contrast_check.setChecked(True)
        self.auto_contrast_check.toggled.connect(self.toggle_contrast_mode)
        
        contrast_grid = QHBoxLayout()
        
        self.contrast_min_spin = QDoubleSpinBox()
        self.contrast_min_spin.setPrefix("Min: ")
        self.contrast_min_spin.setRange(-1e9, 1e9)
        self.contrast_min_spin.setDecimals(1)
        self.contrast_min_spin.setEnabled(False)
        self.contrast_min_spin.valueChanged.connect(self.update_canvas_contrast)
        
        self.contrast_max_spin = QDoubleSpinBox()
        self.contrast_max_spin.setPrefix("Max: ")
        self.contrast_max_spin.setRange(-1e9, 1e9)
        self.contrast_max_spin.setDecimals(1)
        self.contrast_max_spin.setEnabled(False)
        self.contrast_max_spin.valueChanged.connect(self.update_canvas_contrast)
        
        contrast_grid.addWidget(self.contrast_min_spin)
        contrast_grid.addWidget(self.contrast_max_spin)
        
        contrast_layout.addWidget(self.auto_contrast_check)
        contrast_layout.addLayout(contrast_grid)
        contrast_group.setLayout(contrast_layout)
        control_layout.addWidget(contrast_group)

        # 6. Export
        export_group = QGroupBox("Export")
        export_layout = QVBoxLayout()
        self.export_btn = QPushButton("Export Results")
        self.export_btn.clicked.connect(self.export_results)
        self.export_btn.setEnabled(False)
        export_layout.addWidget(self.export_btn)
        export_group.setLayout(export_layout)
        control_layout.addWidget(export_group)
        
        control_layout.addStretch()
        
        # Progress Bar
        self.progress_bar = QProgressBar()
        control_layout.addWidget(self.progress_bar)
        
        # Right Canvas Area
        canvas_panel = QWidget()
        canvas_layout = QVBoxLayout(canvas_panel)
        
        self.canvas = ZoomableCanvas()
        self.canvas.roi_changed.connect(self.on_canvas_roi_changed)
        self.canvas.roi_selected.connect(self.on_canvas_roi_selected)
        
        # Frame Slider and Timestamp Display
        slider_layout = QHBoxLayout()
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.valueChanged.connect(self.change_frame)
        self.frame_label = QLabel("Frame: 0/0")
        self.timestamp_label = QLabel("Time: --")
        slider_layout.addWidget(QLabel("Frame:"))
        slider_layout.addWidget(self.frame_slider)
        slider_layout.addWidget(self.frame_label)
        slider_layout.addWidget(self.timestamp_label)
        
        canvas_layout.addWidget(self.canvas)
        canvas_layout.addLayout(slider_layout)
        
        # Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(control_panel)
        splitter.addWidget(canvas_panel)
        splitter.setStretchFactor(1, 1)
        
        main_layout.addWidget(splitter)
        
        # Initialize
        self.measurement_results = None

    def select_arw_folder(self):
        directory = QFileDialog.getExistingDirectory(self, "Select ARW Files Folder")
        if directory:
            self.arw_folder_path = directory
            self.arw_folder_display.setText(os.path.basename(directory))
            self.arw_folder_display.setStyleSheet("color: black;")
            
            # If images already loaded, rebuild ARW index and extract ALL timestamps at once
            if self.loader.get_total_frames() > 0:
                self.loader.arw_folder = directory
                self.loader._arw_index = {}
                if os.path.isdir(directory):
                    self.loader._build_arw_index(directory)
                # Extract ALL timestamps at once (not lazy)
                self.loader.extract_all_timestamps()
                # Update timestamp status
                self.update_timestamp_status()
                # Refresh current frame to show updated timestamp source
                self.change_frame(self.current_frame_idx)
            
    def clear_arw_folder(self):
        self.arw_folder_path = None
        self.arw_folder_display.setText("Not selected")
        self.arw_folder_display.setStyleSheet("color: gray;")
        
        # If images already loaded, clear ARW index and re-extract ALL timestamps (TIF fallback)
        if self.loader.get_total_frames() > 0:
            self.loader.arw_folder = None
            self.loader._arw_index = {}
            # Re-extract ALL timestamps at once (will fall back to TIF)
            self.loader.extract_all_timestamps()
            # Update timestamp status
            self.update_timestamp_status()
            # Refresh current frame to show updated timestamp source
            self.change_frame(self.current_frame_idx)

    def update_timestamp_status(self):
        """Update the timestamp status label based on loaded timestamps."""
        total_frames = self.loader.get_total_frames()
        if total_frames == 0:
            self.timestamp_status_label.setText("Timestamps: Not loaded")
            self.timestamp_status_label.setStyleSheet("color: gray;")
            self.time_interval_spin.setEnabled(True)
            return
        
        # Count frames with valid timestamps
        valid_count = sum(1 for ts in self.loader.timestamps.values() if ts is not None)
        
        if valid_count == total_frames:
            self.timestamp_status_label.setText(f"✓ Timestamps: {valid_count}/{total_frames} (auto)")
            self.timestamp_status_label.setStyleSheet("color: green;")
            self.time_interval_spin.setEnabled(False)  # Disable fallback, timestamps available
        elif valid_count > 0:
            self.timestamp_status_label.setText(f"⚠ Timestamps: {valid_count}/{total_frames} (partial)")
            self.timestamp_status_label.setStyleSheet("color: orange;")
            self.time_interval_spin.setEnabled(True)  # Enable fallback for missing timestamps
        else:
            self.timestamp_status_label.setText(f"✗ Timestamps: None available")
            self.timestamp_status_label.setStyleSheet("color: red;")
            self.time_interval_spin.setEnabled(True)  # Enable fallback
    
    def load_images(self):
        directory = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        if directory:
            count, msg = self.loader.load_directory(directory, arw_folder=self.arw_folder_path)
            if count > 0:
                self.file_info_label.setText(f"Loaded {count} frames\n{self.loader.image_shape}")
                self.frame_slider.setRange(0, count - 1)
                self.ref_frame_spin.setRange(0, count - 1)
                
                # Only extract timestamps if ARW folder is already set
                if self.arw_folder_path and os.path.isdir(self.arw_folder_path):
                    self.loader.extract_all_timestamps()
                
                # Update timestamp status
                self.update_timestamp_status()
                
                # Initialize contrast controls based on first frame
                first_frame = self.loader.get_frame(0)
                if first_frame is not None:
                    p1 = float(np.percentile(first_frame, 1))
                    p99 = float(np.percentile(first_frame, 99))
                    
                    self.contrast_min_spin.blockSignals(True)
                    self.contrast_max_spin.blockSignals(True)
                    self.contrast_min_spin.setValue(p1)
                    self.contrast_max_spin.setValue(p99)
                    self.contrast_min_spin.blockSignals(False)
                    self.contrast_max_spin.blockSignals(False)
                
                self.change_frame(0)
                self.aligner.clear()
                self.align_status_label.setText("Not aligned")
                self.is_aligned = False
            else:
                QMessageBox.warning(self, "Load Error", msg)

    def change_frame(self, index):
        self.current_frame_idx = index
        self.frame_slider.setValue(index)
        self.frame_label.setText(f"Frame: {index + 1}/{self.loader.get_total_frames()}")
        
        # Update timestamp display
        timestamp, ts_source, ts_path = self.loader.get_timestamp_info(index)
        elapsed_time = self.loader.get_elapsed_time(index)
        if timestamp and elapsed_time is not None:
            time_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
            src = ts_source.upper() if ts_source else "--"
            self.timestamp_label.setText(f"Time: {time_str} (t={elapsed_time:.1f}s, {src})")
        elif timestamp:
            time_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
            src = ts_source.upper() if ts_source else "--"
            self.timestamp_label.setText(f"Time: {time_str} ({src})")
        else:
            self.timestamp_label.setText("Time: --")
        
        frame = self.loader.get_frame(index)
        if frame is not None:
            # Apply alignment if preview is enabled
            display_frame = frame
            if self.align_preview_check.isChecked() and self.is_aligned:
                display_frame = self.aligner.apply_alignment(frame, index)
            
            # Check contrast mode
            if self.auto_contrast_check.isChecked():
                self.canvas.set_image(display_frame, vmin=None, vmax=None)
            else:
                vmin = self.contrast_min_spin.value()
                vmax = self.contrast_max_spin.value()
                self.canvas.set_image(display_frame, vmin=vmin, vmax=vmax)

            # Update ROI positions (no offset needed when showing aligned image)
            self.update_roi_display()

    def toggle_contrast_mode(self, checked):
        is_manual = not checked
        self.contrast_min_spin.setEnabled(is_manual)
        self.contrast_max_spin.setEnabled(is_manual)
        
        # Refresh current frame with new mode
        self.change_frame(self.current_frame_idx)

    def update_canvas_contrast(self):
        if not self.auto_contrast_check.isChecked():
            # Refresh current frame with new manual values
            self.change_frame(self.current_frame_idx)

    def run_alignment(self):
        if self.loader.get_total_frames() == 0:
            return
            
        if not self.align_check.isChecked():
            self.aligner.clear()
            self.is_aligned = False
            self.align_status_label.setText("Alignment disabled")
            return
        
        # Set algorithm based on combo selection
        algo_map = {0: 'phase', 1: 'ecc', 2: 'crosscorr'}
        algo = algo_map.get(self.align_algo_combo.currentIndex(), 'crosscorr')
        self.aligner.set_algorithm(algo)

        # Set downsample factor
        ds_map = {0: 1, 1: 2}
        ds = ds_map.get(self.align_downsample_combo.currentIndex(), 2)
        self.aligner.set_downsample(ds)
            
        self.align_btn.setEnabled(False)
        self.worker = AlignmentWorker(self.loader, self.aligner, self.ref_frame_spin.value())
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.on_alignment_finished)
        self.worker.start()

    def on_alignment_finished(self, msg):
        self.align_btn.setEnabled(True)
        self.align_status_label.setText(msg)
        self.is_aligned = True
        self.align_preview_check.setEnabled(True)  # Enable preview checkbox after alignment
        self.progress_bar.setValue(100)
        QMessageBox.information(self, "Alignment", msg)

    def on_radius_preset_changed(self, index):
        preset_values = [5, 10, 15, 20, -1]  # -1 for custom
        if index < len(preset_values) - 1:
            radius = preset_values[index]
            self.custom_radius_spin.setValue(radius)
            self.custom_radius_spin.setEnabled(False)
            self.canvas.set_fixed_radius(radius)
        else:
            # Custom mode
            self.custom_radius_spin.setEnabled(True)
            self.canvas.set_fixed_radius(self.custom_radius_spin.value())
    
    def on_custom_radius_changed(self, value):
        if self.radius_preset_combo.currentIndex() == 4:  # Custom mode
            self.canvas.set_fixed_radius(value)
    
    def toggle_drawing_mode(self, checked):
        self.canvas.drawing_mode = checked
        if checked:
            # Set fixed radius based on current preset
            preset_index = self.radius_preset_combo.currentIndex()
            if preset_index < 4:
                preset_values = [5, 10, 15, 20]
                self.canvas.set_fixed_radius(preset_values[preset_index])
            else:
                self.canvas.set_fixed_radius(self.custom_radius_spin.value())
            self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.canvas.set_fixed_radius(None)
            self.canvas.setCursor(Qt.CursorShape.ArrowCursor)

    def on_canvas_roi_changed(self, roi_id, x, y, radius):
        # Update ROI manager
        if roi_id is None or roi_id < 0:
            # New ROI - use fixed radius if in drawing mode
            if self.canvas.drawing_mode and self.canvas.fixed_radius is not None:
                radius = self.canvas.fixed_radius
            new_roi = self.roi_manager.add_roi(x, y, radius)
            self.canvas.add_roi_item(new_roi.id, x, y, radius, new_roi.color)
            self.update_roi_list()
        else:
            # Modified ROI
            self.roi_manager.update_roi(roi_id, center_x=x, center_y=y, radius=radius)
            self.update_roi_list()

    def on_canvas_roi_selected(self, roi_id):
        # Highlight in list
        for i in range(self.roi_list.count()):
            item = self.roi_list.item(i)
            if int(item.text().split()[1]) == roi_id:
                self.roi_list.setCurrentItem(item)
                break

    def update_roi_list(self):
        self.roi_list.clear()
        for roi in self.roi_manager.get_all_rois():
            self.roi_list.addItem(f"ROI {roi.id}")

    def on_roi_list_click(self, item):
        roi_id = int(item.text().split()[1])
        # Future: could trigger selection in canvas
        pass

    def delete_selected_roi(self):
        current_item = self.roi_list.currentItem()
        if current_item:
            roi_id = int(current_item.text().split()[1])
            self.roi_manager.remove_roi(roi_id)
            self.canvas.remove_roi_item(roi_id)
            self.update_roi_list()

    def toggle_alignment_preview(self, checked):
        """Toggle alignment preview - refresh frame to show aligned/unaligned image"""
        self.change_frame(self.current_frame_idx)
    
    def update_roi_display(self):
        """Update ROI display positions - reset to original when showing aligned image"""
        if not self.roi_manager.get_all_rois():
            return
        
        # When alignment preview is ON, the image is shifted to align with reference,
        # so ROIs stay at their original positions (no offset needed)
        # When preview is OFF, we could optionally show where ROIs would land on unaligned image
        # For simplicity, always show ROIs at their defined positions
        for roi in self.roi_manager.get_all_rois():
            if roi.id in self.canvas.roi_items:
                item = self.canvas.roi_items[roi.id]
                item.setPos(0, 0)  # Reset to original position
    
    def run_measurement(self):
        if self.loader.get_total_frames() == 0:
            return
        if not self.roi_manager.get_all_rois():
            QMessageBox.warning(self, "Measurement", "Please define at least one ROI.")
            return

        # Set background subtraction and alignment flags on engine
        self.engine.background_subtraction = self.bg_sub_check.isChecked()
        self.engine.enable_alignment = self.align_check.isChecked()
        
        self.measure_btn.setEnabled(False)
        self.measure_worker = MeasurementWorker(self.engine)
        self.measure_worker.progress.connect(self.update_progress)
        self.measure_worker.finished.connect(self.on_measurement_finished)
        self.measure_worker.start()

    def on_measurement_finished(self, results):
        self.measure_btn.setEnabled(True)
        self.measurement_results = results
        self.export_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        QMessageBox.information(self, "Measurement", f"Measurement completed for {len(results)} frames.")

    def export_results(self):
        if not self.measurement_results:
            return
            
        output_dir = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if not output_dir:
            return
            
        exporter = ResultExporter(output_dir)
        
        # Export CSV
        csv_path = exporter.export_csv(self.measurement_results, self.roi_manager, self.time_interval_spin.value())
        
        # Export Slope Summary (linear fit using frames 2-6)
        exporter.export_slope_summary(self.measurement_results, self.roi_manager, start_frame=1, end_frame=5)
        
        # Export Plots
        exporter.export_plots(self.measurement_results, self.roi_manager, self.time_interval_spin.value())
        
        # Export Thumbnails (Threaded?)
        # For now, blocking or we can add another worker.
        # It might take time. Let's ask user.
        reply = QMessageBox.question(self, "Export Thumbnails", "Do you want to generate ROI overlay thumbnails? This may take some time.",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                                     
        if reply == QMessageBox.StandardButton.Yes:
            # We can run this in a thread too ideally
            exporter.export_thumbnails(self.loader, self.aligner, self.roi_manager, 
                                      enable_alignment=self.align_check.isChecked(),
                                      progress_callback=self.update_progress)
            
        QMessageBox.information(self, "Export", f"Results exported to {output_dir}")

    def update_progress(self, current, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)

    def new_project(self):
        """Reset application state for a new project by restarting the process."""
        # Confirm with user
        reply = QMessageBox.question(
            self, 
            "New Project", 
            "This will restart the application to ensure a clean state.\nAre you sure?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        # Restart the application process
        import sys
        import subprocess
        
        QMessageBox.information(self, "New Project", "Application will restart now.")
        
        # Get the current Python executable and script path
        python = sys.executable
        script = sys.argv[0]
        
        # Close the current application
        QApplication.quit()
        
        # Restart the process
        subprocess.Popen([python, script])

    def save_project(self):
        """Save project state: ROIs, timestamps, alignment offsets to JSON."""
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Save Project", "", "Project Files (*.json)"
        )
        if not filepath:
            return
        
        # Collect project data
        image_folder = None
        if self.loader.file_paths:
            image_folder = os.path.dirname(self.loader.file_paths[0])
        
        project = {
            "version": 1,
            "image_folder": image_folder,
            "arw_folder": self.arw_folder_path,
            "rois": [
                {
                    "id": roi.id,
                    "center_x": roi.center_x,
                    "center_y": roi.center_y,
                    "radius": roi.radius,
                    "color": roi.color
                }
                for roi in self.roi_manager.get_all_rois()
            ],
            "timestamps": {
                str(k): v.isoformat() if v else None
                for k, v in self.loader.timestamps.items()
            },
            "timestamp_sources": self.loader._timestamp_sources,
            "alignment": {
                "is_aligned": self.is_aligned,
                "algorithm": self.aligner.algorithm,
                "downsample_factor": self.aligner.downsample_factor,
                "reference_index": self.aligner.reference_index,
                "offsets": {str(k): list(v) for k, v in self.aligner.offsets.items()}
            }
        }
        
        try:
            with open(filepath, 'w') as f:
                json.dump(project, f, indent=2)
            QMessageBox.information(self, "Save Project", f"Project saved to:\n{filepath}")
        except Exception as e:
            QMessageBox.warning(self, "Save Error", f"Failed to save project:\n{e}")

    def load_project(self):
        """Load project state: ROIs, timestamps, alignment offsets from JSON."""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Load Project", "", "Project Files (*.json)"
        )
        if not filepath:
            return
        
        try:
            with open(filepath, 'r') as f:
                project = json.load(f)
        except Exception as e:
            QMessageBox.warning(self, "Load Error", f"Failed to load project:\n{e}")
            return
        
        # Restore ROIs
        self.roi_manager.clear()
        self.canvas.roi_items.clear()
        for roi_data in project.get("rois", []):
            from core.roi_manager import ROI
            roi = ROI(**roi_data)
            self.roi_manager.rois.append(roi)
            if roi.id >= self.roi_manager.next_id:
                self.roi_manager.next_id = roi.id + 1
            # Add to canvas
            self.canvas.add_roi_item(roi.id, roi.center_x, roi.center_y, roi.radius, roi.color)
        self.update_roi_list()
        
        # Restore timestamps
        from datetime import datetime
        ts_data = project.get("timestamps", {})
        self.loader.timestamps = {
            int(k): datetime.fromisoformat(v) if v else None
            for k, v in ts_data.items()
        }
        self.loader._timestamp_sources = project.get("timestamp_sources", {})
        # Convert string keys back to int
        self.loader._timestamp_sources = {
            int(k): v for k, v in self.loader._timestamp_sources.items()
        }
        
        # Restore alignment
        align_data = project.get("alignment", {})
        self.is_aligned = align_data.get("is_aligned", False)
        self.aligner.algorithm = align_data.get("algorithm", "ecc")
        self.aligner.downsample_factor = align_data.get("downsample_factor", 1)
        self.aligner.reference_index = align_data.get("reference_index", 0)
        offsets_data = align_data.get("offsets", {})
        self.aligner.offsets = {int(k): tuple(v) for k, v in offsets_data.items()}
        
        # Update UI state
        if self.is_aligned:
            self.align_preview_check.setEnabled(True)
            self.align_status_label.setText(f"Loaded ({len(self.aligner.offsets)} frames)")
        
        # Restore ARW folder path display
        arw_folder = project.get("arw_folder")
        if arw_folder:
            self.arw_folder_path = arw_folder
            self.arw_folder_display.setText(os.path.basename(arw_folder))
            self.arw_folder_display.setStyleSheet("color: black;")
        
        # Auto-load images from saved folder path
        image_folder = project.get("image_folder")
        if image_folder and os.path.isdir(image_folder):
            count, msg = self.loader.load_directory(image_folder, arw_folder=self.arw_folder_path)
            if count > 0:
                self.file_info_label.setText(f"Loaded {count} frames\n{self.loader.image_shape}")
                self.frame_slider.setRange(0, count - 1)
                self.ref_frame_spin.setRange(0, count - 1)
                
                # Initialize contrast controls
                first_frame = self.loader.get_frame(0)
                if first_frame is not None:
                    p1 = float(np.percentile(first_frame, 1))
                    p99 = float(np.percentile(first_frame, 99))
                    self.contrast_min_spin.blockSignals(True)
                    self.contrast_max_spin.blockSignals(True)
                    self.contrast_min_spin.setValue(p1)
                    self.contrast_max_spin.setValue(p99)
                    self.contrast_min_spin.blockSignals(False)
                    self.contrast_max_spin.blockSignals(False)
                
                # Refresh display
                self.change_frame(self.current_frame_idx)
        
        QMessageBox.information(self, "Load Project", f"Project loaded from:\n{filepath}")

def main():
    logging.basicConfig(
        level=logging.DEBUG,
        format='[%(levelname)s] %(name)s: %(message)s'
    )
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
