"""
Main Window UI for RawTools
PyQt6 interface for batch ARW processing
"""

import os
import sys
import logging
import datetime
from pathlib import Path
from typing import List
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QLabel, QPushButton, QListWidget, QListWidgetItem,
                            QProgressBar, QTextEdit, QFileDialog, QMessageBox,
                            QSplitter, QGroupBox, QCheckBox, QSpinBox)
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QMimeData
from PyQt6.QtGui import QFont, QIcon, QDragEnterEvent, QDropEvent, QDragMoveEvent

from core.raw_processor import RawProcessor
from core.shooting_time import get_best_shooting_datetime_str

class DragDropListWidget(QListWidget):
    """Custom QListWidget that supports drag and drop of files"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        # Remove setDragDropMode to avoid conflicts with custom drag&drop
        
    def dragEnterEvent(self, event: QDragEnterEvent):
        """Handle drag enter event"""
        if event.mimeData().hasUrls():
            # Check if any URLs are ARW files
            urls = event.mimeData().urls()
            has_arw = any(url.toLocalFile().lower().endswith('.arw') for url in urls)
            if has_arw:
                event.acceptProposedAction()
            else:
                event.ignore()
        else:
            event.ignore()
    
    def dragMoveEvent(self, event: QDragMoveEvent):
        """Handle drag move event - required for some widgets"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            has_arw = any(url.toLocalFile().lower().endswith('.arw') for url in urls)
            if has_arw:
                event.acceptProposedAction()
            else:
                event.ignore()
        else:
            event.ignore()
    
    def dropEvent(self, event: QDropEvent):
        """Handle drop event"""
        urls = event.mimeData().urls()
        arw_files = []
        
        for url in urls:
            file_path = url.toLocalFile()
            if file_path and file_path.lower().endswith('.arw'):
                arw_files.append(file_path)
        
        if arw_files:
            # Signal to parent window to add files
            parent = self.parent()
            while parent and not hasattr(parent, 'add_dropped_files'):
                parent = parent.parent()
            
            if parent:
                parent.add_dropped_files(arw_files)
        
        event.acceptProposedAction()

class ProcessingWorker(QThread):
    """Worker thread for batch processing ARW files"""
    
    progress_updated = pyqtSignal(int, int)  # current, total
    file_processed = pyqtSignal(str, str)  # filename, status
    processing_complete = pyqtSignal(bool, str)  # success, message
    log_message = pyqtSignal(str)  # log message
    
    def __init__(self, arw_files: List[str], output_dir: str, for_viewing: bool = False):
        super().__init__()
        self.arw_files = arw_files
        self.output_dir = output_dir
        self.for_viewing = for_viewing
        self.processor = RawProcessor()
        self.is_cancelled = False
        
    def run(self):
        """Process all ARW files using parallel processing"""
        try:
            total_files = len(self.arw_files)
            self.log_message.emit(f"Starting batch processing of {total_files} files using {self.processor.max_threads} threads...")
            
            def progress_callback(current: int, total: int):
                """Callback for progress updates"""
                if not self.is_cancelled:
                    self.progress_updated.emit(current, total)
            
            def file_processed_callback(filename: str, status: str):
                """Callback for individual file completion"""
                if not self.is_cancelled:
                    self.file_processed.emit(filename, status)
                    if "Success" in status:
                        self.log_message.emit(f"✓ Thread completed: {filename}")
                    else:
                        self.log_message.emit(f"✗ Thread failed: {filename}")
            
            # Use parallel processing with file completion callback
            processed_files = self.processor.process_arw_file_parallel(
                self.arw_files, 
                self.output_dir, 
                progress_callback if not self.is_cancelled else None,
                file_processed_callback if not self.is_cancelled else None,
                for_viewing=self.for_viewing
            )
            
            # Report results
            successful = len(processed_files)
            failed = total_files - successful
            
            if self.is_cancelled:
                self.processing_complete.emit(False, "Processing cancelled by user")
            elif failed == 0:
                self.processing_complete.emit(True, f"Successfully processed all {successful} files using {self.processor.max_threads} threads.")
            else:
                self.processing_complete.emit(True, f"Processed {successful} files successfully, {failed} files failed.")
            
        except Exception as e:
            error_msg = f"Batch processing failed: {str(e)}"
            self.log_message.emit(f"✗ {error_msg}")
            self.processing_complete.emit(False, error_msg)
            logging.error(error_msg)
    
    def cancel(self):
        """Cancel processing"""
        self.is_cancelled = True

class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.arw_files = []
        self.worker = None
        self.user_set_output_dir = False  # Track if user manually set output directory
        self.setAcceptDrops(True)  # Enable drag&drop for main window
        self.setup_ui()
        self.setup_logging()
        
    def dragEnterEvent(self, event: QDragEnterEvent):
        """Handle drag enter event for main window"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            has_arw = any(url.toLocalFile().lower().endswith('.arw') for url in urls)
            if has_arw:
                event.acceptProposedAction()
                self.statusBar().showMessage("Drop ARW files here")
            else:
                event.ignore()
        else:
            event.ignore()
    
    def dragMoveEvent(self, event: QDragMoveEvent):
        """Handle drag move event for main window"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            has_arw = any(url.toLocalFile().lower().endswith('.arw') for url in urls)
            if has_arw:
                event.acceptProposedAction()
            else:
                event.ignore()
        else:
            event.ignore()
    
    def dropEvent(self, event: QDropEvent):
        """Handle drop event for main window"""
        print("DEBUG: dropEvent called")  # Debug logging
        urls = event.mimeData().urls()
        arw_files = []
        
        for url in urls:
            file_path = url.toLocalFile()
            print(f"DEBUG: Checking file: {file_path}")  # Debug logging
            if file_path and file_path.lower().endswith('.arw'):
                arw_files.append(file_path)
                print(f"DEBUG: Added ARW file: {file_path}")  # Debug logging
        
        if arw_files:
            print(f"DEBUG: Calling add_dropped_files with {len(arw_files)} files")  # Debug logging
            self.add_dropped_files(arw_files)
        else:
            print("DEBUG: No ARW files found in drop")  # Debug logging
        
        event.acceptProposedAction()
        self.statusBar().showMessage("Ready")
        
    def setup_ui(self):
        """Setup the user interface"""
        self.setWindowTitle("RawTools - Sony ARW Batch Export")
        self.setGeometry(100, 100, 1000, 700)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)
        
        # Left panel - File management
        left_panel = self.create_file_panel()
        splitter.addWidget(left_panel)
        
        # Right panel - Processing controls and log
        right_panel = self.create_processing_panel()
        splitter.addWidget(right_panel)
        
        # Set splitter proportions
        splitter.setSizes([400, 600])
        
        # Status bar
        self.statusBar().showMessage("Ready")
        
    def create_file_panel(self) -> QWidget:
        """Create file management panel"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # File selection group
        file_group = QGroupBox("ARW Files")
        file_layout = QVBoxLayout(file_group)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self.add_files_btn = QPushButton("Add Files")
        self.add_files_btn.clicked.connect(self.add_files)
        button_layout.addWidget(self.add_files_btn)
        
        self.remove_file_btn = QPushButton("Remove Selected")
        self.remove_file_btn.clicked.connect(self.remove_selected_file)
        button_layout.addWidget(self.remove_file_btn)
        
        self.clear_files_btn = QPushButton("Clear All")
        self.clear_files_btn.clicked.connect(self.clear_files)
        button_layout.addWidget(self.clear_files_btn)
        
        file_layout.addLayout(button_layout)
        
        # Timestamp button
        timestamp_button_layout = QHBoxLayout()
        self.show_timestamps_btn = QPushButton("Show Timestamps")
        self.show_timestamps_btn.clicked.connect(self.show_timestamps)
        self.show_timestamps_btn.setEnabled(False)
        timestamp_button_layout.addWidget(self.show_timestamps_btn)
        file_layout.addLayout(timestamp_button_layout)
        
        # File list with drag & drop support
        self.file_list = DragDropListWidget(self)
        self.file_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        file_layout.addWidget(self.file_list)
        
        # File count label
        self.file_count_label = QLabel("0 files selected")
        file_layout.addWidget(self.file_count_label)
        
        layout.addWidget(file_group)
        
        # Output directory group
        output_group = QGroupBox("Output Directory")
        output_layout = QVBoxLayout(output_group)
        
        dir_button_layout = QHBoxLayout()
        
        self.output_dir_btn = QPushButton("Select Output Directory")
        self.output_dir_btn.clicked.connect(self.select_output_directory)
        dir_button_layout.addWidget(self.output_dir_btn)
        
        output_layout.addLayout(dir_button_layout)
        
        self.output_dir_label = QLabel("No output directory selected")
        self.output_dir_label.setWordWrap(True)
        output_layout.addWidget(self.output_dir_label)
        
        layout.addWidget(output_group)
        
        return panel
    
    def create_processing_panel(self) -> QWidget:
        """Create processing control panel"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Processing options group
        options_group = QGroupBox("Processing Options")
        options_layout = QVBoxLayout(options_group)
        
        # Display current settings (read-only as per requirements)
        settings_text = QLabel(
            "• Export raw composite without subtracting black\n"
            "• No gamma curve applied\n"
            "• Single layer (grayscale) pixel map\n"
            "• Uncompressed TIFF\n"
            "• Preserve EXIF tags"
        )
        settings_text.setWordWrap(True)
        options_layout.addWidget(settings_text)
        
        # Export mode option
        self.for_viewing_checkbox = QCheckBox("Scale for human viewing (stretch to full 16-bit range)")
        self.for_viewing_checkbox.setToolTip(
            "When checked: Stretches pixel values to full 16-bit range for visibility in image viewers.\n"
            "When unchecked: Preserves original sensor values for intensity measurement."
        )
        options_layout.addWidget(self.for_viewing_checkbox)
        
        layout.addWidget(options_group)
        
        # Progress group
        progress_group = QGroupBox("Progress")
        progress_layout = QVBoxLayout(progress_group)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        progress_layout.addWidget(self.progress_bar)
        
        self.progress_label = QLabel("")
        progress_layout.addWidget(self.progress_label)
        
        layout.addWidget(progress_group)
        
        # Control buttons
        button_layout = QHBoxLayout()
        
        self.process_btn = QPushButton("Start Processing")
        self.process_btn.clicked.connect(self.start_processing)
        self.process_btn.setEnabled(False)
        button_layout.addWidget(self.process_btn)
        
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel_processing)
        self.cancel_btn.setEnabled(False)
        button_layout.addWidget(self.cancel_btn)
        
        layout.addLayout(button_layout)
        
        # Log output
        log_group = QGroupBox("Processing Log")
        log_layout = QVBoxLayout(log_group)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        log_layout.addWidget(self.log_text)
        
        layout.addWidget(log_group)
        
        return panel
    
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('rawtools.log'),
                logging.StreamHandler()
            ]
        )

    def _get_file_display_text(self, file_path: str, include_timestamp: bool = False) -> str:
        """Get display text for file, optionally including timestamp"""
        if not include_timestamp:
            return os.path.basename(file_path)
        
        try:
            timestamp = get_best_shooting_datetime_str(file_path, "%Y-%m-%d %H:%M:%S")
            return f"{os.path.basename(file_path)}   [{timestamp}]"
        except Exception:
            return os.path.basename(file_path)
        
    def add_files(self):
        """Add ARW files to the list"""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select ARW Files",
            "",
            "Sony RAW Files (*.arw *.ARW);;All Files (*)"
        )
        
        if files:
            was_empty = len(self.arw_files) == 0
            for file_path in files:
                if file_path not in self.arw_files:
                    self.arw_files.append(file_path)
                    item = QListWidgetItem(self._get_file_display_text(file_path))
                    item.setToolTip(file_path)
                    self.file_list.addItem(item)
            
            # Auto-set output directory from first file if not manually set
            if was_empty and not self.user_set_output_dir:
                self._auto_set_output_directory()
            
            self.update_file_count()
            self.update_process_button_state()
            self.update_timestamp_button_state()
    
    def add_dropped_files(self, file_paths: List[str]):
        """Add files that were dropped onto the file list"""
        was_empty = len(self.arw_files) == 0
        for file_path in file_paths:
            if file_path not in self.arw_files:
                self.arw_files.append(file_path)
                item = QListWidgetItem(self._get_file_display_text(file_path))
                item.setToolTip(file_path)
                self.file_list.addItem(item)
        
        # Auto-set output directory from first file if not manually set
        if was_empty and not self.user_set_output_dir:
            self._auto_set_output_directory()
        
        self.update_file_count()
        self.update_process_button_state()
        self.update_timestamp_button_state()
        self.statusBar().showMessage(f"Added {len(file_paths)} file(s) via drag & drop")
    
    def remove_selected_file(self):
        """Remove selected file from the list"""
        selected_items = self.file_list.selectedItems()
        if selected_items:
            for item in selected_items:
                row = self.file_list.row(item)
                self.file_list.takeItem(row)
                del self.arw_files[row]
            
            # If first file was removed and output dir was auto-set, update it
            if self.arw_files and not self.user_set_output_dir:
                self._auto_set_output_directory()
            
            self.update_file_count()
            self.update_process_button_state()
            self.update_timestamp_button_state()
    
    def clear_files(self):
        """Clear all files from the list"""
        self.file_list.clear()
        self.arw_files.clear()
        
        # Clear auto-set output directory
        if not self.user_set_output_dir:
            if hasattr(self, 'output_directory'):
                delattr(self, 'output_directory')
            self.output_dir_label.setText("No output directory selected")
        
        self.update_file_count()
        self.update_process_button_state()
        self.update_timestamp_button_state()
    
    def select_output_directory(self):
        """Select output directory for TIFF files"""
        directory = QFileDialog.getExistingDirectory(
            self,
            "Select Output Directory",
            ""
        )
        
        if directory:
            self.output_directory = directory
            self.user_set_output_dir = True  # Mark as manually set
            self.output_dir_label.setText(directory)
            self.update_process_button_state()
    
    def _auto_set_output_directory(self):
        """Automatically set output directory from first file's location"""
        if self.arw_files and not self.user_set_output_dir:
            first_file = self.arw_files[0]
            auto_dir = os.path.dirname(first_file)
            self.output_directory = auto_dir
            self.output_dir_label.setText(f"{auto_dir} (auto)")
            self.update_process_button_state()
    
    def update_file_count(self):
        """Update file count label"""
        count = len(self.arw_files)
        self.file_count_label.setText(f"{count} file{'s' if count != 1 else ''} selected")
    
    def update_process_button_state(self):
        """Enable/disable process button based on conditions"""
        has_files = len(self.arw_files) > 0
        has_output_dir = hasattr(self, 'output_directory')
        not_processing = self.worker is None or not self.worker.isRunning()
        
        self.process_btn.setEnabled(has_files and has_output_dir and not_processing)
    
    def update_timestamp_button_state(self):
        """Enable/disable timestamp button based on file count"""
        has_files = len(self.arw_files) > 0
        self.show_timestamps_btn.setEnabled(has_files)
    
    def show_timestamps(self):
        """Extract and display timestamps for all files in the list"""
        if not self.arw_files:
            return
        
        self.statusBar().showMessage("Extracting timestamps...")
        self.show_timestamps_btn.setEnabled(False)
        
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            file_path = self.arw_files[i]
            new_text = self._get_file_display_text(file_path, include_timestamp=True)
            item.setText(new_text)
        
        self.show_timestamps_btn.setEnabled(True)
        self.statusBar().showMessage("Timestamps extracted")
    
    def start_processing(self):
        """Start batch processing"""
        if not hasattr(self, 'output_directory'):
            QMessageBox.warning(self, "Warning", "Please select an output directory first.")
            return
        
        if not self.arw_files:
            QMessageBox.warning(self, "Warning", "Please add ARW files first.")
            return
        
        # Setup UI for processing
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_label.setText("Starting processing...")
        self.process_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        
        # Clear log
        self.log_text.clear()
        
        # Create and start worker
        for_viewing = self.for_viewing_checkbox.isChecked()
        self.worker = ProcessingWorker(self.arw_files, self.output_directory, for_viewing=for_viewing)
        self.worker.progress_updated.connect(self.update_progress)
        self.worker.file_processed.connect(self.on_file_processed)
        self.worker.processing_complete.connect(self.on_processing_complete)
        self.worker.log_message.connect(self.add_log_message)
        self.worker.start()
        
        self.statusBar().showMessage("Processing files...")
    
    def cancel_processing(self):
        """Cancel ongoing processing"""
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.statusBar().showMessage("Cancelling...")
    
    def update_progress(self, current: int, total: int):
        """Update progress bar"""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        self.progress_label.setText(f"Processing: {current}/{total}")
    
    def on_file_processed(self, filename: str, status: str):
        """Handle file processing completion"""
        # Update file list item color based on status
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.text() == filename:
                if "Success" in status:
                    item.setForeground(Qt.GlobalColor.green)
                else:
                    item.setForeground(Qt.GlobalColor.red)
                break
    
    def on_processing_complete(self, success: bool, message: str):
        """Handle batch processing completion"""
        self.progress_bar.setVisible(False)
        self.process_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        
        if success:
            self.statusBar().showMessage("Processing completed successfully")
            self.add_log_message(f"✓ {message}")
        else:
            self.statusBar().showMessage("Processing failed")
            self.add_log_message(f"✗ {message}")
        
        self.update_process_button_state()
    
    def add_log_message(self, message: str):
        """Add message to log display"""
        self.log_text.append(message)
        # Auto-scroll to bottom
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def closeEvent(self, event):
        """Handle window close event"""
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, 
                "Processing in Progress",
                "Processing is still running. Do you want to cancel and exit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                self.worker.cancel()
                self.worker.wait()  # Wait for thread to finish
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()
