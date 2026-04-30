#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量荧光强度测量工具 - PyQt5主应用程序
Batch Fluorescence Measurement Tool - PyQt5 Main Application

支持多ROI选择和批量处理
"""

from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QLineEdit, QPushButton, QTextEdit,
                             QProgressBar, QFileDialog, QMessageBox, QGroupBox,
                             QCheckBox, QRadioButton, QButtonGroup, QListWidget,
                             QSplitter, QFrame, QSpinBox, QDoubleSpinBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QUrl
from PyQt5.QtGui import QFont, QColor, QTextCursor, QDragEnterEvent, QDropEvent
import os
import sys
import logging
from datetime import datetime
import json
import cv2
import numpy as np

# 导入自定义模块
from core.image_processor import ImageProcessor
from core.file_manager import FileManager
from config_manager import ConfigManager
from core.cell_detection_config import CellDetectionConfig
from gui.multi_roi_selector_pyqt import MultiROISelectorDialog


class ProcessingThread(QThread):
    """后台处理线程"""
    
    progress_updated = pyqtSignal(int, int, str)  # current, total, message
    log_message = pyqtSignal(str, str)  # message, level
    finished = pyqtSignal(bool)  # success
    
    def __init__(self, image_processor, params):
        super().__init__()
        self.image_processor = image_processor
        self.params = params
        self.is_running = True
    
    def run(self):
        """运行批量处理"""
        try:
            # 设置回调函数使用信号发射（线程安全）
            self.image_processor.progress_callback = self.emit_progress
            self.image_processor.log_callback = self.emit_log
            
            result = self.image_processor.process_batch(
                brightfield_path=self.params['brightfield_path'],
                fluorescence_folder=self.params['fluorescence_folder'],
                darkfield_paths=self.params['darkfield_paths'],
                output_folder=self.params['output_folder'],
                rois=self.params['rois'],  # 多ROI支持
                offset_correction=self.params['offset_correction'],
                enable_offset_optimization=self.params['enable_offset_optimization'],
                x_min_offset=self.params['x_min_offset'],
                x_max_offset=self.params['x_max_offset'],
                y_min_offset=self.params['y_min_offset'],
                y_max_offset=self.params['y_max_offset'],
                colormap_style=self.params['colormap_style'],
                use_full_roi=self.params.get('use_full_roi', False),
                use_circular_mask=self.params.get('use_circular_mask', False),
                circular_radius=self.params.get('circular_radius', 50)
            )
            
            self.finished.emit(result)
            
        except Exception as e:
            self.log_message.emit(f"处理错误: {str(e)}", "ERROR")
            self.finished.emit(False)
    
    def emit_progress(self, current, total, message=""):
        """发射进度信号（线程安全）"""
        self.progress_updated.emit(current, total, message)
    
    def emit_log(self, message, level="INFO"):
        """发射日志信号（线程安全）"""
        self.log_message.emit(message, level)
    
    def stop(self):
        """停止处理"""
        self.is_running = False
        self.image_processor.stop_processing()


class DragDropLineEdit(QLineEdit):
    """支持拖放的文本框"""
    
    def __init__(self, parent=None, accept_folders=False):
        super().__init__(parent)
        self.accept_folders = accept_folders
        self.setAcceptDrops(True)
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        """拖入事件"""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
    
    def dropEvent(self, event: QDropEvent):
        """放下事件"""
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            
            if self.accept_folders:
                # 接受文件夹
                if os.path.isdir(path):
                    self.setText(path)
                else:
                    QMessageBox.warning(self, "警告", "请拖入文件夹")
            else:
                # 接受文件
                if os.path.isfile(path):
                    self.setText(path)
                else:
                    QMessageBox.warning(self, "警告", "请拖入文件")


class BatchFluoMeasurementApp(QMainWindow):
    """批量荧光测量主应用程序 - PyQt5版本"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("批量荧光强度测量工具 v2.0 (多ROI)")
        self.resize(900, 800)
        
        # 初始化组件
        self.config_manager = ConfigManager()
        self.file_manager = FileManager()
        self.image_processor = None
        self.cell_detection_config = CellDetectionConfig()
        
        # 状态变量
        self.processing = False
        self.processing_thread = None
        self.rois = []  # 多ROI列表: [{'id': 1, 'x': 100, 'y': 100, 'width': 200, 'height': 200}, ...]
        
        # 设置日志
        self.setup_logging()
        
        # 创建界面
        self.setup_ui()
        
        # 加载配置
        self.load_config()
    
    def setup_logging(self):
        """设置日志系统"""
        log_format = '%(asctime)s - %(levelname)s - %(message)s'
        logging.basicConfig(
            level=logging.INFO,
            format=log_format,
            handlers=[
                logging.FileHandler('batch_fluo_measurement.log', encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def setup_ui(self):
        """创建主界面"""
        # 中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)
        
        # 标题
        title_label = QLabel("批量荧光强度测量工具 (多ROI支持)")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # 文件选择区域
        main_layout.addWidget(self.create_file_selection_group())
        
        # 参数配置区域
        main_layout.addWidget(self.create_parameter_group())
        
        # 控制按钮区域
        main_layout.addWidget(self.create_control_group())
        
        # 进度显示区域
        main_layout.addWidget(self.create_progress_group())
        
        # 日志显示区域
        main_layout.addWidget(self.create_log_group())
        
        main_layout.addStretch()
    
    def create_file_selection_group(self):
        """创建文件选择区域"""
        group = QGroupBox("文件选择 (支持拖放)")
        layout = QVBoxLayout()
        
        # 明场图像
        bf_layout = QHBoxLayout()
        bf_layout.addWidget(QLabel("明场图像:"))
        self.brightfield_edit = DragDropLineEdit(accept_folders=False)
        self.brightfield_edit.setPlaceholderText("拖放TIFF文件或点击选择...")
        bf_layout.addWidget(self.brightfield_edit, 1)
        bf_btn = QPushButton("选择文件")
        bf_btn.clicked.connect(self.select_brightfield_file)
        bf_layout.addWidget(bf_btn)
        layout.addLayout(bf_layout)
        
        # 荧光图像文件夹
        fluo_layout = QHBoxLayout()
        fluo_layout.addWidget(QLabel("荧光图像文件夹:"))
        self.fluorescence_edit = DragDropLineEdit(accept_folders=True)
        self.fluorescence_edit.setPlaceholderText("拖放文件夹或点击选择...")
        fluo_layout.addWidget(self.fluorescence_edit, 1)
        fluo_btn = QPushButton("选择文件夹")
        fluo_btn.clicked.connect(self.select_fluorescence_folder)
        fluo_layout.addWidget(fluo_btn)
        layout.addLayout(fluo_layout)
        
        # 黑场图像
        dark_layout = QHBoxLayout()
        dark_layout.addWidget(QLabel("黑场图像:"))
        self.darkfield_edit = DragDropLineEdit(accept_folders=False)
        self.darkfield_edit.setPlaceholderText("可选，拖放TIFF文件或点击选择...")
        dark_layout.addWidget(self.darkfield_edit, 1)
        dark_btn = QPushButton("选择文件")
        dark_btn.clicked.connect(self.select_darkfield_files)
        dark_layout.addWidget(dark_btn)
        layout.addLayout(dark_layout)
        
        # 输出文件夹
        output_layout = QHBoxLayout()
        output_layout.addWidget(QLabel("输出文件夹:"))
        self.output_edit = DragDropLineEdit(accept_folders=True)
        self.output_edit.setPlaceholderText("拖放文件夹或点击选择...")
        output_layout.addWidget(self.output_edit, 1)
        output_btn = QPushButton("选择文件夹")
        output_btn.clicked.connect(self.select_output_folder)
        output_layout.addWidget(output_btn)
        layout.addLayout(output_layout)
        
        group.setLayout(layout)
        return group
    
    def create_parameter_group(self):
        """创建参数配置区域"""
        group = QGroupBox("参数设置")
        layout = QVBoxLayout()
        
        # 细胞检测模式设置
        mode_group = QGroupBox("检测模式")
        mode_layout = QVBoxLayout()
        
        self.use_full_roi_check = QCheckBox("使用完整ROI区域 (跳过细胞检测)")
        self.use_full_roi_check.setToolTip("勾选此项后，将直接使用整个ROI矩形区域作为细胞掩膜，而不运行边缘检测算法。\n适用于只需要测量矩形区域内平均强度的场景。")
        self.use_full_roi_check.stateChanged.connect(self.on_detection_mode_changed)
        mode_layout.addWidget(self.use_full_roi_check)
        
        # 圆形测量区域选项
        circular_layout = QHBoxLayout()
        self.use_circular_mask_check = QCheckBox("使用圆形测量区域")
        self.use_circular_mask_check.setToolTip("勾选此项后，将使用以ROI中心为圆心的固定半径圆形区域进行测量，\n而不运行边缘检测算法。适用于细胞边缘检测困难的场景。")
        self.use_circular_mask_check.stateChanged.connect(self.on_detection_mode_changed)
        circular_layout.addWidget(self.use_circular_mask_check)
        
        circular_layout.addWidget(QLabel("半径(像素):"))
        self.circular_radius_spin = QSpinBox()
        self.circular_radius_spin.setRange(5, 500)
        self.circular_radius_spin.setValue(50)
        self.circular_radius_spin.setEnabled(False)
        self.circular_radius_spin.setToolTip("圆形测量区域的半径（像素）")
        circular_layout.addWidget(self.circular_radius_spin)
        circular_layout.addStretch()
        mode_layout.addLayout(circular_layout)
        
        mode_info = QLabel("注意: 完整ROI和圆形测量模式互斥，只能选择其一")
        mode_info.setStyleSheet("color: gray; font-size: 9pt;")
        mode_layout.addWidget(mode_info)
        
        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)
        
        # ROI列表显示
        roi_label = QLabel("ROI区域列表:")
        roi_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(roi_label)
        
        self.roi_list = QListWidget()
        self.roi_list.setMaximumHeight(100)
        self.update_roi_list_display()
        layout.addWidget(self.roi_list)
        
        # 偏移校正设置
        offset_group = QGroupBox("明场-荧光偏移校正")
        offset_layout = QVBoxLayout()
        
        offset_control_layout = QHBoxLayout()
        self.enable_offset_check = QCheckBox("启用偏移校正")
        self.enable_offset_check.setChecked(True)
        self.enable_offset_check.stateChanged.connect(self.on_offset_toggle)
        offset_control_layout.addWidget(self.enable_offset_check)
        
        offset_control_layout.addWidget(QLabel("X偏移(像素):"))
        self.x_offset_spin = QSpinBox()
        self.x_offset_spin.setRange(-100, 100)
        self.x_offset_spin.setValue(0)
        offset_control_layout.addWidget(self.x_offset_spin)
        
        offset_control_layout.addWidget(QLabel("Y偏移(像素):"))
        self.y_offset_spin = QSpinBox()
        self.y_offset_spin.setRange(-100, 100)
        self.y_offset_spin.setValue(16)
        offset_control_layout.addWidget(self.y_offset_spin)
        offset_control_layout.addStretch()
        
        offset_layout.addLayout(offset_control_layout)
        
        offset_info = QLabel("正值: 明场向右/上偏移 (如Y=16表示明场比荧光高16像素)")
        offset_info.setStyleSheet("color: gray; font-size: 9pt;")
        offset_layout.addWidget(offset_info)
        
        offset_group.setLayout(offset_layout)
        layout.addWidget(offset_group)
        
        # 偏移优化设置
        optimization_group = QGroupBox("偏移优化")
        optimization_layout = QVBoxLayout()
        
        opt_control_layout = QHBoxLayout()
        self.enable_optimization_check = QCheckBox("启用偏移优化")
        self.enable_optimization_check.setChecked(False)
        self.enable_optimization_check.stateChanged.connect(self.on_optimization_toggle)
        opt_control_layout.addWidget(self.enable_optimization_check)
        
        opt_control_layout.addWidget(QLabel("X轴搜索范围(像素):"))
        self.x_min_offset_spin = QSpinBox()
        self.x_min_offset_spin.setRange(-100, 100)
        self.x_min_offset_spin.setValue(-10)
        self.x_min_offset_spin.setEnabled(False)
        opt_control_layout.addWidget(QLabel("最小:"))
        opt_control_layout.addWidget(self.x_min_offset_spin)
        
        self.x_max_offset_spin = QSpinBox()
        self.x_max_offset_spin.setRange(-100, 100)
        self.x_max_offset_spin.setValue(10)
        self.x_max_offset_spin.setEnabled(False)
        opt_control_layout.addWidget(QLabel("最大:"))
        opt_control_layout.addWidget(self.x_max_offset_spin)
        
        # Add Y axis controls on new line
        y_opt_layout = QHBoxLayout()
        y_opt_layout.addWidget(QLabel("Y轴搜索范围(像素):"))
        self.y_min_offset_spin = QSpinBox()
        self.y_min_offset_spin.setRange(-100, 100)
        self.y_min_offset_spin.setValue(-10)
        self.y_min_offset_spin.setEnabled(False)
        y_opt_layout.addWidget(QLabel("最小:"))
        y_opt_layout.addWidget(self.y_min_offset_spin)
        
        self.y_max_offset_spin = QSpinBox()
        self.y_max_offset_spin.setRange(-100, 100)
        self.y_max_offset_spin.setValue(10)
        self.y_max_offset_spin.setEnabled(False)
        y_opt_layout.addWidget(QLabel("最大:"))
        y_opt_layout.addWidget(self.y_max_offset_spin)
        y_opt_layout.addStretch()
        
        optimization_layout.addLayout(opt_control_layout)
        optimization_layout.addLayout(y_opt_layout)
        
        opt_info = QLabel("为每张荧光图像搜索±N像素范围内的最佳偏移位置")
        opt_info.setStyleSheet("color: gray; font-size: 9pt;")
        optimization_layout.addWidget(opt_info)
        
        optimization_group.setLayout(optimization_layout)
        layout.addWidget(optimization_group)
        
        # 色图样式选择
        colormap_group = QGroupBox("ROI可视化色图样式")
        colormap_layout = QVBoxLayout()
        
        self.colormap_button_group = QButtonGroup()
        self.colormap_auto_radio = QRadioButton("自动缩放 (每张图像独立)")
        self.colormap_global_radio = QRadioButton("全局缩放 (所有图像统一)")
        self.colormap_auto_radio.setChecked(True)
        
        self.colormap_button_group.addButton(self.colormap_auto_radio, 0)
        self.colormap_button_group.addButton(self.colormap_global_radio, 1)
        
        colormap_layout.addWidget(self.colormap_auto_radio)
        colormap_layout.addWidget(self.colormap_global_radio)
        
        colormap_info = QLabel(
            "• 自动缩放: 每张图像使用自己的最小/最大值\n"
            "• 全局缩放: 所有图像使用相同的最小/最大值"
        )
        colormap_info.setStyleSheet("color: gray; font-size: 9pt;")
        colormap_layout.addWidget(colormap_info)
        
        colormap_group.setLayout(colormap_layout)
        layout.addWidget(colormap_group)
        
        # 参数说明
        param_info = QLabel("细胞检测参数通过动态预览窗口进行调整和保存")
        param_info.setStyleSheet("color: gray; font-size: 9pt;")
        layout.addWidget(param_info)
        
        group.setLayout(layout)
        return group
    
    def create_control_group(self):
        """创建控制按钮区域"""
        group = QGroupBox("操作控制")
        layout = QHBoxLayout()
        
        # 选择ROI按钮
        self.select_roi_btn = QPushButton("🎯 选择ROI区域")
        self.select_roi_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-size: 11pt;
                padding: 8px 15px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        self.select_roi_btn.clicked.connect(self.select_rois)
        layout.addWidget(self.select_roi_btn)
        
        # 预览检测按钮
        self.preview_btn = QPushButton("👁️ 预览细胞检测")
        self.preview_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                font-size: 11pt;
                padding: 8px 15px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #0b7dda;
            }
        """)
        self.preview_btn.clicked.connect(self.preview_detection)
        layout.addWidget(self.preview_btn)
        
        # 开始处理按钮
        self.start_btn = QPushButton("▶️ 开始批量处理")
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF9800;
                color: white;
                font-size: 11pt;
                padding: 8px 15px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #e68900;
            }
        """)
        self.start_btn.clicked.connect(self.start_processing)
        layout.addWidget(self.start_btn)
        
        # 停止按钮
        self.stop_btn = QPushButton("⏹️ 停止处理")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                font-size: 11pt;
                padding: 8px 15px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #da190b;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        self.stop_btn.clicked.connect(self.stop_processing)
        layout.addWidget(self.stop_btn)
        
        # 保存配置按钮
        self.save_config_btn = QPushButton("💾 保存配置")
        self.save_config_btn.clicked.connect(self.save_config)
        layout.addWidget(self.save_config_btn)
        
        layout.addStretch()
        
        group.setLayout(layout)
        return group
    
    def create_progress_group(self):
        """创建进度显示区域"""
        group = QGroupBox("处理进度")
        layout = QVBoxLayout()
        
        # 当前步骤
        self.step_label = QLabel("等待开始...")
        step_font = QFont()
        step_font.setBold(True)
        self.step_label.setFont(step_font)
        layout.addWidget(self.step_label)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        
        # 进度文本
        self.progress_text_label = QLabel("0/0 (0%)")
        layout.addWidget(self.progress_text_label)
        
        group.setLayout(layout)
        return group
    
    def create_log_group(self):
        """创建日志显示区域"""
        group = QGroupBox("处理日志")
        layout = QVBoxLayout()
        
        # 日志文本框
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        layout.addWidget(self.log_text)
        
        # 清除日志按钮
        clear_btn = QPushButton("清除日志")
        clear_btn.clicked.connect(self.clear_log)
        layout.addWidget(clear_btn)
        
        group.setLayout(layout)
        return group
    
    # File selection methods
    def select_brightfield_file(self):
        """选择明场图像文件"""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "选择明场图像",
            "",
            "TIFF files (*.tif *.tiff);;All files (*.*)"
        )
        if filename:
            self.brightfield_edit.setText(filename)
            self.log_message(f"已选择明场图像: {os.path.basename(filename)}")
    
    def select_fluorescence_folder(self):
        """选择荧光图像文件夹"""
        folder = QFileDialog.getExistingDirectory(
            self,
            "选择荧光图像文件夹"
        )
        if folder:
            self.fluorescence_edit.setText(folder)
            tiff_files = self.file_manager.find_fluorescence_files(folder)
            self.log_message(f"已选择荧光图像文件夹: {os.path.basename(folder)} (找到 {len(tiff_files)} 个TIFF文件)")
    
    def select_darkfield_files(self):
        """选择黑场图像文件"""
        filenames, _ = QFileDialog.getOpenFileNames(
            self,
            "选择黑场图像文件",
            "",
            "TIFF files (*.tif *.tiff);;All files (*.*)"
        )
        if filenames:
            self.darkfield_edit.setText(";".join(filenames))
            self.log_message(f"已选择 {len(filenames)} 个黑场图像文件")
    
    def select_output_folder(self):
        """选择输出文件夹"""
        folder = QFileDialog.getExistingDirectory(
            self,
            "选择输出文件夹"
        )
        if folder:
            self.output_edit.setText(folder)
            self.log_message(f"已选择输出文件夹: {folder}")
    
    # ROI management methods
    def select_rois(self):
        """选择多个ROI区域"""
        if not self.brightfield_edit.text():
            QMessageBox.warning(self, "错误", "请先选择明场图像文件")
            return
        
        try:
            self.log_message("正在加载明场图像用于ROI选择...")
            
            # 创建临时图像处理器来加载图像
            temp_processor = ImageProcessor()
            bf_image = temp_processor.load_tiff_image(self.brightfield_edit.text())
            
            # 提取R通道用于显示
            bf_r = temp_processor.extract_bayer_r_channel(bf_image)
            
            # 转换为8位用于显示
            bf_r_8bit = (bf_r / 256).astype(np.uint8)
            
            # 转换为BGR用于MultiROISelectorDialog
            bf_bgr = cv2.cvtColor(bf_r_8bit, cv2.COLOR_GRAY2BGR)
            
            # 创建ROI选择器对话框
            dialog = MultiROISelectorDialog(bf_bgr, self)
            
            # 如果已有ROI，加载到对话框
            if self.rois:
                from PyQt5.QtCore import QRectF
                from gui.multi_roi_selector_pyqt import ResizableROI
                for roi_data in self.rois:
                    rect = QRectF(roi_data['x'], roi_data['y'], 
                                 roi_data['width'], roi_data['height'])
                    roi_item = ResizableROI(rect, roi_data['id'])
                    dialog.scene.addItem(roi_item)
                    dialog.rois.append(roi_item)
                    dialog.roi_counter = max(dialog.roi_counter, roi_data['id'])
                dialog.update_roi_list()
            
            if dialog.exec_():
                self.rois = dialog.get_rois()
                self.update_roi_list_display()
                self.log_message(f"ROI选择完成: 共选择 {len(self.rois)} 个ROI区域")
            else:
                self.log_message("ROI选择已取消")
        
        except Exception as e:
            error_msg = f"ROI选择失败: {str(e)}"
            self.log_message(error_msg, "ERROR")
            QMessageBox.critical(self, "ROI选择失败", error_msg)
    
    def update_roi_list_display(self):
        """更新ROI列表显示"""
        self.roi_list.clear()
        
        if not self.rois:
            self.roi_list.addItem("未选择ROI (将检测整个图像)")
        else:
            for roi in self.rois:
                item_text = f"ROI {roi['id']}: ({roi['x']}, {roi['y']}) {roi['width']}×{roi['height']}"
                self.roi_list.addItem(item_text)
    
    # Parameter control methods
    def on_detection_mode_changed(self):
        """检测模式变更回调 - 处理完整ROI和圆形测量模式的互斥"""
        sender = self.sender()
        
        # 如果勾选了完整ROI模式，取消圆形测量模式
        if sender == self.use_full_roi_check and self.use_full_roi_check.isChecked():
            self.use_circular_mask_check.blockSignals(True)
            self.use_circular_mask_check.setChecked(False)
            self.use_circular_mask_check.blockSignals(False)
        
        # 如果勾选了圆形测量模式，取消完整ROI模式
        if sender == self.use_circular_mask_check and self.use_circular_mask_check.isChecked():
            self.use_full_roi_check.blockSignals(True)
            self.use_full_roi_check.setChecked(False)
            self.use_full_roi_check.blockSignals(False)
        
        # 更新圆形半径输入框的启用状态
        self.circular_radius_spin.setEnabled(self.use_circular_mask_check.isChecked())
    
    def on_offset_toggle(self):
        """偏移校正开关回调"""
        enabled = self.enable_offset_check.isChecked()
        self.x_offset_spin.setEnabled(enabled)
        self.y_offset_spin.setEnabled(enabled)
    
    def on_optimization_toggle(self):
        """偏移优化开关回调"""
        enabled = self.enable_optimization_check.isChecked()
        self.x_min_offset_spin.setEnabled(enabled)
        self.x_max_offset_spin.setEnabled(enabled)
        self.y_min_offset_spin.setEnabled(enabled)
        self.y_max_offset_spin.setEnabled(enabled)
    
    def get_offset_correction(self):
        """获取偏移校正参数"""
        if not self.enable_offset_check.isChecked():
            return None
        return (self.x_offset_spin.value(), self.y_offset_spin.value())
    
    def get_colormap_style(self):
        """获取色图样式"""
        return "auto" if self.colormap_auto_radio.isChecked() else "global"
    
    # Preview and processing methods
    def preview_detection(self):
        """动态预览细胞检测结果"""
        if not self.validate_inputs(preview_mode=True):
            return
        
        try:
            self.update_step("正在加载动态预览...")
            
            # 创建图像处理器
            if not self.image_processor:
                self.image_processor = ImageProcessor()
            
            # 加载明场图像
            brightfield_image = self.image_processor.load_tiff_image(self.brightfield_edit.text())
            
            # 计算黑场校正
            dark_correction = None
            darkfield_paths = self.darkfield_edit.text().split(";") if self.darkfield_edit.text() else []
            if darkfield_paths:
                dark_correction = self.image_processor.calculate_dark_correction(darkfield_paths)
            
            # 打开动态预览窗口（将在Task 3中实现）
            from gui.dynamic_preview_pyqt import DynamicPreviewWindow
            
            preview_window = DynamicPreviewWindow(
                parent=self,
                image_processor=self.image_processor,
                brightfield_image=brightfield_image,
                dark_correction=dark_correction,
                rois=self.rois,  # 传递多ROI
                use_full_roi=self.use_full_roi_check.isChecked(),
                use_circular_mask=self.use_circular_mask_check.isChecked(),
                circular_radius=self.circular_radius_spin.value()
            )
            preview_window.show()
            
            self.update_step("动态预览已打开")
            self.log_message("动态预览窗口已打开，可以实时调整参数")
        
        except Exception as e:
            self.log_message(f"预览失败: {str(e)}", "ERROR")
            QMessageBox.critical(self, "预览失败", f"打开动态预览时发生错误:\n{str(e)}")
    
    def start_processing(self):
        """开始批量处理"""
        if not self.validate_inputs():
            return
        
        # 收集处理参数
        params = {
            'brightfield_path': self.brightfield_edit.text(),
            'fluorescence_folder': self.fluorescence_edit.text(),
            'darkfield_paths': self.darkfield_edit.text().split(";") if self.darkfield_edit.text() else [],
            'output_folder': self.output_edit.text(),
            'rois': self.rois,  # 多ROI支持
            'offset_correction': self.get_offset_correction(),
            'enable_offset_optimization': self.enable_optimization_check.isChecked(),
            'x_min_offset': self.x_min_offset_spin.value(),
            'x_max_offset': self.x_max_offset_spin.value(),
            'y_min_offset': self.y_min_offset_spin.value(),
            'y_max_offset': self.y_max_offset_spin.value(),
            'colormap_style': self.get_colormap_style(),
            'use_full_roi': self.use_full_roi_check.isChecked(),
            'use_circular_mask': self.use_circular_mask_check.isChecked(),
            'circular_radius': self.circular_radius_spin.value()
        }
        
        # 从配置文件加载细胞检测参数
        cell_params = self.cell_detection_config.load_parameters()
        
        # 创建图像处理器（回调将由ProcessingThread设置）
        self.image_processor = ImageProcessor(
            gaussian_sigma=cell_params.get("gaussian_sigma", 1.5),
            threshold_method=cell_params.get("threshold_method", "otsu"),
            min_area=cell_params.get("min_area", 500),
            closing_radius=cell_params.get("closing_radius", 5),
            opening_radius=cell_params.get("opening_radius", 2),
            smoothing_radius=cell_params.get("smoothing_radius", 3)
        )
        
        # 启动处理线程
        self.processing = True
        self.update_ui_state(processing=True)
        
        self.processing_thread = ProcessingThread(self.image_processor, params)
        self.processing_thread.progress_updated.connect(self.update_progress)
        self.processing_thread.log_message.connect(self.log_message)
        self.processing_thread.finished.connect(self.on_processing_finished)
        self.processing_thread.start()
    
    def stop_processing(self):
        """停止批量处理"""
        if self.processing_thread and self.processing_thread.isRunning():
            self.log_message("正在停止处理...")
            self.processing_thread.stop()
            self.processing_thread.wait(3000)  # 等待最多3秒
            self.processing = False
            self.update_ui_state(processing=False)
            self.log_message("处理已停止")
    
    def on_processing_finished(self, success):
        """处理完成回调"""
        self.processing = False
        self.update_ui_state(processing=False)
        
        if success:
            self.log_message("✅ 批量处理成功完成！", "SUCCESS")
            QMessageBox.information(self, "处理完成", "批量处理成功完成！")
        else:
            self.log_message("❌ 批量处理失败", "ERROR")
            QMessageBox.warning(self, "处理失败", "批量处理过程中发生错误，请查看日志")
    
    # Utility methods
    def validate_inputs(self, preview_mode=False):
        """验证输入"""
        if not self.brightfield_edit.text():
            QMessageBox.warning(self, "错误", "请选择明场图像文件")
            return False
        
        if not preview_mode:
            if not self.fluorescence_edit.text():
                QMessageBox.warning(self, "错误", "请选择荧光图像文件夹")
                return False
            
            if not self.output_edit.text():
                QMessageBox.warning(self, "错误", "请选择输出文件夹")
                return False
        
        return True
    
    def update_ui_state(self, processing):
        """更新UI状态"""
        self.select_roi_btn.setEnabled(not processing)
        self.preview_btn.setEnabled(not processing)
        self.start_btn.setEnabled(not processing)
        self.stop_btn.setEnabled(processing)
        self.brightfield_edit.setEnabled(not processing)
        self.fluorescence_edit.setEnabled(not processing)
        self.darkfield_edit.setEnabled(not processing)
        self.output_edit.setEnabled(not processing)
    
    def update_step(self, step):
        """更新当前步骤"""
        self.step_label.setText(step)
    
    def update_progress(self, current, total, message=""):
        """更新进度 - 匹配image_processor的回调签名"""
        # 计算百分比
        if total > 0:
            percentage = int((current / total) * 100)
        else:
            percentage = 0
        
        # 更新UI
        self.step_label.setText(message if message else f"处理中... {current}/{total}")
        self.progress_bar.setValue(percentage)
        self.progress_text_label.setText(f"{percentage}% ({current}/{total})")
    
    def log_message(self, message, level="INFO"):
        """添加日志消息"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # 设置颜色
        if level == "ERROR":
            color = "red"
        elif level == "SUCCESS":
            color = "green"
        elif level == "WARNING":
            color = "orange"
        else:
            color = "black"
        
        formatted_message = f'<span style="color: {color};">[{timestamp}] {message}</span>'
        self.log_text.append(formatted_message)
        
        # 滚动到底部
        self.log_text.moveCursor(QTextCursor.End)
        
        # 同时记录到logger
        if level == "ERROR":
            self.logger.error(message)
        elif level == "WARNING":
            self.logger.warning(message)
        else:
            self.logger.info(message)
    
    def clear_log(self):
        """清除日志"""
        self.log_text.clear()
    
    # Configuration methods
    def load_config(self):
        """加载配置"""
        try:
            config = self.config_manager.load_config()
            
            # 加载文件路径
            if 'brightfield_path' in config:
                self.brightfield_edit.setText(config['brightfield_path'])
            if 'fluorescence_folder' in config:
                self.fluorescence_edit.setText(config['fluorescence_folder'])
            if 'darkfield_paths' in config:
                self.darkfield_edit.setText(config['darkfield_paths'])
            if 'output_folder' in config:
                self.output_edit.setText(config['output_folder'])
            
            # 加载ROI
            if 'rois' in config:
                self.rois = config['rois']
                self.update_roi_list_display()
            
            # 加载偏移设置
            if 'offset_settings' in config:
                offset = config['offset_settings']
                self.enable_offset_check.setChecked(offset.get('enabled', True))
                self.x_offset_spin.setValue(offset.get('x_offset', 0))
                self.y_offset_spin.setValue(offset.get('y_offset', 16))
                self.enable_optimization_check.setChecked(offset.get('enable_optimization', False))
                # Backward compatibility: if old search_range exists, convert to X/Y min/max
                if 'search_range' in offset:
                    search_range = offset['search_range']
                    self.x_min_offset_spin.setValue(-search_range)
                    self.x_max_offset_spin.setValue(search_range)
                    self.y_min_offset_spin.setValue(-search_range)
                    self.y_max_offset_spin.setValue(search_range)
                # If old min_offset/max_offset exist (from asymmetric version), convert to X/Y
                elif 'min_offset' in offset and 'max_offset' in offset:
                    min_offset = offset['min_offset']
                    max_offset = offset['max_offset']
                    self.x_min_offset_spin.setValue(min_offset)
                    self.x_max_offset_spin.setValue(max_offset)
                    self.y_min_offset_spin.setValue(min_offset)
                    self.y_max_offset_spin.setValue(max_offset)
                # New format: separate X and Y ranges
                else:
                    self.x_min_offset_spin.setValue(offset.get('x_min_offset', -10))
                    self.x_max_offset_spin.setValue(offset.get('x_max_offset', 10))
                    self.y_min_offset_spin.setValue(offset.get('y_min_offset', -10))
                    self.y_max_offset_spin.setValue(offset.get('y_max_offset', 10))
            
            # 加载色图样式
            if 'colormap_style' in config:
                if config['colormap_style'] == 'auto':
                    self.colormap_auto_radio.setChecked(True)
                else:
                    self.colormap_global_radio.setChecked(True)
            
            # 加载检测模式设置
            if 'detection_mode' in config:
                detection = config['detection_mode']
                self.use_full_roi_check.setChecked(detection.get('use_full_roi', False))
                self.use_circular_mask_check.setChecked(detection.get('use_circular_mask', False))
                self.circular_radius_spin.setValue(detection.get('circular_radius', 50))
                # 更新圆形半径输入框的启用状态
                self.circular_radius_spin.setEnabled(detection.get('use_circular_mask', False))
            
            self.log_message("配置加载成功")
        
        except Exception as e:
            self.log_message(f"配置加载失败: {str(e)}", "WARNING")
    
    def save_config(self):
        """保存配置"""
        try:
            config = {
                'brightfield_path': self.brightfield_edit.text(),
                'fluorescence_folder': self.fluorescence_edit.text(),
                'darkfield_paths': self.darkfield_edit.text(),
                'output_folder': self.output_edit.text(),
                'rois': self.rois,
                'offset_settings': {
                    'enabled': self.enable_offset_check.isChecked(),
                    'x_offset': self.x_offset_spin.value(),
                    'y_offset': self.y_offset_spin.value(),
                    'enable_optimization': self.enable_optimization_check.isChecked(),
                    'x_min_offset': self.x_min_offset_spin.value(),
                    'x_max_offset': self.x_max_offset_spin.value(),
                    'y_min_offset': self.y_min_offset_spin.value(),
                    'y_max_offset': self.y_max_offset_spin.value()
                },
                'colormap_style': self.get_colormap_style(),
                'detection_mode': {
                    'use_full_roi': self.use_full_roi_check.isChecked(),
                    'use_circular_mask': self.use_circular_mask_check.isChecked(),
                    'circular_radius': self.circular_radius_spin.value()
                }
            }
            
            self.config_manager.save_config(config)
            self.log_message("配置保存成功", "SUCCESS")
            QMessageBox.information(self, "保存成功", "配置已保存")
        
        except Exception as e:
            error_msg = f"配置保存失败: {str(e)}"
            self.log_message(error_msg, "ERROR")
            QMessageBox.critical(self, "保存失败", error_msg)
    
    def closeEvent(self, event):
        """窗口关闭事件"""
        if self.processing:
            reply = QMessageBox.question(
                self,
                "确认退出",
                "处理正在进行中，确定要退出吗？",
                QMessageBox.Yes | QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.stop_processing()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


# Main entry point
if __name__ == '__main__':
    import sys
    from PyQt5.QtWidgets import QApplication
    
    app = QApplication(sys.argv)
    window = BatchFluoMeasurementApp()
    window.show()
    sys.exit(app.exec_())
