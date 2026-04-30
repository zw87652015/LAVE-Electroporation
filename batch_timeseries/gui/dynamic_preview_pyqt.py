#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
动态预览窗口 - PyQt5版本
支持多ROI网格布局显示
"""

from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QLabel, QPushButton, QGroupBox, QComboBox,
                             QDoubleSpinBox, QSpinBox, QTextEdit, QScrollArea,
                             QWidget, QFrame, QMessageBox, QSizePolicy)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QPixmap, QImage, QFont, QPainter, QPen, QColor
import cv2
import numpy as np
import logging
from core.cell_detection_config import CellDetectionConfig
from gui.auto_benchmark_dialog import AutoBenchmarkDialog


class ROIPreviewWidget(QWidget):
    """单个ROI预览部件"""
    
    def __init__(self, roi_id, roi_data, parent=None):
        super().__init__(parent)
        self.roi_id = roi_id
        self.roi_data = roi_data
        self.detection_result = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """创建UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        
        # ROI标题
        title_label = QLabel(f"ROI {self.roi_id}")
        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSize(10)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("background-color: #2196F3; color: white; padding: 5px;")
        layout.addWidget(title_label)
        
        # ROI坐标信息
        coord_text = f"({self.roi_data['x']}, {self.roi_data['y']}) {self.roi_data['width']}×{self.roi_data['height']}"
        coord_label = QLabel(coord_text)
        coord_label.setAlignment(Qt.AlignCenter)
        coord_label.setStyleSheet("color: #666; font-size: 9pt;")
        layout.addWidget(coord_label)
        
        # 图像显示标签 - 固定尺寸以保持网格一致性
        self.image_label = QLabel()
        self.image_label.setFixedSize(350, 350)  # 固定尺寸的显示区域
        self.image_label.setScaledContents(False)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid #ddd; background-color: #f5f5f5;")
        layout.addWidget(self.image_label)
        
        # 检测结果信息
        self.result_label = QLabel("等待检测...")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("color: #666; font-size: 9pt; padding: 5px;")
        layout.addWidget(self.result_label)
        
        # 设置整体样式
        self.setStyleSheet("""
            ROIPreviewWidget {
                border: 2px solid #ccc;
                border-radius: 5px;
                background-color: white;
            }
        """)
    
    def update_preview(self, image, detection_result):
        """更新预览图像和检测结果"""
        self.detection_result = detection_result
        
        # 显示图像
        if image is not None:
            # 转换为QPixmap
            if len(image.shape) == 2:
                # 灰度图
                height, width = image.shape
                bytes_per_line = width
                q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
            else:
                # RGB图
                height, width, channel = image.shape
                bytes_per_line = 3 * width
                q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
            
            pixmap = QPixmap.fromImage(q_image)
            
            # 缩放以适应固定的标签大小，保持宽高比
            # 使用固定尺寸确保所有ROI显示区域大小一致
            target_size = QSize(350, 350)
            scaled_pixmap = pixmap.scaled(
                target_size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            
            self.image_label.setPixmap(scaled_pixmap)
        
        # 更新检测结果文本
        if detection_result:
            num_cells = detection_result.get('num_cells', 0)
            total_area = detection_result.get('total_area', 0)
            result_text = f"检测到 {num_cells} 个细胞\n总面积: {total_area} 像素"
            self.result_label.setText(result_text)
            self.result_label.setStyleSheet("color: green; font-weight: bold; font-size: 10pt; padding: 5px;")
        else:
            self.result_label.setText("未检测到细胞")
            self.result_label.setStyleSheet("color: orange; font-size: 9pt; padding: 5px;")


class DynamicPreviewWindow(QDialog):
    """动态预览窗口 - 支持多ROI网格显示"""
    
    def __init__(self, parent, image_processor, brightfield_image, dark_correction=None, rois=None, use_full_roi=False, use_circular_mask=False, circular_radius=50):
        super().__init__(parent)
        self.setWindowTitle("动态细胞检测预览 - 多ROI模式")
        self.resize(1400, 900)
        
        self.image_processor = image_processor
        self.brightfield_image = brightfield_image
        self.dark_correction = dark_correction
        self.rois = rois if rois else []
        self.use_full_roi = use_full_roi
        self.use_circular_mask = use_circular_mask
        self.circular_radius = circular_radius
        self.logger = logging.getLogger(__name__)
        
        # 配置管理器
        self.config_manager = CellDetectionConfig()
        
        # 加载保存的参数
        saved_params = self.config_manager.load_parameters()
        
        # 参数变量
        self.gaussian_sigma = saved_params.get("gaussian_sigma", 1.5)
        self.threshold_method = saved_params.get("threshold_method", "otsu")
        self.min_area = saved_params.get("min_area", 500)
        self.closing_radius = saved_params.get("closing_radius", 5)
        self.opening_radius = saved_params.get("opening_radius", 2)
        self.smoothing_radius = saved_params.get("smoothing_radius", 3)
        
        # ROI预览部件列表
        self.roi_widgets = {}
        
        # 创建UI
        self.setup_ui()
        
        # 自动执行首次预览
        self.update_preview()
    
    def setup_ui(self):
        """创建UI"""
        main_layout = QHBoxLayout(self)
        
        # 左侧参数控制面板
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel)
        
        # 右侧ROI网格显示区域
        preview_area = self.create_preview_area()
        main_layout.addWidget(preview_area, 1)
    
    def create_control_panel(self):
        """创建参数控制面板"""
        panel = QGroupBox("检测参数")
        panel.setMaximumWidth(300)
        layout = QVBoxLayout(panel)
        
        # 检测模式指示器
        mode_group = QGroupBox("当前检测模式")
        mode_layout = QVBoxLayout(mode_group)
        if self.use_circular_mask:
            mode_text = f"🔵 圆形测量区域\n半径: {self.circular_radius} 像素"
            mode_color = "#2196F3"
        elif self.use_full_roi:
            mode_text = "🟢 完整ROI区域"
            mode_color = "#4CAF50"
        else:
            mode_text = "🟠 算法边缘检测"
            mode_color = "#FF9800"
        
        self.mode_label = QLabel(mode_text)
        self.mode_label.setStyleSheet(f"color: {mode_color}; font-weight: bold; font-size: 10pt; padding: 5px;")
        self.mode_label.setAlignment(Qt.AlignCenter)
        mode_layout.addWidget(self.mode_label)
        
        mode_info = QLabel("(在主窗口中切换检测模式)")
        mode_info.setStyleSheet("color: gray; font-size: 8pt;")
        mode_info.setAlignment(Qt.AlignCenter)
        mode_layout.addWidget(mode_info)
        layout.addWidget(mode_group)
        
        # 高斯模糊参数
        gauss_group = QGroupBox("高斯模糊 σ")
        gauss_layout = QHBoxLayout(gauss_group)
        self.gaussian_sigma_spin = QDoubleSpinBox()
        self.gaussian_sigma_spin.setRange(0.5, 3.0)
        self.gaussian_sigma_spin.setSingleStep(0.1)
        self.gaussian_sigma_spin.setValue(self.gaussian_sigma)
        self.gaussian_sigma_spin.setDecimals(1)
        gauss_layout.addWidget(self.gaussian_sigma_spin)
        gauss_layout.addWidget(QLabel("(0.5-3.0)"))
        layout.addWidget(gauss_group)
        
        # 阈值方法
        threshold_group = QGroupBox("阈值方法")
        threshold_layout = QHBoxLayout(threshold_group)
        self.threshold_combo = QComboBox()
        self.threshold_combo.addItems(["otsu", "triangle"])
        self.threshold_combo.setCurrentText(self.threshold_method)
        threshold_layout.addWidget(self.threshold_combo)
        layout.addWidget(threshold_group)
        
        # 最小细胞面积
        area_group = QGroupBox("最小面积 (像素)")
        area_layout = QHBoxLayout(area_group)
        self.min_area_spin = QSpinBox()
        self.min_area_spin.setRange(10, 10000)
        self.min_area_spin.setSingleStep(50)
        self.min_area_spin.setValue(self.min_area)
        area_layout.addWidget(self.min_area_spin)
        layout.addWidget(area_group)
        
        # 形态学关闭半径
        closing_group = QGroupBox("关闭半径")
        closing_layout = QHBoxLayout(closing_group)
        self.closing_radius_spin = QSpinBox()
        self.closing_radius_spin.setRange(1, 10)
        self.closing_radius_spin.setValue(self.closing_radius)
        closing_layout.addWidget(self.closing_radius_spin)
        closing_layout.addWidget(QLabel("(1-10)"))
        layout.addWidget(closing_group)
        
        # 形态学打开半径
        opening_group = QGroupBox("打开半径")
        opening_layout = QHBoxLayout(opening_group)
        self.opening_radius_spin = QSpinBox()
        self.opening_radius_spin.setRange(1, 10)
        self.opening_radius_spin.setValue(self.opening_radius)
        opening_layout.addWidget(self.opening_radius_spin)
        opening_layout.addWidget(QLabel("(1-10)"))
        layout.addWidget(opening_group)
        
        # 边缘平滑半径
        smoothing_group = QGroupBox("边缘平滑")
        smoothing_layout = QHBoxLayout(smoothing_group)
        self.smoothing_radius_spin = QSpinBox()
        self.smoothing_radius_spin.setRange(0, 5)
        self.smoothing_radius_spin.setValue(self.smoothing_radius)
        smoothing_layout.addWidget(self.smoothing_radius_spin)
        smoothing_layout.addWidget(QLabel("(0-5)"))
        layout.addWidget(smoothing_group)
        
        # 如果使用圆形或完整ROI模式，禁用算法参数控件
        if self.use_circular_mask or self.use_full_roi:
            self.gaussian_sigma_spin.setEnabled(False)
            self.threshold_combo.setEnabled(False)
            self.min_area_spin.setEnabled(False)
            self.closing_radius_spin.setEnabled(False)
            self.opening_radius_spin.setEnabled(False)
            self.smoothing_radius_spin.setEnabled(False)
            gauss_group.setTitle("高斯模糊 σ (已禁用)")
            threshold_group.setTitle("阈值方法 (已禁用)")
            area_group.setTitle("最小面积 (已禁用)")
            closing_group.setTitle("关闭半径 (已禁用)")
            opening_group.setTitle("打开半径 (已禁用)")
            smoothing_group.setTitle("边缘平滑 (已禁用)")
        
        # 更新预览按钮
        update_btn = QPushButton("🔄 更新预览 (F5)")
        update_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-size: 11pt;
                padding: 10px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        update_btn.clicked.connect(self.update_preview)
        layout.addWidget(update_btn)
        
        # 快捷键
        update_btn.setShortcut("F5")
        
        # 自动基准测试按钮
        benchmark_btn = QPushButton("🎯 自动基准测试")
        benchmark_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF6B35;
                color: white;
                font-size: 11pt;
                padding: 10px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #E55A2B;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        benchmark_btn.clicked.connect(self.run_auto_benchmark)
        # 如果使用圆形或完整ROI模式，禁用自动基准测试
        if self.use_circular_mask or self.use_full_roi:
            benchmark_btn.setEnabled(False)
            benchmark_btn.setToolTip("圆形/完整ROI模式下不需要参数优化")
        layout.addWidget(benchmark_btn)
        
        # 分隔线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        layout.addWidget(line)
        
        # 检测结果汇总
        result_group = QGroupBox("检测结果汇总")
        result_layout = QVBoxLayout(result_group)
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setMaximumHeight(150)
        self.summary_text.setStyleSheet("font-family: Consolas; font-size: 9pt;")
        result_layout.addWidget(self.summary_text)
        layout.addWidget(result_group)
        
        # 按钮
        button_layout = QVBoxLayout()
        
        save_btn = QPushButton("💾 保存参数")
        save_btn.clicked.connect(self.save_parameters)
        button_layout.addWidget(save_btn)
        
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        button_layout.addWidget(close_btn)
        
        layout.addLayout(button_layout)
        layout.addStretch()
        
        return panel
    
    def create_preview_area(self):
        """创建ROI预览网格区域"""
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        # 容器部件
        container = QWidget()
        self.grid_layout = QGridLayout(container)
        self.grid_layout.setSpacing(15)
        
        # 如果没有ROI，显示提示
        if not self.rois:
            no_roi_label = QLabel("未选择ROI\n将检测整个图像")
            no_roi_label.setAlignment(Qt.AlignCenter)
            no_roi_label.setStyleSheet("font-size: 14pt; color: #999;")
            self.grid_layout.addWidget(no_roi_label, 0, 0)
        else:
            # 计算网格布局 (每行最多3个ROI)
            cols = min(3, len(self.rois))
            
            for idx, roi in enumerate(self.rois):
                row = idx // cols
                col = idx % cols
                
                # 创建ROI预览部件
                roi_widget = ROIPreviewWidget(roi['id'], roi)
                self.roi_widgets[roi['id']] = roi_widget
                self.grid_layout.addWidget(roi_widget, row, col)
        
        scroll_area.setWidget(container)
        return scroll_area
    
    def update_preview(self):
        """更新所有ROI的预览"""
        try:
            # 获取当前参数
            self.gaussian_sigma = self.gaussian_sigma_spin.value()
            self.threshold_method = self.threshold_combo.currentText()
            self.min_area = self.min_area_spin.value()
            self.closing_radius = self.closing_radius_spin.value()
            self.opening_radius = self.opening_radius_spin.value()
            self.smoothing_radius = self.smoothing_radius_spin.value()
            
            # 更新图像处理器参数
            self.image_processor.gaussian_sigma = self.gaussian_sigma
            self.image_processor.threshold_method = self.threshold_method
            self.image_processor.min_area = self.min_area
            self.image_processor.closing_radius = self.closing_radius
            self.image_processor.opening_radius = self.opening_radius
            
            # 自动保存参数到配置文件（确保批处理使用最新的预览参数）
            self.save_parameters_silent()
            
            total_cells = 0
            total_area = 0
            
            # 先提取整个明场图像的R通道
            bf_r_full = self.image_processor.extract_bayer_r_channel(self.brightfield_image)
            
            # 处理每个ROI
            for roi in self.rois:
                roi_id = roi['id']
                x, y, w, h = roi['x'], roi['y'], roi['width'], roi['height']
                
                # 使用与批处理相同的细胞检测方法：对完整图像应用ROI限制
                # 这确保预览和批处理使用完全相同的细胞边界
                cell_mask_full = self.image_processor.detect_cells_in_brightfield(
                    self.brightfield_image,
                    dark_correction=self.dark_correction,
                    roi=(x, y, w, h),  # 传递ROI参数，使用与批处理相同的逻辑
                    use_full_roi=self.use_full_roi,
                    use_circular_mask=self.use_circular_mask,
                    circular_radius=self.circular_radius
                )
                
                # 从完整细胞掩膜中提取ROI区域用于可视化
                roi_mask = cell_mask_full[y:y+h, x:x+w]
                
                # 应用黑场校正到完整R通道图像
                if self.dark_correction is not None:
                    bf_r_corrected = self.image_processor.apply_dark_correction(bf_r_full, self.dark_correction)
                else:
                    bf_r_corrected = bf_r_full
                
                # 提取ROI区域用于可视化
                roi_r_corrected = bf_r_corrected[y:y+h, x:x+w]
                
                # 创建可视化图像
                roi_r_8bit = (roi_r_corrected / 256).astype(np.uint8)
                
                # 转换为RGB
                display_image = cv2.cvtColor(roi_r_8bit, cv2.COLOR_GRAY2RGB)
                
                # 绘制细胞轮廓（使用从完整图像检测得到的ROI细胞掩膜）
                contours, _ = cv2.findContours(
                    roi_mask.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )
                
                cv2.drawContours(display_image, contours, -1, (0, 255, 0), 2)
                
                # 计算统计信息
                num_cells = len(contours)
                roi_area = np.sum(roi_mask)
                
                total_cells += num_cells
                total_area += roi_area
                
                # 更新ROI部件
                detection_result = {
                    'num_cells': num_cells,
                    'total_area': roi_area
                }
                
                if roi_id in self.roi_widgets:
                    self.roi_widgets[roi_id].update_preview(display_image, detection_result)
            
            # 更新汇总信息
            summary = f"总计:\n"
            summary += f"  ROI数量: {len(self.rois)}\n"
            summary += f"  检测细胞总数: {total_cells}\n"
            summary += f"  总面积: {total_area} 像素\n"
            summary += f"\n当前参数:\n"
            summary += f"  高斯σ: {self.gaussian_sigma}\n"
            summary += f"  阈值方法: {self.threshold_method}\n"
            summary += f"  最小面积: {self.min_area}\n"
            summary += f"  关闭半径: {self.closing_radius}\n"
            summary += f"  打开半径: {self.opening_radius}\n"
            summary += f"  边缘平滑: {self.smoothing_radius}"
            
            self.summary_text.setPlainText(summary)
            
            self.logger.info(f"预览更新完成: {total_cells} 个细胞在 {len(self.rois)} 个ROI中")
        
        except Exception as e:
            error_msg = f"预览更新失败: {str(e)}"
            self.logger.error(error_msg)
            QMessageBox.critical(self, "预览失败", error_msg)
    
    def save_parameters_silent(self):
        """静默保存参数到配置文件（不显示消息框）"""
        try:
            params = {
                "gaussian_sigma": self.gaussian_sigma,
                "threshold_method": self.threshold_method,
                "min_area": self.min_area,
                "closing_radius": self.closing_radius,
                "opening_radius": self.opening_radius,
                "smoothing_radius": self.smoothing_radius
            }
            
            self.config_manager.save_parameters(params)
            self.logger.debug("检测参数已自动保存")
        
        except Exception as e:
            self.logger.error(f"自动保存参数失败: {str(e)}")
    
    def save_parameters(self):
        """保存参数到配置文件"""
        try:
            params = {
                "gaussian_sigma": self.gaussian_sigma,
                "threshold_method": self.threshold_method,
                "min_area": self.min_area,
                "closing_radius": self.closing_radius,
                "opening_radius": self.opening_radius,
                "smoothing_radius": self.smoothing_radius
            }
            
            self.config_manager.save_parameters(params)
            QMessageBox.information(self, "保存成功", "检测参数已保存")
            self.logger.info("检测参数已保存")
        
        except Exception as e:
            error_msg = f"参数保存失败: {str(e)}"
            self.logger.error(error_msg)
            QMessageBox.critical(self, "保存失败", error_msg)
    
    def run_auto_benchmark(self):
        """运行自动基准测试"""
        try:
            self.logger.info("启动自动基准测试...")
            
            # 如果没有ROI，使用整个图像
            test_roi = self.rois[0] if self.rois else None
            
            # 创建基准测试对话框
            benchmark_dialog = AutoBenchmarkDialog(
                self,
                self.image_processor,
                self.brightfield_image,
                self.dark_correction,
                test_roi
            )
            
            # 显示对话框并等待用户选择
            if benchmark_dialog.exec_() == QDialog.Accepted:
                selected_params = benchmark_dialog.get_selected_params()
                if selected_params:
                    # 应用选中的参数
                    self.gaussian_sigma_spin.setValue(selected_params['gaussian_sigma'])
                    self.closing_radius_spin.setValue(selected_params['closing_radius'])
                    self.opening_radius_spin.setValue(selected_params['opening_radius'])
                    
                    # 自动更新预览
                    self.update_preview()
                    
                    QMessageBox.information(self, "参数已应用", 
                                          "选中的参数组合已应用到检测预览中")
                    
                    self.logger.info(f"应用基准测试结果: {selected_params}")
                else:
                    self.logger.warning("用户取消了参数选择")
            else:
                self.logger.info("用户取消了基准测试")
        
        except Exception as e:
            error_msg = f"运行自动基准测试失败: {str(e)}"
            self.logger.error(error_msg)
            QMessageBox.critical(self, "基准测试失败", error_msg)


# 测试代码
if __name__ == '__main__':
    import sys
    from PyQt5.QtWidgets import QApplication
    from core.image_processor import ImageProcessor
    
    app = QApplication(sys.argv)
    
    # 创建测试数据
    test_image = np.random.randint(0, 65535, (1000, 1000), dtype=np.uint16)
    test_rois = [
        {'id': 1, 'x': 100, 'y': 100, 'width': 300, 'height': 300},
        {'id': 2, 'x': 500, 'y': 100, 'width': 300, 'height': 300},
        {'id': 3, 'x': 100, 'y': 500, 'width': 300, 'height': 300},
    ]
    
    processor = ImageProcessor()
    
    dialog = DynamicPreviewWindow(
        parent=None,
        image_processor=processor,
        brightfield_image=test_image,
        dark_correction=None,
        rois=test_rois
    )
    
    dialog.exec_()
    sys.exit()
