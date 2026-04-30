#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-ROI Selector with PyQt5
支持多ROI绘制、移动、调整大小和删除
"""

from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QListWidget, QListWidgetItem, QMessageBox,
                             QGraphicsView, QGraphicsScene, QGraphicsRectItem,
                             QGraphicsPixmapItem, QSplitter, QWidget, QFrame,
                             QSlider, QCheckBox)
from PyQt5.QtCore import Qt, QRectF, QPointF, pyqtSignal, QSizeF
from PyQt5.QtGui import QPen, QBrush, QColor, QPixmap, QImage, QPainter
import numpy as np
import cv2
import os
import sys
import cv2

class ResizableROI(QGraphicsRectItem):
    """可调整大小的ROI矩形"""
    
    HANDLE_SIZE = 8  # 调整手柄大小
    
    def __init__(self, rect, roi_id, parent=None):
        super().__init__(rect, parent)
        self.roi_id = roi_id
        self.setFlag(QGraphicsRectItem.ItemIsMovable, True)
        self.setFlag(QGraphicsRectItem.ItemIsSelectable, True)
        self.setFlag(QGraphicsRectItem.ItemSendsGeometryChanges, True)
        
        # 设置样式
        self.normal_pen = QPen(QColor(0, 255, 0), 2, Qt.SolidLine)
        self.selected_pen = QPen(QColor(255, 255, 0), 3, Qt.SolidLine)
        self.setPen(self.normal_pen)
        self.setBrush(QBrush(QColor(0, 255, 0, 30)))
        
        # 调整手柄
        self.handles = []
        self.create_handles()
        
        # 状态
        self.resize_handle = None
        self.resize_start_pos = None
        self.resize_start_rect = None
        
    def create_handles(self):
        """创建8个调整手柄（四角+四边中点）"""
        handle_positions = [
            'top_left', 'top_center', 'top_right',
            'middle_left', 'middle_right',
            'bottom_left', 'bottom_center', 'bottom_right'
        ]
        
        for pos in handle_positions:
            handle = QGraphicsRectItem(0, 0, self.HANDLE_SIZE, self.HANDLE_SIZE, self)
            handle.setBrush(QBrush(QColor(255, 255, 0)))
            handle.setPen(QPen(QColor(0, 0, 0), 1))
            handle.setFlag(QGraphicsRectItem.ItemIsMovable, False)
            handle.setFlag(QGraphicsRectItem.ItemIsSelectable, False)
            handle.setVisible(False)
            handle.setData(0, pos)  # 存储位置信息
            self.handles.append(handle)
        
        self.update_handle_positions()
    
    def update_handle_positions(self):
        """更新手柄位置"""
        rect = self.rect()
        positions = [
            (rect.left(), rect.top()),           # top_left
            (rect.center().x(), rect.top()),     # top_center
            (rect.right(), rect.top()),          # top_right
            (rect.left(), rect.center().y()),    # middle_left
            (rect.right(), rect.center().y()),   # middle_right
            (rect.left(), rect.bottom()),        # bottom_left
            (rect.center().x(), rect.bottom()),  # bottom_center
            (rect.right(), rect.bottom())        # bottom_right
        ]
        
        for handle, (x, y) in zip(self.handles, positions):
            handle.setRect(x - self.HANDLE_SIZE/2, y - self.HANDLE_SIZE/2,
                          self.HANDLE_SIZE, self.HANDLE_SIZE)
    
    def itemChange(self, change, value):
        """处理项目变化"""
        if change == QGraphicsRectItem.ItemSelectedChange:
            # 选中状态改变
            if value:
                self.setPen(self.selected_pen)
                for handle in self.handles:
                    handle.setVisible(True)
            else:
                self.setPen(self.normal_pen)
                for handle in self.handles:
                    handle.setVisible(False)
        
        elif change == QGraphicsRectItem.ItemPositionHasChanged:
            # 位置改变后更新手柄
            self.update_handle_positions()
        
        return super().itemChange(change, value)
    
    def setRect(self, *args):
        """重写setRect以更新手柄"""
        super().setRect(*args)
        self.update_handle_positions()
    
    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton:
            # 检查是否点击在手柄上
            for handle in self.handles:
                if handle.isVisible() and handle.contains(event.pos()):
                    self.resize_handle = handle.data(0)
                    self.resize_start_pos = event.scenePos()
                    self.resize_start_rect = QRectF(self.rect())
                    event.accept()
                    return
        
        super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self.resize_handle:
            # 调整大小
            delta = event.scenePos() - self.resize_start_pos
            new_rect = QRectF(self.resize_start_rect)
            
            handle_pos = self.resize_handle
            
            # 根据手柄位置调整矩形
            if 'left' in handle_pos:
                new_rect.setLeft(self.resize_start_rect.left() + delta.x())
            if 'right' in handle_pos:
                new_rect.setRight(self.resize_start_rect.right() + delta.x())
            if 'top' in handle_pos:
                new_rect.setTop(self.resize_start_rect.top() + delta.y())
            if 'bottom' in handle_pos:
                new_rect.setBottom(self.resize_start_rect.bottom() + delta.y())
            
            # 确保最小尺寸
            if new_rect.width() >= 10 and new_rect.height() >= 10:
                self.setRect(new_rect.normalized())
            
            event.accept()
        else:
            # 移动
            super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if self.resize_handle:
            self.resize_handle = None
            self.resize_start_pos = None
            self.resize_start_rect = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)
    
    def get_roi_data(self):
        """获取ROI数据 (x, y, width, height)"""
        rect = self.rect()
        pos = self.pos()
        return {
            'id': self.roi_id,
            'x': int(rect.x() + pos.x()),
            'y': int(rect.y() + pos.y()),
            'width': int(rect.width()),
            'height': int(rect.height())
        }


class ROIGraphicsView(QGraphicsView):
    """自定义图形视图，支持ROI绘制"""
    
    roi_drawn = pyqtSignal(QRectF)  # ROI绘制完成信号
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.NoDrag)
        
        # 绘制状态
        self.drawing_enabled = False
        self.drawing = False
        self.start_point = None
        self.current_rect = None
        
    def enable_drawing(self):
        """启用绘制模式"""
        self.drawing_enabled = True
        self.setDragMode(QGraphicsView.NoDrag)
        self.setCursor(Qt.CrossCursor)
    
    def disable_drawing(self):
        """禁用绘制模式"""
        self.drawing_enabled = False
        self.setDragMode(QGraphicsView.NoDrag)
        self.setCursor(Qt.ArrowCursor)
        if self.current_rect:
            self.scene().removeItem(self.current_rect)
            self.current_rect = None
    
    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if self.drawing_enabled and event.button() == Qt.LeftButton:
            self.drawing = True
            self.start_point = self.mapToScene(event.pos())
            
            # 创建临时矩形
            self.current_rect = QGraphicsRectItem()
            self.current_rect.setPen(QPen(QColor(255, 0, 0), 2, Qt.DashLine))
            self.current_rect.setBrush(QBrush(QColor(255, 0, 0, 30)))
            self.scene().addItem(self.current_rect)
            
            event.accept()
        else:
            super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self.drawing and self.current_rect:
            current_point = self.mapToScene(event.pos())
            rect = QRectF(self.start_point, current_point).normalized()
            self.current_rect.setRect(rect)
            event.accept()
        else:
            super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if self.drawing and event.button() == Qt.LeftButton:
            self.drawing = False
            
            if self.current_rect:
                rect = self.current_rect.rect()
                self.scene().removeItem(self.current_rect)
                self.current_rect = None
                
                # 检查最小尺寸
                if rect.width() >= 10 and rect.height() >= 10:
                    self.roi_drawn.emit(rect)
                
            self.disable_drawing()
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class MultiROISelectorDialog(QDialog):
    """多ROI选择对话框"""
    
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.setWindowTitle("多ROI选择器")
        self.resize(1200, 800)
        
        # 数据
        self.image = image  # numpy array (H, W, 3) BGR
        self.original_image = image.copy()
        self.rois = []  # 存储ResizableROI对象
        self.roi_counter = 0

        self.display_exposure = 0
        self.display_contrast = 1.0
        self.display_gamma = 1.0
        self.display_clahe_enabled = False
        self.display_clahe_clip_limit = 2.0
        self.display_invert = False
        self._pixmap_bytes = None
        
        # 创建界面
        self.setup_ui()
        
        # 显示图像
        self.display_image()
    
    def setup_ui(self):
        """创建界面"""
        main_layout = QHBoxLayout(self)
        
        # 创建分割器
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧：图像显示区域
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        
        # 图像视图
        self.scene = QGraphicsScene()
        self.view = ROIGraphicsView()
        self.view.setScene(self.scene)
        self.view.roi_drawn.connect(self.on_roi_drawn)
        left_layout.addWidget(self.view)
        
        # 图像控制按钮
        image_control_layout = QHBoxLayout()
        self.zoom_in_btn = QPushButton("放大 (+)")
        self.zoom_out_btn = QPushButton("缩小 (-)")
        self.fit_btn = QPushButton("适应窗口")
        
        self.zoom_in_btn.clicked.connect(lambda: self.view.scale(1.2, 1.2))
        self.zoom_out_btn.clicked.connect(lambda: self.view.scale(1/1.2, 1/1.2))
        self.fit_btn.clicked.connect(self.fit_image)
        
        image_control_layout.addWidget(self.zoom_in_btn)
        image_control_layout.addWidget(self.zoom_out_btn)
        image_control_layout.addWidget(self.fit_btn)
        image_control_layout.addStretch()
        
        left_layout.addLayout(image_control_layout)
        
        # 右侧：控制面板
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_widget.setMaximumWidth(300)
        
        # 标题
        title_label = QLabel("ROI管理")
        title_label.setStyleSheet("font-size: 14pt; font-weight: bold;")
        right_layout.addWidget(title_label)
        
        # 添加ROI按钮
        self.add_roi_btn = QPushButton("➕ 添加新ROI")
        self.add_roi_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-size: 12pt;
                padding: 10px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
        """)
        self.add_roi_btn.clicked.connect(self.start_drawing_roi)
        right_layout.addWidget(self.add_roi_btn)
        
        # YOLO自动检测按钮
        self.auto_detect_btn = QPushButton("🤖 YOLO自动检测细胞")
        self.auto_detect_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                font-size: 12pt;
                padding: 10px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:pressed {
                background-color: #0D47A1;
            }
        """)
        self.auto_detect_btn.clicked.connect(self.auto_detect_cells)
        right_layout.addWidget(self.auto_detect_btn)
        
        # 说明文字
        instruction_label = QLabel(
            "• 点击'YOLO自动检测'自动识别所有细胞\n"
            "• 点击'添加新ROI'手动绘制矩形\n\n"
            "选中ROI后可以：\n"
            "• 拖动移动位置\n"
            "• 拖动角点调整大小\n"
            "• 按Delete键删除"
        )
        instruction_label.setWordWrap(True)
        instruction_label.setStyleSheet("color: #666; font-size: 9pt;")
        right_layout.addWidget(instruction_label)
        
        # ROI列表
        list_label = QLabel("当前ROI列表:")
        list_label.setStyleSheet("font-weight: bold; margin-top: 10px;")
        right_layout.addWidget(list_label)
        
        self.roi_list = QListWidget()
        self.roi_list.itemClicked.connect(self.on_roi_list_item_clicked)
        right_layout.addWidget(self.roi_list)
        
        # 操作按钮
        button_layout = QHBoxLayout()
        
        self.delete_btn = QPushButton("删除选中")
        self.delete_btn.clicked.connect(self.delete_selected_roi)
        button_layout.addWidget(self.delete_btn)
        
        self.clear_all_btn = QPushButton("清空全部")
        self.clear_all_btn.clicked.connect(self.clear_all_rois)
        button_layout.addWidget(self.clear_all_btn)
        
        right_layout.addLayout(button_layout)

        # 显示增强（仅用于视觉体验）
        enhance_frame = QFrame()
        enhance_frame.setFrameStyle(QFrame.StyledPanel)
        enhance_layout = QVBoxLayout(enhance_frame)

        enhance_title = QLabel("显示增强(仅预览)")
        enhance_title.setStyleSheet("font-weight: bold; margin-top: 8px;")
        enhance_layout.addWidget(enhance_title)

        self.exposure_label = QLabel("曝光/亮度: 0")
        enhance_layout.addWidget(self.exposure_label)
        self.exposure_slider = QSlider(Qt.Horizontal)
        self.exposure_slider.setRange(-100, 100)
        self.exposure_slider.setValue(0)
        self.exposure_slider.valueChanged.connect(self.on_display_enhance_changed)
        enhance_layout.addWidget(self.exposure_slider)

        self.contrast_label = QLabel("对比度: 1.00")
        enhance_layout.addWidget(self.contrast_label)
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(50, 300)
        self.contrast_slider.setValue(100)
        self.contrast_slider.valueChanged.connect(self.on_display_enhance_changed)
        enhance_layout.addWidget(self.contrast_slider)

        self.gamma_label = QLabel("Gamma: 1.00")
        enhance_layout.addWidget(self.gamma_label)
        self.gamma_slider = QSlider(Qt.Horizontal)
        self.gamma_slider.setRange(10, 300)
        self.gamma_slider.setValue(100)
        self.gamma_slider.valueChanged.connect(self.on_display_enhance_changed)
        enhance_layout.addWidget(self.gamma_slider)

        self.clahe_checkbox = QCheckBox("启用CLAHE(局部对比度)")
        self.clahe_checkbox.stateChanged.connect(self.on_display_enhance_changed)
        enhance_layout.addWidget(self.clahe_checkbox)

        self.clahe_label = QLabel("CLAHE ClipLimit: 2.0")
        enhance_layout.addWidget(self.clahe_label)
        self.clahe_slider = QSlider(Qt.Horizontal)
        self.clahe_slider.setRange(10, 80)
        self.clahe_slider.setValue(20)
        self.clahe_slider.valueChanged.connect(self.on_display_enhance_changed)
        enhance_layout.addWidget(self.clahe_slider)

        self.invert_checkbox = QCheckBox("反相显示")
        self.invert_checkbox.stateChanged.connect(self.on_display_enhance_changed)
        enhance_layout.addWidget(self.invert_checkbox)

        reset_layout = QHBoxLayout()
        reset_layout.addStretch()
        self.reset_enhance_btn = QPushButton("重置")
        self.reset_enhance_btn.clicked.connect(self.reset_display_enhance)
        reset_layout.addWidget(self.reset_enhance_btn)
        reset_layout.addStretch()
        enhance_layout.addLayout(reset_layout)

        right_layout.addWidget(enhance_frame)
        
        right_layout.addStretch()
        
        # 底部按钮
        bottom_layout = QHBoxLayout()
        
        self.ok_btn = QPushButton("确定")
        self.ok_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                font-size: 11pt;
                padding: 8px 20px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #0b7dda;
            }
        """)
        self.ok_btn.clicked.connect(self.accept)
        
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                font-size: 11pt;
                padding: 8px 20px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #da190b;
            }
        """)
        self.cancel_btn.clicked.connect(self.reject)
        
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.ok_btn)
        bottom_layout.addWidget(self.cancel_btn)
        
        right_layout.addLayout(bottom_layout)
        
        # 添加到分割器
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        
        main_layout.addWidget(splitter)
        
        # 设置键盘事件
        self.setFocusPolicy(Qt.StrongFocus)
    
    def display_image(self):
        """显示图像"""
        display_bgr = self.get_display_image_bgr()

        if len(display_bgr.shape) == 3:
            rgb_image = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = cv2.cvtColor(display_bgr, cv2.COLOR_GRAY2RGB)

        rgb_image = np.ascontiguousarray(rgb_image.astype(np.uint8))
        height, width, _ = rgb_image.shape
        bytes_per_line = 3 * width
        self._pixmap_bytes = rgb_image.data.tobytes()
        q_image = QImage(self._pixmap_bytes, width, height, bytes_per_line, QImage.Format_RGB888)

        pixmap = QPixmap.fromImage(q_image)
        if hasattr(self, 'pixmap_item') and self.pixmap_item is not None:
            self.pixmap_item.setPixmap(pixmap)
        else:
            self.pixmap_item = QGraphicsPixmapItem(pixmap)
            self.scene.addItem(self.pixmap_item)

        self.scene.setSceneRect(QRectF(0, 0, width, height))
        self.fit_image()

    def get_display_image_bgr(self):
        exposure = int(self.display_exposure)
        contrast = float(self.display_contrast)
        gamma = float(self.display_gamma)
        clahe_enabled = bool(self.display_clahe_enabled)
        clahe_clip = float(self.display_clahe_clip_limit)
        invert = bool(self.display_invert)

        src = self.original_image
        if src is None:
            return self.image

        out = cv2.convertScaleAbs(src, alpha=contrast, beta=exposure)

        if gamma != 1.0 and gamma > 0:
            inv_gamma = 1.0 / gamma
            lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
            out = cv2.LUT(out, lut)

        if clahe_enabled:
            try:
                clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
                if out.ndim == 2 or out.shape[2] == 1:
                    out = clahe.apply(out)
                else:
                    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
                    l, a, b = cv2.split(lab)
                    l2 = clahe.apply(l)
                    lab2 = cv2.merge((l2, a, b))
                    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
            except Exception:
                pass

        if invert:
            out = 255 - out

        return out

    def on_display_enhance_changed(self):
        self.display_exposure = int(self.exposure_slider.value())
        self.display_contrast = float(self.contrast_slider.value()) / 100.0
        self.display_gamma = float(self.gamma_slider.value()) / 100.0
        self.display_clahe_enabled = self.clahe_checkbox.isChecked()
        self.display_clahe_clip_limit = float(self.clahe_slider.value()) / 10.0
        self.display_invert = self.invert_checkbox.isChecked()
        self.exposure_label.setText(f"曝光/亮度: {self.display_exposure}")
        self.contrast_label.setText(f"对比度: {self.display_contrast:.2f}")
        self.gamma_label.setText(f"Gamma: {self.display_gamma:.2f}")
        self.clahe_label.setText(f"CLAHE ClipLimit: {self.display_clahe_clip_limit:.1f}")
        self.display_image()

    def reset_display_enhance(self):
        self.exposure_slider.blockSignals(True)
        self.contrast_slider.blockSignals(True)
        self.gamma_slider.blockSignals(True)
        self.clahe_checkbox.blockSignals(True)
        self.clahe_slider.blockSignals(True)
        self.invert_checkbox.blockSignals(True)
        self.exposure_slider.setValue(0)
        self.contrast_slider.setValue(100)
        self.gamma_slider.setValue(100)
        self.clahe_checkbox.setChecked(False)
        self.clahe_slider.setValue(20)
        self.invert_checkbox.setChecked(False)
        self.exposure_slider.blockSignals(False)
        self.contrast_slider.blockSignals(False)
        self.gamma_slider.blockSignals(False)
        self.clahe_checkbox.blockSignals(False)
        self.clahe_slider.blockSignals(False)
        self.invert_checkbox.blockSignals(False)
        self.on_display_enhance_changed()
    
    def fit_image(self):
        """适应窗口大小"""
        self.view.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)
    
    def start_drawing_roi(self):
        """开始绘制ROI"""
        self.view.enable_drawing()
        self.add_roi_btn.setText("🖊️ 绘制中... (拖动鼠标)")
        self.add_roi_btn.setEnabled(False)
    
    def on_roi_drawn(self, rect):
        """ROI绘制完成"""
        self.roi_counter += 1
        
        # 创建可调整大小的ROI
        roi_item = ResizableROI(rect, self.roi_counter)
        self.scene.addItem(roi_item)
        self.rois.append(roi_item)
        
        # 添加到列表
        self.update_roi_list()
        
        # 恢复按钮
        self.add_roi_btn.setText("➕ 添加新ROI")
        self.add_roi_btn.setEnabled(True)
    
    def update_roi_list(self):
        """更新ROI列表"""
        self.roi_list.clear()
        
        for roi in self.rois:
            data = roi.get_roi_data()
            item_text = f"ROI {data['id']}: ({data['x']}, {data['y']}) {data['width']}×{data['height']}"
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, roi)
            self.roi_list.addItem(item)
    
    def on_roi_list_item_clicked(self, item):
        """列表项点击"""
        # 清除所有选中
        for roi in self.rois:
            roi.setSelected(False)
        
        # 选中对应的ROI
        roi = item.data(Qt.UserRole)
        if roi:
            roi.setSelected(True)
            self.view.centerOn(roi)
    
    def delete_selected_roi(self):
        """删除选中的ROI"""
        selected_items = [item for item in self.scene.selectedItems() 
                         if isinstance(item, ResizableROI)]
        
        if not selected_items:
            QMessageBox.warning(self, "警告", "请先选择要删除的ROI")
            return
        
        for roi in selected_items:
            self.scene.removeItem(roi)
            if roi in self.rois:
                self.rois.remove(roi)
        
        self.update_roi_list()
    
    def clear_all_rois(self):
        """清空所有ROI"""
        if not self.rois:
            return
        
        reply = QMessageBox.question(
            self, "确认", "确定要清空所有ROI吗？",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            for roi in self.rois[:]:
                self.scene.removeItem(roi)
                self.rois.remove(roi)
            
            self.roi_counter = 0
            self.update_roi_list()
    
    def keyPressEvent(self, event):
        """键盘事件"""
        if event.key() == Qt.Key_Delete:
            self.delete_selected_roi()
        else:
            super().keyPressEvent(event)
    
    def auto_detect_cells(self):
        """使用YOLO11自动检测细胞并创建ROI"""
        try:
            # 保存临时图像文件
            import tempfile
            temp_dir = tempfile.gettempdir()
            temp_image_path = os.path.join(temp_dir, "temp_brightfield.png")
            cv2.imwrite(temp_image_path, self.image)
            
            # 加载YOLO模型
            yolo_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "..", "YoloVersion", "StaticImage"
            )
            
            # 添加YOLO路径到sys.path
            if yolo_path not in sys.path:
                sys.path.insert(0, yolo_path)
            
            try:
                from ultralytics import YOLO
            except ImportError:
                QMessageBox.warning(
                    self, "缺少依赖",
                    "未安装ultralytics库。\n\n请运行: pip install ultralytics"
                )
                return
            
            # 加载自定义训练的模型
            model_path = os.path.join(
                yolo_path,
                "trained_models", "cell_detection_v2", "weights", "best.pt"
            )
            
            if not os.path.exists(model_path):
                QMessageBox.warning(
                    self, "模型未找到",
                    f"YOLO模型文件不存在:\n{model_path}\n\n"
                    "请确保已训练模型或使用默认模型。"
                )
                return
            
            # 显示进度提示
            QMessageBox.information(
                self, "正在检测",
                "正在使用YOLO11检测细胞...\n请稍候"
            )
            
            # 加载模型并检测
            model = YOLO(model_path)
            results = model.predict(
                source=temp_image_path,
                conf=0.25,  # 置信度阈值
                iou=0.45,   # IOU阈值
                verbose=False
            )
            
            # 解析检测结果
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
                    confidences = result.boxes.conf.cpu().numpy()
                    
                    # 为每个检测到的细胞创建ROI
                    added_count = 0
                    for box, conf in zip(boxes, confidences):
                        x1, y1, x2, y2 = box
                        
                        # 创建ROI
                        self.roi_counter += 1
                        roi_rect = QRectF(x1, y1, x2 - x1, y2 - y1)
                        roi = ResizableROI(roi_rect, self.roi_counter)
                        self.scene.addItem(roi)
                        self.rois.append(roi)
                        added_count += 1
                    
                    self.update_roi_list()
                    
                    QMessageBox.information(
                        self, "检测完成",
                        f"成功检测到 {added_count} 个细胞！\n\n"
                        "您可以：\n"
                        "• 拖动调整ROI位置和大小\n"
                        "• 选中后按Delete删除不需要的ROI\n"
                        "• 点击'添加新ROI'手动添加遗漏的细胞"
                    )
                else:
                    QMessageBox.information(
                        self, "未检测到细胞",
                        "YOLO未检测到任何细胞。\n\n"
                        "您可以：\n"
                        "• 调整图像亮度/对比度\n"
                        "• 手动点击'添加新ROI'绘制"
                    )
            
            # 清理临时文件
            try:
                os.remove(temp_image_path)
            except:
                pass
        
        except Exception as e:
            QMessageBox.critical(
                self, "检测失败",
                f"YOLO自动检测失败:\n{str(e)}\n\n"
                "请使用手动绘制ROI功能。"
            )
            import traceback
            print(traceback.format_exc())
    
    def get_rois(self):
        """获取所有ROI数据"""
        return [roi.get_roi_data() for roi in self.rois]


# 测试代码
if __name__ == '__main__':
    import sys
    from PyQt5.QtWidgets import QApplication
    
    app = QApplication(sys.argv)
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
    
    dialog = MultiROISelectorDialog(test_image)
    
    if dialog.exec_() == QDialog.Accepted:
        rois = dialog.get_rois()
        print("Selected ROIs:")
        for roi in rois:
            print(f"  ROI {roi['id']}: ({roi['x']}, {roi['y']}) {roi['width']}×{roi['height']}")
    
    sys.exit()
