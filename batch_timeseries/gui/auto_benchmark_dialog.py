#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动基准测试对话框 - PyQt5版本
Auto Benchmark Dialog - PyQt5 Version

显示参数组合测试结果并允许选择最佳参数
"""

from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QPushButton, QTableWidget, QTableWidgetItem,
                             QTextEdit, QGroupBox, QScrollArea, QWidget,
                             QMessageBox, QProgressBar, QComboBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt5.QtGui import QFont, QPixmap, QImage
import cv2
import os
import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging


class BenchmarkResult:
    """基准测试结果类"""

    def __init__(self, params, image, smoothness_score, completeness_score, total_score, cell_count, total_area):
        self.params = params
        self.image = image
        self.smoothness_score = smoothness_score
        self.completeness_score = completeness_score
        self.total_score = total_score
        self.cell_count = cell_count
        self.total_area = total_area


class BenchmarkWorker(QThread):
    """基准测试工作线程"""

    progress_updated = pyqtSignal(int, int, str)
    result_ready = pyqtSignal(BenchmarkResult)
    finished = pyqtSignal(list)

    def __init__(self, image_processor, brightfield_image, dark_correction, roi, param_combinations):
        super().__init__()
        self.image_processor = image_processor
        self.brightfield_image = brightfield_image
        self.dark_correction = dark_correction
        self.roi = roi
        self.param_combinations = param_combinations
        self.logger = logging.getLogger(__name__)
        self.results = []

    def run(self):
        """运行基准测试"""
        try:
            total_combinations = len(self.param_combinations)
            
            # 预处理：只执行一次R通道提取、黑场校正和ROI限制
            self.logger.info("预处理图像（R通道提取、黑场校正、ROI限制）...")
            self.progress_updated.emit(0, total_combinations, "预处理中...")
            
            # 提取R通道
            preprocessed_image = self.image_processor.extract_bayer_r_channel(self.brightfield_image)
            
            # 应用黑场校正
            if self.dark_correction is not None:
                preprocessed_image = self.image_processor.apply_dark_correction(preprocessed_image, self.dark_correction)
            
            # 提取ROI区域（而不是掩蔽）
            original_roi = None
            if self.roi is not None:
                x, y, w, h = self.roi
                original_roi = self.roi  # 保存原始ROI信息用于可视化
                # 提取ROI区域
                preprocessed_image = preprocessed_image[y:y+h, x:x+w].copy()
                self.logger.debug(f"提取ROI区域: ({x}, {y}) 尺寸: {w}×{h}")
            
            self.logger.info("预处理完成，开始参数组合测试")
            self.progress_updated.emit(0, total_combinations, "测试参数组合...")

            # 使用线程池并行处理
            max_workers = 8  # 使用8个线程进行并行处理以提高速度
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_params = {}
                for i, params in enumerate(self.param_combinations):
                    future = executor.submit(self.evaluate_combination, params, i + 1, preprocessed_image, original_roi)
                    future_to_params[future] = params

                for future in as_completed(future_to_params):
                    result = future.result()
                    if result:
                        self.results.append(result)
                        self.result_ready.emit(result)

                    current_count = len(self.results)
                    self.progress_updated.emit(current_count, total_combinations,
                                             f"测试参数组合 {current_count}/{total_combinations}")

            # 按总分排序
            self.results.sort(key=lambda x: x.total_score, reverse=True)

            self.finished.emit(self.results)

        except Exception as e:
            self.logger.error(f"基准测试失败: {str(e)}")

    def evaluate_combination(self, params, index, preprocessed_image, original_roi):
        """评估单个参数组合"""
        try:
            gaussian_sigma, closing_radius, opening_radius = params

            # 使用otsu方法
            threshold_method = 'otsu'

            # 调试日志：记录ROI信息
            self.logger.debug(f"评估参数组合 {index}: σ={gaussian_sigma}, 关闭={closing_radius}, 打开={opening_radius}, ROI={original_roi}")

            # 直接在预处理图像上运行细胞检测，跳过R通道提取、黑场校正和ROI限制
            cell_mask = self.image_processor.detect_cells_in_preprocessed_image(
                preprocessed_image,
                gaussian_sigma=gaussian_sigma,
                threshold_method=threshold_method,
                closing_radius=closing_radius,
                opening_radius=opening_radius
            )

            if cell_mask is None or np.sum(cell_mask) == 0:
                return None

            # 计算评估指标
            smoothness_score, completeness_score, total_score = self.calculate_scores(cell_mask)

            # 生成可视化图像
            visualization = self.create_visualization(cell_mask, preprocessed_image, original_roi)

            # 计算细胞统计
            import skimage.measure as measure
            labeled = measure.label(cell_mask)
            regions = measure.regionprops(labeled)
            cell_count = len(regions)
            total_area = sum(r.area for r in regions)

            result = BenchmarkResult(
                params=(gaussian_sigma, closing_radius, opening_radius),
                image=visualization,
                smoothness_score=smoothness_score,
                completeness_score=completeness_score,
                total_score=total_score,
                cell_count=cell_count,
                total_area=total_area
            )

            return result

        except Exception as e:
            self.logger.error(f"评估参数组合失败 {params}: {str(e)}")
            return None

    def calculate_scores(self, cell_mask):
        """计算评估分数"""
        try:
            import skimage.measure as measure
            from skimage import morphology
            import cv2

            # 获取轮廓
            contours, _ = cv2.findContours(cell_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                return 0.0, 0.0, 0.0

            # 取最大轮廓（假设单个细胞）
            largest_contour = max(contours, key=cv2.contourArea)

            # 计算光滑度分数 (基于圆形度和轮廓复杂度)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)

            if perimeter > 0:
                # 圆形度：4π × 面积 / 周长²，越接近1越圆滑
                circularity = 4 * np.pi * area / (perimeter * perimeter)

                # 轮廓复杂度：使用近似多边形
                epsilon = 0.02 * perimeter
                approx = cv2.approxPolyDP(largest_contour, epsilon, True)
                complexity = len(approx) / len(largest_contour) if len(largest_contour) > 0 else 1.0

                # 综合光滑度：圆形度权重0.7，复杂度权重0.3（复杂度越低越好）
                smoothness_score = 0.7 * min(1.0, circularity) + 0.3 * (1.0 - min(1.0, complexity))
            else:
                smoothness_score = 0.0

            # 计算完整性分数 (基于面积和紧密度，鼓励更小更紧凑的边界)
            # 使用convex hull来评估完整性
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)

            if hull_area > 0:
                solidity = area / hull_area

                # 计算边界大小相对于图像的比例
                mask_area = np.sum(cell_mask)
                image_area = cell_mask.shape[0] * cell_mask.shape[1]
                relative_size = mask_area / image_area

                # 完整性 = 紧密度(0.6) + 紧凑度(0.4)，鼓励更小更紧凑的细胞
                # 紧凑度：1 - relative_size，越小的轮廓得分越高
                compactness = 1.0 - min(1.0, relative_size * 10)  # 反转相对大小的偏好
                completeness_score = 0.6 * min(1.0, solidity) + 0.4 * compactness
            else:
                completeness_score = 0.0

            # 总分：光滑度权重0.75，完整性权重0.25（优先考虑圆形度和光滑度）
            total_score = 0.75 * smoothness_score + 0.25 * completeness_score

            return smoothness_score, completeness_score, total_score

        except Exception as e:
            self.logger.error(f"计算分数失败: {str(e)}")
            return 0.0, 0.0, 0.0

    def create_visualization(self, cell_mask, preprocessed_image, roi=None):
        """创建可视化图像 - 在预处理图像上叠加细胞轮廓"""
        try:
            # 将预处理图像归一化到0-255范围用于显示
            # 预处理图像是浮点数，需要转换为uint8
            if preprocessed_image.dtype != np.uint8:
                # 归一化到0-255范围
                img_min, img_max = preprocessed_image.min(), preprocessed_image.max()
                if img_max > img_min:
                    normalized = ((preprocessed_image - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                else:
                    normalized = (preprocessed_image * 255).astype(np.uint8)
            else:
                normalized = preprocessed_image

            # 转换为RGB用于显示（灰度图像转换为RGB）
            if len(normalized.shape) == 2:
                vis_image = cv2.cvtColor(normalized, cv2.COLOR_GRAY2RGB)
            else:
                vis_image = normalized.copy()

            # 在图像上绘制细胞轮廓（黄色平滑曲线）
            contours, _ = cv2.findContours(cell_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            
            # 为每个轮廓绘制平滑的黄色曲线
            for contour in contours:
                if len(contour) > 2:  # 需要至少3个点才能绘制曲线
                    # 使用更精细的近似来创建平滑曲线
                    epsilon = 0.005 * cv2.arcLength(contour, True)  # 更小的epsilon值创建更平滑的曲线
                    smooth_contour = cv2.approxPolyDP(contour, epsilon, True)
                    
                    # 绘制平滑的黄色轮廓线（与训练数据收集工具保持一致）
                    cv2.drawContours(vis_image, [smooth_contour], -1, (255, 255, 0), 2)

            # 注意：preprocessed_image现在已经是裁剪后的ROI区域，无需再次裁剪
            return vis_image

        except Exception as e:
            self.logger.error(f"创建可视化失败: {str(e)}")
            return np.zeros((100, 100, 3), dtype=np.uint8)


class AutoBenchmarkDialog(QDialog):
    """自动基准测试对话框"""

    def __init__(self, parent, image_processor, brightfield_image, dark_correction=None, roi=None):
        super().__init__(parent)
        self.setWindowTitle("细胞检测参数自动基准测试")
        self.resize(1200, 800)
        
        self.logger = logging.getLogger(__name__)
        
        self.image_processor = image_processor
        self.brightfield_image = brightfield_image
        self.dark_correction = dark_correction
        # Convert ROI dictionary to tuple format expected by detect_cells_in_brightfield
        if roi is not None and isinstance(roi, dict):
            self.roi = (roi['x'], roi['y'], roi['width'], roi['height'])
            self.logger.info(f"Converted ROI dict to tuple: {self.roi}")
        elif roi is not None:
            self.roi = roi
            self.logger.info(f"Using ROI as-is: {self.roi} (type: {type(self.roi)})")
        else:
            self.roi = roi
            self.logger.info("No ROI specified")
        self.results = []
        self.selected_result = None
        
        # 缓存相关
        self.cache_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'benchmark_cache.json')
        self.cached_roi = None
        self.cached_results = []
        
        self.setup_ui()
        self.generate_param_combinations()
        self.load_cached_results()

    def load_cached_results(self):
        """加载缓存的基准测试结果"""
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    cache_data = json.load(f)
                
                cached_roi = cache_data.get('roi')
                cached_results_data = cache_data.get('results', [])
                
                # 检查ROI是否匹配
                if self.roi_matches(cached_roi):
                    self.logger.info(f"发现匹配的缓存结果，ROI: {cached_roi}")
                    self.cached_roi = cached_roi
                    self.cached_results = self.deserialize_results(cached_results_data)
                    self.results = self.cached_results.copy()
                    
                    # 显示缓存的结果
                    if self.results:
                        self.display_top_results()
                        self.start_button.setText("重新运行基准测试")
                        self.logger.info(f"已加载 {len(self.results)} 个缓存的结果")
                else:
                    self.logger.info("ROI已改变，清除缓存结果")
                    self.clear_cache()
            else:
                self.logger.info("没有找到缓存文件")
        except Exception as e:
            self.logger.warning(f"加载缓存失败: {str(e)}")
            self.clear_cache()

    def save_cached_results(self):
        """保存基准测试结果到缓存"""
        try:
            if not self.results:
                return
            
            cache_data = {
                'roi': self.roi,
                'results': self.serialize_results(self.results)
            }
            
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"已保存 {len(self.results)} 个结果到缓存")
        except Exception as e:
            self.logger.error(f"保存缓存失败: {str(e)}")

    def clear_cache(self):
        """清除缓存"""
        try:
            if os.path.exists(self.cache_file):
                os.remove(self.cache_file)
                self.logger.info("已清除缓存文件")
            
            self.cached_roi = None
            self.cached_results = []
        except Exception as e:
            self.logger.error(f"清除缓存失败: {str(e)}")

    def roi_matches(self, cached_roi):
        """检查当前ROI是否与缓存的ROI匹配"""
        if self.roi is None and cached_roi is None:
            return True
        if self.roi is None or cached_roi is None:
            return False
        return tuple(self.roi) == tuple(cached_roi)

    def serialize_results(self, results):
        """序列化结果用于JSON存储"""
        serialized = []
        for result in results:
            # 不保存图像数据，只保存参数和分数
            serialized.append({
                'params': result.params,
                'smoothness_score': result.smoothness_score,
                'completeness_score': result.completeness_score,
                'total_score': result.total_score,
                'cell_count': result.cell_count,
                'total_area': result.total_area
            })
        return serialized

    def deserialize_results(self, serialized_data):
        """反序列化结果"""
        results = []
        for item in serialized_data:
            # 创建BenchmarkResult对象，但没有图像数据
            result = BenchmarkResult(
                params=tuple(item['params']),
                image=None,  # 缓存中不保存图像
                smoothness_score=item['smoothness_score'],
                completeness_score=item['completeness_score'],
                total_score=item['total_score'],
                cell_count=item['cell_count'],
                total_area=item['total_area']
            )
            results.append(result)
        return results

    def setup_ui(self):
        layout = QVBoxLayout(self)

        # 标题
        title_label = QLabel("细胞检测参数自动基准测试")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)

        # 参数组合信息
        info_group = QGroupBox("测试参数范围")
        info_layout = QVBoxLayout(info_group)

        self.param_info_text = QTextEdit()
        self.param_info_text.setReadOnly(True)
        self.param_info_text.setMaximumHeight(80)
        info_layout.addWidget(self.param_info_text)

        layout.addWidget(info_group)

        # 进度显示
        progress_group = QGroupBox("测试进度")
        progress_layout = QVBoxLayout(progress_group)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        progress_layout.addWidget(self.progress_bar)

        self.progress_label = QLabel("准备开始...")
        progress_layout.addWidget(self.progress_label)

        layout.addWidget(progress_group)

        # 结果表格
        results_group = QGroupBox("测试结果 (前5名)")
        results_layout = QVBoxLayout(results_group)

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(6)
        self.results_table.setHorizontalHeaderLabels([
            "排名", "参数组合", "光滑度", "完整性", "总分", "细胞数"
        ])

        # 设置列宽
        self.results_table.setColumnWidth(0, 60)   # 排名
        self.results_table.setColumnWidth(1, 200)  # 参数
        self.results_table.setColumnWidth(2, 80)   # 光滑度
        self.results_table.setColumnWidth(3, 80)   # 完整性
        self.results_table.setColumnWidth(4, 80)   # 总分
        self.results_table.setColumnWidth(5, 80)   # 细胞数

        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.itemSelectionChanged.connect(self.on_result_selected)

        results_layout.addWidget(self.results_table)

        layout.addWidget(results_group)

        # 预览区域
        preview_group = QGroupBox("选中结果预览")
        preview_layout = QHBoxLayout(preview_group)

        self.preview_label = QLabel("请先选择一个结果")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(300, 300)
        self.preview_label.setStyleSheet("border: 2px solid #ddd; background-color: #f5f5f5;")
        preview_layout.addWidget(self.preview_label)

        # 参数详情
        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setMaximumWidth(300)
        preview_layout.addWidget(self.detail_text)

        layout.addWidget(preview_group)

        # 按钮区域
        button_layout = QHBoxLayout()

        self.start_button = QPushButton("开始基准测试")
        self.start_button.clicked.connect(self.start_benchmark)
        button_layout.addWidget(self.start_button)

        self.apply_button = QPushButton("应用选中参数")
        self.apply_button.clicked.connect(self.apply_selected_params)
        self.apply_button.setEnabled(False)
        button_layout.addWidget(self.apply_button)

        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.reject)  # Use reject() so parameters are not applied
        button_layout.addWidget(self.close_button)

        layout.addLayout(button_layout)

    def generate_param_combinations(self):
        """生成参数组合"""
        gaussian_sigmas = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        closing_radii = [2, 4, 6, 8, 10]
        opening_radii = [2, 4, 6, 8, 10]

        self.param_combinations = []
        for sigma in gaussian_sigmas:
            for closing in closing_radii:
                for opening in opening_radii:
                    self.param_combinations.append((sigma, closing, opening))

        # 更新信息显示
        info_text = f"""测试参数范围:
• 高斯模糊 σ: {gaussian_sigmas}
• 关闭半径: {closing_radii}
• 打开半径: {opening_radii}

总组合数: {len(self.param_combinations)}
并行线程数: 8
阈值方法: otsu (固定)"""

        self.param_info_text.setPlainText(info_text)

    def start_benchmark(self):
        """开始基准测试"""
        if not self.param_combinations:
            QMessageBox.warning(self, "错误", "没有参数组合可以测试")
            return

        # 清除之前的缓存结果
        self.clear_cache()
        self.results = []
        self.results_table.setRowCount(0)
        self.selected_result = None
        self.apply_button.setEnabled(False)
        self.preview_label.setPixmap(QPixmap())  # 清除预览
        self.preview_label.setText("正在运行基准测试...")
        self.detail_text.clear()

        self.start_button.setEnabled(False)
        self.start_button.setText("运行中...")

        # 创建工作线程
        self.worker = BenchmarkWorker(
            self.image_processor,
            self.brightfield_image,
            self.dark_correction,
            self.roi,
            self.param_combinations
        )

        self.worker.progress_updated.connect(self.update_progress)
        self.worker.result_ready.connect(self.on_result_ready)
        self.worker.finished.connect(self.on_benchmark_finished)

        self.worker.start()

    def update_progress(self, current, total, message):
        """更新进度"""
        if total > 0:
            percentage = int((current / total) * 100)
            self.progress_bar.setValue(percentage)

        self.progress_label.setText(message)

    def on_result_ready(self, result):
        """处理单个结果"""
        self.results.append(result)

    def on_benchmark_finished(self, sorted_results):
        """基准测试完成"""
        self.results = sorted_results
        self.start_button.setEnabled(True)
        self.start_button.setText("重新运行基准测试")  # 改变按钮文本

        # 保存结果到缓存
        self.save_cached_results()

        # 显示前5名结果
        self.display_top_results()

        QMessageBox.information(self, "测试完成",
                              f"基准测试完成！共测试了 {len(self.param_combinations)} 个参数组合")

    def display_top_results(self):
        """显示前5名结果"""
        top_results = self.results[:5]

        self.results_table.setRowCount(len(top_results))

        for row, result in enumerate(top_results):
            # 排名
            rank_item = QTableWidgetItem(str(row + 1))
            rank_item.setData(Qt.UserRole, result)  # 存储结果对象
            self.results_table.setItem(row, 0, rank_item)

            # 参数组合
            params_text = f"σ={result.params[0]}, 关闭={result.params[1]}, 打开={result.params[2]}"
            self.results_table.setItem(row, 1, QTableWidgetItem(params_text))

            # 分数
            self.results_table.setItem(row, 2, QTableWidgetItem(f"{result.smoothness_score:.3f}"))
            self.results_table.setItem(row, 3, QTableWidgetItem(f"{result.completeness_score:.3f}"))
            self.results_table.setItem(row, 4, QTableWidgetItem(f"{result.total_score:.3f}"))
            self.results_table.setItem(row, 5, QTableWidgetItem(str(result.cell_count)))

    def on_result_selected(self):
        """结果选择改变"""
        selected_items = self.results_table.selectedItems()
        if not selected_items:
            return

        # 获取选中行的结果对象
        rank_item = self.results_table.item(selected_items[0].row(), 0)
        if rank_item:
            self.selected_result = rank_item.data(Qt.UserRole)
            self.update_preview()
            self.apply_button.setEnabled(True)

    def update_preview(self):
        """更新预览"""
        if not self.selected_result:
            return

        # 显示图像
        if self.selected_result.image is not None:
            height, width, channel = self.selected_result.image.shape
            bytes_per_line = 3 * width

            # 正确的方式从numpy数组创建QImage
            # 确保数据是连续的并且格式正确
            image_rgb = self.selected_result.image.copy()  # 确保是连续数组
            image_rgb = image_rgb.astype(np.uint8)  # 确保数据类型正确

            q_image = QImage(
                image_rgb.data.tobytes(),  # 转换为bytes
                width,
                height,
                bytes_per_line,
                QImage.Format_RGB888
            )
            pixmap = QPixmap.fromImage(q_image)

            # 缩放以适应标签大小，对于裁剪的ROI图像，使用适合的缩放
            target_size = QSize(300, 300)
            scaled_pixmap = pixmap.scaled(
                target_size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.preview_label.setPixmap(scaled_pixmap)
        else:
            # 缓存的结果没有图像数据
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("缓存的结果\n(无图像预览)")

        # 显示详细信息
        detail_text = f"""参数详情:
高斯σ: {self.selected_result.params[0]}
关闭半径: {self.selected_result.params[1]}
打开半径: {self.selected_result.params[2]}
阈值方法: otsu

评估分数:
光滑度: {self.selected_result.smoothness_score:.3f}
完整性: {self.selected_result.completeness_score:.3f}
总分: {self.selected_result.total_score:.3f}

细胞统计:
细胞数量: {self.selected_result.cell_count}
总面积: {self.selected_result.total_area} 像素"""

        self.detail_text.setPlainText(detail_text)

    def apply_selected_params(self):
        """应用选中的参数"""
        if not self.selected_result:
            QMessageBox.warning(self, "错误", "请先选择一个结果")
            return

        # 关闭对话框并传递选中的参数
        self.accept()

    def get_selected_params(self):
        """获取选中的参数"""
        if self.selected_result:
            gaussian_sigma, closing_radius, opening_radius = self.selected_result.params
            return {
                'gaussian_sigma': gaussian_sigma,
                'closing_radius': closing_radius,
                'opening_radius': opening_radius,
                'threshold_method': 'otsu'
            }
        return None
