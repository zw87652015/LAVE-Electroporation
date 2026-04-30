"""
Interactive ROI tools for PyQt6.
Provides rectangle and sector ROI drawing capabilities.
"""

from PyQt6.QtWidgets import (QGraphicsView, QGraphicsScene, QGraphicsRectItem,
                              QGraphicsEllipseItem, QGraphicsPathItem, QGraphicsLineItem)
from PyQt6.QtCore import Qt, QRectF, QPointF, pyqtSignal, QLineF
from PyQt6.QtGui import QPen, QBrush, QColor, QPainterPath, QTransform, QPainter
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class RectangleROI(QGraphicsRectItem):
    """Draggable and resizable rectangle ROI."""
    
    HANDLE_SIZE = 8
    
    def __init__(self, rect: QRectF, parent=None):
        super().__init__(rect, parent)
        self.setFlags(
            QGraphicsRectItem.GraphicsItemFlag.ItemIsMovable |
            QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable |
            QGraphicsRectItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setPen(QPen(QColor(255, 0, 0), 2))
        self.setBrush(QBrush(QColor(255, 0, 0, 30)))
        
        self._resize_handle = None
        self._start_rect = None
        
    def get_coords(self) -> Tuple[int, int, int, int]:
        """Get ROI coordinates as (x, y, width, height)."""
        rect = self.sceneBoundingRect()
        return (int(rect.x()), int(rect.y()), 
                int(rect.width()), int(rect.height()))


class SectorROI(QGraphicsPathItem):
    """Sector (pie slice) ROI for radial analysis."""
    
    def __init__(self, center: QPointF, radius: float, 
                 start_angle: float, span_angle: float, parent=None):
        super().__init__(parent)
        self.center = center
        self.radius = radius
        self.start_angle = start_angle
        self.span_angle = span_angle
        
        self.setFlags(
            QGraphicsPathItem.GraphicsItemFlag.ItemIsMovable |
            QGraphicsPathItem.GraphicsItemFlag.ItemIsSelectable
        )
        self.setPen(QPen(QColor(0, 255, 0), 2))
        self.setBrush(QBrush(QColor(0, 255, 0, 30)))
        
        self._update_path()
        
    def _update_path(self):
        """Update the sector path."""
        path = QPainterPath()
        path.moveTo(self.center)
        
        # Create arc
        rect = QRectF(
            self.center.x() - self.radius,
            self.center.y() - self.radius,
            self.radius * 2,
            self.radius * 2
        )
        path.arcTo(rect, self.start_angle, self.span_angle)
        path.lineTo(self.center)
        
        self.setPath(path)
        
    def set_parameters(self, center: QPointF, radius: float,
                       start_angle: float, span_angle: float):
        """Update sector parameters."""
        self.center = center
        self.radius = radius
        self.start_angle = start_angle
        self.span_angle = span_angle
        self._update_path()
        
    def get_parameters(self) -> Tuple[float, float, float, float, float]:
        """Get sector parameters: (cx, cy, radius, start_angle, span_angle)."""
        pos = self.scenePos()
        return (self.center.x() + pos.x(), 
                self.center.y() + pos.y(),
                self.radius, self.start_angle, self.span_angle)


class ImageCanvas(QGraphicsView):
    """Interactive image canvas with ROI drawing capabilities."""
    
    roi_created = pyqtSignal(object)
    mouse_moved = pyqtSignal(float, float, float)  # x, y, intensity
    center_selected = pyqtSignal(float, float)  # x, y
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        
        self._image_item = None
        self._image_array = None
        self._drawing_mode = None  # 'rect', 'sector', 'center', None
        self._temp_item = None
        self._start_pos = None
        self._current_roi = None
        self._center_marker = None
        self._sector_overlay = None
        self._sector_center = None
        self._sector_radius = None
        self._sector_start_angle = None
        self._sector_end_angle = None
        
    def set_image(self, image: np.ndarray):
        """Set the displayed image."""
        from PyQt6.QtGui import QImage, QPixmap
        
        self._image_array = image.copy()
        
        # Normalize to 8-bit for display
        img_display = image.astype(np.float32)
        img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min() + 1e-10)
        img_display = (img_display * 255).astype(np.uint8)
        
        h, w = img_display.shape[:2]
        
        if img_display.ndim == 2:
            qimg = QImage(img_display.data, w, h, w, QImage.Format.Format_Grayscale8)
        else:
            qimg = QImage(img_display.data, w, h, w * 3, QImage.Format.Format_RGB888)
            
        pixmap = QPixmap.fromImage(qimg.copy())
        
        if self._image_item:
            self.scene.removeItem(self._image_item)
            
        self._image_item = self.scene.addPixmap(pixmap)
        self.scene.setSceneRect(0, 0, w, h)
        self.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        
    def set_drawing_mode(self, mode: Optional[str]):
        """Set drawing mode: 'rect', 'sector', 'center', or None."""
        self._drawing_mode = mode
        if mode:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.setCursor(Qt.CursorShape.ArrowCursor)
            
    def clear_roi(self):
        """Clear current ROI."""
        if self._current_roi:
            self.scene.removeItem(self._current_roi)
            self._current_roi = None
            
    def set_center_marker(self, x: float, y: float, radius: float = 5, color: QColor = QColor(255, 255, 0)):
        """Show a marker at the center position."""
        if self._center_marker:
            self.scene.removeItem(self._center_marker)
            
        self._center_marker = QGraphicsEllipseItem(
            x - radius, y - radius, radius * 2, radius * 2
        )
        self._center_marker.setPen(QPen(color, 2))
        self._center_marker.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 100)))
        self.scene.addItem(self._center_marker)

        if self._sector_overlay is not None:
            self._update_sector_overlay()
            
    def set_gaussian_marker(self, x: float, y: float, radius: float = 5):
        """Show a marker for Gaussian fit center (Cyan)."""
        if hasattr(self, '_gaussian_marker') and self._gaussian_marker:
            self.scene.removeItem(self._gaussian_marker)
            
        self._gaussian_marker = QGraphicsEllipseItem(
            x - radius, y - radius, radius * 2, radius * 2
        )
        # Cyan color for Gaussian
        color = QColor(0, 255, 255) 
        self._gaussian_marker.setPen(QPen(color, 2))
        self._gaussian_marker.setBrush(QBrush(QColor(0, 255, 255, 100)))
        self.scene.addItem(self._gaussian_marker)
        
    def set_max_marker(self, x: float, y: float, radius: float = 5):
        """Show a marker for Max Intensity center (Magenta)."""
        if hasattr(self, '_max_marker') and self._max_marker:
            self.scene.removeItem(self._max_marker)
            
        self._max_marker = QGraphicsEllipseItem(
            x - radius, y - radius, radius * 2, radius * 2
        )
        # Magenta color for Max Intensity
        color = QColor(255, 0, 255)
        self._max_marker.setPen(QPen(color, 2))
        self._max_marker.setBrush(QBrush(QColor(255, 0, 255, 100)))
        self.scene.addItem(self._max_marker)
        
    def clear_gaussian_marker(self):
        if hasattr(self, '_gaussian_marker') and self._gaussian_marker:
            self.scene.removeItem(self._gaussian_marker)
            self._gaussian_marker = None

    def clear_max_marker(self):
        if hasattr(self, '_max_marker') and self._max_marker:
            self.scene.removeItem(self._max_marker)
            self._max_marker = None

    def clear_sector_preview(self):
        """Remove the sector preview overlay."""
        if self._sector_overlay is not None:
            self.scene.removeItem(self._sector_overlay)
            self._sector_overlay = None

    def set_sector_preview(self, center_x: float, center_y: float,
                           start_angle_deg: float, end_angle_deg: float,
                           radius_px: float):
        """Set/refresh the sector preview overlay."""
        self._sector_center = (float(center_x), float(center_y))
        self._sector_radius = float(radius_px)
        self._sector_start_angle = float(start_angle_deg)
        self._sector_end_angle = float(end_angle_deg)
        self._update_sector_overlay()

    def _update_sector_overlay(self):
        if self._sector_center is None or self._sector_radius is None:
            return
        if self._sector_start_angle is None or self._sector_end_angle is None:
            return

        cx, cy = self._sector_center
        r = max(1.0, self._sector_radius)

        start = self._sector_start_angle % 360.0
        end = self._sector_end_angle % 360.0
        if start == end:
            span = 360.0
        elif end > start:
            span = end - start
        else:
            span = (end + 360.0) - start

        # PyQt QPainterPath arc angles: degrees, 0 at 3 o'clock, positive CCW
        # Our extractor uses: 0=right, 90=up (CCW). So we match directly.
        if self._sector_overlay is None:
            self._sector_overlay = SectorROI(QPointF(cx, cy), r, start, span)
            self._sector_overlay.setZValue(10)
            self.scene.addItem(self._sector_overlay)
        else:
            self._sector_overlay.set_parameters(QPointF(cx, cy), r, start, span)
        
    def mousePressEvent(self, event):
        """Handle mouse press for ROI drawing."""
        if self._drawing_mode and event.button() == Qt.MouseButton.LeftButton:
            self._start_pos = self.mapToScene(event.pos())
            
            if self._drawing_mode == 'center':
                x, y = self._start_pos.x(), self._start_pos.y()
                self.set_center_marker(x, y)
                self.center_selected.emit(x, y)
                self._drawing_mode = None
                self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
                self.setCursor(Qt.CursorShape.ArrowCursor)
                return
                
        super().mousePressEvent(event)
        
    def mouseMoveEvent(self, event):
        """Handle mouse move for ROI drawing and coordinate display."""
        pos = self.mapToScene(event.pos())
        x, y = pos.x(), pos.y()
        
        # Get intensity at position
        intensity = 0.0
        if self._image_array is not None:
            ix, iy = int(x), int(y)
            h, w = self._image_array.shape[:2]
            if 0 <= ix < w and 0 <= iy < h:
                intensity = float(self._image_array[iy, ix])
                
        self.mouse_moved.emit(x, y, intensity)
        
        # Draw temporary ROI
        if self._drawing_mode == 'rect' and self._start_pos:
            if self._temp_item:
                self.scene.removeItem(self._temp_item)
                
            rect = QRectF(self._start_pos, pos).normalized()
            self._temp_item = QGraphicsRectItem(rect)
            self._temp_item.setPen(QPen(QColor(255, 0, 0), 2, Qt.PenStyle.DashLine))
            self.scene.addItem(self._temp_item)
            
        super().mouseMoveEvent(event)
        
    def mouseReleaseEvent(self, event):
        """Handle mouse release to finalize ROI."""
        if self._drawing_mode == 'rect' and self._start_pos:
            end_pos = self.mapToScene(event.pos())
            rect = QRectF(self._start_pos, end_pos).normalized()
            
            if rect.width() > 5 and rect.height() > 5:
                self.clear_roi()
                if self._temp_item:
                    self.scene.removeItem(self._temp_item)
                    self._temp_item = None
                    
                self._current_roi = RectangleROI(rect)
                self.scene.addItem(self._current_roi)
                self.roi_created.emit(self._current_roi)
                
            self._start_pos = None
            
        super().mouseReleaseEvent(event)
        
    def wheelEvent(self, event):
        """Handle zoom with mouse wheel."""
        factor = 1.15
        if event.angleDelta().y() < 0:
            factor = 1 / factor
        self.scale(factor, factor)
        
    def get_current_roi_coords(self) -> Optional[Tuple[int, int, int, int]]:
        """Get current rectangle ROI coordinates."""
        if self._current_roi and isinstance(self._current_roi, RectangleROI):
            return self._current_roi.get_coords()
        return None
