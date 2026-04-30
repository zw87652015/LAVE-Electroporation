from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsEllipseItem, QGraphicsItem, QGraphicsTextItem
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QRectF
from PyQt6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QBrush, QWheelEvent, QMouseEvent, QFont
import numpy as np
import cv2

class ROIItem(QGraphicsEllipseItem):
    def __init__(self, x, y, radius, roi_id, color="#FF0000", parent=None):
        # QGraphicsEllipseItem takes (x, y, w, h) of bounding box
        # Our ROI is defined by center (x,y) and radius
        # Top-left corner is (x - radius, y - radius)
        # Width/Height is 2 * radius
        super().__init__(x - radius, y - radius, 2 * radius, 2 * radius, parent)
        self.roi_id = roi_id
        self.roi_center = QPointF(x, y)
        self.roi_radius = radius
        self.base_color = QColor(color)
        
        self.setPen(QPen(self.base_color, 2))
        self.setBrush(QBrush(QColor(0, 0, 0, 0))) # Transparent fill
        
        # Flags for interaction
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                      QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
                      QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
                      
        # Label
        self.label = QGraphicsTextItem(f"{roi_id}", self)
        self.label.setDefaultTextColor(self.base_color)
        font = QFont()
        font.setBold(True)
        font.setPointSize(10)
        self.label.setFont(font)
        self.update_label_pos()
        
    def update_label_pos(self):
        # Position label slightly outside top-left
        rect = self.rect()
        self.label.setPos(rect.x(), rect.y() - 20)
        
    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            # Handle movement
            # Value is the new position (QPointF) relative to original position (0,0) usually?
            # Actually, scenePos changes.
            pass
        return super().itemChange(change, value)
        
    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        # Update internal center based on new rect position
        # For a movable item, pos() is the offset from initial position.
        # rect() stays same relative to item coordinates.
        # So actual center is initial_center + pos()
        pass

    def get_geometry(self):
        # Current position in scene coords
        # The rect is in item coords (centered around 0 if we setPos, or offset if we drew offset)
        # Here we drew it at (x-r, y-r) relative to item origin (0,0) and never called setPos initially?
        # Actually super().__init__(x,y,w,h) sets the rect. Item pos is (0,0).
        # When moved, pos() changes.
        
        rect = self.rect()
        pos = self.pos()
        
        top_left_scene = rect.topLeft() + pos
        center_scene = top_left_scene + QPointF(self.roi_radius, self.roi_radius)
        
        return center_scene.x(), center_scene.y(), self.roi_radius

class ZoomableCanvas(QGraphicsView):
    roi_changed = pyqtSignal(int, float, float, float) # id, x, y, radius
    roi_selected = pyqtSignal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        
        self.drawing_mode = False
        self.current_drawing_roi = None
        self.drawing_start_pos = None
        self.fixed_radius = None
        
        self.zoom_level = 1.0
        self.image_data = None
        
        self.roi_items = {} # id -> ROIItem

    def set_image(self, image_data: np.ndarray, vmin=None, vmax=None):
        """
        Set the image to display. Expected 2D numpy array.
        """
        self.image_data = image_data
        if image_data is None:
            self.pixmap_item.setPixmap(QPixmap())
            return
            
        # Normalize for display (auto contrast if limits not provided)
        if vmin is None:
            vmin = np.percentile(image_data, 1)
        if vmax is None:
            vmax = np.percentile(image_data, 99)
            
        # Ensure range validity
        if vmax <= vmin:
            # Try to expand range slightly if flat image
            if vmax == 0:
                vmax = 1
            else:
                vmax = vmin + (abs(vmin) * 0.1) if vmin != 0 else 1.0

        norm = np.clip((image_data - vmin) / (vmax - vmin), 0, 1) * 255
            
        h, w = norm.shape
        img_bytes = norm.astype(np.uint8).tobytes()
        qimg = QImage(img_bytes, w, h, w, QImage.Format.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimg)
        self.pixmap_item.setPixmap(pixmap)
        self.scene.setSceneRect(0, 0, w, h)

    def add_roi_item(self, roi_id, x, y, radius, color="#FF0000"):
        if roi_id in self.roi_items:
            self.remove_roi_item(roi_id)
            
        item = ROIItem(x, y, radius, roi_id, color)
        self.scene.addItem(item)
        self.roi_items[roi_id] = item
        
        # Connect signals manually if needed, or rely on scene events
        # QGraphicsItem doesn't have signals by default for geometry change
        # We can handle interaction in mouseReleaseEvent of the item or view

    def remove_roi_item(self, roi_id):
        if roi_id in self.roi_items:
            self.scene.removeItem(self.roi_items[roi_id])
            del self.roi_items[roi_id]
            
    def clear_rois(self):
        for roi_id in list(self.roi_items.keys()):
            self.remove_roi_item(roi_id)

    def set_fixed_radius(self, radius):
        """Set fixed radius for drawing mode. None for free drawing."""
        self.fixed_radius = radius

    def wheelEvent(self, event: QWheelEvent):
        zoom_in = event.angleDelta().y() > 0
        factor = 1.1 if zoom_in else 0.9
        self.scale(factor, factor)
        self.zoom_level *= factor

    def mousePressEvent(self, event: QMouseEvent):
        if self.drawing_mode and event.button() == Qt.MouseButton.LeftButton:
            pos = self.mapToScene(event.pos())
            self.drawing_start_pos = pos
            
            if self.fixed_radius is not None:
                # Fixed radius mode - create circle immediately
                radius = self.fixed_radius
                self.current_drawing_roi = QGraphicsEllipseItem(
                    pos.x() - radius, pos.y() - radius, 2 * radius, 2 * radius
                )
            else:
                # Free drawing mode - start with zero size
                self.current_drawing_roi = QGraphicsEllipseItem(pos.x(), pos.y(), 0, 0)
            
            self.current_drawing_roi.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine))
            self.scene.addItem(self.current_drawing_roi)
            return
            
        # Middle click or Ctrl+Left to pan (handled by DragMode usually, but we custom impl?)
        # Let's use ScrollHandDrag for panning mode, but we need to toggle it.
        # Or standard QGraphicsView behavior:
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            fake_event = QMouseEvent(event.type(), QPointF(event.pos()), Qt.MouseButton.LeftButton, event.buttons(), event.modifiers())
            super().mousePressEvent(fake_event)
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self.drawing_mode and self.current_drawing_roi and self.drawing_start_pos:
            if self.fixed_radius is not None:
                # Fixed radius mode - update position only
                pos = self.mapToScene(event.pos())
                radius = self.fixed_radius
                self.current_drawing_roi.setRect(pos.x() - radius, pos.y() - radius, 2*radius, 2*radius)
            else:
                # Free drawing mode - update radius based on drag distance
                pos = self.mapToScene(event.pos())
                radius = np.sqrt((pos.x() - self.drawing_start_pos.x())**2 + (pos.y() - self.drawing_start_pos.y())**2)
                
                # Update rect: x-r, y-r, 2r, 2r
                sx = self.drawing_start_pos.x()
                sy = self.drawing_start_pos.y()
                self.current_drawing_roi.setRect(sx - radius, sy - radius, 2*radius, 2*radius)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if self.drawing_mode and self.current_drawing_roi and self.drawing_start_pos:
            # Finish drawing
            if self.fixed_radius is not None:
                # Fixed radius mode - use current mouse position as center
                pos = self.mapToScene(event.pos())
                center_x = pos.x()
                center_y = pos.y()
                radius = self.fixed_radius
            else:
                # Free drawing mode - calculate from drawn circle
                rect = self.current_drawing_roi.rect()
                radius = rect.width() / 2
                center_x = rect.x() + radius
                center_y = rect.y() + radius
            
            self.scene.removeItem(self.current_drawing_roi)
            self.current_drawing_roi = None
            self.drawing_start_pos = None
            
            # Emit signal to add ROI
            # Use ID -1 to indicate new ROI
            self.roi_changed.emit(-1, center_x, center_y, radius)
            return
            
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            fake_event = QMouseEvent(event.type(), QPointF(event.pos()), Qt.MouseButton.LeftButton, event.buttons(), event.modifiers())
            super().mouseReleaseEvent(fake_event)
            return
            
        # Check if an ROI item was moved/selected
        super().mouseReleaseEvent(event)
        
        # After interaction, check selected items
        selected_items = self.scene.selectedItems()
        if selected_items:
            item = selected_items[0]
            if isinstance(item, ROIItem):
                self.roi_selected.emit(item.roi_id)
                cx, cy, r = item.get_geometry()
                self.roi_changed.emit(item.roi_id, cx, cy, r)
