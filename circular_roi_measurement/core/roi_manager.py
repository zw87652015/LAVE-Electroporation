import json
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict

@dataclass
class ROI:
    id: int
    center_x: float
    center_y: float
    radius: float
    color: str = "#FF0000"  # Hex color

class ROIManager:
    def __init__(self):
        self.rois: List[ROI] = []
        self.next_id: int = 1
        self.colors = [
            "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#00FFFF", "#FF00FF",
            "#FFA500", "#800080", "#008000", "#000080", "#800000", "#008080"
        ]

    def add_roi(self, center_x: float, center_y: float, radius: float) -> ROI:
        color = self.colors[(self.next_id - 1) % len(self.colors)]
        roi = ROI(self.next_id, center_x, center_y, radius, color)
        self.rois.append(roi)
        self.next_id += 1
        return roi

    def remove_roi(self, roi_id: int):
        self.rois = [r for r in self.rois if r.id != roi_id]

    def update_roi(self, roi_id: int, center_x: float = None, center_y: float = None, radius: float = None):
        for roi in self.rois:
            if roi.id == roi_id:
                if center_x is not None:
                    roi.center_x = center_x
                if center_y is not None:
                    roi.center_y = center_y
                if radius is not None:
                    roi.radius = radius
                return roi
        return None

    def get_roi(self, roi_id: int) -> Optional[ROI]:
        for roi in self.rois:
            if roi.id == roi_id:
                return roi
        return None

    def get_all_rois(self) -> List[ROI]:
        return self.rois

    def clear(self):
        self.rois = []
        self.next_id = 1

    def save_to_file(self, filepath: str):
        data = [asdict(r) for r in self.rois]
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)

    def load_from_file(self, filepath: str):
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.rois = []
        max_id = 0
        for item in data:
            roi = ROI(**item)
            self.rois.append(roi)
            if roi.id > max_id:
                max_id = roi.id
        self.next_id = max_id + 1
