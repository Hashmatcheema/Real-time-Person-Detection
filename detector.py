"""YOLO detector wrapper for person-only inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ultralytics import YOLO


@dataclass
class DetectorConfig:
    model_path: Path
    conf_threshold: float
    iou_threshold: float
    image_size: int
    max_detections: int
    device: str
    use_half: bool


def resolve_person_class_id(names: Dict[int, str] | List[str]) -> Optional[int]:
    if isinstance(names, list):
        for idx, label in enumerate(names):
            if str(label).strip().lower() == "person":
                return idx
        return None
    for key, label in names.items():
        if str(label).strip().lower() == "person":
            return int(key)
    return None


class PersonDetector:
    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.model: Optional[YOLO] = None
        self.person_class_id: Optional[int] = None

    def load(self) -> None:
        if not self.cfg.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.cfg.model_path}")
        self.model = YOLO(str(self.cfg.model_path))
        self.person_class_id = resolve_person_class_id(self.model.names)
        if self.person_class_id is None:
            raise RuntimeError(f"Could not find person class in model.names={self.model.names}")

