"""Tracker adapter around Ultralytics BoT-SORT mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from detector import PersonDetector


@dataclass
class TrackerConfig:
    tracker_path: Path


@dataclass
class TrackedDetection:
    bbox: tuple[int, int, int, int]
    conf: float
    class_id: int
    track_id: Optional[int]
    mask: Optional[np.ndarray] = None


class BoTSORTTracker:
    def __init__(self, detector: PersonDetector, cfg: TrackerConfig) -> None:
        self.detector = detector
        self.cfg = cfg
        if not self.cfg.tracker_path.exists():
            raise FileNotFoundError(f"Tracker config not found: {self.cfg.tracker_path}")

    def track_frame(self, frame) -> List[TrackedDetection]:
        model = self.detector.model
        person_class_id = self.detector.person_class_id
        if model is None or person_class_id is None:
            raise RuntimeError("Detector must be loaded before tracking.")

        results = model.track(
            source=frame,
            persist=True,
            conf=self.detector.cfg.conf_threshold,
            iou=self.detector.cfg.iou_threshold,
            imgsz=self.detector.cfg.image_size,
            max_det=self.detector.cfg.max_detections,
            tracker=str(self.cfg.tracker_path),
            device=self.detector.cfg.device,
            half=self.detector.cfg.use_half,
            verbose=False,
        )

        tracked: List[TrackedDetection] = []
        if not results:
            return tracked

        result = results[0]
        boxes = result.boxes
        if boxes is None or boxes.xyxy is None:
            return tracked

        track_ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes.xyxy)
        classes = boxes.cls.int().tolist() if boxes.cls is not None else []
        confs = boxes.conf.tolist() if boxes.conf is not None else []
        masks_data = result.masks.data if result.masks is not None and result.masks.data is not None else None

        for i, xyxy in enumerate(boxes.xyxy.tolist()):
            if i >= len(classes) or classes[i] != person_class_id:
                continue
            x1, y1, x2, y2 = xyxy
            track_id = int(track_ids[i]) if i < len(track_ids) and track_ids[i] is not None else None
            conf = float(confs[i]) if i < len(confs) else 0.0
            mask = masks_data[i].cpu().numpy() if masks_data is not None and i < len(masks_data) else None
            tracked.append(
                TrackedDetection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    conf=conf,
                    class_id=classes[i],
                    track_id=track_id,
                    mask=mask,
                )
            )
        return tracked

