"""Tracking: Ultralytics BoT-SORT or Deep OC-SORT (post-YOLO + OSNet fusion)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from detector import PersonDetector
from reid import ReIDEngine
from trackers.deep_ocsort import DeepOCSort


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


def _iou_xyxy_pair(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-8
    return float(inter / union)


@dataclass
class OCSortTrackerConfig:
    det_thresh: float
    max_age: int
    min_hits: int
    iou_threshold: float
    inertia: float
    appearance_weight: float
    emb_alpha: float


class OCSORTTracker:
    """
    YOLO `predict` (no internal tracker) + DeepOCSort with OSNet embeddings on person boxes.
    Stabilizes IDs under occlusion vs. BoT-SORT alone; identity_manager uses stricter recovery.
    """

    def __init__(self, detector: PersonDetector, reid_engine: ReIDEngine, cfg: OCSortTrackerConfig) -> None:
        self.detector = detector
        self.reid_engine = reid_engine
        self.cfg = cfg
        self._ocsort = DeepOCSort(
            det_thresh=cfg.det_thresh,
            max_age=cfg.max_age,
            min_hits=cfg.min_hits,
            iou_threshold=cfg.iou_threshold,
            inertia=cfg.inertia,
            appearance_weight=cfg.appearance_weight,
            emb_alpha=cfg.emb_alpha,
        )

    def track_frame(self, frame) -> List[TrackedDetection]:
        model = self.detector.model
        person_class_id = self.detector.person_class_id
        if model is None or person_class_id is None:
            raise RuntimeError("Detector must be loaded before tracking.")

        results = model.predict(
            source=frame,
            conf=self.detector.cfg.conf_threshold,
            iou=self.detector.cfg.iou_threshold,
            imgsz=self.detector.cfg.image_size,
            max_det=self.detector.cfg.max_detections,
            device=self.detector.cfg.device,
            half=self.detector.cfg.use_half,
            verbose=False,
        )
        tracked: List[TrackedDetection] = []
        if not results:
            h, w = frame.shape[0], frame.shape[1]
            self._ocsort.update(np.empty((0, 5)), (h, w), (h, w), None)
            return tracked

        result = results[0]
        boxes = result.boxes
        if boxes is None or boxes.xyxy is None or len(boxes.xyxy) == 0:
            h, w = frame.shape[0], frame.shape[1]
            self._ocsort.update(np.empty((0, 5)), (h, w), (h, w), None)
            return tracked

        xyxy_t = boxes.xyxy.cpu().numpy()
        conf_t = boxes.conf.cpu().numpy()
        cls_t = boxes.cls.cpu().numpy().astype(int)
        masks_data = result.masks.data if result.masks is not None and result.masks.data is not None else None

        rows: List[List[float]] = []
        src_boxes: List[Tuple[float, float, float, float]] = []
        src_confs: List[float] = []
        src_masks: List[Optional[np.ndarray]] = []
        use_osnet = self.reid_engine.cfg.enabled and self.reid_engine.available

        for i in range(xyxy_t.shape[0]):
            if cls_t[i] != person_class_id:
                continue
            x1, y1, x2, y2 = xyxy_t[i].tolist()
            c = float(conf_t[i])
            rows.append([x1, y1, x2, y2, c])
            src_boxes.append((x1, y1, x2, y2))
            src_confs.append(c)
            if masks_data is not None and i < len(masks_data):
                src_masks.append(masks_data[i].cpu().numpy())
            else:
                src_masks.append(None)

        if not rows:
            h, w = frame.shape[0], frame.shape[1]
            self._ocsort.update(np.empty((0, 5)), (h, w), (h, w), None)
            return tracked

        dets = np.asarray(rows, dtype=np.float64)
        embs: Optional[List[Optional[np.ndarray]]] = None
        if use_osnet and self.cfg.appearance_weight > 0:
            embs = []
            for j, bb in enumerate(src_boxes):
                ib = (int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]))
                emb = self.reid_engine.embedding_from_bbox(frame, ib)
                embs.append(emb.astype(np.float32) if emb is not None else None)

        h, w = frame.shape[0], frame.shape[1]
        out = self._ocsort.update(dets, (h, w), (h, w), embs)
        if out.shape[0] == 0:
            return tracked

        for row in out:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            tid = int(row[4])
            out_box = (x1, y1, x2, y2)
            best_conf = 0.0
            best_mask: Optional[np.ndarray] = None
            best_iou = 0.0
            for j, sb in enumerate(src_boxes):
                iou = _iou_xyxy_pair(out_box, sb)
                if iou > best_iou:
                    best_iou = iou
                    best_conf = src_confs[j]
                    best_mask = src_masks[j]
            if best_iou < 0.05:
                best_conf = float(self.detector.cfg.conf_threshold)

            tracked.append(
                TrackedDetection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    conf=best_conf,
                    class_id=person_class_id,
                    track_id=tid,
                    mask=best_mask,
                )
            )
        return tracked

