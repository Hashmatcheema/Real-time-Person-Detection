"""Authorized subject state machine with tracking/ReID reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from reid import ReIDEngine
from tracker import TrackedDetection


class IdentityState(Enum):
    VISIBLE = "VISIBLE"
    PARTIALLY_OCCLUDED = "PARTIALLY_OCCLUDED"
    LOST_TEMPORARILY = "LOST_TEMPORARILY"
    REIDENTIFYING = "REIDENTIFYING"


@dataclass
class IdentityConfig:
    authorized_lost_frame_timeout: int
    authorized_visual_grace_frame_timeout: int
    reid_similarity_threshold: float
    max_occlusion_frames: int
    metadata_log_capacity: int
    use_kalman_motion_model: bool
    embedding_buffer_size: int
    reid_search_radius: int
    reid_min_lost_frames_for_recovery: int


def _bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _center_distance(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ca = _bbox_center(a)
    cb = _bbox_center(b)
    dx = ca[0] - cb[0]
    dy = ca[1] - cb[1]
    return float(np.hypot(dx, dy))


@dataclass
class AuthorizationState:
    authorized_track_id: Optional[int] = None
    authorized_embedding: Optional[np.ndarray] = None
    embedding_buffer: List[np.ndarray] = field(default_factory=list)
    missing_frames: int = 0
    visual_grace_frames: int = 0
    last_bbox: Optional[Tuple[int, int, int, int]] = None
    last_velocity: Tuple[int, int] = (0, 0)
    state: IdentityState = IdentityState.LOST_TEMPORARILY
    confidence: float = 0.0
    metadata_events: List[dict] = field(default_factory=list)
    last_emitted_event_key: Optional[Tuple] = None


class IdentityManager:
    def __init__(self, cfg: IdentityConfig, reid_engine: ReIDEngine) -> None:
        self.cfg = cfg
        self.reid_engine = reid_engine
        self.state = AuthorizationState()
        self.kalman: Optional[cv2.KalmanFilter] = None

    @staticmethod
    def _event_key(ev: dict) -> Tuple:
        """Stable key for deduplicating repeated metadata emissions."""
        t = ev.get("type")
        if t == "auth_set":
            return ("auth_set", ev.get("track_id"))
        if t == "auth_reset":
            return ("auth_reset", ev.get("reason"))
        if t == "reid_recover":
            return ("reid_recover", ev.get("from_track"), ev.get("to_track"), round(float(ev.get("score", 0)), 4))
        return (t, tuple(sorted(ev.items())))

    def _push_event(self, event: dict) -> None:
        key = self._event_key(event)
        if self.state.last_emitted_event_key == key:
            return
        self.state.last_emitted_event_key = key
        self.state.metadata_events.append(event)
        if len(self.state.metadata_events) > self.cfg.metadata_log_capacity:
            self.state.metadata_events.pop(0)

    def reset_authorization(self, reason: str) -> None:
        if self.state.authorized_track_id is not None:
            self._push_event({"type": "auth_reset", "reason": reason})
        self.state = AuthorizationState()
        self.kalman = None

    def _mean_embedding(self) -> Optional[np.ndarray]:
        buf = self.state.embedding_buffer
        if not buf:
            return self.state.authorized_embedding
        stacked = np.stack([b for b in buf if b is not None], axis=0)
        if stacked.size == 0:
            return self.state.authorized_embedding
        mean = np.mean(stacked, axis=0).astype(np.float32)
        denom = np.linalg.norm(mean) + 1e-8
        return mean / denom

    def set_authorized_subject(self, frame, det: TrackedDetection) -> None:
        # Idempotent: same track already bound — avoids duplicate auth_set / Kalman re-init.
        if self.state.authorized_track_id == det.track_id and self.state.authorized_embedding is not None:
            return

        emb = self.reid_engine.embedding_from_bbox(frame, det.bbox)
        self.state.authorized_track_id = det.track_id
        self.state.authorized_embedding = emb
        self.state.embedding_buffer = []
        if emb is not None:
            self.state.embedding_buffer = [emb.copy()]
        self.state.last_bbox = det.bbox
        self.state.last_velocity = (0, 0)
        self.state.missing_frames = 0
        self.state.visual_grace_frames = 0
        self.state.state = IdentityState.VISIBLE
        self.state.confidence = 1.0
        self._push_event({"type": "auth_set", "track_id": det.track_id})
        self._init_kalman(det.bbox)

    def _init_kalman(self, bbox: Tuple[int, int, int, int]) -> None:
        if not self.cfg.use_kalman_motion_model:
            return
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        kf.statePre = np.array([[cx], [cy], [0], [0]], np.float32)
        kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.kalman = kf

    def predicted_bbox(self) -> Optional[Tuple[int, int, int, int]]:
        if self.state.last_bbox is None:
            return None
        if self.cfg.use_kalman_motion_model and self.kalman is not None:
            pred = self.kalman.predict()
            cx, cy = float(pred[0]), float(pred[1])
            x1, y1, x2, y2 = self.state.last_bbox
            w, h = x2 - x1, y2 - y1
            return int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
        x1, y1, x2, y2 = self.state.last_bbox
        vx, vy = self.state.last_velocity
        return x1 + vx, y1 + vy, x2 + vx, y2 + vy

    def _update_velocity(self, new_bbox: Tuple[int, int, int, int]) -> None:
        if self.state.last_bbox is None:
            self.state.last_bbox = new_bbox
            self.state.last_velocity = (0, 0)
            return
        ox1, oy1, ox2, oy2 = self.state.last_bbox
        nx1, ny1, nx2, ny2 = new_bbox
        ocx, ocy = (ox1 + ox2) // 2, (oy1 + oy2) // 2
        ncx, ncy = (nx1 + nx2) // 2, (ny1 + ny2) // 2
        self.state.last_velocity = (ncx - ocx, ncy - ocy)
        self.state.last_bbox = new_bbox
        if self.cfg.use_kalman_motion_model and self.kalman is not None:
            measurement = np.array([[np.float32(ncx)], [np.float32(ncy)]], np.float32)
            self.kalman.correct(measurement)

    def _append_visible_embedding(self, frame, det: TrackedDetection) -> None:
        emb = self.reid_engine.embedding_from_bbox(frame, det.bbox)
        if emb is None:
            return
        self.state.embedding_buffer.append(emb.copy())
        max_n = max(1, self.cfg.embedding_buffer_size)
        while len(self.state.embedding_buffer) > max_n:
            self.state.embedding_buffer.pop(0)
        mean = self._mean_embedding()
        if mean is not None:
            self.state.authorized_embedding = mean

    def _match_with_reid(
        self, frame, detections: List[TrackedDetection], predicted: Optional[Tuple[int, int, int, int]]
    ) -> Optional[TrackedDetection]:
        ref = self._mean_embedding()
        if ref is None:
            return None

        best_det = None
        best_score = -1.0
        for det in detections:
            if det.track_id is None:
                continue
            if predicted is not None:
                d = _center_distance(det.bbox, predicted)
                if d > self.cfg.reid_search_radius:
                    continue
            emb = self.reid_engine.embedding_from_bbox(frame, det.bbox)
            score = self.reid_engine.cosine_similarity(ref, emb) if emb is not None else -1.0
            if score > best_score:
                best_score = score
                best_det = det

        if best_det is not None and best_score >= self.cfg.reid_similarity_threshold:
            self.state.confidence = best_score
            return best_det
        return None

    def update(self, frame, detections: List[TrackedDetection], detections_by_track_id: Dict[int, TrackedDetection]) -> Optional[Tuple[int, int, int, int]]:
        if self.state.authorized_track_id is None:
            self.state.state = IdentityState.LOST_TEMPORARILY
            return None

        current = detections_by_track_id.get(self.state.authorized_track_id)
        if current is not None:
            self.state.missing_frames = 0
            self.state.visual_grace_frames = 0
            self.state.state = IdentityState.VISIBLE
            self._update_velocity(current.bbox)
            self._append_visible_embedding(frame, current)
            return current.bbox

        self.state.missing_frames += 1
        if self.state.missing_frames > self.cfg.authorized_lost_frame_timeout:
            self.reset_authorization("lost_timeout")
            return None

        if self.state.missing_frames <= self.cfg.max_occlusion_frames:
            self.state.state = IdentityState.PARTIALLY_OCCLUDED
        else:
            self.state.state = IdentityState.REIDENTIFYING

        # Priority lock: do not ReID-reassign until track has been missing long enough.
        predicted = self.predicted_bbox()
        if self.state.missing_frames >= self.cfg.reid_min_lost_frames_for_recovery:
            matched = self._match_with_reid(frame, detections, predicted)
            if matched is not None:
                old_track = self.state.authorized_track_id
                self.state.authorized_track_id = matched.track_id
                self.state.missing_frames = 0
                self.state.visual_grace_frames = 0
                self.state.state = IdentityState.VISIBLE
                self._update_velocity(matched.bbox)
                self._append_visible_embedding(frame, matched)
                self._push_event(
                    {"type": "reid_recover", "from_track": old_track, "to_track": matched.track_id, "score": self.state.confidence}
                )
                return matched.bbox

        if self.state.last_bbox is not None and self.state.visual_grace_frames < self.cfg.authorized_visual_grace_frame_timeout:
            self.state.visual_grace_frames += 1
            predicted = self.predicted_bbox()
            return predicted if predicted is not None else self.state.last_bbox

        self.state.state = IdentityState.LOST_TEMPORARILY
        return None
