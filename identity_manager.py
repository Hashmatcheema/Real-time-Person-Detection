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
    reid_search_radius: int
    reid_min_lost_frames_for_recovery: int
    reid_weight_embedding: float
    reid_weight_spatial: float
    reid_weight_size: float
    reid_composite_threshold: float
    reid_confirmation_frames: int
    embedding_ema_alpha: float
    track_hijack_sim_threshold: float
    track_hijack_confirm_frames: int


def _bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _bbox_area(bbox: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bbox
    return float(max(0, (x2 - x1) * (y2 - y1)))


def _center_distance(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ca = _bbox_center(a)
    cb = _bbox_center(b)
    dx = ca[0] - cb[0]
    dy = ca[1] - cb[1]
    return float(np.hypot(dx, dy))


@dataclass
class AuthorizationState:
    authorized_track_id: Optional[int] = None
    # EMA embedding (L2-normalized after each update).
    authorized_embedding: Optional[np.ndarray] = None
    missing_frames: int = 0
    visual_grace_frames: int = 0
    last_bbox: Optional[Tuple[int, int, int, int]] = None
    last_velocity: Tuple[int, int] = (0, 0)
    state: IdentityState = IdentityState.LOST_TEMPORARILY
    confidence: float = 0.0
    metadata_events: List[dict] = field(default_factory=list)
    last_emitted_event_key: Optional[Tuple] = None
    # Multi-frame ReID confirmation (same track must win N frames in a row).
    reid_pending_track_id: Optional[int] = None
    reid_pending_streak: int = 0


class IdentityManager:
    def __init__(self, cfg: IdentityConfig, reid_engine: ReIDEngine) -> None:
        self.cfg = cfg
        self.reid_engine = reid_engine
        self.state = AuthorizationState()
        self.kalman: Optional[cv2.KalmanFilter] = None
        self._prev_identity_state: Optional[IdentityState] = None
        self._pending_transition_to: Optional[IdentityState] = None
        self._pending_transition_frames: int = 0
        self._state_debounce_frames: int = 3
        self.last_pipeline_debug: dict = {}
        self._last_reid_candidate_rows: List[dict] = []
        # Track hijack detection: consecutive frames with low appearance similarity
        self._hijack_suspect_frames: int = 0

    @staticmethod
    def _event_key(ev: dict) -> Tuple:
        """Stable key for deduplicating repeated metadata emissions."""
        t = ev.get("type")
        if t == "auth_set":
            return ("auth_set", ev.get("track"))
        if t == "auth_reset":
            return ("auth_reset", ev.get("reason"))
        if t == "reid_recover":
            return ("reid_recover", ev.get("from"), ev.get("to"))
        if t == "state_change":
            return ("state_change", ev.get("from"), ev.get("to"), ev.get("frame"))
        return (t, tuple(sorted(ev.items())))

    def _push_event(self, event: dict, *, dedupe: bool = True) -> None:
        key = self._event_key(event)
        if dedupe and self.state.last_emitted_event_key == key:
            return
        if dedupe:
            self.state.last_emitted_event_key = key
        self.state.metadata_events.append(event)
        if len(self.state.metadata_events) > self.cfg.metadata_log_capacity:
            self.state.metadata_events.pop(0)

    def reset_authorization(self, reason: str) -> None:
        if self.state.authorized_track_id is not None:
            self._push_event(
                {
                    "type": "auth_reset",
                    "reason": reason,
                    "track": self.state.authorized_track_id,
                    "was": self.state.state.value,
                    "missing": self.state.missing_frames,
                }
            )
        self.state = AuthorizationState()
        self.kalman = None
        self._prev_identity_state = None
        self._pending_transition_to = None
        self._pending_transition_frames = 0
        self._last_reid_candidate_rows = []
        self.last_pipeline_debug = {}
        self._hijack_suspect_frames = 0

    def _reference_embedding(self) -> Optional[np.ndarray]:
        return self.state.authorized_embedding

    def _normalize_vec(self, v: np.ndarray) -> np.ndarray:
        denom = np.linalg.norm(v) + 1e-8
        return (v / denom).astype(np.float32)

    def set_authorized_subject(self, frame, det: TrackedDetection) -> None:
        # Idempotent: same track already bound — avoids duplicate auth_set / Kalman re-init.
        if self.state.authorized_track_id == det.track_id and self.state.authorized_embedding is not None:
            return

        emb = self.reid_engine.embedding_from_bbox(frame, det.bbox)
        self.state.authorized_track_id = det.track_id
        self.state.authorized_embedding = self._normalize_vec(emb) if emb is not None else None
        self.state.last_bbox = det.bbox
        self.state.last_velocity = (0, 0)
        self.state.missing_frames = 0
        self.state.visual_grace_frames = 0
        self.state.reid_pending_track_id = None
        self.state.reid_pending_streak = 0
        self.state.state = IdentityState.VISIBLE
        self.state.confidence = 1.0
        self._push_event(
            {
                "type": "auth_set",
                "track": det.track_id,
                "conf": round(float(det.conf), 3),
                "emb_ok": self.state.authorized_embedding is not None,
            }
        )
        self._prev_identity_state = IdentityState.VISIBLE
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

    def _check_track_hijack(self, emb_normed: np.ndarray) -> bool:
        """Return True if the detection at our track ID looks like a different person (StrongSORT-style)."""
        ref = self._reference_embedding()
        if ref is None:
            return False
        sim = self.reid_engine.cosine_similarity(ref, emb_normed)
        if sim < self.cfg.track_hijack_sim_threshold:
            self._hijack_suspect_frames += 1
            if self._hijack_suspect_frames >= self.cfg.track_hijack_confirm_frames:
                return True
            return False
        self._hijack_suspect_frames = 0
        return False

    def _update_ema_embedding(self, emb_normed: np.ndarray) -> None:
        """EMA update while authorized person is verified visible."""
        alpha = float(self.cfg.embedding_ema_alpha)
        if self.state.authorized_embedding is None:
            self.state.authorized_embedding = emb_normed
            return
        self.state.authorized_embedding = self._normalize_vec(
            (1.0 - alpha) * self.state.authorized_embedding + alpha * emb_normed
        )

    def _composite_scores(
        self,
        ref_emb: np.ndarray,
        ref_bbox: Tuple[int, int, int, int],
        det: TrackedDetection,
        predicted: Optional[Tuple[int, int, int, int]],
        emb: Optional[np.ndarray],
    ) -> Tuple[float, float, float, float]:
        emb_sim = self.reid_engine.cosine_similarity(ref_emb, emb) if emb is not None else -1.0
        r = float(self.cfg.reid_search_radius)
        if predicted is not None and r > 0:
            d = _center_distance(det.bbox, predicted)
            spatial_score = max(0.0, 1.0 - d / r)
        else:
            spatial_score = 0.0

        a_ref = _bbox_area(ref_bbox)
        a_det = _bbox_area(det.bbox)
        size_score = min(a_ref, a_det) / max(a_ref, a_det, 1.0)

        w_e = self.cfg.reid_weight_embedding
        w_s = self.cfg.reid_weight_spatial
        w_z = self.cfg.reid_weight_size
        composite = w_e * max(0.0, emb_sim) + w_s * spatial_score + w_z * size_score
        return composite, emb_sim, spatial_score, size_score

    def _eval_reid_candidates(
        self, frame, detections: List[TrackedDetection], predicted: Optional[Tuple[int, int, int, int]]
    ) -> Tuple[
        Optional[Tuple[TrackedDetection, float, float, float, float]],
        List[dict],
    ]:
        """
        Score all tracked detections for ReID recovery; return (winner_tuple | None, debug rows).
        Winner requires emb gate + composite gate (same as previous _pick_best_reid_candidate).
        """
        ref = self._reference_embedding()
        rows: List[dict] = []
        if ref is None or self.state.last_bbox is None:
            return None, rows

        ref_bbox = self.state.last_bbox
        best: Optional[Tuple[TrackedDetection, float, float, float, float]] = None
        best_comp = -1.0

        for det in detections:
            if det.track_id is None:
                continue
            dist: Optional[float] = None
            if predicted is not None:
                d = _center_distance(det.bbox, predicted)
                dist = float(d)
                if d > self.cfg.reid_search_radius:
                    rows.append(
                        {
                            "track_id": int(det.track_id),
                            "skip": "out_of_radius",
                            "dist_to_pred": round(dist, 1),
                            "conf": round(float(det.conf), 3),
                        }
                    )
                    continue

            emb = self.reid_engine.embedding_from_bbox(frame, det.bbox)
            emb_sim = self.reid_engine.cosine_similarity(ref, emb) if emb is not None else -1.0
            comp, emb_s, sp_s, sz_s = self._composite_scores(ref, ref_bbox, det, predicted, emb)
            row = {
                "track_id": int(det.track_id),
                "conf": round(float(det.conf), 3),
                "emb_sim": round(float(emb_s), 4),
                "composite": round(float(comp), 4),
                "spatial": round(float(sp_s), 4),
                "size": round(float(sz_s), 4),
                "dist_to_pred": round(dist, 1) if dist is not None else None,
                "passes_emb_gate": bool(emb_sim >= self.cfg.reid_similarity_threshold),
                "passes_composite_gate": bool(comp >= self.cfg.reid_composite_threshold),
            }
            rows.append(row)

            if emb_sim < self.cfg.reid_similarity_threshold:
                continue

            if comp > best_comp:
                best_comp = comp
                best = (det, comp, emb_s, sp_s, sz_s)

        if best is None:
            return None, rows
        det, comp, emb_s, sp_s, sz_s = best
        if comp < self.cfg.reid_composite_threshold:
            return None, rows
        return (det, comp, emb_s, sp_s, sz_s), rows

    def _update_reid_confirmation(
        self,
        winner: Optional[Tuple[TrackedDetection, float, float, float, float]],
    ) -> Optional[TrackedDetection]:
        """Require the same winning track_id for N consecutive frames."""
        if winner is None:
            self.state.reid_pending_track_id = None
            self.state.reid_pending_streak = 0
            return None

        det, comp, emb_s, sp_s, sz_s = winner
        tid = det.track_id
        if tid is None:
            self.state.reid_pending_track_id = None
            self.state.reid_pending_streak = 0
            return None

        if tid == self.state.reid_pending_track_id:
            self.state.reid_pending_streak += 1
        else:
            self.state.reid_pending_track_id = tid
            self.state.reid_pending_streak = 1

        need = max(1, int(self.cfg.reid_confirmation_frames))
        if self.state.reid_pending_streak < need:
            return None

        self.state.confidence = float(comp)
        self._last_reid_debug = {
            "composite": comp,
            "emb_sim": emb_s,
            "spatial": sp_s,
            "size": sz_s,
        }
        return det

    def _emit_state_transition_if_changed(self, frame_index: Optional[int]) -> None:
        st = self.state.state
        if st == self._prev_identity_state:
            self._pending_transition_to = None
            self._pending_transition_frames = 0
            return

        if st == self._pending_transition_to:
            self._pending_transition_frames += 1
        else:
            self._pending_transition_to = st
            self._pending_transition_frames = 1

        if self._pending_transition_frames < self._state_debounce_frames:
            return

        self._push_event(
            {
                "type": "state_change",
                "from": self._prev_identity_state.value if self._prev_identity_state else None,
                "to": st.value,
                "frame": frame_index,
                "track": self.state.authorized_track_id,
                "missing": self.state.missing_frames,
            },
            dedupe=False,
        )
        self._prev_identity_state = st
        self._pending_transition_to = None
        self._pending_transition_frames = 0

    def _build_pipeline_debug(
        self,
        frame_index: Optional[int],
        detections: List[TrackedDetection],
        predicted_bbox: Optional[Tuple[int, int, int, int]],
        protected_out: Optional[Tuple[int, int, int, int]],
    ) -> None:
        n_with_id = sum(1 for d in detections if d.track_id is not None)
        n_total = len(detections)
        track_ids = sorted({int(d.track_id) for d in detections if d.track_id is not None})
        self.last_pipeline_debug = {
            "frame": frame_index,
            "identity_phase": self.state.state.value,
            "authorized_track_id": self.state.authorized_track_id,
            "missing_frames": self.state.missing_frames,
            "visual_grace_frames": self.state.visual_grace_frames,
            "reid_pending_track_id": self.state.reid_pending_track_id,
            "reid_pending_streak": self.state.reid_pending_streak,
            "reid_confirmation_need": max(1, int(self.cfg.reid_confirmation_frames)),
            "predicted_bbox": list(predicted_bbox) if predicted_bbox else None,
            "protected_bbox_out": list(protected_out) if protected_out else None,
            "detections_with_track_id": n_with_id,
            "active_track_ids": track_ids[:48],
            "reid_candidate_rows": list(self._last_reid_candidate_rows),
        }

    def _handle_track_lost(
        self,
        frame,
        detections: List[TrackedDetection],
        frame_index: Optional[int],
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
        """Handle the case when authorized track is not found in current detections. Returns (result, predicted)."""
        self.state.missing_frames += 1
        if self.state.missing_frames > self.cfg.authorized_lost_frame_timeout:
            self.reset_authorization("lost_timeout")
            return None, None

        if self.state.missing_frames <= self.cfg.max_occlusion_frames:
            self.state.state = IdentityState.PARTIALLY_OCCLUDED
        else:
            self.state.state = IdentityState.REIDENTIFYING

        predicted = self.predicted_bbox()

        if self.state.missing_frames >= self.cfg.reid_min_lost_frames_for_recovery:
            winner, rows = self._eval_reid_candidates(frame, detections, predicted)
            self._last_reid_candidate_rows = rows
            matched = self._update_reid_confirmation(winner)
            if matched is not None:
                old_track = self.state.authorized_track_id
                self.state.authorized_track_id = matched.track_id
                self.state.missing_frames = 0
                self.state.visual_grace_frames = 0
                self.state.reid_pending_track_id = None
                self.state.reid_pending_streak = 0
                self.state.state = IdentityState.VISIBLE
                self._hijack_suspect_frames = 0
                self._update_velocity(matched.bbox)
                emb = self.reid_engine.embedding_from_bbox(frame, matched.bbox)
                if emb is not None:
                    self._update_ema_embedding(self._normalize_vec(emb))
                dbg = getattr(self, "_last_reid_debug", {})
                self._push_event(
                    {
                        "type": "reid_recover",
                        "from": old_track,
                        "to": matched.track_id,
                        "composite": round(float(dbg.get("composite", 0)), 3),
                        "emb": round(float(dbg.get("emb_sim", 0)), 3),
                        "spatial": round(float(dbg.get("spatial", 0)), 3),
                    }
                )
                return matched.bbox, predicted

        if self.state.authorized_track_id is not None:
            if (
                self.state.last_bbox is not None
                and self.state.visual_grace_frames < self.cfg.authorized_visual_grace_frame_timeout
            ):
                self.state.visual_grace_frames += 1
                predicted2 = self.predicted_bbox()
                result = predicted2 if predicted2 is not None else self.state.last_bbox
                return result, predicted2 or predicted
            else:
                self.state.state = IdentityState.LOST_TEMPORARILY
        return None, predicted

    def update(
        self,
        frame,
        detections: List[TrackedDetection],
        detections_by_track_id: Dict[int, TrackedDetection],
        *,
        frame_index: Optional[int] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        self._last_reid_candidate_rows = []
        predicted_for_debug: Optional[Tuple[int, int, int, int]] = None
        result: Optional[Tuple[int, int, int, int]] = None

        if self.state.authorized_track_id is None:
            self.state.state = IdentityState.LOST_TEMPORARILY
        else:
            current = detections_by_track_id.get(self.state.authorized_track_id)

            # -- Appearance verification (StrongSORT-style hijack detection) --
            # If the tracker says our track is present but appearance doesn't match,
            # someone crossed in front and stole the track ID.
            if current is not None:
                emb_raw = self.reid_engine.embedding_from_bbox(frame, current.bbox)
                if emb_raw is not None:
                    emb_normed = self._normalize_vec(emb_raw)
                    if self._check_track_hijack(emb_normed):
                        sim = self.reid_engine.cosine_similarity(
                            self._reference_embedding(), emb_normed
                        )
                        self._push_event(
                            {
                                "type": "track_hijack",
                                "track": current.track_id,
                                "sim": round(float(sim), 4),
                                "thr": self.cfg.track_hijack_sim_threshold,
                                "frame": frame_index,
                            },
                            dedupe=False,
                        )
                        current = None  # treat as lost — fall into ReID path below
                    else:
                        self._update_ema_embedding(emb_normed)

            if current is not None:
                self.state.missing_frames = 0
                self.state.visual_grace_frames = 0
                self.state.reid_pending_track_id = None
                self.state.reid_pending_streak = 0
                self.state.state = IdentityState.VISIBLE
                self._hijack_suspect_frames = 0
                self._update_velocity(current.bbox)
                result = current.bbox
            else:
                result, predicted_for_debug = self._handle_track_lost(
                    frame, detections, frame_index
                )

        self._emit_state_transition_if_changed(frame_index)
        self._build_pipeline_debug(frame_index, detections, predicted_for_debug, result)
        return result
