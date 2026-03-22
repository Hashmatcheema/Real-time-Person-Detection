"""
Deep OC-SORT: OC-SORT (observation-centric association) + TorchReID cosine fusion.

Based on OC-SORT (https://github.com/noahcao/OC_SORT), MIT-style usage.
Association cost blends IoU, velocity-direction consistency (inertia), and appearance.

This replaces Ultralytics BoT-SORT for post-detection tracking; YOLO runs with model.predict().
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Geometry / Kalman (bbox as x1,y1,x2,y2 -> center-area form [x,y,s,r])
# ---------------------------------------------------------------------------


def convert_bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0
    y = bbox[1] + h / 2.0
    s = w * h
    r = w / float(h + 1e-6)
    return np.array([[x], [y], [s], [r]], dtype=np.float64)


def convert_x_to_bbox(x: np.ndarray, score: Optional[float] = None) -> np.ndarray:
    w = np.sqrt(max(x[2, 0] * x[3, 0], 0.0))
    h = x[2, 0] / (w + 1e-6)
    if score is None:
        return np.array([x[0, 0] - w / 2.0, x[1, 0] - h / 2.0, x[0, 0] + w / 2.0, x[1, 0] + h / 2.0])
    return np.array(
        [x[0, 0] - w / 2.0, x[1, 0] - h / 2.0, x[0, 0] + w / 2.0, x[1, 0] + h / 2.0, score]
    )


def speed_direction(bbox1: np.ndarray, bbox2: np.ndarray) -> np.ndarray:
    cx1, cy1 = (bbox1[0] + bbox1[2]) / 2.0, (bbox1[1] + bbox1[3]) / 2.0
    cx2, cy2 = (bbox2[0] + bbox2[2]) / 2.0, (bbox2[1] + bbox2[3]) / 2.0
    speed = np.array([cy2 - cy1, cx2 - cx1], dtype=np.float64)
    norm = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6
    return speed / norm


def k_previous_obs(observations: dict, cur_age: int, k: int) -> np.ndarray:
    if len(observations) == 0:
        return np.array([-1, -1, -1, -1, -1], dtype=np.float64)
    for i in range(k):
        dt = k - i
        if cur_age - dt in observations:
            return observations[cur_age - dt]
    max_age = max(observations.keys())
    return observations[max_age]


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h
    o = wh / (
        (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
        + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
        - wh
        + 1e-6
    )
    return o


def speed_direction_batch(dets: np.ndarray, tracks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    tracks = tracks[..., np.newaxis]
    cx1 = (dets[:, 0] + dets[:, 2]) / 2.0
    cy1 = (dets[:, 1] + dets[:, 3]) / 2.0
    cx2 = (tracks[:, 0] + tracks[:, 2]) / 2.0
    cy2 = (tracks[:, 1] + tracks[:, 3]) / 2.0
    dx = cx1 - cx2
    dy = cy1 - cy2
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    return dy / norm, dx / norm


def _filter_matches(
    matched_indices: np.ndarray,
    iou_matrix: np.ndarray,
    iou_threshold: float,
    num_dets: int,
    num_trks: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if matched_indices.shape[0] > 0:
        unmatched_dets = np.setdiff1d(np.arange(num_dets), matched_indices[:, 0])
        unmatched_trks = np.setdiff1d(np.arange(num_trks), matched_indices[:, 1])
        iou_vals = iou_matrix[matched_indices[:, 0], matched_indices[:, 1]]
        low_iou_mask = iou_vals < iou_threshold
        unmatched_dets = np.concatenate([unmatched_dets, matched_indices[low_iou_mask, 0]])
        unmatched_trks = np.concatenate([unmatched_trks, matched_indices[low_iou_mask, 1]])
        matches = matched_indices[~low_iou_mask]
    else:
        unmatched_dets = np.arange(num_dets)
        unmatched_trks = np.arange(num_trks)
        matches = np.empty((0, 2), dtype=int)
    return matches, unmatched_dets.astype(int), unmatched_trks.astype(int)


def associate(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float,
    velocities: np.ndarray,
    previous_obs: np.ndarray,
    vdc_weight: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
    if len(detections) == 0:
        return np.empty((0, 2), dtype=int), np.empty((0,), dtype=int), np.arange(len(trackers))

    Y, X = speed_direction_batch(detections, trackers)
    inertia_Y, inertia_X = velocities[:, 0], velocities[:, 1]
    inertia_Y = inertia_Y[:, np.newaxis]
    inertia_X = inertia_X[:, np.newaxis]
    diff_angle_cos = inertia_X * X + inertia_Y * Y
    diff_angle_cos = np.clip(diff_angle_cos, -1, 1)
    diff_angle = np.arccos(diff_angle_cos)
    diff_angle = (np.pi / 2.0 - np.abs(diff_angle)) / np.pi

    valid_mask = np.ones(previous_obs.shape[0])
    valid_mask[previous_obs[:, 4] < 0] = 0

    iou_matrix = iou_batch(detections, trackers)
    scores = detections[:, -1][:, np.newaxis]
    valid_mask = valid_mask[:, np.newaxis]

    angle_diff_cost = (valid_mask * diff_angle) * vdc_weight
    angle_diff_cost = angle_diff_cost.T
    angle_diff_cost = angle_diff_cost * scores

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = np.array(
                list(zip(*linear_sum_assignment(-(iou_matrix + angle_diff_cost))))
            )
    else:
        matched_indices = np.empty(shape=(0, 2))

    return _filter_matches(matched_indices, iou_matrix, iou_threshold, len(detections), len(trackers))


def associate_with_appearance(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float,
    velocities: np.ndarray,
    previous_obs: np.ndarray,
    vdc_weight: float,
    emb_dets: List[Optional[np.ndarray]],
    emb_tracks: List[Optional[np.ndarray]],
    w_emb: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same as associate() but adds w_emb * cosine(det, track) to the linear assignment objective."""
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
    if len(detections) == 0:
        return np.empty((0, 2), dtype=int), np.empty((0,), dtype=int), np.arange(len(trackers))

    Y, X = speed_direction_batch(detections, trackers)
    inertia_Y, inertia_X = velocities[:, 0], velocities[:, 1]
    inertia_Y = inertia_Y[:, np.newaxis]
    inertia_X = inertia_X[:, np.newaxis]
    diff_angle_cos = inertia_X * X + inertia_Y * Y
    diff_angle_cos = np.clip(diff_angle_cos, -1, 1)
    diff_angle = np.arccos(diff_angle_cos)
    diff_angle = (np.pi / 2.0 - np.abs(diff_angle)) / np.pi

    valid_mask = np.ones(previous_obs.shape[0])
    valid_mask[previous_obs[:, 4] < 0] = 0

    iou_matrix = iou_batch(detections, trackers)
    scores = detections[:, -1][:, np.newaxis]
    valid_mask = valid_mask[:, np.newaxis]

    angle_diff_cost = (valid_mask * diff_angle) * vdc_weight
    angle_diff_cost = angle_diff_cost.T
    angle_diff_cost = angle_diff_cost * scores

    nd, nt = len(detections), len(trackers)
    emb_bonus = np.zeros((nd, nt), dtype=np.float64)
    for i in range(nd):
        ed = emb_dets[i]
        if ed is None:
            continue
        for j in range(nt):
            et = emb_tracks[j]
            if et is None:
                continue
            emb_bonus[i, j] = float(np.dot(ed, et))

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = np.array(
                list(
                    zip(
                        *linear_sum_assignment(
                            -(iou_matrix + angle_diff_cost + w_emb * emb_bonus)
                        )
                    )
                )
            )
    else:
        matched_indices = np.empty(shape=(0, 2))

    return _filter_matches(matched_indices, iou_matrix, iou_threshold, nd, nt)


# ---------------------------------------------------------------------------
# Kalman + track
# ---------------------------------------------------------------------------

_F = np.array(
    [
        [1, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1],
    ],
    dtype=np.float64,
)
_H = np.array(
    [
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
    ],
    dtype=np.float64,
)


class KalmanBoxTracker:
    count = 0

    def __init__(
        self,
        bbox: np.ndarray,
        delta_t: int = 3,
        init_emb: Optional[np.ndarray] = None,
        emb_alpha: float = 0.12,
    ) -> None:
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = _F
        self.kf.H = _H
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.x[:4] = convert_bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history: List = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.last_observation = np.array([-1, -1, -1, -1, -1], dtype=np.float64)
        self.observations: dict = {}
        self.history_observations: List = []
        self.velocity: Optional[np.ndarray] = None
        self.delta_t = delta_t
        # L2-normalized OSNet embedding for Deep OC-SORT matching
        self.emb_ema: Optional[np.ndarray] = None
        if init_emb is not None:
            e = init_emb.astype(np.float64)
            n = np.linalg.norm(e) + 1e-8
            self.emb_ema = e / n

    def update(self, bbox: Optional[np.ndarray], emb: Optional[np.ndarray] = None, emb_alpha: float = 0.15) -> None:
        if bbox is None:
            return
        if self.last_observation.sum() >= 0:
            previous_box = None
            for i in range(self.delta_t):
                dt = self.delta_t - i
                if self.age - dt in self.observations:
                    previous_box = self.observations[self.age - dt]
                    break
            if previous_box is None:
                previous_box = self.last_observation
            self.velocity = speed_direction(previous_box, bbox)

        self.last_observation = bbox
        self.observations[self.age] = bbox
        self.history_observations.append(bbox)

        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

        if emb is not None:
            e = emb.astype(np.float64)
            n = np.linalg.norm(e) + 1e-8
            e = e / n
            if self.emb_ema is None:
                self.emb_ema = e
            else:
                self.emb_ema = (1.0 - emb_alpha) * self.emb_ema + emb_alpha * e
                self.emb_ema = self.emb_ema / (np.linalg.norm(self.emb_ema) + 1e-8)

    def predict(self) -> np.ndarray:
        if (self.kf.x[6, 0] + self.kf.x[2, 0]) <= 0:
            self.kf.x[6, 0] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        pos = convert_x_to_bbox(self.kf.x)
        self.history.append(pos.reshape(1, 4))
        return self.history[-1]

    def get_state(self) -> np.ndarray:
        return convert_x_to_bbox(self.kf.x).reshape(1, -1)


class DeepOCSort:
    """OC-SORT with optional appearance-augmented first-stage association."""

    def __init__(
        self,
        det_thresh: float,
        max_age: int = 60,
        min_hits: int = 2,
        iou_threshold: float = 0.2,
        delta_t: int = 3,
        inertia: float = 0.25,
        appearance_weight: float = 0.35,
        emb_alpha: float = 0.12,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        self.det_thresh = det_thresh
        self.delta_t = delta_t
        self.inertia = inertia
        self.appearance_weight = appearance_weight
        self.emb_alpha = emb_alpha
        KalmanBoxTracker.count = 0

    def update(
        self,
        output_results: np.ndarray,
        img_info: Tuple[int, int],
        img_size: Tuple[int, int],
        det_embeddings: Optional[List[Optional[np.ndarray]]] = None,
    ) -> np.ndarray:
        """
        output_results: (N,5) xyxy + score in original image space (same coords as img_info).
        det_embeddings: optional per-row L2-normalized embeddings (same length as kept dets).
        """
        if output_results is None:
            output_results = np.empty((0, 5))
        self.frame_count += 1
        if output_results.shape[0] == 0:
            self._age_trackers_empty()
            return np.empty((0, 5))

        scores = output_results[:, 4]
        bboxes = output_results[:, :4]
        img_h, img_w = img_info[0], img_info[1]
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        if abs(scale - 1.0) > 1e-6:
            bboxes = bboxes / scale
        dets = np.concatenate((bboxes, np.expand_dims(scores, axis=-1)), axis=1)

        remain_inds = scores > self.det_thresh
        dets = dets[remain_inds]
        if det_embeddings is not None:
            det_embeddings = [det_embeddings[i] for i, ok in enumerate(remain_inds) if ok]
        else:
            det_embeddings = None

        if dets.shape[0] == 0:
            self._age_trackers_empty()
            return np.empty((0, 5))

        trks = np.zeros((len(self.trackers), 5))
        to_del: List[int] = []
        for t in range(len(self.trackers)):
            pos = self.trackers[t].predict()[0]
            trks[t, :] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)

        _zero_vel = np.array((0.0, 0.0))
        velocities = np.array(
            [trk.velocity if trk.velocity is not None else _zero_vel for trk in self.trackers]
        )
        last_boxes = np.array([trk.last_observation for trk in self.trackers])
        k_observations = np.array([k_previous_obs(trk.observations, trk.age, self.delta_t) for trk in self.trackers])

        emb_tracks = [trk.emb_ema for trk in self.trackers]
        use_app = (
            det_embeddings is not None
            and len(det_embeddings) == len(dets)
            and self.appearance_weight > 0.0
            and any(e is not None for e in det_embeddings)
        )

        if use_app:
            matched, unmatched_dets, unmatched_trks = associate_with_appearance(
                dets,
                trks,
                self.iou_threshold,
                velocities,
                k_observations,
                self.inertia,
                det_embeddings,
                emb_tracks,
                self.appearance_weight,
            )
        else:
            matched, unmatched_dets, unmatched_trks = associate(
                dets, trks, self.iou_threshold, velocities, k_observations, self.inertia
            )

        for m in matched:
            emb = det_embeddings[m[0]] if use_app and det_embeddings is not None else None
            self.trackers[m[1]].update(dets[m[0], :], emb=emb, emb_alpha=self.emb_alpha)

        # OCR re-association (second stage) — IoU only, matches original OC-SORT
        if unmatched_dets.shape[0] > 0 and unmatched_trks.shape[0] > 0:
            left_dets = dets[unmatched_dets]
            left_trks = last_boxes[unmatched_trks]
            iou_left = iou_batch(left_dets, left_trks)
            iou_left = np.array(iou_left)
            if iou_left.size > 0 and iou_left.max() > self.iou_threshold:
                rematched_indices = np.array(list(zip(*linear_sum_assignment(-iou_left))))
                to_remove_det_indices: List[int] = []
                to_remove_trk_indices: List[int] = []
                for m in rematched_indices:
                    det_ind, trk_ind = unmatched_dets[m[0]], unmatched_trks[m[1]]
                    if iou_left[m[0], m[1]] < self.iou_threshold:
                        continue
                    emb = det_embeddings[det_ind] if use_app and det_embeddings is not None else None
                    self.trackers[trk_ind].update(dets[det_ind, :], emb=emb, emb_alpha=self.emb_alpha)
                    to_remove_det_indices.append(det_ind)
                    to_remove_trk_indices.append(trk_ind)
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(to_remove_det_indices))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk_indices))

        for m in unmatched_trks:
            self.trackers[m].update(None)

        for i in unmatched_dets:
            emb = det_embeddings[i] if use_app and det_embeddings is not None else None
            self.trackers.append(
                KalmanBoxTracker(
                    dets[i, :],
                    delta_t=self.delta_t,
                    init_emb=emb,
                    emb_alpha=self.emb_alpha,
                )
            )

        ret: List[np.ndarray] = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            if trk.last_observation.sum() < 0:
                d = trk.get_state()[0]
            else:
                d = trk.last_observation[:4]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))

    def _age_trackers_empty(self) -> None:
        """Predict + drop stale tracks when there are zero detections this frame."""
        to_del: List[int] = []
        for t in range(len(self.trackers)):
            pos = self.trackers[t].predict()[0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        for t in reversed(to_del):
            self.trackers.pop(t)
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
