"""UI rendering and interaction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cv2

from identity_manager import AuthorizationState
from selection import SelectionState, make_mouse_callback
from tracker import TrackedDetection


@dataclass
class UIConfig:
    window_name: str
    show_feedback_overlays: bool


class UIRenderer:
    def __init__(self, cfg: UIConfig, selection_state: SelectionState) -> None:
        self.cfg = cfg
        self.selection_state = selection_state

    def setup(self) -> None:
        cv2.namedWindow(self.cfg.window_name)
        cv2.setMouseCallback(self.cfg.window_name, make_mouse_callback(self.selection_state))

    def draw(
        self,
        frame,
        detections_by_track_id: Dict[int, TrackedDetection],
        auth_state: AuthorizationState,
    ) -> None:
        if not self.cfg.show_feedback_overlays:
            return

        for track_id, det in detections_by_track_id.items():
            is_auth = track_id == auth_state.authorized_track_id
            color = (80, 220, 80) if is_auth else (80, 80, 220)
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"id:{track_id}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        status = (
            f"Authorized track: {auth_state.authorized_track_id} state:{auth_state.state.value} score:{auth_state.confidence:.2f}"
            if auth_state.authorized_track_id is not None
            else "Authorized track: None (click a tracked person)"
        )
        cv2.putText(frame, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Controls: r=reset auth, q=quit", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2, cv2.LINE_AA)

    def show(self, frame) -> int:
        cv2.imshow(self.cfg.window_name, frame)
        return cv2.waitKey(1) & 0xFF

