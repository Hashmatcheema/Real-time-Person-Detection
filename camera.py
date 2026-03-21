"""Frame source abstraction for webcam/video inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2


@dataclass
class FrameSourceConfig:
    webcam_index: int
    video_path: Optional[Path]
    video_loop: bool
    # Applied only when `video_path` is set: shrink waitKey delay so playback feels faster than native FPS.
    video_playback_speed_multiplier: float = 4.0
    video_min_wait_ms: int = 1


class FrameSource:
    def __init__(self, cfg: FrameSourceConfig) -> None:
        self.cfg = cfg
        self.cap: Optional[cv2.VideoCapture] = None
        self.source_desc = ""
        self.delay_ms = 1
        self.is_video_file = cfg.video_path is not None

    def open(self) -> None:
        if self.cfg.video_path is not None:
            self.cap = cv2.VideoCapture(str(self.cfg.video_path))
            self.source_desc = f"video file: {self.cfg.video_path}"
        else:
            self.cap = cv2.VideoCapture(self.cfg.webcam_index)
            self.source_desc = f"webcam index: {self.cfg.webcam_index}"

        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(f"Could not open input: {self.source_desc}")

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps is not None and fps > 0:
            self.delay_ms = max(1, int(1000 / fps))
        if self.is_video_file and self.cfg.video_playback_speed_multiplier > 0:
            self.delay_ms = max(
                self.cfg.video_min_wait_ms,
                int(self.delay_ms / self.cfg.video_playback_speed_multiplier),
            )

    def read(self):
        if self.cap is None:
            raise RuntimeError("FrameSource must be opened before reading.")

        ok, frame = self.cap.read()
        if ok:
            return True, frame

        if self.is_video_file and self.cfg.video_loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if ok:
                return True, frame

        return False, None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

