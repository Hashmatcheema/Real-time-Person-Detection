"""Appearance embedding and matching for person re-identification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class ReIDConfig:
    enabled: bool
    model_name: str
    similarity_threshold: float
    device: str


class ReIDEngine:
    def __init__(self, cfg: ReIDConfig) -> None:
        self.cfg = cfg
        self.extractor = None
        self.available = False

    def load(self) -> None:
        if not self.cfg.enabled:
            return
        try:
            from torchreid.reid.utils import FeatureExtractor

            device = "cpu" if self.cfg.device == "cpu" else "cuda"
            self.extractor = FeatureExtractor(
                model_name=self.cfg.model_name,
                device=device,
            )
            self.available = True
        except Exception:
            # Keep runtime alive with tracker-only identity if torchreid unavailable.
            self.extractor = None
            self.available = False

    def embedding_from_bbox(self, frame, bbox: tuple[int, int, int, int]) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            return None
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        if not self.available or self.extractor is None:
            # Fallback pseudo-embedding for no-dependency environments.
            hist = cv2.calcHist([roi], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
            denom = np.linalg.norm(hist) + 1e-8
            return hist / denom

        feat = self.extractor(roi)
        vec = feat[0].cpu().numpy().astype(np.float32)
        denom = np.linalg.norm(vec) + 1e-8
        return vec / denom

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None:
            return -1.0
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)

