"""Redaction utilities for person bounding boxes."""

from typing import Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


def clamp_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return 0, 0, 0, 0
    return x1, y1, x2, y2


def expand_bbox(bbox: BBox, padding_px: int) -> BBox:
    """Expand bbox by padding on each side (not yet clamped)."""
    x1, y1, x2, y2 = bbox
    pad = max(0, int(padding_px))
    return x1 - pad, y1 - pad, x2 + pad, y2 + pad


def restore_region(
    frame: np.ndarray,
    source_frame: np.ndarray,
    bbox: BBox,
    padding_px: int = 0,
) -> None:
    """Restore pixels inside bbox from source_frame onto frame (in-place)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(expand_bbox(bbox, padding_px), w, h)
    if x2 <= x1 or y2 <= y1:
        return
    frame[y1:y2, x1:x2] = source_frame[y1:y2, x1:x2]


def _adaptive_strength(base_strength: int, bbox: BBox) -> int:
    x1, y1, x2, y2 = bbox
    area = max(1, (x2 - x1) * (y2 - y1))
    # Small ROIs get lighter redaction to avoid heavy artifacts.
    scale = 0.8 if area < 8000 else 1.0
    return max(2, int(base_strength * scale))


def _ensure_odd_kernel(kernel: int) -> int:
    kernel = max(3, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def pixelate_region(frame: np.ndarray, bbox: BBox, strength: int) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, w, h)
    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    block = _adaptive_strength(strength, (x1, y1, x2, y2))
    small_w = max(1, (x2 - x1) // block)
    small_h = max(1, (y2 - y1) // block)
    down = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    up = cv2.resize(down, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    frame[y1:y2, x1:x2] = up


def blur_region(frame: np.ndarray, bbox: BBox, kernel: int) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, w, h)
    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    k = _ensure_odd_kernel(_adaptive_strength(kernel, (x1, y1, x2, y2)))
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def redact_region(frame: np.ndarray, bbox: BBox, mode: str, pixel_strength: int, blur_kernel: int) -> None:
    if mode == "blur":
        blur_region(frame, bbox, blur_kernel)
    else:
        pixelate_region(frame, bbox, pixel_strength)


def redact_with_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    mode: str,
    pixel_strength: int,
    blur_kernel: int,
    feather_px: int = 5,
) -> None:
    """Apply redaction to an arbitrary mask with edge feathering."""
    if mask is None:
        return

    mask_u8 = (mask > 0.5).astype(np.uint8) * 255
    if feather_px > 0:
        k = max(1, feather_px * 2 + 1)
        soft = cv2.GaussianBlur(mask_u8, (k, k), 0)
    else:
        soft = mask_u8

    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0 or len(ys) == 0:
        return
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    x1, y1, x2, y2 = clamp_bbox(bbox, frame.shape[1], frame.shape[0])
    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2].copy()
    tmp = roi.copy()
    redact_region(tmp, (0, 0, x2 - x1, y2 - y1), mode, pixel_strength, blur_kernel)

    alpha = (soft[y1:y2, x1:x2].astype(np.float32) / 255.0)[:, :, None]
    blended = (tmp.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    frame[y1:y2, x1:x2] = blended

