"""Mouse selection helpers for choosing an authorized tracked person."""

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class SelectionState:
    detections_by_track_id: Dict[int, dict] = field(default_factory=dict)
    authorized_track_id: Optional[int] = None


def _inside_box(x: int, y: int, bbox: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def pick_track_from_click(x: int, y: int, detections_by_track_id: Dict[int, dict]) -> Optional[int]:
    clicked = []
    for track_id, det in detections_by_track_id.items():
        bbox = det["bbox"]
        if _inside_box(x, y, bbox):
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            clicked.append((area, track_id))
    if not clicked:
        return None
    clicked.sort(key=lambda item: item[0])
    return clicked[0][1]


def make_mouse_callback(state: SelectionState):
    def _on_mouse(event, x, y, flags, userdata):
        del flags, userdata
        # 1 is cv2.EVENT_LBUTTONDOWN. Avoid importing cv2 in this module.
        if event != 1:
            return
        selected_track = pick_track_from_click(x, y, state.detections_by_track_id)
        if selected_track is not None:
            state.authorized_track_id = selected_track

    return _on_mouse

