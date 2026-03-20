"""Runtime configuration for webcam person redaction MVP."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class AppConfig:
    model_path: Path = Path("weights/yolo26-person.pt")
    seg_model_path: Optional[Path] = None
    webcam_index: int = 0
    # If set, the app will run using this video file instead of the webcam.
    # (OpenCV supports common formats like MP4; some WebM codecs may require conversion.)
    video_path: Optional[Path] = Path("test_videos/mixkit.mp4")
    # If true and `video_path` is set, loop the video when it ends.
    video_loop: bool = True

    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    image_size: int = 640

    tracker_path: Path = Path("trackers/botsort_person.yaml")
    device: str = "cpu"  # Switch to "0" or "cuda:0" for GPU.
    use_half: bool = False
    profile: str = "cpu"  # cpu | gpu

    # ReID settings (Torchreid OSNet)
    reid_enabled: bool = True
    reid_model_name: str = "osnet_x0_25"
    reid_similarity_threshold: float = 0.88
    # Rolling mean of last N embeddings for stable matching (reduces single-frame noise).
    embedding_buffer_size: int = 10
    # Only consider detections whose bbox center is within this radius (px) of predicted position.
    reid_search_radius: int = 300
    # Only run ReID recovery after authorized track has been missing this many frames (priority lock).
    reid_min_lost_frames_for_recovery: int = 10

    redaction_mode: str = "blur"  # "pixelate" or "blur"
    use_segmentation_masks: bool = False
    edge_feather_px: int = 5
    pixelation_strength: int = 18
    blur_kernel: int = 31

    authorized_lost_frame_timeout: int = 45
    # Visual protection: keep the last known authorized region unredacted for a few frames.
    # This helps during short-term ID instability/overlap without requiring perfect persistence.
    authorized_visual_grace_frame_timeout: int = 6
    # How much to pad the protected bbox when restoring pixels.
    authorized_protection_padding_px: int = 10
    max_occlusion_frames: int = 60

    # Lightweight Kalman/motion model knobs.
    use_kalman_motion_model: bool = True

    # Reliability / diagnostics / metadata-only logging.
    metadata_log_capacity: int = 400
    show_runtime_metrics: bool = True
    show_feedback_overlays: bool = True
    window_name: str = "Person Redaction MVP"

