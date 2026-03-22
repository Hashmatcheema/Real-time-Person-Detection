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
    video_path: Optional[Path] = Path("test_videos/Crowd localization and counting.mp4")
    # If true and `video_path` is set, loop the video when it ends.
    video_loop: bool = True

    # Lower conf = recall more people (distant/small). Slightly higher IoU = less aggressive NMS merge in crowds.
    conf_threshold: float = 0.16
    iou_threshold: float = 0.52
    image_size: int = 480  # 480 trades some small-person recall for ~2x faster inference on CPU
    # Cap on simultaneous detections (raise if crowded scenes clip results).
    max_detections: int = 500

    # Tracking backend: "ocsort" (Deep OC-SORT + OSNet, post-YOLO) or "botsort" (Ultralytics built-in).
    tracker_backend: str = "ocsort"
    tracker_path: Path = Path("trackers/botsort_person.yaml")

    # Deep OC-SORT (trackers/deep_ocsort.py) — motion-centric association + optional OSNet fusion.
    ocsort_det_thresh: float = 0.2
    ocsort_max_age: int = 60
    ocsort_min_hits: int = 2
    ocsort_iou_threshold: float = 0.2
    ocsort_inertia: float = 0.25
    # Lower than identity_manager composite — tracker-level fusion; identity layer stays stricter.
    ocsort_appearance_weight: float = 0.28
    ocsort_emb_alpha: float = 0.12
    device: str = "cpu"  # Switch to "0" or "cuda:0" for GPU.
    use_half: bool = False
    profile: str = "cpu"  # cpu | gpu

    # ReID settings (Torchreid OSNet)
    reid_enabled: bool = True
    reid_model_name: str = "osnet_x0_25"
    reid_similarity_threshold: float = 0.65
    # Base radius (px) around predicted bbox for ReID gating. Grows while the person is missing — see below.
    reid_search_radius: int = 300
    # Cap for adaptive radius: min(this, base + missing_frames * grow). Helps when Kalman drifts during occlusion.
    reid_search_radius_max: int = 720
    # Extra pixels per missing frame added to the search radius (occlusion-aware widening).
    reid_radius_grow_per_missing_frame: float = 6.0
    # If a detection is outside the adaptive radius but looks like the same person (embedding), still score it.
    reid_similarity_threshold_relaxed: float = 0.58
    reid_composite_threshold_distant: float = 0.52
    # Minimum embedding similarity to even consider a far-away box (blocks random distant people).
    reid_distant_emb_gate: float = 0.55
    # Start ReID recovery immediately when track is lost (Deep OC-SORT style).
    reid_min_lost_frames_for_recovery: int = 1
    # Composite identity: w_emb*embedding + w_spatial*spatial + w_size*size (must sum to 1.0).
    reid_weight_embedding: float = 0.82
    reid_weight_spatial: float = 0.12
    reid_weight_size: float = 0.06
    # Minimum composite score to accept a ReID candidate (identity layer — keep high to avoid ID theft).
    reid_composite_threshold: float = 0.68
    # Require consecutive wins before identity recovery (reduces passerby steals when tracker wobbles).
    reid_confirmation_frames: int = 2
    # While missing < this many frames, skip identity-layer ReID recovery (trust Deep OC-SORT / motion).
    identity_recovery_after_missing_frames: int = 28
    # EMA for appearance: slower alpha = more stable reference (resists drift during occlusion).
    embedding_ema_alpha: float = 0.12

    # Track hijack detection (StrongSORT-style appearance verification).
    # If the detection at our track ID has embedding similarity below this, someone stole the track.
    track_hijack_sim_threshold: float = 0.50
    # Require at least this many consecutive hijack frames before declaring hijack (avoids false alarms).
    track_hijack_confirm_frames: int = 2

    redaction_mode: str = "blur"  # "pixelate" or "blur"
    use_segmentation_masks: bool = False
    edge_feather_px: int = 5
    pixelation_strength: int = 18
    blur_kernel: int = 31

    # Longer = more time before auth clears when person disappears (recovery window).
    authorized_lost_frame_timeout: int = 180
    # Visual protection: keep the last known authorized region unredacted for a few frames.
    # This helps during short-term ID instability/overlap without requiring perfect persistence.
    authorized_visual_grace_frame_timeout: int = 10
    # How much to pad the protected bbox when restoring pixels.
    authorized_protection_padding_px: int = 10
    max_occlusion_frames: int = 100

    # Video file only: display faster than native FPS (inference may still be slow; this unblocks the UI).
    video_playback_speed_multiplier: float = 200.0
    video_min_wait_ms: int = 1

    # Lightweight Kalman/motion model knobs.
    use_kalman_motion_model: bool = True

    # Reliability / diagnostics / metadata-only logging.
    metadata_log_capacity: int = 400
    show_runtime_metrics: bool = True
    show_feedback_overlays: bool = True
    window_name: str = "Person Redaction MVP"

    # Console debugging (no disk writes): events, summaries, digests.
    console_debug: bool = True
    console_print_events: bool = True
    # Summary prints only when state changes OR every 5s fallback.
    console_summary_interval_sec: float = 1.0
    # Compact digest every N frames (0 = disable).
    console_frame_digest_every_n: int = 30
    # Include ReID candidate ranking table when available.
    console_include_reid_table: bool = True
    console_reid_table_max_rows: int = 8

