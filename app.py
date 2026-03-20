"""Modular real-time person redaction app with ReID pipeline."""

from __future__ import annotations

import sys
import time

import cv2

from camera import FrameSource, FrameSourceConfig
from config import AppConfig
from detector import DetectorConfig, PersonDetector
from identity_manager import IdentityConfig, IdentityManager
from redaction import redact_region, redact_with_mask, restore_region
from reid import ReIDConfig, ReIDEngine
from selection import SelectionState
from tracker import BoTSORTTracker, TrackerConfig
from ui import UIConfig, UIRenderer


def main() -> None:
    cfg = AppConfig()

    detector_model_path = cfg.seg_model_path if cfg.use_segmentation_masks and cfg.seg_model_path is not None else cfg.model_path
    detector = PersonDetector(
        DetectorConfig(
            model_path=detector_model_path,
            conf_threshold=cfg.conf_threshold,
            iou_threshold=cfg.iou_threshold,
            image_size=cfg.image_size,
            device=cfg.device,
            use_half=cfg.use_half,
        )
    )
    try:
        detector.load()
    except Exception as exc:
        print(f"[ERROR] Detector failed to load: {exc}")
        sys.exit(1)

    try:
        tracker = BoTSORTTracker(detector, TrackerConfig(tracker_path=cfg.tracker_path))
    except Exception as exc:
        print(f"[ERROR] Tracker setup failed: {exc}")
        sys.exit(1)

    reid_engine = ReIDEngine(
        ReIDConfig(
            enabled=cfg.reid_enabled,
            model_name=cfg.reid_model_name,
            similarity_threshold=cfg.reid_similarity_threshold,
            device=cfg.device,
        )
    )
    reid_engine.load()

    identity = IdentityManager(
        IdentityConfig(
            authorized_lost_frame_timeout=cfg.authorized_lost_frame_timeout,
            authorized_visual_grace_frame_timeout=cfg.authorized_visual_grace_frame_timeout,
            reid_similarity_threshold=cfg.reid_similarity_threshold,
            max_occlusion_frames=cfg.max_occlusion_frames,
            metadata_log_capacity=cfg.metadata_log_capacity,
            use_kalman_motion_model=cfg.use_kalman_motion_model,
            embedding_buffer_size=cfg.embedding_buffer_size,
            reid_search_radius=cfg.reid_search_radius,
            reid_min_lost_frames_for_recovery=cfg.reid_min_lost_frames_for_recovery,
        ),
        reid_engine=reid_engine,
    )

    source = FrameSource(FrameSourceConfig(cfg.webcam_index, cfg.video_path, cfg.video_loop))
    try:
        source.open()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        if cfg.video_path is not None:
            print("[HINT] Try .ogv/.mp4 fallback or a smaller transcoded version.")
        sys.exit(1)

    selection_state = SelectionState()
    ui = UIRenderer(UIConfig(window_name=cfg.window_name, show_feedback_overlays=cfg.show_feedback_overlays), selection_state)
    ui.setup()

    frame_counter = 0
    last_metrics_t = time.time()

    while True:
        ok, frame = source.read()
        if not ok:
            print("[WARN] Failed to read frame from input.")
            break

        frame_counter += 1
        t0 = time.time()
        original_frame = frame.copy()
        display_frame = frame.copy()

        tracked = tracker.track_frame(frame)
        detections_by_track_id = {d.track_id: d for d in tracked if d.track_id is not None}
        selection_state.detections_by_track_id = {
            tid: {"bbox": det.bbox, "track_id": det.track_id, "conf": det.conf}
            for tid, det in detections_by_track_id.items()
        }

        # Click-to-authorize handoff from UI selection state.
        if selection_state.authorized_track_id is not None and selection_state.authorized_track_id != identity.state.authorized_track_id:
            selected = detections_by_track_id.get(selection_state.authorized_track_id)
            if selected is not None:
                identity.set_authorized_subject(frame, selected)

        protected_bbox = identity.update(frame, tracked, detections_by_track_id)

        if protected_bbox is not None:
            for det in tracked:
                is_authorized = det.track_id is not None and det.track_id == identity.state.authorized_track_id
                if is_authorized:
                    continue
                if cfg.use_segmentation_masks and det.mask is not None:
                    redact_with_mask(
                        frame=display_frame,
                        mask=det.mask,
                        mode=cfg.redaction_mode,
                        pixel_strength=cfg.pixelation_strength,
                        blur_kernel=cfg.blur_kernel,
                        feather_px=cfg.edge_feather_px,
                    )
                else:
                    redact_region(
                        frame=display_frame,
                        bbox=det.bbox,
                        mode=cfg.redaction_mode,
                        pixel_strength=cfg.pixelation_strength,
                        blur_kernel=cfg.blur_kernel,
                    )

            restore_region(
                frame=display_frame,
                source_frame=original_frame,
                bbox=protected_bbox,
                padding_px=cfg.authorized_protection_padding_px,
            )

        ui.draw(display_frame, detections_by_track_id, identity.state)

        if cfg.show_runtime_metrics:
            dt = max(1e-6, time.time() - t0)
            fps_est = 1.0 / dt
            cv2.putText(
                display_frame,
                f"Pipeline FPS:{fps_est:.1f} ReID:{'on' if reid_engine.available else 'fallback'}",
                (10, 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (200, 250, 200),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow(cfg.window_name, display_frame)
        key = cv2.waitKey(source.delay_ms) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            identity.reset_authorization("manual_reset")
            selection_state.authorized_track_id = None

        if cfg.show_runtime_metrics and time.time() - last_metrics_t > 3.0 and identity.state.metadata_events:
            last_event = identity.state.metadata_events[-1]
            print(f"[META] events={len(identity.state.metadata_events)} last={last_event}")
            last_metrics_t = time.time()

    source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

