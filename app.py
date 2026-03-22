"""Modular real-time person redaction app with ReID pipeline."""

from __future__ import annotations

import json
import sys
import time
from typing import Any, List

import cv2

from camera import FrameSource, FrameSourceConfig
from config import AppConfig
from detector import DetectorConfig, PersonDetector
from identity_manager import IdentityConfig, IdentityManager
from redaction import redact_region, redact_with_mask, restore_region
from reid import ReIDConfig, ReIDEngine
from selection import SelectionState
from tracker import BoTSORTTracker, OCSORTTracker, OCSortTrackerConfig, TrackerConfig
from ui import UIConfig, UIRenderer


def _print_json_line(prefix: str, obj: Any) -> None:
    try:
        print(f"{prefix} {json.dumps(obj, default=str)}", flush=True)
    except Exception:
        print(f"{prefix} {obj!r}", flush=True)


def _sort_reid_rows_for_display(rows: List[dict]) -> List[dict]:
    def key(r: dict) -> tuple:
        if r.get("skip"):
            return (1, 0.0)  # out-of-radius rows last
        return (0, -float(r.get("composite") or -1.0))  # higher composite first

    return sorted(rows, key=key)


def print_startup_banner(cfg: AppConfig, reid_engine: ReIDEngine, source: FrameSource) -> None:
    print("=" * 72, flush=True)
    print("[BOOT] Person redaction — console metadata / debug", flush=True)
    print(f"[BOOT] source={source.source_desc!r} delay_ms={source.delay_ms} video_file={source.is_video_file}", flush=True)
    print(
        f"[BOOT] yolo model={cfg.model_path} seg={cfg.seg_model_path} "
        f"imgsz={cfg.image_size} conf={cfg.conf_threshold} iou={cfg.iou_threshold} max_det={cfg.max_detections}",
        flush=True,
    )
    print(
        f"[BOOT] tracker_backend={cfg.tracker_backend} "
        f"botsort_yaml={cfg.tracker_path} device={cfg.device} half={cfg.use_half}",
        flush=True,
    )
    print(
        f"[BOOT] ReID enabled={cfg.reid_enabled} runtime_available={reid_engine.available} "
        f"model={cfg.reid_model_name} sim_thr={cfg.reid_similarity_threshold} composite_thr={cfg.reid_composite_threshold} "
        f"radius={cfg.reid_search_radius}->{cfg.reid_search_radius_max} grow={cfg.reid_radius_grow_per_missing_frame}/frm "
        f"distant_emb>={cfg.reid_distant_emb_gate} relaxed_sim={cfg.reid_similarity_threshold_relaxed}",
        flush=True,
    )
    print(
        f"[BOOT] identity timeouts lost={cfg.authorized_lost_frame_timeout} "
        f"occlusion={cfg.max_occlusion_frames} grace_visual={cfg.authorized_visual_grace_frame_timeout} "
        f"reid_min_lost={cfg.reid_min_lost_frames_for_recovery} confirm_n={cfg.reid_confirmation_frames} "
        f"identity_recovery_after_missing={cfg.identity_recovery_after_missing_frames}",
        flush=True,
    )
    print(
        f"[BOOT] hijack_detect sim_thr={cfg.track_hijack_sim_threshold} "
        f"confirm_frames={cfg.track_hijack_confirm_frames} ema_alpha={cfg.embedding_ema_alpha}",
        flush=True,
    )
    print(
        f"[BOOT] console_debug={cfg.console_debug} print_events={cfg.console_print_events} "
        f"summary_sec={cfg.console_summary_interval_sec} digest_every_n={cfg.console_frame_digest_every_n} "
        f"reid_table={cfg.console_include_reid_table} (keys: q quit, r reset auth)",
        flush=True,
    )
    if cfg.tracker_backend.lower() in ("ocsort", "oc-sort", "deep_ocsort"):
        print(
            f"[BOOT] DeepOCSort det_thr={cfg.ocsort_det_thresh} max_age={cfg.ocsort_max_age} "
            f"iou={cfg.ocsort_iou_threshold} inertia={cfg.ocsort_inertia} w_emb={cfg.ocsort_appearance_weight}",
            flush=True,
        )
    print("=" * 72, flush=True)


def _make_summary_key(dbg: dict) -> tuple:
    """Hashable snapshot of the fields that matter. Skip printing if unchanged."""
    return (
        dbg.get("identity_phase"),
        dbg.get("authorized_track_id"),
        dbg.get("missing_frames"),
        dbg.get("detections_with_track_id"),
        bool(dbg.get("reid_pending_track_id")),
    )


def print_periodic_summary(
    cfg: AppConfig,
    frame_counter: int,
    pipeline_ms: float,
    reid_engine: ReIDEngine,
    identity: IdentityManager,
    selection_authorized: int | None,
) -> None:
    dbg = identity.last_pipeline_debug
    fps = 1000.0 / max(1e-6, pipeline_ms)
    line: dict = {
        "frame": frame_counter,
        "fps": round(fps, 1),
        "ms": round(pipeline_ms, 0),
        "phase": dbg.get("identity_phase"),
        "auth": dbg.get("authorized_track_id"),
        "dets": dbg.get("detections_with_track_id"),
        "tracks": (dbg.get("active_track_ids") or [])[:16],
    }
    missing = dbg.get("missing_frames") or 0
    if missing:
        line["missing"] = missing
    grace = dbg.get("visual_grace_frames") or 0
    if grace:
        line["grace"] = grace
    reid_pend = dbg.get("reid_pending_track_id")
    if reid_pend is not None:
        line["reid_pending"] = reid_pend
        line["reid_streak"] = f"{dbg.get('reid_pending_streak')}/{dbg.get('reid_confirmation_need')}"
    protected = dbg.get("protected_bbox_out")
    if protected:
        line["protected"] = protected
    predicted = dbg.get("predicted_bbox")
    if predicted:
        line["predicted"] = predicted
    if selection_authorized != dbg.get("authorized_track_id"):
        line["ui_click"] = selection_authorized
    _print_json_line("[SUMMARY]", line)

    if cfg.console_include_reid_table:
        rows = dbg.get("reid_candidate_rows") or []
        if rows:
            ranked = _sort_reid_rows_for_display(rows)
            cap = max(1, int(cfg.console_reid_table_max_rows))
            _print_json_line(
                "[REID_TABLE]",
                {
                    "frame": frame_counter,
                    "n": len(ranked),
                    "top": ranked[:cap],
                },
            )



def main() -> None:
    cfg = AppConfig()

    detector_model_path = cfg.seg_model_path if cfg.use_segmentation_masks and cfg.seg_model_path is not None else cfg.model_path
    detector = PersonDetector(
        DetectorConfig(
            model_path=detector_model_path,
            conf_threshold=cfg.conf_threshold,
            iou_threshold=cfg.iou_threshold,
            image_size=cfg.image_size,
            max_detections=cfg.max_detections,
            device=cfg.device,
            use_half=cfg.use_half,
        )
    )
    try:
        detector.load()
    except Exception as exc:
        print(f"[ERROR] Detector failed to load: {exc}")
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

    try:
        if cfg.tracker_backend.lower() in ("botsort", "bot-sort", "ultralytics"):
            tracker = BoTSORTTracker(detector, TrackerConfig(tracker_path=cfg.tracker_path))
        elif cfg.tracker_backend.lower() in ("ocsort", "oc-sort", "deep_ocsort"):
            tracker = OCSORTTracker(
                detector,
                reid_engine,
                OCSortTrackerConfig(
                    det_thresh=cfg.ocsort_det_thresh,
                    max_age=cfg.ocsort_max_age,
                    min_hits=cfg.ocsort_min_hits,
                    iou_threshold=cfg.ocsort_iou_threshold,
                    inertia=cfg.ocsort_inertia,
                    appearance_weight=cfg.ocsort_appearance_weight,
                    emb_alpha=cfg.ocsort_emb_alpha,
                ),
            )
        else:
            print(f"[ERROR] Unknown tracker_backend={cfg.tracker_backend!r}")
            sys.exit(1)
    except Exception as exc:
        print(f"[ERROR] Tracker setup failed: {exc}")
        sys.exit(1)

    identity = IdentityManager(
        IdentityConfig(
            authorized_lost_frame_timeout=cfg.authorized_lost_frame_timeout,
            authorized_visual_grace_frame_timeout=cfg.authorized_visual_grace_frame_timeout,
            reid_similarity_threshold=cfg.reid_similarity_threshold,
            max_occlusion_frames=cfg.max_occlusion_frames,
            metadata_log_capacity=cfg.metadata_log_capacity,
            use_kalman_motion_model=cfg.use_kalman_motion_model,
            reid_search_radius=cfg.reid_search_radius,
            reid_search_radius_max=cfg.reid_search_radius_max,
            reid_radius_grow_per_missing_frame=cfg.reid_radius_grow_per_missing_frame,
            reid_similarity_threshold_relaxed=cfg.reid_similarity_threshold_relaxed,
            reid_composite_threshold_distant=cfg.reid_composite_threshold_distant,
            reid_distant_emb_gate=cfg.reid_distant_emb_gate,
            reid_min_lost_frames_for_recovery=cfg.reid_min_lost_frames_for_recovery,
            reid_weight_embedding=cfg.reid_weight_embedding,
            reid_weight_spatial=cfg.reid_weight_spatial,
            reid_weight_size=cfg.reid_weight_size,
            reid_composite_threshold=cfg.reid_composite_threshold,
            reid_confirmation_frames=cfg.reid_confirmation_frames,
            embedding_ema_alpha=cfg.embedding_ema_alpha,
            track_hijack_sim_threshold=cfg.track_hijack_sim_threshold,
            track_hijack_confirm_frames=cfg.track_hijack_confirm_frames,
            identity_recovery_after_missing_frames=cfg.identity_recovery_after_missing_frames,
        ),
        reid_engine=reid_engine,
    )

    source = FrameSource(
        FrameSourceConfig(
            cfg.webcam_index,
            cfg.video_path,
            cfg.video_loop,
            video_playback_speed_multiplier=cfg.video_playback_speed_multiplier,
            video_min_wait_ms=cfg.video_min_wait_ms,
        )
    )
    try:
        source.open()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        if cfg.video_path is not None:
            print("[HINT] Try .ogv/.mp4 fallback or a smaller transcoded version.")
        sys.exit(1)

    if cfg.console_debug:
        print_startup_banner(cfg, reid_engine, source)

    selection_state = SelectionState()
    ui = UIRenderer(UIConfig(window_name=cfg.window_name, show_feedback_overlays=cfg.show_feedback_overlays), selection_state)
    ui.setup()

    frame_counter = 0
    last_metrics_t = time.time()
    last_summary_t = time.time()
    meta_events_cursor = 0
    last_summary_key: tuple = ()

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

        protected_bbox = identity.update(
            frame, tracked, detections_by_track_id, frame_index=frame_counter
        )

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
            if cfg.console_debug:
                _print_json_line("[INPUT]", {"key": "q", "action": "quit"})
            break
        if key == ord("r"):
            identity.reset_authorization("manual_reset")
            selection_state.authorized_track_id = None
            if cfg.console_debug:
                _print_json_line("[INPUT]", {"key": "r", "action": "reset_authorization"})

        if cfg.console_debug:
            events = identity.state.metadata_events
            if len(events) < meta_events_cursor:
                meta_events_cursor = 0
            if cfg.console_print_events:
                while meta_events_cursor < len(events):
                    _print_json_line("[EVENT]", events[meta_events_cursor])
                    meta_events_cursor = len(events)

            pipeline_ms = (time.time() - t0) * 1000.0
            if cfg.console_summary_interval_sec > 0 and (time.time() - last_summary_t) >= cfg.console_summary_interval_sec:
                cur_key = _make_summary_key(identity.last_pipeline_debug)
                time_since = time.time() - last_summary_t
                if cur_key != last_summary_key or time_since > 5.0:
                    print_periodic_summary(
                        cfg,
                        frame_counter,
                        pipeline_ms,
                        reid_engine,
                        identity,
                        selection_state.authorized_track_id,
                    )
                    last_summary_key = cur_key
                last_summary_t = time.time()

            n_digest = int(cfg.console_frame_digest_every_n)
            if n_digest > 0 and frame_counter % n_digest == 0:
                dbg = identity.last_pipeline_debug
                d: dict = {
                    "f": frame_counter,
                    "phase": dbg.get("identity_phase"),
                    "auth": dbg.get("authorized_track_id"),
                    "dets": dbg.get("detections_with_track_id"),
                    "tracks": (dbg.get("active_track_ids") or [])[:16],
                    "ms": round((time.time() - t0) * 1000.0, 0),
                }
                missing = dbg.get("missing_frames") or 0
                if missing:
                    d["missing"] = missing
                _print_json_line("[DIGEST]", d)

        if (
            cfg.show_runtime_metrics
            and not cfg.console_debug
            and time.time() - last_metrics_t > 3.0
            and identity.state.metadata_events
        ):
            last_event = identity.state.metadata_events[-1]
            print(f"[META] events={len(identity.state.metadata_events)} last={last_event}")
            last_metrics_t = time.time()

    source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

