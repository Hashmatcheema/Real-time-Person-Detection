# Webcam Person Redaction MVP

Local Python demo app that uses Ultralytics YOLO tracking on webcam input.  
One tracked person can be manually authorized by clicking them. All other detected people are redacted in real time.

## Setup

1. Place your YOLO weights file at `weights/yolo26-person.pt` (not included in the repository).

2. Create and activate a Python environment (recommended).

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

If needed, adjust values in `config.py` (camera index, thresholds, redaction mode, device, etc.).

### Tracking backends

- **`tracker_backend: "ocsort"` (default):** YOLO `predict` + **Deep OC-SORT** (`trackers/deep_ocsort.py`): observation-centric association (OC-SORT) plus **TorchReid OSNet** cosine similarity in the first assignment stage. Per-track appearance is EMA-updated. `trackers/ocsort.yaml` documents parameter intent; runtime values come from `AppConfig` (`ocsort_*`).
- **`tracker_backend: "botsort"`:** Ultralytics BoT-SORT via `model.track()` and `trackers/botsort_person.yaml`.

Identity-layer ReID recovery (after the authorized track disappears) is **delayed** by `identity_recovery_after_missing_frames` so short gaps do not steal IDs to passersby; composite weights favor embedding.

## Benchmarks (MOT17 / DanceTrack)

Full **HOTA / IDF1** numbers require running the official MOT evaluation pipeline on your exported tracks. Published OC-SORT / Deep-OC-SORT results improve robustness under motion inconsistency vs. vanilla SORT; your mileage depends on detector and `imgsz`. On **CPU**, FPS is dominated by YOLO + per-detection OSNet embeddings; lower `image_size`, set `ocsort_appearance_weight` to `0`, or use GPU.

**Segmentation (optional):** `use_segmentation_masks: True` requires a YOLO **segmentation** weights file (e.g. `yolo11n-seg.pt`). Set `seg_model_path` to that file. A plain detection-only `.pt` (e.g. person detector) will not produce masks; bbox redaction still works.

## Controls

- Left click on a tracked person box: authorize that subject by track ID.
- `r`: reset authorized subject.
- `q`: quit cleanly.

## Privacy Behavior

- Processing is in-memory only.
- No raw frames, crops, videos, or logs are written by this app.
- Only the live redacted output window is displayed.

## Known MVP Limitations

- Authorization is tied to tracker ID, not biometric identity.
- Tracker IDs can switch in crowded/occluded scenes.
- If the authorized track is missing longer than the configured timeout, authorization is cleared and must be re-selected.
- Detections without track IDs cannot be authorized and will be redacted.

