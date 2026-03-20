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

