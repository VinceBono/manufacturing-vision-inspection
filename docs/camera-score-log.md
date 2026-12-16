# Audit pre-scored camera images

Run the fictional example or pass a de-identified CSV of recorded camera scores.

```bash
python evaluate_camera_log.py examples/camera-scores.csv --reference-camera control
```

| Column | Meaning |
| --- | --- |
| `split` | `calibration` or `test`. Assign lots to these splits before choosing cutoffs. |
| `camera_id` | Camera or lighting configuration identifier. Score all views with the same model and scale. |
| `lot_id`, `part_id` | Together they identify one physical part across views and cameras. |
| `view_id` | Unique view within a camera and physical part. |
| `label` | Trusted part label, 0 for clean or 1 for defective. |
| `score` | Finite model score. Larger scores indicate a stronger defect prediction. |

The evaluator rejects a lot shared between calibration and test, inconsistent part labels, and duplicate views. It uses the highest score per physical part. The reference cutoff is fitted to clean calibration parts from the selected camera at the configured false-reject budget. The same cutoff is applied to the test parts from every camera. Cameras with their own clean calibration data also get a separate cutoff and result. The report compares matching test parts where the lot and part identifiers occur in both cameras and reports that population size.
