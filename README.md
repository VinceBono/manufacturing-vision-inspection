# Manufacturing Vision Inspection

A CPU benchmark for image-based surface defect inspection. It compares a texture-feature
logistic baseline with a small PyTorch CNN and measures how an inspection cutoff behaves
on held-out production lots and on a public defect dataset.

## Run the lot-held-out benchmark

Use Python 3.12. The following reference environment targets Linux x86_64.

```bash
python -m venv .venv
# Activate the virtual environment first.
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python -m pip install -r requirements.txt -c constraints-py312-linux.txt
python -m pytest -q
python evaluate_inspection.py
```

For other platforms, install the matching CPU build from [PyTorch](https://pytorch.org/get-started/locally/)
and install from `requirements.txt`. The benchmark writes `report.json` and `comparison.png`
to `artifacts/inspection/`. The previous bright-stripe demo still runs as `python demo.py`.

## Run the public research benchmark

Download the official KolektorSDD2 archive through its dataset page and run:

```bash
python evaluate_inspection.py --epochs 4 --kolektor-archive /path/to/KolektorSDD2.zip --output artifacts/kolektor
```

The repository provides code and measured outcomes. Download the original images for research
use under the dataset author's terms. [Official dataset and license](https://www2.vicos.si/resources/kolektorsdd2/).

## Results at a 5% calibration target

| Evaluation | Model | Average precision | Defect recall | Clean units flagged |
| --- | --- | ---: | ---: | ---: |
| Official KolektorSDD2 test | Texture logistic | 0.534 | 44.5% | 4.5% |
| Official KolektorSDD2 test | Surface CNN | 0.795 | 75.5% | 5.6% |
| Synthetic held-out lots, control | Surface CNN | 0.890 | 86.8% | 11.0% |
| Same synthetic parts, shifted camera | Surface CNN | 0.515 | 81.6% | 57.3% |

On the official test the CNN caught 83 of 110 defective images and flagged 50 of 894
clean images. The matched camera replay demonstrates that a calibration target can fail
under changed imaging conditions. [Protocol, results, and limitations](docs/benchmark.md).

## Test camera robustness

Run `python evaluate_camera_robustness.py` to compare the reference CNN, illumination
normalization, training-time camera augmentation, and both methods together. Across three
simulated lot splits, normalization cut clean flags from **143 to 17 out of 266** in the
dark and blurred condition, while defects caught went from 74 to 76 out of 94. Under simulated
glare it caught 42 of 94 with the control cutoff and 78 with a separately calibrated glare cutoff.
[Reproduce the camera study and inspect the trade-offs](docs/camera-robustness.md).

Use `python evaluate_camera_log.py examples/camera-scores.csv --reference-camera control`
to audit a labeled camera score export with lot holdouts and comparable cutoffs.
[Camera score format and evaluation rules](docs/camera-score-log.md).

Repository code and the synthetic generator are [MIT licensed](LICENSE).
