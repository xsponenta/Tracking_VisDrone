# Tracking VisDrone

Multi-object tracking experiments on **VisDrone2019-MOT** for a Computer Vision midterm project. The repository compares a YOLOv8 + ByteTrack baseline with appearance-aware tracking, supervised ReID fine-tuning, and self-supervised SimCLR embeddings.

## Project Summary

The pipeline follows a tracking-by-detection design:

```text
VisDrone frames
  -> YOLOv8 detections
  -> ByteTrack association
  -> optional ROI Align / ReID appearance embeddings
  -> MOT-format track files
  -> motmetrics + TrackEval evaluation
```

Main results on the VisDrone2019-MOT validation split:

| Method | MOTA | IDF1 | HOTA | IDSw |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8 + ByteTrack baseline | 22.3% | 46.5% | 0.379 | 985 |
| Frozen ImageNet appearance features | 22.0% | 48.3% | 0.389 | 806 |
| Supervised fine-tuned ReID, layer4 unfrozen | 21.2% | 49.7% | 0.395 | 714 |
| Self-supervised SimCLR appearance model | 8.4% | - | - | 684 |

The supervised appearance model improves association quality and reduces identity switches, while the self-supervised model preserves identities well but creates too many false positives under the tested tracker gates.

## Repository Contents

| File | Purpose |
| --- | --- |
| `task1_2_track.ipynb` | YOLOv8 detections, ByteTrack baseline, appearance-aware ByteTrack, MOT evaluation |
| `task3_finetune.ipynb` | Supervised metric-learning ReID adapter, ablation study, statistical tests |
| `task4_selfsup.ipynb` | SimCLR self-supervised appearance encoder and tracking evaluation |
| `report_figures.ipynb` | Figure/table generation for the report |
| `TECHNICAL_REPORT.md` | Full experiment write-up, metrics, ablations, and conclusions |
| `requirements.txt` | Python dependencies and install notes |

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
```

Install PyTorch first so native tracking dependencies can build against it. Choose the CUDA or CPU index that matches your machine:

```bash
pip install "numpy<2" cython
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Install ByteTrack build dependencies, then the remaining requirements:

```bash
pip install --no-build-isolation cython_bbox
pip install --no-build-isolation git+https://github.com/ifzhang/ByteTrack.git
pip install -r requirements.txt
```

## Data And Checkpoints

The notebooks expect this local layout:

```text
.
├── best.pt
├── VisDrone2019-MOT-train/
│   ├── sequences/
│   └── annotations/
├── VisDrone2019-MOT-val/
│   ├── sequences/
│   └── annotations/
└── runs/
    └── mot_baseline/
```

Large datasets, model checkpoints, generated crops, and experiment outputs are intentionally ignored by git. Place them locally before running the notebooks.

## Running The Experiments

Open the notebooks in order:

1. `task1_2_track.ipynb` - generate detections, run baseline ByteTrack, evaluate Task 1/2.
2. `task3_finetune.ipynb` - train supervised ReID adapters and run the single-variable ablation.
3. `task4_selfsup.ipynb` - train/evaluate the SimCLR appearance model.
4. `report_figures.ipynb` - regenerate report visualizations if needed.

The evaluation uses VisDrone ignore-region suppression and GT-weighted aggregation across super-classes. See `TECHNICAL_REPORT.md` for the exact protocol, formulas, tables, and interpretation.

## Notes

- Results depend on the detector checkpoint `best.pt` and the local VisDrone split.
- TrackEval is installed from GitHub via `requirements.txt`.
- The notebooks skip some expensive stages when expected output files already exist under `runs/`.
