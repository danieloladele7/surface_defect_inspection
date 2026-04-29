# Robust Self-Supervised Surface Defect Inspection under Limited Labels and Domain Shift

This project studies whether a lightweight self-supervised student–teacher anomaly detector can remain competitive when labels are scarce and test conditions shift away from clean in-domain data. The implementation centers on a DINOv2 teacher, a compact residual student, few-label calibration, corruption robustness evaluation, and cross-dataset transfer from MVTec AD2 to MVTec LOCO and VisA.

## Repository structure

```text
surface_defect_inspection/
├── configs/
│   └── default.yaml
├── scripts/
│   ├── run_main_ad2.py
│   ├── run_post_ad2.py
│   └── resume_single.py
├── surface_defect_rcad/
│   ├── __init__.py
│   └── pipeline.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset layout

The code expects manually prepared dataset roots under the project directory:

- `surface_defect_inspection/data/mvtec_ad2`
- `surface_defect_inspection/data/mvtec_loco`
- `surface_defect_inspection/data/visa`

The pipeline includes dataset discovery and layout verification helpers. For MVTec AD2, MVTec LOCO, and VisA, keep the extracted folder structure intact before running the scripts.

## Running experiments

Run the main AD2 suite:

```bash
python -m scripts.run_main_ad2.py
```

Resume or rerun a single category-shot pair:

```bash
python -m scripts.resume_single.py --dataset mvtec_ad2 --category fruit_jelly --shots 8 --seed 42
```

Run the post-AD2 block (LOCO main, LOCO cross-category, AD2→VisA, AD2→LOCO):

```bash
python -m scripts.run_post_ad2.py
```

## Results

The `results/` folder contains the exported artifacts from the working runs, including:

- manuscript-ready CSV/TeX tables
- saved checkpoints
- per-stage training histories
- qualitative heatmaps
- efficiency and robustness summaries

These artifacts should be treated as the source of truth for manuscript tables and plots.

## Notes on resumability

The package version includes stage-level checkpoint reuse for:

- `train_rcad_student`
- `train_rcad_calibrator`
- `train_supervised_classifier`

If a checkpoint already exists for a finished stage, the corresponding training function loads it and skips retraining.

## Citations

Primary references used in the accompanying manuscript are included in the manuscript package. For GitHub use, add a `CITATION.cff` or link the final paper once the submission-ready metadata is fixed.

## TODO

- expose config overrides cleanly through CLI/YAML
- add full epoch-level resume with optimizer/scaler state
- separate `pipeline.py` into `data.py`, `models.py`, `train.py`, and `eval.py`
- add unit checks for dataset layout and checkpoint integrity
