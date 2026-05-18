# TB-PSE Anonymous Review Package

This repository is an anonymous review package for the manuscript describing the Twin-Branch Probabilistic Stress Estimator (TB-PSE). It contains a de-identified representative data subset and a compact implementation of the core TB-PSE training/evaluation workflow.

## What Is Included

- `data/deidentified_tbpse_subset.npz`: normalized sensor-input and field-label arrays for a small representative stress-estimation task using only a few anonymized components.
- `data/deidentified_measured_sensors.csv`: normalized measured sensor sequence used only to demonstrate the measured-data interface.
- `data/metadata.json`: data dimensions, anonymization notes, and train/test split.
- `src/tbpse_model.py`: compact dual-branch probabilistic model.
- `src/train_demo.py`: reproducible training script.
- `src/evaluate_demo.py`: evaluation script reporting MRE, RMSE, and interval coverage.

## Confidentiality Scope

The released data have been de-identified and limited to a small subset of anonymous components. The package intentionally excludes:

- CAD/CAE/ODB/VTK files.
- mesh coordinates, element connectivity, node IDs, and component names.
- full-assembly response data and complete component-level response files.
- load-fixture details, exact boundary-condition files, and full experimental records.
- absolute physical units and raw stress magnitudes.

The public subset preserves the machine-learning input/output structure needed to verify the TB-PSE implementation while avoiding disclosure of sensitive structural or test details. It should not be interpreted as the full experimental or full-assembly dataset.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train_demo.py --epochs 300 --seed 10
python src/evaluate_demo.py
```

On Linux/macOS, activate the environment with `source .venv/bin/activate`.

## Expected Output

The training script writes:

- `outputs/tbpse_demo_checkpoint.pt`
- `outputs/test_predictions.npz`

The evaluation script reports mean relative error, RMSE, mean predicted standard deviation, and empirical coverage for approximate 80% and 95% intervals.

The package was locally validated with the released anonymous subset; see `VALIDATION.md` for a sanity-check run.

## Anonymous Review Note

This package is intended for anonymous peer review. Please keep repository metadata anonymous until the manuscript is accepted.
