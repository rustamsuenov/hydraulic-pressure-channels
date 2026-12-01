# Pressure channel sets for hydraulic valve condition classification

A small, fully reproducible experiment on the public ZeMA hydraulic test-rig dataset (UCI #447). The question is narrow: how does the set of pressure channels (PS1; PS1+PS2; PS1+PS2+PS3) affect binary classification of valve condition when cycles are validated in grouped, leakage-controlled splits?

This is a baseline study. It does not propose a new sensor-selection method.

## Data

- **Source:** Helwig, Pignanelli, Schütze, *Condition monitoring of hydraulic systems*, UCI Machine Learning Repository, DOI [10.24432/C5CW21](https://doi.org/10.24432/C5CW21). Zenodo copy: DOI [10.5281/zenodo.1323611](https://doi.org/10.5281/zenodo.1323611). Licence CC BY 4.0.
- The raw archive (77 MB) is **not** stored in this repository. `experiment.py` downloads it from the official URLs, checks the MD5 published on Zenodo (`ac0b28f34686660219c4e43417053f9e`) and the CRC of every ZIP entry, and stops if a check fails.
- Inputs: 2205 cycles, each 60 s long at 100 Hz (6000 samples per channel).
- **Target:** valve condition 100 % → class 0; 90 / 80 / 73 % → class 1.
- **Population:** only cycles with `stable_flag = 0` are used (N = 1449: 369 of class 0, 1080 of class 1). All 756 cycles with `stable_flag = 1` have valve = 100, so keeping them would confound the measurement regime with the target.
- **Features:** per channel and per cycle, the mean and the standard deviation (ddof = 0), giving 2|S| features. Cycle index, flags and the states of other components are never used as features.

## Validation

1. **Grouped 5-fold CV** (`StratifiedGroupKFold`, shuffle, seed 42). A group is a maximal run of consecutive cycles with identical cooler, valve, pump and accumulator states. This gives 194 runs overall, 144 of them present in the population. Training cycles within ±5 cycle indices of any test cycle are also purged. Metrics are computed on the pooled out-of-fold predictions, so every cycle is predicted exactly once.
2. **End-of-sequence holdout.** The 80 % cut is moved back to the start of its run (cycle 1758). Train on cycles ≤ 1752, test on cycles ≥ 1758 (1036 / 409 cycles). Row order is not a verified timestamp, so this is not a proof of temporal transfer.

## Models

- Logistic regression (L2, C = 1, lbfgs, balanced class weights), with the scaler fitted inside the pipeline.
- Random forest (200 trees, `max_features = sqrt`, balanced class weights).
- All settings are fixed in advance and identical across channel sets. There is no tuning on test data.

## Results

Macro-F1 (archived run: scikit-learn 1.8.0, Python 3.12.14):

| Protocol | Model | S1 = {PS1} | S2 = {PS1, PS2} | S3 = {PS1, PS2, PS3} |
|---|---|---|---|---|
| Grouped CV (1449) | LogReg | 0.363 | 0.773 | 0.788 |
| Grouped CV (1449) | RF | 0.733 | 0.869 | 0.849 |
| End-of-sequence (409) | LogReg | 0.423 | 1.000 | 0.743 |
| End-of-sequence (409) | RF | 0.538 | 0.638 | 0.670 |

Always predicting class 1 gives macro-F1 = 0.427 under grouped CV.

- Adding PS2 improved both models under both protocols.
- Adding PS3 gave no consistent further gain.
- Most remaining errors are on the mildest fault (valve 90 %).

Full confusion matrices are in `Results.csv`, per-fold metrics in `output/Fold_Results.csv`, and all predictions in `output/Predictions.csv`.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python experiment.py          # or: python run_notebook.py  (executes Experiment.ipynb)
```

The script verifies that train and test cycles and runs are disjoint and that the minimum train–test gap is at least 6 cycles. It also recomputes every metric from the saved predictions (`output/Verification.json`).

Independent re-run on 1 Dec 2026 with scikit-learn 1.9.1 and Python 3.13:

- The data checksum and all split indices matched the archive exactly. All logistic-regression predictions matched the archive exactly.
- Random-forest predictions changed slightly, as expected across scikit-learn versions. A 10-seed check shows that the RF results under grouped CV are stable: S1 0.743 ± 0.004, S2 0.874 ± 0.005, S3 0.850 ± 0.004, with S2 > S3 for every seed.
- On the single end-of-sequence split, RF results depend strongly on the seed: S2 0.654 ± 0.029, S3 0.720 ± 0.042. Treat that row as indicative only.

To reproduce the archived numbers exactly, pin `scikit-learn==1.8.0` as in `requirements.txt`.

## Layout

```
experiment.py          full pipeline: download and verification, features, splits, models, figures, checks
Experiment.ipynb       the same pipeline as a notebook, with outputs
run_notebook.py        runs the notebook headlessly
Results.csv            12 rows: 2 protocols × 2 models × 3 channel sets
data/Features.csv      mean/std features for all 2205 cycles (no labels)
output/                splits, predictions, per-fold results, parameters, environment, audit files, figures
docs/protocol_ru.md    analysis protocol fixed before model training (Russian)
```

## Limitations

- One test rig and one public dataset, with no independent measurement campaigns or timestamps.
- Grouping and purging reduce, but do not rule out, dependence between neighbouring cycles. The 5-cycle gap is a precaution, not an estimated decorrelation time.
- Two whole-cycle statistics per channel can miss switching transients. There are no significance tests and no probability calibration.

## License

The code in this repository is released under the MIT License (see `LICENSE`).
The underlying ZeMA dataset is licensed separately under CC BY 4.0 by its authors. The derived feature table and results in `data/` and `output/` are shared under the same CC BY 4.0 terms, and the dataset should be cited as listed in the Data section.
