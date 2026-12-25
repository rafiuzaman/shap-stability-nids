# SHAP stability of network intrusion detectors

Code and per-seed results for the paper

> R. U. Zaman, G. R. Patil, M. A. Raheem, M. S. Khan, G. Suhasini, S. H. Begum and K. U. R. Khan,
> "SHAP Explanations of Network Intrusion Detectors Change with Retraining, Model Choice and Traffic Shift:
> Diagnosis and a Consensus Remedy," submitted to the Jordanian Journal of Computers and Information Technology (JJCIT), 2026.

The study trains four tree-based detectors (decision tree, random forest, XGBoost, LightGBM) on NSL-KDD,
UNSW-NB15 and CICIDS2017 (binary task) with ten retraining seeds, explains them with exact TreeSHAP, and measures
how much the explanations change with retraining, with the model family and with the traffic. The revision adds
interventional TreeSHAP, permutation importance, further hyperparameter settings, twenty new seeds, controls for
accuracy and class shares, a time-based split of CICIDS2017 and random-ranking controls.

## Contents

| Folder | What it holds |
|---|---|
| `code/experiment/P12_run_v2.0.py` | Main experiment: data preparation, training, TreeSHAP, per-seed results |
| `code/analysis/` | Aggregation, bootstrap and figure scripts for the tables and figures of the paper; they read and write inside this repository |
| `code/revision/` | Scripts of the additional analyses (Section 3.6 and Appendix A of the paper) |
| `figures/` | Figures 1 to 5 of the paper, drawn by `code/analysis/figs.py` |
| `results/main_seeds_42-51/` | Main experiment, one folder per seed (see below), the log of the run and `summary/` |
| `results/new_seeds_52-71/` | The unchanged experiment with seeds 52-71 (see the note on machines below) |
| `results/tables/` | Aggregated values behind the tables and figures |
| `results/revision/` | Results of the additional analyses (see below) |

### `results/main_seeds_42-51/`

Each of the ten folders `seed_42` to `seed_51` holds 16 files:

- `performance.csv`: accuracy and F1 of the four detectors on the held-out partition of every dataset and on the official
  test file of NSL-KDD and UNSW-NB15 (Table 4)
- `timing.csv`: training and TreeSHAP time (Section 5.3)
- `global_importance.csv`: mean absolute SHAP value of every feature on samples A, B and T (Tables 5 to 7, 9 and 11)
- `local_<dataset>_<detector>.npz` (12 files): SHAP values of the 2,000 records of sample A (Table 10)
- `DONE.json`: marker written when the seed is finished

Releases v1.0.0 and v1.0.1 were incomplete here: they held `global_importance.csv` for every seed but only one of the 120
`local_*.npz` files and no `performance.csv`, `timing.csv` or `DONE.json`. The complete folders were added in v1.1.0.

### `results/new_seeds_52-71/`

- `cloud_NSL-KDD_UNSW-NB15/`: the same files per seed for NSL-KDD and UNSW-NB15
- `vmlp_all_datasets/`: a second run with all three datasets on another machine; the paper uses its CICIDS2017 part. Only the
  performance, timing and global importance were kept, so the per-record SHAP values of CICIDS2017 are not available for these
  seeds. The paper does not use them.

### `results/revision/`

| Folder | Content |
|---|---|
| `out1` | Split-half and seed-count checks of z5, random-ranking control, correlation of near-tied features |
| `out4` | Interventional TreeSHAP and the shift controls with the official test files as distributed |
| `extra_v1` | Permutation importance, further hyperparameter settings, seed blocks 42-51, 52-61 and 62-71 |
| `days_v1` | Time-based split of CICIDS2017 |
| `rerun` | Arrays behind `out4`: per-record path-dependent and interventional (probability scale) SHAP values and predictions, seeds 42-51 |
| `rerun_raw` | Interventional SHAP values of XGBoost and LightGBM on the log-odds scale, seeds 42-51 |
| `time_split_raw` | The same for the time-based split (path-dependent only) |
| `perm_hparam_raw` | Global importance per seed for permutation importance and the further settings |
| `audit_v1` | Overlap between the training and the evaluation partitions and SHA-256 checksums of all partitions and source files |
| `clean_test_v1` | Held-out versus test comparison without the test rows that occur in the training or in the held-out partition (664 rows of NSL-KDD, 1,304 of UNSW-NB15 and 6,034 of the time-based split), with its arrays in `raw/` |
| `check_v1` | Every printed number of Tables 4 to 11, A1 and A2 and the numbers of the running text next to the value recomputed from the deposit |

Trained models are not deposited; every script rebuilds them from the seed. The only data records in the deposit are the
2,000-record evaluation samples and the 100-record backgrounds in the `meta_*.npz` files.

### Which file each confidence interval comes from

- Tables 5 and 7, Figure 2 and Sections 4.2 and 4.4: `results/tables/bootstrap.csv` (`code/analysis/boot.py`)
- Table 8: `results/tables/robust_table.csv` (`code/revision/p12_rev_table8.py`), which uses the same bootstrap, so that its rows
  "Path TreeSHAP (main)" equal the rows `within-cross, rbo` of `bootstrap.csv`

The gap intervals in `results/revision/out4/r12_summary.csv` and `results/revision/extra_v1/extra_report.txt` are kept as
written during the first revision. They resample only the between-family part and are no longer used in the paper.

## Data

The datasets are not redistributed here. Download them from their providers:

- NSL-KDD: https://www.unb.ca/cic/datasets/nsl.html (KDDTrain+ and KDDTest+)
- UNSW-NB15: https://research.unsw.edu.au/projects/unsw-nb15-dataset (training and testing set CSV files)
- CICIDS2017, cleaned release used for the main experiment:
  https://www.kaggle.com/datasets/ericanacletoribeiro/cicids2017-cleaned-and-preprocessed (`cicids2017_cleaned.csv`)
- CICIDS2017 daily files for the time-based split: https://www.unb.ca/cic/datasets/ids-2017.html (MachineLearningCSV)

`P12_run_v2.0.py --papers-dir DIR` expects `DIR/Paper6/` (NSL-KDD and UNSW-NB15 files) and
`DIR/Paper7/cicids2017_cleaned.csv`; see the top of the script for the exact file names.

## Running

```
pip install -r requirements.txt
python code/experiment/P12_run_v2.0.py --papers-dir DIR --seeds 42 43 44 45 46 47 48 49 50 51
```

The full main experiment took 126 minutes on a two-core virtual machine. The deposit reproduces the analysis from the per-seed
results, but not this training run, because the datasets and the trained models are not included: to repeat the training, obtain
the datasets from their providers and run the command above. The first lines of each
revision script describe what it computes and show its arguments.

The tables and figures are rebuilt from the deposited results, without the datasets, by the commands below (Linux or macOS shell).
They reproduce the CSV files that they write exactly; the figures can differ in rendering with the matplotlib version.

```
python code/analysis/agg.py && python code/analysis/agg2.py && python code/analysis/boot.py && python code/analysis/figs.py
python code/revision/p12_rev_table8.py . results/tables/robust_table.csv
R=results/revision; E=code/experiment/P12_run_v2.0.py
python code/revision/p12_rev_r12_r21.py $E $R/rerun $R/out4 NSL-KDD UNSW-NB15 CICIDS2017
python code/revision/p12_rev_r12_r21.py $E $R/time_split_raw $R/days_v1 CICIDS2017-days
python code/revision/p12_rev_clean_analysis.py $E $R/clean_test_v1/raw results/main_seeds_42-51 $R/clean_test_v1 --arrays $R/rerun $R/time_split_raw
python code/revision/p12_rev_extra_analysis.py $E results/main_seeds_42-51 $R/extra_v1 --extra $R/perm_hparam_raw --seeds results/new_seeds_52-71/cloud_NSL-KDD_UNSW-NB15 results/new_seeds_52-71/vmlp_all_datasets
python code/revision/p12_rev_analysis.py results/main_seeds_42-51 $R/out1
```

The numbers printed in the paper are compared with the deposited files by

```
python code/revision/p12_rev_check_numbers.py
```

which recomputes the agreement measures, the boundary gap and the consensus with its own code, writes `check_tables.csv` and
`check_text.csv` to `results/revision/check_v1/` and prints the number of mismatches (0 for the paper as revised).

## Reproducibility notes

- Seeds: 42-51 for the main experiment and 52-71 for the out-of-sample checks. The data split itself uses a fixed seed.
- Software: Python 3, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.54.1 (see `requirements.txt`).
- LightGBM sums histograms in parallel, so its importances depend slightly on the number of threads. Seeds 52-71 were
  run on a two-core and on an eight-core machine: DT, RF and XGBoost gave identical results, LightGBM differed slightly
  (all top-5 sets identical). The paper uses the two-core run for NSL-KDD and UNSW-NB15 and the eight-core run for
  CICIDS2017 (`results/revision/extra_v1/NOTE_cross_machine.txt`).

- Data partitions: the SHA-256 checksums in `results/revision/audit_v1/checksums_*.csv` are printed in Appendix A of the paper and
  can be recomputed with `code/revision/p12_rev_audit.py`; its header defines what is hashed.

## License

The whole deposit, code and results, is released under the MIT License (see `LICENSE`).
