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
| `code/analysis/` | Aggregation, bootstrap and figure scripts for the tables and figures of the paper |
| `code/revision/` | Scripts of the additional analyses (Section 3.6 of the revised paper) |
| `results/main_seeds_42-51/` | Per-seed results of the main experiment (global importance, performance, timing, per-record SHAP) |
| `results/new_seeds_52-71/` | The unchanged experiment with seeds 52-71 (see the note on machines below) |
| `results/tables/` | Aggregated values behind the tables and figures |
| `results/revision/` | Results of the additional analyses: `out1` (split-half and seed-count checks, random-ranking control, correlation of near-tied features), `out4` (interventional TreeSHAP and the shift controls), `days_v1` (time-based split of CICIDS2017), `extra_v1` (permutation importance, hyperparameter settings, seed blocks), and the raw arrays they use |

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

The full main experiment took 126 minutes on a two-core virtual machine. Each revision script prints its usage
when run without arguments; the first lines of each script describe what it computes.

## Reproducibility notes

- Seeds: 42-51 for the main experiment and 52-71 for the out-of-sample checks. The data split itself uses a fixed seed.
- Software: Python 3, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.54.1 (see `requirements.txt`).
- LightGBM sums histograms in parallel, so its importances depend slightly on the number of threads. Seeds 52-71 were
  run on a two-core and on an eight-core machine: DT, RF and XGBoost gave identical results, LightGBM differed slightly
  (all top-5 sets identical). The paper uses the two-core run for NSL-KDD and UNSW-NB15 and the eight-core run for
  CICIDS2017 (`results/revision/extra_v1/NOTE_cross_machine.txt`).

## Licence

Code: MIT licence (see `LICENSE`). Results: CC BY 4.0.
