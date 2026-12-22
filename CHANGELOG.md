# Changes

## v1.1.0

- `results/main_seeds_42-51/`: added the files missing from the earlier releases (performance, timing and the per-record SHAP values
  of every detector and dataset for seeds 42-51). The files that were already there did not change.
- `results/revision/rerun/` and `rerun_raw/`: added the arrays behind the interventional TreeSHAP analysis and the shift controls.
- `code/revision/p12_rev_audit.py`, `results/revision/audit_v1/`: overlap between the training and the evaluation partitions, and
  SHA-256 checksums of the partitions and source files.
- `code/revision/p12_rev_clean_test.py`, `p12_rev_clean_analysis.py`, `results/revision/clean_test_v1/`: the held-out versus test
  comparison without the overlapping test rows.
- `code/revision/p12_rev_table8.py`, `results/tables/robust_table.csv`: every interval of Table 8 now comes from the bootstrap of
  `code/analysis/boot.py`. The previous intervals resampled only the between-family part.
- `code/analysis/`: the scripts read and write inside the repository instead of the authors' folders; the results are unchanged.
- `figures/`: Figures 1 to 5 of the paper.
- One license for the whole deposit (MIT); description and keywords added for the archived record (`.zenodo.json`).

## v1.0.1

- Near-tie correlation for CICIDS2017.

## v1.0.0

- Code and results of the first revision.
