# PX4 telemetry detection analysis

This repository contains offline analyses of network traffic and flight telemetry from PX4 software-in-the-loop (SITL) experiments, together with a segment-grouped analysis of an external UAV dataset.

| Location | Contents |
| --- | --- |
| `study1_paired_tpr.py`, `study2_heldout_far.py` | Paired Study I true-positive rates and Study II held-out false-alarm rates. Both programs read an aggregate JSON file and write to standard output. |
| `scripts/` | Two Study IV evaluations, calibration and sensitivity analyses for Studies I–III, and the external dataset analysis. |
| `data/` | Study IV feature arrays for 8,100 two-second windows and a summary of 108 flights in 12 batches. |
| `results/` | Eight reference JSON files and SHA-256 checksums for the data and results. The Study IV [30, 130) s reference supplies the sensitivity comparison. The Study II A11 seven-model JSON is an archived result. |

## Reproduce Study IV

Run the commands from the repository root. The three-model analysis was checked with Python 3.13.9 and the following packages. Installing them in a dedicated Python environment is sufficient for this analysis.

```sh
python -m pip install numpy==2.3.5 scipy==1.16.3 scikit-learn==1.7.2
shasum -a 256 -c results/SHA256SUMS.txt
python scripts/analyze_clean_s4_active120.py \
  --features data/study4_features.npz \
  --summary data/confirm_run_summary.json \
  --frozen-results results/clean_study4_results.json \
  --output reproduced/clean_study4_active120_results.json
```

The analysis fits logistic regression, histogram gradient boosting and random forests on the active interval [30, 120) s. Each flight contributes 45 windows. The output includes leave-one-batch-out estimates, cross-wind transfer, paired batch bootstraps, flight-level alarms and the comparison with [30, 130) s.

New output uses `operational_budget` for the archived operational section. Its `telemetry_footprint.raw_sizes_available` flag is false when only the bundled inputs are used. Adding `--raw-dir inputs/study4` to the command measures the nine size and bandwidth statistics from the original captures. Single-window inference times are measured on the executing machine.

The separate seven-model analysis uses four grouped inner folds and includes LightGBM and XGBoost. The archived XGBoost configuration uses CUDA. Run this command on a CUDA-capable machine with a compatible XGBoost installation.

```sh
python -m pip install lightgbm xgboost
python scripts/colab_multimodel_s4_active120.py \
  --features data/study4_features.npz \
  --output reproduced/colab_multimodel_s4_active120.json
```

## Other analyses

The multi-GB raw PX4 SITL PCAP and ULog captures are omitted from Git and are available from the corresponding author upon reasonable request. The commands below assume the additional study inputs have been placed under `inputs/`. The Study II diagnostic reads only `s2_net`, `s2_phys`, `s2_ulog`, `s2_y`, `s2_batch`, `s2_arm`, `s2_cond` and `s2_widx` from its NPZ. For Study III, retain the original `batch*/f*/` layout with labels, timing records, PCAP and ULog files.

```sh
python study1_paired_tpr.py inputs/study1/replication_results.json
python study2_heldout_far.py inputs/study2/results_v5.json
python scripts/diag_study1_calib.py --features inputs/study1/features_w2.npz \
  --reference inputs/study1/replication_results.json --output reproduced/study1_calib_audit.json
python scripts/diag_study2_active120.py --features inputs/study2/study2_features.npz \
  --output reproduced/study2_active120_audit.json
python -m pip install pyulog pymavlink
python scripts/diag_study3_dose_response.py --s3-dir inputs/study3 \
  --output reproduced/study3_dose_response_audit.json
```

For the external analysis, obtain `Dataset_T-ITS.csv` directly from the authors and place it under `inputs/hassler/`. This repository includes the analysis code and aggregate results only. [Hassler et al. dataset repository](https://github.com/uamughal/UAVs-Dataset-Under-Normal-and-Cyberattacks)

```sh
python -m pip install pandas==2.3.3 lightgbm xgboost
python scripts/diag_external_hassler_seggroup.py --hassler-dir inputs/hassler \
  --output reproduced/external_hassler_seggroup_audit.json
```
