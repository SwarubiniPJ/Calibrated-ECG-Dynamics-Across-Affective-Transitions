# Analysis guide

This package retains the original repository files and includes analysis scripts and previously generated outputs organized by topic. Scripts that address multiple topics are kept together rather than split, preserving their original calculations. Historical script comments and output defaults may still use earlier working names; use the explicit `--output` option in the commands below.

## Inputs and dependencies

The scripts require Python 3 and compatible versions of NumPy, pandas, SciPy and Matplotlib. The original pipeline has additional requirements; consult `environment/`. Record tested versions for your run. No raw MAT files, master feature CSV or complete V4 results bundle are supplied here. Obtain the source dataset from https://figshare.com/articles/dataset/Anxiety_Dataset_2022/19875217 and use the saved results and feature CSV from the manuscript run, subject to access and redistribution conditions. The supplementary calculations consume saved results; they do not all refit the ECG pipeline.

The examples below are run from the repository root. Replace the example input paths with your own. Some scripts require exact V4 files and directory layouts; refer to their `--help` and source.

## Participant variability and boundary position

`src/analysis/participant_variability/participant_boundary_analysis.py` calculates participant direction means, boundary-position summaries and omission analyses. It also produces plots. Additional independent plotting scripts are in the participant and boundary folders.

```bash
python src/analysis/participant_variability/participant_boundary_analysis.py --input /path/to/Nature_Timing_Validated_Results_V4.zip --output /path/to/participant_boundary_output
python src/analysis/participant_variability/plot_participant_differences.py --data /path/to/participant_boundary_output/participant_direction_means.csv --output /path/to/plots
python src/analysis/boundary_position/plot_boundary_magnitudes.py --data /path/to/participant_boundary_output/boundary_position_summary.csv --output /path/to/plots
python src/analysis/boundary_position/plot_balanced_sensitivity.py --data /path/to/participant_boundary_output/leave_one_boundary_out.csv --output /path/to/plots
```

## Matched controls and calibration sensitivity

`src/analysis/matched_controls/matched_control_calibration_analysis.py` produces matched-control comparisons, participant distributions and calibration sensitivity. Its `magnitude_distributions.csv` provides medians and quartiles corresponding to Supplementary Table S28, subject to checking against the final submitted manuscript.

```bash
python src/analysis/matched_controls/matched_control_calibration_analysis.py --input /path/to/Nature_Timing_Validated_Results_V4.zip --output /path/to/matched_control_output
python src/analysis/matched_controls/plot_control_magnitudes.py --data /path/to/matched_control_output/magnitude_by_participant.csv --output /path/to/plots
```

## Feature correlation, covariance sensitivity and ECG quality

`src/analysis/feature_correlation/feature_covariance_quality_analysis.py` reads the master features and saved V4 results. It generates the selected-feature correlation matrix, covariance and vector sensitivity outputs, and RR-quality summaries. The plotting script reads the combined output directory.

```bash
python src/analysis/feature_correlation/feature_covariance_quality_analysis.py --master /path/to/Master_ECG_HRV_Features.csv --v4 /path/to/Nature_Timing_Validated_Results_V4.zip --output /path/to/feature_output
python src/analysis/feature_correlation/plot_features_covariance.py --data-dir /path/to/feature_output --output /path/to/plots
```

## Timing, overlap, simulation summaries and statistical reconciliation

`src/analysis/timing_analysis/timing_overlap_statistics_analysis.py` processes saved timing and simulation outputs, evaluates overlap sensitivity, and performs a separate exact sign-flip calculation. Its regenerated bootstrap intervals and exact P values differ from the Monte Carlo values reported in the supplied main manuscript. Files labelled `canonical_*` and the LaTeX tables under `Results/statistical_reconciliation/exploratory_exact_signflip/` belong to this exploratory reanalysis; they are not final manuscript tables. Use the final manuscript tables for reported Monte Carlo results.

```bash
python src/analysis/timing_analysis/timing_overlap_statistics_analysis.py --input /path/to/Nature_Timing_Validated_Results_V4.zip --output /path/to/timing_output
python src/analysis/timing_analysis/plot_timing_power.py --data-dir /path/to/timing_output --output /path/to/plots
```

## Respiratory sensitivity

The code uses the recorded respiration signals in the subject MAT ZIP and the original V4 ECG analysis bundle. Two screens can be run. The 0.3 periodicity threshold was selected after exploratory inspection, and sample selection changes results; the alternative -1 setting disables that periodicity screen only. The code reuses saved ECG magnitudes and does not establish a causal or respiration-independent effect. The primary table included in the current manuscript is based on the 0.3 screen. The provided `Supplementary_Respiration_Table.tex` presents both screens and is an exploratory comparison, not the same layout as the current manuscript's Table S29.

```bash
python src/analysis/respiration_sensitivity/respiration_analysis.py --mat-zip /path/to/Data.zip --v4 /path/to/Nature_Timing_Validated_Results_V4.zip --output /path/to/periodicity_screen --bootstrap 5000 --min-periodicity 0.3
python src/analysis/respiration_sensitivity/respiration_analysis.py --mat-zip /path/to/Data.zip --v4 /path/to/Nature_Timing_Validated_Results_V4.zip --output /path/to/less_restrictive --bootstrap 5000 --min-periodicity -1
```

The Colab notebook uses a Google Drive folder and expects the Python script in that folder; edit paths as instructed in the notebook. See `src/analysis/respiration_sensitivity/README_ANALYSIS.txt` for detailed methods and limitations.

## Results and sharing

Complete originally generated output directories are kept under the relevant `analysis_output` folders so plotting scripts have the files they expect. Copies of topic-specific outputs are provided in the other analysis folders. `Results/respiration_sensitivity/` contains both quality screens. Outputs include pseudonymous participant IDs, derived physiological values and example traces; verify dataset terms, consent and local sharing requirements before publication. Check manuscript values, figure versions and reproducibility against final inputs before claiming complete replication.

Original code from the supplied repository is preserved, including original respiration files in `src/analysis/`; the organised respiration folder contains a copy of the same script for easier navigation. No third-party repository content has been independently verified.
