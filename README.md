# Control-calibrated ECG analysis across affective-video transitions

This repository contains ECG feature-extraction, cardiovascular transition analysis, validation and figure-generation code for a secondary analysis of the Anxiety Dataset 2022. The analysis compares ECG-derived cardiovascular change at fixed video boundaries with change at matched within-video control time points.

The anxiety-labelled (A) and non-anxiety-labelled (NA) categories refer to the intended video categories, not continuously measured psychological states. All participants viewed the same video sequence, so transition direction cannot be separated from video content, sequence position or cumulative exposure.

## Repository structure

The structure below reflects the current code and results package. Some analysis scripts address several topics and are referenced from more than one analysis folder.

```text
.
├── README.md
├── ANALYSIS_GUIDE.md
│
├── src/
│   ├── analysis/
│   │   ├── ecg_transition_analysis_timing_v4.py
│   │   ├── ecg_transition_v4/                 # Original analysis package
│   │   ├── README_ANALYSIS.txt                # Original respiration documentation
│   │   ├── respiration_analysis.py            # Original-location copy
│   │   ├── Respiration_Analysis_Colab.ipynb   # Original-location copy
│   │   ├── participant_variability/
│   │   ├── boundary_position/
│   │   ├── matched_controls/
│   │   ├── feature_correlation/
│   │   ├── covariance_sensitivity/            # README points to shared script
│   │   ├── ecg_quality/                       # README points to shared script
│   │   ├── calibration_sensitivity/           # README points to shared script
│   │   ├── timing_analysis/
│   │   ├── statistical_reconciliation/        # README points to shared script
│   │   ├── respiration_sensitivity/
│   │   ├── respiratory_rsa_coupling/          # Revision: RSA and cardiorespiratory coupling
│   │   ├── feature_validity_tiers/            # Revision: feature-validity tiers T1-T5
│   │   ├── threshold_covariance_sensitivity/  # Revision: correlation threshold x covariance estimator
│   │   ├── signal_loss_sensitivity/           # Revision: signal-loss cleaning, A113 sensitivity, R-peak cross-check
│   │   ├── robust_participant_stats/          # Revision: robust participant-level statistics
│   │   └── whole_recording/                   # Revision: whole-recording drift and recovery
│   │
│   └── feature_engineering/
│       ├── build_master_csv.py
│       ├── config_example.py
│       ├── feature_extractor.py
│       ├── signal_quality.py
│       ├── utils.py
│       └── windowing.py
│
├── Results/
│   ├── Main_Figures/
│   ├── Supplementary Figures/
│   ├── participant_variability/
│   ├── boundary_position/
│   ├── matched_controls/
│   ├── feature_correlation/
│   ├── covariance_sensitivity/
│   ├── ecg_quality/
│   ├── calibration_sensitivity/
│   ├── timing_analysis/
│   ├── statistical_reconciliation/
│   ├── Respiration_sensitivity/
│   ├── respiratory_rsa_coupling/              # Revision outputs (strict / less_restrictive)
│   ├── feature_validity_tiers/                # Revision outputs
│   ├── threshold_covariance_sensitivity/      # Revision outputs
│   ├── signal_loss_sensitivity/               # Revision outputs
│   ├── robust_participant_stats/              # Revision outputs
│   └── whole_recording/                       # Revision outputs
│
├── scripts/
│   ├── generate_all_figures_standardized.py
│   ├── prepare_data_from_v4_zip.py
│   └── run_timing_v4.sh
│
├── environment/
│   ├── requirements-analysis.txt
│   └── requirements-feature-extraction.txt
│
├── validation/
│   ├── CODE_VALIDATION.md
│   ├── validate_installation.py
│   └── validate_population_timing.py
│
└── data/
    └── README.md
```

Each analysis folder under `src/analysis/` has a matching folder of outputs under `Results/`. Folder names are case-sensitive on many systems; the original respiration outputs are in `Results/Respiration_sensitivity/`. The original respiration script and notebook are also retained in `src/analysis/`, with copies in `src/analysis/respiration_sensitivity/`.

## Analyses

- **Primary ECG analysis:** participant-level A-to-NA minus NA-to-A differences in covariance-adjusted cardiovascular change magnitude, evaluated across 30-, 45- and 60-s windows.
- **Participant variability and boundary position:** participant-specific contrasts, boundary-position summaries and leave-one-boundary-out sensitivity analyses.
- **Matched controls and calibration:** real-boundary comparisons with stable-A and stable-NA control time points, descriptive participant-level distributions and calibration sensitivity checks.
- **Feature correlation and covariance sensitivity:** correlations among selected features and exploratory sensitivity to covariance and pre/post summary choices.
- **ECG quality:** RR-interval and window-quality summaries, including sensitivity to quality criteria.
- **Timing and simulation:** participant-pooled timing, candidate-position controls, overlap checks and summaries of simulated detection performance.
- **Statistical reconciliation:** checks of primary and representation-based contrasts. The separate exact sign-flip calculations are exploratory; the current manuscript reports Monte Carlo sign-flip results for the primary contrasts. Their P values and bootstrap intervals should not be substituted without explicitly updating the manuscript methods and tables.
- **Respiratory sensitivity:** exploratory adjustment for post-minus-pre respiratory-rate change using quality-screened respiratory recordings and saved ECG magnitudes. The 0.3 periodicity screen corresponds to the analysis in the current manuscript; an alternative screen is provided for comparison. The periodicity criterion was introduced after exploratory inspection, and the selected sample depends on the screen. The analysis does not establish that the cardiovascular contrast is independent of respiration.

- **Revision-round analyses:** exploratory sensitivity analyses added during peer review; none changes the primary analysis. See the table below.

### Revision-round scripts and the supplementary items they reproduce

| Script (`src/analysis/...`) | Outputs (`Results/...`) | Supplementary item |
|---|---|---|
| `respiratory_rsa_coupling/cardioresp_coupling_analysis.py` (+ `test_synthetic.py`) | `respiratory_rsa_coupling/{strict,less_restrictive}/` | RSA and cardiorespiratory coupling (Tables S36-S37, Figs S21-S22) |
| `feature_validity_tiers/feature_validity_tiers.py` | `feature_validity_tiers/` | Feature-validity tiers T1-T5 (Table S38) |
| `threshold_covariance_sensitivity/threshold_covariance_sensitivity.py` | `threshold_covariance_sensitivity/` | Correlation threshold x covariance estimator (Table S41) |
| `signal_loss_sensitivity/make_cleaned_master.py`, `recompute_primary_contrast.py` | `signal_loss_sensitivity/` | A113 signal-loss sensitivity (Table S42) |
| `signal_loss_sensitivity/rpeak_crosscheck.py` | `signal_loss_sensitivity/` (`rpeak_crosscheck.csv`, inspection worksheet and PDF) | R-peak cross-check against independent detectors |
| `robust_participant_stats/robust_participant_stats.py` | `robust_participant_stats/` | Robust participant-level statistics and Holm adjustment against stable-A (Tables S39-S40, Fig S23) |
| `whole_recording/whole_recording_analysis.py` | `whole_recording/` | Whole-recording drift and recovery (Tables S30-S35) |

Notes: the signal-loss recompute reproduces the cleaned primary contrasts (0.802 / 0.770 / 0.641 at 30 / 45 / 60 s). Sign-flip q values in the whole-recording output come from Monte Carlo resampling and can vary slightly between seeds; use `--n-resamples` to increase the number of resamples. Plotting code for the whole-recording trajectories (Figs S18-S20) is not included. The cleaned master feature file written by `make_cleaned_master.py` is large and row-level and is not part of the repository.

## Data and required inputs

The source recordings are available from the public [Anxiety Dataset 2022](https://figshare.com/articles/dataset/Anxiety_Dataset_2022/19875217). Raw participant MAT recordings, the master ECG/HRV feature table and the complete V4 results archive are not included in the organized package.

Different scripts require different inputs. In particular, the respiration script requires both the subject MAT ZIP and the saved V4 ECG results; the correlation and quality script also requires the master feature table. See [ANALYSIS_GUIDE.md](ANALYSIS_GUIDE.md) for the required paths and examples.

The revision-round scripts also use the master feature table and, for signal-loss cleaning and the R-peak cross-check, the raw MAT files. All of them take explicit command-line paths.

Some derived outputs contain pseudonymous participant identifiers, physiological values or example traces. Check dataset terms and applicable sharing requirements before making those files public.

## Installation

Python 3 is required; the original environment record lists Python 3.11.8. The revision scripts use NumPy, pandas, SciPy and Matplotlib. The original pipeline additionally uses packages such as scikit-learn, statsmodels, openpyxl, ruptures, NeuroKit2 and AntroPy. Install compatible versions in an isolated environment and record the versions used for a reproducible run.

The supplied `environment/requirements-analysis.txt` is a **version record**, rather than a standard pip requirements file; its entries should be converted to valid pip syntax and checked before using `pip install -r`. The feature-extraction requirements file contains package names. Refer to the environment files and [ANALYSIS_GUIDE.md](ANALYSIS_GUIDE.md) before running the code.

## Running the additional analyses

Run the examples from the repository root after replacing the input and output paths. These scripts reuse the saved V4 results and do not all refit the original ECG pipeline.

```bash
# Participant-level and boundary-position analyses
python src/analysis/participant_variability/participant_boundary_analysis.py \
  --input /path/to/Nature_Timing_Validated_Results_V4.zip \
  --output /path/to/participant_boundary_output

# Matched controls and calibration sensitivity
python src/analysis/matched_controls/matched_control_calibration_analysis.py \
  --input /path/to/Nature_Timing_Validated_Results_V4.zip \
  --output /path/to/matched_control_output

# Feature correlation, covariance sensitivity and ECG quality
python src/analysis/feature_correlation/feature_covariance_quality_analysis.py \
  --master /path/to/Master_ECG_HRV_Features.csv \
  --v4 /path/to/Nature_Timing_Validated_Results_V4.zip \
  --output /path/to/feature_quality_output

# Timing, overlap and exploratory exact sign-flip calculations
python src/analysis/timing_analysis/timing_overlap_statistics_analysis.py \
  --input /path/to/Nature_Timing_Validated_Results_V4.zip \
  --output /path/to/timing_output

# Respiratory sensitivity: periodicity screen used in the current manuscript
python src/analysis/respiration_sensitivity/respiration_analysis.py \
  --mat-zip /path/to/Data.zip \
  --v4 /path/to/Nature_Timing_Validated_Results_V4.zip \
  --output /path/to/respiration_output \
  --bootstrap 5000 --min-periodicity 0.3
```

The respiratory Colab notebook requires the user to set their Google Drive paths and make the Python script available in the selected folder. Additional plotting commands and the alternative respiratory quality-screen command are documented in [ANALYSIS_GUIDE.md](ANALYSIS_GUIDE.md).

Revision-round analyses:

```bash
# Signal-loss cleaning, then recomputation of the primary boundary magnitudes
python src/analysis/signal_loss_sensitivity/make_cleaned_master.py \
  --mat-dir /path/to/raw_mat_files --master /path/to/Master_ECG_HRV_Features.csv \
  --output /path/to/Master_ECG_HRV_Features_cleaned.csv
python src/analysis/signal_loss_sensitivity/recompute_primary_contrast.py \
  --repo-src src/analysis --master /path/to/Master_ECG_HRV_Features.csv \
  --intervals Results/signal_loss_sensitivity/signal_loss_intervals.csv \
  --output /path/to/signal_loss_output

# Robust participant-level statistics and Holm adjustment against stable-A controls
python src/analysis/robust_participant_stats/robust_participant_stats.py \
  --participant-means Results/participant_variability/analysis_output/participant_direction_means.csv \
  --magnitude-summary /path/to/magnitude_summary.csv \
  --output /path/to/robust_stats_output

# Whole-recording drift and recovery
python src/analysis/whole_recording/whole_recording_analysis.py \
  --master /path/to/Master_ECG_HRV_Features.csv --output /path/to/whole_recording_output
```

The remaining revision scripts (`respiratory_rsa_coupling`, `feature_validity_tiers`, `threshold_covariance_sensitivity`, `rpeak_crosscheck`) document their arguments in their headers.

## Interpretation

The direction-associated findings describe this fixed video sequence and are not independent confirmation in a separate cohort. Candidate timing centres are window-based estimates rather than instantaneous physiological events. Comparisons with stable-session controls help assess specificity but do not control every effect of changing video content; no comparison against stable-A controls remains significant after Holm correction. Respiratory rate captures only one aspect of breathing, and the respiratory sensitivity analysis is subject to rate-estimation and quality-selection uncertainty.

## Citation and contact

The dataset should be cited using its source publication. Add the manuscript citation and a repository release DOI when available.

- Swarubini P J, Khalifa University (swarubinipj@gmail.com)
- Mohamed Elgendi, Khalifa University (moe.elgendi@ku.ac.ae)
