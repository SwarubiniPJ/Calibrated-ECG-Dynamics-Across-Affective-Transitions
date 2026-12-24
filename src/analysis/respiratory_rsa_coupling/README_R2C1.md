# Reviewer 2, comment 1: RSA / cardiorespiratory-coupling sensitivity analysis

## Run (twice: once per breathing-quality screen)
```
pip install neurokit2 scipy pandas matplotlib      # same stack as before
python cardioresp_coupling_analysis.py --mat-zip Data.zip --resp-results Respiration_Analysis_Code_and_Results/results          --output R2C1_strict           --master-csv Master_ECG_HRV_Features.csv
python cardioresp_coupling_analysis.py --mat-zip Data.zip --resp-results Respiration_Analysis_Code_and_Results/less_restrictive --output R2C1_less_restrictive --master-csv Master_ECG_HRV_Features.csv
```
Smoke test first: add `--limit-subjects 2 --bootstrap 200`. `--master-csv` is optional (cross-checks RR handling).

## Send back
From each output folder: validation_checks.csv, quality_flow.csv, model_contrasts.csv, model_coefficients.csv,
delta_measures_direction.csv, delta_measures_by_direction.csv, window_status_counts.csv, forest_plot.png.

## Decided BEFORE seeing results
Primary adjusted model = M8 (breathing rate + depth proxy + RSA amplitude). Everything else = robustness. Report all models; do not pick by outcome.

## What the numbers can and cannot mean
- RSA is computed from the same RR series as RMSSD/pNN50 in the outcome, so adjustment is partly mechanical. `rmssd_resp_fraction` quantifies this.
- Belt amplitude is an uncalibrated depth proxy; measurement noise in covariates under-adjusts.
- Check `direction_vif`: if >5 the adjusted estimate is weakly identified; if >50/inf it is meaningless.
- 14-18 participants: percentile cluster bootstrap is optimistic. All CIs unadjusted, exploratory.
