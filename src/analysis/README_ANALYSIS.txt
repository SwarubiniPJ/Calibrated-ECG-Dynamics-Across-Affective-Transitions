RESPIRATORY-RATE SENSITIVITY ANALYSIS — EXPLORATORY

The linked paper (doi:10.1007/s44163-026-02650-w) states a 0.04–0.4 Hz respiratory band-pass; its text does not state the filter family/order. Our implementation independently chooses a second-order Butterworth filter with forward-backward zero-phase processing separately by session. This is the same passband, not an assertion of identical filtering implementation. The 0.4 Hz upper edge attenuates faster breathing; results should not be interpreted as valid at higher breathing rates.

PRIMARY QUALITY SCREEN
Peak rate: 60/median inter-peak interval in each 30/45/60-second ECG window. Filtered waveform is subsampled to 10 Hz. Peak minimum spacing is 2.5 s; prominence 15% of the filtered signal 95th–5th percentile range. Require at least four peaks, 5–24 breaths/min, inter-peak-interval coefficient of variation <=0.5 and waveform autocorrelation >=0.3 at the estimated cycle lag. Average passing window rates within each side of each real boundary, requiring at least five passing windows on each side. Require each participant to have at least one usable boundary of each direction for the participant fixed-effect model. The autocorrelation threshold was added after exploratory inspection of a false-positive quality pass; it is not externally validated or prespecified. False passes, physiologically irregular breathing, movement artefacts, belt saturation and non-random missingness remain possible.

SECOND SCREEN
The folder less_restrictive removes only the autocorrelation condition (threshold -1) and retains the peak-count, rate and interval-CV rules. Both screens are informative, not ground truth. The adjusted findings and uncertainty are conditional on quality-selected subjects and boundaries. In particular, 45- and 60-s unadjusted same-sample contrasts change substantially with the screen, so do not attribute full-sample versus adjusted differences solely to respiration.

MODEL
Outcome is the saved primary reduced-feature Mahalanobis boundary magnitude. Weighted fixed-intercept regression includes direction and, in adjusted model, the boundary's post-minus-pre mean breathing-rate change. Boundary weights equal 1/(usable number for that participant and direction), so each person has equal total weight within each direction. Direction coefficient is conditional on the linear breathing-rate covariate, not a causal or total effect. Respiration may mediate the cardiovascular response. Rates and selection are treated as fixed during participant-cluster bootstrap; 5,000 bootstrap resamples give unadjusted percentile 95% intervals, not multiplicity-adjusted P values. Confidence intervals for adjustment differences do not establish equivalence.

CHECKS
The alternative trough method uses only windows passing both peak and trough checks; spectral method uses the same primary screen, so method agreement is not independent validation and windows overlap. QC plots show examples, not every trace. ECG alignment verifies standard deviation of one window per participant/session/window length against saved features, not synchronization markers or every sample. Figure examples include visible unusual traces; clinical-grade reliability is not claimed.

RUN LOCALLY OR IN COLAB
python respiration_analysis.py --mat-zip /path/Data.zip --v4 /path/Nature_Timing_Validated_Results_V4.zip --output results --bootstrap 5000 --min-periodicity 0.3
python respiration_analysis.py --mat-zip /path/Data.zip --v4 /path/Nature_Timing_Validated_Results_V4.zip --output less_restrictive --bootstrap 5000 --min-periodicity -1
The V4 argument may be the original zip or its extracted folder. Do not modify input files. Numpy, pandas, scipy and matplotlib are required. Colab guide is included.

FILES
contrast_results.csv: baseline, respiratory-adjusted and alternate-rate estimates; sample sizes, bootstrap CIs and differences.
quality_summary.csv: boundary and participant selection.
analysis_boundary_data.csv: matched model observations.
boundary_side_quality.csv, all_boundary_quality.csv, window_level_respiration.csv: quality and rate details.
ecg_alignment_audit.csv: verification against saved ECG features.
spectral_comparison.csv: descriptive spectral comparison; overlapping windows are dependent.
leave_one_participant_out.csv: refits of the direction contrast with each participant omitted.
QC_respiratory_trace_examples.pdf: selected example windows, including failed and passing cases.
screen_comparison.csv and Supplementary_Respiration_Table.tex: side-by-side selected-screen summary.

No raw MAT input or original V4 zip is bundled.
