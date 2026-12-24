#!/usr/bin/env python3
"""
Respiratory-sinus-arrhythmia (RSA) and cardiorespiratory-coupling sensitivity analysis
for the A-to-NA minus NA-to-A cardiovascular change-magnitude contrast.

Purpose (Reviewer 2, comment 1)
    Extends the exploratory breathing-rate sensitivity analysis (respiration_analysis.py) with
    standard respiratory-cardiac measures computed in the SAME ECG windows:
        * RSA amplitude (respiratory-phase harmonic regression of RR intervals)
        * RSA peak-to-valley (classical per-breath max-min RR; Grossman & Taylor 1990)
        * RSA gain (RSA amplitude per unit belt excursion = RSA relative to breathing depth proxy)
        * cardiorespiratory coupling strength (adjusted partial R^2 of RR on respiratory phase)
        * RR-respiration lagged cross-correlation (method that does not depend on breath detection)
        * RMSSD before/after removing the respiratory harmonic from RR (how much of RMSSD is RSA)
    and then asks two questions, both exploratory:
        A. Do these measures themselves change differently at A-to-NA vs NA-to-A boundaries?
        B. Does the Mahalanobis-magnitude direction contrast change when post-minus-pre changes in
           these measures are added to the same participant-fixed-effects model?

Inputs (nothing is modified)
    --mat-zip       Original Anxiety Dataset 2022 Data.zip (A101.mat ... ), same file used before.
    --resp-results  Folder written by respiration_analysis.py containing
                    window_level_respiration.csv and all_boundary_quality.csv.
                    Use  results/  (periodicity screen)  and  less_restrictive/  in two separate runs.
    --master-csv    (optional) Master_ECG_HRV_Features.csv, used only to verify that the R-peak/RR
                    handling here reproduces the main pipeline (Num_RR_Raw, RR_CorrectedPercent).

Outputs (in --output)
    window_level_cardioresp.csv, boundary_cardioresp.csv, quality_flow.csv, validation_checks.csv,
    delta_measures_direction.csv, delta_measures_by_direction.csv, model_contrasts.csv,
    model_coefficients.csv, leave_one_participant_out.csv, forest_plot.(pdf|png),
    QC_rsa_examples.pdf, analysis_settings.json
"""
import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.signal import detrend as sp_detrend
from scipy.stats import spearmanr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    import neurokit2 as nk
except ImportError as exc:  # pragma: no cover
    raise SystemExit("neurokit2 is required (pip install neurokit2); the main pipeline uses it too.") from exc

# --------------------------------------------------------------------------------------------
# Constants that mirror the existing pipeline (manuscript Sections 2.2-2.3, respiration_analysis.py)
# --------------------------------------------------------------------------------------------
FS = 500
SESSION_DURATIONS_S = np.array([196, 119, 218, 97, 317, 231, 882, 420])
SESSION_OFFSETS = np.r_[0, np.cumsum(SESSION_DURATIONS_S[:-1])] * FS
RESP_BAND = (0.04, 0.4)  # Hz, same passband as the Reviewer-1 analysis
ECG_BAND = (0.5, 20.0)
RESP_FS = 10  # filtered respiration is sub-sampled to 10 Hz (every 50th sample), as before
PEAK_MIN_DISTANCE = int(np.ceil(10 * 60 / 24))  # 24 breaths/min maximum, in 10-Hz samples
PEAK_PROMINENCE = 0.15  # fraction of the 5th-95th percentile range
MIN_RESP_PEAKS = 4
RR_MIN_MS, RR_MAX_MS, HAMPEL_HALF, HAMPEL_SIGMA, MAX_RR_CORRECTED_PCT = 300.0, 2000.0, 5, 3.0, 20.0
MIN_BEATS_IN_RESP_SPAN = 16  # RR intervals needed for the 4-parameter harmonic regression
MIN_CYCLES_PV = 3
MIN_BEATS_PER_CYCLE_PV = 3
MIN_WINDOWS_PER_SIDE = 5  # same rule as the breathing-rate analysis
XCORR_MAX_LAG_S = 3.0

# --------------------------------------------------------------------------------------------
# RR cleaning (verbatim logic from src/feature_engineering/signal_quality.py)
# --------------------------------------------------------------------------------------------


def _hampel_mask(values, half_window, n_sigma):
    mask = np.zeros(values.size, dtype=bool)
    for i in range(values.size):
        if not np.isfinite(values[i]):
            continue
        left, right = max(0, i - half_window), min(values.size, i + half_window + 1)
        local = values[left:right]
        local = local[np.isfinite(local)]
        if local.size < 3:
            continue
        med = np.median(local)
        mad = np.median(np.abs(local - med))
        if mad <= 0 or not np.isfinite(mad):
            continue
        if abs(values[i] - med) > n_sigma * 1.4826 * mad:
            mask[i] = True
    return mask


def clean_rr_intervals(rr_ms):
    rr = np.asarray(rr_ms, float).reshape(-1)
    n = rr.size
    if n == 0:
        return rr.copy(), 0.0
    invalid = ~np.isfinite(rr) | (rr < RR_MIN_MS) | (rr > RR_MAX_MS)
    work = rr.copy()
    work[invalid] = np.nan
    corr = invalid | _hampel_mask(work, HAMPEL_HALF, HAMPEL_SIGMA)
    work[corr] = np.nan
    ok = np.flatnonzero(np.isfinite(work))
    if ok.size >= 2:
        cleaned = np.interp(np.arange(n), ok, work[ok])
    elif ok.size == 1:
        cleaned = np.full(n, work[ok[0]])
    else:
        cleaned = np.full(n, np.nan)
    return cleaned, 100.0 * corr.sum() / max(n, 1)


# --------------------------------------------------------------------------------------------
# Per-window respiratory-cardiac measures
# --------------------------------------------------------------------------------------------
METRIC_COLUMNS = [
    "resp_rate_bpm", "resp_interval_cv", "belt_amp", "mean_hr_bpm", "rr_corrected_pct", "n_rr_in_span", "n_cycles",
    "rsa_amp_ms", "rsa_pv_ms", "rsa_gain", "crc_r2adj", "crc_xcorr", "rmssd_ms", "rmssd_resid_ms", "rmssd_resp_fraction",
]


def _nan_metrics():
    return {k: np.nan for k in METRIC_COLUMNS}


def window_metrics(v, beat_samples, keep_trace=False):
    """v: filtered respiration at 10 Hz for one ECG window.  beat_samples: R-peak sample indices
    (500 Hz) relative to the window start.  Returns (dict, status[, trace])."""
    m = _nan_metrics()
    trace = None
    amp = np.percentile(v, 95) - np.percentile(v, 5)
    if not np.isfinite(amp) or amp < 1e-8:
        return m, "flat_resp", trace
    peaks, _ = find_peaks(v, distance=PEAK_MIN_DISTANCE, prominence=PEAK_PROMINENCE * amp)
    if len(peaks) < MIN_RESP_PEAKS:
        return m, "fewer_than_four_resp_peaks", trace
    ipi = np.diff(peaks) / RESP_FS
    m["resp_rate_bpm"] = 60.0 / np.median(ipi)
    m["resp_interval_cv"] = np.std(ipi) / np.mean(ipi)
    m["belt_amp"] = amp / 2.0
    m["n_cycles"] = len(peaks) - 1

    if len(beat_samples) < 5:
        return m, "too_few_rpeaks", trace
    tb = np.asarray(beat_samples, float) / FS
    rr, pct = clean_rr_intervals(np.diff(tb) * 1000.0)
    m["rr_corrected_pct"] = pct
    if pct > MAX_RR_CORRECTED_PCT or not np.all(np.isfinite(rr)):
        return m, "rr_corrected_over_20pct", trace
    m["mean_hr_bpm"] = 60000.0 / np.mean(rr)
    tm = 0.5 * (tb[:-1] + tb[1:])  # time-stamp each RR at the interval mid-point
    tp = peaks / RESP_FS
    inside = (tm >= tp[0]) & (tm < tp[-1])
    m["n_rr_in_span"] = int(inside.sum())
    if inside.sum() < MIN_BEATS_IN_RESP_SPAN:
        return m, "too_few_rr_in_resp_span", trace

    # ---- respiratory phase (piece-wise linear between successive breath peaks) -----------------
    t_in, y = tm[inside], rr[inside]
    k = np.searchsorted(tp, t_in, side="right") - 1
    phase = 2 * np.pi * (k + (t_in - tp[k]) / (tp[k + 1] - tp[k]))

    # ---- harmonic regression: RR = a + b*t + c*cos(phase) + d*sin(phase) -----------------------
    n = y.size
    tc = t_in - t_in.mean()
    X_trend = np.column_stack([np.ones(n), tc])
    X_full = np.column_stack([X_trend, np.cos(phase), np.sin(phase)])
    beta, *_ = np.linalg.lstsq(X_full, y, rcond=None)
    sse_full = float(np.sum((y - X_full @ beta) ** 2))
    b0, *_ = np.linalg.lstsq(X_trend, y, rcond=None)
    sse_trend = float(np.sum((y - X_trend @ b0) ** 2))
    amp_rsa = float(np.hypot(beta[2], beta[3]))
    m["rsa_amp_ms"] = amp_rsa
    m["rsa_gain"] = amp_rsa / m["belt_amp"]
    if sse_trend > 0:
        m["crc_r2adj"] = 1.0 - (sse_full / (n - 4)) / (sse_trend / (n - 2))
    y_res = y - (beta[2] * np.cos(phase) + beta[3] * np.sin(phase))
    m["rmssd_ms"] = float(np.sqrt(np.mean(np.diff(y) ** 2)))
    m["rmssd_resid_ms"] = float(np.sqrt(np.mean(np.diff(y_res) ** 2)))
    if m["rmssd_ms"] > 0:
        m["rmssd_resp_fraction"] = 1.0 - (m["rmssd_resid_ms"] / m["rmssd_ms"]) ** 2

    # ---- classical peak-to-valley RSA (per breath cycle, median over cycles) --------------------
    pv = []
    for i in range(len(tp) - 1):
        sel = (tm >= tp[i]) & (tm < tp[i + 1])
        if sel.sum() >= MIN_BEATS_PER_CYCLE_PV:
            pv.append(rr[sel].max() - rr[sel].min())
    if len(pv) >= MIN_CYCLES_PV:
        m["rsa_pv_ms"] = float(np.median(pv))

    # ---- lagged cross-correlation between 4-Hz RR tachogram and respiration --------------------
    t0, t1 = t_in[0], t_in[-1]
    if t1 - t0 >= 20:
        grid = np.arange(t0, t1, 0.25)
        x = sp_detrend(np.interp(grid, tm, rr))
        x = sosfiltfilt(butter(2, 0.4, fs=4, btype="low", output="sos"), x)
        r = sp_detrend(np.interp(grid, np.arange(len(v)) / RESP_FS, v))
        best = 0.0
        for lag in range(-int(XCORR_MAX_LAG_S * 4), int(XCORR_MAX_LAG_S * 4) + 1):
            a, b = (x[lag:], r[: len(r) - lag]) if lag >= 0 else (x[:lag], r[-lag:])
            if len(a) >= 40 and np.std(a) > 0 and np.std(b) > 0:
                best = max(best, abs(np.corrcoef(a, b)[0, 1]))
        m["crc_xcorr"] = best

    if keep_trace:
        trace = dict(t_rr=t_in, rr=y, fit=X_full @ beta, v=v, peaks=peaks, status="ok")
    return m, "ok", trace


# --------------------------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------------------------


def read_mat(zf, name):
    d = loadmat(io.BytesIO(zf.read(name)))
    labels = [str(s).strip() for s in np.ravel(d["labels"])]
    if float(np.ravel(d["isi"])[0]) != 2 or "Respiration" not in labels:
        raise ValueError(f"Unexpected sampling/channels in {name}: {labels}")
    x = d["data"]
    ecg_ix = next(i for i, s in enumerate(labels) if "ECG" in s.upper())
    return x[:, labels.index("Respiration")].astype(float), x[:, ecg_ix].astype(float)


def locate_mat_files(zf):
    files = {}
    for n in zf.namelist():
        mm = re.search(r"(A\d{3})\.mat$", n)
        if mm and not n.startswith("__MACOSX/"):
            if mm.group(1) in files:
                raise ValueError("duplicate MAT file for " + mm.group(1))
            files[mm.group(1)] = n
    return files


def process_subject(subject, raw_resp, raw_ecg, windows, qc_budget):
    """windows: DataFrame of unique windows for this subject (Session, Window_sec, StartTime_sec, EndTime_sec)."""
    resp_sos = butter(2, RESP_BAND, fs=FS, btype="bandpass", output="sos")
    ecg_sos = butter(2, ECG_BAND, fs=FS, btype="bandpass", output="sos")
    ecg = raw_ecg.copy()
    bad = ~np.isfinite(ecg)
    if bad.any():  # pipeline reports 0 % non-finite samples; kept only as a safety net
        ecg[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), ecg[~bad])
    ecg_f = sosfiltfilt(ecg_sos, ecg)

    resp_f = np.full(len(raw_resp), np.nan)
    session_peaks = {}
    for j, dur in enumerate(SESSION_DURATIONS_S):
        lo, hi = int(SESSION_OFFSETS[j]), min(int(SESSION_OFFSETS[j]) + int(dur * FS), len(raw_resp))
        seg = raw_resp[lo:hi]
        if len(seg) > 100 and np.isfinite(seg).all():
            resp_f[lo:hi] = sosfiltfilt(resp_sos, seg)
        eseg = ecg_f[lo:hi]
        try:  # R-peaks detected once per complete session, as in the main pipeline
            _, info = nk.ecg_peaks(eseg, sampling_rate=FS, method="neurokit", correct_artifacts=True)
            pk = np.unique(np.asarray(info["ECG_R_Peaks"], dtype=int))
            session_peaks[j + 1] = pk[(pk >= 0) & (pk < len(eseg))]
        except Exception as exc:  # noqa: BLE001
            print(f"  WARNING {subject} session {j + 1}: R-peak detection failed ({exc})")
            session_peaks[j + 1] = np.array([], dtype=int)

    rows, examples = [], []
    for w in windows.itertuples(index=False):
        s = int(w.Session)
        lo = int(SESSION_OFFSETS[s - 1]) + int(round(w.StartTime_sec * FS))
        hi = int(SESSION_OFFSETS[s - 1]) + int(round(w.EndTime_sec * FS))
        v = resp_f[lo:hi:50] if hi <= len(resp_f) else np.array([])
        rec = dict(Subject=subject, Session=s, Window_sec=int(w.Window_sec), StartTime_sec=w.StartTime_sec, EndTime_sec=w.EndTime_sec)
        if len(v) != int(w.Window_sec) * RESP_FS or not np.isfinite(v).all():
            rec.update(_nan_metrics())
            rec["cr_status"] = "resp_missing_or_nonfinite"
            rows.append(rec)
            continue
        pk = session_peaks[s]
        a, b = int(round(w.StartTime_sec * FS)), int(round(w.EndTime_sec * FS))
        beats = pk[(pk >= a) & (pk < b)] - a
        want_trace = qc_budget["left"] > 0 and w.Window_sec == 45
        metrics, status, trace = window_metrics(v, beats, keep_trace=want_trace)
        rec.update(metrics)
        rec["cr_status"] = status
        rows.append(rec)
        if trace is not None and status == "ok":
            examples.append((subject, s, w.StartTime_sec, trace))
            qc_budget["left"] -= 1
    return pd.DataFrame(rows), examples


# --------------------------------------------------------------------------------------------
# Boundary-level aggregation
# --------------------------------------------------------------------------------------------
LOG_MEASURES = {"rsa_amp_ms": "log_rsa_amp", "rsa_pv_ms": "log_rsa_pv", "rsa_gain": "log_rsa_gain", "belt_amp": "log_belt_amp",
                "rmssd_ms": "log_rmssd", "rmssd_resid_ms": "log_rmssd_resid"}
RAW_MEASURES = {"resp_rate_bpm": "rate", "resp_interval_cv": "cv", "crc_r2adj": "crc_r2", "crc_xcorr": "crc_xcorr",
                "rmssd_resp_fraction": "rmssd_resp_frac", "mean_hr_bpm": "hr"}
DELTA_COLUMNS = ["d_" + v for v in list(LOG_MEASURES.values()) + list(RAW_MEASURES.values())]


def aggregate_boundaries(rows, magnitude):
    """rows: window-level table merged with resp-quality flag. Returns one row per boundary."""
    use = rows[(rows.resp_pass) & (rows.cr_status == "ok")].copy()
    for src, dst in LOG_MEASURES.items():
        use[dst] = np.log(use[src].clip(lower=1e-6))
    for src, dst in RAW_MEASURES.items():
        use[dst] = use[src]
    value_cols = list(LOG_MEASURES.values()) + list(RAW_MEASURES.values())
    keys = ["Window_sec", "Subject", "BoundaryID", "BoundaryOrder", "TransitionType"]
    agg = use.groupby(keys + ["Side"]).agg(n_ok=("rsa_amp_ms", "size"), **{c: (c, "mean") for c in value_cols}).reset_index()
    wide = agg.pivot(index=keys, columns="Side", values=["n_ok"] + value_cols)
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    for c in value_cols:
        wide["d_" + c] = wide[f"{c}_Post"] - wide[f"{c}_Pre"]
    wide["usable"] = (wide.n_ok_Pre >= MIN_WINDOWS_PER_SIDE) & (wide.n_ok_Post >= MIN_WINDOWS_PER_SIDE)
    allb = magnitude[keys + ["MahalanobisMagnitude"]].drop_duplicates()
    return allb.merge(wide.drop(columns=[]), on=keys, how="left").assign(usable=lambda d: d.usable.fillna(False).astype(bool))


# --------------------------------------------------------------------------------------------
# Participant-fixed-effects regression with equal weight per participant x direction
# (generalises the single-covariate estimator in respiration_analysis.py)
# --------------------------------------------------------------------------------------------


def both_directions(df):
    c = df.groupby(["Subject", "TransitionType"]).size().unstack(fill_value=0)
    for k in ("A_to_NA", "NA_to_A"):
        if k not in c:
            c[k] = 0
    keep = c.index[(c.A_to_NA > 0) & (c.NA_to_A > 0)]
    return df[df.Subject.isin(keep)].copy()


def participant_stats(df, ycol, xcols):
    S, T = [], []
    for _, h in df.groupby("Subject", sort=True):
        d = (h.TransitionType == "A_to_NA").to_numpy(float)
        w = 1.0 / h.groupby("TransitionType").BoundaryID.transform("size").to_numpy(float)
        Z = np.column_stack([d] + [h[c].to_numpy(float) for c in xcols])
        y = h[ycol].to_numpy(float)
        Zc = Z - (w[:, None] * Z).sum(0) / w.sum()
        yc = y - (w * y).sum() / w.sum()
        S.append(Zc.T @ (w[:, None] * Zc))
        T.append(Zc.T @ (w * yc))
    return np.array(S), np.array(T)


def solve(S, T):
    return np.einsum("...ij,...j->...i", np.linalg.pinv(S), T)


def direction_vif(Stot):
    """VIF of the direction term from the pooled weighted cross-product matrix (direction is column 0)."""
    if Stot.shape[0] == 1:
        return 1.0
    sdd, sdx, sxx = Stot[0, 0], Stot[0, 1:], Stot[1:, 1:]
    resid = sdd - sdx @ np.linalg.pinv(sxx) @ sdx
    return np.inf if resid <= 1e-9 * sdd else float(sdd / resid)


def reliability_flag(vif):
    if not np.isfinite(vif) or vif > 50:
        return "NOT IDENTIFIABLE: covariates (near-)perfectly predict direction; adjusted coefficient is meaningless"
    if vif > 5:
        return "HIGH COLLINEARITY: covariates strongly track direction; adjusted CI inflated, interpret cautiously"
    return "ok"


def fit_models(df, ycol, model_covariates, boot, rng_seed):
    """Fit all models on the same sample with the same participant-bootstrap draws."""
    P = df.Subject.nunique()
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, P, size=(boot, P))
    out, coefs = [], []
    base = None
    for name, xcols in model_covariates.items():
        S, T = participant_stats(df, ycol, xcols)
        Stot = S.sum(0)
        beta = solve(Stot, T.sum(0))
        bb = solve(S[idx].sum(1), T[idx].sum(1))
        # Variance-inflation factor of the direction term: how well the covariates predict direction WITHIN participants.
        # VIF = 1 -> covariates unrelated to direction; large VIF -> the adjusted direction coefficient rests on little
        # independent variation (CI inflated by ~sqrt(VIF)); infinite -> direction is not separable from the covariates.
        vif = direction_vif(Stot)
        if base is None:
            base = (beta[0], bb[:, 0])
        row = dict(model=name, covariates="+".join(xcols) if xcols else "(none)", direction_coef=beta[0],
                   lo=np.nanquantile(bb[:, 0], .025), hi=np.nanquantile(bb[:, 0], .975),
                   change_vs_unadjusted=beta[0] - base[0],
                   change_lo=np.nanquantile(bb[:, 0] - base[1], .025), change_hi=np.nanquantile(bb[:, 0] - base[1], .975),
                   pct_change=100 * (beta[0] - base[0]) / base[0] if base[0] else np.nan,
                   direction_vif=vif, reliability_flag=reliability_flag(vif))
        out.append(row)
        for j, c in enumerate(xcols, start=1):
            sd = float(df[c].std())
            coefs.append(dict(model=name, covariate=c, coef=beta[j], lo=np.nanquantile(bb[:, j], .025), hi=np.nanquantile(bb[:, j], .975),
                              covariate_sd=sd, coef_per_sd=beta[j] * sd))
    return pd.DataFrame(out), pd.DataFrame(coefs)


def direction_effect_on_measure(df, col, boot, seed):
    """Direction contrast (A->NA minus NA->A) of a post-minus-pre change, and the within-direction means."""
    d = df.dropna(subset=[col])
    d = both_directions(d)
    if d.Subject.nunique() < 3:
        return None, None
    P = d.Subject.nunique()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, P, size=(boot, P))
    S, T = participant_stats(d, col, [])
    est = solve(S.sum(0), T.sum(0))[0]
    bb = solve(S[idx].sum(1), T[idx].sum(1))[:, 0]
    pm = d.groupby(["Subject", "TransitionType"])[col].mean().unstack()
    res = dict(measure=col, participants=P, boundaries=len(d), contrast=est, lo=np.nanquantile(bb, .025), hi=np.nanquantile(bb, .975))
    within = []
    for k in ("A_to_NA", "NA_to_A"):
        x = pm[k].to_numpy()
        bm = x[idx].mean(1)
        within.append(dict(measure=col, direction=k, participants=P, mean_change=x.mean(), lo=np.quantile(bm, .025), hi=np.quantile(bm, .975)))
    return res, within


MODELS = {
    "M0_unadjusted": [],
    "M1_rate": ["d_rate"],
    "M2_breathing_pattern(rate+depth+regularity)": ["d_rate", "d_log_belt_amp", "d_cv"],
    "M3_RSA_amplitude": ["d_log_rsa_amp"],
    "M4_RSA_peak_valley": ["d_log_rsa_pv"],
    "M5_RSA_gain": ["d_log_rsa_gain"],
    "M6_coupling_R2": ["d_crc_r2"],
    "M7_coupling_xcorr": ["d_crc_xcorr"],
    "M8_RSA+rate+depth  [PRIMARY]": ["d_rate", "d_log_belt_amp", "d_log_rsa_amp"],
    "M9_full(rate+depth+regularity+RSA+coupling)": ["d_rate", "d_log_belt_amp", "d_cv", "d_log_rsa_amp", "d_crc_r2"],
}
MODEL_REQUIRED = sorted({c for v in MODELS.values() for c in v})


# --------------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------------


def forest_plot(results, out):
    wins = sorted(results.Window_sec.unique())
    fig, axes = plt.subplots(1, len(wins), figsize=(5.2 * len(wins), 5.6), sharey=True, layout="constrained")
    for ax, w in zip(np.atleast_1d(axes), wins):
        r = results[results.Window_sec == w].reset_index(drop=True)
        y = np.arange(len(r))[::-1]
        for yy, (_, rr) in zip(y, r.iterrows()):
            bad = (not np.isfinite(rr.direction_vif)) or rr.direction_vif > 50
            col = "C3" if rr.direction_vif > 5 else "C0"
            ax.errorbar(rr.direction_coef, yy, xerr=[[rr.direction_coef - rr.lo], [rr.hi - rr.direction_coef]], fmt="o", color=col, capsize=3,
                        mfc="white" if bad else col)
        ax.axvline(r.direction_coef.iloc[0], color="grey", ls="--", lw=.8)
        ok_rows = r[r.direction_vif <= 50]
        span = max(ok_rows.hi.max() - ok_rows.lo.min(), 1e-3)
        ax.set_xlim(ok_rows.lo.min() - 0.3 * span, ok_rows.hi.max() + 0.3 * span)  # unstable models may run off-scale
        ax.axvline(0, color="k", lw=.8)
        ax.set_yticks(y)
        ax.set_yticklabels(r.model, fontsize=7)
        ax.set_title(f"{w}-s windows (n={int(r.participants.iloc[0])} participants, {int(r.boundaries.iloc[0])} boundaries)", fontsize=9)
        ax.set_xlabel("A-to-NA minus NA-to-A Mahalanobis magnitude\n(participant-bootstrap 95% CI; red = direction VIF > 5, hollow = not identifiable)", fontsize=8)
    fig.savefig(out / "forest_plot.pdf")
    fig.savefig(out / "forest_plot.png", dpi=200)
    plt.close(fig)


def qc_pdf(examples, out):
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(out / "QC_rsa_examples.pdf") as pdf:
        for s in range(0, len(examples), 4):
            fig, axes = plt.subplots(4, 1, figsize=(10, 11), layout="constrained")
            for ax, (subj, sess, st, tr) in zip(axes, examples[s:s + 4]):
                ax.plot(tr["t_rr"], tr["rr"], "o-", ms=3, lw=.8, label="RR (ms)")
                ax.plot(tr["t_rr"], tr["fit"], "r-", lw=1.2, label="trend + respiratory harmonic")
                ax2 = ax.twinx()
                tv = np.arange(len(tr["v"])) / RESP_FS
                ax2.plot(tv, tr["v"], color="grey", lw=.7, alpha=.8)
                ax2.plot(tv[tr["peaks"]], tr["v"][tr["peaks"]], "v", color="darkorange", ms=4)
                ax.set_title(f"{subj} session {sess} start {st:g}s  (grey: filtered belt, orange: breath peaks)", fontsize=8)
                ax.set_xlabel("time in window (s)")
                ax.set_ylabel("RR (ms)")
            for ax in axes[len(examples[s:s + 4]):]:
                ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat-zip", required=True)
    ap.add_argument("--resp-results", required=True, help="folder with window_level_respiration.csv and all_boundary_quality.csv")
    ap.add_argument("--output", required=True)
    ap.add_argument("--master-csv", default=None, help="optional Master_ECG_HRV_Features.csv for an RR-handling cross-check")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-subjects", type=int, default=0, help="smoke test on the first N participants")
    ap.add_argument("--qc-examples", type=int, default=16)
    a = ap.parse_args()

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res_dir = Path(a.resp_results)
    win_prev = pd.read_csv(res_dir / "window_level_respiration.csv")
    bnd_prev = pd.read_csv(res_dir / "all_boundary_quality.csv")
    magnitude = bnd_prev[["Window_sec", "Subject", "BoundaryID", "BoundaryOrder", "TransitionType", "MahalanobisMagnitude"]]

    win_prev["resp_pass"] = win_prev.primary_quality.eq("pass")
    uniq_cols = ["Subject", "Session", "Window_sec", "StartTime_sec", "EndTime_sec"]
    unique_windows = win_prev[uniq_cols].drop_duplicates()
    subjects = sorted(unique_windows.Subject.unique())
    if a.limit_subjects:
        subjects = subjects[: a.limit_subjects]

    zf = zipfile.ZipFile(a.mat_zip)
    files = locate_mat_files(zf)
    missing = set(subjects) - set(files)
    if missing:
        raise SystemExit(f"MAT files missing for {sorted(missing)}")

    qc_budget = {"left": a.qc_examples}
    tables, examples = [], []
    for subj in subjects:
        resp, ecg = read_mat(zf, files[subj])
        t, ex = process_subject(subj, resp, ecg, unique_windows[unique_windows.Subject == subj], qc_budget)
        tables.append(t)
        examples += ex
        print(subj, "done", dict(t.cr_status.value_counts()), flush=True)
    zf.close()
    win_cr = pd.concat(tables, ignore_index=True)
    win_cr.to_csv(out / "window_level_cardioresp.csv", index=False)
    qc_pdf(examples, out)

    # ---- validation checks ---------------------------------------------------------------------
    checks = []
    merged_prev = win_prev.drop_duplicates(uniq_cols).merge(win_cr, on=uniq_cols, how="inner", suffixes=("_prev", ""))
    both = merged_prev.dropna(subset=["primary_bpm", "resp_rate_bpm"])
    both = both[both.resp_pass]
    if len(both):
        diff = (both.primary_bpm - both.resp_rate_bpm).abs()
        checks.append(dict(check="resp rate recomputed here vs respiration_analysis.py (passing windows): max abs diff, bpm", value=float(diff.max()), n=len(both)))
    ok = win_cr[win_cr.cr_status == "ok"]
    if len(ok) > 10:
        checks.append(dict(check="Spearman rho  RSA amplitude vs RSA peak-valley", value=float(spearmanr(ok.rsa_amp_ms, ok.rsa_pv_ms, nan_policy="omit").statistic), n=int(ok.rsa_pv_ms.notna().sum())))
        checks.append(dict(check="Spearman rho  coupling R2 vs lagged cross-correlation", value=float(spearmanr(ok.crc_r2adj, ok.crc_xcorr, nan_policy="omit").statistic), n=len(ok)))
        checks.append(dict(check="median fraction of RMSSD attributable to respiratory harmonic", value=float(ok.rmssd_resp_fraction.median()), n=len(ok)))
        checks.append(dict(check="median RSA amplitude (ms)", value=float(ok.rsa_amp_ms.median()), n=len(ok)))
        checks.append(dict(check="median mean-HR (bpm)", value=float(ok.mean_hr_bpm.median()), n=len(ok)))
    if a.master_csv:
        mc = pd.read_csv(a.master_csv, usecols=lambda c: c in {"Subject", "Session", "WindowLength_sec", "StartTime_sec", "Num_RR_Raw", "RR_CorrectedPercent"})
        mc = mc.rename(columns={"WindowLength_sec": "Window_sec"})
        mj = win_cr.merge(mc, on=["Subject", "Session", "Window_sec", "StartTime_sec"], how="inner")
        if len(mj):
            checks.append(dict(check="MASTER CSV: median |RR_CorrectedPercent here - master| (%)", value=float((mj.rr_corrected_pct - mj.RR_CorrectedPercent).abs().median()), n=len(mj)))
        else:
            checks.append(dict(check="MASTER CSV: no matching windows (check Session/StartTime columns)", value=np.nan, n=0))
    pd.DataFrame(checks).to_csv(out / "validation_checks.csv", index=False)
    pd.DataFrame(win_cr.groupby(["Window_sec", "cr_status"]).size().rename("windows")).reset_index().to_csv(out / "window_status_counts.csv", index=False)

    # ---- boundary level -----------------------------------------------------------------------
    rows = win_prev[uniq_cols + ["Subject", "BoundaryID", "BoundaryOrder", "TransitionType", "Side", "resp_pass"]].drop_duplicates(
        ["Subject", "BoundaryID", "Side", "Window_sec", "StartTime_sec", "EndTime_sec"])
    rows = rows.loc[:, ~rows.columns.duplicated()].merge(win_cr, on=uniq_cols, how="left")
    bmag = magnitude[magnitude.Subject.isin(subjects)]
    boundary = aggregate_boundaries(rows, bmag)
    boundary.to_csv(out / "boundary_cardioresp.csv", index=False)

    flow, all_models, all_coefs, all_delta, all_within, lopo = [], [], [], [], [], []
    for w, g in boundary.groupby("Window_sec"):
        prev_ok = bnd_prev[(bnd_prev.Window_sec == w) & (bnd_prev.pass_primary) & (bnd_prev.Subject.isin(subjects))]
        usable = g[g.usable]
        sample = both_directions(usable.dropna(subset=MODEL_REQUIRED + ["MahalanobisMagnitude"]))
        flow.append(dict(Window_sec=w, boundaries_total=len(g), boundaries_passing_breathing_screen=len(prev_ok),
                         boundaries_with_RSA_and_coupling=len(usable), boundaries_in_model_sample=len(sample),
                         participants_in_model_sample=sample.Subject.nunique(),
                         A_to_NA=int((sample.TransitionType == "A_to_NA").sum()), NA_to_A=int((sample.TransitionType == "NA_to_A").sum())))
        if sample.Subject.nunique() < 4:
            print(f"[{w}s] too few participants ({sample.Subject.nunique()}) for models")
            continue
        seed = a.seed + int(w)
        m, c = fit_models(sample, "MahalanobisMagnitude", MODELS, a.bootstrap, seed)
        m.insert(0, "Window_sec", w)
        m["participants"], m["boundaries"] = sample.Subject.nunique(), len(sample)
        c.insert(0, "Window_sec", w)
        all_models.append(m)
        all_coefs.append(c)
        # delta measures use every usable boundary with a valid value for that measure
        for col in DELTA_COLUMNS:
            r, wi = direction_effect_on_measure(usable, col, a.bootstrap, seed)
            if r:
                r["Window_sec"] = w
                all_delta.append(r)
                for x in wi:
                    x["Window_sec"] = w
                all_within += wi
        for subj in sorted(sample.Subject.unique()):
            sub = sample[sample.Subject != subj]
            for name in ("M0_unadjusted", "M8_RSA+rate+depth  [PRIMARY]", "M9_full(rate+depth+regularity+RSA+coupling)"):
                S, T = participant_stats(sub, "MahalanobisMagnitude", MODELS[name])
                lopo.append(dict(Window_sec=w, omitted=subj, model=name, direction_coef=float(solve(S.sum(0), T.sum(0))[0])))
        print(f"[{w}s] model sample: {sample.Subject.nunique()} participants / {len(sample)} boundaries", flush=True)

    pd.DataFrame(flow).to_csv(out / "quality_flow.csv", index=False)
    if all_models:
        models = pd.concat(all_models, ignore_index=True)
        models.to_csv(out / "model_contrasts.csv", index=False)
        pd.concat(all_coefs, ignore_index=True).to_csv(out / "model_coefficients.csv", index=False)
        forest_plot(models, out)
    pd.DataFrame(all_delta).to_csv(out / "delta_measures_direction.csv", index=False)
    pd.DataFrame(all_within).to_csv(out / "delta_measures_by_direction.csv", index=False)
    pd.DataFrame(lopo).to_csv(out / "leave_one_participant_out.csv", index=False)
    with open(out / "analysis_settings.json", "w") as f:
        json.dump(dict(resp_results_folder=str(res_dir), resp_band_hz=RESP_BAND, ecg_band_hz=ECG_BAND, peak_prominence=PEAK_PROMINENCE,
                       min_windows_per_side=MIN_WINDOWS_PER_SIDE, min_rr_in_resp_span=MIN_BEATS_IN_RESP_SPAN, max_rr_corrected_pct=MAX_RR_CORRECTED_PCT,
                       bootstrap=a.bootstrap, seed=a.seed, models={k: v for k, v in MODELS.items()}), f, indent=2)
    print("\nQUALITY FLOW\n", pd.DataFrame(flow).to_string(index=False))
    if all_models:
        print("\nDIRECTION CONTRAST BY MODEL (A_to_NA minus NA_to_A)\n",
              models[["Window_sec", "model", "participants", "boundaries", "direction_coef", "lo", "hi", "change_vs_unadjusted", "change_lo", "change_hi", "direction_vif"]].round(3).to_string(index=False))
    print("\nVALIDATION CHECKS\n", pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    main()
