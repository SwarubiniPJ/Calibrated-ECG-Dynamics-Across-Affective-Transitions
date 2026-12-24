#!/usr/bin/env python3
"""Whole-recording (drift / recovery) analysis of the 12 selected features
(Supplementary Methods 1.15; Tables S30-S35).  Exploratory.

Input : Master_ECG_HRV_Features.csv (window-level features, all sessions)
Output: --output/S30_session_slopes.csv, S31_within_session_slopes.csv,
        S32_residual_end_of_NA.csv, S33_state_vs_preceding_NA.csv,
        S34_distance_from_preNA.csv, S35_vs_end_of_S2.csv

Reproducibility: point estimates, CIs and multivariate-distance results match Tables S30-S35; the
BH q values come from Monte Carlo sign-flip P values and move by a few thousandths to ~0.02 between
seeds, so a q near 0.05 can cross the threshold. Increase --n-resamples for stable q values.

Usage: python whole_recording_analysis.py --master Master_ECG_HRV_Features.csv --output OUT
"""
import argparse, os
import numpy as np, pandas as pd

FEATURES = ["ECG_Mean", "ECG_STD", "ECG_Skew", "ECG_Kurtosis", "MeanHR", "StdHR",
            "MinHR", "MaxHR", "RMSSD", "MADNN", "pNN20", "pNN50"]
LOG1P = {"ECG_STD", "StdHR", "RMSSD", "MADNN", "pNN20", "pNN50"}
WINDOWS = (30, 45, 60)
TRIPLETS = [(2, 3, 4), (4, 5, 6), (6, 7, 8)]
RR_MAX = 20.0
B = 10000
SEED = 20240601


def load(path):
    d = pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=[""])  # 'NA' is a label!
    d["ConditionCode"] = d["ConditionCode"].astype(str).str.upper()
    d["WindowValid"] = d["WindowValid"].astype(str).str.lower().isin(["true", "1"])
    for c in ["StartTime_sec", "EndTime_sec", "SessionDuration_sec", "RR_CorrectedPercent"] + FEATURES:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.WindowLength_sec.isin(WINDOWS) & d.WindowValid & (d.RR_CorrectedPercent <= RR_MAX)].copy()
    for f in FEATURES:
        if f in LOG1P:
            d.loc[d[f] < 0, f] = np.nan
            d[f] = np.log1p(d[f])
    return d.dropna(subset=FEATURES)


def center_scale(x):
    c = np.median(x); s = 1.4826 * np.median(np.abs(x - c))
    if not s > 1e-12:
        q = np.quantile(x, [.25, .75]); s = (q[1] - q[0]) / 1.349
    if not s > 1e-12:
        s = np.std(x, ddof=1) if len(x) > 1 else 1.0
    return c, (s if s > 1e-12 else 1.0)


def normalise(d):
    """One centre (median of the eight session medians) and one robust scale (all windows)
    per participant, feature and window length."""
    out = d.copy()
    for (s, w), g in d.groupby(["Subject", "WindowLength_sec"]):
        for f in FEATURES:
            med8 = g.groupby("Session")[f].median().median()
            _, sc = center_scale(g[f].values)
            out.loc[g.index, f + "_z"] = (g[f] - med8) / sc
    return out


def boot_ci(vals, rng):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    idx = rng.integers(0, len(v), size=(B, len(v)))
    return np.percentile(v[idx].mean(1), [2.5, 97.5])


def signflip_p(vals, rng):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    obs = abs(v.mean())
    sg = rng.choice([-1, 1], size=(B, len(v)))
    return (1 + (np.abs((sg * v).mean(1)) >= obs - 1e-12).sum()) / (B + 1)


def bh(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = p[o] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(adj, 1); return out


def summarize(rows, keys, rng):
    """rows: list of dict(keys..., Subject, value). Returns mean, CI, unadjusted p per key."""
    df = pd.DataFrame(rows); res = []
    for k, g in df.groupby(keys):
        v = g.groupby("Subject")["value"].mean().values
        lo, hi = boot_ci(v, rng)
        res.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)),
                        n=len(v), mean=v.mean(), lo=lo, hi=hi, p=signflip_p(v, rng)))
    return pd.DataFrame(res)


def session_times(d):
    """cumulative start of each session (s) in the recording, from median session durations"""
    dur = d.drop_duplicates(["Subject", "Session"]).set_index(["Subject", "Session"])["SessionDuration_sec"]
    return dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--n-resamples", type=int, default=10000, help="bootstrap / sign-flip resamples")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(); os.makedirs(a.output, exist_ok=True)
    global B; B = a.n_resamples
    rng = np.random.default_rng(a.seed)
    d = normalise(load(a.master))
    dur = session_times(d)

    # ---- S30: slope of session medians across sessions of the same category (per 10 min)
    rows = []
    for (s, w), g in d.groupby(["Subject", "WindowLength_sec"]):
        starts = {}; t = 0.0
        for ses in range(1, 9):
            starts[ses] = t; t += dur.get((s, ses), np.nan)
        for cond in ("A", "NA"):
            for f in FEATURES:
                m = g[g.ConditionCode == cond].groupby("Session")[f + "_z"].median()
                if len(m) < 3: continue
                tm = np.array([starts[i] + dur[(s, i)] / 2 for i in m.index]) / 600.0
                rows.append(dict(Cond=cond, Feature=f, Window=w, Subject=s, value=np.polyfit(tm, m.values, 1)[0]))
    s30 = summarize(rows, ["Cond", "Feature", "Window"], rng)
    s30["q"] = s30.groupby("Window")["p"].transform(lambda x: bh(x.values))
    s30.to_csv(os.path.join(a.output, "S30_session_slopes.csv"), index=False)

    # ---- S31: within-session slopes (normalized units per minute), all eight sessions
    rows = []
    for (s, w, ses), g in d.groupby(["Subject", "WindowLength_sec", "Session"]):
        if len(g) < 5: continue
        tm = ((g.StartTime_sec + g.EndTime_sec) / 2 / 60.0).values
        for f in FEATURES:
            rows.append(dict(Session=ses, Feature=f, Window=w, Subject=s, value=np.polyfit(tm, g[f + "_z"].values, 1)[0]))
    s31 = summarize(rows, ["Session", "Feature", "Window"], rng)
    s31["q"] = s31.groupby("Window")["p"].transform(lambda x: bh(x.values))
    s31.to_csv(os.path.join(a.output, "S31_within_session_slopes.csv"), index=False)

    # ---- early / late parts of a session: windows lying entirely in first/last min(60 s, half duration)
    def part(g, which, ses_dur, f):
        L = min(60.0, ses_dur / 2)
        if which == "early": m = (g.StartTime_sec >= 0) & (g.EndTime_sec <= L)
        else: m = (g.StartTime_sec >= ses_dur - L) & (g.EndTime_sec <= ses_dur)
        v = g.loc[m, f + "_z"]
        return v.median() if len(v) else np.nan

    def get(s, w, ses, which, f):
        g = d[(d.Subject == s) & (d.WindowLength_sec == w) & (d.Session == ses)]
        if g.empty: return np.nan
        return part(g, which, dur[(s, ses)], f)

    r32, r33, r34, r35 = [], [], [], []
    for w in (30, 45):  # 60-s windows cannot give separate early and late parts
        for s in sorted(d.Subject.unique()):
            for (pre, a_, post) in TRIPLETS:
                tag = f"S{pre}-S{a_}-S{post}"
                pre_late = {f: get(s, w, pre, "late", f) for f in FEATURES}
                states = {"End of A clip": (a_, "late"), "Start of following NA": (post, "early"),
                          "End of following NA": (post, "late")}
                dist = {}
                for st, (ses, which) in states.items():
                    vals = {f: get(s, w, ses, which, f) - pre_late[f] for f in FEATURES}
                    for f in FEATURES:
                        r33.append(dict(Triplet=tag, State=st, Feature=f, Window=w, Subject=s, value=vals[f]))
                        if st == "End of following NA":
                            r32.append(dict(Triplet=tag, Feature=f, Window=w, Subject=s, value=vals[f]))
                    if st != "End of A clip":
                        v = np.array([vals[f] for f in FEATURES])
                        dist[st] = np.sqrt(np.mean(v ** 2)) if np.all(np.isfinite(v)) else np.nan
                if all(np.isfinite(list(dist.values()))) and len(dist) == 2:
                    r34.append(dict(Window=w, Triplet=tag, Subject=s, start=dist["Start of following NA"],
                                    end=dist["End of following NA"],
                                    value=dist["Start of following NA"] - dist["End of following NA"]))
            end_s2 = {f: get(s, w, 2, "late", f) for f in FEATURES}
            for ses in (4, 6, 8):
                for f in FEATURES:
                    r35.append(dict(Session=f"S{ses}", Feature=f, Window=w, Subject=s,
                                    value=get(s, w, ses, "late", f) - end_s2[f]))
    for name, rows, keys, nt in [("S32_residual_end_of_NA", r32, ["Triplet", "Feature", "Window"], None),
                                 ("S33_state_vs_preceding_NA", r33, ["Triplet", "State", "Feature", "Window"], None),
                                 ("S35_vs_end_of_S2", r35, ["Session", "Feature", "Window"], None)]:
        t = summarize(rows, keys, rng)
        t["q"] = t.groupby("Window")["p"].transform(lambda x: bh(x.values))
        t.to_csv(os.path.join(a.output, name + ".csv"), index=False)
    d34 = pd.DataFrame(r34)
    t34 = summarize(r34, ["Window", "Triplet"], rng)
    med = d34.groupby(["Window", "Triplet"]).agg(start_median=("start", "median"), end_median=("end", "median"),
                                                 change_median=("value", "median")).reset_index()
    t34 = t34.merge(med, on=["Window", "Triplet"])
    t34["q"] = t34.groupby("Window")["p"].transform(lambda x: bh(x.values))
    t34.to_csv(os.path.join(a.output, "S34_distance_from_preNA.csv"), index=False)


if __name__ == "__main__":
    main()
