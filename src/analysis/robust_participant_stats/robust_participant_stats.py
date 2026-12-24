#!/usr/bin/env python3
"""Robust participant-level statistics for the primary A-to-NA minus NA-to-A contrast
(Supplementary Table S39, Figure S23) and Holm adjustment of the A-to-NA vs stable-A
comparison (Supplementary Table S40).

Inputs
  --participant-means  participant_direction_means.csv
        columns: WindowLength_sec, Subject, A_to_NA, NA_to_A, Difference_A_to_NA_minus_NA_to_A
  --magnitude-summary  magnitude_summary.csv (optional, for S40)
        columns: Window_sec, Transition, Control, ..., Sign_flip_P_unadjusted
Outputs (in --output)
  robust_summary.csv, S40_holm_vs_stable_A.csv, S23_sorted_participant_differences.png

Usage
  python robust_participant_stats.py --participant-means PATH --magnitude-summary PATH --output DIR
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats

SEED = 20240601
B = 10000


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def hodges_lehmann(x):
    x = np.asarray(x); i, j = np.triu_indices(len(x))
    return np.median((x[i] + x[j]) / 2)


def boot_ci(x, fn, rng):
    x = np.asarray(x); n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    s = np.array([fn(x[r]) for r in idx])
    return np.percentile(s, [2.5, 97.5])


def trimmed(x, p=0.10):
    return stats.trim_mean(x, p)


def summarize(d, rng):
    d = np.asarray(d, float); n = len(d)
    k = int((d > 0).sum()); nz = int((d != 0).sum())
    psign = stats.binomtest(k, nz, 0.5).pvalue
    pw = stats.wilcoxon(d, method="exact").pvalue if np.all(d != 0) else stats.wilcoxon(d, zero_method="wilcox").pvalue
    s = np.sort(d)[::-1]; tot_abs = np.abs(d).sum()
    loo = [np.delete(d, i).mean() for i in range(n)]
    return dict(
        n=n, k=k, mean=d.mean(), med=np.median(d),
        q1=np.percentile(d, 25), q3=np.percentile(d, 75),
        medlo=(c:=boot_ci(d, np.median, rng))[0], medhi=c[1],
        hl=hodges_lehmann(d), hllo=(c:=boot_ci(d, hodges_lehmann, rng))[0], hlhi=c[1],
        tm=trimmed(d), tmlo=(c:=boot_ci(d, trimmed, rng))[0], tmhi=c[1],
        psign=psign, pw=pw, skew=stats.skew(d, bias=False),
        loolo=min(loo), loohi=max(loo),
        top1=s[0] / d.sum() if d.sum() else np.nan,
        top2=s[:2].sum() / d.sum() if d.sum() else np.nan,
        maxsub=None, mean_wo2=np.sort(d)[:-2].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant-means", required=True)
    ap.add_argument("--magnitude-summary")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(); os.makedirs(a.output, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(a.participant_means)
    rows = []
    for w, g in df.groupby("WindowLength_sec"):
        r = summarize(g["Difference_A_to_NA_minus_NA_to_A"].values, rng)
        r["maxsub"] = g.loc[g["Difference_A_to_NA_minus_NA_to_A"].idxmax(), "Subject"]
        r["w"] = w; rows.append(r)
    out = pd.DataFrame(rows).set_index("w")
    out["psign_holm"] = holm(out["psign"].values); out["pw_holm"] = holm(out["pw"].values)
    out.to_csv(os.path.join(a.output, "robust_summary.csv"))
    print(out[["mean", "med", "hl", "tm", "psign_holm", "pw_holm", "skew", "top2", "mean_wo2"]].round(4))

    if a.magnitude_summary:
        m = pd.read_csv(a.magnitude_summary)
        m = m[(m.Transition == "A_to_NA") & (m.Control == "A")].sort_values("Window_sec").copy()
        m["Holm_P"] = holm(m["Sign_flip_P_unadjusted"].values)
        m.to_csv(os.path.join(a.output, "S40_holm_vs_stable_A.csv"), index=False)
        print(m[["Window_sec", "Sign_flip_P_unadjusted", "Holm_P"]].round(4))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(11, 4), sharey=False)
    for axi, (w, g) in zip(ax, df.groupby("WindowLength_sec")):
        v = g.sort_values("Difference_A_to_NA_minus_NA_to_A")
        axi.bar(range(len(v)), v["Difference_A_to_NA_minus_NA_to_A"], color="#4C72B0")
        axi.axhline(0, color="k", lw=.6); axi.set_title(f"{int(w)}-s window")
        axi.set_xlabel("Participants (sorted)"); axi.set_ylabel("A-to-NA minus NA-to-A")
    fig.tight_layout(); fig.savefig(os.path.join(a.output, "S23_sorted_participant_differences.png"), dpi=200)


if __name__ == "__main__":
    main()
