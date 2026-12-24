#!/usr/bin/env python3
"""Synthetic end-to-end test for cardioresp_coupling_analysis.py.

Simulates recordings with a KNOWN respiratory sinus arrhythmia (RSA), breathing rate and belt amplitude per
session, writes MAT files + the two CSVs that respiration_analysis.py produces, runs the analysis and checks
that (i) RSA amplitude / rate are recovered, (ii) the participant-fixed-effects estimator matches statsmodels,
(iii) adjusting for the true mediator removes the mediated part of the direction contrast.

    python test_synthetic.py            # takes a few minutes (NeuroKit2 peak detection on 5 x 41 min)
"""
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cardioresp_coupling_analysis as cr  # noqa: E402

FS = 500
DUR = cr.SESSION_DURATIONS_S
N_SUBJ = 5
RNG = np.random.default_rng(7)
TRUE = {"A": dict(f=0.30, rsa=25.0, belt=1.0), "NA": dict(f=0.24, rsa=50.0, belt=1.3)}  # Hz, ms, a.u.


def simulate_subject(rng):
    total = int(DUR.sum())
    edges = np.r_[0, np.cumsum(DUR)]
    sess_par = []
    for j in range(8):
        base = TRUE["A" if j % 2 == 0 else "NA"]
        sess_par.append(dict(f=base["f"], rsa=base["rsa"] * np.exp(rng.normal(0, .15)), belt=base["belt"] * np.exp(rng.normal(0, .1))))

    def sess_of(t):
        return min(int(np.searchsorted(edges, t, side="right") - 1), 7)

    def phase(t):  # cumulative phase for piecewise-constant frequency
        s = sess_of(t)
        ph = sum(2 * np.pi * sess_par[k]["f"] * DUR[k] for k in range(s))
        return ph + 2 * np.pi * sess_par[s]["f"] * (t - edges[s])

    rr0 = rng.uniform(760, 920)
    beats, t, noise = [], 1.0, 0.0
    while t < total - 1:
        s = sess_of(t)
        noise = 0.7 * noise + rng.normal(0, 9)
        rr = rr0 + sess_par[s]["rsa"] * np.sin(phase(t)) + noise
        beats.append(t)
        t += rr / 1000.0
    beats = np.array(beats)
    n = total * FS
    ecg = rng.normal(0, 0.02, n)
    for b in beats:
        i = int(b * FS)
        for amp, off, sig in ((1.0, 0.0, 0.010), (0.25, 0.26, 0.04), (-0.12, -0.04, 0.012)):
            c = i + int(off * FS)
            lo, hi = max(c - 5 * int(sig * FS) - 1, 0), min(c + 5 * int(sig * FS) + 2, n)
            x = (np.arange(lo, hi) - c) / FS
            ecg[lo:hi] += amp * np.exp(-0.5 * (x / sig) ** 2)
    tt = np.arange(n) / FS
    ph = np.array([phase(x) for x in tt[::500]])
    ph_full = np.interp(tt, tt[::500], ph)
    belt_amp = np.repeat([p["belt"] for p in sess_par], DUR * FS)
    resp = belt_amp * np.sin(ph_full) + rng.normal(0, 0.08, n) + 0.3 * np.sin(2 * np.pi * 0.01 * tt)
    ecg += 0.05 * np.sin(2 * np.pi * 0.2 * tt)  # baseline wander
    return ecg, resp, sess_par


def main():
    tmp = Path(tempfile.mkdtemp(prefix="crtest_"))
    zpath = tmp / "Data.zip"
    win_rows, bnd_rows, truth = [], [], {}
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for si in range(N_SUBJ):
            subj = f"A{101 + si}"
            ecg, resp, par = simulate_subject(RNG)
            truth[subj] = par
            data = np.column_stack([ecg, resp, np.zeros_like(ecg)])
            mp = tmp / f"{subj}.mat"
            savemat(mp, dict(data=data, labels=np.array(["ECG", "Respiration", "Marker"]), isi=np.array([[2.0]])), do_compression=True)
            z.write(mp, f"Data/{subj}.mat")
            mp.unlink()
            for b in range(1, 8):
                ttype = "A_to_NA" if b % 2 == 1 else "NA_to_A"
                dlog = np.log(par[b]["rsa"] / par[b - 1]["rsa"])
                for W in (30, 45, 60):
                    bid = f"{subj}_B{b}_{ttype}"
                    for c in np.arange(-60, -W / 2 + 1e-9, 5):
                        st = DUR[b - 1] + c - W / 2
                        win_rows.append(dict(Subject=subj, BoundaryID=bid, BoundaryOrder=b, TransitionType=ttype, Side="Pre", Window_sec=W, Session=b,
                                             StartTime_sec=st, EndTime_sec=st + W, primary_quality="pass"))
                    for c in np.arange(W / 2, 60 + 1e-9, 5):
                        st = c - W / 2
                        win_rows.append(dict(Subject=subj, BoundaryID=bid, BoundaryOrder=b, TransitionType=ttype, Side="Post", Window_sec=W, Session=b + 1,
                                             StartTime_sec=st, EndTime_sec=st + W, primary_quality="pass"))
                    d = 1.0 if ttype == "A_to_NA" else 0.0
                    mag = 0.5 + 0.8 * d + 1.0 * dlog + RNG.normal(0, 0.15)  # true direct effect 0.8, mediated by log-RSA with slope 1.0
                    bnd_rows.append(dict(Window_sec=W, Subject=subj, BoundaryID=bid, BoundaryOrder=b, TransitionType=ttype, MahalanobisMagnitude=mag, pass_primary=True))
            print("simulated", subj, flush=True)
    rdir = tmp / "resp"
    rdir.mkdir()
    pd.DataFrame(win_rows).assign(primary_bpm=np.nan).to_csv(rdir / "window_level_respiration.csv", index=False)
    pd.DataFrame(bnd_rows).to_csv(rdir / "all_boundary_quality.csv", index=False)

    outdir = tmp / "out"
    cmd = [sys.executable, str(HERE / "cardioresp_coupling_analysis.py"), "--mat-zip", str(zpath), "--resp-results", str(rdir), "--output", str(outdir), "--bootstrap", "400"]
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    # ---------------- checks -----------------
    w = pd.read_csv(outdir / "window_level_cardioresp.csv")
    ok = w[w.cr_status == "ok"].copy()
    ok["cond"] = np.where(ok.Session % 2 == 1, "A", "NA")
    print("\nstatus counts:", dict(w.cr_status.value_counts()))
    for cond in ("A", "NA"):
        g = ok[ok.cond == cond]
        print(f"{cond}: true RSA amp ~{TRUE[cond]['rsa']} ms  -> median est {g.rsa_amp_ms.median():.1f} ms | peak-valley {g.rsa_pv_ms.median():.1f} ms | "
              f"rate true {TRUE[cond]['f'] * 60:.1f} -> {g.resp_rate_bpm.median():.1f} bpm | R2adj {g.crc_r2adj.median():.2f} | xcorr {g.crc_xcorr.median():.2f}")
    ra = ok[ok.cond == "A"].rsa_amp_ms.median()
    rn = ok[ok.cond == "NA"].rsa_amp_ms.median()
    assert 0.8 * 25 < ra < 1.25 * 25, ra
    assert 0.8 * 50 < rn < 1.25 * 50, rn
    assert ok[ok.cond == "A"].resp_rate_bpm.median() > ok[ok.cond == "NA"].resp_rate_bpm.median()
    assert ok.rmssd_resp_fraction.median() > 0.3  # most synthetic RMSSD is respiratory by construction

    # estimator vs statsmodels (weighted FE with participant dummies)
    import statsmodels.formula.api as smf
    b = pd.read_csv(outdir / "boundary_cardioresp.csv")
    for W in (45,):
        g = cr.both_directions(b[(b.Window_sec == W) & b.usable].dropna(subset=cr.MODEL_REQUIRED + ["MahalanobisMagnitude"])).copy()
        g["w"] = 1.0 / g.groupby(["Subject", "TransitionType"]).BoundaryID.transform("size")
        g["d"] = (g.TransitionType == "A_to_NA").astype(float)
        sm = smf.wls("MahalanobisMagnitude ~ d + d_log_rsa_amp + C(Subject)", data=g, weights=g.w).fit()
        S, T = cr.participant_stats(g, "MahalanobisMagnitude", ["d_log_rsa_amp"])
        beta = cr.solve(S.sum(0), T.sum(0))
        print(f"\nstatsmodels  d={sm.params['d']:.5f}  logRSA={sm.params['d_log_rsa_amp']:.5f}\nthis script  d={beta[0]:.5f}  logRSA={beta[1]:.5f}")
        assert abs(sm.params["d"] - beta[0]) < 1e-8 and abs(sm.params["d_log_rsa_amp"] - beta[1]) < 1e-8

    m = pd.read_csv(outdir / "model_contrasts.csv")
    print("\n", m[["Window_sec", "model", "participants", "boundaries", "direction_coef", "lo", "hi", "change_vs_unadjusted", "direction_vif"]].round(2).to_string(index=False))
    for W in (30, 45, 60):
        un = m[(m.Window_sec == W) & m.model.str.startswith("M0")].direction_coef.iloc[0]
        ad = m[(m.Window_sec == W) & m.model.str.startswith("M3")].direction_coef.iloc[0]
        print(f"{W}s: unadjusted {un:.2f} (true total ~2.18)  | adjusted for log-RSA {ad:.2f} (true direct 0.80)")
        assert abs(un - 2.18) < 0.6 and abs(ad - 0.8) < 0.6 and un - ad > 0.7
    # collinearity diagnostic must flag the rate-only model (rate tracks direction almost perfectly in this simulation)
    flagged = m[(m.model == "M1_rate") & (m.Window_sec == 45)].direction_vif.iloc[0]
    print(f"\ndirection VIF for M1_rate (45 s): {flagged:.1f}  (inf / >50 = flagged NOT IDENTIFIABLE)")
    assert (not np.isfinite(flagged)) or flagged > 50
    print("\nALL CHECKS PASSED   outputs in", outdir)


if __name__ == "__main__":
    main()
