#!/usr/bin/env python3
"""Associate-Editor item (Response 10): refit the reduced feature set at other
|Spearman| thresholds and re-estimate the stable-state covariance with other
estimators; recompute the participant-level A-to-NA minus NA-to-A contrast.

It re-uses the released V4 pipeline (ecg_transition_v4) for normalisation,
stable-window sampling and the 0.90 selection rule, and the saved V4 real-boundary
observations for the boundary windows. The 0.90 / Ledoit-Wolf cell is a built-in
validation: it must reproduce the saved primary magnitudes (max error < 1e-6) or
the script stops.

Run (from any folder; do NOT run inside the data folders):
  python day6_threshold_covariance_sensitivity.py \
      --repo /path/to/Calibrated-ECG-Dynamics-Across-Affective-Transitions-main/src/analysis \
      --master /path/Master_ECG_HRV_Features.csv \
      --v4 /path/Nature_Timing_Validated_Results_V4.zip \
      --output day6_results

Exploratory, post hoc. Magnitudes depend on the number of retained features
(Mahalanobis distance scales with dimension), so absolute values are NOT comparable
across thresholds: the quantities to compare are the participant-level contrast
CI/P and the number of participants with a positive contrast.
"""
from __future__ import annotations
import argparse, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

THRESHOLDS = [0.80, 0.90, 0.95]  # as agreed: original 0.90 plus 0.80 and 0.95
WINDOWS = [30, 45, 60]
SEED = 42  # RunConfig default; change only if the original run used another seed


def read_member(src: Path, name: str) -> bytes:
    if src.is_dir():
        hits = [p for p in src.rglob(Path(name).name) if p.is_file() and p.as_posix().endswith(name)]
        if not hits:
            raise FileNotFoundError(f"{name} not found under {src}")
        return hits[0].read_bytes()
    with zipfile.ZipFile(src) as z:
        hits = [n for n in z.namelist() if n.endswith(name)]
        if not hits:
            raise FileNotFoundError(name)
        return z.read(hits[0])


def csv_member(src, name, **kw):
    return pd.read_csv(io.BytesIO(read_member(src, name)),
                       compression="gzip" if name.endswith(".gz") else None,
                       keep_default_na=False, low_memory=False, **kw)


def covariance_estimators(X: np.ndarray) -> dict[str, np.ndarray]:
    from sklearn.covariance import LedoitWolf, OAS
    X = np.array(X, dtype=float, copy=True)  # writable copy
    return {"LedoitWolf": LedoitWolf().fit(X.copy()).covariance_,
            "OAS": OAS().fit(X.copy()).covariance_}


def participant_contrast(df: pd.DataFrame, rng, boot=10000, perms=10000):
    v = df.groupby(["Subject", "Transition"], as_index=False).Magnitude.mean() \
          .pivot(index="Subject", columns="Transition", values="Magnitude").dropna()
    d = (v.A_to_NA - v.NA_to_A).to_numpy()
    n = len(d)
    bs = rng.integers(0, n, size=(boot, n))
    ci = np.percentile(d[bs].mean(axis=1), [2.5, 97.5])
    signs = rng.choice([-1, 1], size=(perms, n))
    p = (1 + np.sum(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12)) / (perms + 1)
    # scale-free ratio of means, so thresholds with different dimension can be compared
    ratio = v.A_to_NA.mean() / v.NA_to_A.mean()
    rb = [v.A_to_NA.to_numpy()[i].mean() / v.NA_to_A.to_numpy()[i].mean() for i in bs[:2000]]
    return dict(N=n, Mean_diff=d.mean(), CI_low=ci[0], CI_high=ci[1], P_signflip=p,
                Median_diff=np.median(d), Positive=int((d > 0).sum()), Negative=int((d < 0).sum()),
                Ratio=ratio, Ratio_CI_low=np.percentile(rb, 2.5), Ratio_CI_high=np.percentile(rb, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True, help="folder containing ecg_transition_v4/")
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--v4", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("day6_results"))
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo.resolve()))
    from ecg_transition_v4.config import REDUCED_DIRECT_CANDIDATES, RunConfig
    from ecg_transition_v4.io_preprocess import read_master
    from ecg_transition_v4.normalization import SymmetricNormalizationStore, crossfit_stable_normalization
    from ecg_transition_v4.representations import derive_reduced_feature_set, balanced_stable_sample

    a.output.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig(input_csv=a.master, output_root=a.output)
    rng = np.random.default_rng(20261223)
    data = read_master(a.master)
    saved_features = json.loads(read_member(a.v4, "reduced_feature_list.json"))

    # 1) feature sets at each threshold, from the 30-s RR<=20 stable cross-fitted data (as in the primary run)
    src = data[data["WindowLength_sec"].eq(30) & data["StepSize_sec"].eq(cfg.step_sec)].copy()
    src_norm = SymmetricNormalizationStore(src, 20.0, cfg.stable_edge_sec, cfg.seed)
    src_z = crossfit_stable_normalization(src_norm)
    sets, sel_rows = {}, []
    for thr in THRESHOLDS:
        feats, _, sel = derive_reduced_feature_set(src_z, thr, None)
        sets[thr] = feats
        sel_rows.append({"Threshold": thr, "N_features": len(feats), "Features": ";".join(feats)})
    pd.DataFrame(sel_rows).to_csv(a.output / "feature_sets_by_threshold.csv", index=False)
    if sets[0.90] != saved_features:
        raise ValueError(f"0.90 set {sets[0.90]} != saved primary set {saved_features}")

    rows, per_boundary = [], []
    for w in WINDOWS:
        wd = data[data["WindowLength_sec"].eq(w) & data["StepSize_sec"].eq(cfg.step_sec)].copy()
        norm = SymmetricNormalizationStore(wd, 20.0, cfg.stable_edge_sec, cfg.seed + w * 100 + 20)
        stable_z = crossfit_stable_normalization(norm)
        stride = max(1, int(np.ceil(w / cfg.step_sec)))
        st = stable_z[stable_z["WindowIndex"].astype(int) % stride == 0]
        if len(st) < 100:
            st = stable_z
        obs = csv_member(a.v4, f"real_boundary_observations_w{w}_rr20.csv.gz")
        scores = csv_member(a.v4, f"raw_real_scores_w{w}_rr20.csv.gz")
        scores = scores[(scores.Representation == "reduced") & (scores.Method == "CovIC")
                        & (scores.SearchWindow == "post_only")][["BoundaryID", "MahalanobisMagnitude"]]
        saved_cov = np.loadtxt(io.BytesIO(read_member(a.v4, f"covariance_reduced_w{w}.csv")), delimiter=",")
        for thr in THRESHOLDS:
            feats = sets[thr]
            cols = [f + "_z" for f in feats]
            missing = [c for c in cols if c not in obs.columns]
            if missing:
                raise ValueError(f"threshold {thr}: saved boundary observations lack {missing}; "
                                 "these features were not stored, so this threshold needs a rerun of the V4 pipeline")
            sample = balanced_stable_sample(st, cols, seed=cfg.seed + w + len("reduced"), max_per_stratum=40)
            X = sample[cols].to_numpy(float)
            for est, cov in covariance_estimators(X).items():
                if thr == 0.90 and est == "LedoitWolf" and not np.allclose(cov, saved_cov, atol=1e-6):
                    raise ValueError(f"{w}s: refit LW covariance differs from saved (max abs diff "
                                     f"{np.abs(cov-saved_cov).max():.2e}); check seed/inputs")
                inv = np.linalg.pinv(cov)
                recs = []
                for bid, g in obs.groupby("BoundaryID", sort=True):
                    pre = g[pd.to_numeric(g.RelativeCenter_sec) < 0]
                    post = g[pd.to_numeric(g.RelativeCenter_sec) >= 0]
                    x = post[cols].astype(float).mean().to_numpy() - pre[cols].astype(float).mean().to_numpy()
                    recs.append({"Window_sec": w, "Threshold": thr, "Estimator": est, "BoundaryID": bid,
                                 "Subject": g.Subject.iloc[0], "Transition": g.TransitionType.iloc[0],
                                 "Magnitude": float(np.sqrt(max(0.0, x @ inv @ x)))})
                r = pd.DataFrame(recs)
                if thr == 0.90 and est == "LedoitWolf":
                    chk = r.merge(scores, on="BoundaryID", validate="one_to_one")
                    err = float(np.abs(chk.Magnitude - chk.MahalanobisMagnitude.astype(float)).max())
                    if len(chk) != 133 or err > 1e-6:
                        raise ValueError(f"{w}s validation failed: n={len(chk)} err={err}")
                    print(f"validation OK {w}s (max err {err:.1e})")
                per_boundary.append(r)
                rows.append({"Window_sec": w, "Threshold": thr, "Estimator": est, "Features": len(feats),
                             **participant_contrast(r, rng)})
    pd.concat(per_boundary).to_csv(a.output / "boundary_magnitudes.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(a.output / "threshold_estimator_summary.csv", index=False, float_format="%.6f")
    print(res.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
