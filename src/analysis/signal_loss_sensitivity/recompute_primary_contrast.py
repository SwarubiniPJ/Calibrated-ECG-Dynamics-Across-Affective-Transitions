#!/usr/bin/env python3
"""Signal-loss sensitivity analysis (Supplementary Table S42): recompute the primary boundary
magnitudes on the original and on the signal-loss-cleaned master file.

Step 1  make_cleaned_master.py  -> signal_loss_intervals.csv (+ cleaned master CSV)
Step 2  this script             -> boundary_magnitudes_original_master.csv / _cleaned_master.csv
Participant-level contrasts and tests are then computed from these tables exactly as in the primary
analysis (see src/analysis/robust_participant_stats for the participant-level summaries).

Usage:
  python recompute_primary_contrast.py --repo-src <repo>/src/analysis --master Master_ECG_HRV_Features.csv \
         --intervals signal_loss_intervals.csv --output OUT_DIR
"""
import argparse, sys, pathlib
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--repo-src", required=True, help="folder that contains the ecg_transition_v4 package")
ap.add_argument("--master", required=True)
ap.add_argument("--intervals", required=True, help="signal_loss_intervals.csv from make_cleaned_master.py")
ap.add_argument("--output", required=True)
args = ap.parse_args()
sys.path.insert(0, args.repo_src)
from ecg_transition_v4.config import RunConfig, ALL23
from ecg_transition_v4.io_preprocess import read_master, build_real_boundary_inventory
from ecg_transition_v4.normalization import SymmetricNormalizationStore, crossfit_stable_normalization
from ecg_transition_v4.representations import derive_reduced_feature_set, fit_representation_specs
from ecg_transition_v4.boundaries import construct_real_boundary_observations

out = pathlib.Path(args.output); out.mkdir(parents=True, exist_ok=True)
iv = pd.read_csv(args.intervals)
cfg=RunConfig(input_csv='x',output_root=str(out))
data=read_master(pathlib.Path(args.master))
def run(df,label):
    inv=build_real_boundary_inventory(df);res=[]
    src=df[df.WindowLength_sec.eq(30)&df.StepSize_sec.eq(cfg.step_sec)].copy()
    sn=SymmetricNormalizationStore(src,20.0,cfg.stable_edge_sec,cfg.seed);sz=crossfit_stable_normalization(sn)
    feats,_,_=derive_reduced_feature_set(sz,cfg.reduced_abs_correlation,None);print(label,'features',len(feats),feats)
    rows=[]
    for w in (30,45,60):
        wd=df[df.WindowLength_sec.eq(w)&df.StepSize_sec.eq(cfg.step_sec)].copy()
        nm=SymmetricNormalizationStore(wd,20.0,cfg.stable_edge_sec,cfg.seed+w*100+20);sz=crossfit_stable_normalization(nm)
        specs,_,_,_=fit_representation_specs(sz,w,cfg.step_sec,feats,cfg.pca_variance_target,cfg.seed+w*17+20,None)
        cov=specs['reduced'].covariance;inv_=np.linalg.pinv(cov);cols=[f+'_z' for f in feats]
        obs,elig=construct_real_boundary_observations(wd,inv,nm,20.0,cfg.pre_sec,cfg.post_sec,cfg.min_segment_points)
        for bid,g in obs.groupby('BoundaryID',sort=True):
            pre=g[g.RelativeCenter_sec<0];post=g[g.RelativeCenter_sec>=0]
            x=post[cols].mean().to_numpy()-pre[cols].mean().to_numpy()
            rows.append(dict(Window_sec=w,BoundaryID=bid,Subject=g.Subject.iloc[0],Transition=g.TransitionType.iloc[0],Magnitude=float(np.sqrt(max(0,x@inv_@x)))))
        print(label,w,'eligible boundaries',int(elig.Eligible.sum()),'of',len(elig))
    return pd.DataFrame(rows)
orig=run(data,'orig');orig.to_csv(out/'boundary_magnitudes_original_master.csv',index=False)
clean=data.copy();n=0
ov=np.zeros(len(clean),bool)
for r in iv.itertuples():
    ov|=((clean.Subject==r.Subject)&(clean.Session==r.Session)&(clean.StartTime_sec<r.End_s)&(clean.EndTime_sec>r.Start_s)).values
n=int(ov.sum());clean.loc[ov,'WindowValid']=False
print('windows invalidated (all window lengths/steps)',n)
cl=run(clean,'clean');cl.to_csv(out/'boundary_magnitudes_cleaned_master.csv',index=False)
