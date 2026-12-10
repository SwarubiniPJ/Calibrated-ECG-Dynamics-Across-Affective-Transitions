#!/usr/bin/env python3
"""Day 2 audit for reviewer comments 6, 7, 8, 14 and 15.
Reads the V4 results ZIP or an extracted results folder; never modifies inputs.
Example: python day2_reviewer_analysis.py --input 'Nature_Timing_Validated_Results_V4(3).zip' --output day2_results
"""
from __future__ import annotations
import argparse, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

WINDOWS=(30,45,60)
MATCH_KEYS=['CandidateID','CandidateBlockID','PseudoFold','Subject','PseudoCondition']

def load(src, suffix):
    if src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            names=[n for n in z.namelist() if n.endswith('/'+suffix) and not n.startswith('__MACOSX/')]
            if len(names)!=1: raise ValueError(f'Expected one {suffix}, found {len(names)}')
            with z.open(names[0]) as f: raw=f.read()
        return pd.read_csv(io.BytesIO(raw),compression='gzip' if suffix.endswith('.gz') else None,keep_default_na=False,low_memory=False)
    if src.is_dir():
        name=Path(suffix).name; candidates=[p for p in src.rglob(name) if p.as_posix().endswith(suffix)]
        if len(candidates)!=1: raise ValueError(f'Expected one {suffix}, found {len(candidates)}')
        return pd.read_csv(candidates[0],keep_default_na=False,low_memory=False)
    raise ValueError(f'Input is not a ZIP or folder: {src}')

def take_primary(df, method):
    return df[(df.Representation=='reduced') & (df.SearchWindow=='post_only') & (df.Method==method)].copy()

def bootdiff(d,rng,nboot,nperm):
    a=np.asarray(d,dtype=float); n=len(a)
    if n<2 or not np.isfinite(a).all(): raise ValueError('Need at least 2 complete participant contrasts')
    ix=rng.integers(0,n,size=(nboot,n)); samples=a[ix].mean(axis=1); lo,hi=np.quantile(samples,[.025,.975])
    signs=rng.choice([-1.,1.],size=(nperm,n)); null=(signs*a).mean(axis=1)
    p=(1+np.sum(np.abs(null)>=abs(a.mean())))/(nperm+1)
    return a.mean(),lo,hi,p

def magnitude_pairs(ev,window,rng,nboot,nperm):
    rows=[]; participants=[]; distributions=[]
    for direction in ['A_to_NA','NA_to_A']:
        real=ev[(ev.BoundaryKind=='Real')&(ev.TransitionType==direction)].copy()
        for condition in ['A','NA']:
            pseudo=ev[(ev.BoundaryKind=='Pseudo')&(ev.TransitionType==direction)&(ev.PseudoCondition==condition)].copy()
            keys=['Subject','MatchedRealBoundaryID'];
            r=real.groupby(keys,as_index=False).agg(RealMagnitude=('MahalanobisMagnitude','mean'))
            p=pseudo.groupby(keys,as_index=False).agg(ControlMagnitude=('MahalanobisMagnitude','mean'),ControlBlocks=('CandidateBlockID','nunique'))
            paired=r.merge(p,on=keys,how='inner',validate='one_to_one')
            if paired.empty: raise ValueError(f'No matched magnitude pairs for {window}, {direction}, {condition}')
            paired['Difference']=paired.RealMagnitude-paired.ControlMagnitude
            u=paired.groupby('Subject',as_index=False).agg(RealMagnitude=('RealMagnitude','mean'),ControlMagnitude=('ControlMagnitude','mean'),Difference=('Difference','mean'),MatchedBoundaries=('MatchedRealBoundaryID','nunique'))
            est,lo,hi,pval=bootdiff(u.Difference,rng,nboot,nperm)
            rows.append({'Window_sec':window,'Transition':direction,'Control':condition,'Participants':len(u),'Matched_real_boundaries':len(paired),'Real_mean':u.RealMagnitude.mean(),'Control_mean':u.ControlMagnitude.mean(),'Mean_real_minus_control':est,'CI95_lower':lo,'CI95_upper':hi,'Sign_flip_P_unadjusted':pval})
            for record in u.to_dict('records'): participants.append({'Window_sec':window,'Transition':direction,'Control':condition,**record})
            for label,col in [('Real','RealMagnitude'),('Control','ControlMagnitude')]:
                z=u[col]; distributions.append({'Window_sec':window,'Transition':direction,'Control':condition,'Group':label,'Participants':len(z),'Mean':z.mean(),'Median':z.median(),'Q1':z.quantile(.25),'Q3':z.quantile(.75)})
    return rows,participants,distributions

def detection_pairs(ev, window, rng, nboot, nperm):
    rows=[]
    for direction in ['A_to_NA','NA_to_A']:
        r=ev[(ev.BoundaryKind=='Real')&(ev.TransitionType==direction)].copy()
        for condition in ['A','NA']:
            p=ev[(ev.BoundaryKind=='Pseudo')&(ev.TransitionType==direction)&(ev.PseudoCondition==condition)].copy()
            keys=['Subject','MatchedRealBoundaryID']
            r['Detected']=r.Detected.astype(str).str.lower().map({'true':1.,'false':0.,'1':1.,'0':0.,'1.0':1.,'0.0':0.})
            p['Detected']=p.Detected.astype(str).str.lower().map({'true':1.,'false':0.,'1':1.,'0':0.,'1.0':1.,'0.0':0.})
            if r.Detected.isna().any() or p.Detected.isna().any(): raise ValueError('Invalid detection flags')
            x=r.groupby(keys,as_index=False).agg(Real=('Detected','mean'))
            y=p.groupby(keys,as_index=False).agg(Control=('Detected','mean'))
            v=x.merge(y,on=keys,validate='one_to_one');v['Difference']=v.Real-v.Control
            per=v.groupby('Subject').agg(Real_sum=('Real','sum'),Control_sum=('Control','sum'),Boundary_count=('Difference','size'),Participant_difference=('Difference','mean'))
            n=len(per);idx=rng.integers(0,n,size=(nboot,n));r_sum=per.Real_sum.to_numpy();p_sum=per.Control_sum.to_numpy();counts=per.Boundary_count.to_numpy();boot=(r_sum[idx].sum(axis=1)-p_sum[idx].sum(axis=1))/counts[idx].sum(axis=1);lo,hi=np.quantile(boot,[.025,.975]); diff=(r_sum.sum()-p_sum.sum())/counts.sum()
            _,_,_,pval=bootdiff(per.Participant_difference,rng,nboot,nperm)
            rows.append({'Window_sec':window,'Transition':direction,'Control':condition,'Participants':n,'Matched_real_boundaries':len(v),'Real_rate':v.Real.mean(),'Control_rate':v.Control.mean(),'Risk_difference_boundary_weighted':diff,'Bootstrap_CI95_lower':lo,'Bootstrap_CI95_upper':hi,'Sign_flip_P_participant_means_unadjusted':pval})
    return rows

def matching_audit(m,w):
    overview=[]; bysubject=[]; byblock=[]
    if m.duplicated(['Subject','MatchedRealBoundaryID','CandidateBlockID','PseudoCondition']).any(): raise ValueError(f'Duplicate block within matched boundary, {w}')
    for cond in ['A','NA']:
        a=m[m.PseudoCondition==cond]; g=a.groupby(['Subject','CandidateBlockID'],as_index=False).agg(Matched_real_boundaries=('MatchedRealBoundaryID','nunique'),Matched_uses=('PseudoMatchID','size'),Candidate_locations=('CandidateID','nunique'),Folds=('PseudoFold','nunique'))
        if (g.Folds>1).any(): raise ValueError('A block is assigned to multiple folds')
        s=a.groupby('Subject',as_index=False).agg(Unique_blocks=('CandidateBlockID','nunique'),Matched_uses=('PseudoMatchID','size'),Real_boundaries=('MatchedRealBoundaryID','nunique'))
        overview.append({'Window_sec':w,'Condition':cond,'Subjects':len(s),'Unique_blocks':len(g),'Matched_uses':len(a),'Unique_blocks_per_subject_median':s.Unique_blocks.median(),'Unique_blocks_per_subject_min':s.Unique_blocks.min(),'Unique_blocks_per_subject_max':s.Unique_blocks.max(),'Reuse_per_block_median':g.Matched_real_boundaries.median(),'Reuse_per_block_min':g.Matched_real_boundaries.min(),'Reuse_per_block_max':g.Matched_real_boundaries.max()})
        bysubject.extend([{'Window_sec':w,'Condition':cond,**x} for x in s.to_dict('records')]);byblock.extend([{'Window_sec':w,'Condition':cond,**x} for x in g.to_dict('records')])
    return overview,bysubject,byblock

def calibration(m,rawp,rawr,w):
    """Original pooled and exploratory thresholds. Fold splits blocks, not participants."""
    z=m.merge(rawp[MATCH_KEYS+['Score']],on=MATCH_KEYS,how='inner',validate='many_to_one')
    if len(z)!=len(m): raise ValueError(f'Pseudo scores missing after matching at {w}s')
    rows=[]; thresholds=[]
    for direction in ['A_to_NA','NA_to_A']:
        expanded=z[z.TransitionType==direction].copy()
        # Match the original code: sort by MatchScore and keep one candidate per block/condition/fold.
        unique=expanded.sort_values('MatchScore').drop_duplicates(['CandidateBlockID','PseudoCondition','PseudoFold'])
        real=rawr[rawr.TransitionType==direction]
        for policy,alpha in [('pooled_original',.05),('pooled_stricter',.025),('condition_specific',.05)]:
            for cond in ['A','NA']:
                foldinfo=[]
                for fold in sorted(unique.PseudoFold.unique()):
                    train=unique[unique.PseudoFold.ne(fold)]
                    if policy=='condition_specific': train=train[train.PseudoCondition==cond]
                    held=unique[(unique.PseudoFold==fold)&(unique.PseudoCondition==cond)]
                    heldmatch=expanded[(expanded.PseudoFold==fold)&(expanded.PseudoCondition==cond)]
                    if train.empty or held.empty: raise ValueError(f'Empty train/heldout in {w} {direction} {policy} {cond} fold {fold}')
                    threshold=float(np.quantile(train.Score.to_numpy(float),1-alpha,method='higher'))
                    foldinfo.append((fold,threshold,train.CandidateBlockID.nunique(),len(held),int((held.Score>=threshold).sum()),len(heldmatch),int((heldmatch.Score>=threshold).sum())))
                final=float(np.median([v[1] for v in foldinfo]));unique_n=sum(v[3] for v in foldinfo);unique_yes=sum(v[4] for v in foldinfo);match_n=sum(v[5] for v in foldinfo);match_yes=sum(v[6] for v in foldinfo)
                rows.append({'Window_sec':w,'Transition':direction,'Control':cond,'Policy':policy,'Nominal_target':alpha,'Unique_heldout_blocks':unique_n,'Unique_block_rate':unique_yes/unique_n,'Matched_uses':match_n,'Matched_use_rate':match_yes/match_n,'Real_boundaries':len(real),'Real_detections':int((real.Score>=final).sum()),'Real_detection_rate':float((real.Score>=final).mean()),'Median_threshold_for_real':final})
                for f,t,train_n,held_n,held_yes,matched_n,matched_yes in foldinfo: thresholds.append({'Window_sec':w,'Transition':direction,'Control':cond,'Policy':policy,'Nominal_target':alpha,'Heldout_fold':f,'Training_blocks':train_n,'Heldout_unique_blocks':held_n,'Threshold':t,'Heldout_unique_rate':held_yes/held_n,'Heldout_matched_uses':matched_n,'Heldout_matched_rate':matched_yes/matched_n})
    return rows,thresholds

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input',required=True,type=Path);parser.add_argument('--output',type=Path,default=Path('day2_results'))
    parser.add_argument('--bootstrap',type=int,default=10000);parser.add_argument('--permutations',type=int,default=10000);parser.add_argument('--seed',type=int,default=20261204)
    args=parser.parse_args()
    if args.bootstrap<1000 or args.permutations<1000:parser.error('Use at least 1000 bootstrap and sign-flip draws')
    args.output.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(args.seed)
    allout={name:[] for name in ['matching_overview','matching_by_participant','matching_by_block','magnitude_summary','magnitude_by_participant','magnitude_distributions','calibration_sensitivity','calibration_by_fold','detection_risk_differences']}
    for w in WINDOWS:
        m=load(args.input,f'03_boundary_results/pseudo_matches_w{w}_rr20.csv.gz')
        ev=take_primary(load(args.input,f'03_boundary_results/_parts/evaluation_w{w}_rr20.csv.gz'),'CovIC_crossfit')
        rp=take_primary(load(args.input,f'03_boundary_results/_parts/raw_pseudo_candidate_scores_w{w}_rr20.csv.gz'),'CovIC')
        rr=take_primary(load(args.input,f'03_boundary_results/_parts/raw_real_scores_w{w}_rr20.csv.gz'),'CovIC')
        allout['detection_risk_differences'].extend(detection_pairs(ev,w,rng,args.bootstrap,args.permutations))
        for key,values in zip(['matching_overview','matching_by_participant','matching_by_block'],matching_audit(m,w)):allout[key].extend(values)
        for key,values in zip(['magnitude_summary','magnitude_by_participant','magnitude_distributions'],magnitude_pairs(ev,w,rng,args.bootstrap,args.permutations)):allout[key].extend(values)
        for key,values in zip(['calibration_sensitivity','calibration_by_fold'],calibration(m,rp,rr,w)):allout[key].extend(values)
    for name,rows in allout.items():pd.DataFrame(rows).to_csv(args.output/f'{name}.csv',index=False,float_format='%.8f')
    # Audit against saved V4 original cross-fit thresholds; raises if the reference is not reproduced.
    saved=load(args.input,'02_calibration/direction_specific_crossfit_thresholds.csv')
    saved=saved[(saved.RRThreshold==20)&(saved.Representation=='reduced')&(saved.SearchWindow=='post_only')&(saved.Method=='CovIC')]
    check=pd.DataFrame(allout['calibration_by_fold']);check=check[(check.Policy=='pooled_original')&(check.Control=='A')]
    joined=check.merge(saved,left_on=['Window_sec','Transition','Heldout_fold'],right_on=['WindowLength_sec','TransitionType','CalibrationFold'],validate='one_to_one')
    if len(joined)!=24 or not np.allclose(joined.Threshold_x.astype(float),joined.Threshold_y.astype(float),rtol=1e-8,atol=1e-8):raise ValueError('Original pooled threshold values do not match V4 archive: inspect calibration before interpreting outputs')
    meta={'input':str(args.input),'windows':list(WINDOWS),'rr_threshold_pct':20,'representation':'reduced','search':'post_only','detector':'CovIC','seed':args.seed,'bootstrap':args.bootstrap,'sign_flips':args.permutations,'interval':'unadjusted participant percentile bootstrap on participant-averaged paired differences','pvalues':'unadjusted two-sided participant sign-flip Monte Carlo; validity requires sign symmetry/exchangeability','calibration':'pseudo-block cross-fitting, not participant-held-out; policies applied to saved scores without refitting feature or covariance models','control':'stable A or stable NA video without boundary, does not control video change, orienting, or clip content','original_pooled_thresholds_reproduced':True}
    (args.output/'analysis_settings.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Saved to',args.output.resolve());print('\nMatching:');print(pd.DataFrame(allout['matching_overview']).to_string(index=False));print('\nMagnitudes:');print(pd.DataFrame(allout['magnitude_summary']).to_string(index=False));print('\nOriginal pooled thresholds matched V4:',len(joined),'folds')
if __name__=='__main__':
    try:main()
    except Exception as e:print('ERROR:',e,file=sys.stderr);sys.exit(1)
