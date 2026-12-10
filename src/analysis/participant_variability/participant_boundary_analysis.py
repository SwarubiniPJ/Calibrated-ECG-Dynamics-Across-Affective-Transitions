#!/usr/bin/env python3
"""Reviewer comments 1–3: analysis of saved V4 boundary magnitudes.

Example:
  python day1_reviewer_analysis.py --input '/path/Nature_Timing_Validated_Results_V4(3).zip' --output day1_results
Input can also be the extracted Nature_Timing_Validated_Results_V4 folder.
This is a post-hoc descriptive and sensitivity analysis, not a new primary test.
"""
from __future__ import annotations
import argparse, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WINDOWS=(30,45,60)
DIRS={'A_to_NA':'A-to-NA','NA_to_A':'NA-to-A'}
EXPECTED={1:'A_to_NA',2:'NA_to_A',3:'A_to_NA',4:'NA_to_A',5:'A_to_NA',6:'NA_to_A',7:'A_to_NA'}

def load_window(source: Path, w: int) -> pd.DataFrame:
    name=f'03_boundary_results/_parts/raw_real_scores_w{w}_rr20.csv.gz'
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as z:
            matches=[n for n in z.namelist() if n.endswith('/'+name) and not n.startswith('__MACOSX/')]
            if len(matches)!=1:
                raise ValueError(f'Expected one archive member ending in {name}; found {len(matches)}')
            with z.open(matches[0]) as fh:
                df=pd.read_csv(io.BytesIO(fh.read()),compression='gzip',keep_default_na=False)
    elif source.is_dir():
        candidates=list(source.rglob(f'raw_real_scores_w{w}_rr20.csv.gz'))
        if len(candidates)!=1:
            raise ValueError(f'Expected one {name} below {source}; found {len(candidates)}')
        df=pd.read_csv(candidates[0],compression='gzip',keep_default_na=False)
    else: raise ValueError(f'Input is not a ZIP archive or directory: {source}')
    needed=['BoundaryID','BoundaryKind','Subject','TransitionType','BoundaryOrder','WindowLength_sec','RRThreshold','Representation','SearchWindow','Method','MahalanobisMagnitude']
    missing=set(needed)-set(df.columns)
    if missing: raise ValueError(f'Missing columns in {name}: {sorted(missing)}')
    mask=(df.BoundaryKind.eq('Real') & df.Representation.eq('reduced') & df.SearchWindow.eq('post_only') & df.Method.eq('CovIC'))
    df=df.loc[mask,needed].copy()
    df['MahalanobisMagnitude']=pd.to_numeric(df['MahalanobisMagnitude'],errors='coerce')
    if df.empty or df.MahalanobisMagnitude.isna().any(): raise ValueError(f'No valid primary magnitude data for {w}s')
    if not df.WindowLength_sec.eq(w).all() or not np.isclose(df.RRThreshold.astype(float),20).all(): raise ValueError('Unexpected analysis settings')
    if df.duplicated(['Subject','BoundaryOrder']).any(): raise ValueError(f'Duplicate participant/boundary records at {w}s')
    if any(EXPECTED.get(int(x.BoundaryOrder))!=x.TransitionType for x in df.itertuples()): raise ValueError('Unexpected sequence or transition labels')
    counts=df.groupby('Subject').BoundaryOrder.agg(lambda s:set(s.astype(int)))
    if len(counts)!=19 or not counts.map(lambda x:x==set(EXPECTED)).all():
        raise ValueError(f'{w}s does not have 19 complete participants with all seven boundaries; examine missing data rather than assuming the prior results apply.')
    return df.sort_values(['Subject','BoundaryOrder']).reset_index(drop=True)

def paired(subject_table: pd.DataFrame, rng: np.random.Generator, boot: int, perm: int):
    p=subject_table.pivot(index='Subject',columns='TransitionType',values='MahalanobisMagnitude').reindex(columns=['NA_to_A','A_to_NA']).dropna()
    d=(p['A_to_NA']-p['NA_to_A']).to_numpy(float); n=len(d)
    if n<2: raise ValueError('Too few paired participants')
    bs=rng.integers(0,n,size=(boot,n)); lo,hi=np.quantile(d[bs].mean(axis=1),[.025,.975])
    signs=rng.choice(np.array([-1.,1.]),size=(perm,n)); null=(signs*d).mean(axis=1)
    pval=(1+np.count_nonzero(np.abs(null)>=abs(d.mean())))/(perm+1)
    return {'Participants':n,'Mean_NA_to_A':p.NA_to_A.mean(),'Mean_A_to_NA':p.A_to_NA.mean(),'Mean_Difference':d.mean(),'Median_Difference':np.median(d),'CI95_Lower':lo,'CI95_Upper':hi,'SignFlip_P_unadjusted':pval,'Positive':int((d>0).sum()),'Negative':int((d<0).sum()),'Zero':int((d==0).sum())}

def subject_means(df):
    return df.groupby(['Subject','TransitionType'],as_index=False).MahalanobisMagnitude.mean()

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input',type=Path,required=True,help='V4 results ZIP or extracted V4 directory')
    ap.add_argument('--output',type=Path,default=Path('day1_results'))
    ap.add_argument('--bootstrap',type=int,default=10000)
    ap.add_argument('--permutations',type=int,default=10000)
    ap.add_argument('--seed',type=int,default=20261203)
    args=ap.parse_args()
    if args.bootstrap<1000 or args.permutations<1000: ap.error('Use at least 1000 bootstrap and permutation replicates.')
    args.output.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(args.seed)
    data=pd.concat([load_window(args.input,w) for w in WINDOWS],ignore_index=True)
    data.to_csv(args.output/'boundary_level_data.csv',index=False)
    records=[]; paired_frames=[]; boundary_rows=[]; sensitivity=[]
    for w in WINDOWS:
        d=data[data.WindowLength_sec.eq(w)]
        m=subject_means(d); p=m.pivot(index='Subject',columns='TransitionType',values='MahalanobisMagnitude').reset_index()
        p['Difference_A_to_NA_minus_NA_to_A']=p['A_to_NA']-p['NA_to_A'];p.insert(0,'WindowLength_sec',w);paired_frames.append(p)
        records.append({'WindowLength_sec':w,**paired(m,rng,args.bootstrap,args.permutations)})
        for order,g in d.groupby('BoundaryOrder',sort=True):
            v=g.MahalanobisMagnitude.to_numpy(float); ii=rng.integers(0,len(v),size=(args.bootstrap,len(v))); lo,hi=np.quantile(v[ii].mean(axis=1),[.025,.975])
            boundary_rows.append({'WindowLength_sec':w,'BoundaryOrder':int(order),'PreSession':int(order),'PostSession':int(order)+1,'TransitionType':EXPECTED[int(order)],'Participants':len(v),'MeanMagnitude':v.mean(),'MedianMagnitude':np.median(v),'CI95_Lower':lo,'CI95_Upper':hi})
        for order in range(1,8):
            subset=d[d.BoundaryOrder.ne(order)]
            stats=paired(subject_means(subset),rng,args.bootstrap,args.permutations)
            sensitivity.append({'WindowLength_sec':w,'OmittedBoundary':order,'OmittedTransition':EXPECTED[order], 'Analysis':'balanced_3_vs_3' if order in [1,3,5,7] else 'omit_one_NA_to_A_4_vs_2',**stats})
    participants=pd.concat(paired_frames,ignore_index=True); summaries=pd.DataFrame(records); boundaries=pd.DataFrame(boundary_rows); sens=pd.DataFrame(sensitivity)
    for name,frame in [('participant_direction_means.csv',participants),('primary_contrast_summary.csv',summaries),('boundary_position_summary.csv',boundaries),('leave_one_boundary_out.csv',sens)]: frame.to_csv(args.output/name,index=False,float_format='%.8f')
    fig,axs=plt.subplots(1,3,figsize=(12,4.2),layout='constrained')
    for ax,w in zip(axs,WINDOWS):
        t=participants[participants.WindowLength_sec.eq(w)].sort_values('Difference_A_to_NA_minus_NA_to_A');y=np.arange(len(t));ax.axvline(0,color='black',lw=.8);ax.scatter(t.Difference_A_to_NA_minus_NA_to_A,y,c=np.where(t.Difference_A_to_NA_minus_NA_to_A>=0,'#126b80','#b84d3b'),s=27);ax.set_yticks(y,labels=t.Subject,fontsize=7);ax.set_title(f'{w}-second windows');ax.set_xlabel('A-to-NA minus NA-to-A magnitude');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Participant-level differences (19 participants)');fig.savefig(args.output/'participant_differences.png',dpi=300);fig.savefig(args.output/'participant_differences.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4.2),sharey=True,layout='constrained')
    for ax,w in zip(axs,WINDOWS):
        t=boundaries[boundaries.WindowLength_sec.eq(w)].sort_values('BoundaryOrder')
        for q in t.itertuples():
            color='#126b80' if q.TransitionType=='A_to_NA' else '#b84d3b';ax.errorbar(q.BoundaryOrder,q.MeanMagnitude,yerr=[[q.MeanMagnitude-q.CI95_Lower],[q.CI95_Upper-q.MeanMagnitude]],fmt='o',color=color,capsize=3)
        ax.set_xticks(range(1,8));ax.set_xlabel('Boundary order');ax.set_title(f'{w}-second windows');ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel('Mean Mahalanobis magnitude');fig.suptitle('Boundary magnitude; 95% participant-bootstrap intervals\nBlue: A-to-NA; red: NA-to-A');fig.savefig(args.output/'boundary_magnitudes.png',dpi=300);fig.savefig(args.output/'boundary_magnitudes.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=True,layout='constrained')
    for ax,w in zip(axs,WINDOWS):
        t=sens[(sens.WindowLength_sec==w)&(sens.Analysis=='balanced_3_vs_3')].sort_values('OmittedBoundary');ax.axvline(0,color='black',lw=.8)
        for i,q in enumerate(t.itertuples()): ax.errorbar(q.Mean_Difference,i,xerr=[[q.Mean_Difference-q.CI95_Lower],[q.CI95_Upper-q.Mean_Difference]],fmt='o',color='#126b80',capsize=3)
        ax.set_yticks(range(4),labels=[f'Omit {v}' for v in t.OmittedBoundary]);ax.invert_yaxis();ax.set_title(f'{w}-second windows');ax.set_xlabel('A-to-NA minus NA-to-A');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Balanced 3-versus-3 sensitivity; unadjusted 95% participant-bootstrap intervals');fig.savefig(args.output/'balanced_sensitivity.png',dpi=300);fig.savefig(args.output/'balanced_sensitivity.pdf');plt.close(fig)
    metadata={'input':str(args.input),'windows_seconds':list(WINDOWS),'rr_threshold_percent':20,'representation':'reduced','method':'CovIC','search_window':'post_only','bootstrap_replicates':args.bootstrap,'permutation_replicates':args.permutations,'random_seed':args.seed,'interval':'participant percentile bootstrap, unadjusted','p_values':'Monte Carlo participant sign-flip, two-sided, unadjusted','note':'Exploratory post-hoc checks reuse saved V4 magnitude and covariance; not end-to-end refits. Fixed clip order prohibits causal separation.'}
    (args.output/'analysis_settings.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Saved files to:',args.output.resolve());print('\nPrimary contrast (new bootstrap and random seed):');print(summaries.to_string(index=False));print('\nBalanced sensitivity:');print(sens[sens.Analysis.eq('balanced_3_vs_3')][['WindowLength_sec','OmittedBoundary','Mean_Difference','CI95_Lower','CI95_Upper','SignFlip_P_unadjusted']].to_string(index=False))
if __name__=='__main__':
    try: main()
    except Exception as exc: print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
