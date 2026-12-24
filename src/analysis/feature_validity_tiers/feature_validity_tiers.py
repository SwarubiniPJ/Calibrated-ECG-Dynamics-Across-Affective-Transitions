#!/usr/bin/env python3
"""Day 5: Reviewer 2 comment 2 - feature-validity tiers (extends the Day 3 audit script).
New configurations T2-T5 use submatrices of the saved reduced covariance (same approach as mean_hr_rmssd).
Original Day 3 header: comments 5 and 9-12.
Example: python day3_reviewer_analysis.py --master 'Master_ECG_HRV_Features(2).csv' --v4 'Nature_Timing_Validated_Results_V4(3).zip' --output day3_results
Saved V4 normalized observations/covariance are reused; no peak or respiratory signal analysis is inferred.
"""
from __future__ import annotations
import argparse,hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
WINDOWS=(30,45,60)

def filehash(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()

def readraw(src,suffix):
 if src.is_file() and zipfile.is_zipfile(src):
  with zipfile.ZipFile(src) as z:
   n=[x for x in z.namelist() if x.endswith('/'+suffix) and not x.startswith('__MACOSX/')]
   if len(n)!=1:raise ValueError(f'Expected one {suffix}, found {len(n)}')
   return z.read(n[0])
 if src.is_dir():
  n=[p for p in src.rglob(Path(suffix).name) if p.as_posix().endswith(suffix)]
  if len(n)!=1:raise ValueError(f'Expected one {suffix}, found {len(n)}')
  return n[0].read_bytes()
 raise ValueError('V4 input must be a ZIP or extracted folder')

def csv(src,path,**kw):return pd.read_csv(io.BytesIO(readraw(src,path)),compression='gzip' if path.endswith('.gz') else None,keep_default_na=False,low_memory=False,**kw)

def stats(d,rng,boot,perms):
 d=np.asarray(d,float);n=len(d)
 if n<2 or not np.isfinite(d).all():raise ValueError('Incomplete participant contrasts')
 samples=d[rng.integers(0,n,size=(boot,n))].mean(axis=1);lo,hi=np.quantile(samples,[.025,.975]);sign=rng.choice([-1.,1.],size=(perms,n));p=(1+np.sum(np.abs((sign*d).mean(axis=1))>=abs(d.mean())))/(perms+1)
 return dict(N=n,Mean=d.mean(),Median=np.median(d),CI95_lower=lo,CI95_upper=hi,Sign_flip_P_unadjusted=p,Positive=int((d>0).sum()),Negative=int((d<0).sum()),Zero=int((d==0).sum()))

def prepare_quality(master,out):
 cols=['WindowID','Subject','Session','ConditionCode','WindowLength_sec','StepSize_sec','WindowValid','Num_RR_Raw','Num_RR_Clean','RR_Invalid','RR_HampelOutliers','RR_Corrected','RR_CorrectedPercent','SessionECGMissingPercent','StartTime_sec','EndTime_sec','SessionDuration_sec']
 d=pd.read_csv(master,usecols=cols,keep_default_na=False,low_memory=False)
 d=d[d.WindowLength_sec.isin(WINDOWS)&d.StepSize_sec.eq(5)].copy()
 d['WindowValid']=d.WindowValid.astype(str).str.lower().isin(['true','1','1.0'])
 for c in cols[7:]:d[c]=pd.to_numeric(d[c],errors='coerce')
 if d.WindowID.duplicated().any():raise ValueError('WindowIDs not unique in master')
 # Corrected intervals were replaced by interpolation; do not label cleaned intervals independent/unmodified.
 d['RR_not_corrected']=d.Num_RR_Raw-d.RR_Corrected
 ses=d[['Subject','Session','ConditionCode','SessionECGMissingPercent']].drop_duplicates()
 if ses.duplicated(['Subject','Session']).any():raise ValueError('Inconsistent session missingness')
 ses.to_csv(out/'session_input_ecg_missingness.csv',index=False)
 # Window quality near session edges is descriptive; it does not prove peak accuracy.
 edge=d[d.WindowValid & d.RR_CorrectedPercent.le(20)].copy()
 edge['Region']=np.select([edge.EndTime_sec.le(60),edge.StartTime_sec.ge(edge.SessionDuration_sec-60),(edge.StartTime_sec.ge(60)&edge.EndTime_sec.le(edge.SessionDuration_sec-60))],['first_60s','last_60s','interior'],default='crosses_region_boundary')
 edge=edge[edge.Region.ne('crosses_region_boundary')]
 er=edge.groupby(['WindowLength_sec','Subject','ConditionCode','Region'],as_index=False).agg(Windows=('WindowID','size'),Mean_correction_pct=('RR_CorrectedPercent','mean'),Median_correction_pct=('RR_CorrectedPercent','median'),Pct_windows_with_corrections=('RR_Corrected',lambda z:100*float((z>0).mean())))
 er.to_csv(out/'edge_quality_by_participant.csv',index=False,float_format='%.8f')
 for flag,label in [(d.WindowValid & d.RR_CorrectedPercent.le(20),'passing_20pct'),(d.WindowValid,'all_valid')]:
  x=d.loc[flag].copy()
  rows=[]
  for (w,condition),g in x.groupby(['WindowLength_sec','ConditionCode'],sort=True):
   row={'Window_sec':w,'Condition':condition,'Windows':len(g),'Subjects':g.Subject.nunique()}
   for c in ['Num_RR_Raw','Num_RR_Clean','RR_not_corrected','RR_CorrectedPercent']:
    z=g[c].dropna();row.update({f'{c}_median':z.median(),f'{c}_q1':z.quantile(.25),f'{c}_q3':z.quantile(.75),f'{c}_min':z.min(),f'{c}_max':z.max()})
   rows.append(row)
  pd.DataFrame(rows).to_csv(out/f'rr_by_window_and_condition_{label}.csv',index=False,float_format='%.8f')
  group=x.groupby(['WindowLength_sec','Subject','ConditionCode'],as_index=False).agg(Windows=('WindowID','size'),Median_RR_raw=('Num_RR_Raw','median'),Median_RR_clean=('Num_RR_Clean','median'),Median_RR_not_corrected=('RR_not_corrected','median'),Median_RR_correction_pct=('RR_CorrectedPercent','median'),Mean_RR_correction_pct=('RR_CorrectedPercent','mean'),Windows_with_RR_corrections=('RR_Corrected',lambda z:int((z>0).sum())))
  group.to_csv(out/f'rr_by_participant_and_condition_{label}.csv',index=False,float_format='%.8f')
 return d,ses

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--master',type=Path,required=True);p.add_argument('--v4',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('day3_results'));p.add_argument('--bootstrap',type=int,default=10000);p.add_argument('--permutations',type=int,default=10000);p.add_argument('--seed',type=int,default=20261205);a=p.parse_args()
 if a.bootstrap<1000 or a.permutations<1000:p.error('Use at least 1000 replicates')
 a.output.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(a.seed)
 manifest=json.loads(readraw(a.v4,'00_audit/analysis_manifest.json'));actual=filehash(a.master);expected=manifest['input_sha256']
 if actual!=expected:raise ValueError(f'Master input SHA-256 differs from V4 manifest: {actual} vs {expected}')
 features=json.loads(readraw(a.v4,'01_feature_representations/reduced_feature_list.json'));cor=csv(a.v4,'01_feature_representations/stable_reduced_candidate_spearman.csv',index_col=0)
 if len(features)!=12 or not set(features)<=set(cor.columns):raise ValueError('Saved reduced feature list/correlation mismatch')
 # This is the original 30-s primary selection sample; not a new 45/60-s correlation estimate.
 finalcor=cor.loc[features,features];finalcor.to_csv(a.output/'primary_reduced_spearman_w30.csv',float_format='%.8f')
 pairs=[]
 for i,f in enumerate(features):
  for g in features[i+1:]:pairs.append({'Feature_1':f,'Feature_2':g,'Spearman_rho':finalcor.loc[f,g],'Absolute_rho':abs(finalcor.loc[f,g])})
 pd.DataFrame(pairs).sort_values('Absolute_rho',ascending=False).to_csv(a.output/'primary_feature_correlation_pairs_w30.csv',index=False,float_format='%.8f')
 # Optional stricter screen within the original selected set, same 30-s selection correlations.
 reduced80=[]
 for f in features:
  if not reduced80 or max(abs(finalcor.loc[f,g]) for g in reduced80)<.8:reduced80.append(f)
 master,sessions=prepare_quality(a.master,a.output)
 all_boundary=[]; all_subject=[]; all_summary=[]; rrboundary=[]; validations=[]
 for w in WINDOWS:
  obs=csv(a.v4,f'03_boundary_results/real_boundary_observations_w{w}_rr20.csv.gz');scores=csv(a.v4,f'03_boundary_results/_parts/raw_real_scores_w{w}_rr20.csv.gz')
  scores=scores[(scores.Representation=='reduced')&(scores.Method=='CovIC')&(scores.SearchWindow=='post_only')][['BoundaryID','MahalanobisMagnitude']]
  covariance=np.loadtxt(io.BytesIO(readraw(a.v4,f'01_feature_representations/covariance_reduced_w{w}.csv')),delimiter=',')
  if covariance.shape!=(12,12) or not np.allclose(covariance,covariance.T):raise ValueError(f'Unexpected covariance matrix at {w}s')
  cols=[f+'_z' for f in features]
  for c in cols:obs[c]=pd.to_numeric(obs[c],errors='raise')
  if obs[cols].isna().any().any():raise ValueError('Nonfinite boundary features')
  configurations=[('primary_mean_full',features,'mean','full'),('median_full',features,'median','full'),('mean_diagonal',features,'mean','diagonal'),('mean_hr_rmssd', ['MeanHR','RMSSD'],'mean','full'),('mean_subset_absrho_lt_0_80',reduced80,'mean','full'),('T2_hr_rmssd_pnn50',['MeanHR','RMSSD','pNN50'],'mean','full'),('T3_validated_plus_ecg_morphology',['MeanHR','RMSSD','pNN50','ECG_Mean','ECG_STD','ECG_Skew','ECG_Kurtosis'],'mean','full'),('T4_unvalidated_only',['StdHR','MinHR','MaxHR','MADNN','pNN20'],'mean','full'),('T5_ecg_morphology_only',['ECG_Mean','ECG_STD','ECG_Skew','ECG_Kurtosis'],'mean','full')]
  for bid,g in obs.groupby('BoundaryID',sort=True):
   pre=g[g.RelativeCenter_sec<0];post=g[g.RelativeCenter_sec>=0]
   if pre.empty or post.empty:raise ValueError('Missing a boundary side')
   for label,used,loc,covtype in configurations:
    idx=[features.index(f) for f in used];c=covariance[np.ix_(idx,idx)];c=np.diag(np.diag(c)) if covtype=='diagonal' else c
    ccols=[f+'_z' for f in used];b=pre[ccols].to_numpy(float);d=post[ccols].to_numpy(float);x=(np.median(d,axis=0)-np.median(b,axis=0)) if loc=='median' else (d.mean(axis=0)-b.mean(axis=0));val=float(np.sqrt(max(0,x@np.linalg.pinv(c)@x)))
    all_boundary.append({'Window_sec':w,'BoundaryID':bid,'Subject':g.Subject.iloc[0],'Transition':g.TransitionType.iloc[0],'BoundaryOrder':g.BoundaryOrder.iloc[0],'Analysis':label,'Dimensions':len(used),'Magnitude':val})
  t=pd.DataFrame([x for x in all_boundary if x['Window_sec']==w and x['Analysis']=='primary_mean_full']);chk=t.merge(scores,on='BoundaryID',validate='one_to_one');err=float(np.max(abs(chk.Magnitude-chk.MahalanobisMagnitude)))
  if len(chk)!=133 or err>1e-7:raise ValueError(f'V4 magnitude reconstruction failed for {w}s: rows={len(chk)} maxerr={err}; verify covariance provenance')
  validations.append({'Window_sec':w,'Boundaries':len(chk),'Max_abs_difference':err})
  # Boundary windows may be reused by multiple transitions: deduplicate by WindowID before QC counts.
  obs=obs.drop_duplicates('WindowID');obs['Num_RR_Raw']=pd.to_numeric(obs.Num_RR_Raw);obs['RR_Corrected']=pd.to_numeric(obs.RR_Corrected);obs['RR_not_corrected']=obs.Num_RR_Raw-obs.RR_Corrected
  for c,g in obs.groupby('ConditionCode'):
   q=g.Num_RR_Raw;rrboundary.append({'Window_sec':w,'Condition':c,'Unique_windowIDs':len(g),'Median_RR_raw':q.median(),'Q1':q.quantile(.25),'Q3':q.quantile(.75),'Median_RR_not_corrected':g.RR_not_corrected.median(),'Median_correction_pct':pd.to_numeric(g.RR_CorrectedPercent).median()})
 boundary=pd.DataFrame(all_boundary)
 for (w,analysis),g in boundary.groupby(['Window_sec','Analysis'],sort=True):
  v=g.groupby(['Subject','Transition'],as_index=False).Magnitude.mean().pivot(index='Subject',columns='Transition',values='Magnitude').dropna()
  if len(v)!=19:raise ValueError(f'Expected 19 paired subjects in {w}/{analysis}')
  delta=v.A_to_NA-v.NA_to_A
  all_summary.append({'Window_sec':w,'Analysis':analysis,'Mean_NA_to_A':v.NA_to_A.mean(),'Mean_A_to_NA':v.A_to_NA.mean(),'Ratio_A_over_NA':v.A_to_NA.mean()/v.NA_to_A.mean(),**stats(delta,rng,a.bootstrap,a.permutations)})
  all_subject.extend([{'Window_sec':w,'Analysis':analysis,'Subject':str(i),'NA_to_A':row.NA_to_A,'A_to_NA':row.A_to_NA,'Difference':row.A_to_NA-row.NA_to_A} for i,row in v.iterrows()])
 for name,data in [('sensitivity_boundary_magnitudes',all_boundary),('sensitivity_participant_contrasts',all_subject),('sensitivity_summary',all_summary),('boundary_window_rr_summary',rrboundary),('primary_reconstruction_check',validations)]:pd.DataFrame(data).to_csv(a.output/(name+'.csv'),index=False,float_format='%.8g')
 meta={'master_sha256':actual,'manifest_sha256':expected,'sha256_matches':True,'seed':a.seed,'bootstrap':a.bootstrap,'permutations':a.permutations,'primary_features':features,'subset_absrho_0_80_within_original_features':reduced80,'correlation':'original saved 30-second primary-selection Spearman matrix, not a 45/60-s correlation estimate','sensitivity':'exploratory post-hoc; original fixed normalization; reduced subsets use submatrices of full reduced Ledoit-Wolf covariance, not independently fitted shrinkage covariance; no cross-fit or detector refitting','intervals_pvalues':'unadjusted participant percentile bootstrap and two-sided Monte Carlo sign flip; sign symmetry/exchangeability assumption','rr_counts':'cleaned counts include interpolated RR intervals; overlapping windows repeated; do not sum as unique beats','missingness':'computed on input preprocessed session CSV, not original raw ECG','r_peak_corrections':'internal NeuroKit2 peak correction counts unavailable in master feature table','respiration':'no respiration observations or quality plots included; no quantitative quality assertion'}
 (a.output/'analysis_settings.json').write_text(json.dumps(meta,indent=2)+'\n')
 print('Saved:',a.output.resolve(),'\nOriginal magnitude reconstruction:',pd.DataFrame(validations).to_string(index=False));print('\nSensitivity summary:');print(pd.DataFrame(all_summary).to_string(index=False));print('\nSession-level missingness: ',sessions.SessionECGMissingPercent.describe().to_string());print('\nFeatures retained at rho < .80:',reduced80)
if __name__=='__main__':
 try:main()
 except Exception as e:print('ERROR:',e,file=sys.stderr);sys.exit(1)
