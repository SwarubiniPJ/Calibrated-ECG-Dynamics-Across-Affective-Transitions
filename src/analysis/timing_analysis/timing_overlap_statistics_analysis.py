#!/usr/bin/env python3
"""Day 4 audit for comments 13, 16, 17, 18 and 19.
Inputs: original V4 results ZIP or extracted results folder; the code does not modify inputs.
Example: python day4_reviewer_analysis.py --input '/content/Nature_Timing_Validated_Results_V4(3).zip' --output /content/day4_results
"""
from __future__ import annotations
import argparse,io,json,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
WINDOWS=(30,45,60)

def readbytes(root,suffix):
 if root.is_file() and zipfile.is_zipfile(root):
  with zipfile.ZipFile(root) as z:
   found=[n for n in z.namelist() if n.endswith('/'+suffix) and not n.startswith('__MACOSX/')]
   if len(found)!=1:raise ValueError(f'Expected exactly one {suffix}; found {len(found)}')
   return z.read(found[0])
 if root.is_dir():
  found=[f for f in root.rglob(Path(suffix).name) if f.as_posix().endswith(suffix)]
  if len(found)!=1:raise ValueError(f'Expected exactly one {suffix}; found {len(found)}')
  return found[0].read_bytes()
 raise ValueError('Input must be a V4 results ZIP or extracted directory')

def readcsv(root,suffix):return pd.read_csv(io.BytesIO(readbytes(root,suffix)),compression='gzip' if suffix.endswith('.gz') else None,keep_default_na=False,low_memory=False)

def holm(values):
 v=np.asarray(values,float);o=np.argsort(v);adjusted=np.minimum(1,np.maximum.accumulate((len(v)-np.arange(len(v)))*v[o]));out=np.empty(len(v));out[o]=adjusted;return out

def exact_signflip(d):
 # Enumerates all 2^19 paired-participant sign assignments; 1e-12 tolerance for equal |test statistic| ties.
 d=np.asarray(d,float); sums=np.array([0.])
 for a in d:sums=np.concatenate((sums+a,sums-a))
 return float(np.mean(np.abs(sums)>=abs(d.sum())-1e-12))

def keep_spaced(times,stride):
 # Greedy maximum-cardinality thinning within each side; keeps early centers.
 out=[]
 for side in (times[times<0],times[times>=0]):
  selected=[]
  for t in sorted(side):
   if not selected or t-selected[-1]>=stride-1e-7:selected.append(t)
  out.extend(selected)
 return np.sort(np.array(out))

def coverage(obs,window):
 rows=[]
 for boundary,g in obs.groupby('BoundaryID',sort=True):
  times=np.sort(pd.to_numeric(g.RelativeCenter_sec).to_numpy(float));
  for stride in sorted({5,10,15,window}):
   t=keep_spaced(times,stride); pre=int((t<0).sum());post=int((t>=0).sum());n=len(t)
   splits=[j for j in range(5,n-5+1) if j<n and 0<=t[j]<=60]
   rows.append({'Window_sec':window,'BoundaryID':boundary,'Subject':g.Subject.iloc[0],'Transition':g.TransitionType.iloc[0],'Spacing_sec':stride,'Nonoverlap':stride>=window,'Pre_count':pre,'Post_count':post,'Retains_five_per_side':pre>=5 and post>=5,'Candidate_splits':len(splits),'Can_score_post_only':len(splits)>0})
 return rows

def score_cov(times, matrix, inv_cov, rho, spacing):
    selected=keep_spaced(times,spacing)
    ix=[int(np.where(np.isclose(times,t,atol=1e-8))[0][0]) for t in selected]
    x=matrix[ix]; n,d=x.shape
    splits=[j for j in range(5,n-5+1) if j<n and 0<=selected[j]<=60]
    if not splits:return np.nan
    def cost(y):
        residual=y-y.mean(axis=0,keepdims=True)
        return float(np.einsum('ij,jk,ik->',residual,inv_cov,residual))
    q0=cost(x); q1=min(cost(x[:j])+cost(x[j:]) for j in splits)
    rho_at_spacing=rho**(spacing/5.0)
    neff=float(np.clip(n*(1-rho_at_spacing)/(1+rho_at_spacing),2.,float(n)))
    return q0-q1-(d+1)*np.log(neff)

def overlap_30_recalibrated(root):
    # Diagnostic for 30-s windows only. The AR(1) rho^2 rule is an explicit approximation.
    features=json.loads(readbytes(root,'01_feature_representations/reduced_feature_list.json'))
    cols=[f+'_z' for f in features]
    cov=np.loadtxt(io.BytesIO(readbytes(root,'01_feature_representations/covariance_reduced_w30.csv')),delimiter=',');inv=np.linalg.pinv(cov)
    real=readcsv(root,'03_boundary_results/real_boundary_observations_w30_rr20.csv.gz')
    pseudo=readcsv(root,'03_boundary_results/pseudo_boundary_observations_w30_rr20.csv.gz')
    raw=readcsv(root,'03_boundary_results/_parts/raw_real_scores_w30_rr20.csv.gz')
    raw=raw[(raw.Representation=='reduced')&(raw.Method=='CovIC')&(raw.SearchWindow=='post_only')]
    rhos=pd.to_numeric(raw.EstimatedLag1Rho).unique()
    if len(rhos)!=1:raise ValueError('Unexpected variation in 5-second rho')
    rho=float(rhos[0]); m=readcsv(root,'03_boundary_results/pseudo_matches_w30_rr20.csv.gz')
    results=[];checks=[]
    for spacing in [5,10]:
        rs=[]
        for bid,g in real.groupby('BoundaryID',sort=True):
            g=g.sort_values('RelativeCenter_sec');v=score_cov(g.RelativeCenter_sec.to_numpy(float),g[cols].to_numpy(float),inv,rho,spacing)
            rs.append({'BoundaryID':bid,'Subject':g.Subject.iloc[0],'TransitionType':g.TransitionType.iloc[0],'Score_new':v})
        rs=pd.DataFrame(rs)
        if spacing==5:
            validation=rs.merge(raw[['BoundaryID','Score']],on='BoundaryID',validate='one_to_one');e=np.abs(validation.Score_new-validation.Score).max()
            if len(validation)!=133 or e>1e-6:raise ValueError(f'5-second score reconstruction failed: {e}')
            checks.append({'validation':'original_5s_score_reproduction','max_abs_error':float(e),'boundaries':len(validation)})
        ps=[]
        for candidate,g in pseudo.groupby('CandidateID',sort=True):
            g=g.sort_values('RelativeCenter_sec');v=score_cov(g.RelativeCenter_sec.to_numpy(float),g[cols].to_numpy(float),inv,rho,spacing)
            ps.append({'CandidateID':candidate,'Score_new':v})
        ps=pd.DataFrame(ps);valid=ps.dropna(subset=['Score_new']);expanded=m.merge(valid,on='CandidateID',how='inner',validate='many_to_one')
        for direction in ['A_to_NA','NA_to_A']:
            g=expanded[expanded.TransitionType==direction];u=g.sort_values('MatchScore').drop_duplicates(['CandidateBlockID','PseudoCondition','PseudoFold']);r=rs[(rs.TransitionType==direction)&rs.Score_new.notna()];fold=[]
            for f in sorted(u.PseudoFold.unique()):
                train=u[u.PseudoFold!=f]; held=u[u.PseudoFold==f]
                threshold=float(np.quantile(train.Score_new,.95,method='higher'));fold.append(threshold)
                for cond in ['A','NA']:
                    h=held[held.PseudoCondition==cond]
                    results.append({'Window_sec':30,'Spacing_sec':spacing,'Assumed_rho':rho**(spacing/5),'Direction':direction,'Condition':cond,'Fold':int(f),'Train_unique_blocks':len(train),'Heldout_unique_blocks':len(h),'Heldout_detections':int((h.Score_new>=threshold).sum()),'Heldout_threshold':threshold,'Real_eligible':len(r),'Real_detected_final':np.nan,'Final_threshold':np.nan,'Total_matched_uses':int(((expanded.TransitionType==direction)&(expanded.PseudoCondition==cond)).sum())})
            final=float(np.median(fold));det=int((r.Score_new>=final).sum())
            for item in results:
                if item['Spacing_sec']==spacing and item['Direction']==direction:item['Real_detected_final']=det;item['Final_threshold']=final
    return results,checks

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,default=Path('day4_results'));ap.add_argument('--bootstrap',type=int,default=10000);ap.add_argument('--seed',type=int,default=20261206);args=ap.parse_args()
 if args.bootstrap<1000:ap.error('Use at least 1000 bootstrap resamples')
 args.output.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(args.seed)
 coverage_data=[]; reps=[];orig_scores=[]
 for w in WINDOWS:
  obs=readcsv(args.input,f'03_boundary_results/real_boundary_observations_w{w}_rr20.csv.gz');coverage_data.extend(coverage(obs,w))
  z=readcsv(args.input,f'03_boundary_results/_parts/raw_real_scores_w{w}_rr20.csv.gz')
  z=z[(z.BoundaryKind=='Real')&(z.Representation.isin(['all23','reduced','heart_rate_rr','hrv','ecg_morphology','independent_pca']))&(z.Method=='CovIC')&(z.SearchWindow=='post_only')].copy()
  if z.duplicated(['BoundaryID','Representation']).any():raise ValueError('Duplicate boundary/representation rows')
  for rep,g in z.groupby('Representation',sort=True):
   for field,outcome in [('MahalanobisMagnitude','Mahalanobis magnitude'),('MeanAbsStandardizedChange','Mean absolute standardized change')]:
    p=g.groupby(['Subject','TransitionType'])[field].mean().unstack().dropna().sort_index()
    if len(p)!=19:raise ValueError(f'Expected 19 paired participants for {w} {rep} {outcome}')
    v=(p.A_to_NA-p.NA_to_A).to_numpy(float); n=len(v); bootstrap=v[rng.integers(0,n,size=(args.bootstrap,n))].mean(axis=1);lo,hi=np.quantile(bootstrap,[.025,.975]);reps.append({'Window_sec':w,'Representation':rep,'Outcome':outcome,'Participants':n,'Mean_NA_to_A':p.NA_to_A.mean(),'Mean_A_to_NA':p.A_to_NA.mean(),'Mean_Difference':v.mean(),'CI95_lower_unadjusted':lo,'CI95_upper_unadjusted':hi,'Exact_signflip_P':exact_signflip(v),'Assignments':2**n})
    for sub,row in p.iterrows():orig_scores.append({'Window_sec':w,'Representation':rep,'Outcome':outcome,'Subject':sub,'NA_to_A':row.NA_to_A,'A_to_NA':row.A_to_NA,'Difference':row.A_to_NA-row.NA_to_A})
 res=pd.DataFrame(reps)
 for out,g in res.groupby('Outcome'):
  res.loc[g.index,'Holm18_P']=holm(g.Exact_signflip_P)
  ix=g[g.Representation=='reduced'].index;res.loc[ix,'Holm3_P']=holm(res.loc[ix,'Exact_signflip_P'])
 res.to_csv(args.output/'canonical_representation_results.csv',index=False,float_format='%.9f');res[res.Representation=='reduced'].to_csv(args.output/'canonical_primary_results.csv',index=False,float_format='%.9f');pd.DataFrame(orig_scores).to_csv(args.output/'canonical_participant_means.csv',index=False,float_format='%.9f')
 diag, diagcheck=overlap_30_recalibrated(args.input);pd.DataFrame(diag).to_csv(args.output/'overlap_30s_recalibration_by_fold.csv',index=False,float_format='%.8f');pd.DataFrame(diagcheck).to_csv(args.output/'overlap_30s_score_validation.csv',index=False);dd=pd.DataFrame(diag);dg=dd.groupby(['Spacing_sec','Direction','Condition'],as_index=False).agg(Unique_heldout_blocks=('Heldout_unique_blocks','sum'),Heldout_detections=('Heldout_detections','sum'),Real_eligible=('Real_eligible','first'),Real_detected=('Real_detected_final','first'),Matched_uses=('Total_matched_uses','first'),Final_threshold=('Final_threshold','first'));dg['Heldout_control_rate']=dg.Heldout_detections/dg.Unique_heldout_blocks;dg['Real_detection_rate']=dg.Real_detected/dg.Real_eligible;dg.to_csv(args.output/'overlap_30s_recalibration_summary.csv',index=False,float_format='%.8f')
 cov=pd.DataFrame(coverage_data);cov.to_csv(args.output/'overlap_feasibility_by_boundary.csv',index=False);o=cov.groupby(['Window_sec','Spacing_sec','Nonoverlap'],as_index=False).agg(Boundaries=('BoundaryID','size'),Participants=('Subject','nunique'),Median_pre=('Pre_count','median'),Median_post=('Post_count','median'),Keep_5_each=('Retains_five_per_side','sum'),Eligible_post_split=('Can_score_post_only','sum'));o.to_csv(args.output/'overlap_feasibility_summary.csv',index=False)
 # Primary timing family = 3 windows x 2 directions x 2 representations, departure magnitude and post-only.
 timing=readcsv(args.input,'04_inference/population_shared_timing_summary.csv');timing=timing[(timing.RRThreshold==20)&(timing.Endpoint=='departure_magnitude')&(timing.SearchWindow=='post_only')&(timing.Representation.isin(['reduced','independent_pca']))].copy()
 if len(timing)!=12:raise ValueError(f'Expected 12 timing tests, found {len(timing)}')
 timing['Holm12_recomputed']=holm(timing.DualControlPValue.to_numpy(float));timing.to_csv(args.output/'timing_12test_multiplicity.csv',index=False)
 null=readcsv(args.input,'04_inference/population_shared_timing_pseudo_null.csv.gz');null=null[(null.RRThreshold==20)&(null.Endpoint=='departure_magnitude')&(null.SearchWindow=='post_only')&(null.Representation.isin(['reduced','independent_pca']))].copy()
 keys=['WindowLength_sec','Representation','TransitionType','PseudoCondition','CandidateTime_sec'];dist=null.groupby(keys,as_index=False).size().rename(columns={'size':'Draws_at_candidate'});tot=dist.groupby(keys[:-1],as_index=False).Draws_at_candidate.sum().rename(columns={'Draws_at_candidate':'Total_draws'});dist=dist.merge(tot,on=keys[:-1]);dist['Percent']=100*dist.Draws_at_candidate/dist.Total_draws;dist.to_csv(args.output/'timing_control_candidate_distributions.csv',index=False,float_format='%.6f')
 first=dist.groupby(keys[:-1],as_index=False).CandidateTime_sec.min().rename(columns={'CandidateTime_sec':'First_eligible_center_sec'});first=first.merge(dist,left_on=keys[:-1]+['First_eligible_center_sec'],right_on=keys);first.to_csv(args.output/'timing_control_first_candidate_summary.csv',index=False,float_format='%.6f')
 sim=readcsv(args.input,'02_calibration/simulation_power_timing_all.csv');sim=sim[(sim.Representation=='reduced')&(sim.SearchWindow=='post_only')&(sim.Method=='CovIC')&(np.isclose(pd.to_numeric(sim.AffectedFraction),.5))&(pd.to_numeric(sim.EffectSizeSD).isin([.5,1.,1.5]))].copy()
 if sim.empty:raise ValueError('No primary simulation settings found')
 sim.to_csv(args.output/'simulation_power_by_change_position.csv',index=False)
 # Weighted across early/middle/late conditions; original 100 simulations per position; no interpolation.
 sim['detections']=sim.DetectionPower*sim.Simulations
 ss=sim.groupby(['WindowLength_sec','ChangeShape','EffectSizeSD'],as_index=False).agg(Simulations=('Simulations','sum'),Detections=('detections','sum'),Positions=('ChangePosition','nunique'));ss['Detection_power_pct']=100*ss.Detections/ss.Simulations;ss.to_csv(args.output/'simulation_power_summary.csv',index=False,float_format='%.6f')
 meta={'seed':args.seed,'bootstrap_replicates':args.bootstrap,'primary_configuration':'reduced features, RR<=20%, CovIC, post-only, fixed saved V4 boundary magnitude','pvalues':'exact two-sided 2^19 participant sign flips; requires sign symmetry/exchangeability under null','ci':'unadjusted percentile bootstrap of 19 participant differences; no pipeline refit','multiplicity':'Holm 3 across window lengths per outcome for reduced primary, Holm 18 across six representations x three windows per outcome','timing':'saved pooled pseudo control draw distribution; proportions are Monte Carlo draws, not independent participant sample sizes','overlap':'feasibility audit for all windows; recalibrated 30-s/10-s-step analysis uses AR(1) approximation rho10=rho5^2 and saved covariance, recalibrated on thinned controls; retains overlap; no full pipeline refit or independence proof','simulation':'reduced, 50% affected dimensions, post-only, covariance-aware IC; means pooled across early/middle/late simulated change positions; simulation-model specific','no_multiple_comparison_claim':'unadjusted CIs are not equivalent to Holm-adjusted P values'}
 (args.output/'analysis_settings.json').write_text(json.dumps(meta,indent=2)+'\n')
 print('Output:',args.output.resolve());print('\nOverlap feasibility:\n',o.to_string(index=False));print('\nFirst eligible pooled timing control candidate:\n',first[['WindowLength_sec','Representation','TransitionType','PseudoCondition','First_eligible_center_sec','Draws_at_candidate','Total_draws','Percent']].to_string(index=False));print('\nCanonical primary:\n',res[(res.Representation=='reduced')&(res.Outcome=='Mahalanobis magnitude')].to_string(index=False));print('\nSimulation summary:\n',ss.to_string(index=False))
if __name__=='__main__':
 try:main()
 except Exception as e:print('ERROR:',e,file=sys.stderr);sys.exit(1)
