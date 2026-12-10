#!/usr/bin/env python3
"""Respiratory-rate sensitivity on saved ECG boundary magnitudes. No input files modified."""
import argparse, io, json, re, zipfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, find_peaks, periodogram
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FS=500; LOW=.04; HIGH=.4; ORDER=2; PEAK_MIN_BPM=5; PEAK_MAX_BPM=24
DURS=np.array([196,119,218,97,317,231,882,420]); OFFSETS=np.r_[0,np.cumsum(DURS[:-1])]*FS
MIN_PEAKS=4; MAX_CV=.5; MIN_PERIODICITY=.3; PROM=.15; MIN_WINDOWS=5

class Source:
 def __init__(self,p):
  self.p=Path(p); self.zip=zipfile.ZipFile(p) if self.p.is_file() else None
 def read(self,relative,usecols):
  if self.zip:
   paths=[n for n in self.zip.namelist() if n.endswith('/'+relative) and not n.startswith('__MACOSX/')]
   if len(paths)!=1: raise ValueError(f'Expected one {relative}, got {len(paths)}')
   with self.zip.open(paths[0]) as f:return pd.read_csv(f,usecols=usecols,compression='gzip',keep_default_na=False)
  paths=list(self.p.glob('**/'+relative))
  if len(paths)!=1:raise ValueError(f'Expected one {relative}, got {len(paths)}')
  return pd.read_csv(paths[0],usecols=usecols,keep_default_na=False)

def peak_rate(v,polarity=1,prom=PROM):
 amplitude=np.percentile(v,95)-np.percentile(v,5)
 if not np.isfinite(amplitude) or amplitude<1e-8:return np.nan,0,np.nan,'flat'
 peaks,_=find_peaks(polarity*v,distance=int(np.ceil(10*60/PEAK_MAX_BPM)),prominence=amplitude*prom)
 intervals=np.diff(peaks)/10
 if len(peaks)<MIN_PEAKS:return np.nan,len(peaks),np.nan,'fewer_than_four_peaks'
 rate=60/np.median(intervals);cv=np.std(intervals)/np.mean(intervals)
 if not PEAK_MIN_BPM<=rate<=PEAK_MAX_BPM:return rate,len(peaks),cv,'rate_outside_5_24_bpm'
 if cv>MAX_CV:return rate,len(peaks),cv,'interval_cv_above_0.5'
 return rate,len(peaks),cv,'pass'

def spectral_rate(v):
 freqs,power=periodogram(v,fs=10,window='hann',detrend='linear',nfft=2048)
 ix=np.flatnonzero((freqs>=LOW)&(freqs<=HIGH));return float(freqs[ix[np.argmax(power[ix])]]*60)

def read_mat(z,filename):
 d=loadmat(io.BytesIO(z.read(filename)));labels=[str(v).strip() for v in np.ravel(d['labels'])];x=d['data'];
 if float(np.ravel(d['isi'])[0])!=2 or 'Respiration' not in labels:raise ValueError(f'Unexpected channels/sampling in {filename}: {labels}')
 return x[:,labels.index('Respiration')], x[:,next(i for i,n in enumerate(labels) if 'ECG' in n.upper())],labels

def make_windows(zipmat,source,out):
 allobs=[]
 for w in [30,45,60]:
  q=source.read(f'03_boundary_results/real_boundary_observations_w{w}_rr20.csv.gz',['Subject','BoundaryID','BoundaryOrder','TransitionType','Session','Side','StartTime_sec','EndTime_sec','ECG_STD'])
  q['Window_sec']=w;allobs.append(q)
 obs=pd.concat(allobs,ignore_index=True)
 z=zipfile.ZipFile(zipmat);files={}
 for n in z.namelist():
  m=re.search(r'(A\d{3})\.mat$',n)
  if m and not n.startswith('__MACOSX/'):
   if m.group(1) in files:raise ValueError('duplicate '+m.group(1))
   files[m.group(1)]=n
 if set(obs.Subject)!=set(files):raise ValueError(f'Missing or extra participant MAT files: {set(obs.Subject)^set(files)}')
 resp_sos=butter(ORDER,[LOW,HIGH],fs=FS,btype='bandpass',output='sos')
 ecg_sos=butter(2,[.5,20],fs=FS,btype='bandpass',output='sos')
 rows=[];align=[];examples=[];example_seen=set()
 for subject,g in obs.groupby('Subject',sort=True):
  raw,ecg,labels=read_mat(z,files[subject]);filtered=np.full(len(raw),np.nan)
  for j,dur in enumerate(DURS):
   lo=int(OFFSETS[j]);hi=min(lo+int(dur*FS),len(raw));segment=raw[lo:hi]
   if np.isfinite(segment).all() and len(segment)>100:
    filtered[lo:hi]=sosfiltfilt(resp_sos,segment)
  efiltered=sosfiltfilt(ecg_sos,ecg)
  for (w,session),gg in g.groupby(['Window_sec','Session']):
   # first saved ECG window per subject, session and duration; verifies segmentation and channel alignment
   row=gg.iloc[0];lo=int(OFFSETS[int(session)-1])+round(row.StartTime_sec*FS);hi=int(OFFSETS[int(session)-1])+round(row.EndTime_sec*FS);rebuilt=np.std(efiltered[lo:hi]);ref=float(row.ECG_STD)
   align.append(dict(Subject=subject,Session=session,Window_sec=w,reference_std=ref,reconstructed_std=rebuilt,absolute_error=abs(ref-rebuilt),relative_error=abs(ref-rebuilt)/max(abs(ref),1e-12)))
  cache={}
  for row in g.itertuples(index=False):
   key=(int(row.Session),int(row.Window_sec),float(row.StartTime_sec),float(row.EndTime_sec))
   if key not in cache:
    lo=int(OFFSETS[key[0]-1])+round(key[2]*FS);hi=int(OFFSETS[key[0]-1])+round(key[3]*FS);v=filtered[lo:hi:50]
    if len(v)!=key[1]*10 or not np.isfinite(v).all(): metrics=dict(primary_bpm=np.nan,peaks=0,interval_cv=np.nan,primary_quality='nonfinite_or_missing',trough_bpm=np.nan,trough_quality='nonfinite_or_missing',spectral_bpm=np.nan)
    else:
     rate,n,cv,status=peak_rate(v);rate2,n2,cv2,status2=peak_rate(v,-1)
     lag=int(round(600/rate)) if np.isfinite(rate) and rate>0 else 0
     periodicity=float(np.corrcoef(v[:-lag],v[lag:])[0,1]) if lag>0 and lag<len(v)-10 and np.std(v[:-lag])>1e-12 and np.std(v[lag:])>1e-12 else np.nan
     if status=='pass' and (not np.isfinite(periodicity) or periodicity<MIN_PERIODICITY):status='low_periodicity'
     metrics=dict(primary_bpm=rate,peaks=n,interval_cv=cv,periodicity=periodicity,primary_quality=status,trough_bpm=rate2,trough_quality=status2,spectral_bpm=spectral_rate(v))
     # Keep deterministic examples for visual inspection: a mixture of passing and failing windows.
     example_key=(subject,row.Side,status=='pass')
     if row.Window_sec==45 and example_key not in example_seen:
      example_seen.add(example_key);amp=np.percentile(v,95)-np.percentile(v,5);ix,_=find_peaks(v,distance=25,prominence=max(amp*PROM,1e-8));examples.append((subject,row.BoundaryID,row.Side,row.StartTime_sec,v,ix,status))
    cache[key]=metrics
   rows.append(dict(Subject=subject,BoundaryID=row.BoundaryID,BoundaryOrder=row.BoundaryOrder,TransitionType=row.TransitionType,Side=row.Side,Window_sec=row.Window_sec,Session=row.Session,StartTime_sec=row.StartTime_sec,EndTime_sec=row.EndTime_sec,**cache[key]))
  print(subject,'completed',flush=True)
 z.close();windows=pd.DataFrame(rows);align=pd.DataFrame(align);windows.to_csv(out/'window_level_respiration.csv',index=False);align.to_csv(out/'ecg_alignment_audit.csv',index=False)
 # QC traces, distributed over pages for visual inspection
 from matplotlib.backends.backend_pdf import PdfPages
 with PdfPages(out/'QC_respiratory_trace_examples.pdf') as pdf:
  for start in range(0,len(examples),6):
   fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
   for ax,ex in zip(axes.flat,examples[start:start+6]):
    subj,bid,side,t,v,peaks,status=ex;tt=np.arange(len(v))/10;ax.plot(tt,v,lw=.8);ax.scatter(tt[peaks],v[peaks],s=12,color='darkorange');ax.set_title(f'{bid}, {side}, start {t:g}s: {status}',fontsize=8);ax.set_xlabel('Time within window (s)');ax.set_ylabel('Filtered belt signal')
   for ax in list(axes.flat)[len(examples[start:start+6]):]:ax.axis('off')
   pdf.savefig(fig);plt.close(fig)
 return windows,align

def make_boundary(windows):
 # Use identical primary-quality-passing windows for peak and spectral estimates.
 passing=windows[windows.primary_quality=='pass'].copy()
 keys=['Window_sec','Subject','BoundaryID','BoundaryOrder','TransitionType','Side']
 side=windows.groupby(keys,as_index=False).agg(eligible_ecg_windows=('primary_quality','size'))
 metrics=passing.groupby(keys,as_index=False).agg(passing_resp_windows=('primary_bpm','size'),mean_peak_bpm=('primary_bpm','mean'),mean_spectral_bpm=('spectral_bpm','mean'))
 side=side.merge(metrics,on=keys,how='left');side.passing_resp_windows=side.passing_resp_windows.fillna(0).astype(int)
 # Additional negative-polarity estimate, only windows passing both peak checks.
 both=passing[passing.trough_quality=='pass'];alt=both.groupby(keys,as_index=False).agg(trough_windows=('trough_bpm','size'),mean_trough_bpm=('trough_bpm','mean'))
 side=side.merge(alt,on=keys,how='left');side.trough_windows=side.trough_windows.fillna(0).astype(int)
 ix=['Window_sec','Subject','BoundaryID','BoundaryOrder','TransitionType'];p=side.pivot(index=ix,columns='Side',values=['passing_resp_windows','mean_peak_bpm','mean_spectral_bpm','trough_windows','mean_trough_bpm']);p.columns=[a+'_'+b for a,b in p.columns];p=p.reset_index();p['pass_primary']=(p.passing_resp_windows_Pre>=MIN_WINDOWS)&(p.passing_resp_windows_Post>=MIN_WINDOWS)
 for name in ['peak','spectral','trough']:p['change_'+name+'_bpm']=p[f'mean_{name}_bpm_Post']-p[f'mean_{name}_bpm_Pre']
 p['pass_trough']=(p.trough_windows_Pre>=MIN_WINDOWS)&(p.trough_windows_Post>=MIN_WINDOWS)&p.pass_primary
 return side,p

def sufficient(g,xcol):
 # Weighted fixed effects: equal total weight per participant and direction.
 t=[]
 for subject,h in g.groupby('Subject',sort=True):
  n=h.groupby('TransitionType').BoundaryID.transform('size').to_numpy(float);weight=1/n;Y=h.MahalanobisMagnitude.to_numpy(float); X=h[xcol].to_numpy(float);D=(h.TransitionType=='A_to_NA').to_numpy(float)
  def demean(v):return v-np.average(v,weights=weight)
  y,x,d=map(demean,(Y,X,D));
  t.append([np.sum(weight*d*d),np.sum(weight*d*x),np.sum(weight*x*x),np.sum(weight*d*y),np.sum(weight*x*y)])
 return np.asarray(t)

def calc(t):
 a,b,c,d,e=np.sum(t,axis=0);den=a*c-b*b
 if abs(den)<1e-12:return np.nan,np.nan
 return d/a,(d*c-e*b)/den

def fit(g,xcol,boot,seed):
 t=sufficient(g,xcol);u,a=calc(t);rng=np.random.default_rng(seed);indices=rng.integers(0,len(t),size=(boot,len(t)));boot_sums=t[indices].sum(axis=1);d,dx,xx,dy,xy=boot_sums.T;den=d*xx-dx*dx;uu=dy/d;aa=np.divide(dy*xx-xy*dx,den,out=np.full(boot,np.nan),where=np.abs(den)>1e-12);change=aa-uu
 return dict(unadjusted=u,adjusted=a,adjustment_difference=a-u,unadjusted_lo=np.nanquantile(uu,.025),unadjusted_hi=np.nanquantile(uu,.975),adjusted_lo=np.nanquantile(aa,.025),adjusted_hi=np.nanquantile(aa,.975),difference_lo=np.nanquantile(change,.025),difference_hi=np.nanquantile(change,.975),bootstrap_valid=int(np.isfinite(aa).sum()))

def add_outcome(boundary,source):
 out=[]
 for w in [30,45,60]:
  e=source.read(f'03_boundary_results/_parts/evaluation_w{w}_rr20.csv.gz',['BoundaryID','BoundaryKind','Representation','Method','MahalanobisMagnitude'])
  e=e[(e.BoundaryKind=='Real')&(e.Representation=='reduced')&(e.Method=='CovIC_crossfit')].copy()
  if e.groupby('BoundaryID').MahalanobisMagnitude.nunique().max()!=1:raise ValueError('Inconsistent duplicate real magnitudes')
  e=e.drop_duplicates('BoundaryID');g=boundary[boundary.Window_sec==w].merge(e[['BoundaryID','MahalanobisMagnitude']],on='BoundaryID',validate='one_to_one');out.append(g)
 return pd.concat(out,ignore_index=True)

def both_directions(g):
 counts=g.groupby(['Subject','TransitionType']).size().unstack(fill_value=0)
 for key in ['A_to_NA','NA_to_A']:
  if key not in counts:counts[key]=0
 include=counts.index[(counts.A_to_NA>0)&(counts.NA_to_A>0)]
 return g[g.Subject.isin(include)].copy()

def final(out,w,boot,seed):
 summaries=[];paired=[]
 for duration,allg in w.groupby('Window_sec'):
  prim=both_directions(allg[allg.pass_primary].copy()); common=both_directions(prim[prim.pass_trough].copy())
  tests=[('primary_peaks','change_peak_bpm',prim),('spectral_same_primary_sample','change_spectral_bpm',prim),('peaks_common_polarity_sample','change_peak_bpm',common),('troughs_common_polarity_sample','change_trough_bpm',common)]
  for name,xcol,g in tests:
   if g.Subject.nunique()<3:continue
   fitout=fit(g,xcol,boot,seed);s=dict(Window_sec=duration,analysis=name,participants=g.Subject.nunique(),boundaries=len(g),A_to_NA_boundaries=int((g.TransitionType=='A_to_NA').sum()),NA_to_A_boundaries=int((g.TransitionType=='NA_to_A').sum()),**fitout);summaries.append(s)
   if name=='primary_peaks':paired.append(g)
 result=pd.DataFrame(summaries);result.to_csv(out/'contrast_results.csv',index=False);analysis=pd.concat(paired);analysis.to_csv(out/'analysis_boundary_data.csv',index=False)
 lopo=[]
 for duration,g in analysis.groupby('Window_sec'):
  for subj in sorted(g.Subject.unique()):
   subset=g[g.Subject!=subj];u,adj=calc(sufficient(subset,'change_peak_bpm'));lopo.append(dict(Window_sec=duration,omitted_subject=subj,participants=subset.Subject.nunique(),unadjusted=u,adjusted=adj))
 pd.DataFrame(lopo).to_csv(out/'leave_one_participant_out.csv',index=False)
 return result

def main():
 global MIN_PERIODICITY
 p=argparse.ArgumentParser();p.add_argument('--mat-zip',required=True);p.add_argument('--v4',required=True,help='V4 folder or original V4 zip');p.add_argument('--output',required=True);p.add_argument('--bootstrap',type=int,default=5000);p.add_argument('--min-periodicity',type=float,default=.3,help='Minimum lag correlation; -1 disables this screen');p.add_argument('--seed',type=int,default=42);a=p.parse_args();MIN_PERIODICITY=a.min_periodicity;out=Path(a.output);out.mkdir(parents=True,exist_ok=True);source=Source(a.v4)
 windows,alignment=make_windows(a.mat_zip,source,out);side,boundary=make_boundary(windows);side.to_csv(out/'boundary_side_quality.csv',index=False);boundary=add_outcome(boundary,source);boundary.to_csv(out/'all_boundary_quality.csv',index=False);results=final(out,boundary,a.bootstrap,a.seed)
 qc=[]
 for w,g in boundary.groupby('Window_sec'):
  valid=g[g.pass_primary];matched=both_directions(valid);qc.append(dict(Window_sec=w,total_boundaries=len(g),passing_boundaries=len(valid),passing_A_to_NA=int((valid.TransitionType=='A_to_NA').sum()),passing_NA_to_A=int((valid.TransitionType=='NA_to_A').sum()),passing_participants=valid.Subject.nunique(),participants_both_directions=matched.Subject.nunique(),model_boundaries=len(matched)))
 pd.DataFrame(qc).to_csv(out/'quality_summary.csv',index=False)
 agreement=[]
 for w,g in windows[windows.primary_quality=='pass'].groupby('Window_sec'):
  a1=g.primary_bpm.to_numpy();a2=g.spectral_bpm.to_numpy();agreement.append(dict(Window_sec=w,passing_windows=len(g),median_absolute_difference_bpm=float(np.median(abs(a1-a2))),fraction_abs_difference_le_2bpm=float(np.mean(abs(a1-a2)<=2)),spearman=float(spearmanr(a1,a2).statistic)))
 pd.DataFrame(agreement).to_csv(out/'spectral_comparison.csv',index=False)
 with open(out/'analysis_settings.json','w') as f:json.dump(dict(filter={'family':'Butterworth','order':2,'passband_hz':[LOW,HIGH],'zero_phase':True,'processing':'within each video session'},rate='60 / median inter-peak interval',rate_band_bpm=[PEAK_MIN_BPM,PEAK_MAX_BPM],peak_prominence_fraction=PROM,min_peaks=MIN_PEAKS,max_interval_cv=MAX_CV,min_periodicity=MIN_PERIODICITY,min_passing_windows_per_side=MIN_WINDOWS,bootstrap=a.bootstrap,seed=a.seed,reference_paper='10.1007/s44163-026-02650-w',caution='published passband matched; exact filter family/order/implementation not specified in article'),f,indent=2)
 print('\nQC summary:\n',pd.DataFrame(qc).to_string(index=False));print('\nContrasts:\n',results.to_string(index=False));print('\nSpectral agreement:\n',pd.DataFrame(agreement).to_string(index=False));print('\nMax ECG SD absolute error',alignment.absolute_error.max(),'relative',alignment.relative_error.max())
if __name__=='__main__':main()
