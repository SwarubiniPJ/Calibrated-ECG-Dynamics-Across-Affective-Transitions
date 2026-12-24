#!/usr/bin/env python3
"""Mark windows that overlap signal-loss intervals as invalid in the master feature CSV.

Signal-loss interval = any stretch of a raw ECG session in which consecutive R-peaks
(NeuroKit2, method="neurokit", artifact correction on) are >= --min-gap seconds apart
(default 3 s; a pause that long is not physiological and indicates lost signal), plus
a leading/trailing stretch without a peak of that length. Windows (any length/step)
that overlap such an interval get WindowValid=False and WindowFailureReason="signal_loss_interval".
Nothing else in the master file is changed.

Run (from a folder that is not a data folder):
  python make_cleaned_master.py --mat-dir /path/to/folder_with_mat_files \
         --master Master_ECG_HRV_Features.csv --output Master_ECG_HRV_Features_cleaned.csv
"""
import argparse,glob,re,sys,warnings
from pathlib import Path
import numpy as np,pandas as pd,scipy.io as sio
import neurokit2 as nk
warnings.filterwarnings('ignore')
FS=500;DURS=np.array([196,119,218,97,317,231,882,420]);OFF=np.r_[0,np.cumsum(DURS[:-1])]*FS
def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mat-dir',type=Path,required=True);ap.add_argument('--master',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--min-gap',type=float,default=3.0);a=ap.parse_args()
    rows=[]
    for f in sorted(glob.glob(str(a.mat_dir/'*.mat'))):
        sid=re.search(r'(A\d+)\.mat',f).group(1);m=sio.loadmat(f,squeeze_me=True)
        labels=[str(v) for v in np.ravel(m['labels'])];x=np.array(m['data'][:,next(i for i,n in enumerate(labels) if 'ECG' in n.upper())],dtype=float)
        for j,dur in enumerate(DURS):
            lo=int(OFF[j]);hi=min(lo+int(dur*FS),len(x));s=x[lo:hi];n=len(s)/FS
            if len(s)<10*FS:continue
            _,info=nk.ecg_peaks(s,sampling_rate=FS,method='neurokit',correct_artifacts=True);p=np.asarray(info['ECG_R_Peaks'])/FS
            if len(p)==0:rows.append((sid,j+1,0.0,n));continue
            if p[0]>=a.min_gap:rows.append((sid,j+1,0.0,p[0]))
            for i in np.where(np.diff(p)>=a.min_gap)[0]:rows.append((sid,j+1,p[i],p[i+1]))
            if n-p[-1]>=a.min_gap:rows.append((sid,j+1,p[-1],n))
    iv=pd.DataFrame(rows,columns=['Subject','Session','Start_s','End_s']);iv['Length_s']=iv.End_s-iv.Start_s
    iv.to_csv(a.output.with_name('signal_loss_intervals.csv'),index=False);print(iv.groupby(['Subject','Session']).Length_s.agg(['count','sum']).round(1))
    d=pd.read_csv(a.master,low_memory=False,keep_default_na=False,na_values=[''])
    d['Subject']=d['Subject'].astype(str);bad=np.zeros(len(d),bool)
    for r in iv.itertuples():
        bad|=((d.Subject==r.Subject)&(d.Session==r.Session)&(d.StartTime_sec<r.End_s)&(d.EndTime_sec>r.Start_s)).values
    was=d['WindowValid'].astype(str).str.lower().isin(['true','1']).values
    print('windows overlapping signal loss:',int(bad.sum()),'of which previously valid:',int((bad&was).sum()))
    d.loc[bad,'WindowValid']=False
    if 'WindowFailureReason' in d.columns:d.loc[bad,'WindowFailureReason']='signal_loss_interval'
    d.to_csv(a.output,index=False);print('saved',a.output)
main()
