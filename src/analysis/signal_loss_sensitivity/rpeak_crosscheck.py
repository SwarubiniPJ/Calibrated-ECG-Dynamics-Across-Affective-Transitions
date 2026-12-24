# NOTE: run from a folder containing the raw A1xx.mat files (reads *.mat in the current directory) and write rpeak_crosscheck.csv there.
# Detectors: NeuroKit2 primary vs pantompkins1985, hamilton2002, kalidas2017; tolerance +-150 ms.
import scipy.io as sio,glob,numpy as np,pandas as pd,re,warnings,neurokit2 as nk
warnings.filterwarnings('ignore')
FS=500;DURS=np.array([196,119,218,97,317,231,882,420]);OFF=np.r_[0,np.cumsum(DURS[:-1])]*FS
TOL=int(0.15*FS)   # +-150 ms: independent detectors have fixed ~50 ms detection delays
DET=['pantompkins1985','hamilton2002','kalidas2017']
def peaks(s,m,c):
    _,i=nk.ecg_peaks(s,sampling_rate=FS,method=m,correct_artifacts=c);return np.asarray(i['ECG_R_Peaks'],int)
def has_match(a,b):
    if len(b)==0:return np.zeros(len(a),bool)
    j=np.searchsorted(b,a);l=np.clip(j-1,0,len(b)-1);r=np.clip(j,0,len(b)-1)
    return np.minimum(abs(a-b[l]),abs(a-b[r]))<=TOL
def reg(p,n):return np.where(p<60*FS,'first60',np.where(p>=n-60*FS,'last60','interior'))
rows=[];store={}
for f in sorted(glob.glob('*.mat')):
    sid=re.search(r'(A\d+)\.mat',f).group(1);x=sio.loadmat(f,squeeze_me=True)['data'][:,0].astype(float)
    for j,dur in enumerate(DURS):
        lo=int(OFF[j]);hi=min(lo+int(dur*FS),len(x));s=x[lo:hi];n=len(s)
        pc=peaks(s,'neurokit',True);pu=peaks(s,'neurokit',False);ind=[peaks(s,m,False) for m in DET]
        # votes of independent detectors for each primary peak
        votes=sum(has_match(pc,d).astype(int) for d in ind)
        # candidate missed beats: union of independent peaks supported by >=2 detectors, not near a primary peak
        allp=np.sort(np.concatenate(ind));cand=[]
        for p in allp:
            if not cand or p-cand[-1]>TOL:cand.append(p)
        cand=np.array(cand,int);cv=np.zeros(len(cand),int)
        for d in ind:cv+=has_match(cand,d).astype(int)
        cand=cand[cv>=2];missed=cand[~has_match(cand,pc)]
        added=pc[~has_match(pc,pu)];removed=pu[~has_match(pu,pc)]
        rc,rm_,ra,rr_=reg(pc,n),reg(missed,n),reg(added,n),reg(removed,n)
        rrv=np.diff(pc)/FS*1000;rrreg=reg(pc[1:],n)
        store[(sid,j+1)]=dict(pc=pc,missed=missed,votes=votes,n=n)
        for g in ['first60','interior','last60']:
            m=rc==g
            rows.append(dict(Subject=sid,Session=j+1,Region=g,Peaks=int(m.sum()),Seconds=float(min(60,n/FS) if g!='interior' else max(0,n/FS-120)),
              Added_by_corr=int((ra==g).sum()),Removed_by_corr=int((rr_==g).sum()),
              Low_support=int(((votes<=1)&m).sum()),Zero_support=int(((votes==0)&m).sum()),
              Possible_missed=int((rm_==g).sum()),RR_implausible=int((((rrv<300)|(rrv>2000))&(rrreg==g)).sum())))
d=pd.DataFrame(rows);d.to_csv('rpeak_crosscheck.csv',index=False)
import pickle;pickle.dump(store,open('rpeak_store.pkl','wb'))
