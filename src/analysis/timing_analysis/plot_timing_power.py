#!/usr/bin/env python3
"""Plots for Day 4 results. Change plotting constants below to match your style."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
STYLE={'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':1,'pdf.fonttype':42,'ps.fonttype':42}
DPI=600;TIME_FIGSIZE=(10,4);POWER_FIGSIZE=(10,4);A_COLOR='#126b80';NA_COLOR='#b84d3b'
def save(fig,out,name):
 for ext in ['png','pdf','svg']:fig.savefig(out/f'{name}.{ext}',dpi=DPI,bbox_inches='tight')
 plt.close(fig)
def main():
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('day4_figures'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 t=pd.read_csv(a.data_dir/'timing_control_first_candidate_summary.csv',keep_default_na=False);d=pd.read_csv(a.data_dir/'simulation_power_summary.csv')
 with plt.rc_context(STYLE):
  fig,axes=plt.subplots(1,3,figsize=TIME_FIGSIZE,sharey=True,layout='constrained')
  for ax,w in zip(axes,[30,45,60]):
   g=t[(t.WindowLength_sec==w)&(t.TransitionType=='A_to_NA')];labels=['Reduced','PCA'];x=np.arange(2)
   for j,cond in enumerate(['A','NA']):
    v=[g[(g.Representation==r)&(g.PseudoCondition==cond)].Percent.iloc[0] for r in ['reduced','independent_pca']]
    ax.bar(x+(j-.5)*.32,v,width=.32,color=[A_COLOR,NA_COLOR][j],label='Stable-'+cond)
   ax.set_xticks(x,labels);ax.set_ylim(0,105);ax.set_title(f'{w}-s windows');ax.set_ylabel('Control draws selecting first candidate (%)')
  axes[0].legend(frameon=False);save(fig,a.output,'timing_first_candidate_controls')
  fig,axes=plt.subplots(1,3,figsize=POWER_FIGSIZE,sharey=True,layout='constrained')
  for ax,w in zip(axes,[30,45,60]):
   g=d[d.WindowLength_sec==w]
   for kind,col in [('abrupt',A_COLOR),('ramp',NA_COLOR)]:
    v=g[g.ChangeShape==kind].sort_values('EffectSizeSD');ax.plot(v.EffectSizeSD,v.Detection_power_pct,marker='o',color=col,label=kind.capitalize())
   ax.set_ylim(0,100);ax.set_xticks([.5,1,1.5]);ax.set_title(f'{w}-s windows');ax.set_xlabel('Simulated effect size (SD)');ax.set_ylabel('Detection power (%)')
  axes[0].legend(frameon=False);save(fig,a.output,'simulated_detector_power')
 print('Saved plots to',a.output)
if __name__=='__main__':main()
