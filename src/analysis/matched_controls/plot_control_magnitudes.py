#!/usr/bin/env python3
"""Plot participant-level real and matched-control magnitudes; no calculations are rerun.
Example: python plot_day2_magnitude.py --data day2_results/magnitude_by_participant.csv --output day2_figures
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Edit these settings to match your publication standards.
STYLE={'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':1,'pdf.fonttype':42,'ps.fonttype':42}
FIGSIZE=(11,7);DPI=600;REAL_COLOR='#126b80';CONTROL_COLOR='#b84d3b';LINE_COLOR='#b0b0b0';MARKER_SIZE=12;LINE_WIDTH=.65

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('day2_figures'));a=p.parse_args()
 d=pd.read_csv(a.data,keep_default_na=False);a.output.mkdir(parents=True,exist_ok=True)
 required={'Window_sec','Transition','Control','Subject','RealMagnitude','ControlMagnitude'}
 if required-set(d.columns):raise ValueError(f'Missing columns: {sorted(required-set(d.columns))}')
 with plt.rc_context(STYLE):
  fig,axes=plt.subplots(2,3,figsize=FIGSIZE,layout='constrained')
  for row,direction in enumerate(['A_to_NA','NA_to_A']):
   for col,w in enumerate([30,45,60]):
    ax=axes[row,col];s=d[(d.Window_sec==w)&(d.Transition==direction)]
    for j,condition in enumerate(['A','NA']):
     t=s[s.Control==condition].sort_values('Subject');positions=(j*3,j*3+1)
     if t.empty:raise ValueError('Missing data for '+str((w,direction,condition)))
     for x,y in zip(t.RealMagnitude,t.ControlMagnitude):ax.plot(positions,[x,y],color=LINE_COLOR,lw=LINE_WIDTH,zorder=1)
     ax.scatter(np.repeat(positions[0],len(t)),t.RealMagnitude,s=MARKER_SIZE,c=REAL_COLOR,zorder=2)
     ax.scatter(np.repeat(positions[1],len(t)),t.ControlMagnitude,s=MARKER_SIZE,c=CONTROL_COLOR,zorder=2)
    ax.set_xticks([0,1,3,4],['Real','Stable A','Real','Stable NA']);ax.set_title(f"{direction.replace('_to_','-to-')}, {w} s");ax.set_ylabel('Participant mean magnitude')
  for ext in ['png','pdf','svg']:fig.savefig(a.output/f'real_vs_control_magnitude.{ext}',dpi=DPI,bbox_inches='tight')
  plt.close(fig)
 print('Saved figures to',a.output)
if __name__=='__main__':main()
