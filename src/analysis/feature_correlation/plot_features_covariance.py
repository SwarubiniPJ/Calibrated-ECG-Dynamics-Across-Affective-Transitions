#!/usr/bin/env python3
"""Plot saved Day 3 correlation matrix and sensitivity results; no analyses are recomputed."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Edit the following to match your plotting standard.
STYLE={'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':1,'pdf.fonttype':42,'ps.fonttype':42}
DPI=600;HEATMAP_SIZE=(9,8);SENSITIVITY_SIZE=(10,4);COLORMAP='coolwarm';POINT_COLOR='#126b80';MARKER_SIZE=5;ANNOTATE_HEATMAP=True

def save(fig,folder,name):
 for ext in ('pdf','png','svg'):fig.savefig(folder/f'{name}.{ext}',dpi=DPI,bbox_inches='tight')
 plt.close(fig)

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('day3_figures'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 corr=pd.read_csv(a.data_dir/'primary_reduced_spearman_w30.csv',index_col=0);s=pd.read_csv(a.data_dir/'sensitivity_summary.csv')
 with plt.rc_context(STYLE):
  fig,ax=plt.subplots(figsize=HEATMAP_SIZE,layout='constrained');image=ax.imshow(corr.to_numpy(float),vmin=-1,vmax=1,cmap=COLORMAP);ax.set_xticks(range(len(corr)),corr.columns,rotation=55,ha='right');ax.set_yticks(range(len(corr)),corr.index)
  if ANNOTATE_HEATMAP:
   for i in range(len(corr)):
    for j in range(len(corr)):ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(corr.iloc[i,j])>.65 else 'black')
  fig.colorbar(image,ax=ax,label='Spearman correlation');save(fig,a.output,'reduced_feature_correlation_30s')
  labs={'primary_mean_full':'Mean, full covariance','median_full':'Median, full covariance','mean_diagonal':'Mean, diagonal covariance','mean_hr_rmssd':'Mean HR and RMSSD'}
  fig,axes=plt.subplots(1,3,figsize=SENSITIVITY_SIZE,sharey=True,layout='constrained')
  for ax,w in zip(axes,[30,45,60]):
   t=s[s.Window_sec==w].set_index('Analysis');ax.axvline(0,color='black',lw=.8)
   for y,(key,label) in enumerate(labs.items()):
    row=t.loc[key];ax.hlines(y,row.CI95_lower,row.CI95_upper,color=POINT_COLOR);ax.plot(row.Mean,y,'o',color=POINT_COLOR,markersize=MARKER_SIZE)
   ax.set_yticks(range(len(labs)),list(labs.values()));ax.invert_yaxis();ax.set_title(f'{w}-s windows');ax.set_xlabel('A-to-NA minus NA-to-A magnitude')
  save(fig,a.output,'magnitude_method_sensitivity')
 print('Saved figures to',a.output)
if __name__=='__main__':main()
