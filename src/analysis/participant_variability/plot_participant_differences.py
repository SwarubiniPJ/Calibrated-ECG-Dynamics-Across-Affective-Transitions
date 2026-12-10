"""Plot only: participant differences, using Day 1 participant_direction_means.csv.
Usage: python plot_participant_differences.py --data /path/participant_direction_means.csv --output output
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# EDIT YOUR PLOTTING STANDARDS HERE
STYLE = {'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':1.0,
         'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':8,
         'pdf.fonttype':42,'ps.fonttype':42}
FIGSIZE=(10, 4.8)          # inches
DPI=600
POSITIVE_COLOR='#126b80'
NEGATIVE_COLOR='#b84d3b'
MARKER_SIZE=28
SHOW_SUBJECT_LABELS=True  # Set False to remove identifiers from a shared figure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('participant_direction_means.csv'))
    parser.add_argument('--output',type=Path,default=Path('figures'))
    args=parser.parse_args(); d=pd.read_csv(args.data);args.output.mkdir(parents=True,exist_ok=True)
    required={'WindowLength_sec','Subject','Difference_A_to_NA_minus_NA_to_A'}
    if required-set(d.columns): raise ValueError(f'Missing columns: {sorted(required-set(d.columns))}')
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,3,figsize=FIGSIZE,layout='constrained')
        for ax,window in zip(axes,[30,45,60]):
            t=d[d.WindowLength_sec.eq(window)].sort_values('Difference_A_to_NA_minus_NA_to_A');y=np.arange(len(t));x=t['Difference_A_to_NA_minus_NA_to_A']
            if t.empty: raise ValueError(f'No data for {window}s')
            ax.axvline(0,color='black',linewidth=0.8)
            ax.scatter(x,y,c=np.where(x>=0,POSITIVE_COLOR,NEGATIVE_COLOR),s=MARKER_SIZE)
            if SHOW_SUBJECT_LABELS: ax.set_yticks(y,labels=t.Subject)
            else: ax.set_yticks([])
            ax.set_title(f'{window}-s windows');ax.set_xlabel('A-to-NA minus NA-to-A magnitude')
        for suffix in ('pdf','png','svg'): fig.savefig(args.output/f'participant_differences.{suffix}',dpi=DPI,bbox_inches='tight')
        plt.close(fig)
    print('Saved participant difference figures to',args.output)
if __name__=='__main__': main()
