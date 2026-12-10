"""Plot only: balanced 3-vs-3 sensitivity, using Day 1 leave_one_boundary_out.csv.
Usage: python plot_balanced_sensitivity.py --data /path/leave_one_boundary_out.csv --output output
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# EDIT YOUR PLOTTING STANDARDS HERE
STYLE={'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':1.0,
       'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
       'pdf.fonttype':42,'ps.fonttype':42}
FIGSIZE=(10,3.8)  # inches
DPI=600
POINT_COLOR='#126b80'
MARKER_SIZE=5
LINE_WIDTH=1.0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('leave_one_boundary_out.csv'))
    parser.add_argument('--output',type=Path,default=Path('figures'))
    args=parser.parse_args();d=pd.read_csv(args.data);args.output.mkdir(parents=True,exist_ok=True)
    required={'WindowLength_sec','Analysis','OmittedBoundary','Mean_Difference','CI95_Lower','CI95_Upper'}
    if required-set(d.columns):raise ValueError(f'Missing columns: {sorted(required-set(d.columns))}')
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,3,figsize=FIGSIZE,sharey=True,layout='constrained')
        for ax,window in zip(axes,[30,45,60]):
            t=d[(d.WindowLength_sec.eq(window))&(d.Analysis.eq('balanced_3_vs_3'))].sort_values('OmittedBoundary')
            if t.empty:raise ValueError(f'No balanced analysis for {window}s')
            ax.axvline(0,color='black',linewidth=.8)
            for i,q in enumerate(t.itertuples()):
                ax.hlines(i,q.CI95_Lower,q.CI95_Upper,color=POINT_COLOR,linewidth=LINE_WIDTH)
                ax.plot(q.Mean_Difference,i,'o',color=POINT_COLOR,markersize=MARKER_SIZE)
            ax.set_yticks(range(len(t)),labels=[f'Omit boundary {v}' for v in t.OmittedBoundary]);ax.invert_yaxis()
            ax.set_title(f'{window}-s windows');ax.set_xlabel('A-to-NA minus NA-to-A magnitude')
        for suffix in ('pdf','png','svg'):fig.savefig(args.output/f'balanced_sensitivity.{suffix}',dpi=DPI,bbox_inches='tight')
        plt.close(fig)
    print('Saved balanced sensitivity figures to',args.output)
if __name__=='__main__':main()
