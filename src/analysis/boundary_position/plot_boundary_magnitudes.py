"""Plot only: boundary magnitudes, using Day 1 boundary_position_summary.csv.
Usage: python plot_boundary_magnitudes.py --data /path/boundary_position_summary.csv --output output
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
A_TO_NA_COLOR='#126b80'
NA_TO_A_COLOR='#b84d3b'
MARKER_SIZE=5
LINE_WIDTH=1.0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('boundary_position_summary.csv'))
    parser.add_argument('--output',type=Path,default=Path('figures'))
    args=parser.parse_args();d=pd.read_csv(args.data);args.output.mkdir(parents=True,exist_ok=True)
    required={'WindowLength_sec','BoundaryOrder','TransitionType','MeanMagnitude','CI95_Lower','CI95_Upper'}
    if required-set(d.columns):raise ValueError(f'Missing columns: {sorted(required-set(d.columns))}')
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,3,figsize=FIGSIZE,sharey=True,layout='constrained')
        for ax,window in zip(axes,[30,45,60]):
            t=d[d.WindowLength_sec.eq(window)].sort_values('BoundaryOrder')
            if t.empty:raise ValueError(f'No data for {window}s')
            for q in t.itertuples():
                color=A_TO_NA_COLOR if q.TransitionType=='A_to_NA' else NA_TO_A_COLOR
                ax.vlines(q.BoundaryOrder,q.CI95_Lower,q.CI95_Upper,color=color,linewidth=LINE_WIDTH)
                ax.plot(q.BoundaryOrder,q.MeanMagnitude,'o',color=color,markersize=MARKER_SIZE)
            ax.set_xticks(range(1,8));ax.set_xlabel('Boundary position');ax.set_title(f'{window}-s windows')
        axes[0].set_ylabel('Mean Mahalanobis magnitude')
        handles=[plt.Line2D([],[],marker='o',linestyle='',color=A_TO_NA_COLOR,label='A-to-NA'),plt.Line2D([],[],marker='o',linestyle='',color=NA_TO_A_COLOR,label='NA-to-A')]
        fig.legend(handles=handles,loc='outside lower center',ncol=2,frameon=False)
        for suffix in ('pdf','png','svg'):fig.savefig(args.output/f'boundary_magnitudes.{suffix}',dpi=DPI,bbox_inches='tight')
        plt.close(fig)
    print('Saved boundary magnitude figures to',args.output)
if __name__=='__main__':main()
