# Run from the repository root: python code/round2_plots.py
import numpy as np, csv, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='data'
ex={int(r['function']):([float(v) for v in r['query'].split('-')],float(r['output'])) for r in csv.DictReader(open(f'{D}/new_points.csv')) if r['round']=='1'}
BLUE='#257de0'; ORANGE='#f47230'; AQUA='#00b894'; TXT='#191919'; TXT2='#666666'; GRID='#e6e6e6'
plt.rcParams.update({'font.size':10,'axes.edgecolor':'#bdbdbd','axes.labelcolor':TXT2,'xtick.color':TXT2,'ytick.color':TXT2,'axes.titlesize':12,'axes.titleweight':'bold','axes.titlecolor':TXT})
def fmt1(v):
    if abs(v)<1e-3: e=int(np.floor(np.log10(abs(v)))); return ('−' if v<0 else '')+r'$10^{%d}$'%e
    return f'{v:.3g}'.replace('-','−')
def fmt2(v): return f'{v:.2f}'.replace('-','−')
def map2d(k,query,title,caption,fname,lab,offsets={}):
    X0=np.load(f'{D}/function_{k}/initial_inputs.npy'); y0=np.load(f'{D}/function_{k}/initial_outputs.npy')
    x1,o1=ex[k]; X=np.vstack([X0,x1]); y=np.append(y0,o1); b=y.argmax(); r1=len(y)-1
    fig,ax=plt.subplots(figsize=(7.2,6.4)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect('equal'); ax.grid(color=GRID,lw=.8); ax.set_axisbelow(True)
    m=np.ones(len(y),bool); m[[b,r1]]=False
    ax.scatter(X[m,0],X[m,1],s=70,c=BLUE,edgecolor='white',lw=2,zorder=3,label='Starting data')
    if r1!=b: ax.scatter(*X[r1],s=90,c=BLUE,marker='s',edgecolor='white',lw=2,zorder=4,label='Round 1 result')
    ax.scatter(*X[b],s=130,c=AQUA,edgecolor='white',lw=2,zorder=4,label='Best so far'+(' (Round 1)' if r1==b else ''))
    ax.scatter(*query,s=160,c=ORANGE,marker='D',edgecolor='white',lw=2,zorder=5,label='Round 2 query')
    for i,(p,v) in enumerate(zip(X,y)):
        off=offsets.get(i,(7,6)); ax.annotate(lab(v),p,xytext=off,ha='right' if off[0]<0 else 'left',textcoords='offset points',fontsize=8.5,color=TXT if i==b else TXT2,fontweight='bold' if i==b else 'normal')
    ax.annotate('Round 2 query',query,xytext=(9,-13),textcoords='offset points',fontsize=8.5,color=TXT,fontweight='bold')
    ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_title(title,loc='left',pad=24); ax.text(0,1.02,caption,transform=ax.transAxes,fontsize=9,color=TXT2)
    ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.1),ncol=4,frameon=False,fontsize=9)
    fig.tight_layout(); fig.savefig(f'plots/{fname}',dpi=160); plt.close(fig)
y1=np.append(np.load(f'{D}/function_1/initial_outputs.npy'),ex[1][1])
map2d(1,(0.40,0.46),'Function 1: Round 2 query explores the largest gap','Round 1 (square) read ~0 again, so this round searches the biggest unsampled area.','f1_map_r2.png',fmt1,
      {int(np.argmax(y1)):(-9,7),int(np.argmin(y1)):(-9,-14),10:(8,-2)})
map2d(2,(0.70,0.30),'Function 2: Round 2 query tests x2 again','Round 1 (x2 = 0.52) set a new best. Keeping x1 = 0.70 and changing x2 again.','f2_map_r2.png',fmt2,{10:(8,-3)})
print('ok')
