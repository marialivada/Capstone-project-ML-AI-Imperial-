# Run from the repository root: python code/round1_plots.py
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
D='data'
def L(k): return np.load(f'{D}/function_{k}/initial_inputs.npy'), np.load(f'{D}/function_{k}/initial_outputs.npy')
BLUE='#257de0'; ORANGE='#f47230'; AQUA='#00b894'; TXT='#191919'; TXT2='#666666'; GRID='#e6e6e6'; SURF='#ffffff'
plt.rcParams.update({'font.size':10,'axes.edgecolor':'#bdbdbd','axes.labelcolor':TXT2,'xtick.color':TXT2,'ytick.color':TXT2,
                     'axes.titlesize':12,'axes.titleweight':'bold','axes.titlecolor':TXT,'figure.facecolor':SURF})

def fmt_val(v):
    if v==0: return '0'
    if abs(v)<1e-3: 
        e=int(np.floor(np.log10(abs(v)))); return ('−' if v<0 else '')+r'$10^{%d}$'%e
    return f'{v:.3g}'.replace('-','−')

def map2d(k, query, title, caption, fname, label_fn, offsets=None):
    X,y=L(k); b=y.argmax()
    fig,ax=plt.subplots(figsize=(7.2,6.2))
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect('equal'); ax.grid(color=GRID,lw=0.8); ax.set_axisbelow(True)
    m=np.ones(len(y),bool); m[b]=False
    ax.scatter(X[m,0],X[m,1],s=70,c=BLUE,edgecolor='white',lw=2,zorder=3,label='Tested point')
    ax.scatter(X[b,0],X[b,1],s=130,c=AQUA,edgecolor='white',lw=2,zorder=4,label=f'Best so far')
    ax.scatter(*query,s=160,c=ORANGE,marker='D',edgecolor='white',lw=2,zorder=5,label='Round 1 query')
    ax.annotate('',xy=query,xytext=X[b],arrowprops=dict(arrowstyle='->',color=TXT2,lw=1.2,shrinkA=8,shrinkB=9),zorder=2)
    for i,(p,v) in enumerate(zip(X,y)):
        off=(offsets or {}).get(i,(7,6))
        ax.annotate(label_fn(v),p,xytext=off,ha='right' if off[0]<0 else 'left',textcoords='offset points',fontsize=8.5,color=TXT if i==b else TXT2,
                    fontweight='bold' if i==b else 'normal')
    ax.annotate('query',query,xytext=(8,-12),textcoords='offset points',fontsize=8.5,color=TXT,fontweight='bold')
    ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_title(title,loc='left',pad=24)
    ax.text(0,1.02,caption,transform=ax.transAxes,fontsize=9,color=TXT2)
    ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.1),ncol=3,frameon=False,fontsize=9)
    fig.tight_layout(); fig.savefig(f'plots/{fname}',dpi=160); plt.close(fig)

map2d(1,(0.763,0.753),'Function 1: tested points and my round 1 query',
      'Labels show each output. Almost all are ~0; they get much larger near (0.73, 0.73).',
      'f1_map.png', fmt_val, offsets={int(np.argmax(L(1)[1])):(-9,7), int(np.argmin(L(1)[1])):(-9,-14)})
map2d(2,(0.70,0.52),'Function 2: tested points and my round 1 query',
      'Labels show each output. The two best points share x1 ≈ 0.7; the query tests x2 in between.',
      'f2_map.png', lambda v: f'{v:.2f}'.replace('-','−'))

# Function 6 parallel coordinates
X,y=L(6); b=y.argmax()
best=X[b]; model=np.array([0.362347,0.129704,0.847058,0.998335,0.003361]); q=np.array([0.545,0.142,0.790,0.846,0.030])
cmap=LinearSegmentedColormap.from_list('blues',['#cfe2f8','#0b4c94'])
norm=plt.Normalize(y.min(),y.max())
fig,ax=plt.subplots(figsize=(8.4,5.6)); xs=np.arange(5)
for i in np.argsort(y):
    if i==b: continue
    ax.plot(xs,X[i],color=cmap(norm(y[i])),lw=1.2,alpha=0.9,zorder=2)
ax.plot(xs,best,color=AQUA,lw=2.5,marker='o',ms=7,mec='white',mew=1.5,zorder=4,label=f'Best so far ({y[b]:.3f})'.replace('-','−'))
ax.plot(xs,model,color=TXT2,lw=1.8,ls=':',marker='o',ms=5,zorder=3,label="Model's top pick (very uncertain)")
ax.plot(xs,q,color=ORANGE,lw=2.5,ls='--',marker='D',ms=7,mec='white',mew=1.5,zorder=5,label='Round 1 query (halfway step)')
for x in xs: ax.axvline(x,color=GRID,lw=1,zorder=1)
ax.set_xticks(xs,['x1','x2','x3','x4','x5']); ax.set_ylim(-0.03,1.03); ax.set_xlim(-0.15,4.15)
ax.set_ylabel('Input value (0 to 1)'); ax.grid(axis='y',color=GRID,lw=0.6); ax.set_axisbelow(True)
for s in ['top','right']: ax.spines[s].set_visible(False)
sm=plt.cm.ScalarMappable(cmap=cmap,norm=norm); cb=fig.colorbar(sm,ax=ax,pad=0.02); cb.set_label('Output of tested point (darker = higher)',color=TXT2); cb.outline.set_visible(False)
ax.set_title('Function 6 (5D): each tested point is one line',loc='left',pad=24)
ax.text(0,1.02,'The query sits about halfway between the best point and the model’s uncertain top pick.',transform=ax.transAxes,fontsize=9,color=TXT2)
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.08),ncol=3,frameon=False,fontsize=9)
fig.tight_layout(); fig.savefig('plots/f6_parallel.png',dpi=160); plt.close(fig)
print('ok')
