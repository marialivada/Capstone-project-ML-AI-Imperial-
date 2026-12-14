# Run from the repository root: python code/round3_svm_plot.py
import numpy as np, warnings, matplotlib; warnings.filterwarnings('ignore'); matplotlib.use('Agg')
import matplotlib.pyplot as plt
exec(open('code/round3_svm.py').read().split('loo=LeaveOneOut()')[0])
from sklearn.svm import SVC
BLUE='#257de0'; ORANGE='#f47230'; AQUA='#00b894'; TXT='#191919'; TXT2='#666666'; GRID='#e6e6e6'
plt.rcParams.update({'font.size':10,'axes.edgecolor':'#bdbdbd','axes.labelcolor':TXT2,'xtick.color':TXT2,'ytick.color':TXT2,'axes.titlesize':12,'axes.titleweight':'bold','axes.titlecolor':TXT})
X,y=L(2); lab=(y>=np.quantile(y,0.75)).astype(int)
fig,axs=plt.subplots(1,2,figsize=(11,5.6),sharey=True)
gx,gy=np.meshgrid(np.linspace(0,1,300),np.linspace(0,1,300)); G=np.c_[gx.ravel(),gy.ravel()]
for ax,ker,ttl in [(axs[0],'linear','Linear soft-margin SVM'),(axs[1],'rbf','RBF kernel SVM')]:
    m=make_pipeline(StandardScaler(),SVC(kernel=ker,C=1.0)).fit(X,lab); Z=m.decision_function(G).reshape(gx.shape)
    ax.contourf(gx,gy,Z>0,levels=[-.5,.5,1.5],colors=['#ffffff','#d7ecdf'],zorder=0)
    ax.contour(gx,gy,Z,levels=[0],colors=[TXT2],linewidths=1.2,linestyles='--',zorder=1)
    ax.scatter(X[lab==0,0],X[lab==0,1],s=60,c=BLUE,edgecolor='white',lw=1.5,zorder=3,label='Not good (bottom 75%)')
    ax.scatter(X[lab==1,0],X[lab==1,1],s=90,c=AQUA,edgecolor='white',lw=1.5,zorder=4,label='Good (top 25%)')
    ax.scatter(0.70,0.30,s=150,c=ORANGE,marker='D',edgecolor='white',lw=2,zorder=5,label='Round 3 query')
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect('equal'); ax.grid(color=GRID,lw=.6); ax.set_axisbelow(True)
    ax.set_title(ttl,loc='left',fontsize=11); ax.set_xlabel('x1')
axs[0].set_ylabel('x2')
fig.suptitle('Function 2: where each SVM predicts "good" (shaded)',x=0.02,ha='left',fontweight='bold',color=TXT,fontsize=12)
fig.text(0.02,0.9,'With only 3 "good" points out of 11, the linear SVM labels nothing as good and the RBF SVM just wraps one point: too little data.',fontsize=9,color=TXT2)
h,l=axs[1].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=9)
fig.tight_layout(rect=[0,0.06,1,0.9]); fig.savefig('plots/f2_svm_r3.png',dpi=160)
