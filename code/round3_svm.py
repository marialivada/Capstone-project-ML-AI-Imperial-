# Run from the repository root: python code/round3_svm.py
import numpy as np, warnings, csv; warnings.filterwarnings('ignore')
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LinearRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
D='data'; rows=list(csv.DictReader(open(f'{D}/new_points.csv')))
def L(k):
    X=np.load(f'{D}/function_{k}/initial_inputs.npy'); y=np.load(f'{D}/function_{k}/initial_outputs.npy')
    for r in rows:
        if int(r['function'])==k: X=np.vstack([X,[float(v) for v in r['query'].split('-')]]); y=np.append(y,float(r['output']))
    U,inv=np.unique(np.round(X,6),axis=0,return_inverse=True); inv=inv.ravel()
    return U, np.array([y[inv==i].mean() for i in range(len(U))])
loo=LeaveOneOut()
print('F  n | base | linSVM C=1 | RBF SVM (C,gamma tuned inner 3-fold) | GP LOO R2 | lin LOO R2 | irrelevant dims (GP ls=10)')
for k in range(1,9):
    X,y=L(k); n,d=X.shape; lab=(y>=np.quantile(y,0.75)).astype(int); base=max(lab.mean(),1-lab.mean())
    lin=make_pipeline(StandardScaler(),SVC(kernel='linear',C=1.0))
    a_lin=(cross_val_predict(lin,X,lab,cv=loo)==lab).mean()
    rbf=GridSearchCV(make_pipeline(StandardScaler(),SVC(kernel='rbf')),{'svc__C':[0.3,1,3,10,30],'svc__gamma':['scale',0.1,0.3,1]},cv=StratifiedKFold(3,shuffle=True,random_state=0))
    a_rbf=(cross_val_predict(rbf,X,lab,cv=loo)==lab).mean()
    m,s=y.mean(),y.std(); ker=ConstantKernel(1,(1e-3,1e3))*Matern(np.full(d,.3),(1e-2,10),nu=2.5)+WhiteKernel(1e-3,(1e-8,1))
    pg=np.zeros(n)
    for tr,te in loo.split(X):
        mt,st=y[tr].mean(),y[tr].std(); g=GaussianProcessRegressor(ker,n_restarts_optimizer=2,random_state=0).fit(X[tr],(y[tr]-mt)/st); pg[te]=g.predict(X[te])*st+mt
    gpr2=1-((y-pg)**2).sum()/((y-y.mean())**2).sum()
    pl=cross_val_predict(LinearRegression(),X,y,cv=loo); lr2=1-((y-pl)**2).sum()/((y-y.mean())**2).sum()
    g=GaussianProcessRegressor(ker,n_restarts_optimizer=10,random_state=42).fit(X,(y-m)/s); ls=np.atleast_1d(g.kernel_.k1.k2.length_scale)
    irr=[f'x{i+1}' for i,l in enumerate(ls) if l>=9.9]; tiny=[f'x{i+1}' for i,l in enumerate(ls) if l<=0.05]
    print(f'{k} {n:2d} | {base:.2f} | {a_lin:.2f} | {a_rbf:.2f} | {gpr2:6.2f} | {lr2:6.2f} | irrelevant {irr} very-short {tiny}')
