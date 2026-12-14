# Run from the repository root: python code/round2_regression.py
import numpy as np, warnings, csv; warnings.filterwarnings('ignore')
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from scipy.stats import shapiro
D='data'
ex={int(r['function']):([float(v) for v in r['query'].split('-')],float(r['output'])) for r in csv.DictReader(open(f'{D}/new_points.csv')) if r['round']=='1'}
def L(k):
    X=np.load(f'{D}/function_{k}/initial_inputs.npy'); y=np.load(f'{D}/function_{k}/initial_outputs.npy')
    return np.vstack([X,ex[k][0]]), np.append(y,ex[k][1])
loo=LeaveOneOut()
print('k  n d | linR2 linLOO_R2 | GP_LOO_R2 | resid_shapiro_p | quad_R2_gain | logistic(top25%) LOO acc  baseline | coefs')
for k in range(1,9):
    X,y=L(k); n,d=X.shape
    t=y if k!=5 else y  # raw
    lin=LinearRegression().fit(X,t); r2=lin.score(X,t)
    p=cross_val_predict(LinearRegression(),X,t,cv=loo); loo_r2=1-((t-p)**2).sum()/((t-t.mean())**2).sum()
    m,s=t.mean(),t.std()
    ker=ConstantKernel(1,(1e-3,1e3))*Matern(np.full(d,.3),(1e-2,10),nu=2.5)+WhiteKernel(1e-3,(1e-8,1))
    pg=np.zeros(n)
    for tr,te in loo.split(X):
        g=GaussianProcessRegressor(ker,n_restarts_optimizer=2,random_state=0).fit(X[tr],(t[tr]-t[tr].mean())/t[tr].std())
        pg[te]=g.predict(X[te])*t[tr].std()+t[tr].mean()
    gp_r2=1-((t-pg)**2).sum()/((t-t.mean())**2).sum()
    res=t-lin.predict(X); sp=shapiro(res).pvalue
    Xq=np.c_[X,X**2]; q2=LinearRegression().fit(Xq,t).score(Xq,t) if n>2*d+1 else np.nan
    lab=(y>=np.quantile(y,0.75)).astype(int)
    pl=cross_val_predict(LogisticRegression(C=1.0,max_iter=2000),X,lab,cv=loo); acc=(pl==lab).mean(); base=max(lab.mean(),1-lab.mean())
    print(f'{k} {n:2d} {d} | {r2:.2f} {loo_r2:6.2f} | {gp_r2:6.2f} | {sp:.3f} | {q2-r2 if q2==q2 else np.nan:.2f} | {acc:.2f} {base:.2f} |', np.round(lin.coef_,2))
# F5 log
X,y=L(5); t=np.log(y); lin=LinearRegression().fit(X,t); print('F5 log-linear R2',round(lin.score(X,t),2),np.round(lin.coef_,2))
print('--- logistic, standardised, C=10, top-25% label')
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
for k in range(1,9):
    X,y=L(k); lab=(y>=np.quantile(y,0.75)).astype(int)
    mdl=make_pipeline(StandardScaler(),LogisticRegression(C=10,max_iter=5000))
    pl=cross_val_predict(mdl,X,lab,cv=loo); acc=(pl==lab).mean(); base=max(lab.mean(),1-lab.mean())
    c=mdl.fit(X,lab)[-1].coef_[0]
    print(k,'acc %.2f base %.2f'%(acc,base),'coef',np.round(c,2))
# F2 1D view: output vs x1
X,y=L(2); o=np.argsort(X[:,0]); print('F2 x1 sorted',np.round(X[o,0],2).tolist(),np.round(y[o],2).tolist())
