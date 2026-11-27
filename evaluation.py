"""Binary metrics, operating points, finite-sample prediction sets and uncertainty."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn import metrics as m

def div(a,b):
    return float(a/b) if b else float("nan")

def metrics(y, p, threshold=.5):
    pred = np.asarray(p) >= threshold
    tn, fp, fn, tp = map(int, m.confusion_matrix(y,pred,labels=[0,1]).ravel())
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=m.accuracy_score(y,pred),
                balanced=m.balanced_accuracy_score(y,pred), sensitivity=div(tp,tp+fn),
                specificity=div(tn,tn+fp),precision=div(tp,tp+fp),npv=div(tn,tn+fn),
                f1=m.f1_score(y,pred,zero_division=0),f2=m.fbeta_score(y,pred,beta=2,zero_division=0),
                auc=m.roc_auc_score(y,p),ap=m.average_precision_score(y,p),
                mcc=m.matthews_corrcoef(y,pred),kappa=m.cohen_kappa_score(y,pred),
                brier=m.brier_score_loss(y,p),logloss=m.log_loss(y,p,labels=[0,1]),
                fpr=div(fp,fp+tn),fnr=div(fn,fn+tp))

def curve(y,p):
    y,p=np.asarray(y),np.asarray(p)
    # Include both endpoints; compare using >= consistently, including tied probabilities.
    rows=[]
    for t in np.unique(np.r_[0., p, 1., np.nextafter(1.,2.)]):
        pos=p>=t
        tp=int(sum(pos & (y==1))); fp=int(sum(pos & (y==0)))
        fn=int(sum(y==1)-tp); tn=int(sum(y==0)-fp)
        se,sp=div(tp,tp+fn),div(tn,tn+fp)
        rows.append(dict(threshold=t,sensitivity=se,specificity=sp,fn=fn,fp=fp,tp=tp,tn=tn,
                         precision=div(tp,tp+fp),balanced=(se+sp)/2,youden=se+sp-1,
                         accuracy=(tp+tn)/len(y),f2=div(5*tp,5*tp+4*fn+fp),
                         **{f"cost_{c}":c*fn+fp for c in (1,2,5,10,20)}))
    return pd.DataFrame(rows)

def operating_point(table, target):
    ok=table.loc[table.sensitivity>=target]
    return float(ok.sort_values(["specificity","sensitivity","threshold"],ascending=False).iloc[0].threshold)

def conformal_q(y,p,alpha):
    """Higher order statistic of 1 - probability assigned to the true diagnosis."""
    y,p=np.asarray(y),np.asarray(p)
    scores=np.where(y==1,1-p,p)
    k=int(np.ceil((len(y)+1)*(1-alpha)))
    return 1. if k>len(y) else float(np.sort(scores)[k-1])

def sets(p,q):
    p=np.asarray(p)
    return np.column_stack((p<=q,1-p<=q))

def selective(y,p,q):
    y=np.asarray(y); s=sets(p,q); size=s.sum(axis=1); auto=size==1
    labels=s.argmax(axis=1)
    return dict(coverage=float(s[np.arange(len(y)),y].mean()), mean_size=float(size.mean()),
                abstain=int(sum(~auto)),empty=int(sum(size==0)),both=int(sum(size==2)),
                auto=int(auto.sum()),auto_accuracy=div(sum(auto & (labels==y)),sum(auto)),
                auto_sensitivity=div(sum(auto & (labels==1)&(y==1)),sum(auto & (y==1))),
                auto_specificity=div(sum(auto & (labels==0)&(y==0)),sum(auto & (y==0))))

def wilson(k,n):
    z=norm.ppf(.975); p=k/n; d=1+z*z/n
    return [(p+z*z/(2*n)+s*z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d for s in (-1,1)]

def paired_auc(y,p,reference,seed):
    """Paired, diagnosis-stratified holdout bootstrap, conditional on the fitted models."""
    rng=np.random.default_rng(seed); y=np.asarray(y); a=np.where(y==0)[0]; b=np.where(y==1)[0]
    vals=[]
    for _ in range(1000):
        i=np.r_[rng.choice(a,len(a)),rng.choice(b,len(b))]
        vals.append(m.roc_auc_score(y[i],p[i])-m.roc_auc_score(y[i],reference[i]))
    return np.quantile(vals,[.025,.975]).tolist()
