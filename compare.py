"""Development-only comparisons and objective sensitivity; no model is reselected here."""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t
from sklearn.metrics import make_scorer, fbeta_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits
from cohort import ROOT, cohort
from candidates import registry
from evaluation import metrics, curve, operating_point
from explore import save

def sensitivity_at_specificity(estimator,X,y):
    fpr,tpr,_=roc_curve(y,estimator.predict_proba(X)[:,1])
    return float(tpr[fpr<=.10].max())

def compare(run,rep):
    out=run/"diagnostics";out.mkdir(exist_ok=True)
    cfg=json.loads((run/"manifest.json").read_text())["settings"];seed=cfg["seed"]
    X,y,_,dev,_,_=cohort(seed)
    folds=pd.read_csv(rep/"folds.csv");wide=folds.pivot(index="fold",columns="model",values="ap")
    # Nadeau–Bengio style corrected resampling approximation; exploratory, not
    # simultaneous intervals and not an external test of the selected winner.
    n=len(wide);ratio=1/(cfg["research"]["folds"]-1);ref="L2 reference"
    rows=[]
    for name in wide:
        delta=wide[name]-wide[ref];half=t.ppf(.975,n-1)*delta.std()*np.sqrt(1/n+ratio)
        rows.append(dict(model=name,mean_ap=wide[name].mean(),ap_delta=delta.mean(),
                         corrected_low=delta.mean()-half,corrected_high=delta.mean()+half))
    table=pd.DataFrame(rows).set_index("model").join(folds.groupby("model")[["fit_s","infer_us","n_features","brier","sensitivity","specificity"]].mean())
    table.to_csv(out/"paired_ablation.csv")
    names=["LR unscaled",ref,"LR tuned","LR sparse","LR proxies","LR cost","Soft vote","Stacking","LR sigmoid","LR SMOTE"]
    data=table.loc[names];fig,ax=plt.subplots(figsize=(9,5));ax.axvline(0,color="gray")
    ax.errorbar(data.ap_delta,range(len(data)),xerr=data.corrected_high-data.ap_delta,fmt="o",color="#087e83")
    ax.set(yticks=range(len(data)),yticklabels=names,xlabel="Mean paired AP change vs. L2 (approx. corrected 95% intervals)",title="What does each additional component buy?")
    save(fig,out,"ablation")
    objectives={"ap":"average_precision","auc":"roc_auc","balanced":"balanced_accuracy",
                "f2":make_scorer(fbeta_score,beta=2),"constrained":sensitivity_at_specificity}
    base=registry(seed)[ref][0];rows=[];grid={"model__C":[.1,1,10],"model__class_weight":[None,"balanced"]}
    for fold,(tr,va) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(dev,y.loc[dev])):
        a,b=dev[tr],dev[va]
        for name,score in objectives.items():
            s=GridSearchCV(base,grid,scoring=score,cv=StratifiedKFold(2,shuffle=True,random_state=seed),error_score="raise")
            s.fit(X.loc[a],y.loc[a]);p=s.predict_proba(X.loc[b])[:,1]
            rows.append(dict(fold=fold,objective=name,params=str(s.best_params_),**metrics(y.loc[b],p)))
    pd.DataFrame(rows).to_csv(out/"objective_sensitivity.csv",index=False)
    # Nested operating point comparison: derive the threshold from training-only OOF scores.
    from sklearn.model_selection import cross_val_predict
    rows=[]
    for fold,(tr,va) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(dev,y.loc[dev])):
        a,b=dev[tr],dev[va]
        train_scores=cross_val_predict(base,X.loc[a],y.loc[a],cv=StratifiedKFold(3,shuffle=True,random_state=seed),method="predict_proba")[:,1]
        fitted=base.fit(X.loc[a],y.loc[a]);scores=fitted.predict_proba(X.loc[b])[:,1]
        for name,threshold in [("default",.5),("95%-target",operating_point(curve(y.loc[a],train_scores),.95))]:
            rows.append(dict(fold=fold,policy=name,threshold=threshold,**metrics(y.loc[b],scores,threshold)))
    pd.DataFrame(rows).to_csv(out/"policy_ablation.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("primary");p.add_argument("repeated");a=p.parse_args()
    with threadpool_limits(1): compare(ROOT/"runs"/a.primary,ROOT/"runs"/a.repeated)
