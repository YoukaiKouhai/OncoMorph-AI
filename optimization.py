"""Secondary, bounded searches on development only; never change the primary release."""
import argparse
import json
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits
from candidates import registry
from cohort import ROOT, cohort
from evaluation import metrics
from explore import save

def experiment(run):
    cfg=json.loads((run/"manifest.json").read_text())["settings"];seed=cfg["seed"]
    X,y,_,dev,_,_=cohort(seed);registry_=registry(seed)
    trees=dict(n_estimators=[50,100,180],max_depth=[3,6,None],min_samples_leaf=[1,2,4],
               max_features=["sqrt",.5,1.],class_weight=[None,"balanced"])
    grid={"LR elastic":dict(C=loguniform(.05,10),l1_ratio=[.1,.5,.9],class_weight=[None,"balanced"]),
          "SVM rbf":dict(C=loguniform(.1,20),gamma=["scale",.005,.05,.2],kernel=["rbf","poly","linear"],class_weight=[None,"balanced"]),
          "Forest":trees,"Extra trees":trees,
          "XGBoost":dict(learning_rate=[.025,.08,.16],max_depth=[2,3,5],n_estimators=[50,100],
                         subsample=[.75,1.],colsample_bytree=[.6,1.],reg_alpha=[0,.3,1],reg_lambda=[1,3,8]),
          "Small MLP":dict(hidden_layer_sizes=[(8,),(16,),(12,6)],activation=["tanh","relu"],
                          learning_rate_init=[.001,.01],alpha=loguniform(.01,2),early_stopping=[True,False])}
    rows=[];trials=[]
    cv=StratifiedKFold(3,shuffle=True,random_state=seed)
    for name,space in grid.items():
        base=registry_[name][0]
        if name=="Small MLP":base.set_params(model__solver="adam",model__max_iter=400)
        for fold,(train,valid) in enumerate(cv.split(dev,y.loc[dev])):
            a,b=dev[train],dev[valid]
            search=RandomizedSearchCV(base,{"model__"+k:v for k,v in space.items()},n_iter=6,random_state=seed,
                        scoring="average_precision",cv=StratifiedKFold(2,shuffle=True,random_state=seed),error_score="raise")
            start=perf_counter();search.fit(X.loc[a],y.loc[a]);elapsed=perf_counter()-start
            pv=search.predict_proba(X.loc[b])[:,1]
            rows.append(dict(family=name,fold=fold,best=json.dumps(search.best_params_,default=str),
                             fit_s=elapsed,**metrics(y.loc[b],pv)))
            trials.extend(dict(family=name,fold=fold,params=json.dumps(p,default=str),inner_ap=s) for p,s in
                          zip(search.cv_results_["params"],search.cv_results_["mean_test_score"]))
    out=run/"diagnostics";pd.DataFrame(rows).to_csv(out/"bounded_search.csv",index=False)
    pd.DataFrame(trials).to_csv(out/"search_trials.csv",index=False)
    # A validation curve explicitly distinguishes training vs unseen fold performance.
    from sklearn.model_selection import validation_curve
    strengths=np.logspace(-3,2,8)
    train,valid=validation_curve(registry_["L2 reference"][0],X.loc[dev],y.loc[dev],param_name="model__C",
                      param_range=strengths,cv=cv,scoring="average_precision")
    fig,ax=plt.subplots(figsize=(6,4))
    for label,v in [("Training",train),("Validation",valid)]:
        ax.semilogx(strengths,v.mean(axis=1),marker="o",label=label)
    ax.set(xlabel="C (weaker regularization to the right)",ylabel="Average precision",title="Reference sensitivity to regularization")
    ax.legend();save(fig,out,"regularization-curve")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("run");args=parser.parse_args()
    with threadpool_limits(1): experiment(ROOT/"runs"/args.run)
