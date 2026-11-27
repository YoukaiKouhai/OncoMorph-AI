"""Run a versioned experiment. No fit or output writes on import."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import logging
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from threadpoolctl import threadpool_limits
from candidates import registry
from cohort import CSV, ROOT, cohort
from evaluation import metrics, curve, operating_point, paired_auc, conformal_q, selective, wilson

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str),encoding="utf8")

def fitted(entry,X,y,inner,seed):
    estimator,grid=entry
    if not grid:
        return clone(estimator).fit(X,y),{}
    cv=StratifiedKFold(inner,shuffle=True,random_state=seed)
    search=GridSearchCV(estimator,grid,scoring="average_precision",cv=cv,error_score="raise")
    search.fit(X,y)
    return search.best_estimator_,search.best_params_

def run(mode,out,development_only=False):
    cfg=json.loads((ROOT/"settings.json").read_text()); seed=cfg["seed"]; budget=cfg[mode]
    X,y,ids,dev,cal,test=cohort(seed)
    out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out/"run.log"),logging.StreamHandler()])
    write_json(out/"manifest.json",dict(mode=mode,settings=cfg,data_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(),
        versions={p:version(p) for p in ("scikit-learn","numpy","pandas","scipy","joblib","xgboost","lightgbm","catboost","imbalanced-learn")}))
    pd.concat([pd.DataFrame(dict(row=i,role=role,id=ids.loc[i].values)) for i,role in
               [(dev,"development"),(cal,"conformal"),(test,"holdout")]]).to_csv(out/"partitions.csv",index=False)
    candidates=registry(seed,mode=="research")
    splitter=RepeatedStratifiedKFold(n_splits=budget["folds"],n_repeats=budget["repeats"],random_state=seed)
    folds=list(splitter.split(X.loc[dev],y.loc[dev]))
    log=[]; predictions=[]; selected=[]
    for name,entry in candidates.items():
        logging.info("Benchmark: %s",name)
        for fold,(a,b) in enumerate(folds):
            train,valid=dev[a],dev[b]; start=perf_counter()
            model,params=fitted(entry,X.loc[train],y.loc[train],budget["inner"],seed)
            elapsed=perf_counter()-start; start=perf_counter()
            p=model.predict_proba(X.loc[valid])[:,1]; infer=perf_counter()-start
            selector=getattr(model,"named_steps",{}).get("select")
            features=list(X.columns)
            if hasattr(selector,"get_support"):
                features=list(X.columns[selector.get_support()])
                selected.extend(dict(model=name,fold=fold,feature=f) for f in features)
            elif hasattr(selector,"keep_"):
                features=list(X.columns[selector.keep_])
            count=getattr(getattr(model,"named_steps",{}).get("model"),"n_features_in_",len(features))
            log.append(dict(model=name,fold=fold,fit_s=elapsed,infer_us=1e6*infer/len(valid),
                            n_features=count,params=json.dumps(params),**metrics(y.loc[valid],p)))
            predictions.extend(dict(model=name,fold=fold,row=int(i),y=int(y[i]),p=v) for i,v in zip(valid,p))
        pd.DataFrame(log).to_csv(out/"folds.csv",index=False)
    df=pd.DataFrame(log); oof=pd.DataFrame(predictions); oof.to_csv(out/"oof.csv",index=False)
    pd.DataFrame(selected).to_csv(out/"feature_stability.csv",index=False)
    board=df.drop(columns=["fold","params"]).groupby("model").mean().sort_values("ap",ascending=False)
    board["ap_sd"]=df.groupby("model").ap.std(); board.to_csv(out/"leaderboard.csv")
    if development_only:
        logging.info("Development replication complete; no holdout predictions or replacement artifact.")
        return
    ref="L2 reference"; winner=ref if board.ap.iloc[0]-board.loc[ref,"ap"]<=cfg["ap_tolerance"] else board.index[0]
    def dev_scores(name):
        return oof[oof.model==name].groupby("row").p.mean().reindex(dev).to_numpy()
    table=curve(y.loc[dev],dev_scores(winner)); table.to_csv(out/"thresholds.csv",index=False)
    t=operating_point(table,cfg["target_sensitivity"])
    systems={}
    for name in dict.fromkeys([ref,winner]):
        systems[name]=fitted(candidates[name],X.loc[dev],y.loc[dev],budget["inner"],seed)[0]
    model=systems[winner]; pcal=model.predict_proba(X.loc[cal])[:,1]
    q=conformal_q(y.loc[cal],pcal,cfg["alpha"])
    detector=IsolationForest(random_state=seed,contamination=.025,n_estimators=100).fit(X.loc[dev])
    bundle=dict(models=systems,winner=winner,threshold=t,q=q,features=list(X.columns),ood=detector,
                minima=X.loc[dev].min(),maxima=X.loc[dev].max(),sha=hashlib.sha256(CSV.read_bytes()).hexdigest())
    joblib.dump(bundle,out/"system.joblib",compress=3)
    # Decisions and artifact frozen above. The holdout is accessed only for the final report.
    p=model.predict_proba(X.loc[test])[:,1]; pref=systems[ref].predict_proba(X.loc[test])[:,1]
    m=metrics(y.loc[test],p,t)
    final=dict(winner=winner,threshold=t,q=q,calibration_n=len(cal),development_n=len(dev),test_n=len(test),
               selected=m,default_threshold=metrics(y.loc[test],p),baseline=metrics(y.loc[test],pref),
               sensitivity_ci=wilson(m["tp"],m["tp"]+m["fn"]),specificity_ci=wilson(m["tn"],m["tn"]+m["fp"]),
               delta_auc_ci=paired_auc(y.loc[test],p,pref,seed),selective=selective(y.loc[test],p,q))
    write_json(out/"final.json",final)
    print(json.dumps(final,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode",choices=["quick","research"],default="quick")
    parser.add_argument("--name",default=None)
    parser.add_argument("--development-only",action="store_true",help="Never evaluate holdout or replace the primary model.")
    args=parser.parse_args()
    run_id=args.name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not run_id.replace("-","").replace("_","").isalnum(): parser.error("Use a simple run name.")
    with threadpool_limits(limits=1):
        run(args.mode,ROOT/"runs"/run_id,args.development_only)
