"""Post-fit diagnostics on development folds. Never use the locked holdout for exploration."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import logit
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.covariance import LedoitWolf
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve, precision_recall_curve
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from cohort import cohort, ROOT, FEATURES
from candidates import registry
from evaluation import metrics, operating_point, curve, conformal_q
from explore import save, COLORS
from run_study import write_json

def investigate(run):
    bundle=joblib.load(run/"system.joblib"); final=json.loads((run/"final.json").read_text())
    cfg=json.loads((run/"manifest.json").read_text())["settings"]; seed=cfg["seed"]
    X,y,ids,dev,cal,_=cohort(seed); candidates=registry(seed)
    out=run/"diagnostics"; out.mkdir(exist_ok=True)
    oof=pd.read_csv(run/"oof.csv")
    wide=oof.pivot_table(index="row",columns="model",values="p").loc[dev]
    ref="L2 reference"; chosen=bundle["winner"]; t=bundle["threshold"]
    labels=y.loc[dev]; scores=wide[chosen]; pred=scores>=t
    independent=["L2 reference","SVM rbf","Forest","KNN","Gaussian NB","CatBoost","Small MLP"]
    error=(wide[independent]>=.5).ne(labels,axis=0)
    error.astype(int).corr().to_csv(out/"error_correlations.csv")
    agreement=pd.DataFrame({c:(wide[independent]>=.5).eq(wide[c]>=.5,axis=0).mean() for c in independent})
    agreement.to_csv(out/"agreement.csv")
    trace=pd.DataFrame(dict(id=ids.loc[dev],y=labels,p=scores,mistake=pred!=labels,
        false_negative=(~pred)&(labels==1),false_positive=pred&(labels==0),
        high_conf_error=((scores>.9)&(labels==0))|((scores<.1)&(labels==1)),
        n_model_errors=error.sum(axis=1),score_sd=wide[independent].std(axis=1),
        distance_to_threshold=(scores-t).abs()))
    trace.index.name="row"
    fig,ax=plt.subplots(1,2,figsize=(11,5));ax[0].imshow(agreement,vmin=.8,vmax=1,cmap="viridis")
    ax[0].set(xticks=range(7),yticks=range(7),yticklabels=independent,title="Binary prediction agreement")
    ax[0].set_xticklabels(independent,rotation=55,ha="right")
    hard=error.sum(axis=1).nlargest(20).index
    ax[1].imshow(error.loc[hard],cmap="Greys",aspect="auto");ax[1].set(yticks=range(len(hard)),yticklabels=hard,
        xticks=range(7),title="OOF errors · most shared (dark = wrong)")
    ax[1].set_xticklabels(independent,rotation=55,ha="right");save(fig,out,"agreement")

    # Reconstruct the reference outer folds for out-of-sample explanations and perturbations.
    stresses=[]; importance=[]; shapes=[]; learning=[]
    count=json.loads((run/"manifest.json").read_text())["mode"]
    cv=RepeatedStratifiedKFold(n_splits=cfg[count]["folds"],n_repeats=1,random_state=seed)
    for fold,(a,b) in enumerate(cv.split(dev,labels)):
        tr,va=dev[a],dev[b]; xt,xv=X.loc[tr],X.loc[va]
        model=clone(candidates[ref][0]).fit(xt,y.loc[tr]); pv=model.predict_proba(xv)[:,1]
        transformed=model[:-1].transform(xv); coef=model[-1].coef_[0]
        # For standardized independent-background linear SHAP in log odds, the training mean
        # is zero. The contributions sum exactly to the logit minus the intercept.
        shapes.append(pd.DataFrame(transformed*coef,index=va,columns=FEATURES))
        std=model.named_steps["scale"]
        nn=NearestNeighbors(n_neighbors=1).fit(std.transform(xt.values))
        dist,near=nn.kneighbors(std.transform(xv.values))
        trace.loc[va,"nearest_train_row"]=tr[near[:,0]]; trace.loc[va,"nearest_distance"]=dist[:,0]
        perm=permutation_importance(model,xv,y.loc[va],n_repeats=6,scoring="average_precision",random_state=seed)
        importance.append(perm.importances_mean)
        rng=np.random.default_rng(seed+fold)
        def stress(tag,frame):
            stresses.append(dict(fold=fold,condition=tag,**metrics(y.loc[va],model.predict_proba(frame)[:,1])))
        stress("clean",xv)
        # Shared size factor for radius/perimeter, squared for area. This is not an
        # instrument error model. Use identical latent noise across severity levels.
        eps=rng.normal(size=(len(va),1)); mask=rng.uniform(size=xv.shape)
        for level in (.01,.02,.05,.1,.2):
            noise=xv.copy()
            for c in noise:
                if c.split("_")[0] in ("radius","perimeter","area"):
                    noise[c]*=np.exp(eps[:,0]*level*(2 if c.startswith("area") else 1))
            stress(f"size noise {level}",noise)
            stress(f"random missing {level}",xv.mask(mask<level))
        for prefix in ("radius_mean","area_","concavity_"):
            xx=xv.copy();xx.loc[:,[c for c in xx if c.startswith(prefix)]]=np.nan
            stress("missing "+prefix,xx)
        for fraction in (.1,.25,.5,.75,1.):
            ix=tr if fraction==1 else train_test_split(tr,train_size=fraction,stratify=y.loc[tr],random_state=seed)[0]
            lm=clone(candidates[ref][0]).fit(X.loc[ix],y.loc[ix])
            learning.append(dict(fold=fold,fraction=fraction,n=len(ix),ap=average_precision_score(y.loc[va],lm.predict_proba(xv)[:,1])))
    shap_oof=pd.concat(shapes).loc[dev];shap_oof.to_csv(out/"linear_contributions_oof.csv")
    imp=pd.DataFrame({"feature":FEATURES,"permutation_ap_drop":np.mean(importance,axis=0),
        "fold_sd":np.std(importance,axis=0),"mean_abs_linear_shap":shap_oof.abs().mean().to_numpy()})
    imp.sort_values("permutation_ap_drop",ascending=False).to_csv(out/"importance.csv",index=False)
    stressdf=pd.DataFrame(stresses);stressdf.to_csv(out/"stress.csv",index=False)
    learn=pd.DataFrame(learning);learn.to_csv(out/"learning.csv",index=False)
    trace.to_csv(out/"errors.csv")
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    imp.nlargest(10,"mean_abs_linear_shap").sort_values("mean_abs_linear_shap").plot.barh(x="feature",y="mean_abs_linear_shap",ax=ax[0],color=COLORS[0],legend=False)
    ax[0].set_title("OOF contributions · mean absolute log odds")
    stressdf.groupby("condition").balanced.mean().sort_values().plot.barh(ax=ax[1],color=COLORS[1]);ax[1].set_title("Hypothetical stress · balanced accuracy")
    save(fig,out,"stress-importance")

    models=[ref,"LR sigmoid","LR isotonic","Soft vote","LR sparse"]
    fig,axes=plt.subplots(2,3,figsize=(15,9));calrows=[]
    for name in models:
        prob=wide[name].values
        fpr,tpr,_=roc_curve(labels,prob); prec,rec,_=precision_recall_curve(labels,prob)
        axes[0,0].plot(fpr,tpr,label=name);axes[0,1].plot(rec,prec,label=name)
        actual,est=calibration_curve(labels,prob,n_bins=8,strategy="uniform");axes[0,2].plot(est,actual,".-",label=name)
        bins=np.clip((prob*8).astype(int),0,7)
        ece=sum((bins==i).mean()*abs(prob[bins==i].mean()-labels.to_numpy()[bins==i].mean()) for i in np.unique(bins))
        slope=LogisticRegression(penalty=None).fit(logit(np.clip(prob,1e-6,1-1e-6))[:,None],labels)
        calrows.append(dict(model=name,ece=ece,intercept=slope.intercept_[0],slope=slope.coef_[0,0],**metrics(labels,prob)))
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    axes[0,0].set(xlabel="False positive rate",ylabel="Sensitivity",title="Development OOF ROC")
    axes[0,1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall");axes[0,2].plot([0,1],[0,1],"k:")
    axes[0,2].set(xlabel="Mean estimate",ylabel="Malignant fraction",title="Reliability · 8 equal-width bins");axes[0,0].legend(fontsize=8)
    learn.groupby("fraction").ap.mean().plot(marker="o",ax=axes[1,0],title="Reference learning curve",ylabel="Mean validation AP")
    lb=pd.read_csv(run/"leaderboard.csv").set_index("model")
    ks=[3,5,8,10,15,30];axes[1,1].plot(ks,[lb.loc[f"LR MI {k}" if k<30 else ref,"ap"] for k in ks],"o-")
    axes[1,1].set(title="MI selection in training folds",xlabel="Input measurements",ylabel="Mean AP")
    order=np.argsort(-np.abs(scores.to_numpy()-.5));errors=(scores.to_numpy()>=.5)!=labels.to_numpy()
    coverage=np.arange(1,len(dev)+1)/len(dev);risk=np.cumsum(errors[order])/np.arange(1,len(dev)+1)
    axes[1,2].plot(coverage,risk);axes[1,2].set(title="Confidence-ranked risk",xlabel="Fraction retained",ylabel="Error among retained")
    save(fig,out,"validation")
    thresholds=curve(labels,scores); thresholds.to_csv(out/"threshold_curve.csv",index=False)
    policies={**{f"sensitivity_{v}":operating_point(thresholds,v) for v in (.95,.97,.99)},
              **{c:float(thresholds.loc[thresholds[c].idxmax(),"threshold"]) for c in ("accuracy","balanced","youden","f2")},
              **{c:float(thresholds.loc[thresholds[c].idxmin(),"threshold"]) for c in thresholds if c.startswith("cost")}}
    write_json(out/"operating_points.json",policies)
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for cols,axes in [(["sensitivity","specificity","precision"],ax[0]),(["fp","fn"],ax[1]),
                       ([c for c in thresholds if c.startswith("cost_")],ax[2])]:
        thresholds.plot(x="threshold",y=cols,ax=axes)
    ax[2].set_ylabel("Illustrative total cost");save(fig,out,"operating-points")
    # Development visualizations, not independent performance claims.
    refmodel=bundle["models"][ref];st=refmodel.named_steps["scale"]; z=st.transform(X.loc[dev].values)
    coeff=refmodel[-1].coef_[0]
    pd.Series(coeff,index=FEATURES,name="standardized_log_odds").to_csv(out/"coefficients.csv")
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    PartialDependenceDisplay.from_estimator(refmodel,X.loc[dev],features=["radius_worst","texture_worst"],kind="both",
        subsample=35,random_state=seed,ax=ax);save(fig,out,"pdp-ice")
    import shap
    explanation=shap.Explanation(values=z*coeff,base_values=np.full(len(z),refmodel[-1].intercept_[0]),
                                 data=X.loc[dev].to_numpy(),feature_names=FEATURES)
    shap.plots.beeswarm(explanation,max_display=12,show=False);save(plt.gcf(),out,"shap-beeswarm")
    shap.plots.bar(explanation,max_display=12,show=False);save(plt.gcf(),out,"shap-bar")
    shap.plots.scatter(explanation[:,"texture_worst"],show=False);save(plt.gcf(),out,"shap-dependence")
    # Select examples using OOF errors; explain the *refitted reference*, not an OOF prediction.
    samples={"fp":trace[trace.false_positive],"fn":trace[trace.false_negative],
             "correct_m":trace[(~trace.mistake)&(trace.y==1)],"correct_b":trace[(~trace.mistake)&(trace.y==0)],
             "borderline":trace}
    for name,records in samples.items():
        if not records.empty:
            ix=records.distance_to_threshold.idxmin()
            shap.plots.waterfall(explanation[list(dev).index(ix)],max_display=9,show=False)
            plt.title(f"Refitted reference · development row {ix} · OOF {name}");save(plt.gcf(),out,"waterfall-"+name)
    # Portable coefficients make the public demonstration entirely local to the browser.
    portable={}
    for name in [ref,"LR cost"]:
        estimator=refmodel if name==ref else clone(candidates[name][0]).fit(X.loc[dev],labels)
        scaler=estimator.named_steps["scale"]; mdl=estimator[-1]
        portable[name]=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=mdl.coef_[0].tolist(),
            intercept=mdl.intercept_[0],q=conformal_q(y.loc[cal],estimator.predict_proba(X.loc[cal])[:,1],cfg["alpha"]))
    cov=LedoitWolf().fit(z)
    # Development examples contain measurements only; use row offsets, never original identifiers.
    src=dict(features=FEATURES,models=portable,selected=chosen,threshold=t,final=final,
        leaderboard=lb.reset_index().to_dict("records"),probabilities={k:wide[k].tolist() for k in wide},
        rows=dev.tolist(),labels=labels.tolist(),measurements=X.loc[dev].values.tolist(),
        precision_matrix=cov.precision_.tolist(),distance_limit=float(np.quantile(cov.mahalanobis(z),.975)),
        min=X.loc[dev].min().tolist(),max=X.loc[dev].max().tolist(),
        risk=dict(coverage=coverage.tolist(),error=risk.tolist()))
    (out/"dashboard.json").write_text(pd.Series(src).to_json(double_precision=15),encoding="utf8")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("run");args=parser.parse_args()
    with threadpool_limits(1): investigate(ROOT/"runs"/args.run)
