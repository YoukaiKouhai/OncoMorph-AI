"""Locate OOF errors in label-free projections and compare their morphology profiles."""
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cohort import ROOT, cohort
from explore import save, COLORS

def generate(run):
    seed=json.loads((run/"manifest.json").read_text())["settings"]["seed"]
    X,y,_,dev,_,_=cohort(seed);out=run/"diagnostics"
    errors=pd.read_csv(out/"errors.csv").set_index("row")
    geom=pd.read_csv(run/"eda"/"embedding.csv").set_index("row")
    records=errors.join(geom.drop(columns="y"))
    records.to_csv(out/"error_locations.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,cols,title in [(axes[0],["pc1","pc2"],"PCA"),(axes[1],["umap1","umap2"],"UMAP")]:
        for key,c in enumerate(COLORS):
            sub=records[records.y==key];ax.scatter(sub[cols[0]],sub[cols[1]],s=13,c=c,alpha=.5,label=["Benign","Malignant"][key])
        err=records[records.mistake];ax.scatter(err[cols[0]],err[cols[1]],marker="o",facecolors="none",edgecolors="black",s=90,label="OOF error")
        ax.set(title=title+" · development only",xlabel=cols[0],ylabel=cols[1]);ax.legend()
    save(fig,out,"error-locations")
    names=["radius_mean","concavity_mean","concave points_mean","radius_worst","texture_worst","smoothness_worst"]
    z=(X.loc[dev,names]-X.loc[dev,names].mean())/X.loc[dev,names].std()
    fig,ax=plt.subplots(figsize=(9,5))
    for kind,color in enumerate(COLORS):
        group=z.loc[y.loc[dev]==kind]
        ax.fill_between(range(len(names)),group.quantile(.25),group.quantile(.75),color=color,alpha=.15)
        ax.plot(range(len(names)),group.median(),color=color,label=["Benign median","Malignant median"][kind])
    for row in errors.nlargest(3,"n_model_errors").index:
        ax.plot(range(len(names)),z.loc[row],":o",label=f"Study row {row}")
    ax.set(xticks=range(len(names)),xticklabels=names,ylabel="Development standard deviations",title="Shared errors versus class medians and interquartile ranges")
    ax.tick_params(axis="x",rotation=20);ax.legend();save(fig,out,"error-profiles")
    folds=pd.read_csv(run/"folds.csv")
    names=["L2 reference","LR sparse","SVM rbf","Forest","LR proxies","Soft vote","Stacking"]
    fig,ax=plt.subplots(figsize=(9,4))
    for k,name in enumerate(names):
        v=folds[folds.model==name].ap
        ax.scatter(np.full(len(v),k),v,c=COLORS[0]);ax.hlines(v.mean(),k-.22,k+.22,color=COLORS[1])
    ax.set(xticks=range(len(names)),xticklabels=names,ylabel="Average precision",title="Each point is a development validation fold; bars are means")
    save(fig,out,"fold-distributions")
    manifest=json.loads((run/"final.json").read_text());m=manifest["selected"]
    cm=np.array([[m["tn"],m["fp"]],[m["fn"],m["tp"]]])
    fig,ax=plt.subplots(figsize=(4,4));ax.imshow(cm,cmap="Blues")
    for i,j in np.ndindex(cm.shape): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "#132d36",fontsize=18)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Benign","Malignant"],yticklabels=["Benign","Malignant"],
           xlabel="Predicted",ylabel="Recorded",title="Locked holdout · fixed threshold")
    save(fig,out,"holdout-matrix")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run");a=p.parse_args();generate(ROOT/"runs"/a.run)
