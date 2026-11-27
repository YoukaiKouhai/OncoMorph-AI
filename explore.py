"""Development-only EDA. No feature ranking from these tables is used in model fitting."""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from cohort import cohort, ROOT, CSV

COLORS=["#087e83","#aa4621"]
def save(fig,out,name):
    fig.tight_layout(); fig.savefig(out/(name+".png"),dpi=165,bbox_inches="tight"); plt.close(fig)

def analyze(out, seed):
    X,y,_,dev,_,_=cohort(seed); raw=pd.read_csv(CSV)
    audit=dict(rows=len(X),features=X.shape[1],classes=raw.diagnosis.value_counts().to_dict(),
               empty_columns=raw.columns[raw.isna().all()].tolist(),missing_measurements=int(X.isna().sum().sum()),
               duplicate_ids=int(raw.id.duplicated().sum()),duplicate_rows=int(raw.duplicated().sum()),
               duplicate_profiles=int(X.duplicated().sum()),negative_values=int((X<0).sum().sum()),
               constant=X.columns[X.nunique()<=1].tolist(),
               near_constant=[c for c in X if X[c].value_counts(normalize=True).iloc[0]>=.95],
               dtypes={k:str(v) for k,v in raw.dtypes.items()})
    out.mkdir(parents=True,exist_ok=True)
    (out/"audit.json").write_text(json.dumps(audit,indent=2))
    X,y=X.loc[dev],y.loc[dev]
    rng=np.random.default_rng(seed); rows=[]; mi=mutual_info_classif(X,y,random_state=seed)
    for i,col in enumerate(X):
        a,b=(X.loc[y==v,col].to_numpy() for v in (1,0))
        u=stats.mannwhitneyu(a,b); q1,q3=np.quantile(X[col],[.25,.75]); iqr=q3-q1
        med_diff=np.median(rng.choice(a,(1000,len(a))),axis=1)-np.median(rng.choice(b,(1000,len(b))),axis=1)
        rows.append(dict(feature=col,welch_p=stats.ttest_ind(a,b,equal_var=False).pvalue,mw_p=u.pvalue,
                         rank_biserial=2*u.statistic/(len(a)*len(b))-1,
                         cohen_d=(a.mean()-b.mean())/np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2)),
                         point_biserial=stats.pointbiserialr(y,X[col]).statistic,mutual_info=mi[i],
                         median_diff=np.median(a)-np.median(b),median_diff_ci_lo=np.quantile(med_diff,.025),
                         median_diff_ci_hi=np.quantile(med_diff,.975),sd_ratio_M_B=a.std()/b.std(),
                         skew=X[col].skew(),tukey_outliers=int(((X[col]<q1-1.5*iqr)|(X[col]>q3+1.5*iqr)).sum())))
    d=pd.DataFrame(rows).set_index("feature"); d["mw_fdr"]=stats.false_discovery_control(d.mw_p)
    d["welch_fdr"]=stats.false_discovery_control(d.welch_p)
    Z=StandardScaler().fit_transform(X); pear=X.corr(); rho=X.corr(method="spearman")
    pear.to_csv(out/"pearson.csv");rho.to_csv(out/"spearman.csv")
    d["VIF"]=np.diag(np.linalg.inv(pear)); d.to_csv(out/"feature_statistics.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    axes[0].bar(["Benign","Malignant"],[sum(y==0),sum(y==1)],color=COLORS);axes[0].set_ylabel("Development observations")
    axes[1].scatter(d["skew"],d.tukey_outliers,color=COLORS[0]);axes[1].set(xlabel="Feature skewness",ylabel="Rows outside 1.5 × IQR fences")
    save(fig,out,"audit")
    fig,axes=plt.subplots(10,3,figsize=(12,23))
    for col,ax in zip(X,axes.T.flat):
        for c,color in enumerate(COLORS):
            v=X.loc[y==c,col]; ax.hist(v,bins=14,density=True,alpha=.24,color=color)
            grid=np.linspace(X[col].min(),X[col].max(),120)
            ax.plot(grid,stats.gaussian_kde(v)(grid),color=color,label=["Benign","Malignant"][c])
        ax.set_title(col); ax.set_yticks([])
    axes[0,0].legend(); save(fig,out,"distributions")
    rep=["radius_mean","texture_mean","concavity_mean","symmetry_mean"]
    fig,axes=plt.subplots(2,4,figsize=(13,6))
    for i,col in enumerate(rep):
        vals=[X.loc[y==c,col] for c in (0,1)]
        axes[0,i].boxplot(vals,tick_labels=["B","M"]); axes[0,i].set_title(col)
        v=axes[1,i].violinplot(vals,showmedians=True)
        for j,body in enumerate(v["bodies"]): body.set_facecolor(COLORS[j])
        axes[1,i].set_xticks([1,2],["B","M"])
    save(fig,out,"morphology")
    fig,axes=plt.subplots(1,2,figsize=(13,8)); dendrogram(linkage(squareform(1-rho.abs(),checks=False),method="average"),
           labels=X.columns,orientation="left",ax=axes[0],color_threshold=0)
    im=axes[1].imshow(rho,vmin=-1,vmax=1,cmap="coolwarm")
    axes[1].set_yticks(range(30),X.columns,fontsize=7); axes[1].set_title("Spearman correlation · schema order")
    fig.colorbar(im,ax=axes[1],shrink=.6);save(fig,out,"redundancy")
    from umap import UMAP
    pca=PCA().fit(Z); pcs=pca.transform(Z); um=UMAP(n_components=2,random_state=seed,n_jobs=1).fit_transform(Z)
    pd.DataFrame(dict(row=dev,y=y.to_numpy(),pc1=pcs[:,0],pc2=pcs[:,1],umap1=um[:,0],umap2=um[:,1])).to_csv(out/"embedding.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for c in (0,1):
        mask=(y==c).to_numpy()
        for ax,coords,title in [(axes[0,0],pcs,"PCA"),(axes[0,1],um,"UMAP"),
                                (axes[1,0],X[["radius_mean","texture_mean"]].values,"Mean radius vs. texture")]:
            ax.scatter(coords[mask,0],coords[mask,1],s=13,alpha=.65,c=COLORS[c],marker=["o","^"][c],label=["Benign","Malignant"][c])
            ax.set_title(title); ax.legend()
    axes[1,1].plot(np.arange(1,31),np.cumsum(pca.explained_variance_ratio_));axes[1,1].set(xlabel="Principal components",ylabel="Cumulative variance explained")
    save(fig,out,"projection")
    stats_out={"pca_2d_variance":pca.explained_variance_ratio_[:2].sum(),"condition_number":np.linalg.cond(Z),
               "pca_label_silhouette":silhouette_score(pcs[:,:2],y),"umap_label_silhouette":float(silhouette_score(um,y))}
    (out/"geometry.json").write_text(json.dumps(stats_out,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run");args=p.parse_args()
    with threadpool_limits(1): analyze(ROOT/"runs"/args.run/"eda",json.loads((ROOT/"settings.json").read_text())["seed"])
