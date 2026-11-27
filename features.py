"""Fold-local transformations; all ratios are proxies of aggregated morphology."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from cohort import FEATURES

def proxies(a):
    x = pd.DataFrame(a, columns=FEATURES)
    z = {}
    def ratio(name, numerator, denominator):
        z[name] = numerator / denominator.where(denominator.abs() > 1e-10)
    for name in ("radius","area","perimeter","texture","concavity"):
        mean = x[name+"_mean"]
        ratio(name+"_worst_ratio", x[name+"_worst"], mean)
        z[name+"_excess"] = x[name+"_worst"] - mean
        if name != "concavity":
            ratio(name+"_relative_se", x[name+"_se"], mean)
    r,p,a = (x[s+"_mean"] for s in ("radius","perimeter","area"))
    ratio("p2_area", p*p,a); ratio("area_r2",a,r*r); ratio("p_r",p,r)
    ratio("compact_smooth", x.compactness_mean, x.smoothness_mean)
    z["concave_interaction"] = x.concavity_mean*x["concave points_mean"]
    z["symmetry_concavity"] = x.symmetry_mean*x.concavity_mean
    return pd.concat([x,pd.DataFrame(z,index=x.index)],axis=1).replace([np.inf,-np.inf],np.nan)

class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Keep the first representative of each strongly associated set, in schema order."""
    def __init__(self, cutoff=.90):
        self.cutoff = cutoff
    def fit(self, X, y=None):
        corr = pd.DataFrame(X).corr(method="spearman").abs().to_numpy()
        keep = []
        for j in range(corr.shape[0]):
            if not any(corr[j,k] >= self.cutoff for k in keep):
                keep.append(j)
        self.keep_ = keep
        return self
    def transform(self, X):
        return np.asarray(X)[:,self.keep_]
