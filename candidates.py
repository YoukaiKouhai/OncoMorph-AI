"""Explicit, intentionally small search spaces. Pipelines start at raw measurements."""
import numpy as np
from functools import partial
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE, RFECV, SequentialFeatureSelector, SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from features import CorrelationFilter, proxies

def registry(seed: int, research=False):
    from imblearn.pipeline import Pipeline as SamplingPipeline
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    def lr(**kw):
        return LogisticRegression(max_iter=4000, random_state=seed, **kw)
    def pipe(model, *, scale=None, select="passthrough", derive="passthrough"):
        return Pipeline([("derive",derive),("impute",SimpleImputer(strategy="median")),
                         ("scale",StandardScaler() if scale is None else scale),("select",select),("model",model)])
    def svc(kernel):
        return SVC(kernel=kernel,probability=True,random_state=seed)
    def forest(cls):
        return cls(n_estimators=80,random_state=seed,n_jobs=1)
    models={}
    def put(name,model,grid=None):
        models[name]=(model,grid or {})
    put("Prior",pipe(DummyClassifier(strategy="prior")))
    put("L2 reference",pipe(lr()))
    put("LR unscaled",pipe(lr(),scale="passthrough"))
    put("LR tuned",pipe(lr()),{"model__C":[.1,1.,10.]})
    put("LR L1",pipe(lr(penalty="l1",solver="liblinear")),{"model__C":[.2,1.]})
    put("LR elastic",pipe(lr(penalty="elasticnet",solver="saga",l1_ratio=.5)),{"model__l1_ratio":[.25,.75]})
    put("LDA",pipe(LinearDiscriminantAnalysis()))
    put("QDA",pipe(QuadraticDiscriminantAnalysis()),{"model__reg_param":[.05,.3]})
    put("Gaussian NB",pipe(GaussianNB()))
    put("KNN",pipe(KNeighborsClassifier()),{"model__n_neighbors":[5,11]})
    for k in ("linear","rbf","poly"):
        put("SVM "+k,pipe(svc(k)),{"model__C":[.5,3.]})
    put("Decision tree",pipe(DecisionTreeClassifier(random_state=seed)),{"model__max_depth":[3,5]})
    for name,clf in [("Forest",RandomForestClassifier),("Extra trees",ExtraTreesClassifier)]:
        put(name,pipe(forest(clf)),{"model__min_samples_leaf":[1,3]})
    put("Gradient boost",pipe(GradientBoostingClassifier(n_estimators=60,random_state=seed)))
    put("Histogram boost",pipe(HistGradientBoostingClassifier(max_iter=60,random_state=seed)))
    put("XGBoost",pipe(XGBClassifier(n_estimators=60,max_depth=3,n_jobs=1,random_state=seed)))
    put("LightGBM",pipe(LGBMClassifier(n_estimators=60,num_leaves=10,verbosity=-1,n_jobs=1,random_state=seed)))
    put("CatBoost",pipe(CatBoostClassifier(iterations=60,depth=4,verbose=False,allow_writing_files=False,
                                           thread_count=1,random_seed=seed)))
    put("Small MLP",pipe(MLPClassifier(hidden_layer_sizes=(12,),solver="lbfgs",max_iter=600,random_state=seed)),
        {"model__alpha":[.1,1.]})
    for name,scale in [("robust",RobustScaler()),("minmax",MinMaxScaler()),("power",PowerTransformer()),
                       ("log",Pipeline([("log",FunctionTransformer(np.log1p)),("std",StandardScaler())]))]:
        put("LR "+name,pipe(lr(),scale=scale))
    put("LR proxies",pipe(lr(),derive=FunctionTransformer(proxies)))
    put("LR correlation",pipe(lr(),select=CorrelationFilter()))
    put("LR PCA",pipe(lr(),select=PCA(n_components=.95,svd_solver="full")))
    for k in (3,5,8,10,15):
        put(f"LR MI {k}",pipe(lr(),select=SelectKBest(partial(mutual_info_classif,random_state=seed),k=k)))
    put("LR RFE",pipe(lr(),select=RFE(lr(),n_features_to_select=8,step=4)))
    put("LR sparse",pipe(lr(),select=SelectFromModel(lr(penalty="l1",solver="liblinear",C=.3))))
    if research:
        put("LR RFECV",pipe(lr(),select=RFECV(lr(),cv=3,step=5,scoring="average_precision")))
        put("LR sequential",pipe(lr(),select=SequentialFeatureSelector(lr(),cv=2,n_features_to_select=5,scoring="average_precision")))
    for name,weight in [("balanced","balanced"),("cost",{0:1,1:3})]:
        put("LR "+name,pipe(lr(class_weight=weight)))
    for name,sampler in [("oversample",RandomOverSampler(random_state=seed)),("SMOTE",SMOTE(random_state=seed))]:
        put("LR "+name,SamplingPipeline([("impute",SimpleImputer()),("scale",StandardScaler()),
                                         ("sample",sampler),("model",lr())]))
    for method in ("sigmoid","isotonic"):
        put("LR "+method,CalibratedClassifierCV(pipe(lr()),method=method,cv=3))
    base=[("lr",pipe(lr())),("svm",pipe(svc("rbf"))),("forest",pipe(forest(RandomForestClassifier)))]
    put("Soft vote",VotingClassifier(base,voting="soft"))
    put("Stacking",StackingClassifier(base,final_estimator=lr(),cv=3,stack_method="predict_proba"))
    return models
