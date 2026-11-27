"""Unit and integration checks: data lineage, threshold edges and released artifacts."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier
from candidates import registry
from cohort import FEATURES, ROOT, CSV, cohort, validate
from evaluation import metrics, curve, operating_point, conformal_q, sets
from features import proxies
from run_study import fitted

class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X,cls.y,cls.ids,cls.dev,cls.cal,cls.test=cohort(133)
        cls.reg=registry(133);cls.artifacts=ROOT/"runs"/"diagnostic-v1"
    def test_schema_and_encoding(self):
        self.assertEqual(list(self.X),FEATURES);self.assertEqual(self.X.shape,(569,30))
        self.assertEqual(self.y.value_counts().to_dict(),{0:357,1:212})
        raw=pd.read_csv(CSV)
        np.testing.assert_equal(self.y.values,(raw.diagnosis=="M").astype(int).values)
    def test_partitions(self):
        a,b,c=map(set,[self.dev,self.cal,self.test])
        self.assertFalse(a&b or b&c or c&a);self.assertEqual(len(a|b|c),569)
        self.assertTrue(self.ids.is_unique);np.testing.assert_array_equal(self.dev,cohort(133)[3])
    def test_bad_inputs(self):
        x=self.X.iloc[:2].copy()
        for bad in [x.drop(columns=FEATURES[:1]), x.assign(id="example"), x*float("inf"), -x, x.astype(str)+"abc"]:
            with self.assertRaises(ValueError): validate(bad)
        x.iloc[0,0]=np.nan
        with self.assertRaises(ValueError): validate(x)
        validate(x,allow_missing=True)
    def test_zero_division(self):
        out=proxies(np.zeros((2,30)));self.assertTrue(out["p_r"].isna().all())
        self.assertFalse(np.isinf(out).any().any());self.assertTrue(out.shape[1]>30)
    def test_threshold_ties(self):
        y=[0,0,1,1];p=[.1,.5,.5,.8];m=metrics(y,p,.5)
        self.assertEqual((m["tn"],m["fp"],m["fn"],m["tp"]),(1,1,0,2))
        self.assertEqual(operating_point(curve(y,p),1.),.5)
    def test_conformal_edges(self):
        self.assertEqual(conformal_q([0,1],[.1,.9],.01),1.)
        np.testing.assert_array_equal(sets([.125,.5,.875],.125),[[1,0],[0,0],[0,1]])
        np.testing.assert_array_equal(sets([.5],.5),[[1,1]])
    def test_tuning_is_fold_local(self):
        i=self.dev[:100]; j=self.dev[100:105]
        m,_=fitted(self.reg["LR tuned"],self.X.loc[i],self.y.loc[i],2,133)
        np.testing.assert_allclose(m.named_steps["scale"].mean_, self.X.loc[i].mean())
        unchanged=m.named_steps["scale"].mean_.copy()
        self.assertTrue(np.isfinite(m.predict_proba(self.X.loc[j]*np.nan)).all())
        np.testing.assert_array_equal(m.named_steps["scale"].mean_,unchanged)
        self.assertIn("select",self.reg["LR MI 5"][0].named_steps)
        self.assertIsInstance(self.reg["LR sigmoid"][0],CalibratedClassifierCV)
        self.assertIsInstance(self.reg["Stacking"][0],StackingClassifier)
        self.assertNotEqual(self.reg["Stacking"][0].cv,"prefit")
    def test_roundtrip_and_determinism(self):
        i=self.dev; entry=self.reg["L2 reference"]
        m,_=fitted(entry,self.X.loc[i],self.y.loc[i],2,133);x=self.X.iloc[:3]
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"model";joblib.dump(m,p)
            np.testing.assert_allclose(m.predict_proba(x),joblib.load(p).predict_proba(x))
        again,_=fitted(entry,self.X.loc[i],self.y.loc[i],2,133)
        np.testing.assert_allclose(m.predict_proba(x),again.predict_proba(x))
    def test_released_provenance(self):
        manifest=json.loads((self.artifacts/"manifest.json").read_text())
        self.assertEqual(manifest["data_sha256"],hashlib.sha256(CSV.read_bytes()).hexdigest())
        o=pd.read_csv(self.artifacts/"oof.csv")
        self.assertEqual(set(o.row),set(self.dev));self.assertFalse(o.duplicated(["model","row"]).any())
        f=json.loads((self.artifacts/"final.json").read_text());s=o[o.model==f["winner"]]
        self.assertAlmostEqual(operating_point(curve(s.y,s.p),.95),f["threshold"])
        b=joblib.load(self.artifacts/"system.joblib");m=b["models"][b["winner"]]
        self.assertAlmostEqual(conformal_q(self.y.loc[self.cal],m.predict_proba(self.X.loc[self.cal])[:,1],.1),b["q"])
    def test_browser_export(self):
        d=json.loads((self.artifacts/"diagnostics"/"dashboard.json").read_text())
        self.assertEqual(set(d["rows"]),set(self.dev));self.assertNotIn("id",d)
        for name,s in d["models"].items():
            z=(self.X.loc[self.dev].values-np.array(s["mean"]))/np.array(s["scale"])
            portable=1/(1+np.exp(-(z@np.array(s["coef"])+s["intercept"])))
            m=clone(self.reg[name][0]).fit(self.X.loc[self.dev],self.y.loc[self.dev])
            np.testing.assert_allclose(portable,m.predict_proba(self.X.loc[self.dev])[:,1],atol=1e-10)

if __name__=="__main__": unittest.main()
