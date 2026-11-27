"""Assemble static assets; expose development examples, never row-level holdout data."""
import argparse
from pathlib import Path
from shutil import copy2
from cohort import ROOT

FIGURES={"eda":["projection","redundancy"],"diagnostics":["validation","operating-points","agreement",
         "shap-beeswarm","waterfall-fn","stress-importance","ablation","error-locations","error-profiles","holdout-matrix","fold-distributions"]}

def build(run: Path,destination: Path):
    destination.mkdir(parents=True,exist_ok=True)
    for name in ("index.html","app.js","style.css"):
        copy2(ROOT/"dashboard"/name,destination/name)
    copy2(run/"diagnostics"/"dashboard.json",destination/"dashboard.json")
    # A second entry point works from a local file without any network server.
    encoded=(destination/"dashboard.json").read_text(encoding="utf8").replace("<","\\u003c")
    page=(destination/"index.html").read_text(encoding="utf8")
    (destination/"offline.html").write_text(page.replace("</head>",'<script type="application/json" id="study-data">'+encoded+"</script></head>"),encoding="utf8")
    (destination/"figures").mkdir(exist_ok=True)
    for source,files in FIGURES.items():
        for name in files: copy2(run/source/(name+".png"),destination/"figures"/(name+".png"))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("run");ap.add_argument("--destination",type=Path,default=ROOT/"site")
    args=ap.parse_args();build(ROOT/"runs"/args.run,args.destination)
