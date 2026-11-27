"""Optional headless Edge integration test against the built local static site."""
import argparse
import csv
import json
from io import StringIO
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from cohort import ROOT

def verify(url,output):
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page(viewport={"width":1400,"height":1000})
        failures=[];page.on("pageerror",lambda e:failures.append(str(e)))
        page.goto(url);expect(page.locator("#content")).to_be_visible()
        expect(page.locator("#leader tr")).to_have_count(44)
        page.locator("#threshold").fill("0");expect(page.locator("#sim")).to_contain_text("100.0%")
        page.locator("#reference").select_option("LR sigmoid");page.locator("#curveType").select_option("Precision–recall")
        expect(page.locator("#plotLegend")).to_contain_text("LR sigmoid")
        page.locator("#retain").fill("50");expect(page.locator("#retained")).to_contain_text("182 / 364")
        page.locator("#filter").select_option("False negatives");expect(page.locator("#sample option")).to_have_count(5)
        page.locator("#fields").locator("input").first.evaluate("(el)=>{el.value=-1;el.dispatchEvent(new Event('input'))}")
        expect(page.locator("#warning")).to_contain_text("nonnegative")
        page.locator("#filter").select_option("Benign");page.locator("#live").select_option("LR cost")
        expect(page.locator("#livecards")).to_contain_text("Dataset score")
        page.locator("#batch").set_input_files({"name":"bad.csv","mimeType":"text/csv","buffer":b"id,value\n1,2"})
        expect(page.locator("#batchstatus")).to_contain_text("headers")
        data=json.loads((ROOT/"site"/"dashboard.json").read_text())
        source=StringIO();writer=csv.writer(source);writer.writerow(data["features"]);writer.writerow(data["measurements"][0])
        page.locator("#batch").set_input_files({"name":"public-example.csv","mimeType":"text/csv","buffer":source.getvalue().encode()})
        link=page.locator("#batchstatus a");expect(link).to_contain_text("1 results")
        result=link.evaluate("async el => (await fetch(el.href)).text()")
        from math import exp
        model=data["models"]["LR cost"]
        expected=1/(1+exp(-model["intercept"]-sum((v-m)/s*c for v,m,s,c in
                       zip(data["measurements"][0],model["mean"],model["scale"],model["coef"]))))
        actual=float(next(csv.DictReader(StringIO(result)))["score"])
        assert abs(expected-actual)<1e-12
        page.locator("#figure").select_option("Controlled comparisons")
        page.wait_for_function("document.querySelector('#plate').naturalWidth > 0")
        page.reload();expect(page.locator("#content")).to_be_visible()
        page.screenshot(path=str(output))
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"),"Mobile viewport overflows"
        assert not failures,failures
        browser.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("url");p.add_argument("--output",type=Path,default=ROOT/"dashboard-preview.png")
    a=p.parse_args();verify(a.url,a.output);print("Passed desktop, threshold, error filter, manual score, validation, figure and mobile checks.")
