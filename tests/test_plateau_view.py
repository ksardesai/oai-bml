"""Synthetic checks for grade-only ties and the region-by-depth display."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

import pandas as pd

try:
    from oai import plateau_view as view
    from oai.plateau_support import compare_grades
except ModuleNotFoundError as exc:
    if exc.name not in {
        "scipy",
        "sklearn",
        "torch",
        "torchvision",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the training environment") from None


def verify_html(text):
    js = text.split("<script>")[1].split("</script>")[0]
    setup = """
const elements=new Map();
const btns=['size','dominant'].map(target=>({dataset:{target},setAttribute(){}}));
const document={
 getElementById(k){if(!elements.has(k))elements.set(k,{add(opt){if(!this.value)this.value=opt.value},value:""});return elements.get(k)},
 querySelectorAll(){return btns}};
function Option(label,value){this.value=value;}
"""
    checks = """
let count=0;
for(const b of btns){
 b.onclick();
 for(const g of Object.keys(study.size)){
  el('group').value=g;el('group').onchange();
  if((el('effects').innerHTML.match(/<div>/g)||[]).length!==5)throw Error();
  for(const k of ['medial_deep','whole_deep','medial_shallow','whole_shallow','clinical','effects']){
   if(!el(k).innerHTML || /NaN|undefined|Infinity/.test(el(k).innerHTML))throw Error()
  }
  count++;
 }
}
console.log(count)
"""
    result = subprocess.run(
        ["node"],
        input=setup + js + checks,
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )
    if result.returncode:
        raise ValueError("Inconsistent display")
    return int(result.stdout)


class View(unittest.TestCase):
    def test_grade_only(self):
        scores = compare_grades([0, 1, 2, 1], [0, 1, 1, 0])
        self.assertEqual(scores["pairs"], 4)
        self.assertEqual(scores["higher"], 3)
        self.assertEqual(scores["tied"], 1)
        self.assertEqual(scores["auroc"], 0.875)
        self.assertEqual(compare_grades([2, 2], [1, 0])["auroc"], 0.5)
        with self.assertRaises(ValueError):
            compare_grades([0, 4.2], [1, 0])

    def test_view(self):
        rows = []
        for t in ("size", "dominant"):
            for g in view.GROUPS:
                for k in (
                    *view.MODELS,
                    "clinical",
                    *(
                        view.MODELS[i] + " minus " + view.MODELS[j]
                        for i, j in view.PAIRS
                    ),
                ):
                    value = 0.6 if k in (*view.MODELS, "clinical") else 0.0
                    rows.append(
                        {
                            "target": t,
                            "group": g,
                            "metric": k,
                            "id": "sensitive",
                            "positive": 5,
                            "knees": 90,
                            "pairs": 425,
                            "people": 81,
                            "valid_draws": 100,
                            "auroc": value,
                            "high": value + 0.1,
                            "low": value - 0.1,
                        }
                    )
        metrics = pd.DataFrame(rows)
        grade = metrics[metrics.metric.eq("clinical")].assign(cohort="Matched")
        data = view.extract(metrics, grade)
        self.assertNotIn("sensitive", data)
        self.assertEqual(len(json.loads(data)["size"]), len(view.GROUPS))
        if shutil.which("node"):
            html = (
                Path(view.__file__)
                .with_suffix(".html")
                .read_text()
                .replace("__STUDY__", data)
            )
            self.assertEqual(verify_html(html), 24)
        metrics.loc[0, "auroc"] = 0.9
        with self.assertRaises(ValueError):
            view.extract(metrics, grade)
