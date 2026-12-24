"""Exercise the local regional comparison display using synthetic aggregate estimates."""

import shutil
import subprocess
import unittest

import pandas as pd

try:
    from oai import regional_view as view
    from oai.regional_compare import CONTRASTS, MODELS
except ModuleNotFoundError as exc:
    if exc.name not in {
        "sklearn",
        "scipy",
        "threadpoolctl",
        "torch",
        "torchvision",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the training environment.") from None


def controls(html):
    program = html.split("<script>")[1].split("</script>")[0]
    before = """
const dom = new Map();
const btns=['size','dominant'].map(key=>({dataset:{key},setAttribute(){}}));
function Option(label,value){this.value=value}
const document={
 getElementById(id){
  if(!dom.has(id))dom.set(id,{value:({mode:"images",scheme:"site"})[id]||"",add(x){if(!this.value)this.value=x.value}});
  return dom.get(id)
 },querySelectorAll(){return btns}};
"""
    after = """
let seen=0;
for(const b of btns){
 b.onclick();
 for(const s of ['site','patient mean'])for(const g of study.groups)for(const m in menus)for(const r in study.areas){
  el("scheme").value=s;el("group").value=g;el("mode").value=m;el("area").value=r;
  el("mode").onchange();
  if((el("results").innerHTML.match(/<tr>/g)||[]).length!==Object.keys(study.areas).length)throw Error("table");
  if((el("trials").innerHTML.match(/<div>/g)||[]).length!==4)throw Error("splits");
  if((el("sites").innerHTML.match(/class="interval"/g)||[]).length!==5)throw Error("site count");
  for(const id of ['results','trials','sites','head']){
    if(!el(id).innerHTML||/undefined|Infinity|NaN|null/.test(el(id).innerHTML))throw Error("contents");
  }
  const a=study.areas[r].targets[b.dataset.key][g].pred.site[menus[m][1]][0];
  if(!el("trials").innerHTML.includes("<b>"+format(a)+"</b>"))throw Error("comparison");
  seen++;
 }
}
console.log(seen);
"""
    out = subprocess.run(
        ["node"],
        input=before + program + after,
        capture_output=True,
        text=True,
        timeout=35,
        check=False,
    )
    if out.returncode:
        raise ValueError("Regional viewer test failed.")
    return int(out.stdout)


def cases():
    rows = []
    for target in view.NAMES:
        for group in [
            "All",
            "Within KL",
            "Within site",
            "Within site and KL",
            "KL 0-1",
            "KL 2",
            *("Site " + site for site in "ABCDE"),
        ]:
            for scheme in (*view.SETS, view.SHIFT):
                values = {
                    m: (0.0 if scheme == view.SHIFT else 0.5 + 0.03 * i)
                    for i, m in enumerate(MODELS)
                }
                values.update(
                    {a + " minus " + b: values[a] - values[b] for a, b in CONTRASTS}
                )
                for m, p in values.items():
                    rows.append(
                        {
                            "target": target,
                            "group": group,
                            "scheme": scheme,
                            "metric": m,
                            "auroc": p,
                            "low": p - 0.01,
                            "high": p + 0.01,
                            "knees": 100,
                            "positive": 20,
                            "people": 91,
                            "positive_people": 18,
                            "pairs": 1120,
                            "valid_draws": 2000,
                        }
                    )
    return pd.DataFrame(rows)


class Viewer(unittest.TestCase):
    def test_consistency(self):
        d = cases()
        gallery = {region: d for region in view.AREAS}
        self.assertIn("Regional prediction", view.summary(gallery))
        html = view.build(gallery).decode()
        self.assertNotIn("__REGIONAL__", html)
        self.assertNotIn("https://", html)
        if shutil.which("node"):
            self.assertEqual(controls(html), 528)
        d.loc[0, "auroc"] = 0.123
        with self.assertRaises(ValueError):
            view.prepare(d)

    def test_missing_group(self):
        d = cases()
        with self.assertRaises(ValueError):
            view.prepare(d.iloc[1:])
        ix = d.group.eq("KL 2")
        d.loc[ix, ["auroc", "low", "high"]] = float("nan")
        d.loc[ix, ["positive", "positive_people", "pairs", "valid_draws"]] = 0
        html = view.build({"mt": d}).decode()
        self.assertNotIn("NaN,", html)
        if shutil.which("node"):
            self.assertEqual(controls(html), 132)
