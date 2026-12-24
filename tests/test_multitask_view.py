"""Only finite aggregate scores may enter the standalone image study viewer."""

import itertools
import json
import shutil
import subprocess
import unittest
from pathlib import Path

import pandas as pd

try:
    from oai import multitask_view as view
except ModuleNotFoundError as exc:
    if exc.name not in {
        "torch",
        "torchvision",
        "sklearn",
        "scipy",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the training environment") from None


def fixture():
    rows = []
    keys = [
        "joint",
        "dual",
        "T",
        "more",
        "early",
        "dual minus T",
        "joint minus T",
        "joint minus dual",
        "more minus T",
        "more minus joint",
        "early minus more",
        "early minus T",
    ]
    for t, g, m, s in itertools.product(
        ["size", "dominant"], view.GROUPS, keys, ["mean", *map(str, view.SEEDS)]
    ):
        point = 0.005 if "minus" in m else 0.612
        rows.append(
            {
                "target": t,
                "group": g,
                "metric": m,
                "seed": s,
                "auroc": point,
                "low": point - 0.024,
                "high": point + 0.026,
                "knees": 121,
                "people": 94,
                "positive": 39,
                "id": "sensitive",
            }
        )
    return pd.DataFrame(rows)


def check_controls(html):
    script = html.split("<script>")[1].split("</script>")[0]
    setup = """
const elements=new Map();
const btns=['size','dominant'].map(target=>({dataset:{target},setAttribute(){}}));
const document={
 getElementById(k){if(!elements.has(k))elements.set(k,{add(opt){if(!this.value)this.value=opt.value},value:""});return elements.get(k)},
 querySelectorAll(){return btns}};
function Option(label,value){this.value=value}
"""
    checks = """
let count=0;
for(const b of btns){
 b.onclick();
 for (const g of Object.keys(data.size)){
  el("group").value=g;el("group").onchange();
  const n=["KL 0-1","KL 0","KL 1","Within KL 0-1"].includes(g)?4:3;
  if((el("chart").innerHTML.match(/class="point"/g)||[]).length!==n ||
    /NaN|undefined|Infinity/.test(el("chart").innerHTML + el("change").innerHTML) ||
    (el("splits").innerHTML.match(/<tr>/g)||[]).length!==n+1)throw Error();
  count++;
 }
}
console.log(count);
"""
    r = subprocess.run(
        ["node"],
        check=False,
        input=setup + script + checks,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode:
        raise ValueError("Control check failed.")
    return int(r.stdout)


class AggregateView(unittest.TestCase):
    def test_extraction(self):
        df = fixture()
        data = view.extract(df, df)
        self.assertNotIn("sensitive", data)
        self.assertEqual(len(json.loads(data)["size"]), len(view.GROUPS))
        bad = df.copy()
        bad.loc[0, "auroc"] = float("nan")
        with self.assertRaises(ValueError):
            view.extract(bad, bad)

    @unittest.skipUnless(
        shutil.which("node"), "Optional local JavaScript runtime unavailable."
    )
    def test_controls(self):
        df = fixture()
        html = Path(view.__file__).with_suffix(".html").read_text()
        html = html.replace("__SCORES__", view.extract(df, df))
        self.assertEqual(check_controls(html), 2 * len(view.GROUPS))
