"""Check display selection and paired effects without participant data."""

import shutil
import subprocess
import unittest

import pandas as pd

try:
    from oai import fusion_compare as c
    from oai import fusion_view as view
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
    pre = """
const dom=new Map();
function Option(label,value){this.value=value}
const document={getElementById(id){
 if(!dom.has(id))dom.set(id,{value:"",add(opt){if(!this.value)this.value=opt.value}});
 return dom.get(id);
}};
"""
    post = """
let ntests=0;
for(const r of Object.keys(study.areas))for(const s of study.splits)for(const group of Object.keys(study.values[r])){
 el('group').value=group;el('area').value=r;el('scheme').value=s;
 el('area').onchange();
 const html=el('results').innerHTML;
 if((html.match(/<section/g)||[]).length!==2)throw Error('cards');
 if((el('splits').innerHTML.match(/<tr>/g)||[]).length!==5)throw Error('splits');
 if((el('clinical').innerHTML.match(/<tr>/g)||[]).length!==(r==='joint'?3:5))throw Error('clinical');
 for(const k of ['clinical','splits','results','head']){
 if(/NaN|undefined|null|Infinity/.test(el(k).innerHTML))throw Error('invalid number')
 }
 for(const t of ['size','dominant']){
 const joined=study.values[r][group][t].scores[s].fusion[0];
 if(!html.includes('class="big">'+fmt(joined)+"</div>"))throw Error('score mismatch')
 }
 ntests++;
}
console.log(ntests)
"""
    js = html.split("<script>")[1].split("</script>")[0]
    result = subprocess.run(
        ["node"],
        input=pre + js + post,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if result.returncode:
        raise ValueError("Invalid interactive controls.")
    return int(result.stdout)


def cases(region):
    rows = []
    for g in ["All", "Within site", "Within site and KL", "KL 0-1"]:
        for t in c.TARGETS:
            for s in (*view.SETS, c.SHIFT):
                vals = {
                    m: (0 if s == c.SHIFT else 0.59 + i * 0.02)
                    for i, m in enumerate(c.MODELS[region])
                }
                for a, b in c.CONTRASTS[region]:
                    vals[a + " minus " + b] = vals[a] - vals[b]
                for m, v in vals.items():
                    rows.append(
                        {
                            "target": t,
                            "group": g,
                            "metric": m,
                            "scheme": s,
                            "auroc": v,
                            "low": v - 0.02,
                            "high": v + 0.02,
                            "valid_draws": 2000,
                            "knees": 104,
                            "people": 99,
                            "positive": 24,
                            "positive_people": 20,
                            "pairs": 120,
                        }
                    )
    return pd.DataFrame(rows)


class View(unittest.TestCase):
    def test_synthetic(self):
        tables = {r: cases(r) for r in c.REGIONS}
        html = view.render(tables)
        self.assertNotIn("__RESULTS__", html)
        self.assertNotIn("https://", html)
        self.assertIn("Either medial bone", view.summary(tables))
        if shutil.which("node"):
            self.assertEqual(controls(html), 60)
        tables["mf"].loc[0, "positive"] = 22
        with self.assertRaises(ValueError):
            view.render(tables)

    def test_missing_outcomes_and_mismatch(self):
        d = cases("joint")
        group = d.group == "KL 0-1"
        d.loc[group, ["positive", "positive_people", "pairs", "valid_draws"]] = 0
        d.loc[group, ["auroc", "low", "high"]] = float("nan")
        page = view.render({"joint": d})
        if shutil.which("node"):
            self.assertEqual(controls(page), 20)
        d.loc[0, "auroc"] = 0.47
        with self.assertRaises(ValueError):
            view.extract(d, "joint")
