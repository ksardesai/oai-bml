"""Exercise every viewer setting on synthetic aggregates and optional local reports."""

import html as markup
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd

try:
    from oai import combined_compare as cc
    from oai import combined_view as view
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
    raise unittest.SkipTest("Use the model training environment.") from None


def fixture(r):
    rows = []
    for g in ("All", "Within site and KL", "KL 0-1"):
        for t in cc.TARGETS:
            for s in (*cc.SCHEMES, cc.MEAN, cc.SHIFT):
                offset = {
                    "site": -0.02,
                    cc.MEAN: 0,
                    cc.SHIFT: -0.02,
                    **dict(zip(cc.SCHEMES[:3], [-0.01, 0, 0.01])),
                }[s]
                vals = {
                    m: offset
                    + (
                        0
                        if s == cc.SHIFT
                        else 0.65 + (i % 4) * 0.03 + (t == "size") * 0.05
                    )
                    for i, m in enumerate(cc.MODELS[r])
                }
                for a, b in cc.CONTRASTS[r]:
                    vals[a + " minus " + b] = vals[a] - vals[b]
                for m, v in vals.items():
                    missing = t == "dominant" and g == "KL 0-1"
                    rows.append(
                        {
                            "group": g,
                            "target": t,
                            "scheme": s,
                            "metric": m,
                            "auroc": None if missing else v,
                            "low": None if missing else v - 0.045,
                            "high": None if missing else v + 0.055,
                            "positive": 0 if missing else 36,
                            "knees": 120,
                            "people": 100,
                            "positive_people": 0 if missing else 30,
                            "pairs": 0 if missing else 100,
                            "valid_draws": 0 if missing else 2000,
                        }
                    )
    return pd.DataFrame(rows)


EXERCISE = """
let tested=0;
for(const r of Object.keys(study.areas))for(const g of Object.keys(study.values[r]))
for(const s of study.splits)for(const mode of ["image","clinical"]){
 el("area").value=r;el("scheme").value=s;el("group").value=g;el("mode").value=mode;
 el("mode").onchange();
 if(/NaN|undefined|Infinity|null/.test(el("results").innerHTML+el("splits").innerHTML))throw Error("bad value");
 const combined=mode==="image"?"fusion":"clinical_fusion";
 const cards=el("results").innerHTML.split('<section class="panel">').slice(1);
 const models=Object.keys(study.arms[r]).filter(k=>k!=="fusion");
 const refs=mode==="image"?models:["clinical",...models.map(k=>"clinical_"+k)];
 if(cards.length!==2||el("splits").innerHTML.split("<tr").length!==6)throw Error("rows");
 for(let i=0;i<2;i++){
   const scores=study.values[r][g][targets[i]].scores[s];
   if(!cards[i].includes('class="big">'+fmt(scores[combined][0])+'</div>'))throw Error("score");
   const rows=cards[i].split('<th scope="row">').slice(1);
   if(rows.length!==refs.length)throw Error("references");
   refs.forEach((key,j)=>{
    if(!rows[j].includes(">"+fmt(scores[key][0])+"<small>")||
       !rows[j].includes(">"+fmt(scores[combined+" minus "+key][0],true)+"<small>"))throw Error("change");
   });
 }
 tested++;
}
"""


def controls(html):
    pre = """
const dom={};
function Option(label,value){this.value=value}
const document={getElementById(id){
 if(!dom[id])dom[id]={value:id==="mode"?"image":"",add(opt){if(!this.value)this.value=opt.value}};
 return dom[id];
}};
"""
    js = html.split("<script>")[1].split("</script>")[0]
    run = subprocess.run(
        ["node"],
        check=False,
        input=pre + js + EXERCISE + "console.log(tested)",
        text=True,
        capture_output=True,
        timeout=25,
    )
    if run.returncode:
        raise ValueError("Interactive controls failed.")
    return int(run.stdout)


def browser(html, folder):
    """Use an ephemeral local profile, with network lookups and extensions disabled."""
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    end = """
parent.document.documentElement.setAttribute("data-checks",tested+"-"+window.innerWidth+"-"+(document.documentElement.scrollWidth<=window.innerWidth));
"""
    page = markup.escape(
        html.replace("</body>", "<script>" + EXERCISE + end + "</script></body>")
    )
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        file = Path(temp) / "check.html"
        total = controls(html)
        for width in (1180, 425):
            # A nested viewport avoids Chrome's minimum desktop window width.
            file.write_text(
                f'<iframe width="{width}" height="950" srcdoc="{page}"></iframe>'
            )
            flags = [
                "--headless",
                "--disable-background-networking",
                "--host-resolver-rules=MAP * ~NOTFOUND",
                "--disable-extensions",
                "--disable-sync",
                "--disable-component-update",
                "--disable-default-apps",
                "--no-default-browser-check",
                "--no-first-run",
                "--disable-gpu",
                "--disable-metrics",
                f"--user-data-dir={temp}/profile{width}",
                f"--window-size={width},950",
                "--dump-dom",
            ]
            process = subprocess.run(
                [chrome, *flags, file.as_uri()],
                check=False,
                capture_output=True,
                timeout=70,
            )
            if (
                process.returncode
                or f'data-checks="{total}-{width}-true"'.encode() not in process.stdout
            ):
                raise ValueError(f"Browser check failed at width {width}.")
            print(f"Verified {total} settings at {width} pixels.")


def smoke(root):
    folder = root / view.OUT
    page = (folder / "results.html").read_text()
    tables = {r: view.load(root, r) for r in view.AREAS}
    if page != view.render(tables) or (
        folder / "comparison.md"
    ).read_text() != view.summary(tables):
        raise ValueError("Published reports differ from aggregate inputs.")
    links = re.findall(r'href="([^"]+)"', page)
    links.extend(re.findall(r"\]\(([^)]+)\)", (folder / "comparison.md").read_text()))
    for link in links:
        if not (folder / link).is_file():
            raise ValueError("Missing linked report.")
    browser(page, root / "private/dev10")


class CombinedView(unittest.TestCase):
    def test_interactive(self):
        tables = {r: fixture(r) for r in cc.REGIONS}
        html = view.render(tables)
        self.assertNotIn("__RESULTS__", html)
        self.assertNotIn("https://", html)
        self.assertIn("All four crops", view.summary(tables))
        self.assertIn("Both lateral crops", view.summary(tables))
        if shutil.which("node"):
            self.assertEqual(controls(html), 60)

    def test_aggregate_integrity(self):
        d = fixture("lateral")
        for col, value in {
            "positive": 50,
            "auroc": 0.83,
            "high": 0.01,
            "valid_draws": 150,
        }.items():
            altered = d.copy()
            altered.loc[0, col] = value
            with self.assertRaises(ValueError):
                view.extract(altered, "lateral")
        for altered in [d.iloc[1:], d.assign(id=1), pd.concat([d, d.iloc[:1]])]:
            with self.assertRaises(ValueError):
                view.extract(altered, "lateral")

    def test_changes_detected(self):
        r = "whole"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / view.OUT / r
            folder.mkdir(parents=True)
            files = {f"{s}_models.json": b"{}" for s in cc.SCHEMES}
            files.update(
                {
                    "contrasts.csv": fixture(r).to_csv(index=False).encode(),
                    "metrics.csv": b"checks",
                }
            )
            for name, blob in files.items():
                (folder / name).write_bytes(blob)
            doc = {
                "region": r,
                "seed": view.SEED,
                "bootstrap": view.DRAWS,
                "schemes": cc.SCHEMES,
                "models": cc.MODELS[r],
                "labels": cc.LABELS[r],
                "inputs": {
                    s: view.digest(files[f"{s}_models.json"]) for s in cc.SCHEMES
                },
                "outputs": {
                    f"{view.OUT}{r}/{name}": view.digest(b) for name, b in files.items()
                },
            }
            (folder / "comparison.json").write_text(json.dumps(doc))
            view.extract(view.load(root, r), r)
            for name, blob in files.items():
                (folder / name).write_bytes(b"modified")
                with self.assertRaises(ValueError):
                    view.load(root, r)
                (folder / name).write_bytes(blob)
