"""Synthetic phantoms for reflected search axes and private review controls."""

import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from PIL import Image

    from oai import regional_crops as rc
    from oai import regional_review as rv
except ModuleNotFoundError as exc:
    if exc.name not in {
        "PIL",
        "scipy",
        "sklearn",
        "pydicom",
        "torch",
        "torchvision",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the image development environment") from None


def phantom(dx=0):
    a = np.full((512, 512), 20, dtype=np.uint8)
    a[80:436, 114 + dx : 398 + dx] = 153
    a[248:264, 114 + dx : 398 + dx] = 64
    a[165:188, 153 + dx : 188 + dx] = 180
    a[151:184, 323 + dx : 363 + dx] = 202
    a[325:346, 163 + dx : 200 + dx] = 237
    a[325:346, 329 + dx : 359 + dx] = 255
    return a


def synthetic(n=100):
    frames = {}
    for j, region in enumerate(rc.NAMES):
        rows = []
        for i in range(n):
            alert = (i + j) % 4 == 0
            side = "R" if i % 2 else "L"
            rows.append(
                {
                    "id": f"sensitive-{i}",
                    "image_uid": f"internal-{i}",
                    "side": side,
                    "region": region,
                    "source_sha256": rc.digest(f"image{i}".encode()),
                    "source_path": f"private/dev02/crops/C{i:04d}_{side}.png",
                    "path": f"private/dev08/{region}/crops/{region.upper()}{i:04d}.png",
                    "sha256": rc.digest(f"{region}-{i}".encode()),
                    "x0": 83,
                    "x1": 269,
                    "y0": 220,
                    "line": 252,
                    "mid": 259,
                    "span": 186,
                    "lateral": 99,
                    "medial": 404,
                    "width": 305,
                    "alerts": "poor_line" if alert else "",
                    "flag": alert,
                    "kl": i % 4,
                }
            )
        frames[region] = pd.DataFrame(rows)
    return frames


class Regional(unittest.TestCase):
    def test_side_bone_rotation(self):
        for dx in (-18, 0, 18):
            a = phantom(dx)
            for region, expected in (("lt", 237), ("mf", 202), ("lf", 180)):
                loc = rc.box(a, region)
                x0, y0, x1, y1 = [loc[k] for k in ("x0", "y0", "x1", "y1")]
                self.assertEqual(x1 - x0, y1 - y0)
                self.assertEqual(int(a[y0:y1, x0:x1].max()), expected)
                self.assertLess(abs(loc["line"] - 256), 4)
                self.assertLess(abs(loc["mid"] - 256 - dx), 7)
                self.assertFalse(loc["flag"])
                # Compare original pixel orientation against the direct source slice.
                with Image.open(io.BytesIO(rc.mt.resized(a, loc))) as patch:
                    direct = Image.fromarray(a[y0:y1, x0:x1]).resize(
                        (224, 224), Image.Resampling.LANCZOS
                    )
                    self.assertEqual(patch.mode, "L")
                    np.testing.assert_array_equal(np.asarray(patch), np.asarray(direct))
        with self.assertRaises(ValueError):
            rc.box(a, "future")

    def test_warning_retained(self):
        a = phantom()
        a[246:266, 114:398] = 153
        for region in rc.NAMES:
            loc = rc.box(a, region)
            self.assertTrue(loc["flag"])
            self.assertIn("poor_line", loc["alerts"])
            self.assertTrue(rc.mt.resized(a, loc))

    def test_replay_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = synthetic(3)["lt"][rc.mt.FIELDS + rc.mt.SOURCE].copy()
            for i, row in enumerate(src.itertuples(index=False)):
                im = root / row.source_path
                im.parent.mkdir(parents=True, exist_ok=True)
                (root / "private").chmod(0o700)
                Image.fromarray(phantom(i * 7)).save(im)
                im.chmod(0o600)
                src.at[i, "source_sha256"] = rc.digest(im.read_bytes())
            for region in rc.NAMES:
                df = rc.prepare(root, src, region)
                self.assertTrue(rc.prepare(root, src, region).equals(df))
                with self.assertRaises(ValueError):
                    rc.verify_frame(df.assign(x0=df.x0 + 1), src, region)
                with self.assertRaises(ValueError):
                    rc.verify_frame(df, src.iloc[::-1], region)
                (root / df.path.iat[0]).write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    rc.load(root, src, region)
            with self.assertRaises(ValueError):
                rc.prefix("../../")

    def test_blind_review(self):
        frames = synthetic()
        cards, csv = rv.queue(frames)
        self.assertEqual(len({r["code"] for r in cards}), len(cards))
        self.assertEqual(sum(bool(r["flags"]) for r in cards), 75)
        shared = [
            [r["film"] for r in cards if r["group"] == k + "_sample"] for k in rc.NAMES
        ]
        self.assertEqual(len(shared[0]), 60)
        self.assertEqual(shared[0], shared[1])
        self.assertEqual(shared[1], shared[2])
        self.assertEqual(
            rv.queue({k: v.assign(kl=2).iloc[::-1] for k, v in frames.items()}),
            (cards, csv),
        )
        html = rv.page(cards, "test").decode()
        self.assertNotIn("sensitive-", html)
        self.assertNotIn("internal-", html)
        self.assertNotIn("dev07", html)
        self.assertIn("regional_progress.json", html)
        self.assertIn("Lateral on left", html)
        bad = frames.copy()
        bad["mf"] = frames["mf"].iloc[::-1]
        with self.assertRaises(ValueError):
            rv.queue(bad)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outputs" / "dev08").mkdir(parents=True)
            (root / "outputs" / "dev08").chmod(0o700)
            rv.viewer(root, frames)
            p = root / rv.PREFIX / rv.FILE
            state = json.loads(p.read_text())
            state["decisions"][cards[0]["code"]] = "recheck"
            p.write_text(json.dumps(state))
            p.chmod(0o600)
            rv.viewer(root, frames)
            self.assertEqual(state, json.loads(p.read_text()))
            state["decisions"]["unrecognized"] = "approved"
            p.write_text(json.dumps(state))
            with self.assertRaises(ValueError):
                rv.viewer(root, frames)

    @unittest.skipUnless(shutil.which("node"), "JavaScript runtime required")
    def test_viewer(self):
        cards, _ = rv.queue(synthetic())
        script = (
            rv.page(cards, "test").decode().split("<script>")[1].split("</script>")[0]
        )
        stub = """
const assert=require('node:assert/strict');
const window={},nodes={},ResizeObserver=class{observe(){}};
const document={createElement:element,getElementById:id=>nodes[id]??=element()};
function element(){return {style:{},value:"",append(){},replaceChildren(){},focus(){},
 showModal(){this.open=true},close(){this.open=false;this.onclose?.()},async decode(){},
 naturalWidth:512,naturalHeight:512,clientWidth:512,clientHeight:512,
 click(){if(!this.disabled)this.onclick?.({detail:0})}}}
document.getElementById("group").value="lt_sample";
document.getElementById("filter").value="all";
"""
        checks = """
async function press(key){view.onkeydown({key,preventDefault(){}});await new Promise(setImmediate)}
(async()=>{
 for(const key of Object.keys(groups)){
  el("group").value=key;grid();assert.ok(sequence.length>2);
  await show(sequence[0]);assert.equal(el("outline").style.left,100*83/512+"%");
  assert.ok(el("orientation").textContent.includes(current.name));
  await press("a"); assert.equal(current.code,sequence[1].code);assert.equal(decisions[sequence[0].code],"approved");
  await press("f"); assert.equal(decisions[sequence[1].code],"recheck");
  await press("u"); assert.equal(current.code,sequence[1].code);assert.equal(decisions[sequence[1].code],undefined);
  view.close();
 }
 el("summary").click();assert.equal(Object.keys(check(JSON.parse(el("checkpoint").value))).length,6);
})().catch(e=>{console.error(e);process.exitCode=1});
"""
        subprocess.run(
            [shutil.which("node"), "-"],
            input=stub + script + checks,
            text=True,
            check=True,
        )
