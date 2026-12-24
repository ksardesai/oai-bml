"""Artificial source images and synthetic technical metadata only."""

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

    from oai import medial_crop as mc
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


def synthetic(shift=0):
    a = np.full((512, 512), 30, np.uint8)
    a[90:422, 122 + shift : 395 + shift] = 175
    a[244:263, 122 + shift : 395 + shift] = 79
    a[276:320, 134 + shift : 210 + shift] = 248
    return a


def rows(n):
    return pd.DataFrame(
        [
            {
                "side": "L" if i % 2 else "R",
                "path": f"private/dev07/medial/M{i:04d}.png",
                "source_path": f"private/dev02/crops/C{i:04d}_R.png",
                "sha256": mc.digest(f"dest{i}".encode()),
                "source_sha256": mc.digest(f"src{i}".encode()),
                "x0": 250,
                "y0": 210,
                "span": 170,
                "flag": i % 5 == 0,
                "alerts": "poor_edge" if i % 5 == 0 else "",
                "kl": i % 5,
                "id": "sensitive",
            }
            for i in range(1, n + 1)
        ]
    )


class Region(unittest.TestCase):
    def test_medial_and_edge_alignment(self):
        for shift in (-18, 0, 18):
            a = synthetic(shift)
            loc = mc.box(a)
            self.assertFalse(loc["flag"])
            self.assertLess(abs(loc["line"] - 253), 3)
            self.assertLess(abs(loc["mid"] - 258 - shift), 7)
            self.assertGreater(loc["x1"], 395 + shift)
            self.assertGreater(loc["x0"], 210 + shift)
            self.assertEqual(loc["span"], loc["x1"] - loc["x0"])
            self.assertEqual(loc["span"], loc["y1"] - loc["y0"])
            with Image.open(io.BytesIO(mc.resized(a, loc))) as im:
                self.assertEqual(im.mode, "L")
                self.assertEqual(im.size, (224, 224))
                self.assertLess(im.getextrema()[1], 219)

    def test_flag_failure(self):
        flat = np.zeros((512, 512), np.uint8)
        loc = mc.box(flat)
        self.assertTrue(loc["flag"])
        self.assertIn("poor_line", loc["alerts"])
        self.assertIn("poor_edge", loc["alerts"])
        with self.assertRaises(ValueError):
            mc.resized(flat, loc)
        with self.assertRaises(ValueError):
            mc.box(flat[:, 0:100])

    def test_source_orientation_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = []
            for side, sub in [("L", "private/dev02"), ("R", "private/dev06/extra")]:
                p = root / sub
                (p / "crops").mkdir(mode=0o700, parents=True)
                p.chmod(0o700)
                path = f"crops/C0034_{side}.png"
                Image.fromarray(synthetic(-6 if side == "R" else 0)).save(p / path)
                (p / path).chmod(0o600)
                frame = pd.DataFrame(
                    [
                        {
                            "side": side,
                            "id": "01",
                            "image_uid": "01",
                            "flipped": int(side == "L"),
                            "flags": "",
                            "path": path,
                            "sha256": mc.digest((p / path).read_bytes()),
                        }
                    ]
                )
                frame.to_csv(p / "crop_index.csv", index=False)
                (p / "crop_index.csv").chmod(0o600)
                frames.append(frame)
            src = mc.sources(root, *frames)
            self.assertEqual(list(src.side), ["L", "R"])
            row = next(src.itertuples())
            np.testing.assert_array_equal(mc.source_array(root, row), synthetic())
            (root / row.source_path).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                mc.source_array(root, row)
            frames[1].assign(flipped=1).to_csv(
                root / "private/dev06/extra/crop_index.csv", index=False
            )
            with self.assertRaises(ValueError):
                mc.sources(root, *frames)

    def test_blinded_queue_and_progress(self):
        df = rows(100)
        cards, csv = mc.queue(df)
        self.assertEqual(sum(c["group"] == "random" for c in cards), 60)
        self.assertEqual(sum(bool(c["flags"]) for c in cards), 20)
        self.assertEqual(len(cards), len({c["code"] for c in cards}))
        self.assertEqual(mc.queue(df.assign(kl=2).iloc[::-1]), (cards, csv))
        page = mc.page(cards, "test").decode()
        self.assertIn("Medial on viewer right", page)
        self.assertIn(mc.PROGRESS, page)
        self.assertNotIn("sensitive", page)
        self.assertNotIn("Patient right on viewer left", page)
        self.assertNotIn("Dashed circle", page)
        self.assertEqual(cards[0]["box"], [250 / 512, 210 / 512, 170 / 512, 170 / 512])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mc.viewer(root, df)
            progress = root / mc.PREFIX / mc.PROGRESS
            state = json.loads(progress.read_bytes())
            state["decisions"][cards[0]["code"]] = "recheck"
            progress.write_text(json.dumps(state))
            mc.viewer(root, df)
            self.assertEqual(json.loads(progress.read_bytes()), state)

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript runtime")
    def test_viewer_actions(self):
        cards, _ = mc.queue(rows(80))
        script = (
            mc.page(cards, "test").decode().split("<script>")[1].split("</script>")[0]
        )
        stub = """
const assert=require('node:assert/strict');
const window={},nodes={},ResizeObserver=class{observe(){}};
const document={createElement:element,getElementById:id=>nodes[id]??=element()};
function element(){return {style:{},value:"",append(){},replaceChildren(){},focus(){},
    showModal(){this.open=true},close(){this.open=false;this.onclose?.()},async decode(){},
    naturalWidth:512,naturalHeight:512,clientWidth:512,clientHeight:512,
    click(){if(!this.disabled)this.onclick?.({detail:0})}}}
document.getElementById("group").value="random";
document.getElementById("filter").value="all";
"""
        checks = """
async function press(key){view.onkeydown({key,preventDefault(){}});await new Promise(setImmediate)}
(async()=>{
 await show(sequence[0]);assert.equal(el("outline").style.left, 100*250/512+"%");
 await press("a");assert.equal(current.code,"MT0002");assert.equal(decisions.MT0001,"approved");
 await press("F");assert.equal(current.code,"MT0003");assert.equal(decisions.MT0002,"recheck");
 await press("u");assert.equal(current.code,"MT0002");assert.equal(decisions.MT0002,undefined);
 view.close();el("group").value="warning";grid();assert.ok(sequence.length>0);
 el("summary").click();assert.deepEqual(check(JSON.parse(el("checkpoint").value)),{MT0001:"approved"});
})().catch(e=>{console.error(e);process.exitCode=1});
"""
        subprocess.run(
            [shutil.which("node"), "-"],
            input=stub + script + checks,
            text=True,
            check=True,
        )
