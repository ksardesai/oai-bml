"""Blinded sample reproducibility and keyboard control tests with synthetic data only."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    from oai.extra_review import PREFIX, PROGRESS, checkpoint, page, sample
except ModuleNotFoundError as exc:
    if exc.name not in {
        "torch",
        "torchvision",
        "sklearn",
        "threadpoolctl",
        "scipy",
        "pyreadstat",
        "PIL",
        "pydicom",
    }:
        raise
    raise unittest.SkipTest("Use the development environment.") from None


def cards():
    return [
        {
            "code": f"AX{i:03d}-L",
            "side": "L",
            "crop": "crop.png",
            "film": "film.jpg",
            "box": [0.6, 0.25, 0.3, 0.5],
            "flags": [],
            "group": "random",
        }
        for i in range(1, 4)
    ]


class ExtraReview(unittest.TestCase):
    def test_sampling_ignores_labels(self):
        rows = [
            {"review_code": str(i), "flags": "", "source_flags": "", "kl": i % 5}
            for i in range(100)
        ]
        old = sample(rows)
        self.assertEqual(len(old), 60)
        changed = sample([dict(r, kl=3) for r in reversed(rows)])
        self.assertEqual(
            [r["review_code"] for r in old], [r["review_code"] for r in changed]
        )
        with self.assertRaises(ValueError):
            sample(rows + [rows[0]])

    def test_existing_progress_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / PREFIX).mkdir(mode=0o700, parents=True)
            (root / PREFIX).parent.chmod(0o700)
            path = root / PREFIX / PROGRESS
            checkpoint(root, "q", cards())
            self.assertEqual(json.loads(path.read_bytes())["decisions"], {})
            before = json.dumps({"queue": "q", "decisions": {"AX001-L": "recheck"}})
            path.write_text(before)
            checkpoint(root, "q", cards())
            with self.assertRaises(ValueError):
                checkpoint(root, "bad", cards())
            self.assertEqual(path.read_text(), before)

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript runtime")
    def test_review_controls(self):
        html = page(cards(), "q").decode()
        self.assertNotIn("dev02", html)
        self.assertNotIn("crop_decisions.json", html)
        script = html.split("<script>")[1].split("</script>")[0]
        stub = """
const assert=require('node:assert/strict');
const window={},nodes={},ResizeObserver=class{observe(){}};
function element(){
 return {style:{},value:"",append(){},replaceChildren(){},focus(){},
         showModal(){this.open=true},close(){this.open=false;this.onclose?.()},async decode(){},
         click(){if(!this.disabled)this.onclick?.({detail:0})}}
}
const document={createElement:element,getElementById:id=>nodes[id]??=element()};
document.getElementById("group").value="random";
document.getElementById("filter").value="all";
"""
        checks = """
async function press(key){view.onkeydown({key,preventDefault(){}});await new Promise(setImmediate)}
(async()=>{
 await show(sequence[0]);await press("ArrowRight");assert.equal(current.code,"AX002-L");
 await press("ArrowLeft");assert.equal(current.code,"AX001-L");
 await press("a");assert.equal(current.code,"AX002-L");assert.equal(decisions["AX001-L"],"approved");
 await press("F");assert.equal(current.code,"AX003-L");assert.equal(decisions["AX002-L"],"recheck");
 await press("u");assert.equal(current.code,"AX002-L");assert.equal(decisions["AX002-L"],undefined);
 view.close();el("summary").click();assert.deepEqual(check(JSON.parse(el("checkpoint").value)),{"AX001-L":"approved"});
})().catch(e=>{console.error(e);process.exitCode=1});
"""
        subprocess.run(
            [shutil.which("node"), "-"],
            input=stub + script + checks,
            text=True,
            check=True,
        )
