"""Synthetic review selection, framing and local checkpoint tests."""

import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from PIL import Image

from tests.test_pilot_qc import example

try:
    from oai.crop_queue import PAGE, queue, render
except ModuleNotFoundError as error:
    if error.name != "scipy":
        raise
    raise unittest.SkipTest("Run this test in the development environment.") from None


class CropReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "crops").mkdir()
        self.jobs, self.rows, self.groups = [], [], {}
        for i, group in enumerate(
            ["pilot", "first40", "random", "other", "other", "other"]
        ):
            header = {
                "filename": f"source-{i}",
                "id": f"subject-{i}",
                "image_uid": f"uid-{i}",
                "review_code": f"C{i:04d}",
                "columns": "2000",
                "rows": "1200",
                "flags": "tag_pa_missing" if i in (2, 4) else "",
            }
            self.jobs.append((None, header, "LR", "", None))
            self.groups[header["filename"]] = (f"QA{i:04d}", group)
            for side, x in (("L", 1100), ("R", 100)):
                path = f"crops/C{i:04d}_{side}.png"
                with Image.new("L", (512, 512), 128) as dummy:
                    dummy.save(self.folder / path)
                self.rows.append(
                    {
                        **header,
                        "path": path,
                        "side": side,
                        "source_flags": header["flags"],
                        "flags": "off_center" if i < 4 and side == "R" else "",
                        "flipped": str(int(side == "L")),
                        "sha256": hashlib.sha256(
                            (self.folder / path).read_bytes()
                        ).hexdigest(),
                        "x0": x,
                        "x1": x + 700,
                        "y0": 250,
                        "y1": 950,
                        "row_mm": "0.2",
                        "column_mm": "0.2",
                        "positive": "SECRET",
                        "kl": "SECRET",
                    }
                )
        self.prior = {(r["id"], r["side"]) for r in self.rows[:4]}

    def selected(self):
        return queue(self.folder, self.jobs, self.groups, self.rows, self.prior)

    def test_unique_films_both_sides_and_blinding(self):
        films, cards = self.selected()
        self.assertEqual(len(films), 3)
        self.assertEqual(
            Counter(r["group"] for r in cards),
            {"random": 2, "warning": 2, "technical": 2},
        )
        self.assertEqual(len({r["code"] for r in cards}), 6)
        self.assertEqual(sum(bool(r["flags"]) for r in cards), 2)
        for text in ("SECRET", "subject-", "uid-", "source-", "tag_pa_missing"):
            self.assertNotIn(text, json.dumps(cards))

    def test_untrusted_crop_link_or_changed_scope(self):
        row = self.rows[4]
        for key, unsafe in [
            ("path", "../../unsafe.png"),
            ("image_uid", "wrong"),
            ("flipped", "0"),
            ("sha256", "0" * 64),
            ("x0", "100"),
            ("row_mm", "2.0"),
        ]:
            before = row[key]
            row[key] = unsafe
            with self.assertRaises(ValueError):
                self.selected()
            row[key] = before
        self.prior.pop()
        with self.assertRaises(ValueError):
            self.selected()

    def test_derived_preview(self):
        ds = example(PixelSpacing=[0.2, 0.2])
        raw = self.folder / "test.dcm"
        ds.save_as(raw, enforce_file_format=True)
        h = {
            "rows": "16",
            "columns": "32",
            "polarity": ds.PhotometricInterpretation,
            "id": ds.PatientID,
            "pa_barcode": ds.AccessionNumber,
            "study_uid": ds.StudyInstanceUID,
            "series_uid": ds.SeriesInstanceUID,
            "image_uid": ds.SOPInstanceUID,
            "source_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        }
        out = self.folder / "preview.jpg"
        render((raw, h, "L", ds.StudyDate, None), out)
        with Image.open(out) as im:
            self.assertEqual(im.size, (32, 16))
            self.assertFalse(im.getexif())
            self.assertGreater(im.getpixel((10, 9)), im.getpixel((10, 1)))
        h["source_sha256"] = "invalid"
        with self.assertRaises(ValueError):
            render((raw, h, "L", ds.StudyDate, None), out)

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript runtime")
    def test_session_and_connected_checkpoint(self):
        _, cards = self.selected()
        script = (
            PAGE.split("<script>")[1]
            .split("</script>")[0]
            .replace("__ITEMS__", json.dumps(cards))
        )
        stub = """
const assert=require('node:assert/strict');
const window={},nodes={},ResizeObserver=class{observe(){}};
function element(){
 return {style:{},value:"",append(){},replaceChildren(){},focus(){},
         showModal(){this.open=true},close(){this.open=false;this.onclose?.()},async decode(){}}
}
const document={createElement:element,getElementById:id=>nodes[id]??=element()};
document.getElementById("group").value="random";
document.getElementById("filter").value="all";
"""
        checks = """
(async()=>{
 assert.equal(sequence.length,2);
 await show(sequence[0]);await decide("approved",{detail:1});
 assert.equal(current.code,sequence[1].code);assert.equal(dirty(),true);
 await undo();await new Promise(setImmediate);assert.equal(current.code,sequence[0].code);assert.equal(dirty(),false);
 assert.throws(()=>check({queue:"different",decisions:{}}));
 assert.throws(()=>check({queue,decisions:{invalid:"approved"}}));
 snapshot=serial({});let disk=snapshot;
 file={async getFile(){return {async text(){return disk}}}, async createWritable(){return {async write(s){disk=s},async close(){}}}};
 await decide("recheck",{detail:1});await new Promise(setImmediate);assert.equal(check(JSON.parse(disk))[sequence[0].code],"recheck");
 await undo();await new Promise(setImmediate);assert.deepEqual(check(JSON.parse(disk)),{});
 disk="changed outside this tab";
 await decide("approved",{detail:1});assert.deepEqual(decisions,{});assert.equal(disk,"changed outside this tab");
})().catch((error)=>{console.log(error);process.exitCode=1});
"""
        subprocess.run(
            [shutil.which("node"), "-"],
            input=stub + script + checks,
            text=True,
            check=True,
        )
