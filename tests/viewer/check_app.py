"""Exercise Mac WebKit and storage against temporary synthetic test patterns only."""

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from oai.next_review import AP_FORM, FORM


def check(where):
    for name, cols, codes in [
        ("review40", FORM, ["PA011", "PA012", "PA013"]),
        ("ap60", AP_FORM, ["QA0001", "QA0002"]),
    ]:
        base = where / "private" / name
        images = base / "review_images"
        images.mkdir(parents=True)
        with (base / "review.csv").open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=cols)
            writer.writeheader()
            for code in codes:
                im = Image.new("L", (1200, 810), 20)
                draw = ImageDraw.Draw(im)
                for x in range(40, 1200, 80):
                    draw.line((x, 0, x, 810), 42)
                for y in range(5, 810, 80):
                    draw.line((0, y, 1200, y), 42)
                draw.text((565, 400), "TEST PATTERN", 200)
                im.save(images / (code + ".png"))
                if "side" in cols:
                    for side in ("R", "L"):
                        writer.writerow({"review_code": code, "side": side})
                else:
                    writer.writerow({"review_code": code})
    subprocess.run(
        [sys.executable, ROOT / "viewer/build.py", "--root", where, "--selftest"],
        check=True,
    )
    store = where / "store-test"
    subprocess.run(
        [
            "/usr/bin/xcrun",
            "swiftc",
            ROOT / "viewer/ReviewStore.swift",
            ROOT / "tests/viewer/store.swift",
            "-o",
            store,
        ],
        check=True,
    )
    subprocess.run([store], check=True, timeout=20)
    binary = where / "tools/OAI Review.app/Contents/MacOS/OAI Review"
    for opts in (["--verify"], [], ["--reopen"]):
        subprocess.run([binary, *opts], timeout=25, check=True)
    for name in ["review40", "ap60"]:
        base = where / "private" / name
        with (base / "review.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        assert rows[0]["reviewer"] == "TS"
        assert rows[-1]["reviewer"] == ""
        if name == "ap60":
            assert rows[0]["projection"] == "indeterminate"
        else:
            assert rows[0]["pa_ok"] == "" and rows[1]["pa_ok"] == "1"
            assert rows[0]["native"] == "1" and rows[1]["native"] == "0"
            assert "[PA usability unresolved]" in rows[0]["notes"]
            assert len(rows) == 6
            for i, side in enumerate(("R", "L")):
                assert rows[2 + i] == {
                    "review_code": "PA012",
                    "side": side,
                    "reviewer": "DX",
                    "projection": "PA",
                    "bilateral": "yes",
                    "side_markers": "clear",
                    "hardware": "none",
                    "pa_ok": "1",
                    "native": "1",
                    "notes": f"Keep {side}",
                }
                blank = dict.fromkeys(FORM, "")
                blank.update(review_code="PA013", side=side)
                assert rows[4 + i] == blank
        assert (base / "review.original.csv").is_file()
        print("Verified synthetic CSV and backup", name)


if __name__ == "__main__":
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp).resolve())
