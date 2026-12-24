"""Create a read-only, byte-verified local analysis release without changing development files."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .development_folds import require
from .image_development import CHECKSUM

NAME = "manuscript01"
SECTIONS = ["private/dev10", "outputs/dev10"]
BACKBONE = "tools/torch/hub/checkpoints/convnext_tiny-983f1562.pth"


def sha(path):
    require(path.is_file() and not path.is_symlink(), "Invalid release file.")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files(root):
    for section in SECTIONS:
        d = root / section
        require(d.is_dir() and not d.is_symlink(), "Missing source directory.")
        for p in sorted(d.rglob("*")):
            require(not p.is_symlink(), "Links cannot enter the release.")
            if p.is_file() and p.name != ".DS_Store":
                yield p.relative_to(root), p
    for rel in (
        BACKBONE,
        "private/baseline04/paired.csv",
        "private/dev01/ab_oof.csv",
        "outputs/dev01/baselines.md",
        "outputs/dev09/regional_signoff.md",
        "outputs/dev08/medial_signoff.md",
    ):
        yield Path(rel), root / rel
    project = Path(__file__).resolve().parents[1]
    for part in ["oai", "audit", "docs"]:
        for path in sorted((project / part).glob("*")):
            if (
                path.is_file()
                and path.suffix in {".py", ".md", ".csv", ".html"}
                and not path.name.startswith("paper_")
            ):
                yield Path("code") / path.relative_to(project), path
    for name in ["README.md", "requirements-dev.lock"]:
        yield Path("code") / name, project / name


def snapshot(root):
    dest = root / "private" / NAME
    require(not dest.exists() and not dest.is_symlink(), "Release already exists.")
    records = {}
    with tempfile.TemporaryDirectory(dir=root / "private") as tmp:
        stage = Path(tmp) / "snapshot"
        for key, src in files(root):
            p = stage / key
            p.parent.mkdir(parents=True, exist_ok=True)
            before = sha(src)
            shutil.copyfile(src, p)
            require(sha(p) == before == sha(src), "File changed while freezing.")
            records[key.as_posix()] = before
        require(records[BACKBONE] == CHECKSUM, "Unexpected pretrained parameters.")
        checkpoints = [s for s in records if s.endswith(".pt")]
        require(
            len(checkpoints) == 140, "Expected the 140 completed final checkpoints."
        )
        for name in checkpoints:
            meta = json.loads((stage / name).with_suffix(".json").read_bytes())
            require(
                meta["checkpoint"] == records[name]
                and meta["provenance"]["code"] == records["code/oai/combined_fit.py"],
                "Weights do not match training records.",
            )
        obj = {"release": NAME, "utc": datetime.now(UTC).isoformat(), "sha256": records}
        (stage / "manifest.json").write_text(
            json.dumps(obj, sort_keys=True, indent=2) + "\n"
        )
        stage.rename(dest)
    for p in dest.rglob("*"):
        if p.is_file():
            p.chmod(0o400)
    for p in dest.rglob("*"):
        if p.is_dir():
            p.chmod(0o500)
    dest.chmod(0o500)
    return verify(root)


def verify(root):
    release = root / "private" / NAME
    meta = release / "manifest.json"
    obj = json.loads(meta.read_bytes())
    records = obj["sha256"]
    doc = root / "outputs" / NAME / "freeze.md"
    sig = sha(meta)
    require(
        not release.is_symlink()
        and not release.stat().st_mode & 0o277
        and obj["release"] == NAME
        and len([p for p in records if p.endswith(".pt")]) == 140,
        "Unexpected or writable release.",
    )
    require(
        not any(
            p.is_symlink() or p.stat().st_uid != os.getuid() or p.stat().st_mode & 0o277
            for p in release.rglob("*")
        ),
        "Unsafe or writable release file.",
    )
    found = {
        str(p.relative_to(release)): sha(p)
        for p in release.rglob("*")
        if p.is_file() and p != meta
    }
    require(found == records, "Release membership or bytes have changed.")
    summary = f"""# Model freeze for manuscript 01

The read-only local snapshot was completed at {obj["utc"]}. The SHA-256 digest of its manifest is `{sig}`.

This release preserves all 140 final ConvNeXt checkpoints for the lateral and whole tibiofemoral analyses, the ImageNet initialization, clinical model parameters, cross-fitted training predictions, thresholds, fold assignments, MRI references, held-out scores, aggregate results, source code and selected supporting inputs. The inventory contains {len(records):,} files. All contents were copied independently and checked against the originals at freeze. The original development runs remain intact.

The primary image configuration for reporting is the four-region model. The study plan specified the incremental value of adding an image score to clinical and radiographic grading. These results were examined during model development. This freeze occurred after selection and is not a prospective registration or external test. No further model fitting is part of the manuscript analysis.

Recheck the private snapshot locally with `python -m oai.paper_freeze --root "$HOME/OAI_BML_local" --verify` from the study environment. Keep the private manifest, weights and all row-level material local.
"""
    doc.parent.mkdir(parents=True, exist_ok=True)
    if not doc.exists():
        with doc.open("x") as g:
            g.write(summary)
        doc.chmod(0o400)
    require(doc.read_text() == summary, "Manifest differs from freeze record.")
    print("Verified", len(records), "files, 140 final checkpoints.", sig)
    return release


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    (verify if a.verify else snapshot)(a.root)
