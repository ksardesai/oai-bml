"""Optional blinded placement review for a fixed sample of auxiliary crops."""

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from . import crop_queue
from .crop_cohort import select
from .development_folds import SEED, publish, require
from .encode_cohort import checked_data
from .extra_knees import PREFIX, checked, owner, provenance

N = 60
PROGRESS = "auxiliary_progress.json"


def sample(rows, n=N):
    """Randomize fixed technical review codes independently of grades and outcomes."""
    require(
        len(rows) == len({r["review_code"] for r in rows}) >= n > 0
        and all(not r["flags"] and not r["source_flags"] for r in rows),
        "Expected unique unflagged sides.",
    )

    def key(row):
        return hashlib.sha256(f"extra-kl-{SEED}-{row['review_code']}".encode()).digest()

    return sorted(rows, key=key)[:n]


def page(items, signature):
    """Use the existing local review controls with one blinded group and a new checkpoint."""
    html = crop_queue.PAGE
    begin = html.index("const groups=")
    end = html.index("const byCode=", begin)
    html = (
        html[:begin]
        + (
            'const groups={random:"Random sample"};\n'
            'const descriptions={random:"60 sampled sides from 591 additional knees. Select a thumbnail or Next pending. Use A to accept, F to flag, U to undo and the arrow keys to navigate."};\n'
        )
        + html[end:]
    )
    shortcuts = """
 if(e.altKey||e.ctrlKey||e.metaKey||e.shiftKey)return;
 const action=({a:"approve",f:"recheck",u:"undo"})[e.key.toLowerCase()];
 if(action){e.preventDefault();el(action).click();return}
"""
    for old, new in [
        ("Knee crop review", "Auxiliary crop review"),
        ("Study sample", "Blinded sample"),
        (
            "Approval covers framing only.",
            "Check visible hardware too. Review is optional and covers crop usability only.",
        ),
        (
            "Private checkpoint for all three groups.",
            "Private progress for this auxiliary sample.",
        ),
        ("OAI_BML_local/private/dev02", "OAI_BML_local/private/dev06/extra"),
        ("crop_decisions.json", PROGRESS),
        ("Recheck &amp; next", "Flag &amp; next [F]"),
        ("Approve &amp; next →", "Accept &amp; next [A]"),
        ('id="undo">Undo', 'id="undo">Undo [U]'),
        ('if(e.key==="ArrowRight"', shortcuts + ' if(e.key==="ArrowRight"'),
        ("__ITEMS__", json.dumps(items, separators=(",", ":"), sort_keys=True)),
        ("__SHA__", signature),
    ]:
        require(old in html, "Review template changed.")
        html = html.replace(old, new)
    return html.encode()


def checkpoint(root, signature, items):
    path = root / PREFIX / PROGRESS
    require(not path.is_symlink(), "Unsafe checkpoint.")
    if not path.exists():
        publish(
            root,
            {
                PREFIX + "/" + PROGRESS: json.dumps(
                    {"queue": signature, "decisions": {}}
                ).encode()
            },
        )
    state = json.loads(owner(path).read_bytes())
    choices = state.get("decisions")
    require(
        state.get("queue") == signature
        and isinstance(choices, dict)
        and choices.keys() <= {r["code"] for r in items}
        and set(choices.values()) <= {"approved", "recheck"},
        "Incompatible existing checkpoint. Preserved.",
    )


def run(root):
    logging.disable(logging.CRITICAL)
    base = checked_data(root)
    folder = root / PREFIX
    d, _ = checked(root, base)
    meta = json.loads(owner(folder / "features.json").read_bytes())
    require(
        len(d) == 591 and meta["inputs"] == provenance(root, base, d),
        "Different auxiliary population.",
    )
    records = sample(d.to_dict("records"))
    jobs = {j[1]["review_code"]: j for j in select(root)}
    cards = []
    sources = {}
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["code", "side", "crop", "crop_sha256", "film", "source_sha256"])
    for n, r in enumerate(records, 1):
        job = jobs[r["review_code"]]
        _, h, sides, _, mismatch = job
        require(
            len(sides) == 1 and sides != r["side"] and not mismatch and not h["flags"],
            "Wrong side or film.",
        )
        code = f"QA{n:04d}"
        card = crop_queue.card(folder, r, h, code, r["side"])
        card.update(
            code=f"AX{n:03d}-" + r["side"],
            group="random",
            film=f"review_previews/AX{n:03d}.jpg",
        )
        sources[card["film"]] = job
        cards.append(card)
        writer.writerow(
            [
                card["code"],
                card["side"],
                card["crop"],
                r["sha256"],
                card["film"],
                h["source_sha256"],
            ]
        )
    listing = stream.getvalue().encode()
    signature = hashlib.sha256(listing).hexdigest()
    output = {
        PREFIX + "/review_sample.csv": listing,
        PREFIX + "/review.html": page(cards, signature),
    }
    with tempfile.TemporaryDirectory(dir=folder) as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")

        def render(name):
            dest = Path(tmp) / Path(name).name
            try:
                crop_queue.render(sources[name], dest)
            except Exception:  # noqa: BLE001 - keep private source paths out of errors
                raise ValueError("Could not verify a source preview.") from None
            with Image.open(dest) as image:
                require(
                    image.format == "JPEG"
                    and image.mode == "L"
                    and not image.getexif(),
                    "Unexpected preview.",
                )
                image.verify()
            return PREFIX + "/" + name, dest.read_bytes()

        with ThreadPoolExecutor(max_workers=2) as pool:
            output.update(pool.map(render, sources))
    require(len(sources) == N and len(output) == N + 2, "Unexpected sample size.")
    publish(root, output)
    checkpoint(root, signature, cards)
    print(
        "Verified",
        N,
        "blinded auxiliary crops and bilateral previews. Existing progress is preserved.",
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
