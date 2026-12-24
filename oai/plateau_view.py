"""An offline, aggregate-only 2 by 2 comparison of image field and tuning depth."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .development_folds import publish, require

GROUPS = (
    "All",
    "Within KL",
    "KL 0-1",
    "KL 2",
    "KL 0-2",
    "Symptomatic KL 0-2",
    "KL 0",
    "KL 1",
    "KL 3",
    "KL 4",
    "Unflagged medial crops",
    "Projects 22 and 65",
)
MODELS = ("whole_shallow", "whole_deep", "medial_shallow", "medial_deep")
PAIRS = ((2, 0), (3, 1), (1, 0), (3, 2), (3, 0))
KEYS = ["target", "group", "metric"]


def extract(scores, grade):
    idx = scores.set_index(KEYS, verify_integrity=True)
    table = grade[grade.cohort.eq("Matched")].set_index(
        ["target", "group"], verify_integrity=True
    )
    payload = {}
    for t in ["size", "dominant"]:
        payload[t] = {}
        for g in GROUPS:
            ref = idx.loc[t, g, "clinical"]
            rows = {}
            keys = [
                *MODELS,
                "clinical",
                *(MODELS[a] + " minus " + MODELS[b] for a, b in PAIRS),
            ]
            for metric in keys:
                r = idx.loc[t, g, metric]
                require(
                    r.positive == ref.positive
                    and r.knees == ref.knees
                    and r.people == ref.people
                    and r.pairs == ref.pairs
                    and r.valid_draws > 0,
                    "Mismatched cohort or undefined estimate.",
                )
                rows[metric] = [float(v) for v in (r.auroc, r.low, r.high)]
            require(
                all(
                    np.isclose(
                        rows[MODELS[a]][0] - rows[MODELS[b]][0],
                        rows[MODELS[a] + " minus " + MODELS[b]][0],
                    )
                    for a, b in PAIRS
                ),
                "Inconsistent paired differences.",
            )
            simple = float(table.loc[t, g].auroc) if (t, g) in table.index else None
            if simple is not None:
                require(
                    table.loc[t, g].knees == ref.knees
                    and table.loc[t, g].positive == ref.positive,
                    "KL ranking uses different cases.",
                )
            payload[t][g] = {
                "values": rows,
                "n": int(ref.knees),
                "people": int(ref.people),
                "positive": int(ref.positive),
                "simple": simple,
            }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def run(root):
    base = root / "outputs/dev07"
    data = extract(
        pd.read_csv(base / "contrasts.csv"), pd.read_csv(base / "grade_mix.csv")
    )
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__STUDY__") == 1, "Invalid report template.")
    publish(
        root, {"outputs/dev07/results.html": html.replace("__STUDY__", data).encode()}
    )
    print("Verified and rendered all medial plateau comparisons.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
