"""Create an entirely local AUROC explorer from aggregate tables only."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .development_folds import publish, require

TARGETS = ("size", "matched", "dominant")
GROUPS = (
    "All",
    "Within site",
    "Within KL",
    "KL 2",
    "KL 0-2",
    "KL 0-1",
    "KL 0",
    "KL 1",
    "KL 3",
    "KL 4",
    *("Site " + v for v in "ABCDE"),
)
SCHEMES = ("random mean", "site", "site minus random")
MODELS = ("B", "E", "T", "U", "V", "E minus B", "V minus E", "U minus B", "V minus U")


def extract(frame):
    keys = ["target", "group", "scheme", "metric"]
    index = frame.set_index(keys, verify_integrity=True)
    values = {}
    for t in TARGETS:
        values[t] = {}
        for g in GROUPS:
            data = {}
            for s in SCHEMES:
                fields = {}
                for m in MODELS:
                    item = index.loc[(t, g, s, m)]
                    fields[m] = [
                        float(v) if np.isfinite(v) else None
                        for v in (item.auroc, item.low, item.high)
                    ]
                data[s] = fields
            data.update(
                n=int(item.knees), positive=int(item.positive), people=int(item.people)
            )
            require(0 <= data["positive"] <= data["n"], "Invalid aggregate count.")
            values[t][g] = data
    return json.dumps(values, allow_nan=False, separators=(",", ":"))


def run(root):
    folder = root / "outputs/dev05"
    frame = pd.read_csv(folder / "contrasts.csv")
    html = Path(__file__).with_name("expanded_view.html").read_text()
    require(html.count("__DATA__") == 1, "Unexpected template.")
    publish(
        root,
        {"outputs/dev05/auroc.html": html.replace("__DATA__", extract(frame)).encode()},
    )
    print("Generated local interactive AUROC report from aggregate results.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
