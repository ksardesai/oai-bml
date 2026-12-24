"""Standalone comparison of image-only training strategies from aggregate tables."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .development_folds import publish, require
from .repeat_folds import SEEDS

EARLY = ("KL 0-1", "KL 0", "KL 1", "Within KL 0-1")
GROUPS = (
    "All",
    "Within KL",
    "KL 0-1",
    "Within KL 0-1",
    "KL 2",
    "KL 0-2",
    "Symptomatic KL 0-2",
    "KL 0",
    "KL 1",
    "KL 3",
    "KL 4",
    "Projects 22 and 65",
)


def extract(full, early):
    index = ["target", "group", "metric", "seed"]
    f = full.set_index(index, verify_integrity=True)
    e = early.set_index(index, verify_integrity=True)
    payload = {}
    for t in ["size", "dominant"]:
        payload[t] = {}
        for group in GROUPS:
            data = {}
            table = e if group in EARLY else f
            models = ["T", "dual", "joint", "more"]
            changes = [
                "dual minus T",
                "joint minus T",
                "joint minus dual",
                "more minus T",
                "more minus joint",
            ]
            if group in EARLY:
                models.append("early")
                changes.extend(["early minus T", "early minus more"])
            ref = table.loc[(t, group, "T", "mean")]
            for k in [*models, *changes]:
                z = table.loc[(t, group, k, "mean")]
                value = [float(z.auroc), float(z.low), float(z.high)]
                value.extend(
                    float(table.loc[(t, group, k, str(s))].auroc) for s in SEEDS
                )
                require(
                    np.isfinite(value).all()
                    and np.isclose(np.mean(value[3:]), value[0])
                    and z.knees == ref.knees
                    and z.positive == ref.positive,
                    "Missing or mismatched intervals.",
                )
                if group in EARLY and group != "Within KL 0-1" and "early" not in k:
                    check = f.loc[(t, group, k, "mean")]
                    require(
                        np.isclose(z.auroc, check.auroc),
                        "Inconsistent early comparison.",
                    )
                data[k] = value
            payload[t][group] = {
                "n": int(ref.knees),
                "yes": int(ref.positive),
                "people": int(ref.people),
                "scores": data,
            }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def run(root):
    base = root / "outputs/dev06"

    def frame(name):
        return pd.read_csv(base / name / "contrasts.csv", dtype={"seed": str})

    text = Path(__file__).with_suffix(".html").read_text()
    require(text.count("__SCORES__") == 1, "Invalid template.")
    html = text.replace("__SCORES__", extract(frame("more"), frame("early")))
    publish(root, {"outputs/dev06/results.html": html.encode()})
    print("Published aggregate X-ray comparison.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
