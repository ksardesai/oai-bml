"""Author working draft. Add conditional paired Wald tests without changing frozen analyses."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from . import paper_history, paper_stats
from .compare_expanded import ranker
from .development_folds import SEED, publish, require
from .paper_freeze import verify


def paired(df, a, b, expected):
    """Use the participant resamples underlying the archived percentile intervals."""
    y = df.positive.to_numpy(int)
    people, ix = np.unique(df.id.to_numpy(), return_inverse=True)
    require(
        np.unique(y).size == 2
        and len(people) == expected.people
        and len(y) == expected.knees
        and sum(y) == expected.positive,
        "Outcome sample changed",
    )
    delta = roc_auc_score(y, df[a]) - roc_auc_score(y, df[b])
    scorers = [
        ranker(y, df[col].to_numpy(float), np.zeros(len(df), int)) for col in (a, b)
    ]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(20):
        draws = rng.integers(len(people), size=(100, len(people)))
        w = np.stack([np.bincount(x, minlength=len(people)) for x in draws])[:, ix]
        boot.extend(scorers[0](w) - scorers[1](w))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    require(
        np.allclose(
            [delta, lo, hi],
            [expected.auroc, expected.low, expected.high],
            rtol=0,
            atol=1e-11,
        ),
        "Different confidence interval",
    )
    se = np.std(boot, ddof=1)
    require(np.isfinite(se) and se > 0, "Undefined test")
    return {
        "knees": len(df),
        "people": len(people),
        "contrast": f"{a} minus {b}",
        "difference": delta,
        "low": lo,
        "high": hi,
        "bootstrap_se": se,
        "two_sided_wald_p": 2 * norm.sf(abs(delta / se)),
        "draws": len(boot),
    }


def run(root):
    tables, _ = paper_stats.load(root, verify(root))
    base = root / "outputs/manuscript01/data"
    early = paper_history.authenticated(root)
    expected = (
        pd.read_csv(base / "history.csv")
        .set_index(["group", "metric"])
        .loc["All", "D minus B"]
    )
    rows = [
        {
            "population": "Original BML",
            "scheme": "participant",
            **paired(early, "D", "B", expected),
        }
    ]
    prior = pd.read_csv(base / "site_and_patient.csv").set_index(
        ["population", "group", "scheme", "metric"]
    )
    for pop in ("bml", "proxy"):
        for a, b in [
            ("clinical_fusion", "clinical"),
            ("fusion", "whole"),
            ("fusion", "clinical"),
        ]:
            ref = prior.loc[pop, "All", "site", f"{a} minus {b}"]
            rows.append(
                {
                    "population": pop,
                    "scheme": "site",
                    **paired(tables[pop]["site"], a, b, ref),
                }
            )
    result = pd.DataFrame(rows)
    publish(
        root,
        {"outputs/arthroscopy01/Paired_tests.csv": result.to_csv(index=False).encode()},
    )
    print(
        result[
            ["population", "contrast", "difference", "bootstrap_se", "two_sided_wald_p"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
