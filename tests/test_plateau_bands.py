"""Check band-specific ranking, participant clustering and deletion using synthetic cases."""

import unittest

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import low_kl_support as support
    from oai import plateau_bands as bands
except ModuleNotFoundError as exc:
    if exc.name not in {
        "scipy",
        "sklearn",
        "torch",
        "torchvision",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the development interpreter.") from None


def fake():
    patient = np.arange(100)
    # Each participant has a knee in each band. Scores intentionally tie.
    index = np.repeat(patient, 2)
    late = np.arange(len(index)) % 2
    grade = 3 * late + index % 2
    positive = (index % 5 + late) % 3 == 0
    score = grade + ((index % 7 + late) % 3) / 10
    return pd.DataFrame(
        {
            "id": index,
            "side": late,
            "kl": grade,
            "positive": positive,
            "medial_shallow": score,
        }
    )


class BandTest(unittest.TestCase):
    def test_patient_deletion(self):
        d = fake()
        d.loc[d.side.eq(1), "kl"] = 1
        scores = []
        for who in d.loc[d.positive, "id"].unique():
            rem = d[d.id.ne(who)]
            scores.append(roc_auc_score(rem.positive, rem.medial_shallow))
        np.testing.assert_allclose(
            bands.omit_one(d, "medial_shallow"), (min(scores), max(scores))
        )

    def test_paired_ranking(self):
        d = fake()
        result = bands.analyze(
            {t: d for t in bands.source.TARGETS}, "medial_shallow", draws=30
        )
        for row in result.itertuples():
            for column, f in (("early", d[d.kl < 2]), ("advanced", d[d.kl > 2])):
                values = []
                for p in f[f.positive].itertuples():
                    for n in f[~f.positive].itertuples():
                        if row.pairs == "All pairs" or p.kl == n.kl:
                            values.append(
                                float(p.medial_shallow > n.medial_shallow)
                                + 0.5 * (p.medial_shallow == n.medial_shallow)
                            )
                self.assertAlmostEqual(getattr(row, column), np.mean(values))
            self.assertAlmostEqual(row.gap, row.advanced - row.early)
        self.assertIn("composition_bands.csv", bands.report(result, "restricted"))
        self.assertIn("band_comparison.csv", bands.report(result))
        tables = {
            (s, t): d.assign(more=d.medial_shallow)
            for s in support.source.SEEDS
            for t in bands.source.TARGETS
        }
        n, _, _ = support.grouped_scores(tables)
        self.assertEqual(n, 100)
        tables[support.source.SEEDS[-1], "size"].loc[0, "side"] = 5
        with self.assertRaises(ValueError):
            support.grouped_scores(tables)
