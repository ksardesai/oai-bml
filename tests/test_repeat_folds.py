"""Offline patient-split sensitivity checks using generated inputs only."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.test_development_folds import fixture

try:
    import torch

    from oai import repeat_folds as repeats
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "torchvision", "scipy", "sklearn", "threadpoolctl"):
        raise
    raise unittest.SkipTest("Requires the isolated development environment.") from None


class RepeatFolds(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        with patch.multiple(repeats.grouped, PEOPLE=60, KNEES=70):
            self.d = repeats.grouped.validate(*fixture())
        self.rng = np.random.default_rng(9762)

    def test_group_integrity_and_repeatability(self):
        partitions = {}
        for seed in repeats.SEEDS:
            f = repeats.partitions(self.d, seed)
            self.assertTrue(f.equals(repeats.partitions(self.d, seed)))
            if seed == repeats.SEED:
                self.assertTrue(f.equals(repeats.grouped.split(self.d)))
            repeats.grouped.verify(self.d, f)
            self.assertTrue(
                (
                    repeats.overlap_counts(self.d, f)[["participants", "source_keys"]]
                    == 0
                )
                .all()
                .all()
            )
            partitions[seed] = f
        self.assertEqual(repeats.between(partitions).people.sum(), 3 * 60)
        self.assertEqual(
            len({f.outer.to_numpy().tobytes() for f in partitions.values()}), 3
        )
        altered = self.d.copy()
        altered.loc[f.outer.eq(1), "image_uid"] = self.d[f.outer.eq(2)].image_uid.iloc[
            0
        ]
        self.assertGreater(repeats.overlap_counts(altered, f).source_keys.sum(), 0)
        with self.assertRaises(ValueError):
            repeats.grouped.verify(altered, f)

    def test_common_resampling_and_ties(self):
        d = self.d[["id", "side", "positive", "kl"]].copy()
        d["B"], d["C"], d["D"] = 0.5, d.positive.astype(float), self.rng.random(len(d))
        reverse = d.copy()
        reverse["D"] = 1 - d.D
        for strata in (None, "kl"):
            rows = repeats.comparisons(
                {1: d, 2: reverse}, "Test", matched=strata, draws=60
            )
            self.assertEqual(rows[0]["B"], 0.5)
            self.assertEqual(rows[0]["C"], 1.0)
            # Opposite scores cancel for every paired draw, even if subjects repeat.
            for key in ("delta", "low", "high"):
                self.assertAlmostEqual(rows[-1][key], 0.0)
            self.assertGreater(rows[0]["high"], rows[0]["low"])
            with self.assertRaises(ValueError):
                repeats.comparisons(
                    {1: d, 2: reverse.iloc[::-1]}, "Test", matched=strata, draws=5
                )

    def test_nested_prediction_replay_and_tampering(self):
        seed = repeats.SEEDS[1]
        d = self.d.merge(
            repeats.partitions(self.d, seed), on=["id", "side"], validate="one_to_one"
        )
        d["sex"] = self.rng.choice(["F", "M"], len(d))
        d["age"] = self.rng.uniform(45, 79, len(d))
        d["bmi"] = self.rng.uniform(18, 33, len(d))
        x = torch.tensor(self.rng.normal(size=(len(d), 3, 8)), dtype=torch.float32)
        with (
            patch.object(repeats.clinical, "ALPHAS", (1.0,)),
            patch.multiple(repeats.frozen, EPOCHS=2, FIXED=1, ALPHAS=(1.0,)),
            redirect_stdout(io.StringIO()),
            tempfile.TemporaryDirectory() as tmp,
        ):
            out, files = repeats.fit_models(d, x, seed)
            folder = Path(tmp) / f"private/dev03/s{seed}"
            folder.mkdir(parents=True)
            for name, raw in files.items():
                (folder / name).write_bytes(raw)
            path = folder / "frozen.csv"
            out.to_csv(path, index=False)
            self.assertTrue(repeats.replay(Path(tmp), seed, d, x).equals(out))
            out.loc[0, "call_D"] = not out.loc[0, "call_D"]
            out.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Replayed probabilities"):
                repeats.replay(Path(tmp), seed, d, x)
            with self.assertRaises(ValueError):
                repeats.check_scores(d, out.assign(B=np.nan))
            with self.assertRaises(ValueError):
                repeats.check_scores(d, out.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
