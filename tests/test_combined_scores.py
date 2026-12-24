"""Verify cross-fitted conventional-plus-image scores on synthetic paired knees."""

import unittest

import numpy as np
import pandas as pd

try:
    from oai import combined_scores as scoring
except ModuleNotFoundError as exc:
    if exc.name not in {
        "sklearn",
        "scipy",
        "threadpoolctl",
        "torch",
        "torchvision",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the model training environment.") from None


def design(region):
    rng = np.random.default_rng(100)
    n = 240
    person = np.arange(n) // 2
    classes = rng.integers(0, 10, n)
    knees = pd.DataFrame(
        {
            "id": ["synthetic-" + str(j) for j in person],
            "image_uid": ["image-" + str(j) for j in person],
            "outer": 1 + person % 5,
            "site": np.array(list("ABCDE"))[person % 5],
            "side": np.tile(["L", "R"], n // 2),
            "kl": rng.integers(0, 5, n),
            "jsn_m": rng.integers(0, 4, n),
            "jsn_l": rng.integers(0, 4, n),
            "age": rng.integers(48, 78, n)[person],
            "sex": np.where(person % 2, "F", "M"),
            "bmi": rng.uniform(19, 39, n)[person],
            "frequent": rng.integers(0, 2, n),
            "project": np.where(person % 2, "22", "65"),
            "size": classes < 5,
            "dominant": classes < 3,
        }
    )
    for i in scoring.OUTER:
        knees[f"inner{i}"] = np.where(knees.outer == i, 0, 1 + person % 3)
    arms = {}
    for model in scoring.ff.ARMS[region]:
        aligned = knees[["id", "side", "outer", "kl", *scoring.TARGETS]].copy()
        fold_states = {}
        for t in scoring.TARGETS:
            aligned["p_" + t] = rng.uniform(0.05, 0.95, n)
            aligned["call_" + t] = aligned["p_" + t] >= 0.4
        for i in scoring.OUTER:
            key = f"inner{i}"
            inner = knees.loc[knees.outer != i, ["id", "side", key]].reset_index(
                drop=True
            )
            inner = inner.rename(columns={key: "inner"})
            cal = {}
            for t in scoring.TARGETS:
                inner[t] = rng.normal(size=len(inner))
                cal[t], _ = scoring.ff.calibrate(
                    knees.loc[knees.outer != i, t].to_numpy(int), inner[t].to_numpy()
                )
            fold_states[i] = ({"fold": i, "cal": cal}, inner)
        arms[model] = (aligned, fold_states, {"model": model})
    return knees, arms


class CombinedScoresTest(unittest.TestCase):
    def test_stacks_add_only_the_corresponding_crossfit_score(self):
        for region, target in [("lateral", "size"), ("whole", "dominant")]:
            f, arms = design(region)
            scores, states = scoring.estimate(f, target, arms)
            self.assertEqual(
                set(states), {"clinical", *("clinical_" + model for model in arms)}
            )
            self.assertTrue(scores.positive.equals(f[target]))
            self.assertTrue(scores.clinical.between(0, 1).all())
            for model, (aligned, trained, _) in arms.items():
                name = "clinical_" + model
                self.assertTrue(scores[model].equals(aligned["p_" + target]))
                self.assertTrue(scores[name].between(0, 1).all())
                self.assertNotIn("call_" + name, scores)
                for i in scoring.OUTER:
                    state = states[name][str(i)]
                    self.assertEqual(
                        state["alpha"], states["clinical"][str(i)]["alpha"]
                    )
                    self.assertAlmostEqual(
                        state["center"][2], trained[i][1][target].mean()
                    )
                    self.assertAlmostEqual(
                        state["scale"][2], trained[i][1][target].std(ddof=0)
                    )

    def test_held_out_outcome_does_not_change_its_predictions(self):
        f, arms = design("whole")
        before, states = scoring.estimate(f, "size", arms)
        held = f.outer.eq(1)
        f.loc[held, "size"] = True
        for aligned, _, _ in arms.values():
            aligned.loc[held, "size"] = True
        after, updated = scoring.estimate(f, "size", arms)
        for name in states:
            self.assertEqual(states[name]["1"], updated[name]["1"])
            np.testing.assert_array_equal(before.loc[held, name], after.loc[held, name])

    def test_changed_inner_and_outer_assignments_fail(self):
        for error in ["assignment", "inner", "swapped", "missing"]:
            f, arms = design("lateral")
            if error == "assignment":
                arms["fusion"][0].loc[0, "outer"] = 3
            if error == "inner":
                arms["fusion"][1][1][1].loc[0, "inner"] = 0
            if error == "swapped":
                arms["fusion"], arms["femur"] = arms["femur"], arms["fusion"]
            if error == "missing":
                del arms["femur"]
            with self.subTest(error=error), self.assertRaises(ValueError):
                scoring.estimate(f, "size", arms)
