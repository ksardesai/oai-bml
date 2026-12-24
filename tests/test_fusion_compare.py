"""Synthetic paired comparisons for the three medial MRI targets."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import fusion_compare as fc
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


def sample(region):
    n = 240
    i = np.arange(n)
    person = i // 2
    base = pd.DataFrame(
        {
            "id": ["synthetic-" + str(j) for j in person],
            "side": np.where(i % 2, "L", "R"),
            "kl": (person // 5 + i % 2) % 5,
            "site": np.array(list("ABCDE"))[person % 5],
            "project": np.array(["22", "30", "65"])[person % 3],
            "frequent": np.where(i % 9 == 0, np.nan, i % 3 == 1),
        }
    )
    tables = {t: {} for t in fc.TARGETS}
    rng = np.random.default_rng(581)
    for j, s in enumerate(fc.SCHEMES):
        base["outer"] = (
            base.site.map(fc.CODES) if s == "site" else (person // 5 + j) % 5 + 1
        )
        for t in fc.TARGETS:
            d = base.copy()
            d["positive"] = (d.project != "30") & (
                i % (4 if t == "dominant" else 2) == 1
            )
            for m in fc.MODELS[region]:
                d[m] = rng.integers(1, 20, size=n) / 20
                if not m.startswith("clinical_"):
                    d["call_" + m] = d[m] >= 0.5
            tables[t][s] = d
    return tables


class FusionTest(unittest.TestCase):
    def test_paired_old_results_and_cluster_intervals(self):
        """Rearranging model columns must give the original participant resamples."""
        tables = sample("mt")["size"]
        mapped = {}
        for s, d in tables.items():
            mapped[s] = d.rename(
                columns={
                    "single": "region",
                    "fusion": "whole_fusion",
                    "whole": "unused",
                    "clinical_single": "clinical_whole",
                    "clinical_fusion": "clinical_region",
                }
            ).rename(columns={"whole_fusion": "whole"})
        old = pd.DataFrame(
            fc.previous.bootstrap(mapped, ("site", "kl"), draws=170)
        ).set_index(["scheme", "metric"])
        new = pd.DataFrame(
            fc.bootstrap(
                dict(reversed(list(tables.items()))), "mt", ("site", "kl"), draws=170
            )
        ).set_index(["scheme", "metric"])
        for scheme in (*fc.SCHEMES, fc.MEAN, fc.SHIFT):
            for a, b, sign in [
                ("single", "region", 1),
                ("fusion", "whole", 1),
                ("fusion minus single", "region minus whole", -1),
                (
                    "clinical_fusion minus clinical_single",
                    "clinical_region minus clinical_whole",
                    1,
                ),
            ]:
                now = new.loc[scheme, a]
                ref = old.loc[scheme, b]
                self.assertEqual(now.people, 120)
                self.assertEqual(now.knees, 240)
                self.assertEqual(now.pairs, ref.pairs)
                self.assertAlmostEqual(now.auroc, sign * ref.auroc)
                self.assertAlmostEqual(now.low, ref.low if sign == 1 else -ref.high)
                self.assertAlmostEqual(now.high, ref.high if sign == 1 else -ref.low)

    def test_joint_target_case_handling(self):
        t = sample("joint")["size"]
        d = t["site"]
        out = fc.bootstrap(t, "joint", draws=25)
        item = {(r["scheme"], r["metric"]): r for r in out}
        for key in ("tibia", "femur"):
            diff = roc_auc_score(d.positive, d.fusion) - roc_auc_score(
                d.positive, d[key]
            )
            self.assertAlmostEqual(item["site", "fusion minus " + key]["auroc"], diff)
        for key in fc.LABELS["joint"]:
            a = np.mean([item[s, key]["auroc"] for s in fc.SCHEMES[:-1]])
            self.assertAlmostEqual(item[fc.MEAN, key]["auroc"], a)
            self.assertAlmostEqual(
                item[fc.SHIFT, key]["auroc"], item["site", key]["auroc"] - a
            )
        t["site"].loc[0, "kl"] = 9
        with self.assertRaises(ValueError):
            fc.bootstrap(t, "joint", draws=1)

    def test_no_valid_pairs(self):
        d = sample("joint")["dominant"]["site"]
        d["positive"] = False
        rows = fc.bootstrap({"site": d}, "joint", draws=20)
        self.assertTrue(
            all(r["valid_draws"] == 0 and np.isnan(r["auroc"]) for r in rows)
        )
        d.loc[:1, "positive"] = True
        row = fc.bootstrap({"site": d}, "joint", draws=100)[0]
        self.assertEqual(row["positive_people"], 1)
        self.assertEqual(row["positive"], 2)
        self.assertGreater(row["valid_draws"], 0)
        self.assertLess(row["valid_draws"], 100)
        self.assertAlmostEqual(row["auroc"], roc_auc_score(d.positive, d.tibia))

    def test_refusal_of_changed_calls_eligibility_and_outcome(self):
        original = sample("mf")
        d = original["size"]["site"]
        m = original["dominant"]["site"]
        ref = d[["id", "side", "kl", "project", "frequent"]].assign(
            size=d.positive, dominant=m.positive
        )
        keys = d[["id", "side", "site", "outer"]]

        def validate(selected):
            fc.check_scores(selected, ref, "mf", "site", "size", keys)

        validate(d.copy())
        for col, value in [
            ("fusion", np.nan),
            ("clinical", -0.1),
            ("outer", 3),
            ("side", "L"),
            ("positive", True),
            ("call_fusion", 2),
        ]:
            with self.subTest(col=col):
                changed = d.copy()
                changed[col] = (
                    changed[col].astype("object")
                    if col == "call_fusion"
                    else changed[col]
                )
                changed.loc[0, col] = value
                with self.assertRaises(ValueError):
                    validate(changed)
        with self.assertRaises(ValueError):
            validate(d.assign(call_fusion=~d.call_fusion))
        with self.assertRaises(ValueError):
            validate(d.assign(call_clinical_fusion=True))
        prior = d.rename(
            columns={
                "single": "region",
                "call_single": "call_region",
                "clinical_single": "clinical_region",
            }
        )
        fc.check_prior(d, prior)
        with self.assertRaises(ValueError):
            fc.check_prior(d.assign(single=0.0), prior)
        original["dominant"]["site"].loc[0, "outer"] = 5
        with self.assertRaises(ValueError):
            fc.evaluate(original, "mf", draws=2)

    def test_manifest_table_and_endpoint_alignment(self):
        t = sample("joint")
        site = t["size"]["site"]
        ref = site[["id", "side", "kl", "project", "frequent"]].assign(
            size=site.positive, dominant=t["dominant"]["site"].positive
        )
        base = site[["id", "side", "site"]]
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(fc, "reference", return_value=ref),
            patch.object(fc.regional_fit, "checked_data", return_value=base),
            patch.object(
                fc.regional_fit,
                "assignments",
                side_effect=lambda root, b, s: t["size"][s][["id", "side", "outer"]],
            ),
        ):
            root = Path(td)
            for location in ("private", "outputs"):
                (root / location).mkdir(mode=0o700)
                (root / location / "dev09").mkdir(mode=0o700)
            files = {}
            for scheme in fc.SCHEMES:
                info = {
                    "region": "joint",
                    "scheme": scheme,
                    "records": len(site),
                    "people": site.id.nunique(),
                    "predictions": {},
                }
                for target in fc.TARGETS:
                    encoded = t[target][scheme].to_csv(index=False).encode()
                    files[f"private/dev09/joint/{scheme}/{target}.csv"] = encoded
                    files[f"private/dev09/joint/{scheme}/{target}.json"] = b"{}"
                    info["predictions"][target] = {
                        "table": fc.digest(encoded),
                        "models": fc.digest(b"{}"),
                    }
                files[f"outputs/dev09/joint/{scheme}_models.json"] = json.dumps(
                    info
                ).encode()
            fc.publish(root, files)
            loaded, hashes = fc.load(root, "joint")
            self.assertEqual(set(hashes), set(fc.SCHEMES))
            contrasts, metrics = fc.evaluate(loaded, "joint", draws=5)
            self.assertEqual(set(contrasts.metric), set(fc.LABELS["joint"]))
            self.assertEqual(
                set(contrasts.group), {x[0] for x in fc.previous.eligible(site)}
            )
            self.assertEqual(set(metrics.model), set(fc.JOINT))
            self.assertTrue(
                metrics[metrics.model == "clinical_fusion"].sensitivity.isna().all()
            )
            bad = root / "private/dev09/joint/site/size.csv"
            bad.write_bytes(bad.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                fc.load(root, "joint")
