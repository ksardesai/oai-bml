"""Synthetic paired comparisons for lateral and whole-knee MRI targets."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import combined_compare as cc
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
    tables = {t: {} for t in cc.TARGETS}
    rng = np.random.default_rng(581)
    for j, s in enumerate(cc.SCHEMES):
        base["outer"] = (
            base.site.map(cc.CODES) if s == "site" else (person // 5 + j) % 5 + 1
        )
        for t in cc.TARGETS:
            d = base.copy()
            d["positive"] = (d.project != "30") & (
                i % (4 if t == "dominant" else 2) == 1
            )
            for m in cc.MODELS[region]:
                d[m] = rng.integers(1, 20, size=n) / 20
                if not m.startswith("clinical_"):
                    d["call_" + m] = d[m] >= 0.5
            tables[t][s] = d
    return tables


class CombinedTest(unittest.TestCase):
    def test_image_and_clinical_differences(self):
        for r in cc.REGIONS:
            tables = sample(r)["dominant"]
            d = tables["site"]
            rows = cc.bootstrap(dict(reversed(list(tables.items()))), r, draws=129)
            summary = {(v["scheme"], v["metric"]): v["auroc"] for v in rows}
            self.assertEqual(
                set(cc.MODELS[r]),
                {"clinical", *cc.ARMS[r], *("clinical_" + k for k in cc.ARMS[r])},
            )
            for a, b in cc.CONTRASTS[r]:
                value = roc_auc_score(d.positive, d[a]) - roc_auc_score(
                    d.positive, d[b]
                )
                self.assertAlmostEqual(summary["site", f"{a} minus {b}"], value)
            for metric in cc.LABELS[r]:
                avg = np.mean([summary[s, metric] for s in cc.SCHEMES[:-1]])
                self.assertAlmostEqual(summary[cc.MEAN, metric], avg)
                self.assertAlmostEqual(
                    summary[cc.SHIFT, metric], summary["site", metric] - avg
                )

    def test_joint_cluster_resampling(self):
        """The added model columns must preserve dev09 patient weights and ties."""
        from oai import fusion_compare as previous

        data = sample("lateral")["size"]
        for restriction in [(), ("site", "kl")]:
            new = pd.DataFrame(
                cc.bootstrap(data, "lateral", restriction, draws=177)
            ).set_index(["scheme", "metric"])
            old = pd.DataFrame(
                previous.bootstrap(data, "joint", restriction, draws=177)
            ).set_index(["scheme", "metric"])
            pd.testing.assert_frame_equal(new.loc[old.index], old)
        for d in data.values():
            d["clinical_fusion"] = d["clinical_tibia"]
        rows = cc.bootstrap(data, "lateral", ("kl",), draws=76)
        for row in rows:
            if row["metric"] == "clinical_fusion minus clinical_tibia":
                self.assertEqual((row["auroc"], row["low"], row["high"]), (0, 0, 0))

    def test_reject_leakage_and_inconsistent_predictions(self):
        tables = sample("whole")
        d = tables["size"]["site"]
        m = tables["dominant"]["site"]
        ref = d[["id", "side", "kl", "project", "frequent"]].assign(
            size=d.positive, dominant=m.positive
        )
        keys = d[["id", "side", "site", "outer"]]

        def validate(df):
            cc.check_scores(df, ref, "whole", "site", "size", keys)

        validate(d.copy())
        for col, value in [
            ("fusion", np.nan),
            ("clinical_whole", 1.1),
            ("outer", 3),
            ("side", "L"),
            ("positive", True),
        ]:
            bad = d.copy()
            bad.loc[0, col] = value
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(d.assign(call_fusion=~d.call_fusion))
        with self.assertRaises(ValueError):
            validate(d.assign(call_clinical_fusion=True))
        with self.assertRaises(ValueError):
            validate(d.drop(columns="lateral"))
        m.loc[0, "positive"] = True
        with self.assertRaises(ValueError):
            cc.evaluate(tables, "whole", draws=2)

    def test_no_valid_pairs(self):
        d = sample("lateral")["dominant"]["site"]
        d["positive"] = False
        rows = cc.bootstrap({"site": d}, "lateral", draws=20)
        self.assertTrue(
            all(r["valid_draws"] == 0 and np.isnan(r["auroc"]) for r in rows)
        )
        d.loc[:1, "positive"] = True
        row = cc.bootstrap({"site": d}, "lateral", draws=100)[0]
        self.assertEqual(row["positive_people"], 1)
        self.assertEqual(row["positive"], 2)
        self.assertGreater(row["valid_draws"], 0)
        self.assertLess(row["valid_draws"], 100)
        self.assertAlmostEqual(
            row["auroc"], roc_auc_score(d.positive, d[row["metric"]])
        )

    def test_manifest_table_and_endpoint_alignment(self):
        t = sample("whole")
        site = t["size"]["site"]
        ref = site[["id", "side", "kl", "project", "frequent"]].assign(
            size=site.positive, dominant=t["dominant"]["site"].positive
        )
        base = site[["id", "side", "site"]]
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(cc, "reference", return_value=ref),
            patch.object(cc.regional_fit, "checked_data", return_value=base),
            patch.object(
                cc.regional_fit,
                "assignments",
                side_effect=lambda root, b, s: t["size"][s][["id", "side", "outer"]],
            ),
        ):
            root = Path(td)
            for location in ("private", "outputs"):
                (root / location).mkdir(mode=0o700)
                (root / location / "dev10").mkdir(mode=0o700)
            files = {}
            for scheme in cc.SCHEMES:
                info = {
                    "region": "whole",
                    "scheme": scheme,
                    "records": len(site),
                    "people": site.id.nunique(),
                    "predictions": {},
                    "checkpoints": dict.fromkeys(cc.ARMS["whole"], "synthetic"),
                }
                for target in cc.TARGETS:
                    encoded = t[target][scheme].to_csv(index=False).encode()
                    files[f"private/dev10/whole/{scheme}/{target}.csv"] = encoded
                    files[f"private/dev10/whole/{scheme}/{target}.json"] = b"{}"
                    info["predictions"][target] = {
                        "table": cc.digest(encoded),
                        "models": cc.digest(b"{}"),
                    }
                files[f"outputs/dev10/whole/{scheme}_models.json"] = json.dumps(
                    info
                ).encode()
            cc.publish(root, files)
            loaded, hashes = cc.load(root, "whole")
            self.assertEqual(set(hashes), set(cc.SCHEMES))
            contrasts, metrics = cc.evaluate(loaded, "whole", draws=5)
            self.assertEqual(set(contrasts.metric), set(cc.LABELS["whole"]))
            self.assertEqual(
                set(contrasts.group), {x[0] for x in cc.previous.eligible(site)}
            )
            self.assertEqual(set(metrics.model), set(cc.MODELS["whole"]))
            self.assertTrue(
                metrics[metrics.model == "clinical_fusion"].sensitivity.isna().all()
            )
            bad = root / "private/dev10/whole/site/size.csv"
            bad.write_bytes(bad.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                cc.load(root, "whole")
