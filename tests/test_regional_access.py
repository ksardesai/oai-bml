"""Synthetic tests for the follow-up opportunity audit."""

import unittest

import numpy as np
import pandas as pd

try:
    from oai import regional_access as acc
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
    raise unittest.SkipTest("Use the study development interpreter.") from None


def row(person="a", visit="V00", project="22", side="R", **values):
    data = {"id": person, "visit": visit, "project": project, "side": side, "new": True}
    data.update(dict.fromkeys(acc.GRADES_MRI, 0.0))
    data.update(values)
    return data


class Access(unittest.TestCase):
    def test_ordinal_change_uses_contiguous_same_project_same_knee(self):
        d = pd.DataFrame(
            [
                row(visit="V03", size_MTA=-0.5),
                row(visit="V01", size_MTA=0.5),
                row(size_MTA=2),
                row("a", "V01", "65", size_MTA=0.5),
                row(visit="V01", side="L", size_MTA=0.5),
                row(visit="V06", size_MTA=0.5),
            ]
        )
        observed = acc.restore_grades(d)
        self.assertEqual(observed.size_MTA.iloc[:3].tolist(), [2, 2, 2])
        self.assertTrue(observed.size_MTA.iloc[3:].isna().all())
        self.assertEqual(observed.changes.sum(), 5)
        self.assertEqual(observed.unresolved.sum(), 3)

    def test_rejects_invalid_and_duplicate(self):
        for inputs in [[row(size_MTA=0.5)], [row(fraction_MTA=4)], [row(), row()]]:
            with self.assertRaises(ValueError):
                acc.restore_grades(pd.DataFrame(inputs))

    def test_same_site_and_distinct_participants(self):
        scored = acc.endpoints(
            pd.DataFrame(
                [
                    row(size_MTA=2, fraction_MTC=3),
                    row(visit="V01", size_MTA=2, fraction_MTA=3),
                    row(visit="V03", size_MTA=3, fraction_MTA=3),
                    row(side="L", size_MTP=2, fraction_MTP=np.nan),
                    row(
                        "b",
                        new=False,
                        size_MTA=2,
                        fraction_MTA=3,
                        size_MTP=2,
                        fraction_MTP=np.nan,
                    ),
                ]
            ),
            acc.REGIONAL["medial tibia"],
        )
        result = acc.summarize(scored)
        self.assertEqual(
            [
                result[v]
                for v in (
                    "knee_visits",
                    "knees",
                    "people",
                    "proxy",
                    "proxy_people",
                    "proxy_new_people",
                    "unknown_proxy",
                )
            ],
            [5, 3, 2, 3, 2, 1, 1],
        )
        with self.assertRaises(ValueError):
            acc.summarize(pd.concat([scored, scored.iloc[:1]]))

    def test_actual_barcode_and_preservation_of_jsn(self):
        first = {
            "id": "a",
            "side": "L",
            "visit": "V01",
            "project": "15",
            "barcode": "001",
            "kl": 1,
            "jsn_m": 1.2,
            "jsn_l": 0,
        }
        x = pd.DataFrame(
            [
                first,
                {**first, "id": "b", "barcode": "002"},
                {**first, "id": "c", "kl": "P"},
            ]
        )
        meta = pd.DataFrame(
            [
                {"id": "a", "visit": "V01", "barcode": "001", "listed": True},
                {"id": "b", "visit": "V01", "barcode": "003", "listed": True},
            ]
        )
        linked = acc.xray(x, meta)
        self.assertEqual(len(linked), 2)
        self.assertEqual(linked.jsn_m.iloc[0], 1.2)
        self.assertTrue(linked.listed.iloc[0])
        self.assertTrue(pd.isna(linked.listed.iloc[1]))

    def test_quarantined_code_counts_use_patient_union(self):
        data = pd.DataFrame(
            [
                row(project="46", size_MTA=2, fraction_MTA=4),
                row(project="47", fraction_MTA=3),
                row("b", project="47", size_MTA=2, fraction_MTA=3),
                row("c", project="46", size_MTA=2, fraction_MTA=3),
            ]
        )
        x = data[acc.KEY].drop_duplicates().assign(kl=1, listed=True)
        check = acc.pending(data, x, {"c"})
        combined = check[
            (check.project == "Union") & (check.region == "medial tibia")
        ].iloc[0]
        self.assertEqual(combined.distinct_people, 2)
        self.assertEqual(combined.size_code_2_or_3_people, 2)
        self.assertEqual(combined.same_site_and_fraction_code_3_people, 1)
        self.assertEqual(combined.fraction_code_4_fields, 1)


if __name__ == "__main__":
    unittest.main()
