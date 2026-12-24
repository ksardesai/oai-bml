"""Synthetic checks for auxiliary KL eligibility and isolation from scored knees."""

import unittest

import pandas as pd

try:
    from oai import extra_knees as extra
except ModuleNotFoundError as exc:
    if exc.name not in {
        "torch",
        "torchvision",
        "sklearn",
        "threadpoolctl",
        "scipy",
        "pyreadstat",
        "PIL",
        "pydicom",
    }:
        raise
    raise unittest.SkipTest("Use the local development environment.") from None


def fixture():
    base = pd.DataFrame(
        {
            "id": list("abcdefg"),
            "image_uid": list("abcdefg"),
            "side": "R",
            "pa_barcode": list("abcdefg"),
            "flags": ["", "", "", "", "", "tag_pa_missing", ""],
            "view": "PA",
            "sha256": list("abcdefg"),
        }
    )
    xr = (
        base[["id", "pa_barcode"]]
        .rename(columns={"pa_barcode": "xr_barcode"})
        .assign(
            side="L",
            xr_project="15",
            visit="V00",
            kl=2,
            xr_replacement=0,
            technical_code=False,
            replacement_flag=False,
            xr_discordant=False,
        )
    )
    xr.loc[0, "kl"] = None
    xr.loc[1, "replacement_flag"] = True
    xr.loc[2, "technical_code"] = True
    xr.loc[4, "xr_discordant"] = True
    held = pd.DataFrame([{"id": "d", "side": "L", "hold_acquisition": "True"}])
    return base, xr, held


class Auxiliary(unittest.TestCase):
    def test_incremental_exclusions(self):
        base, xr, held = fixture()
        result, counts = extra.eligible(base, xr, held)
        self.assertEqual(
            counts,
            {"potential": 7, "grade": 3, "hold": 1, "discordant": 1, "header": 1},
        )
        self.assertEqual(result.id.tolist(), ["g"])
        self.assertEqual(result.side.tolist(), ["L"])

    def test_source_linkage_must_be_exact(self):
        base, xr, held = fixture()
        for field, value in [
            ("xr_project", "37"),
            ("xr_barcode", "x"),
            ("side", "R"),
            ("visit", "V01"),
        ]:
            corrupted = xr.copy()
            corrupted.loc[6, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                extra.eligible(base, corrupted, held)
        with self.assertRaises(ValueError):
            extra.eligible(base, xr, held.assign(hold_acquisition="False"))

    def test_disallow_duplicate_source_person_or_image_and_reused_crop(self):
        base, xr, held = fixture()
        d, _ = extra.eligible(base, xr, held)
        d = d.assign(
            path="crops/C0007_L.png", flipped="1", source_flags="", sha256="novel"
        )
        extra.validate(base, d)
        for bad in (
            d.assign(sha256="g"),
            d.assign(image_uid="f"),
            d.assign(path="crops/C0007_R.png"),
            d.assign(source_flags="conflict"),
            d.assign(flipped="0"),
            pd.concat([d, d]),
        ):
            with self.assertRaises(ValueError):
                extra.validate(base, bad)
        with self.assertRaises(ValueError):
            extra.validate(pd.concat([base, base]), d)
