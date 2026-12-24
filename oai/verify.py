"""Independent replay of the selected MRI reads and paired outcomes using pandas' SAS reader."""

from io import BytesIO

import pandas as pd

from .reader import discover


def crosscheck(raw, private, out):
    members, _ = discover(raw)

    def native(stem):
        (match,) = [
            x
            for x in members
            if x.stem == stem and x.name.lower().endswith(".sas7bdat")
        ]
        d = pd.read_sas(
            BytesIO(match.read()), format="sas7bdat", encoding="cp1252"
        ).copy()
        d["id"] = d.ID.str.strip()
        d["side"] = d.SIDE.map({1: "R", 2: "L"})
        d["prj"] = d.READPRJ.str.strip()
        return d

    m = native("kMRI_SQ_MOAKS_BICL00")
    x = native("kXR_SQ_BU00")
    m = m[m.prj.isin(["22", "30", "65"])]
    x = x[x.prj.eq("15")]
    suffixes = ["TMA", "TMC", "TMP", "TLA", "TLC", "TLP", "FMC", "FMP", "FLC", "FLP"]
    sizes = ["V00MBMS" + v for v in suffixes]
    fractions = ["V00MBMP" + v for v in suffixes]
    a = m[sizes].isin([0, 1, 2, 3]).sum(axis=1)
    b = m[fractions].isin([0, 1, 2, 3]).sum(axis=1)
    # Independent lexicographic choice with nonoverlapping priority ranges.
    winner = (a * 10000 + b * 100 - m.prj.astype(int)).groupby([m.id, m.side]).idxmax()
    chosen = m.loc[winner.values]
    check = chosen.set_index(["id", "side"]).sort_index()
    staged = (
        pd.read_csv(private / "selected_knees.csv", dtype={"id": str, "project": str})
        .set_index(["id", "side"])
        .sort_index()
    )
    if not check.index.equals(staged.index) or not check.prj.equals(staged.project):
        raise ValueError("Independent selection check failed")
    for group, cols in [("size_", sizes), ("fraction_", fractions)]:
        for region, source in zip(
            ["MTA", "MTC", "MTP", "LTA", "LTC", "LTP", "MFC", "MFP", "LFC", "LFP"], cols
        ):
            if (
                not check[source]
                .astype(float)
                .equals(staged[group + region].astype(float))
            ):
                raise ValueError("Independent regional check failed")
    labeled = chosen.dropna(subset=sizes).copy()
    labeled["positive"] = labeled[sizes].max(axis=1).ge(2)
    paired = labeled.merge(
        x[["id", "side", "V00XRKL", "V00XRJSM", "V00XRJSL"]],
        on=["id", "side"],
        validate="one_to_one",
    ).dropna(subset=["V00XRKL", "V00XRJSM", "V00XRJSL"])
    for label, d in [("labeled", labeled), ("paired", paired)]:
        saved = (
            pd.read_csv(private / (label + ".csv"), dtype={"id": str})
            .set_index(["id", "side"])
            .sort_index()
        )
        compare = d.set_index(["id", "side"]).sort_index()
        if not saved.positive.equals(compare.positive):
            raise ValueError("Outcome check failed")
        if label == "paired":
            for internal, col in zip(
                ["kl", "jsn_m", "jsn_l"], ["V00XRKL", "V00XRJSM", "V00XRJSL"]
            ):
                if not saved[internal].astype(float).equals(compare[col].astype(float)):
                    raise ValueError("Radiographic grade check failed")
        if saved.native.notna().any() or saved.pa_ok.notna().any():
            raise ValueError("Unexpected QC assignment")
    (out / "verification.txt").write_text(
        "Independent SAS reader matched selected knee keys, projects, all size and composition grades, primary labels, paired KL and both JSNs. QC fields remain blank. Human review pending.\n"
    )
