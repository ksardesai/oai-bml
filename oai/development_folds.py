"""Provisional nested splits for clinical and radiographic-grade development only."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from audit.audit import sizes

SEED = 20261221
PEOPLE, KNEES = 1752, 2016
OUTER = range(1, 6)
INNER = range(1, 4)
UIDS = ["study_uid", "series_uid", "image_uid"]
FILM = ["id", "filename", "pa_barcode", "member", "offset", "accession", *UIDS]
LINK = [
    "id", "side", "visit", "pa_barcode", "xr_project", "mri_record", "xr_record",
    "pa_date", "mri_date",
]
SOURCES = {
    "baseline04/knee_linkage.csv": LINK,
    "baseline04/paired.csv": LINK + sizes + [
        "hold_acquisition", "grade", "positive", "site", "kl", "jsn_m", "jsn_l",
        "xr_barcode", "mri_source_visit", "xr_source_visit", "pa_source_visit",
    ],
    "cohort01/plan.csv": [
        "id", "filename", "pa_barcode", "member", "offset", "pa_date", "sides",
    ],
    "cohort01/header_qc.csv": [
        "id", "filename", "pa_barcode", "pa_date", "patient_id", "accession",
        "study_date", "timepoint_p01", "knees", "view", "state", "flags", *UIDS,
    ],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(root):
    tables = []
    for name, fields in SOURCES.items():
        path = root / "private" / name
        require(path.is_file() and not path.is_symlink(), "Missing or unsafe input.")
        tables.append(pd.read_csv(
            path, usecols=fields, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        ))
    return validate(*tables)


def validate(link, paired, plan, headers):
    require(
        len(link) == KNEES and len(plan) == len(headers) == PEOPLE
        and not link[LINK].eq("").any().any()
        and not link.duplicated(["id", "side"]).any()
        and not paired.duplicated(["id", "side", "visit"]).any()
        and link.side.isin(["L", "R"]).all() and link.visit.eq("V00").all()
        and link.id.str.fullmatch("[0-9]{7}").all()
        and link.pa_barcode.str.fullmatch("0166[0-9]{8}").all()
        and link.mri_record.is_unique and link.xr_record.is_unique,
        "Unexpected frozen acquisition keys.",
    )
    require(paired.hold_acquisition.isin(["True", "False"]).all(), "Invalid hold state.")
    keep = paired[paired.hold_acquisition.eq("False")]
    d = link.merge(keep, on=LINK, validate="one_to_one")
    require(
        len(d) == len(keep) == KNEES and d.xr_barcode.eq(d.pa_barcode).all()
        and d.mri_source_visit.eq("enrollment (00 table)").all()
        and d.xr_source_visit.eq("screening (00 table)").all()
        and d.pa_source_visit.eq("screening (protocol)").all(),
        "Paired selection, source visit or linkage mismatch.",
    )
    values = d[sizes].apply(pd.to_numeric, errors="coerce")
    require(len(sizes) == 10 and values.isin(range(4)).all().all(), "Invalid MOAKS sizes.")
    grade = values.max(axis=1)
    positive = grade.ge(2)
    require(
        grade.eq(pd.to_numeric(d.grade, errors="coerce")).all()
        and d.positive.eq(positive.astype(str)).all(),
        "Recomputed BML outcome disagrees with the paired table.",
    )
    d["positive"] = positive
    for k, high in (("kl", 4), ("jsn_m", 3), ("jsn_l", 3)):
        x = pd.to_numeric(d[k], errors="coerce")
        require(x.isin(range(high + 1)).all(), "Invalid paired radiographic grades.")
        d[k] = x.astype(int)
    require(
        d.site.isin(list("ABCDE")).all() and d.groupby("id").site.nunique().eq(1).all(),
        "Missing or inconsistent clinical site.",
    )

    films = plan.merge(
        headers, on=["id", "filename", "pa_barcode", "pa_date"], validate="one_to_one"
    )
    require(
        len(films) == PEOPLE and all(
            films[k].is_unique and films[k].str.strip().ne("").all() for k in FILM
        )
        and films.state.eq("read").all() and films.timepoint_p01.eq("1").all()
        and films.patient_id.eq(films.id).all()
        and films.accession.eq(films.pa_barcode).all()
        and films.study_date.eq(films.pa_date.str.replace("-", "")).all()
        and films.sides.isin(["L", "R", "LR"]).all()
        and films.sides.str.len().astype(str).eq(films.knees).all(),
        "Film, participant, source date or accession mismatch.",
    )
    uids = pd.Series(films[UIDS].to_numpy().ravel())
    require(
        uids.is_unique and uids.str.fullmatch(r"[0-9]+(?:\.[0-9]+)+").all(),
        "Missing or reused dataset UID.",
    )
    films["side"] = films.sides.map(list)
    long = films.explode("side")
    d = d.merge(long, on=["id", "side", "pa_barcode", "pa_date"], validate="one_to_one")
    require(len(d) == len(long) == KNEES, "Planned sides differ from frozen knees.")
    return d.sort_values(["id", "side"]).reset_index(drop=True)


def features(d):
    """Additive counts let a bilateral participant contribute both knee outcomes."""
    x = pd.DataFrame({"positive": d.positive.astype(int), "negative": (~d.positive).astype(int)})
    for grade in range(5):
        x[f"kl{grade}"] = d.kl.eq(grade).astype(int)
    for site in "ABCDE":
        x[f"site_{site}"] = d.site.eq(site).astype(int)
    x = x.groupby(d.id, sort=True).sum()
    x.insert(0, "knees", x.positive + x.negative)
    x.insert(0, "positive_people", x.positive.gt(0).astype(int))
    return x


def allocate(d, n, seed):
    """Greedy count balancing with exact person quotas and seeded tie breaking."""
    patients = features(d)
    matrix = patients.to_numpy(dtype=np.int64)
    # Squared count deviations. Give extra weight to outcome and knee totals.
    weights = np.array([3, 4, 6, 6] + [1] * 10)
    priority = (matrix**2) @ weights
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(6):
        order = np.lexsort((rng.random(len(matrix)), -priority))
        counts = np.zeros((n, matrix.shape[1]), dtype=np.int64)
        capacity = np.full(n, len(matrix) // n)
        capacity[rng.permutation(n)[:len(matrix) % n]] += 1
        assignment = np.empty(len(matrix), dtype=int)
        for i in order:
            # Incremental cost up to constants independent of the chosen fold.
            costs = counts @ (matrix[i] * weights)
            costs[capacity == 0] = np.iinfo(np.int64).max
            fold = costs.argmin()
            counts[fold] += matrix[i]
            capacity[fold] -= 1
            assignment[i] = fold + 1
        score = ((counts * n - counts.sum(axis=0)) ** 2 @ weights).sum()
        if best is None or score < best[0]:
            best = (score, assignment)
    return d.id.map(pd.Series(best[1], index=patients.index))


def split(d):
    folds = d[["id", "side"]].copy()
    folds["outer"] = allocate(d, len(OUTER), SEED)
    for i in OUTER:
        train = d.loc[folds.outer.ne(i)]
        folds[f"inner{i}"] = allocate(train, len(INNER), SEED + i).reindex(
            d.index, fill_value=0
        )
    return folds


def verify(d, folds):
    require(
        d[["id", "side"]].equals(folds[["id", "side"]]) and folds.outer.isin(OUTER).all(),
        "Invalid fold keys or outer assignment.",
    )
    records = []
    x = features(d)

    def check(train, test, outer, inner):
        for col in FILM:
            require(
                set(train[col]).isdisjoint(test[col]),
                "Participant or source leakage across folds.",
            )
        for role, rows in (("train", train), ("validation" if inner else "test", test)):
            require(rows.positive.nunique() == 2, "Missing outcome class in a partition.")
            people = rows.id.unique()
            totals = x.loc[people].sum().to_dict()
            require(totals["knees"] == len(rows), "Partially assigned participant.")
            records.append(dict(
                outer=outer, inner=inner, role=role, people=len(people), **totals,
                prevalence=round(totals["positive"] / len(rows), 6),
            ))

    for i in OUTER:
        outer_test = folds.outer.eq(i)
        check(d[~outer_test], d[outer_test], i, 0)
        inner = folds[f"inner{i}"]
        require(
            inner.eq(0).equals(outer_test) and inner[~outer_test].isin(INNER).all(),
            "Outer test set leaked into inner selection.",
        )
        for j in INNER:
            check(d[~outer_test & inner.ne(j)], d[inner.eq(j)], i, j)
    return pd.DataFrame(records)


def report(d, balance, digest):
    patients = d.drop_duplicates("id")
    positive = int(d.positive.sum())
    tests = balance[balance.role.eq("test")]
    validation = balance[balance.role.eq("validation")]
    strata = [k for k in tests if k.startswith(("site_", "kl"))]
    outer_spread = int((tests[strata].max() - tests[strata].min()).max())
    inner_groups = validation.groupby("outer")[strata]
    inner_spread = int((inner_groups.max() - inner_groups.min()).max().max())
    lines = [
        "# Provisional clinical and radiographic-grade development folds",
        "",
        (
            f"All {len(d):,} preselected knees from {len(patients):,} people are retained. "
            f"{positive:,} knees from {d.loc[d.positive, 'id'].nunique():,} people are "
            f"BML-positive and {len(d)-positive:,} knees are negative. "
            f"The selection includes {patients['view'].eq('AP').sum()} AP-tagged films. "
            "Image QC and final eligibility remain separate. No model was fitted."
        ),
        "",
        (
            "The endpoint is a maximum MOAKS size of at least 2 across ten valid "
            "tibiofemoral grades, including cysts. All recalculated grades and labels "
            "agree with the paired file. KL and both JSN grades are present."
        ),
        "",
        "| Outer test | People | Knees | BML+ people | BML+ knees | BML− knees | Prevalence |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in tests.itertuples():
        lines.append(f"| {r.outer} | {r.people} | {r.knees} | {r.positive_people} | "
                     f"{r.positive} | {r.negative} | {r.prevalence:.1%} |")
    lines += [
        "",
        (
            f"For each KL grade or site, held-out knee counts differ by at most {outer_spread} "
            f"across outer folds and {inner_spread} across inner folds of the same training set."
        ),
        "",
        (
            f"Seed {SEED} for five outer folds. Inner seeds add the outer fold number. "
            "Three inner folds are assigned separately within each outer training set. "
            "A zero inner assignment marks the corresponding held-out outer test set."
        ),
        "",
        (
            "The allocator caps the difference in participant counts at one and selects "
            "the best of six seeded greedy allocations by weighted squared count deviation. "
            "Weights are 6 for each knee outcome class, 4 for knees, 3 for positive people "
            "and 1 for each KL grade and site knee count. "
            "The accompanying CSV lists train and held-out counts for every partition. "
            "Inner 0 denotes the outer comparison."
        ),
        "",
        (
            "All 5 outer and 15 inner comparisons contain both classes on both sides. "
            "Zero overlap in people, source films, archive members, offsets, accessions "
            "or dataset study, series and image UIDs. Baseline visit, side, source records, "
            "screening date, barcode and patient linkage matched one-to-one. "
            f"{patients['flags'].str.contains('sop_uid_mismatch', regex=False).sum()} films "
            "have a file-meta SOP discrepancy. File-meta references were excluded from "
            "linkage. Recheck folds and class support after final QC."
        ),
        "",
        (
            f"NumPy {np.__version__}, pandas {pd.__version__}. "
            f"Assignment SHA-256 `{digest}`."
        ),
    ]
    return "\n".join(lines) + "\n"


def publish(root, files):
    pending = {}
    for name, contents in files.items():
        path = root / name
        for folder in (path.parent.parent, path.parent):
            folder.mkdir(mode=0o700, exist_ok=True)
            require(
                not folder.is_symlink() and folder.is_dir()
                and folder.stat().st_uid == os.getuid() and not folder.stat().st_mode & 0o077,
                "An owner-only output directory is required.",
            )
        require(not path.is_symlink(), "Unsafe destination.")
        if path.exists():
            require(
                path.is_file() and path.stat().st_uid == os.getuid()
                and not path.stat().st_mode & 0o077 and path.read_bytes() == contents,
                "Conflicting or unsafe existing development artifacts. No overwrite.",
            )
        else:
            pending[path] = contents
    for path, contents in pending.items():
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(contents)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, path)


def run(root):
    d = load(root)
    folds = split(d)
    balance = verify(d, folds)
    raw = folds.to_csv(index=False).encode()
    summary = report(d, balance, hashlib.sha256(raw).hexdigest())
    publish(root, {
        "private/dev01/folds.csv": raw,
        "outputs/dev01/folds.csv": balance.to_csv(index=False).encode(),
        "outputs/dev01/folds.md": summary.encode(),
    })
    return balance


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    try:
        result = run(args.root)
    except Exception as exc:  # noqa: BLE001 -- avoid emitting data values in CLI errors
        raise SystemExit(f"Fold construction stopped ({type(exc).__name__}). Check inputs and destinations.") from None
    print("Verified 5 outer and 15 inner grouped comparisons. No training performed.")
