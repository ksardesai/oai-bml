"""Secondary complete-case grading benchmarks for the fixed dev10 site holdouts."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import combined_compare as cc
from . import combined_fit as ff
from . import combined_scores as cs
from . import expanded_data as ed
from . import expanded_fit as ef
from . import multitask_audit as audit
from .combined_labels import NAMES
from .compare_expanded import ranker
from .crop_approval import digest
from .development import DRAWS, fit, predict
from .development_folds import OUTER, SEED, publish, require, verify
from .image_cohort import json_bytes, stack
from .plateau_increment import uncalibrate

MODELS = ("B", "E", "fusion", "B_fusion", "E_fusion")
DIFF = (
    ("E", "B"),
    ("B_fusion", "B"),
    ("E_fusion", "E"),
    ("E_fusion", "B_fusion"),
    ("E_fusion", "B"),
    ("fusion", "B"),
    ("fusion", "E"),
)
KEYS = ["id", "side"]
PRIVATE = "private/dev10/expanded/"
PUBLIC = "outputs/dev10/"


def site_inputs(root, region, base, extra, grades, folds):
    """Retain the dev10 folds and paired MRI mask before restricting to BU grades."""
    ref = ff.reference(root, region)
    d = ff.basefit.cohort(base, ref, extra, folds)
    aligned, states, manifest = cs.load_arm(root, region, "site", "fusion", d, ref)
    scores, hashes = cc.load(root, region, ["site"])
    paired = ref.dominant.notna()
    require(
        grades[KEYS + ["kl", "site"]].equals(base[KEYS + ["kl", "site"]])
        and grades.project.equals(ref.project)
        and grades[KEYS].equals(ref[KEYS])
        and (
            region != "whole"
            or ref["size"].equals(grades.positive)
            and ref.dominant.astype("boolean").equals(grades.dominant.astype("boolean"))
        ),
        "Release grades and the paired MRI reference disagree.",
    )
    cohort = grades.copy()
    cohort[ed.FOLDS] = folds
    cohort = cohort.loc[paired].reset_index(drop=True)
    for t in cc.TARGETS:
        cohort[t] = ref.loc[paired, t].to_numpy(bool)
        out = scores[t]["site"]
        require(
            cohort[KEYS + ["site", "kl", "outer"]].equals(
                out[KEYS + ["site", "kl", "outer"]]
            )
            and out.positive.equals(cohort[t])
            and aligned[KEYS + ["outer", "kl"]].equals(out[KEYS + ["outer", "kl"]])
            and np.array_equal(aligned["p_" + t], out.fusion),
            "The held-out image or outcome changed.",
        )
        cohort["p_" + t] = out.fusion
    provenance = {
        "arm": manifest["scores"],
        "scores": hashes["site"],
        "folds": manifest["folds"],
        "reference": manifest["source"],
        "grades": digest(cohort[KEYS + list(ed.EXTRA)].to_csv(index=False).encode()),
    }
    return cohort, states, provenance


def restrict(cohort, states):
    """Use only the originally assigned inner logits for complete training knees."""
    full = cohort[list(ed.EXTRA)].notna().all(axis=1)
    require(
        full.equals(cohort[list(ed.EXTRA)].notna().any(axis=1))
        and cohort.loc[~full, "kl"].le(1).all()
        and not cohort.duplicated(KEYS).any()
        and cohort.outer.equals(cohort.site.map(ed.CODES)),
        "Unexpected missing grades, repeated knee or enrollment holdout.",
    )
    selected = cohort[full].reset_index(drop=True)
    ef.designs(selected, ed.EXTRA)
    reduced = {}
    for i in OUTER:
        book, inner = states[i]
        require(book["fold"] == i, "Changed image fold.")
        audit.check_inner(cohort.assign(scored=True), inner, i)
        keep = full[cohort.outer.ne(i)].to_numpy()
        filtered = inner.loc[keep].reset_index(drop=True)
        audit.check_inner(selected.assign(scored=True), filtered, i)
        reduced[i] = (book, filtered)
    return selected, reduced


def estimate(selected, states, target):
    """Select conventional penalties inside the training sites, then add one logit."""
    require(
        target in cc.TARGETS and selected[target].isin([0, 1]).all(),
        "Unknown MRI outcome.",
    )
    d = selected.assign(positive=selected[target].astype(bool))
    verify(d, d[ed.FOLDS])
    require(d.outer.equals(d.site.map(ed.CODES)), "Site and fold differ.")
    results, models = ef.baseline(d, ed.EXTRA)
    results["fusion"] = d["p_" + target]
    arrays = ef.designs(d, ed.EXTRA)
    for i in OUTER:
        held = d.outer.eq(i)
        record = models[str(i)]
        book, inner = states[i]
        require(book["fold"] == i, "Wrong training fold.")
        audit.check_inner(d.assign(scored=True), inner, i)
        z = uncalibrate(results.loc[held, "fusion"], book["cal"][target])
        train_y = d.loc[~held, "positive"].to_numpy(int)
        for model, design in arrays.items():
            x = design.to_numpy(float)
            name = model + "_fusion"
            baseline = record[model]["fit"]
            train = stack(x[~held], inner[target].to_numpy(float))
            test = stack(x[held], z)
            combined = fit(train, train_y, baseline["alpha"], continuous=3)
            cols = list(design)
            cols.insert(2, "image_logit")
            record[name] = {"fit": combined, "columns": cols}
            results.loc[held, name] = predict(combined, test)
            require(
                np.array_equal(results.loc[held, model], predict(baseline, x[held]))
                and np.isclose(combined["center"][2], inner[target].mean())
                and np.isclose(combined["scale"][2], inner[target].std(ddof=0)),
                "Model replay or training logit mismatch.",
            )
    require(
        all(results[m].between(0, 1).all() for m in MODELS), "Incomplete probabilities."
    )
    return results[ef.KEYS + list(MODELS)], models


def bootstrap(d, draws=DRAWS):
    """Compute paired changes in every participant resample, counting both knees."""
    require(
        draws > 0 and not d.duplicated(KEYS).any() and d.positive.nunique() == 2,
        "Invalid bootstrap cohort.",
    )
    ids, who = np.unique(d.id.to_numpy(), return_inverse=True)
    y = d.positive.to_numpy(int)
    rank = [ranker(y, d[k].to_numpy(), np.zeros(len(d), int)) for k in MODELS]

    def calculate(w):
        values = {m: fn(w) for m, fn in zip(MODELS, rank, strict=True)}
        for a, b in DIFF:
            values[f"{a} minus {b}"] = values[a] - values[b]
        return np.column_stack(list(values.values()))

    point = calculate(np.ones((1, len(d))))[0]
    require(
        np.allclose(
            point[: len(MODELS)],
            [roc_auc_score(y, d[m]) for m in MODELS],
            rtol=0,
            atol=1e-12,
        ),
        "Held-out AUROC check failed.",
    )
    rng = np.random.default_rng(SEED)
    sims = []
    for start in range(0, draws, 128):
        n = min(draws - start, 128)
        indices = rng.integers(len(ids), size=(n, len(ids))) + np.arange(n)[
            :, None
        ] * len(ids)
        weights = np.bincount(indices.ravel(), minlength=n * len(ids)).reshape(
            n, len(ids)
        )
        sims.append(calculate(weights[:, who]))
    a = np.vstack(sims)
    ok = a[np.isfinite(a).all(axis=1)]
    require(len(ok) > 0, "No valid paired resamples.")
    low, high = np.percentile(ok, [2.5, 97.5], axis=0)
    names = [*MODELS, *(f"{a} minus {b}" for a, b in DIFF)]
    return [
        {
            "knees": len(y),
            "people": len(ids),
            "positive": int(y.sum()),
            "positive_people": d.loc[d.positive.astype(bool), "id"].nunique(),
            "metric": k,
            "auroc": point[i],
            "low": low[i],
            "high": high[i],
            "valid_draws": len(ok),
        }
        for i, k in enumerate(names)
    ]


def replay(selected, states, t, raw, parameters):
    """Independently replay the serialized models from column names and coefficients."""
    scores = audit.csv(raw)
    saved = json.loads(parameters)
    cols = KEYS + ["outer", "site", "kl"]
    require(
        scores[cols].equals(selected[cols])
        and scores.positive.equals(selected[t])
        and scores.fusion.equals(selected["p_" + t]),
        "Changed prediction population or image probabilities.",
    )
    design = ef.designs(selected, ed.EXTRA)["E"]
    for i in OUTER:
        held = selected.outer.eq(i)
        x = design.loc[held].copy()
        x["image_logit"] = uncalibrate(
            scores.loc[held, "fusion"], states[i][0]["cal"][t]
        )
        for m in ("B", "E", "B_fusion", "E_fusion"):
            book = saved[str(i)][m]
            state = book["fit"]
            a = x[book["columns"]].to_numpy(float)
            v = (np.where(np.isnan(a), state["median"], a) - state["center"]) / state[
                "scale"
            ]
            z = np.sum(v * state["coef"], axis=1) + state["intercept"]
            require(
                state["alpha"] == saved[str(i)][m.split("_")[0]]["fit"]["alpha"]
                and np.allclose(expit(z), scores.loc[held, m], rtol=1e-11, atol=1e-13),
                "Saved penalty or probability changed.",
            )
    return scores


def report(data):
    table = data.set_index(
        ["region", "target", "metric"], verify_integrity=True
    ).sort_index()
    text = [
        "# Does the image model improve on detailed radiographic grades?",
        "",
        "Secondary complete-case analysis across five held-out OAI enrollment codes. All models in a row use identical test knees. The lateral model uses the lateral tibial and femoral crops. The whole tibiofemoral model uses all four crops.",
        "",
        "**Standard grading (B)** uses age, sex, BMI, KL grade and both joint-space narrowing grades. **Expanded grading (E)** also uses the 12 osteophyte, sclerosis and radiographic cyst grades at the four tibial and femoral locations. The image-only column uses the existing model for each MRI target.",
        "",
        "| MRI area | Outcome | Positive / knees | People | Image only | Standard | Standard + image | Expanded | Expanded + image |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    changes = [
        "",
        "## Paired AUROC changes with 95% intervals",
        "",
        "| MRI area | Outcome | Add detailed grades to standard | Add images to standard | Add images to expanded |",
        "|---|---|---:|---:|---:|",
    ]
    for r, name in NAMES.items():
        for t, outcome in cc.NAMES.items():
            g = table.loc[(r, t), :]
            b = g.loc["B"]
            row = [
                name,
                outcome,
                f"{b.positive:.0f} / {b.knees:,.0f}",
                f"{b.people:,.0f}",
            ]
            row.extend(
                f"{g.loc[m, 'auroc']:.4f}"
                for m in ("fusion", "B", "B_fusion", "E", "E_fusion")
            )
            text.append("| " + " | ".join(row) + " |")
            row = [name, outcome]
            for label in ("E minus B", "B_fusion minus B", "E_fusion minus E"):
                u = g.loc[label]
                row.append(f"{u.auroc:+.4f} ({u.low:+.4f} to {u.high:+.4f})")
            changes.append("| " + " | ".join(row) + " |")
    text += changes + [
        "",
        "## Which knees were included?",
        "",
        "Both outcomes require a known composition-based classification. BML requires a MOAKS size grade of 2 or 3. The BME proxy also requires more than 66% noncystic tissue in the same qualifying subregion. Project 30 contributes only negatives to this comparison.",
        "",
    ]
    for r, name in NAMES.items():
        b = table.loc[r, "size", "B"]
        text.append(
            f"- {name} retained {b.knees:,.0f} of {b.paired_knees:,.0f} eligible knees. All {b.excluded:,.0f} knees lacking the additional grades were KL 0–1."
        )
    text += [
        "",
        "The additional BU grades were selectively recorded and their availability may reflect follow-up. No missing radiographic grade was imputed or coded as zero. The restricted sample differs from the main analysis, so compare models within each row.",
        "",
        "The image models retained their original training sets. Only the conventional and combined logistic models were refitted on complete cases. The original site and patient assignments were preserved. Within each outer training set, three inner folds selected a separate ridge penalty for each benchmark. Each combined model used its corresponding penalty and an image logit from inner held-out predictions. Test predictions used the existing site-held-out image logit.",
        "",
        "Intervals use 2,000 paired participant bootstrap samples with both knees kept together. They condition on fitted models and observed sites, with no adjustment for multiple comparisons. The linked table includes model intervals and additional paired differences.",
        "",
        "[AUROCs and differences](expanded.csv) · [Verified grade fields](../dev05/expanded_fields.csv) · [Grade availability](../dev05/eligibility.md) · [MRI definitions](labels.md)",
        "",
    ]
    return "\n".join(text)


def run(root):
    base = ed.checked_data(root)
    labels = ed.labels(root, base)
    ed.confirm(root, base, labels)
    grades = ed.attach(base, labels, *ed.source_tables(root))
    extra, _ = ff.basefit.extra_knees.checked(root, base)
    folds = ff.basefit.assignments(root, base, "site")
    files, rows = {}, []
    for region in ff.REGIONS:
        cohort, states, metadata = site_inputs(root, region, base, extra, grades, folds)
        d, inner = restrict(cohort, states)
        if region == "whole":
            require(
                (len(d), d.id.nunique(), int(d["size"].sum())) == ed.EXPECTED["matched"]
                and (len(d), d.id.nunique(), int(d.dominant.sum()))
                == ed.EXPECTED["dominant"],
                "The complete whole-knee cohort changed.",
            )
        prefix = PRIVATE + region + "_"
        files[prefix + "folds.csv"] = d[ed.FOLDS].to_csv(index=False).encode()
        metadata["complete_folds"] = digest(files[prefix + "folds.csv"])
        for t in cc.TARGETS:
            p, models = estimate(d, inner, t)
            raw = p.to_csv(index=False).encode()
            saved = json_bytes(models)
            verified = replay(d, inner, t, raw, saved)
            files[prefix + t + ".csv"] = raw
            files[prefix + t + ".json"] = saved
            metadata[t] = {"scores": digest(raw), "models": digest(saved)}
            rows.extend(
                {
                    "region": region,
                    "target": t,
                    "scheme": "site",
                    "paired_knees": len(cohort),
                    "excluded": len(cohort) - len(d),
                    **row,
                }
                for row in bootstrap(verified)
            )
        files[prefix + "sources.json"] = json_bytes(metadata)
        print("Verified restricted site comparisons", region, len(d), flush=True)
    data = pd.DataFrame(rows)
    files[PUBLIC + "expanded.csv"] = data.to_csv(index=False).encode()
    files[PUBLIC + "expanded.md"] = report(data).encode()
    publish(root, files)
    require(
        all(audit.read(root / k) == v for k, v in files.items()), "Changed results."
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
