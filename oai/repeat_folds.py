"""Patient-level repeats on exactly the frozen exploratory acquisition cohort."""

import argparse
import hashlib
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import compare_images as compare
from . import development as clinical
from . import development_folds as grouped
from . import image_cohort as frozen
from .development_folds import INNER, OUTER, SEED, publish, require
from .image_sensitivity import rank_pairs

SEEDS = (SEED, 20261231, 20261341)


def partitions(data, seed):
    folds = data[["id", "side"]].copy()
    folds["outer"] = grouped.allocate(data, len(OUTER), seed)
    for i in OUTER:
        train = data.loc[folds.outer.ne(i)]
        folds[f"inner{i}"] = grouped.allocate(train, len(INNER), seed + i).reindex(
            data.index, fill_value=0
        )
    return folds


def overlap_counts(data, folds):
    """Count shared identities or source keys in each train/holdout comparison."""
    checks = []
    for i in OUTER:
        inside = folds[f"inner{i}"]
        for j in [0, *INNER]:
            validation = inside.eq(j)
            training = ~validation & inside.ne(0)
            shared = {
                k: len(set(data.loc[training, k]).intersection(data.loc[validation, k]))
                for k in grouped.FILM
            }
            people = shared.pop("id")
            checks.append(
                {
                    "outer": i,
                    "inner": j,
                    "participants": people,
                    "source_keys": sum(shared.values()),
                    **shared,
                }
            )
    return pd.DataFrame(checks)


def prepare(root):
    data = grouped.load(root)
    assignments = {}
    balances, audits = [], []
    manifests = []
    for seed in SEEDS:
        folds = partitions(data, seed)
        balance = grouped.verify(data, folds)
        balance.insert(0, "seed", seed)
        balances.append(balance)
        audit = overlap_counts(data, folds)
        audit.insert(0, "seed", seed)
        audits.append(audit)
        raw = folds.to_csv(index=False).encode()
        if seed == SEED:
            require(
                raw == (root / "private/dev01/folds.csv").read_bytes(),
                "Original folds changed.",
            )
        publish(root, {f"private/dev03/s{seed}/folds.csv": raw})
        assignments[seed] = folds
        manifests.append(
            {
                "seed": seed,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "outer_comparisons": len(OUTER),
                "inner_comparisons": len(OUTER) * len(INNER),
                "participant_overlap": int(audit.participants.sum()),
                "source_overlap": int(audit.source_keys.sum()),
            }
        )
        print("Verified and saved grouped partitions for", seed, flush=True)
    publish(
        root,
        {
            "outputs/dev03/repeat_overlap.csv": pd.concat(audits)
            .to_csv(index=False)
            .encode(),
            "outputs/dev03/repeat_balance.csv": pd.concat(balances)
            .to_csv(index=False)
            .encode(),
            "outputs/dev03/repeat_partitions.csv": pd.DataFrame(manifests)
            .to_csv(index=False)
            .encode(),
        },
    )
    return assignments


COLUMNS = [*frozen.KEYS, "B", "C", "D", "call_B", "call_C", "call_D"]


def read_scores(path):
    return pd.read_csv(path, dtype={"id": str}, float_precision="round_trip")


def check_scores(d, out):
    require(
        list(out) == COLUMNS and out[frozen.KEYS].equals(d[frozen.KEYS]),
        "Prediction keys or order changed.",
    )
    for k in "BCD":
        require(
            out[k].between(0, 1, inclusive="neither").all()
            and out["call_" + k].dtype == bool,
            "Invalid probability or decision.",
        )


def original(root, d):
    paths = [root / "private/dev01", root / "private/dev02"]
    b = read_scores(paths[0] / "ab_oof.csv")
    cd = read_scores(paths[1] / "image_oof.csv")
    b_keys = ["id", "side", "outer", "positive"]
    require(
        b[b_keys].equals(d[b_keys]) and cd[frozen.KEYS].equals(d[frozen.KEYS]),
        "Original score keys changed.",
    )
    out = d[frozen.KEYS].copy()
    out[["B", "call_B"]] = b[["B", "call_B"]]
    for m in "CD":
        out[m] = cd[m.lower()]
        out["call_" + m] = out[m].ge(cd[m.lower() + "_threshold"])
    return out[COLUMNS]


def fit_models(d, x, seed):
    files = {}
    out = d[frozen.KEYS].copy()
    out["B"], out["call_B"], log, b_state = clinical.nested(d, "B")
    files["b_fits.json"] = frozen.json_bytes(b_state)
    files["b_selection.csv"] = pd.DataFrame(log).to_csv(index=False).encode()
    book, traces = [], []
    for i in OUTER:
        test = d.outer.eq(i).to_numpy()
        require(
            np.array_equal(test, d[f"inner{i}"].eq(0).to_numpy()),
            "Invalid inner assignment.",
        )
        # Vary only the split seed. Preserve the original fold-dependent initialization,
        # dropout and shuffling seeds, cached augmented views and sorted participant order.
        state, checkpoint, expected, inner = frozen.train(
            d[~test], x[~test], x[test, 0], i, False, "c"
        )
        base, p, q = frozen.score(
            state,
            checkpoint,
            x[test, 0],
            clinical.features(d[test], "B").to_numpy(float),
        )
        require(np.array_equal(base, expected), "Serialized head mismatch.")
        for m, prob in (("C", p), ("D", q)):
            out.loc[test, m] = prob
            out.loc[test, m + "_threshold"] = state[m.lower() + "_threshold"]
        files[f"c_{i}.pt"] = checkpoint
        book.append(state)
        traces.append(inner)
        print("Split", seed, "trained fold", i, flush=True)
    for m in "CD":
        out["call_" + m] = out[m].ge(out[m + "_threshold"])
    files["fits.json"] = frozen.json_bytes(book)
    files["train_oof.csv"] = pd.concat(traces).to_csv(index=False).encode()
    return out[COLUMNS], files


def replay(root, seed, d, x):
    directory = root / f"private/dev03/s{seed}"
    out = read_scores(directory / "frozen.csv")
    check_scores(d, out)
    if seed == SEED:
        b = json.loads((root / "private/dev01/ab_fits.json").read_bytes())["B"]
        model_dir = root / "private/dev02"
        require(original(root, d).equals(out), "Original scores changed.")
    else:
        b = json.loads((directory / "b_fits.json").read_bytes())
        model_dir = directory
    book = [
        v for v in json.loads((model_dir / "fits.json").read_bytes()) if v["arm"] == "c"
    ]
    require(sorted(v["fold"] for v in book) == list(OUTER), "Missing image fits.")
    for state in book:
        i = state["fold"]
        test = d.outer.eq(i).to_numpy()
        transformed = clinical.features(d[test], "B")
        baseline = b[str(i)]
        require(
            list(transformed) == baseline["columns"]
            and state["seed"] == SEED + 100 * i,
            "Model design or training seed changed.",
        )
        design = transformed.to_numpy(float)
        pb = clinical.predict(baseline, design)
        _, pc, pd_ = frozen.score(
            state, (model_dir / f"c_{i}.pt").read_bytes(), x[test, 0], design
        )
        for name, p, cut in (
            ("B", pb, baseline["threshold"]),
            ("C", pc, state["c_threshold"]),
            ("D", pd_, state["d_threshold"]),
        ):
            require(
                np.allclose(p, out.loc[test, name], atol=1e-12, rtol=1e-12)
                and np.array_equal(p >= cut, out.loc[test, "call_" + name]),
                "Replayed probabilities or decisions differ.",
            )
    return out


def run(root, verify=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assignments = prepare(root)
    base = frozen.checked_data(root)
    x = frozen.reload_cache(root, base)
    scores = {}
    for seed, folds in assignments.items():
        grouped.verify(base, folds)
        d = base.copy()
        d[folds.columns] = folds
        require(
            d[frozen.KEYS[:2]].equals(base[frozen.KEYS[:2]]), "Cache order changed."
        )
        prefix = f"private/dev03/s{seed}/"
        if not verify and not (root / prefix / "frozen.csv").exists():
            out, files = (
                (original(root, d), {}) if seed == SEED else fit_models(d, x, seed)
            )
            check_scores(d, out)
            files["frozen.csv"] = out.to_csv(index=False).encode()
            publish(root, {prefix + name: val for name, val in files.items()})
        scores[seed] = replay(root, seed, d, x)
        print("Replayed B, C, D for", seed, flush=True)
    summarize(root, base, scores)
    return base, scores


def comparisons(scores, group, matched=None, draws=clinical.DRAWS):
    """Simultaneous participant draws across all partition seeds and models."""
    first = next(iter(scores.values()))
    keys = ["id", "side", "positive", "kl"]
    require(
        all(first[keys].equals(d[keys]) for d in scores.values()),
        "Mismatched repeat population or order.",
    )
    y = first.positive.to_numpy(int)
    people, pos = np.unique(first.id, return_inverse=True)
    funcs = []
    rows = []
    for seed, sample in scores.items():
        strata = sample[matched].to_numpy() if matched else np.zeros(len(y))
        direct = {m: rank_pairs(y, sample[m].to_numpy(), strata) for m in "BCD"}
        rows.append(
            {
                "group": group,
                "seed": seed,
                "people": len(people),
                "knees": len(y),
                "positive": int(y.sum()),
                **direct,
                "delta": direct["D"] - direct["B"],
            }
        )
        for m in "BD":
            v = sample[m].to_numpy()
            funcs.append(
                compare.matched_auc(y, v, strata)
                if matched
                else clinical.weighted_auc(y, v)
            )

    def delta(counts):
        estimates = np.array([fn(counts) for fn in funcs])
        return estimates[1::2] - estimates[::2]

    expected = np.array([r["delta"] for r in rows])
    require(
        np.allclose(delta(np.ones(len(y))), expected, atol=1e-12, rtol=1e-12),
        "Weighted and direct ranking disagree.",
    )
    rng = np.random.default_rng(SEED)
    samples = np.empty((draws, len(rows)))
    for i in range(draws):
        weights = np.bincount(
            rng.integers(len(people), size=len(people)), minlength=len(people)
        )
        samples[i] = delta(weights[pos])
    samples = samples[np.isfinite(samples).all(axis=1)]
    require(len(samples), "No valid paired resamples.")
    combined = np.column_stack((samples, samples.mean(axis=1)))
    lo, hi = np.percentile(combined, (2.5, 97.5), axis=0)
    common = {k: rows[0][k] for k in ("group", "people", "knees", "positive")}
    means = {k: np.mean([row[k] for row in rows]) for k in ("B", "C", "D", "delta")}
    rows.append({**common, "seed": "mean", **means})
    return [
        {**r, "low": lo[i], "high": hi[i], "valid_draws": len(samples)}
        for i, r in enumerate(rows)
    ]


def between(scores):
    """Contingency table of outer test fold memberships across pairs of repeats."""
    tables = []
    for (a, first), (b, second) in combinations(scores.items(), 2):
        require(
            first[["id", "side"]].equals(second[["id", "side"]]),
            "Unmatched subjects between splits.",
        )
        cross = pd.DataFrame(
            {"id": first.id, "fold_a": first.outer, "fold_b": second.outer}
        )
        counts = cross.groupby(["fold_a", "fold_b"]).agg(
            people=("id", "nunique"), knees=("id", "size")
        )
        require(
            counts.people.sum() == first.id.nunique()
            and counts.knees.sum() == len(first),
            "Subject crossed two folds.",
        )
        tables.append(counts.reset_index().assign(seed_a=a, seed_b=b))
    return pd.concat(tables)


def report(intervals, balance):
    tests = balance[balance.role == "test"]
    lines = [
        "# Sensitivity to the patient split with frozen ConvNeXt-Tiny features",
        "",
        (
            "Exploratory five-fold evaluation repeated on the same 1,752 participants and 2,016 knees. "
            "The original prediction files supplied the first split. For the next two, we changed only "
            "the partition seed, then refit all three models and repeated inner selection and thresholding. "
            "Every fold retained both classes and kept all knees and source films from each person together."
        ),
        "",
        (
            f"The 15 outer test sets contain {tests.people.min()}–{tests.people.max()} people and "
            f"{tests.positive.min()}–{tests.positive.max()} BML-positive knees each. "
            "No participant or source key overlapped training and evaluation across the 15 outer and "
            "45 inner comparisons. The same people contribute to all three estimates."
        ),
        "",
        (
            "B uses clinical features, KL and both joint-space narrowing grades. C uses a BML-only head "
            "on frozen image features. D adds the cross-fitted image score to B. The initialization and "
            "shuffling schedule, augmentation cache and model selection were held fixed. "
            "Reloaded coefficients and checkpoints reproduced every held-out probability and binary decision."
        ),
        "",
        "| Comparison | Split seed | B AUROC | C AUROC | D AUROC | D minus B (95% interval) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    display = [
        "All",
        "Within KL",
        "KL 2",
        "Same test fold",
        "KL 0-2",
        "Symptomatic KL 0-2",
    ]
    for group in display:
        for r in intervals[intervals.group.eq(group)].itertuples():
            lines.append(
                f"| {group} | {r.seed} | {r.B:.4f} | {r.C:.4f} | {r.D:.4f} | "
                f"{r.delta:+.4f} ({r.low:+.4f} to {r.high:+.4f}) |"
            )
    lines.extend(
        [
            "",
            (
                "Within KL limits ranking to positive–negative pairs sharing a grade. Same test fold limits "
                "ranking to pairs evaluated by the same model fit. Each eligible pair contributes equally. "
                "Mean rows average each statistic across the three participant partitions. We used 2,000 "
                "paired participant bootstrap resamples per comparison. Every draw kept both knees, all "
                "models and all three assignments together. Intervals are conditional on the saved predictions "
                "and omit refitting uncertainty. The repeats evaluate split sensitivity within OAI. "
                "Final image eligibility and external validation remain open."
            ),
            "",
            "[Metrics](repeat_metrics.csv) · [Paired comparisons](repeat_intervals.csv) · [Outer folds](repeat_outer.csv)",
            "",
            "[Balance](repeat_balance.csv) · [Overlap checks](repeat_overlap.csv) · [Test membership across seeds](repeat_membership.csv) · [Partition hashes](repeat_partitions.csv)",
            "",
        ]
    )
    return "\n".join(lines)


def summarize(root, base, scores):
    by_group = {}
    for seed, data in scores.items():
        d = data.assign(frequent=base.frequent)
        for name, subset in clinical.groups(d):
            by_group.setdefault(name, {})[seed] = subset
    metrics, outer, intervals = [], [], []
    for group, subsets in by_group.items():
        intervals.extend(comparisons(subsets, group))
        for seed, subset in subsets.items():
            metrics.extend(
                {"group": group, "seed": seed, **compare.metrics(subset, m)}
                for m in "BCD"
            )
    for seed, d in scores.items():
        for i in OUTER:
            sub = d[d.outer.eq(i)]
            outer.extend(
                {"outer": i, "seed": seed, **compare.metrics(sub, m)} for m in "BCD"
            )
    intervals.extend(comparisons(scores, "Within KL", matched="kl"))
    intervals.extend(comparisons(scores, "Same test fold", matched="outer"))
    intervals = pd.DataFrame(intervals)
    original_ci = pd.read_csv(root / "outputs/dev02/intervals.csv")
    reference = original_ci[original_ci.metric.eq("D minus B")].set_index("group")
    for r in intervals[
        intervals.seed.eq(SEED) & intervals.group.ne("Same test fold")
    ].itertuples():
        require(
            np.allclose(
                [r.delta, r.low, r.high],
                reference.loc[r.group, ["auroc", "low", "high"]].to_numpy(float),
                atol=1e-12,
                rtol=1e-12,
            ),
            "Original interval mismatch.",
        )
    tables = {
        "repeat_metrics.csv": pd.DataFrame(metrics),
        "repeat_outer.csv": pd.DataFrame(outer),
        "repeat_intervals.csv": intervals,
        "repeat_membership.csv": between(scores),
    }
    balance = pd.read_csv(root / "outputs/dev03/repeat_balance.csv")
    outputs = {k: v.to_csv(index=False).encode() for k, v in tables.items()}
    outputs["repeat_frozen.md"] = report(intervals, balance).encode()
    paths = [
        "private/dev01/ab_fits.json",
        "private/dev01/ab_oof.csv",
        "private/dev02/image_oof.csv",
        "private/dev02/fits.json",
        "outputs/dev02/training.json",
        "outputs/dev01/run.json",
        "private/baseline04/paired.csv",
        frozen.MANIFEST,
        frozen.CACHE,
    ]
    paths += [f"private/dev02/c_{i}.pt" for i in OUTER]
    for seed in SEEDS:
        parts = ["folds.csv", "frozen.csv"]
        if seed != SEED:
            parts += [
                "b_fits.json",
                "b_selection.csv",
                "fits.json",
                "train_oof.csv",
                *(f"c_{i}.pt" for i in OUTER),
            ]
        paths.extend(f"private/dev03/s{seed}/{p}" for p in parts)
    hashes = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}
    original_hashes = json.loads((root / "outputs/dev02/training.json").read_bytes())[
        "hashes"
    ]
    require(
        all(
            hashes[k] == original_hashes[k] for k in set(hashes) & set(original_hashes)
        ),
        "Original development artifact changed.",
    )
    outputs["repeat_frozen.json"] = frozen.json_bytes(
        {
            "partition_seeds": SEEDS,
            "training_seed": SEED,
            "paired_draws": clinical.DRAWS,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "pandas": pd.__version__,
            "hashes": hashes,
        }
    )
    publish(root, {"outputs/dev03/" + k: v for k, v in outputs.items()})
    print("Reconciled the original intervals and all repeat summaries.", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--folds-only", action="store_true")
    choice.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.folds_only:
            prepare(args.root)
        else:
            run(args.root, args.verify)
