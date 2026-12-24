"""Inspect the local NDA Tools manifest without initiating a transfer.

Only make an allowlist when all ten original IDs and their screening barcodes
are unambiguous. Other naming conventions require verified linkage first.
"""

import argparse
import csv
import hashlib
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

from oai.pilot_qc import MAX_MEMBER, targets

REQUIRED = {"download_alias", "nda_s3_url", "file_size", "package_file_id"}


def read_listing(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = [s.lower() for s in reader.fieldnames or []]
        if not REQUIRED.issubset(columns) or len(columns) != len(set(columns)):
            raise ValueError("Unrecognized NDA Tools metadata layout")
        reader.fieldnames = columns
        return list(reader)


def select(rows, by_id):
    if (
        len(by_id) != 10
        or len(set(by_id.values())) != 10
        or not all(
            re.fullmatch(r"[0-9]{7}", pid) and re.fullmatch(r"[0-9]{12}", barcode)
            for pid, barcode in by_id.items()
        )
    ):
        raise ValueError(
            "Expected ten unique pilot participants and screening barcodes"
        )
    pilot_codes = set(by_id.values())
    frequency = {
        key: Counter(r[key].casefold() for r in rows)
        for key in ("download_alias", "nda_s3_url", "package_file_id")
    }
    candidates = defaultdict(list)
    ids_seen, codes_seen = set(), set()
    for row in rows:
        url, alias = row["nda_s3_url"], row["download_alias"]
        path = unquote(alias) + "/" + unquote(urlsplit(url).path)
        numbers = set(re.findall(r"[0-9]+", path))
        ids, codes = by_id.keys() & numbers, pilot_codes & numbers
        ids_seen.update(ids)
        codes_seen.update(codes)
        if not (ids or codes):
            continue
        # Reject ambiguous cross-links, including other seven- or twelve-digit keys.
        if len(ids) != 1 or len(codes) != 1:
            continue
        (pid,) = ids
        if by_id[pid] not in codes or any(
            len(n) in (7, 12) and n not in ids | codes for n in numbers
        ):
            continue
        parsed = urlsplit(url)
        if (
            not url.startswith("s3://")
            or not parsed.netloc
            or not parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username
            or url != url.strip()
            or any(ord(c) < 32 for c in alias + url)
            or not alias
            or "\\" in alias
            or any(p in {"", ".", ".."} for p in alias.split("/"))
            or any(
                counts[row[key].casefold()] != 1 for key, counts in frequency.items()
            )
            or not row["package_file_id"].isdigit()
            or not row["file_size"].isdigit()
            or not 0 < int(row["file_size"]) <= MAX_MEMBER
        ):
            raise ValueError(
                "Matched entry has an unsafe path, duplicate key or invalid size"
            )
        candidates[pid].append(row)
    unique = [
        records[0] for _, records in sorted(candidates.items()) if len(records) == 1
    ]
    stats = {
        "entries": len(rows),
        "pilot_ids_seen": len(ids_seen),
        "pilot_barcodes_seen": len(codes_seen),
        "unique_pairs": len(unique),
        "ambiguous_pairs": sum(len(x) > 1 for x in candidates.values()),
    }
    if len(unique) != len(by_id):
        return stats, []
    stats["selected_bytes"] = sum(int(r["file_size"]) for r in unique)
    return stats, unique


def plan(root, package, baseline, write=False):
    if not baseline.isidentifier() or package <= 0:
        raise ValueError("Invalid name or package number")
    folder = root / "private" / baseline
    _, by_id = targets(folder)
    metadata = (
        root
        / "private/nda/NDA/nda-tools/downloadcmd/packages"
        / str(package)
        / f"package_file_metadata_{package}.txt"
    )
    if not metadata.is_file():
        print("Awaiting the NIH file listing. No download initiated.")
        return False
    rows = read_listing(metadata)
    stats, chosen = select(rows, by_id)
    print(stats)
    if not chosen:
        print("No allowlist produced. Review the actual package layout locally.")
        return False
    if write:
        name = folder / f"pilot_{package}.txt"
        content = "".join(r["nda_s3_url"] + "\n" for r in chosen)
        if name.exists():
            if name.read_text() != content:
                raise ValueError("Existing pilot list differs")
        else:
            with name.open("x") as dest:
                dest.write(content)
            name.chmod(0o600)
        print(
            "Verified ten explicit links. Listing SHA-256",
            hashlib.sha256(metadata.read_bytes()).hexdigest(),
        )
    return True


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", default="baseline04")
    parser.add_argument("--package", type=int, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if not plan(args.root, args.package, args.baseline, args.write):
        raise SystemExit(2)
