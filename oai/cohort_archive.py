"""Resume retrieval of the approved baseline04 screening subset. No bulk fallback."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from oai.screening_zip import MIB, Remote, Stop, authorized, header, index

RESERVE = 8 * 1024**3
BASE = "baseline04"
RUN = "cohort01"
REMAINING = 1742
WORKERS = 4


def require(ok, message="Local linkage or archive mismatch. No further transfers."):
    if not ok:
        raise Stop(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic(path, data, replace=False):
    # Keep partial files off the final path and never overwrite a raw file.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".oai-part-", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            if replace:
                tmp.replace(path)
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def make_plan(root):
    folder = root / "private" / BASE
    ids = [r["id"] for r in read(folder / "acquisition_ids.csv")]
    pilot = {r["id"] for r in read(folder / "pilot_ids.csv")}
    rows = read(folder / "knee_linkage.csv")
    require(len(ids) == len(set(ids)) == 1752 and len(pilot) == 10 and pilot < set(ids))
    require(all(re.fullmatch(r"[0-9]{7}", k) for k in ids))
    pairs = [
        r
        for r in read(folder / "all_pair_links.csv")
        if r["hold_acquisition"] == "False"
    ]
    key = lambda r: (r["id"], r["side"], r["visit"], r["pa_barcode"])
    require(len(rows) == len(pairs) == len({key(r) for r in rows}) == 2016)
    require({key(r) for r in rows} == {key(r) for r in pairs})
    linked = {}
    for r in rows:
        pid = r["id"]
        code = r["pa_barcode"]
        stamp = date.fromisoformat(r["pa_date"]).strftime("%Y%m%d")
        require(
            r["visit"] == "V00"
            and r["side"] in ("L", "R")
            and re.fullmatch(r"0166[0-9]{8}", code)
        )
        item = linked.setdefault(
            pid, {"code": code, "stamp": stamp, "day": r["pa_date"], "sides": ""}
        )
        require(
            (item["code"], item["stamp"]) == (code, stamp)
            and r["side"] not in item["sides"]
        )
        item["sides"] += r["side"]
    require(
        set(ids) == linked.keys() and len({x["code"] for x in linked.values()}) == 1752
    )
    saved = {}
    with (folder / "pilot_receipts.jsonl").open() as f:
        for line in f:
            receipt = json.loads(line)
            require(saved.setdefault(receipt["source"], receipt) == receipt)
    require(len(saved) == 10)
    candidates = {}
    directory = read(folder / "screening_index.csv")
    require(len(directory) == 9592)
    offsets = sorted(int(r["offset"]) for r in directory)
    bounds = dict(zip(offsets, offsets[1:] + [47443324213 - 906034]))
    for r in directory:
        parts = r["member"].split("/")
        if len(parts) != 5 or parts[1] not in linked or not parts[4].isdigit():
            continue
        _group, pid, stamp, suffix, seq = parts
        meta = linked[pid]
        require(
            seq == "001" and meta["code"] == "0166" + suffix and meta["stamp"] == stamp
        )
        size, compressed, offset, crc = (
            int(r[k]) for k in ("bytes", "compressed", "offset", "crc32")
        )
        require(
            pid not in candidates
            and len(r["member"].encode("ascii")) == 35
            and 0 < compressed < 64 * MIB
            and MIB < size < 64 * MIB
        )
        require(bounds[offset] - offset == 65 + compressed)
        require((pid in pilot) == (r["member"] in saved))
        candidates[pid] = {
            "filename": "",
            "id": pid,
            "pa_barcode": meta["code"],
            "pa_date": meta["day"],
            "pilot": int(pid in pilot),
            "sides": "".join(sorted(meta["sides"])),
            "member": r["member"],
            "offset": offset,
            "compressed": compressed,
            "bytes": size,
            "crc32": crc,
        }
    require(
        candidates.keys() == linked.keys()
        and len({r["offset"] for r in candidates.values()}) == 1752
    )
    # Sorting by archive CRC gives stable review order independent of site, grade and outcome.
    plan = sorted(candidates.values(), key=lambda r: (r["crc32"], r["offset"]))
    count = 0
    for item in plan:
        if item["pilot"]:
            receipt = saved[item["member"]]
            require(re.fullmatch(r"screening_[0-9]{2}\.dcm", receipt["file"]))
            item["filename"] = "pa/" + receipt["file"]
            file = root / "data/raw" / item["filename"]
            require(
                file.is_file()
                and not file.is_symlink()
                and file.stat().st_size == item["bytes"]
            )
            require(hashlib.sha256(file.read_bytes()).hexdigest() == receipt["sha256"])
        else:
            count += 1
            item["filename"] = f"pa_cohort/film_{count:04d}.dcm"
    remaining = [r for r in plan if not r["pilot"]]
    require(
        len(remaining) == REMAINING and sum(len(r["sides"]) for r in remaining) == 2001
    )
    require(
        sum(r["bytes"] for r in remaining) == 29138458504
        and sum(r["compressed"] for r in remaining) == 17479522268
    )
    require(len({r["filename"] for r in plan}) == len(plan))
    return plan


def write_plan(root, plan):
    for sub in (
        "private/cohort01",
        "outputs/cohort01",
        "data/raw/pa_cohort",
        "private/cohort01/receipts",
        "private/cohort01/holds",
    ):
        target = root / sub
        require(not target.is_symlink())
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(target.resolve().is_relative_to(root.resolve()))
    dest = root / "private" / RUN / "plan.csv"
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=plan[0].keys())
    w.writeheader()
    w.writerows(plan)
    data = buf.getvalue().encode()
    if dest.exists():
        require(
            dest.read_bytes() == data,
            "The approved plan has changed. Transfer stopped.",
        )
    else:
        atomic(dest, data)


def unpack(block, r):
    # The inspected P001 ZIP uses 35-byte ASCII paths and no local extra field.
    require(len(block) == 65 + r["compressed"])
    signature, _, flags, method, _, _, crc, nbytes, usize, namelen, extra = (
        struct.unpack_from("<4s5H3I2H", block)
    )
    require(
        signature == b"PK\x03\x04"
        and not flags & 1
        and method == ZIP_DEFLATED
        and namelen == 35
        and not extra
    )
    require(block[30:65] == r["member"].encode("ascii"))
    if not flags & 8:
        require((crc, nbytes, usize) == (r["crc32"], r["compressed"], r["bytes"]))
    obj = zlib.decompressobj(-15)
    raw = obj.decompress(memoryview(block)[65:], r["bytes"] + 1)
    require(obj.eof and not obj.unused_data and not obj.unconsumed_tail)
    require(
        len(raw) == r["bytes"] and zlib.crc32(raw) == r["crc32"],
        "ZIP checksum mismatch.",
    )
    return raw


def locations(root, r):
    name = Path(r["filename"]).name
    require(
        not r["pilot"]
        and re.fullmatch(r"film_[0-9]{4}\.dcm", name)
        and r["filename"] == "pa_cohort/" + name
    )
    base = root / "private" / RUN
    paths = (
        root / "data/raw" / r["filename"],
        base / "holds" / name,
        base / "receipts" / (name + ".json"),
    )
    require(not any(p.is_symlink() for p in paths))
    return paths


def store(root, r, data, existing=False):
    dest, hold, log = locations(root, r)
    require(len(data) == r["bytes"] and zlib.crc32(data) == r["crc32"])
    try:
        tags = header(data, r["id"], r["pa_barcode"])
    except (
        ValueError,
        TypeError,
        AttributeError,
        EOFError,
        IndexError,
        KeyError,
        OSError,
    ):
        tags = {}
    good = all(tags.get(k) for k in ("id", "accession", "xr"))
    chosen = dest if good else hold
    if existing:
        require(chosen.is_file())
    else:
        atomic(chosen, data)
    receipt = {
        "filename": r["filename"],
        "offset": r["offset"],
        "size": len(data),
        "crc32": r["crc32"],
        "sha256": hashlib.sha256(data).hexdigest(),
        "verified_identity": good,
    }
    if log.exists():
        require(
            json.loads(log.read_bytes()) == receipt,
            "Existing file failed receipt verification.",
        )
    else:
        atomic(log, json.dumps(receipt, sort_keys=True).encode())
    return good


def resume(root, rows):
    todo = []
    complete = held = 0
    for r in rows:
        dest, hold, log = locations(root, r)
        if not dest.exists() and not hold.exists():
            require(
                not log.exists(),
                "File missing for existing receipt. Inspect before resuming.",
            )
            todo.append(r)
            continue
        require(dest.exists() != hold.exists())
        file = dest if dest.exists() else hold
        require(file.stat().st_size == r["bytes"])
        if store(root, r, file.read_bytes(), existing=True):
            complete += 1
        else:
            held += 1
    return todo, complete, held


def report(root, total, complete, held, status):
    values = {
        "scope": "remaining screening radiographs",
        "additional_planned": total,
        "verified_additional": complete,
        "on_hold": held,
        "remaining": total - complete - held,
        "pilot_already_verified": 10,
        "verified_including_pilot": complete + 10,
        "status": status,
    }
    atomic(
        root / "outputs" / RUN / "progress.json",
        (json.dumps(values, indent=2) + "\n").encode(),
        True,
    )


def download(root, todo, complete, held, package):
    import requests
    import urllib3

    remote = authorized(root, package, 16 * MIB)
    with ZipFile(remote) as z:
        index(z, root / "private" / BASE)
        require(len(z.infolist()) == 9592)
        members = {m.header_offset: m for m in z.infolist()}
        for r in todo:
            info = members[r["offset"]]
            require(
                not info.is_dir()
                and info.compress_type == ZIP_DEFLATED
                and info.filename == r["member"]
                and info.file_size == r["bytes"]
                and info.compress_size == r["compressed"]
                and info.CRC == r["crc32"]
            )
    print(
        "Verified NIH archive against the frozen plan. Starting selected ranges.",
        flush=True,
    )
    stop = threading.Event()
    budget = sum(65 + r["compressed"] for r in todo) + 1024 * MIB
    lock = threading.Lock()

    def acquire(r):
        nonlocal budget
        size = r["compressed"] + 65
        for retry in range(4):
            if stop.wait(0 if not retry else 2**retry):
                return None
            with lock:
                require(
                    shutil.disk_usage(root).free > RESERVE + WORKERS * 64 * MIB,
                    "Paused to protect free disk space.",
                )
                require(
                    size <= budget,
                    "Retry transfer budget reached. Resume with the same command.",
                )
                budget -= size
            try:
                stream = Remote(remote.size, remote.request, size)
                stream.seek(r["offset"])
                data = unpack(stream.read(size), r)
                return store(root, r, data)
            except (
                requests.RequestException,
                urllib3.exceptions.HTTPError,
                TimeoutError,
                ConnectionError,
                Stop,
            ) as exc:
                if isinstance(exc, Stop) and str(exc) not in {
                    "Short response",
                    "Server did not honor byte range (HTTP 500). Transfer stopped.",
                    "Server did not honor byte range (HTTP 503). Transfer stopped.",
                    "Server did not honor byte range (HTTP 502). Transfer stopped.",
                    "Server did not honor byte range (HTTP 504). Transfer stopped.",
                    "Server did not honor byte range (HTTP 429). Transfer stopped.",
                }:
                    raise
                if retry == 3:
                    raise Stop(
                        "Connection paused. Verified files are safe. Resume with the same command."
                    ) from None
        return None

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(acquire, r) for r in todo]
        try:
            for future in as_completed(futures):
                result = future.result()
                require(result is not None)
                if result:
                    complete += 1
                else:
                    held += 1
                n = complete + held
                if n % 10 == 0 or n == REMAINING or n <= 4 or not result:
                    report(root, REMAINING, complete, held, "downloading")
                if n % 25 == 0 or n == REMAINING or n <= 4 or not result:
                    print(
                        f"Additional films verified {complete}/{REMAINING}, held {held}, free space {shutil.disk_usage(root).free / 1e9:.1f} GB",
                        flush=True,
                    )
                require(
                    held < 5,
                    "Multiple identity exceptions. Review private holds before continuing.",
                )
        finally:
            stop.set()
            for f in futures:
                f.cancel()
    return complete, held


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--package", type=int, required=True)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    plan = make_plan(root)
    write_plan(root, plan)
    rows = [r for r in plan if not r["pilot"]]
    with (root / "private" / RUN / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop("A cohort transfer is already active.") from None
        print(
            "Confirmed 1,752 screening exams for 2,016 knees. Keeping the 10 verified pilot films.",
            flush=True,
        )
        todo, complete, held = resume(root, rows)
        remaining = sum(r["bytes"] for r in todo)
        compressed = sum(r["compressed"] for r in todo)
        free = shutil.disk_usage(root).free
        print(
            f"Still needed {len(todo)} films, {compressed / 1e9:.2f} GB compressed, {remaining / 1e9:.2f} GB stored. Free {free / 1e9:.2f} GB.",
            flush=True,
        )
        report(root, len(rows), complete, held, "ready" if todo else "finished")
        if not todo or not args.fetch:
            return
        require(held < 5, "Review private holds before continuing.")
        require(
            free > remaining + RESERVE + WORKERS * 64 * MIB,
            "Not enough free disk space to retain the safety margin.",
        )
        try:
            complete, held = download(root, todo, complete, held, args.package)
        except BaseException:
            # Include workers that completed during shutdown. On resume each file
            # is independently rechecked before any new transfer.
            receipt_dir = root / "private" / RUN / "receipts"
            held = len(list((root / "private" / RUN / "holds").glob("film_*.dcm")))
            complete = max(0, len(list(receipt_dir.glob("film_*.json"))) - held)
            report(
                root,
                len(rows),
                complete,
                held,
                "paused, rerun to reconcile saved files",
            )
            raise
        report(root, len(rows), complete, held, "finished")
        print(
            f"Completed. Verified {complete + 10}/1752 including pilot, {held} held for review. No image QC decisions were assigned."
        )


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Stop as e:
        print(e)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit("Paused. Rerun the same command to resume.")
    except Exception as e:  # noqa: BLE001 - avoid printing private paths or URLs
        print(
            "Stopped safely.",
            type(e).__name__,
            "Rerun to verify the local files and resume.",
        )
        sys.exit(1)
