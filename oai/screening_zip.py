"""Read a bounded subset of the NIH OAIScreeningImages ZIP via the NIH client's authorized URL.
No credential, URL, archive path or ID is printed. Never fall back to a whole-object GET.
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import re
import sys
import threading
import time
import warnings
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

MIB = 1024**2


class Stop(Exception):
    """Only constant, safe messages and aggregate counts belong here."""


class Remote(io.RawIOBase):
    def __init__(self, size, request, limit):
        super().__init__()
        self.size, self.request, self.limit = size, request, limit
        self.position, self.used, self.calls = 0, 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        pos = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        if pos < 0:
            raise OSError("Negative position")
        self.position = pos
        return pos

    def read(self, size=-1):
        remain = max(0, self.size - self.position)
        n = remain if size is None or size < 0 else min(size, remain)
        if not n:
            return b""
        if n > 64 * MIB or self.used + n > self.limit or self.calls >= 150:
            raise Stop("Range limit reached. No whole-archive retrieval.")
        start = self.position
        end = start + n - 1
        self.calls += 1
        self.used += n
        with self.request(start, end) as response:
            if response.status_code != 206:
                raise Stop(
                    f"Server did not honor byte range (HTTP {response.status_code}). Transfer stopped."
                )
            if (
                response.headers.get("Content-Range")
                != f"bytes {start}-{end}/{self.size}"
                or response.headers.get("Content-Length") != str(n)
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise Stop("Unexpected range headers")
            data = response.raw.read(n)
            if len(data) != n:
                raise Stop("Short response")
        self.position += n
        return data


def authorized(root, package, limit):
    # NDA Tools locates the user configuration created by the local --verify launcher.
    home = root / "private/nda"
    folder = home / "NDA/nda-tools/downloadcmd/packages" / str(package)
    os.environ["HOME"] = str(home)
    metadata = folder / f"package_file_metadata_{package}.txt"
    with metadata.open(encoding="utf-8-sig", newline="") as f:
        rows = [{k.lower(): v for k, v in row.items()} for row in csv.DictReader(f)]
    archive = [row for row in rows if row["download_alias"] == "results/P001.zip"]
    if len(archive) != 1 or int(archive[0]["file_size"]) != 47443324213:
        raise Stop("Unexpected package layout or changed release")
    file_id = int(archive[0]["package_file_id"])
    # Let the unmodified client handle authentication and temporary access in memory.
    import NDATools
    import requests
    from NDATools.clientscripts import downloadcmd

    if NDATools.__version__ != "0.7.0":
        raise Stop("Review NDA Tools version")
    saved = sys.argv
    try:
        sys.argv = [
            "downloadcmd",
            "-dp",
            str(package),
            "--verify",
            "-d",
            str(root / "data/raw/pa"),
        ]
        args = downloadcmd.parse_args()
    finally:
        sys.argv = saved
    print("NDA Tools will use the system keyring or prompt for your NDA account.")
    if sys.stdin.isatty():
        logging.basicConfig(level=logging.WARNING)
        config = NDATools.create_configuration(args)
    else:
        # The NIH client retries getpass indefinitely without a TTY. Leave sign-in
        # to the user's Terminal if NDA Tools cannot use a saved login.
        class LoginNeeded(logging.Handler):
            def emit(self, record):
                if (
                    "no password found in keyring" in record.msg
                    or "could not retrieve password" in record.msg
                ):
                    raise SystemExit("NDA Tools requires a local Terminal sign-in.")

        log = logging.getLogger("NDATools")
        log.setLevel(logging.DEBUG)
        log.propagate = False
        log.addHandler(LoginNeeded())
        config = NDATools.create_configuration(args)
    logging.disable(logging.CRITICAL)
    client = downloadcmd.Download(config, args)
    info = client.get_package_info()
    if info["description"] != "OAIScreeningImages":
        raise Stop("Unexpected NIH package")
    print("NIH sign-in successful. Checking screening ZIP directory only.")
    # A long, authorized series transfer can outlast one short-lived URL.
    # Renew through the same NIH client. Never persist or print URLs.
    guard = threading.Lock()
    local = threading.local()
    current = None
    issued = 0.0

    def link():
        nonlocal issued, current
        with guard:
            if current is None or time.monotonic() - issued >= 2700:
                url = client.get_presigned_urls([file_id])[file_id]
                parts = urlsplit(url)
                if (
                    parts.scheme != "https"
                    or not parts.hostname
                    or not parts.hostname.endswith(".amazonaws.com")
                ):
                    raise Stop("Unexpected storage provider")
                current = url
                issued = time.monotonic()
            return current

    def request(start, end):
        nonlocal current
        if not hasattr(local, "session"):
            local.session = requests.Session()
        for attempt in range(2):
            url = link()
            response = local.session.get(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                },
                allow_redirects=False,
                timeout=(15, 60),
                stream=True,
            )
            if (
                response.status_code != 403
                or attempt
                or time.monotonic() - issued < 300
            ):
                return response
            response.close()
            with guard:
                if current == url:
                    current = None

    return Remote(int(archive[0]["file_size"]), request, limit)


def expected(root, baseline):
    def rows(name):
        with (root / "private" / baseline / name).open(
            encoding="utf-8-sig", newline=""
        ) as f:
            return list(csv.DictReader(f))

    ids = [r["id"] for r in rows("pilot_ids.csv")]
    if (
        len(ids) != 10
        or len(set(ids)) != 10
        or not all(re.fullmatch(r"\d{7}", x) for x in ids)
    ):
        raise Stop("Unexpected pilot participants")
    codes = {}
    for row in rows("knee_linkage.csv"):
        pid, code = row["id"], row["pa_barcode"]
        if pid not in ids:
            continue
        stamp = date.fromisoformat(row["pa_date"]).strftime("%Y%m%d")
        if (
            row["visit"] != "V00"
            or not re.fullmatch(r"0166[0-9]{8}", code)
            or codes.setdefault(pid, (code, stamp)) != (code, stamp)
        ):
            raise Stop("Unexpected pilot linkage")
    if len(codes) != 10 or len({code for code, _ in codes.values()}) != 10:
        raise Stop("Ten unique paired exams required")
    return codes


def pick(z, pilot):
    # In P001.zip every original has a sibling JPEG. Some previews are over
    # 64 KiB, so byte size cannot identify the full-resolution member.
    choices = {pid: [] for pid in pilot}
    for member in z.infolist():
        fields = member.filename.split("/")
        if len(fields) != 5 or not re.fullmatch(r"[0-9]{3}", fields[4]):
            continue
        group, pid, stamp, folder, number = fields
        if not group or group.startswith(".") or pid not in pilot:
            continue
        code, expected_stamp = pilot[pid]
        if stamp != expected_stamp or code != "0166" + folder:
            continue
        if (
            number != "001"
            or not 64 * 1024 <= member.file_size <= 64 * MIB
            or not 0 < member.compress_size <= 64 * MIB
        ):
            raise Stop("Unexpected series member or size. No images retrieved.")
        choices[pid].append(member)
    print(
        "Unique full-resolution matches by participant, screening date and barcode suffix",
        sum(len(v) == 1 for v in choices.values()),
        "of 10",
    )
    if len(choices) != 10 or any(len(v) != 1 for v in choices.values()):
        raise Stop("Review the saved private archive index. No images retrieved.")
    items = [(pid, pilot[pid][0], choices[pid][0]) for pid in pilot]
    size = sum(m.compress_size for _, _, m in items)
    if len({m.header_offset for _, _, m in items}) != 10 or size > 300 * MIB:
        raise Stop("Duplicate targets or unexpected pilot size")
    print("Compressed image bytes", size)
    return items


def offline(private, pilot):
    from types import SimpleNamespace

    with (private / "screening_index.csv").open(newline="") as f:
        entries = [
            SimpleNamespace(
                filename=r["member"],
                header_offset=int(r["offset"]),
                file_size=int(r["bytes"]),
                compress_size=int(r["compressed"]),
            )
            for r in csv.DictReader(f)
        ]
    return pick(SimpleNamespace(infolist=lambda: entries), pilot)


def header(data, pid, code):
    import pydicom

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = pydicom.dcmread(io.BytesIO(data), force=True, stop_before_pixels=True)

        def tag(name):
            return " ".join(str(ds.get(name, "")).strip().upper().split())

        return {
            "id": tag("PatientID") == pid,
            "accession": tag("AccessionNumber") == code,
            "xr": tag("Modality") in {"CR", "DX", "RG"},
            "series": tag("SeriesDescription") == "BILATERAL PA FIXED FLEXION KNEE",
            "study": tag("StudyDescription") == "OAI^XRAY^SCREENING VISIT^KNEE",
            "view_pa": tag("ViewPosition") == "PA",
            "screening": tag("ClinicalTrialTimePointID") == "P01",
        }


def fetch(z, pilot, root, baseline):
    targets = pick(z, pilot)
    raw = root / "data/raw/pa"
    raw.mkdir(mode=0o700, parents=True, exist_ok=True)
    private = root / "private" / baseline
    for i, (pid, code, m) in enumerate(targets, 1):
        name = f"screening_{i:02d}.dcm"
        dest = raw / name
        if dest.is_symlink():
            raise Stop("Unexpected link in pilot destination")
        if dest.exists():
            import zlib

            if (
                dest.stat().st_size != m.file_size
                or zlib.crc32(dest.read_bytes()) != m.CRC
            ):
                raise Stop("Existing local file differs from the archive")
            data = dest.read_bytes()
        else:
            data = z.read(m)  # zipfile checks CRC
        if len(data) != m.file_size:
            raise Stop("Image size mismatch")
        status = header(data, pid, code)
        if not (status["id"] and status["accession"] and status["xr"]):
            with (private / "pilot_unresolved.bin").open("xb") as held:
                held.write(data)
            print("Header checks", status)
            raise Stop("Stopped for local review of an unexpected DICOM header.")
        if not (
            status["series"]
            or (status["view_pa"] and (status["screening"] or status["study"]))
        ):
            print("Projection needs visual verification. No QC status assigned.")
        if not dest.exists():
            with dest.open("xb") as target:
                target.write(data)
        with (private / "pilot_receipts.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    {
                        "source": m.filename,
                        "file": name,
                        "compressed": m.compress_size,
                        "original": m.file_size,
                        "crc": m.CRC,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "header": status,
                    }
                )
                + "\n"
            )
        print("Matched and CRC-checked screening films", i, "of 10", flush=True)


def index(z, private):
    # Record only paths and ZIP properties. No URLs, user authentication or clinical scores.
    path = private / "screening_index.csv"
    with io.StringIO(newline="") as buf:
        out = csv.writer(buf)
        out.writerow(["member", "crc32", "bytes", "compressed", "offset"])
        for m in z.infolist():
            if not m.is_dir():
                out.writerow(
                    [m.filename, m.CRC, m.file_size, m.compress_size, m.header_offset]
                )
        data = buf.getvalue().encode()
    if path.exists():
        if path.read_bytes() != data:
            raise Stop("Directory differs from existing index")
    else:
        with path.open("xb") as file:
            file.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--package", type=int, required=True)
    p.add_argument("--baseline", default="baseline04")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--fetch", action="store_true")
    modes.add_argument("--offline", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    if not args.baseline.isidentifier() or args.package <= 0:
        raise Stop("Invalid arguments")
    pilot = expected(root, args.baseline)
    private = root / "private" / args.baseline
    if args.offline or (args.fetch and (private / "screening_index.csv").exists()):
        offline(private, pilot)
    if args.offline:
        return
    remote = authorized(root, args.package, 16 * MIB)
    with ZipFile(remote) as z:
        index(z, root / "private" / args.baseline)
        print("Verified ZIP index entries", len(z.infolist()))
        if args.fetch:
            remote.limit = 320 * MIB
            fetch(z, pilot, root, args.baseline)
    print("Range bytes", remote.used, "requests", remote.calls)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Stop as e:
        print(e)
        sys.exit(1)
    except Exception as e:  # noqa: BLE001 - suppress URLs and personal data in errors
        import traceback

        print(
            "Stopped",
            type(e).__name__,
            "at",
            [
                (Path(f.filename).name, f.lineno)
                for f in traceback.extract_tb(e.__traceback__)[-5:]
            ],
        )
        sys.exit(1)
