"""Read-only discovery and strict parsing. Never extract archive paths to disk."""

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

from inventory import norm, stems

SOURCE = dict(zip(stems, ["mri", "xr", "clinical", "people", "mri"]))
SOURCE.update(
    MeasInventory="inventory",
    SubjectChar00="risk",
    MeasuInventory="inventory",
    Xray00="pa",
    MRI00="mrmeta",
    kMRI_POMA_IncOA_MOAKS_BICL="mri",
    kMRI_POMA_TKR_MOAKS_BICL="mri",
)
FIELDS = Path(__file__).resolve().parents[1] / "docs" / "fields.csv"
with FIELDS.open() as f:
    QUERY = {}
    for row in csv.DictReader(f):
        QUERY.setdefault(row["file"], {})[row["internal_field"]] = row["raw_name"]
        SOURCE[row["file"]] = row["role"]
TEXT = {".txt", ".csv", ".tsv", ".dat"}
SAS = {".sas7bdat", ".xpt"}
DELIMS = {"pipe": "|", "tab": "\t", "comma": ",", "semicolon": ";"}
MAX_BYTES = 512 * 1024**2


@dataclass
class Member:
    name: str
    path: Path
    index: int | None
    size: int
    stem: str

    def read(self):
        if self.size > MAX_BYTES:
            raise ValueError("Check input size before parsing this member")
        if self.index is None:
            return self.path.read_bytes()
        with ZipFile(self.path) as z:
            return z.read(z.infolist()[self.index])


def discover(root):
    if not root.is_dir():
        raise ValueError("Raw directory unavailable")
    files, warnings = [], []
    known = {norm(name): name for name in SOURCE}

    def collect(name, path, size, index=None):
        p = Path(name.split("!")[-1])
        if p.suffix.lower() not in TEXT | SAS or p.name.startswith("._"):
            return
        stem = known.get(norm(p.stem))
        if stem:
            files.append(Member(name, path, index, size, stem))
        else:
            warnings.append("Unrecognized table stem")

    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        name = str(path.relative_to(root))
        if path.suffix.lower() == ".zip":
            try:
                with ZipFile(path) as z:
                    for i, info in enumerate(z.infolist()):
                        if info.filename.lower().endswith(".zip"):
                            warnings.append("Nested archive needs inspection")
                        collect(name + "!" + info.filename, path, info.file_size, i)
            except (BadZipFile, OSError):
                warnings.append("Unreadable ZIP")
        else:
            collect(name, path, path.stat().st_size)
    return files, warnings


def parse(data, suffix, options=None, preview=False):
    """Read a header or an explicitly reviewed NDA two-line layout."""
    options = options or {}
    if suffix in SAS:
        import pyreadstat

        if suffix == ".sas7bdat":
            df, _ = pyreadstat.read_sas7bdat(
                io.BytesIO(data), user_missing=True, metadataonly=preview
            )
        else:
            df, _ = pyreadstat.read_xport(io.BytesIO(data), metadataonly=preview)
        return df, suffix[1:]
    body = data.decode(options.get("encoding", "utf-8-sig"))
    if "\x00" in body:
        raise ValueError("Unexpected binary data")
    stream = io.StringIO(body, newline="")
    preamble = options.get("preamble")
    if preamble and stream.readline().rstrip("\r\n") != preamble:
        raise ValueError("Unexpected structure preamble")
    first = stream.readline()
    stream.seek(0)
    if preamble:
        stream.readline()
    delim = options.get("delimiter")
    if not delim:
        candidates = [k for k, d in DELIMS.items() if d in first]
        if len(candidates) != 1:
            raise ValueError("Review delimiter and preamble")
        delim = candidates[0]
    rows = csv.reader(stream, delimiter=DELIMS[delim], strict=True)
    header = [c.strip() for c in next(rows, [])]
    if (
        len(header) < 2
        or len({c.casefold() for c in header}) != len(header)
        or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", c) for c in header)
    ):
        raise ValueError("Invalid or ambiguous header")
    if preview:
        return pd.DataFrame(columns=header), delim
    if options.get("description_row"):
        desc = next(rows, [])
        if (
            len(desc) != len(header)
            or desc[header.index(options["columns"]["id"])] != options["id_description"]
        ):
            raise ValueError("Unconfirmed description row")
    records = []
    for row in rows:
        if not row:
            continue
        if len(row) != len(header) or row == header:
            raise ValueError("Inconsistent row width or repeated header")
        records.append(row)
    return pd.DataFrame(records, columns=header), delim


# The native MRI release is newer than the ASCII release. Do not append them.
TABLES = {
    "mri": ("kMRI_SQ_MOAKS_BICL00", ".sas7bdat"),
    "xr": ("kXR_SQ_BU00", ".sas7bdat"),
    "clinical": ("AllClinical00", ".txt"),
    "people": ("Enrollees", ".txt"),
    "inventory": ("MeasInventory", ".csv"),
    "pa": ("Xray00", ".txt"),
    "mrmeta": ("MRI00", ".txt"),
}


def load_release(root, private, out):
    import json

    members, warnings = discover(root)
    fields = pd.concat(
        [
            pd.read_csv(
                FIELDS.with_name(f"release_{n}.csv"), dtype=str, keep_default_na=False
            )
            for n in ("mri", "xray", "clinical")
        ],
        ignore_index=True,
    )
    frames, manifest, catalog = {}, [], []
    for src in members:
        catalog.append({"member": src.name, "bytes": src.size, "stem": src.stem})
    (private / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    for role, (stem, suffix) in TABLES.items():
        candidates = [
            src
            for src in members
            if src.stem == stem and src.name.lower().endswith(suffix)
        ]
        if not candidates:
            continue
        if len(candidates) != 1:
            raise ValueError(
                f"Multiple candidates for {role}. Isolate one reviewed release"
            )
        src, spec = (
            candidates[0],
            fields.loc[fields.role.eq(role) & fields.raw_name.ne("")],
        )
        if spec.empty or set(spec.file.str.lower()) != {stem.lower()}:
            raise ValueError(f"Check dictionary for {role}")
        raw = src.read()
        df, fmt = parse(raw, suffix, {"encoding": "cp1252"})
        rename = dict(zip(spec.raw_name, spec.internal_field))
        if (
            set(rename) - set(df)
            or len(rename) != len(spec)
            or spec.internal_field.duplicated().any()
        ):
            raise ValueError(f"{role} header mismatch")
        d = df[list(rename)].rename(columns=rename).copy()
        for key in d.select_dtypes("object"):
            d[key] = d[key].map(lambda x: x.strip() if isinstance(x, str) else x)
        if (
            d.empty
            or set(d.version.astype(str)) != set(spec.release)
            or spec.release.nunique() != 1
        ):
            raise ValueError(f"Unexpected {role} version, review release documents")
        if not d.id.str.fullmatch(r"\d{7}").fillna(False).all():
            raise ValueError(f"Invalid ID in {role}")
        d.insert(0, "record", range(1, len(d) + 1))
        manifest.append(
            {
                "role": role,
                "table": stem,
                "release": spec.release.iloc[0],
                "format": fmt,
                "rows": len(df),
                "columns": len(df.columns),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        # Restrict staging to the reviewed variables. Keep all coded reasons unchanged.
        d.to_csv(private / f"{role}_source.csv", index=False)
        frames[role] = d.drop(columns="version")
    pd.DataFrame(
        manifest,
        columns=["role", "table", "release", "format", "rows", "columns", "sha256"],
    ).to_csv(out / "inputs.csv", index=False)
    fields[fields.role.isin(frames)].to_csv(out / "mapping.csv", index=False)
    return frames, warnings
