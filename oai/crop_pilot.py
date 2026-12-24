"""Exploratory localizer for the fixed 50 reviewed bilateral films. No labels."""

import csv
import logging
import os
import tempfile
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pydicom import dcmread
from pydicom.pixels import apply_modality_lut
from scipy import ndimage as ndi

from .pilot_qc import csv_rows, save_csv

SIZE = 512
FIELD = 140
BASE = Path.home() / "OAI_BML_local"


def selected(root):
    private = root / "private"
    films = {}
    for run, sub in (("pilot02", "pa"), ("review40", "pa_cohort")):
        for row in csv_rows(private / run / "manifest.csv"):
            code = row["review_code"]
            if (
                code in films
                or row["decoded"] != "1"
                or row["source"] != Path(row["source"]).name
            ):
                raise ValueError("Review manifest mismatch")
            films[code] = (root / "data/raw" / sub / row["source"], row)
    if (
        sorted(films) != [f"PA{i:03d}" for i in range(1, 51)]
        or len({r["id"] for _, r in films.values()}) != 50
    ):
        raise ValueError("Expected exactly the first fifty unique films")
    links = defaultdict(dict)
    with (private / "baseline04/knee_linkage.csv").open() as f:
        for r in csv.DictReader(f):
            if (
                r["visit"] != "V00"
                or r["side"] not in ("R", "L")
                or r["side"] in links[r["id"]]
            ):
                raise ValueError("Invalid linkage")
            links[r["id"]][r["side"]] = (r["pa_barcode"], r["pa_date"].replace("-", ""))
    chosen = []
    for code in sorted(films):
        path, r = films[code]
        sides = links[r["id"]]
        if not sides or len(set(sides.values())) != 1:
            raise ValueError("Missing or conflicting link")
        barcode, day = next(iter(sides.values()))
        if barcode != r["pa_barcode"] or not day:
            raise ValueError("Study linkage mismatch")
        chosen.append((path, r, sorted(sides), day))
    if sum(len(s) for _, _, s, _ in chosen) != 63:
        raise ValueError("Unexpected number of linked knees")
    return chosen


def read_film(path, row, day, *, flagged_acquisition=None):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("Unsafe DICOM source")
    ds = dcmread(path, force=True)
    for tag, key in (
        ("PatientID", "id"),
        ("AccessionNumber", "pa_barcode"),
        ("StudyInstanceUID", "study_uid"),
        ("SeriesInstanceUID", "series_uid"),
        ("SOPInstanceUID", "image_uid"),
        ("Rows", "rows"),
        ("Columns", "columns"),
        ("PhotometricInterpretation", "polarity"),
    ):
        if str(ds.get(tag, "")).strip() != row[key] or not row[key]:
            raise ValueError("Manifest mismatch")
    acq = ds.get("AcquisitionDate") or ds.get("AcquisitionDateTime", "")[:8]
    # The exploratory cohort can retain previously documented timestamp conflicts.
    # Require the original discrepancy to persist exactly. Study date is always strict.
    if flagged_acquisition is not None and (
        not acq
        or acq == day
        or acq != flagged_acquisition
        or row.get("acquisition_date") != acq
        or "acquisition_date_mismatch" not in row.get("flags", "").split("|")
    ):
        raise ValueError("Unconfirmed acquisition date discrepancy")
    if ds.StudyDate != day or (acq and acq != day and flagged_acquisition is None):
        raise ValueError("Date mismatch")
    if (
        row["polarity"] not in ("MONOCHROME1", "MONOCHROME2")
        or ds.get("BurnedInAnnotation") == "YES"
    ):
        raise ValueError("Unsupported image")
    sy, sx = map(float, ds.PixelSpacing)
    if not (0.05 <= sx <= 0.4 and 0.05 <= sy <= 0.4):
        raise ValueError("Unavailable or unsupported pixel spacing")
    raw = ds.pixel_array
    if (ds.get("RescaleSlope") is None) != (ds.get("RescaleIntercept") is None):
        raise ValueError("Partial rescale transform")
    transformed = (
        apply_modality_lut(raw, ds)
        if ds.get("ModalityLUTSequence") or ds.get("RescaleSlope") is not None
        else raw
    )
    pixels = np.asarray(transformed, dtype=np.float32)
    if row["polarity"] == "MONOCHROME1":
        pixels *= -1
    if "PixelPaddingValue" in ds:
        a = ds.PixelPaddingValue
        b = ds.get("PixelPaddingRangeLimit", a)
        pixels[(raw >= min(a, b)) & (raw <= max(a, b))] = np.nan
    return pixels, sy, sx


def overview(pixels, sy, sx):
    """Approximately 1 mm per sample to keep search windows physical."""
    h, w = pixels.shape
    lo, hi = np.nanpercentile(
        pixels[h // 5 : 4 * h // 5 : 6, w // 10 : 9 * w // 10 : 6], [2, 98]
    )
    if not hi > lo:
        raise ValueError("No contrast")
    pixels[np.isnan(pixels)] = lo
    with Image.fromarray(pixels) as im:
        a = np.asarray(im.resize((round(w * sx), round(h * sy)), Image.Resampling.BOX))
    return np.clip((a - lo) / (hi - lo), 0, 1)


def centers(a):
    h, w = a.shape
    # Broad, sustained bone contrast versus flanking soft tissue.
    band = a[round(h * 0.34) : round(h * 0.66)]
    profile = ndi.gaussian_filter1d(np.median(band, axis=0), 3)
    local = ndi.uniform_filter1d(profile, 51)
    skirt = ndi.uniform_filter1d(profile, 15)
    x = np.arange(w)
    score = local - 0.35 * (np.roll(skirt, 50) + np.roll(skirt, -50))
    smooth = ndi.gaussian_filter(a, (1, 1.7))
    # Positive response for a narrow dark joint space with bright margins above and below.
    trough = (
        sum(
            (np.roll(smooth, k, 0) + np.roll(smooth, -k, 0)) * 0.5 - smooth
            for k in (4, 6, 8)
        )
        / 3
    )
    found = []
    for side, frac in (("R", 0.29), ("L", 0.71)):
        xx = x[
            (x >= max(71, round((frac - 0.14) * w)))
            & (x <= min(w - 72, round((frac + 0.14) * w)))
        ]
        if not len(xx):
            raise ValueError("Short bilateral field")
        cx = int(xx[np.argmax(score[xx] - 0.035 * ((xx - frac * w) / 40) ** 2)])
        lines = []
        for direction in (-1, 1):
            strip = trough[:, cx + direction * np.arange(6, 34)]
            lines.append(np.mean(np.clip(strip, -0.15, 0.3), axis=1))
        # Permit a modest difference in joint height across the two compartments.
        f, g = [ndi.gaussian_filter1d(v, 1.4) for v in lines]
        joint = (f + g + ndi.maximum_filter1d(f, 11) + ndi.maximum_filter1d(g, 11)) / 4
        yy = np.arange(max(71, round(h * 0.31)), min(h - 71, round(h * 0.69)))
        if not len(yy):
            raise ValueError("Short vertical field")
        cy = int(yy[np.argmax(joint[yy] - 0.015 * ((yy - h * 0.5) / 45) ** 2)])
        flags = []
        if joint[cy] < 0.025 or min(max(v[cy - 6 : cy + 7]) for v in (f, g)) < 0.01:
            flags.append("weak_joint_line")
        other = yy[np.abs(yy - cy) > 14]
        if len(other) and joint[other].max() >= joint[cy] * 0.93:
            flags.append("ambiguous_joint_line")
        if abs(cy - h * 0.5) > 0.14 * h or abs(cx - w * frac) > 0.1 * w:
            flags.append("off_center")
        if cx in (xx[0], xx[-1]) or cy in (yy[0], yy[-1]):
            flags.append("search_boundary")
        if score[cx] < 0.10:
            flags.append("weak_bone_profile")
        found.append((side, cx, cy, float(joint[cy]), flags))
    if abs(found[0][2] - found[1][2]) > 24:
        for _, _, _, _, flags in found:
            flags.append("discordant_heights")
    return found


def crop(pixels, sy, sx, cx, cy, side):
    # Pixel coordinates remain in source order until the patient side is established.
    x, y = (cx + 0.5) / sx, (cy + 0.5) / sy
    x0, x1 = round(x - 70 / sx), round(x + 70 / sx)
    y0, y1 = round(y - 70 / sy), round(y + 70 / sy)
    if min(x0, y0) < 0 or x1 > pixels.shape[1] or y1 > pixels.shape[0]:
        raise ValueError("Incomplete field")
    with Image.fromarray(pixels[y0:y1, x0:x1]) as im:
        a = np.asarray(im.resize((SIZE, SIZE), Image.Resampling.LANCZOS))
    lo, hi = np.percentile(a[55:-55, 55:-55], [0.5, 99.5])
    if not hi > lo:
        raise ValueError("Flat field")
    out = np.rint(255 * np.clip((a - lo) / (hi - lo), 0, 1)).astype("uint8")
    # Suppress corners and outer border without selecting on pathology.
    yy, xx = np.ogrid[:SIZE, :SIZE]
    radius = np.hypot(yy - 255.5, xx - 255.5) * FIELD / SIZE
    out[radius >= 69] = 0
    flags = []
    if np.mean((out == 255) & (radius > 53)) > 0.004:
        flags.append("bright_periphery")
    if side == "L":
        out = np.fliplr(out)
    return Image.fromarray(out), (x0, y0, x1, y1), flags


def process(path, r, sides, day, dest, *, flagged_acquisition=None):
    pixels, sy, sx = read_film(path, r, day, flagged_acquisition=flagged_acquisition)
    points = centers(overview(pixels, sy, sx))
    records = []
    for side, cx, cy, strength, flags in points:
        if side not in sides:
            continue
        image, box, extra = crop(pixels, sy, sx, cx, cy, side)
        code = r["review_code"]
        name = f"{code}_{side}.png"
        with image:
            image.save(dest / name, compress_level=2)
        (dest / name).chmod(0o600)
        records.append(
            {
                "id": r["id"],
                "side": side,
                "review_code": code,
                "path": "crops/" + name,
                "flags": "|".join(flags + extra),
                "row_mm": sy,
                "column_mm": sx,
                "x0": box[0],
                "y0": box[1],
                "x1": box[2],
                "y1": box[3],
                "flipped": int(side == "L"),
                "joint_response": round(strength, 5),
            }
        )
    return records


def run(root):
    private = root / "private/dev01"
    out = root / "outputs/dev01"
    private.mkdir(mode=0o700, exist_ok=True)
    out.mkdir(mode=0o700, exist_ok=True)
    targets = (private / "crops", private / "crop_index.csv", out / "crops.md")
    if (
        private.is_symlink()
        or out.is_symlink()
        or any(p.exists() or p.is_symlink() for p in targets)
    ):
        raise ValueError("Preserve the existing pilot")
    films = selected(root)
    records = []
    with tempfile.TemporaryDirectory(dir=private) as tmp:
        stage = Path(tmp)
        crops = stage / "crops"
        crops.mkdir(mode=0o700)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for args in films:
                try:
                    records.extend(process(*args, crops))
                except Exception:  # noqa: BLE001 - suppress private file and DICOM information
                    raise ValueError(
                        "Check selected source, spacing or crop geometry privately"
                    ) from None
        if len(records) != 63:
            raise ValueError("Incomplete selection")
        save_csv(stage / "crop_index.csv", list(records[0]), records)
        counts = Counter(f for r in records for f in r["flags"].split("|") if f)
        flagged = sum(bool(r["flags"]) for r in records)
        summary = (
            "# Exploratory knee localization\n\n"
            f"50 reviewed films, 63 linked study knees, {flagged} crops flagged by the heuristic. "
            "No outcome or grading data were used. No visual crop decisions were made.\n\n"
            "Source DICOM polarity and modality transforms precede a bilateral bone-profile search. "
            "The localizer scores a dark horizontal gap between brighter margins in both compartments. "
            "The nominal 140 mm square uses DICOM PixelSpacing without magnification correction. "
            "Absent or jointly blank slope and intercept tags use stored values. All study dates were matched. Acquisition dates were checked when present. No spacing was imputed. The images are resized to 512 × 512 with central percentile contrast scaling. "
            "Corners and the outer rim beyond a 69 mm radius are masked. "
            "Patient right is displayed on the original left. Patient left crops are reflected so medial is on the right.\n\n"
            "Warnings overlap. Inspect all crops against originals before accepting localization, "
            "including side, joint margins, residual markers, clipping and hardware. "
            "A blank warning field does not certify image quality.\n\n"
            "| Warning | Knees |\n|---|---:|\n"
            + "".join(f"| {k} | {v} |\n" for k, v in sorted(counts.items()))
        )
        (stage / "crops.md").write_text(summary)
        (stage / "crops.md").chmod(0o600)
        for path in targets:
            (stage / path.name).rename(path)
    return {
        "films": len(films),
        "knees": len(records),
        "flagged": flagged,
        "warnings": dict(counts),
    }


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    print(run(BASE))
