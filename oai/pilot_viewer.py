"""Generate an offline, outcome-blinded screening image review page."""

import argparse
import json
import os
import re
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from pydicom import dcmread

from .pilot_qc import csv_rows, display_values, safe_name


def display_png(ds):
    """Preserve every pixel location. Map grayscale to the full 16-bit display range."""
    if (
        ds.PhotometricInterpretation not in {"MONOCHROME1", "MONOCHROME2"}
        or int(ds.get("NumberOfFrames", 1)) != 1
        or int(ds.SamplesPerPixel) != 1
        or int(ds.Rows) * int(ds.Columns) > 50_000_000
        or str(ds.get("BurnedInAnnotation", "")).strip().upper() == "YES"
    ):
        raise ValueError("Review source image before rendering")
    raw = ds.pixel_array
    if raw.shape != (ds.Rows, ds.Columns):
        raise ValueError("Invalid dimensions")
    pixels = np.array(display_values(raw, ds), dtype=np.float32, copy=True)
    valid = np.isfinite(pixels)
    if "PixelPaddingValue" in ds:
        a = ds.PixelPaddingValue
        b = ds.get("PixelPaddingRangeLimit", a)
        valid &= (raw < min(a, b)) | (raw > max(a, b))
    lo = pixels.min(where=valid, initial=np.inf)
    hi = pixels.max(where=valid, initial=-np.inf)
    if hi <= lo:
        raise ValueError("No valid grayscale range")
    pixels -= lo
    pixels *= 65535.0 / (hi - lo)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        np.subtract(65535, pixels, out=pixels)
    pixels[~valid] = 0
    return Image.fromarray(np.rint(pixels).astype("uint16"))


def render(folder, row, dest, *, ap_tagged=False):
    name = row["source"]
    path = folder / name
    if (
        not safe_name(name)
        or path.suffix.lower() != ".dcm"
        or path.is_symlink()
        or not path.resolve().is_relative_to(folder.resolve())
    ):
        raise ValueError("Invalid source")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = dcmread(path, force=True)
        if ap_tagged and str(ds.get("ViewPosition", "")).strip().upper() != "AP":
            raise ValueError("Changed projection tag")
        # Detect stale manifests and replacement of any selected original.
        for key, col in (
            ("SOPInstanceUID", "image_uid"),
            ("SeriesInstanceUID", "series_uid"),
            ("AccessionNumber", "accession"),
            ("PatientID", "patient_id"),
            ("Rows", "rows"),
            ("Columns", "columns"),
            ("PhotometricInterpretation", "polarity"),
        ):
            if str(ds.get(key, "")).strip() != row[col]:
                raise ValueError("Manifest mismatch")
        if (
            not row["accession"]
            or row["accession"] != row["pa_barcode"]
            or (row["patient_id"] and row["patient_id"] != row["id"])
        ):
            raise ValueError("Unlinked study")
        with display_png(ds) as image:
            image.save(dest, format="PNG", compress_level=2)
    dest.chmod(0o600)


def build(root, run, *, source_subdir="pa", ap_tagged=False):
    if not run.isidentifier():
        raise ValueError("Invalid run name")
    source = root / "data/raw" / source_subdir
    if source_subdir not in ("pa", "pa_cohort") or source.is_symlink():
        raise ValueError("Invalid raw source")
    base = root / "private" / run
    manifest = base / "manifest.csv"
    page, displays = base / "review.html", base / "review_images"
    if base.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError("A local pilot manifest is required")
    if page.exists() or displays.exists() or page.is_symlink() or displays.is_symlink():
        raise FileExistsError("Viewer already exists. Preserve the current review.")
    selected = {}
    code_pattern = r"QA[0-9]{4}" if ap_tagged else r"PA[0-9]{3}"
    for row in csv_rows(manifest):
        if row["decoded"] != "1":
            continue
        code = row["review_code"]
        if not re.fullmatch(code_pattern, code) or code in selected:
            raise ValueError("Expected unique blind review codes")
        selected[code] = row
    if not selected:
        raise ValueError("No decoded images in this pilot")
    codes = sorted(selected)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        staging = Path(tmp) / displays.name
        staging.mkdir(mode=0o700)
        for code in codes:
            try:
                render(
                    source,
                    selected[code],
                    staging / (code + ".png"),
                    ap_tagged=ap_tagged,
                )
            except Exception:  # noqa: BLE001 - sanitize all DICOM codec errors
                # DICOM and I/O exception strings can contain participant identifiers.
                raise ValueError(
                    f"Check private source and manifest for {code}"
                ) from None
        html = Path(tmp) / page.name
        title = (
            "AP-tagged films · Projection review"
            if ap_tagged
            else "Screening PA · Image review"
        )
        guidance = (
            "View tag <b>AP</b> · Series <b>Bilateral PA fixed flexion</b>. "
            "Record PA, AP or indeterminate in <code>review.csv</code>. "
            "Check the original DICOM if uncertain."
            if ap_tagged
            else "Check the original DICOM for orientation, side markers and hardware. "
            "Record decisions in <code>review.csv</code>."
        )
        page_text = (
            PAGE.replace("__CODES__", json.dumps(codes))
            .replace("__TITLE__", title)
            .replace("__GUIDANCE__", guidance)
        )
        html.write_text(page_text, encoding="utf-8")
        html.chmod(0o600)
        staging.rename(displays)
        html.rename(page)
    return len(codes)


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>__TITLE__</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--line:#343b40;--focus:#8fe5d4}
body{margin:0;height:100dvh;display:grid;grid-template-rows:auto minmax(0,1fr) auto auto;
 background:#14181c;color:#e7eff3;font:14px/1.4 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,nav,section,.group,label{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,section{padding:12px 20px;justify-content:space-between}
header{border-bottom:1px solid var(--line)}
h1{font-size:16px;font-weight:580;margin:0}
small{color:var(--focus);font-size:12px;letter-spacing:.04em}
button,select{color:inherit;background:#22282d;border:1px solid #414950;border-radius:6px;
 height:34px;padding:0 12px;font:inherit;cursor:pointer}
button:hover:enabled,select:hover{background:#313a42}
button:disabled{opacity:.4;cursor:auto}
button[aria-pressed=true]{background:#19403c;color:#b0faed;border-color:#38887d}
:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
select{font-family:ui-monospace,monospace;font-weight:600}
#viewport{background:#030506;overflow:auto;min-height:0;overscroll-behavior:contain}
#stage{width:max-content;height:max-content;min-width:100%;min-height:100%;display:grid;place-items:center}
img{display:block;user-select:none;touch-action:pan-x pan-y;cursor:grab}
img:active{cursor:grabbing}
section{border-block:1px solid var(--line);gap:12px}
input{accent-color:var(--focus);width:112px}
output{min-width:46px;text-align:center;color:#cedbe2}
#size,#index{color:#acbdc8;font-size:13px}
footer{padding:10px 20px;color:#b4c3cc;background:#101316;font-size:13px;text-align:center}
code{color:#e7eff3}
@media(max-width:850px){header,section{justify-content:center;gap:8px;padding:8px}small,#size{display:none}
button,select{height:30px;padding:0 9px}.group,nav{gap:6px}footer{padding:6px 12px}}
</style></head><body>
<header><h1>__TITLE__</h1>
<nav aria-label="Image selection"><button id="prev" title="Previous image (left arrow)">← Previous</button>
<select id="choice" aria-label="Review code"></select><span id="index" aria-live="polite"></span>
<button id="next" title="Next image (right arrow)">Next →</button></nav><small>Local · Read only</small></header>
<main id="viewport" tabindex="0" aria-label="Radiograph. Drag to pan when zoomed."><div id="stage"></div></main>
<section aria-label="Display controls">
<div class="group">
<button id="fit" title="Fit entire image (F)">Fit</button><button id="actual" title="One source pixel per CSS pixel (1)">1:1</button>
<button id="minus" aria-label="Zoom out">−</button><output id="scale"></output><button id="plus" aria-label="Zoom in">+</button>
<span id="size"></span></div>
<div class="group"><label>Contrast <input id="contrast" type="range" min="40" max="300" value="100"><output id="level"></output></label>
<button id="reset">Reset</button></div></section>
<footer>__GUIDANCE__ This viewer saves no decisions.</footer>
<script>
"use strict";
const codes=__CODES__;
const el=id=>document.getElementById(id), pane=el("viewport"), stage=el("stage"), choice=el("choice");
codes.forEach(code=>choice.add(new Option(code,code)));
let pos=0, image=null, factor=1, fitted=true, drag=null;
function zoom(n){
 if(!image || !image.naturalWidth) return;
 const x=(pane.scrollLeft+pane.clientWidth/2)/pane.scrollWidth;
 const y=(pane.scrollTop+pane.clientHeight/2)/pane.scrollHeight;
 fitted=n===null;
 const fit=Math.min((pane.clientWidth-2)/image.naturalWidth,(pane.clientHeight-2)/image.naturalHeight,1);
 factor=fitted?fit:Math.max(Math.min(fit,.05),Math.min(8,n));
 image.style.width=Math.max(1,Math.round(image.naturalWidth*factor))+"px";
 pane.scrollLeft=pane.scrollWidth*x-pane.clientWidth/2;
 pane.scrollTop=pane.scrollHeight*y-pane.clientHeight/2;
 el("scale").textContent=Math.round(100*factor)+"%";
 el("fit").setAttribute("aria-pressed",String(fitted));
 el("actual").setAttribute("aria-pressed",String(!fitted && factor===1));
}
function tone(){
 const value=el("contrast").value;
 el("level").textContent=value+"%";
 if(image) image.style.filter="contrast("+value+"%)";
}
function show(i){
 if(i<0 || i>=codes.length)return;
 pos=i; choice.selectedIndex=i; drag=null;
 el("prev").disabled=i===0; el("next").disabled=i===codes.length-1;
 el("index").textContent=(i+1)+" of "+codes.length;
 el("size").textContent=""; el("scale").textContent="";
 stage.textContent="Loading…";
 const pic=new Image(); image=pic; pic.alt=codes[i]; pic.draggable=false;
 pic.onload=()=>{
  if(pic!==image)return;
  stage.replaceChildren(pic); el("size").textContent=pic.naturalWidth+" × "+pic.naturalHeight;
  zoom(null); tone();
 };
 pic.onerror=()=>{if(pic===image) stage.textContent="Local image unavailable. Check the review_images folder."};
 pic.src="review_images/"+codes[i]+".png";
}
el("prev").onclick=()=>show(pos-1); el("next").onclick=()=>show(pos+1);
choice.onchange=()=>show(choice.selectedIndex);
el("fit").onclick=()=>zoom(null); el("actual").onclick=()=>zoom(1);
el("minus").onclick=()=>zoom(factor/1.3); el("plus").onclick=()=>zoom(factor*1.3);
el("contrast").oninput=tone;
el("reset").onclick=()=>{el("contrast").value=100;tone();zoom(null)};
window.onresize=()=>{if(fitted) zoom(null)};
window.onkeydown=e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||["INPUT","SELECT"].includes(e.target.tagName))return;
 const id=({ArrowLeft:"prev",ArrowRight:"next","1":"actual",f:"fit","+":"plus","=":"plus","-":"minus"})[e.key];
 if(id){e.preventDefault();el(id).click()}
};
pane.onpointerdown=e=>{
 if(e.target!==image||e.pointerType==="touch"||e.button!==0)return;
 pane.setPointerCapture(e.pointerId);
 drag=[e.clientX+pane.scrollLeft,e.clientY+pane.scrollTop];
};
pane.onpointermove=e=>{if(drag){pane.scrollLeft=drag[0]-e.clientX;pane.scrollTop=drag[1]-e.clientY}};
pane.onlostpointercapture=()=>{drag=null};
show(0);tone();
</script></body></html>"""


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--run", required=True)
    cli.add_argument("--source-subdir", choices=("pa", "pa_cohort"), default="pa")
    args = cli.parse_args()
    count = build(args.root, args.run, source_subdir=args.source_subdir)
    print(f"Prepared {count} private review images.")
