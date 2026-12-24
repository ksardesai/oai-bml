"""Build a local read-only crop placement review. No clinical data or decisions."""

import argparse
import csv
import json
import os
import re
from pathlib import Path

from PIL import Image

FLAGS = {
    "weak_joint_line": "Weak joint line",
    "ambiguous_joint_line": "Ambiguous joint line",
    "off_center": "Off center",
    "search_boundary": "At search boundary",
    "weak_bone_profile": "Weak bone profile",
    "discordant_heights": "Uneven joint heights",
    "bright_periphery": "Bright periphery",
}


def dimensions(folder, relative):
    path = folder / relative
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe local image")
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode not in {"L", "I;16", "I"}:
            raise ValueError("Expected a grayscale PNG")
        size = image.size
        image.verify()
    return size


def cards(private):
    folder = private / "dev01"
    index = folder / "crop_index.csv"
    if any(
        p.is_symlink()
        for p in (private, folder, index, private / "pilot02", private / "review40")
    ):
        raise ValueError("Expected private local directories")
    full_sizes, seen, rows = {}, set(), []
    with index.open(newline="") as f:
        for row in csv.DictReader(f):
            code, side = row["review_code"], row["side"]
            if not re.fullmatch(r"PA0(?:0[1-9]|[1-4][0-9]|50)", code) or side not in (
                "R",
                "L",
            ):
                raise ValueError("Invalid blinded code")
            crop = f"crops/{code}_{side}.png"
            if (
                row["path"] != crop
                or crop in seen
                or row["flipped"] != str(int(side == "L"))
            ):
                raise ValueError("Invalid crop link")
            seen.add(crop)
            flags = [FLAGS[s] for s in row["flags"].split("|") if s]
            film = f"{'pilot02' if int(code[2:]) <= 10 else 'review40'}/review_images/{code}.png"
            if film not in full_sizes:
                full_sizes[film] = dimensions(private, film)
            width, height = full_sizes[film]
            x0, y0, x1, y1 = (int(row[k]) for k in ("x0", "y0", "x1", "y1"))
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height) or dimensions(
                folder, crop
            ) != (512, 512):
                raise ValueError("Invalid source rectangle or crop dimensions")
            if not (x0 + x1 < width if side == "R" else x0 + x1 > width):
                raise ValueError("Unexpected source half")
            if any(
                abs(pixels * float(row[spacing]) - 140) > 0.5
                for pixels, spacing in ((x1 - x0, "column_mm"), (y1 - y0, "row_mm"))
            ):
                raise ValueError("Unexpected physical field")
            rows.append(
                {
                    "crop": crop,
                    "film": "../" + film,
                    "side": side,
                    "flags": flags,
                    "size": [width, height],
                    "box": [x0, y0, x1 - x0, y1 - y0],
                }
            )
    if len(rows) != 63 or len(full_sizes) != 50:
        raise ValueError("Expected 63 paired crop links on 50 films")
    rows.sort(key=lambda row: not row["flags"])
    for i, row in enumerate(rows, 1):
        row["code"] = f"C{i:02d}"
    return rows


def build(root):
    private = root / "private"
    page = private / "dev01/crop_review.html"
    if page.exists() or page.is_symlink():
        raise FileExistsError("Preserve the existing review page")
    rows = cards(private)
    html = PAGE.replace("__ITEMS__", json.dumps(rows, separators=(",", ":")))
    with page.open("x", encoding="utf-8") as stream:
        page.chmod(0o600)
        stream.write(html)
    return {"cards": len(rows), "flagged": sum(bool(r["flags"]) for r in rows)}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Knee crop review</title><style>
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#edf3fa;--dim:#abb8c4;--mint:#82ebe1;--amber:#ffcd89}
body{margin:0;padding:24px;background:#0e1216;color:var(--ink);font:15px/1.4 system-ui,sans-serif}
header,nav,.line{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font-size:23px}h2{font-size:18px;margin:24px 0 10px}
small,p{color:var(--dim)}p{margin-top:6px;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px}
button{cursor:pointer;color:inherit;background:#1b222b;border:1px solid #343f4a;border-radius:7px;padding:7px 12px;font:inherit}
button:disabled{opacity:.45;cursor:default}button:hover:enabled,button:focus-visible{outline:2px solid var(--mint)}
.card{display:flex;flex-direction:column;align-items:stretch;text-align:left;overflow:hidden;padding:0;gap:6px;padding-bottom:9px}
.card img{display:block;width:100%;aspect-ratio:1}
.line,.note{padding:0 10px}.note,#warning{font-size:13px;color:var(--amber)}
b{font-family:ui-monospace,monospace;color:var(--mint)}.side{font-size:13px}
dialog{width:98vw;height:96dvh;max-width:none;max-height:none;padding:15px;background:#10161b;color:inherit;border:1px solid #475661;border-radius:10px}
dialog::backdrop{background:#000c}
dialog[open]{display:grid;grid-template-rows:auto minmax(0,1fr) auto;gap:14px}
.compare{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);min-height:0;gap:12px}
.panel{display:grid;grid-template-rows:auto minmax(0,1fr);min-height:0;gap:6px}
.frame{display:grid;place-items:center;background:black;min-height:0;overflow:auto}
svg,#large{width:100%;height:100%;object-fit:contain;display:block}
#source{min-width:0;place-items:start}
rect,ellipse{fill:none;stroke:var(--mint);stroke-width:2;vector-effect:non-scaling-stroke}
ellipse{stroke-width:1.5;stroke-dasharray:6 4}
@media(max-width:1250px){.grid{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:840px){body{padding:12px}.grid{grid-template-columns:repeat(3,minmax(0,1fr))}.compare{grid-template-columns:1fr;grid-template-rows:1fr 1fr}}
@media(max-width:560px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body>
<header><h1>Knee crop review</h1><small>Private · Local · Read only</small></header>
<p>Open a crop to compare it with the full film. Check joint margins, laterality, residual markers and hardware. Every crop needs review.</p>
<main id="groups"></main>
<dialog id="viewer" aria-labelledby="label">
<header><div><strong id="label"></strong> <span id="warning"></span></div>
<nav><button id="prev">← Previous</button><button id="next">Next →</button>
<button id="zoom">Full size</button><button id="close">Close</button></nav></header>
<div class="compare">
<div class="panel"><small>Source display · Patient right on viewer left</small>
<div id="source" class="frame"><svg id="film" role="img" aria-label="Source film and crop boundary" xmlns="http://www.w3.org/2000/svg">
<image id="original" x="0" y="0"/><rect id="box"/><ellipse id="mask"/></svg></div></div>
<div class="panel"><small id="orientation"></small>
<div class="frame"><img id="large" alt="Selected knee crop"></div></div>
</div>
<p>The rectangle shows the nominal 140 mm field. The dashed line marks the retained circle. Check the original DICOM for final decisions. This page saves nothing.</p>
</dialog>
<script>
"use strict";
const items=__ITEMS__;
const el=id=>document.getElementById(id), dialog=el("viewer");
let current=0, full=false;
const side=r=>r.side==="L"?"Patient left":"Patient right";
function node(tag,text,cls){
 const n=document.createElement(tag);if(text)n.textContent=text;if(cls)n.className=cls;return n;
}
for(const flagged of [true,false]){
 const group=items.filter(r=>Boolean(r.flags.length)===flagged);
 const title=flagged?"Algorithm warnings":"No algorithm warning";
 const grid=node("div",null,"grid");
 el("groups").append(node("h2",title+" · "+group.length),grid);
 for(const r of group){
  const button=node("button",null,"card"),image=node("img"),line=node("div",null,"line");
  image.src=r.crop;image.alt="";line.append(node("b",r.code),node("span",side(r),"side"));
  button.append(image,line);
  if(flagged)button.append(node("span",r.flags.join(" · "),"note"));
  button.onclick=()=>show(items.indexOf(r));grid.append(button);
 }
}
function attr(id,values){for(const [k,v] of Object.entries(values))el(id).setAttribute(k,v)}
function scale(value){
 full=value;
 const {box:[x,y,w,h],size:[W,H]}=items[current], pane=el("source");
 el("film").style.width=full?W+"px":"100%";el("film").style.height=full?H+"px":"100%";
 el("zoom").textContent=full?"Fit film":"Full size";
 pane.scrollLeft=full?x+w/2-pane.clientWidth/2:0;pane.scrollTop=full?y+h/2-pane.clientHeight/2:0;
}
function show(i){
 if(i<0||i>=items.length)return;
 current=i;const r=items[i],[W,H]=r.size,[x,y,w,h]=r.box;
 el("label").textContent=r.code+" · "+side(r);
 el("warning").textContent=r.flags.join(" · ");
 el("orientation").textContent="Crop · Medial on viewer right"+(r.side==="L"?" · Reflected":"");
 el("large").src=r.crop;
 attr("film",{viewBox:[0,0,W,H].join(" ")});
 attr("original",{href:r.film,width:W,height:H});attr("box",{x,y,width:w,height:h});
 attr("mask",{cx:x+w/2,cy:y+h/2,rx:w*69/140,ry:h*69/140});
 el("prev").disabled=i===0;el("next").disabled=i===items.length-1;
 if(!dialog.open)dialog.showModal();scale(false);
}
el("zoom").onclick=()=>scale(!full);
el("close").onclick=()=>dialog.close();
el("prev").onclick=()=>show(current-1);el("next").onclick=()=>show(current+1);
dialog.onkeydown=e=>{
 if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();show(current+(e.key==="ArrowLeft"?-1:1))}
};
</script></body></html>"""


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.home() / "OAI_BML_local")
    try:
        print(build(cli.parse_args().root))
    except Exception:  # noqa: BLE001 - never display private path or metadata errors
        raise SystemExit(
            "Check existing page, crop geometry and private links locally."
        ) from None
