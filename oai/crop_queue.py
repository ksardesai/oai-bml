"""Outcome-blinded crop and film comparisons. No eligibility fields are assigned."""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .cohort_archive import read
from .crop_cohort import check
from .crop_cohort import select as jobs_for_study
from .crop_pilot import read_film
from .crop_preview import FLAGS, dimensions
from .development_folds import publish
from .visual_audit import select as select_audit

GROUPS = ("random", "warning", "technical")


def frozen(private):
    """Reuse the prior random sample, independently of newly generated warnings."""
    src = private / "cohort01"
    pilot = {
        "pa/" + r["source"]: r["review_code"]
        for r in read(private / "pilot02/manifest.csv")
    }
    first = {
        "pa_cohort/" + r["source"]: r["review_code"]
        for r in read(private / "review40/manifest.csv")
    }
    rows = select_audit(read(src / "plan.csv"), pilot, first)
    check(
        rows
        == [
            (a["review_code"], a["filename"], a["allocation"])
            for a in read(src / "audit_allocation.csv")
        ],
        "Changed audit assignment",
    )
    check(
        Counter(r[-1] for r in rows)
        == {"pilot": 10, "first40": 40, "random": 171, "other": 1531}
    )
    return {file: (code, group) for code, file, group in rows}


def card(folder, row, header, code, side):
    path = f"crops/{header['review_code']}_{side}.png"
    check(
        re.fullmatch(r"C[0-9]{4}", header["review_code"])
        and re.fullmatch(r"QA[0-9]{4}", code)
    )
    check(
        row["path"] == path
        and row["id"] == header["id"]
        and row["side"] == side
        and row["image_uid"] == header["image_uid"]
        and row["source_flags"] == header["flags"]
        and row["flipped"] == str(int(side == "L"))
        and side in ("L", "R")
    )
    check(dimensions(folder, path) == (512, 512))
    check(hashlib.sha256((folder / path).read_bytes()).hexdigest() == row["sha256"])
    x, y, x1, y1 = (int(row[k]) for k in ("x0", "y0", "x1", "y1"))
    width, height = int(header["columns"]), int(header["rows"])
    check(0 <= x < x1 <= width and 0 <= y < y1 <= height)
    check(x + x1 < width if side == "R" else x + x1 > width)
    for n, key in ((x1 - x, "column_mm"), (y1 - y, "row_mm")):
        check(abs(n * float(row[key]) - 140) < 0.5)
    return {
        "code": f"{code}-{side}",
        "side": side,
        "crop": path,
        "film": f"crop_previews/{code}.jpg",
        "box": [x / width, y / height, (x1 - x) / width, (y1 - y) / height],
        "flags": [FLAGS[f] for f in row["flags"].split("|") if f],
    }


def queue(folder, jobs, allocations, rows, prior):
    """Keep all study knees of a chosen film and include each film just once."""
    index = {(r["id"], r["side"]): r for r in rows}
    check(len(index) == len(rows) == len({r["path"] for r in rows}))
    check(set(index) == {(r["id"], side) for _, r, sides, *_ in jobs for side in sides})
    approved = set()
    previews, cards = {}, []
    for job in jobs:
        _, h, sides, *_ = job
        code, group = allocations[h["filename"]]
        keys = [(h["id"], s) for s in sides]
        if group in ("pilot", "first40"):
            approved.update(keys)
            continue
        check(group in ("random", "other"))
        warned = any(index[key]["flags"] for key in keys)
        if group == "other" and not warned and not h["flags"]:
            continue
        group = "random" if group == "random" else "warning" if warned else "technical"
        check(code not in previews)
        previews[code] = job
        for key in keys:
            item = card(folder, index[key], h, code, key[1])
            cards.append(dict(item, group=group))
    check(approved == prior, "Changed pilot crop membership")
    cards.sort(key=lambda r: (GROUPS.index(r["group"]), r["code"]))
    return previews, cards


def render(job, dest):
    path, h, _, day, mismatch = job
    check(not path.is_symlink() and not path.parent.is_symlink())
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == h["source_sha256"])
    p, _, _ = read_film(path, h, day, flagged_acquisition=mismatch)
    check(p.shape == (int(h["rows"]), int(h["columns"])))
    lo, hi = np.nanpercentile(p[::6, ::6], [0.5, 99.5])
    check(hi > lo)
    p[np.isnan(p)] = lo
    with Image.fromarray(p) as raw:
        raw.thumbnail((1280, 1280), Image.Resampling.BOX)
        out = np.clip((np.asarray(raw) - lo) * (255 / (hi - lo)), 0, 255)
    with Image.fromarray(out.round().astype("uint8")) as thumb:
        thumb.save(dest, quality=90)
    dest.chmod(0o600)


def summary(cards, previews, size):
    selected = [c for c in cards if c["group"] != "technical"]
    flagged = [c for c in selected if c["flags"]]
    overlap = {c["film"] for c in flagged if c["group"] == "random"}
    table = ""
    for group, label in zip(
        GROUPS,
        (
            "Random sample",
            "Additional crop warnings",
            "Additional source metadata flags",
        ),
        strict=True,
    ):
        part = [r for r in cards if r["group"] == group]
        table += f"| {label} | {len({r['film'] for r in part}):,} | {len(part):,} |\n"
    return f"""# Crop review after the pilot

[Open the local viewer](../../private/dev02/crop_review.html). Review the random sample and the additional crop warnings first. These two groups cover {len({r["film"] for r in selected}):,} films and {len(selected):,} knees. The last group is separate for cross-reference during technical review.

| Nonoverlapping group | Films | Study knees |
|---|---:|---:|
{table}| Total | {len(previews):,} | {len(cards):,} |

The 63 reviewed crops on the initial 50 films are outside this queue. The 171 random films reuse the [frozen allocation](../cohort01/visual_audit.md) drawn from the remaining 1,702 before any crop warnings. {len(flagged):,} additional crops on {len({r["film"] for r in flagged}):,} films carried a warning. {len(overlap)} of those films were already in the random sample. Both planned knees are shown whenever both are linked to a selected film. Grades and outcomes are withheld. No candidate was excluded.

The 512 × 512 crops are the exact model inputs before intensity normalization. Context previews are downsampled JPEGs ({size / 2**20:.1f} MiB combined) directly from hash-verified source images with polarity correction, modality transforms where available, and a display window. Check the original DICOM for detailed decisions. A crop approval only describes framing. Source metadata conflicts, side-specific eligibility, and hardware review stay separate.

On supported browsers, select **Connect progress file** and choose the existing `private/dev02/crop_decisions.json` beside the HTML file. This enables automatic writes and restores prior progress. Otherwise, see **Review summary** for a private checkpoint and an exception list. Without a connected file, decisions are held only in this tab. Save the checkpoint to a separate file in the private folder before closing. No records are sent or placed in browser storage.
"""


def build(root):
    private = root / "private"
    base = private / "dev02"
    for folder in (
        private,
        base,
        base / "crops",
        root / "outputs",
        root / "outputs/dev02",
    ):
        check(
            folder.is_dir()
            and not folder.is_symlink()
            and folder.stat().st_uid == os.getuid()
            and not folder.stat().st_mode & 0o077
        )
    for name in ("crop_review.html", "crop_decisions.json", "crop_previews"):
        check(
            not (base / name).exists() and not (base / name).is_symlink(),
            "Preserve existing review files",
        )
    prior = {(r["id"], r["side"]) for r in read(private / "dev01/crop_index.csv")}
    rows = read(base / "crop_index.csv")
    check(len(rows) == 2016 and len(prior) == 63)
    previews, cards = queue(base, jobs_for_study(root), frozen(private), rows, prior)
    payload = json.dumps(cards, separators=(",", ":"), sort_keys=True)
    signature = hashlib.sha256(
        payload.encode() + (base / "crop_index.csv").read_bytes()
    ).hexdigest()
    print("Review films", len(previews), "crops", len(cards), flush=True)
    check(shutil.disk_usage(base).free > 1024**3 + len(previews) * 2 * 1024**2)
    with tempfile.TemporaryDirectory(dir=base) as tmp, warnings.catch_warnings():
        stage = Path(tmp) / "ready"
        stage.mkdir(mode=0o700)
        warnings.simplefilter("ignore")
        with ThreadPoolExecutor(max_workers=2) as pool:
            for n, _ in enumerate(
                pool.map(
                    lambda code: render(previews[code], stage / f"{code}.jpg"), previews
                ),
                1,
            ):
                if n % 250 == 0:
                    print("Verified source previews", n, flush=True)
        size = sum(p.stat().st_size for p in stage.iterdir())
        stage.rename(base / "crop_previews")
    publish(
        root,
        {
            "private/dev02/crop_review.html": PAGE.replace("__ITEMS__", payload)
            .replace("__SHA__", signature)
            .encode(),
            "private/dev02/crop_decisions.json": json.dumps(
                {"queue": signature, "decisions": {}}
            ).encode(),
            "outputs/dev02/queue.md": summary(cards, previews, size).encode(),
        },
    )
    print("Source preview and queue checks passed.")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Knee crop review · Study sample</title>
<style>
:root{color-scheme:dark;--fg:#e6edf4;--muted:#acbac7;--mint:#83e1c5;--amber:#f6c473;--bg:#0f1418;--panel:#1d262f}
*{box-sizing:border-box}body{margin:0;color:var(--fg);background:var(--bg);font:15px/1.45 system-ui,sans-serif}
header{background:#10161b;border-bottom:1px solid #32414d;padding:20px 3vw 16px}
h1,h2,p{margin:0}h1{font-size:24px}p{color:var(--muted);margin-top:7px}h2{font-size:20px}
.row,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.row{justify-content:space-between}
main{padding:18px 3vw}button,select{border-radius:7px;padding:8px 12px;background:var(--panel);border:1px solid #40505c;color:var(--fg);font:inherit;cursor:pointer}
button:hover:enabled,button:focus-visible,select:focus-visible{outline:2px solid var(--mint)}
:disabled{opacity:.5;cursor:default}.primary{background:var(--mint);color:#0b2d25;border-color:var(--mint);font-weight:650}
#grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;margin:16px 0}
.card{padding:0 0 9px;display:flex;flex-direction:column;gap:6px;text-align:left;overflow:hidden}
.card img{width:100%;display:block;aspect-ratio:1;object-fit:contain;background:black}
.card span{padding:0 9px}.card .row{width:100%;gap:3px}
small{font-size:13px;color:var(--muted)}.warning,.hold{color:var(--amber)}b,.saved{color:var(--mint)}
.card.approved{border-color:var(--mint)}.card.recheck{border-color:var(--amber)}
dialog{color:var(--fg);background:var(--bg);border:1px solid #475661;border-radius:12px;padding:16px}
dialog::backdrop{background:#000d}
#view{width:98vw;height:96dvh;max-width:none;max-height:none}
#view[open]{display:grid;grid-template-rows:auto 1fr auto;gap:10px}
.compare{display:grid;min-height:0;grid-template-columns:1.5fr 1fr;gap:12px}
.panel{display:grid;min-width:0;min-height:0;grid-template-rows:auto 1fr;gap:6px}
.frame{display:grid;place-items:center;min-height:0;overflow:hidden;background:#000}
#underlay{position:relative}#outline,#circle{position:absolute;pointer-events:none;border:2px solid var(--mint)}
#circle{border:1px dashed var(--mint);border-radius:50%}
#film,#crop{width:100%;height:100%;object-fit:contain;display:block}
#report{width:min(720px,96vw)}textarea{display:block;width:100%;height:95px;font:13px/1.4 monospace;margin:12px 0}
#exceptions{overflow-wrap:anywhere;max-height:130px;overflow:auto}#state,#msg{font-size:14px}
@media(max-width:1280px){#grid{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:840px){#grid{grid-template-columns:repeat(3,minmax(0,1fr))}.compare{grid-template-columns:1fr;grid-template-rows:1fr 1fr}}
@media(max-width:560px){#grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body>
<header>
<div class="row"><h1>Knee crop review</h1>
<nav><button id="connect">Connect progress file</button><button id="summary">Review summary</button></nav></div>
<p>Compare the crop with the film. Check joint margins, side and residual markers. Approval covers framing only.</p>
<p id="status" class="warning" role="status"></p>
</header>
<main>
<div class="row">
<nav><select id="group" aria-label="Review group"></select>
<select id="filter" aria-label="Filter by decision"><option value="all">All crops</option>
<option value="">Pending</option><option value="recheck">Recheck</option><option value="approved">Approved</option></select>
<button id="resume" class="primary">Next pending →</button></nav>
<nav><span id="progress"></span><button id="back">Undo</button></nav>
</div>
<p id="description"></p>
<div id="grid"></div><p id="empty"></p>
</main>
<dialog id="view" aria-labelledby="label">
<div class="row"><div><strong id="label"></strong> <span id="flag" class="warning"></span></div>
<nav><button id="prev">← Previous</button><button id="next">Next →</button><button id="close">Gallery</button></nav></div>
<div class="compare">
<div class="panel"><small>Film preview · Patient right on viewer left</small>
<div class="frame" id="source"><div id="underlay"><img id="film" alt="Bilateral film preview"><div id="outline"></div><div id="circle"></div></div></div></div>
<div class="panel"><small id="orientation"></small><div class="frame"><img id="crop" alt="Full study crop"></div></div>
</div>
<footer><div class="row">
<nav><button id="approve" class="primary">Approve &amp; next →</button>
<button id="recheck" class="hold">Recheck &amp; next</button><button id="undo">Undo</button></nav>
<span id="state" role="status"></span></div>
<p id="msg"></p></footer></dialog>
<dialog id="report" aria-labelledby="reportTitle">
<div class="row"><h2 id="reportTitle">Review summary</h2><button id="dismiss">Close</button></div>
<div id="totals"></div><p id="exceptions"></p>
<p>Private checkpoint for all three groups. With no connected file, save the text below in a separate local file inside <code>OAI_BML_local/private/dev02</code> before closing. Paste it back here to resume an empty session. Keep it off synced folders.</p>
<textarea id="checkpoint" aria-label="Private review checkpoint" spellcheck="false" autocorrect="off" autocomplete="off"></textarea>
<nav><button id="select">Select text</button><button id="restore">Restore checkpoint</button><span id="notice" role="status"></span></nav>
</dialog>
<script>
"use strict";
const rows=__ITEMS__,queue="__SHA__",el=id=>document.getElementById(id),view=el("view"),report=el("report");
const groups={random:"Random sample",warning:"Additional crop warnings",technical:"Technical references"};
const descriptions={random:"Frozen sample of 10% of the remaining films. Every linked crop is included.",
 warning:"Films outside the random sample with a crop warning. Both linked crops appear when available.",
 technical:"Separate reference set for source metadata flags. Crop decisions do not resolve metadata questions."};
const byCode=new Map(rows.map(r=>[r.code,r])),side=r=>r.side==="L"?"Patient left":"Patient right";
const label={approved:"✓ Approved",recheck:"Recheck","":"Pending"};
let decisions={},file=null,snapshot="",current=null,historyStack=[],busy=false,ready=false,ticket=0,sequence=[];
const currentGroup=()=>rows.filter(r=>r.group===el("group").value);
const value=r=>decisions[r.code]||"";
const progress=group=>group.filter(value).length+" / "+group.length+" reviewed";
const serial=d=>JSON.stringify({queue,decisions:d});
const pending=()=>currentGroup().find(r=>!value(r));
const dirty=()=>!file&&Object.keys(decisions).length>0;
function check(data){
 if(!data||data.queue!==queue||!data.decisions||typeof data.decisions!=="object"||Array.isArray(data.decisions)||
 Object.entries(data.decisions).some(([k,v])=>!byCode.has(k)||!["approved","recheck"].includes(v)))throw Error();
 return data.decisions;
}
function node(tag,text,cls){const n=document.createElement(tag);n.textContent=text||"";if(cls)n.className=cls;return n}
for(const [k,title] of Object.entries(groups)){
 const option=node("option",title+" · "+rows.filter(r=>r.group===k).length);option.value=k;el("group").append(option);
}
function status(){
 const text=file?"Progress file connected · Saved locally":dirty()?"Unsaved decisions · Use Review summary before closing":
 "Session only · "+(window.showOpenFilePicker?"Connect crop_decisions.json beside this page to restore and save.":"Use Review summary to save a private checkpoint.");
 el("status").textContent=text;el("status").className=file?"saved":"warning";
 el("connect").disabled=busy||!!file||!window.showOpenFilePicker||dirty();
 el("back").disabled=el("undo").disabled=busy||!historyStack.length;
 el("approve").disabled=el("recheck").disabled=busy||!ready;
 el("prev").disabled=busy||sequence.indexOf(current)<=0;
 el("next").disabled=busy||sequence.indexOf(current)>=sequence.length-1;
 el("close").disabled=busy;
 el("progress").textContent=progress(currentGroup());
 el("resume").disabled=!pending();
 el("state").textContent=busy?"Saving…":progress(currentGroup())+" · "+(file?"Saved locally":"Session only");
}
function grid(){
 const g=el("grid"),filter=el("filter").value;g.replaceChildren();status();
 el("description").textContent=descriptions[el("group").value];
 sequence=currentGroup().filter(r=>filter==="all"||value(r)===filter);
 el("empty").textContent=sequence.length?"":"No crops match this filter.";
 for(const r of sequence){
  const button=node("button",null,"card "+value(r)),im=node("img"),line=node("span",null,"row");
  button.id=r.code;im.alt="";im.loading="lazy";im.src=r.crop;
  line.append(node("b",r.code),node("small",side(r)));button.append(im,line,node("span",label[value(r)]));
  if(r.flags.length)button.append(node("span",r.flags.join(" · "),"warning"));
  button.onclick=()=>show(r);g.append(button);
 }
}
function fit(){
 if(!view.open||!ready)return;
 const image=el("film"),frame=el("source"),scale=Math.min(frame.clientWidth/image.naturalWidth,frame.clientHeight/image.naturalHeight);
 Object.assign(el("underlay").style,{width:image.naturalWidth*scale+"px",height:image.naturalHeight*scale+"px"});
 const [x,y,w,h]=current.box;
 for(const [id,inset] of [["outline",0],["circle",1/140]]){
  Object.assign(el(id).style,{left:100*(x+w*inset)+"%",top:100*(y+h*inset)+"%",width:100*w*(1-2*inset)+"%",height:100*h*(1-2*inset)+"%"});
 }
}
new ResizeObserver(fit).observe(el("source"));
async function show(r){
 if(!r||busy)return;
 current=r;const version=++ticket;ready=false;status();
 el("label").textContent=r.code+" · "+side(r)+" · "+label[value(r)];
 el("flag").textContent=r.flags.join(" · ");
 el("orientation").textContent="Crop · Medial on viewer right"+(r.side==="L"?" · Reflected":"");
 el("msg").textContent="Loading both images…";el("underlay").style.visibility="hidden";el("crop").style.visibility="hidden";
 if(!view.open)view.showModal();
 el("crop").src=r.crop;el("film").src=r.film;
 try{
  await Promise.all([el("crop").decode(),el("film").decode()]);
  if(ticket!==version||!view.open)return;
  ready=true;fit();el("underlay").style.visibility=el("crop").style.visibility="visible";
  el("msg").textContent="Rectangle · 140 mm field. Dashed circle · retained area. Check the original DICOM for details.";status();
 }catch{if(ticket===version)el("msg").textContent="Could not display both images. Decision disabled."}
}
async function save(d){
 if(!file)return true;
 busy=true;let failed=false;status();
 try{
  if((await (await file.getFile()).text())!==snapshot)throw Error();
  const output=serial(d),writer=await file.createWritable();
  await writer.write(output);await writer.close();
  if((await (await file.getFile()).text())!==output)throw Error();
  snapshot=output;return true;
 }catch{
  failed=true;return false;
 }finally{busy=false;status();if(failed)el(view.open?"msg":"status").textContent="Save not confirmed. Reopen and reconnect before continuing."}
}
async function decide(choice,e){
 if(busy||!ready||e.detail>1)return;
 const r=current,idx=sequence.indexOf(r),before=value(r),d={...decisions,[r.code]:choice};
 if(!await save(d))return;
 if(before!==choice)historyStack.push({r,before});
 decisions=d;
 const candidates=sequence.slice(idx+1).concat(sequence.slice(0,idx));
 const next=candidates.find(x=>!value(x));
 status();
 if(next)show(next);else view.close();
}
async function undo(){
 if(busy||!historyStack.length)return;
 const {r,before}=historyStack.at(-1),d={...decisions};
 if(before)d[r.code]=before;else delete d[r.code];
 if(!await save(d))return;
 decisions=d;historyStack.pop();el("group").value=r.group;el("filter").value="all";grid();show(r);
}
el("connect").onclick=async()=>{
 try{
  const [handle]=await window.showOpenFilePicker({multiple:false,types:[{description:"Private review file",accept:{"application/json":[".json"]}}]});
  if(handle.name!=="crop_decisions.json"||await handle.requestPermission({mode:"readwrite"})!=="granted")throw Error();
  const contents=await (await handle.getFile()).text(),d=check(JSON.parse(contents));
  if(dirty()||file)throw Error();
  file=handle;snapshot=contents;decisions=d;grid();
 }catch{el("status").textContent="File not connected. Choose the existing crop_decisions.json in the same folder as this page."}
};
el("summary").onclick=()=>{
 el("totals").replaceChildren();el("notice").textContent="";
 for(const [key,name] of Object.entries(groups)){
  const list=rows.filter(r=>r.group===key);
  el("totals").append(node("p",name+" · "+progress(list)+" · "+list.filter(r=>value(r)==="recheck").length+" to recheck"));
 }
 el("exceptions").textContent="Recheck codes · "+(rows.filter(r=>value(r)==="recheck").map(r=>r.code).join(", ")||"None");
 el("checkpoint").value=serial(decisions);
 el("checkpoint").readOnly=el("restore").disabled=dirty()||!!file;
 report.showModal();
};
el("select").onclick=()=>el("checkpoint").select();
el("restore").onclick=()=>{
 try{
  if(dirty()||file)throw Error();
  decisions=check(JSON.parse(el("checkpoint").value));report.close();grid();
 }catch{el("notice").textContent="Invalid checkpoint or different queue."}
};
el("dismiss").onclick=()=>report.close();
el("group").onchange=()=>{el("filter").value="all";grid()};
el("filter").onchange=grid;
el("resume").onclick=()=>{el("filter").value="all";grid();show(pending())};
el("approve").onclick=e=>decide("approved",e);el("recheck").onclick=e=>decide("recheck",e);
el("back").onclick=el("undo").onclick=undo;
el("prev").onclick=()=>show(sequence[sequence.indexOf(current)-1]);el("next").onclick=()=>show(sequence[sequence.indexOf(current)+1]);
el("close").onclick=()=>view.close();
view.oncancel=e=>{if(busy)e.preventDefault()};
view.onclose=()=>{ticket++;ready=false;grid();el(current.code)?.focus({preventScroll:true})};
view.onkeydown=e=>{
 if(e.repeat||busy){e.preventDefault();return}
 if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();el(e.key==="ArrowRight"?"next":"prev").click()}
};
window.onbeforeunload=e=>{if(dirty()||busy){e.preventDefault();e.returnValue=""}};
grid();
</script></body></html>"""


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    try:
        build(args.root)
    except Exception as exc:  # noqa: BLE001 - withhold private source details
        raise SystemExit(
            f"Review queue stopped ({type(exc).__name__}). Inspect privately."
        ) from None
