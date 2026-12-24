"use strict";
const el = id => document.getElementById(id);
const ask = body => window.webkit.messageHandlers.review.postMessage(body);
const sets = {};
const cursors = {};
let batch, code, rows, initials = "", loading = true, switching = false;
let dirty = false, inFlight = null, timer;
// Keep the previous state of the latest approval in each queue, in memory only.
const undoByBatch = new Map();

// The original review CSVs use a blank for an unknown audit value. These
// explicit note lines distinguish a deliberate "?" from a question not yet read.
const unresolved = {pa_ok:"[PA usability unresolved]", native:"[Native status unresolved]"};
const selected = (r, k) => r[k] || (unresolved[k] && r.notes.split("\n").includes(unresolved[k]) ? "?" : "");
const cleanNotes = r => r.notes.split("\n").filter(s => !Object.values(unresolved).includes(s)).join("\n");
function annotate(r, text, extra = []) {
  const flags = Object.keys(unresolved).filter(k => selected(r,k) === "?" || extra.includes(k));
  r.notes = [text, ...flags.map(k => unresolved[k])].filter(Boolean).join("\n");
}
function put(r, k, value) {
  if (k === "notes") {
    annotate(r, value);
  } else if (unresolved[k]) {
    r.notes = r.notes.split("\n").filter(s => s !== unresolved[k]).join("\n");
    r[k] = value === "?" ? "" : value;
    annotate(r, cleanNotes(r), value === "?" ? [k] : []);
  } else r[k] = value;
}
function problem(list) {
  for (const r of list) {
    if (r.pa_ok === "1" && (r.projection && r.projection !== "PA" ||
        r.hardware === "obscuring" || r.side_markers === "conflicting")) {
      return "Recheck " + r.side + " PA usability against the projection, markers and hardware.";
    }
    if (r.native === "1" && r.hardware === "arthroplasty") {
      return "Recheck " + r.side + " native status against the recorded arthroplasty.";
    }
  }
  return "";
}
function answered(list) {
  return !problem(list) && list.every(r => r.reviewer.trim() && r.projection &&
    (!r.side || (r.bilateral && r.side_markers && r.hardware && selected(r,"pa_ok") && selected(r,"native"))));
}
function started(list) {
  return list.some(r => Object.keys(r).some(k => !["review_code","side","reviewer"].includes(k) && r[k]));
}
function status(text, state = "") {
  el("saveStatus").textContent = text;
  el("saveStatus").dataset.state = state;
}
// A reviewer action on one loaded bilateral film. Never infer from tags or
// replace a different choice (including an explicit unresolved response).
const bilateralFindings = {
  projection:"PA", bilateral:"yes", side_markers:"clear", hardware:"none", pa_ok:"1", native:"1"
};
function quickState() {
  if (batch !== "review40" || loading || switching || rows.length !== 2 ||
      !["R","L"].every(side => rows.some(r => r.side === side && r.review_code === code))) {
    return {disabled:true};
  }
  const who = el("reviewer").value.trim();
  if (!who) return {disabled:true, hint:"Enter reviewer initials to enable this option."};
  let complete = true;
  for (const r of rows) {
    if (r.reviewer && r.reviewer.trim() !== who)
      return {disabled:true, hint:"Check the reviewer for each side."};
    if (!r.reviewer) complete = false;
    for (const [key, expected] of Object.entries(bilateralFindings)) {
      const actual = selected(r,key);
      if (actual && actual !== expected)
        return {disabled:true, hint:"Different or uncertain findings recorded. Use the individual fields."};
      if (!actual) complete = false;
    }
  }
  return {disabled:complete, complete, who};
}
function refreshQuickReview() {
  const ap = batch === "ap60";
  const last = el("choice").selectedIndex === sets[batch].size - 1;
  const who = el("reviewer").value.trim();
  el("quickReview").hidden = ap;
  const state = quickState();
  el("bothClear").disabled = state.disabled;
  el("bothClear").textContent = state.complete ? "✓ Both knees confirmed" :
    last ? "Confirm both knees" : "Confirm both knees & next →";
  el("quickHint").hidden = !state.hint;
  el("quickHint").textContent = state.hint || "";
  for (const b of el("projection").children) b.disabled = ap && !who;
  el("projectionHint").hidden = !ap;
  el("projectionHint").textContent = !who ? "Enter reviewer initials to select a projection." :
    last ? "Last film. Select a projection to save." :
    "Add any notes first. Selecting a projection saves and opens the next film.";
  const prior = undoByBatch.get(batch);
  el("undoRow").hidden = el("undoBoth").hidden = !prior;
  el("undoBoth").disabled = switching;
  el("lastApproval").textContent = prior ? prior.code + " · " + prior.label : "";
}
function invalidateApproval() {
  if (undoByBatch.get(batch)?.code === code) undoByBatch.delete(batch);
}
async function approve(values, label) {
  const who = el("reviewer").value.trim();
  if (loading || switching || !who) return;
  const next = el("choice").options[el("choice").selectedIndex + 1]?.value;
  undoByBatch.set(batch, {code, label, before: rows.map(r => ({...r}))});
  for (const r of rows) {
    Object.assign(r, values);
    if (!r.reviewer) r.reviewer = who;
  }
  paint();
  switching = true;
  lock();
  changed();
  const saved = await flush();
  switching = false;
  if (saved && next) show(batch, next);
  else lock();
}
el("bothClear").onclick = e => {
  if (e.detail > 1 || quickState().disabled) return;
  approve(bilateralFindings, "Both knees confirmed");
};
el("undoBoth").onclick = async () => {
  const prior = undoByBatch.get(batch);
  if (switching || !prior) return;
  switching = true;
  lock();
  // Save any draft on the newly displayed film before switching back.
  if (prior.code !== code && !await flush()) {
    switching = false;
    lock();
    return;
  }
  undoByBatch.delete(batch);
  sets[batch].set(prior.code, prior.before);
  show(batch, prior.code);
  changed();
  await flush();
  switching = false;
  lock();
};
function progress() {
  refreshQuickReview();
  const items = sets[batch], all = [...items.values()];
  const n = all.filter(answered).length;
  el("count").textContent = n + " of " + all.length + " answered";
  el("progress").style.width = (n / all.length * 100) + "%";
  for (const option of el("choice").options) {
    const entry = items.get(option.value);
    option.textContent = (answered(entry) ? "✓ " : started(entry) ? "· " : "") + option.value;
  }
  const issue = problem(rows) || (started(rows) && rows.some(r => !r.reviewer.trim())
    ? "Enter reviewer initials to finish this film." : "");
  el("issues").textContent = issue;
  el("issues").hidden = !issue;
  el("jump").disabled = switching || !all.some(r => !answered(r) && r !== rows);
}
// Serialise saves. If another edit arrives during the disk write, flush that
// revision too. A failed write leaves the current form on screen for retry.
async function flush() {
  clearTimeout(timer);
  if (inFlight) return inFlight;
  if (!dirty) return true;
  inFlight = (async () => {
    while (dirty) {
      dirty = false;
      status("Saving…");
      try {
        await ask({action:"save", batch, code, rows:rows.map(r => ({...r}))});
      } catch {
        dirty = true;
        status("Unsaved changes", "error");
        el("error").textContent = "Could not save. Check for an external edit or disk error before retrying.";
        el("error").hidden = false;
        return false;
      }
    }
    el("error").hidden = true;
    status(answered(rows) ? "Saved locally" : "Draft saved locally");
    return true;
  })();
  try { return await inFlight; }
  finally { inFlight = null; }
}
function changed(wait = 0) {
  dirty = true;
  clearTimeout(timer);
  status("Saving…");
  timer = setTimeout(flush, wait);
  progress();
}
async function finishReview() {
  document.body.inert = true;
  const ok = await flush();
  if (!ok) document.body.inert = false;
  return ok;
}
function update(key, value, side, wait = 0) {
  if (loading || switching) return;
  invalidateApproval();
  for (const r of rows) {
    if (!side || r.side === side) put(r, key, value);
    if (!r.reviewer && initials) r.reviewer = initials;
  }
  changed(wait);
}
el("reviewer").oninput = e => {
  invalidateApproval();
  initials = e.target.value.trim();
  if (!loading && !switching && (started(rows) || rows.some(r => r.reviewer))) {
    rows.forEach(r => { r.reviewer = initials; });
    changed(220);
  } else refreshQuickReview();
};
const controls = [];
const options = {
  projection: [["PA","PA"],["AP","AP"],["indeterminate","Indeterminate"]],
  bilateral: [["yes","Yes"],["no","No"],["uncertain","Unsure"]],
  markers: [["clear","Clear"],["missing","Missing"],["conflicting","Conflicting"],["uncertain","Unsure"]],
  hardware: [["none","None"],["nonobscuring","Nonobscuring"],["obscuring","Obscuring"],["arthroplasty","Arthroplasty"],["uncertain","Unsure"]],
  binary: [["1","Yes"],["0","No"],["?","?"]]
};
function choices(node, key, label, entries, side) {
  node.className = "segment";
  node.setAttribute("role","group");
  node.setAttribute("aria-label",label);
  for (const [val, text] of entries) {
    const b = document.createElement("button");
    b.textContent = text;
    b.dataset.value = val;
    b.title = val === "?" ? "Unresolved · keep audit field blank" : "Click again to clear";
    if (val === "?") b.setAttribute("aria-label","Unresolved");
    b.onclick = e => {
      const value = b.getAttribute("aria-pressed") === "true" ? "" : val;
      if (batch === "ap60" && key === "projection") {
        if (e.detail > 1) return;
        if (value) return approve({projection:value}, text);
      }
      update(key, value, side);
      paint();
    };
    node.append(b);
  }
  controls.push({node,key,side,buttons:true});
}
choices(el("projection"), "projection","Film projection",options.projection);
choices(el("bilateral"), "bilateral","Bilateral film",options.bilateral);
function sideControl(side, key, label, entries) {
  const id = side + "-" + key;
  const cell = document.createElement("div");
  const caption = document.createElement("label");
  caption.textContent = label;
  const binary = entries === options.binary;
  const node = document.createElement(binary ? "div" : entries ? "select" : "textarea");
  node.id = id;
  const name = (side === "R" ? "Patient right " : "Patient left ") + label;
  if (binary) choices(node, key, name, entries, side);
  else {
    caption.htmlFor = id;
    node.setAttribute("aria-label", name);
    if (entries) {
      node.add(new Option("Choose…",""));
      entries.forEach(([v,t]) => node.add(new Option(t,v)));
      node.onchange = () => update(key,node.value,side);
    } else {
      node.rows = 2;
      node.maxLength = 3000;
      node.spellcheck = false;
      node.placeholder = "Optional · no IDs";
      node.oninput = () => update(key,node.value,side,240);
    }
    controls.push({node,key,side});
  }
  cell.append(caption,node);
  el("sides").append(cell);
}
for (const [title, hint] of [["Patient right","Normally on screen left"],["Patient left","Normally on screen right"]]) {
  const head = document.createElement("div"), sub = document.createElement("span");
  head.className = "side";
  head.textContent = title;
  sub.textContent = hint;
  head.append(sub);
  el("sides").append(head);
}
for (const [key, label, entries] of [
  ["side_markers","Side marker", options.markers],
  ["hardware","Hardware",options.hardware],
  ["pa_ok","Usable PA?",options.binary],
  ["native","Native knee?",options.binary],
  ["notes","Notes"]
]) for (const s of ["R","L"]) sideControl(s,key,label,entries);
el("apnotes").oninput = e => update("notes",e.target.value,null,240);

function paint() {
  for (const {node,key,side,buttons} of controls) {
    if (batch === "ap60" && key !== "projection") continue;
    const rr = side ? rows.filter(r => r.side === side) : rows;
    const r = rr[0];
    const val = key === "notes" ? cleanNotes(r) : selected(r,key);
    if (buttons) {
      for (const b of node.children) b.setAttribute("aria-pressed",String(rr.every(x => selected(x,key) === b.dataset.value)));
    } else {
      if (node.tagName === "SELECT" && val && ![...node.options].some(o => o.value === val))
        node.add(new Option(val,val));
      if (node.value !== val) node.value = val;
    }
  }
  if (batch === "ap60") el("apnotes").value = rows[0].notes;
}
const pane = el("viewport"), stage = el("stage");
let pic = null, fit = true, scale = 1, drag = null;
function zoom(z) {
  if (!pic || !pic.naturalWidth) return;
  const x = (pane.scrollLeft+pane.clientWidth/2)/pane.scrollWidth;
  const y = (pane.scrollTop+pane.clientHeight/2)/pane.scrollHeight;
  const ratio = Math.min((pane.clientWidth-2)/pic.naturalWidth,(pane.clientHeight-2)/pic.naturalHeight,1);
  fit = z === null;
  scale = fit ? ratio : Math.max(Math.min(.05,ratio),Math.min(8,z));
  pic.style.width = Math.max(1,Math.round(pic.naturalWidth*scale))+"px";
  pane.scrollLeft = pane.scrollWidth*x-pane.clientWidth/2;
  pane.scrollTop = pane.scrollHeight*y-pane.clientHeight/2;
  el("scale").textContent = Math.round(100*scale)+"%";
  el("fit").setAttribute("aria-pressed",String(fit));
  el("actual").setAttribute("aria-pressed",String(!fit && scale === 1));
}
function tone() {
  el("level").textContent = el("contrast").value+"%";
  if (pic) pic.style.filter = "contrast("+el("contrast").value+"%)";
}
el("fit").onclick = () => zoom(null);
el("actual").onclick = () => zoom(1);
el("minus").onclick = () => zoom(scale/1.3);
el("plus").onclick = () => zoom(scale*1.3);
el("contrast").oninput = tone;
el("reset").onclick = () => {el("contrast").value = 100; tone(); zoom(null);};
window.onresize = () => {if (fit) zoom(null);};
pane.onpointerdown = e => {
  if (e.target !== pic || e.button !== 0) return;
  pane.setPointerCapture(e.pointerId);
  drag = [e.clientX+pane.scrollLeft,e.clientY+pane.scrollTop];
};
pane.onpointermove = e => {
  if (!drag) return;
  pane.scrollLeft = drag[0]-e.clientX;
  pane.scrollTop = drag[1]-e.clientY;
};
pane.onlostpointercapture = () => {drag = null;};

function lock() {
  const idx = el("choice").selectedIndex;
  for (const id of ["form","reviewer","save","advance"]) el(id).disabled = loading || switching;
  for (const id of ["choice","review40","ap60"]) el(id).disabled = switching;
  el("prev").disabled = switching || idx <= 0;
  el("next").disabled = switching || idx === sets[batch].size-1;
  el("advance").textContent = idx === sets[batch].size-1 ? "Save & finish" : "Save & next →";
  progress();
}
function show(nextBatch,nextCode) {
  batch = nextBatch;
  code = cursors[batch] = nextCode;
  rows = sets[batch].get(code);
  loading = true;
  const ap = batch === "ap60";
  for (const k of ["review40","ap60"]) el(k).setAttribute("aria-pressed",String(k === batch));
  el("title").textContent = ap ? "Projection review" : "Screening review";
  el("apInfo").hidden = el("ap").hidden = !ap;
  el("full").hidden = el("orientation").hidden = ap;
  el("reviewer").value = rows[0].reviewer || initials;
  const choice = el("choice");
  choice.replaceChildren();
  for (const c of sets[batch].keys()) choice.add(new Option(c,c));
  choice.value = code;
  el("index").textContent = (choice.selectedIndex+1)+" / "+sets[batch].size;
  el("panel").scrollTop = 0;
  status(started(rows) ? answered(rows) ? "Saved locally" : "Draft saved locally" : "Autosave on");
  el("error").hidden = true;
  paint();
  lock();
  drag = null;
  stage.textContent = "Loading…";
  el("size").textContent = el("scale").textContent = "";
  const image = new Image();
  pic = image;
  image.draggable = false;
  image.alt = code;
  image.onload = () => {
    if (pic !== image) return;
    stage.replaceChildren(image);
    el("size").textContent = image.naturalWidth+" × "+image.naturalHeight;
    zoom(null);
    tone();
    loading = false;
    lock();
  };
  image.onerror = () => {
    if (pic !== image) return;
    stage.textContent = "Film unavailable. Review disabled.";
    status("Image could not be loaded","error");
  };
  image.src = "oai-film://local/" + batch + "/" + code + ".png";
}
function unfinished(b) {
  const entries = [...sets[b].entries()];
  const i = entries.findIndex(([c]) => c === cursors[b]);
  return [...entries.slice(i+1),...entries.slice(0,i+1)].find(([,rs]) => !answered(rs))?.[0];
}
async function go(b,c) {
  if (switching || !sets[b]?.has(c)) return;
  switching = true;
  el("choice").value = code;
  lock();
  const ok = await flush();
  switching = false;
  if (!ok) { lock(); return; }
  show(b,c);
}
function move(n) {
  const keys = [...sets[batch].keys()];
  return go(batch,keys[keys.indexOf(code)+n]);
}
for (const b of ["ap60","review40"]) el(b).onclick = () => {
  if (b !== batch) go(b,cursors[b] || unfinished(b) || sets[b].keys().next().value);
};
el("choice").onchange = e => go(batch,e.target.value);
el("prev").onclick = () => move(-1);
el("next").onclick = () => move(1);
el("save").onclick = async () => {
  if (await flush()) status(started(rows) ? answered(rows) ? "Saved locally" : "Draft saved locally" : "No changes to save");
};
el("advance").onclick = async () => {
  if (el("next").disabled) {
    if (await flush()) {
      const c = unfinished(batch);
      if (c && c !== code) go(batch,c);
      else status(c ? "Film unfinished" : "All answers saved");
    }
  } else move(1);
};
el("jump").onclick = () => go(batch,unfinished(batch));
window.onkeydown = e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    el("advance").click();
    return;
  }
  if (e.altKey || e.ctrlKey || e.metaKey || ["INPUT","SELECT","TEXTAREA"].includes(e.target.tagName)) return;
  const id = ({ArrowLeft:"prev",ArrowRight:"next","1":"actual",f:"fit","+":"plus","=":"plus","-":"minus"})[e.key];
  if (id) { e.preventDefault(); el(id).click(); }
};
async function init() {
  for (const b of ["review40","ap60"]) {
    const entry = sets[b] = new Map();
    const records = await ask({action:"read",batch:b});
    for (const r of records) {
      if (!entry.has(r.review_code)) entry.set(r.review_code,[]);
      entry.get(r.review_code).push(r);
    }
  }
  const b = unfinished("review40") ? "review40" : unfinished("ap60") ? "ap60" : "review40";
  show(b,unfinished(b) || sets[b].keys().next().value);
}
const initialized = init();
initialized.catch(() => {
  stage.textContent = "Could not open local review sets. Reopen OAI Review.";
  status("Review unavailable","error");
});
