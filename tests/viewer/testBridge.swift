// This file is compiled only into the temporary synthetic test app.
import WebKit

@MainActor
func runSyntheticTest(_ view: WKWebView) {
    let script = #"""
    const wait = async cond => {
      for (let i=0; i<150; ++i) {
        if (await cond()) return;
        await new Promise(resolve=>setTimeout(resolve,20));
      }
      throw Error("timed out "+document.querySelector("#saveStatus").textContent);
    };
    const check=(ok, text)=>{ if (!ok) throw Error(text); };
    const by = id => document.getElementById(id);
    const ready = c => !by("form").disabled && by("choice").value === c;
    const input = (id,v) => {
      const field=by(id);
      field.value=v;
      field.dispatchEvent(new Event(field.tagName==="SELECT"?"change":"input"));
    };
    const tap = (id,value) => by(id).querySelector('[data-value="'+value+'"]').click();
    const active = (id,value) => by(id).querySelector('[data-value="'+value+'"]').getAttribute("aria-pressed")==="true";
    const stored = async code => {
      const batch = code.startsWith("QA") ? "ap60" : "review40";
      const list = await window.webkit.messageHandlers.review.postMessage({action:"read",batch});
      return list.filter(r=>r.review_code===code);
    };
    const blank = list => list.length===2 && list.every(r=>Object.entries(r).every(
      ([key,value])=>["review_code","side"].includes(key) || value===""));
    const blankAP = list => list.length===1 && !list[0].reviewer && !list[0].projection && !list[0].notes;
    const confirmed = (code,who) => {
      check(ready(code) && by("reviewer").value===who,"current film and reviewer");
      check(active("projection","PA") && active("bilateral","yes"),"bilateral PA");
      for (const s of ["R","L"]) {
        check(by(s+"-side_markers").value==="clear" && by(s+"-hardware").value==="none","clear "+s);
        check(active(s+"-pa_ok","1") && active(s+"-native","1"),"confirmed "+s);
      }
    };
    const canUndo = () => by("undoBoth").getClientRects().length>0 && !by("undoBoth").matches(":disabled");
    const confirmBoth = async (code,who,destination) => {
      check(ready(code) && !by("quickReview").hidden && !by("bothClear").disabled,"shortcut available");
      by("bothClear").click();
      await wait(async ()=>{
        if (!ready(destination) || !canUndo()) return false;
        const list = await stored(code);
        return list.length===2 && list.every(r=>r.reviewer===who && r.projection==="PA" &&
          r.bilateral==="yes" && r.side_markers==="clear" && r.hardware==="none" &&
          r.pa_ok==="1" && r.native==="1");
      });
      check(ready(destination),"advance exactly one film, staying on the last");
    };
    const undoTo = async (code,restored) => {
      check(canUndo(),"undo available after autosave");
      by("undoBoth").click();
      await wait(async ()=>ready(code) && !canUndo() &&
        by("saveStatus").textContent==="Draft saved locally" && restored(await stored(code)));
    };
    const confirmAP = async (code,value,notes) => {
      check(ready(code) && by("quickReview").hidden && by("bothClear").disabled,"AP projection only");
      input("reviewer","TS");
      tap("projection",value);
      await wait(async ()=>{
        if (!ready("QA0002") || !canUndo()) return false;
        const list = await stored(code);
        return list.length===1 && list[0].reviewer==="TS" &&
          list[0].projection===value && list[0].notes===notes;
      });
      check(by("quickReview").hidden && by("bothClear").disabled,"AP shortcut stays hidden");
    };
    await wait(()=>!by("form").disabled);
    check(by("stage").children[0].naturalWidth===1200, "film loading");
    check(by("panel").scrollWidth<=by("panel").clientWidth,"panel overflow");
    if (reopen) {
      check(ready("PA013") && blank(await stored("PA013")),"resume untouched film");
      by("prev").click();
      await wait(()=>ready("PA012"));
      confirmed("PA012","DX");
      check(!canUndo() && by("L-notes").value==="Keep L","reopened confirmation");
      by("prev").click();
      await wait(()=>ready("PA011"));
      check(by("reviewer").value==="TS" && active("projection","PA"),"reviewer and projection");
      check(by("R-hardware").value==="nonobscuring" && by("L-hardware").value==="none","sides");
      check(active("R-pa_ok","?") && active("L-pa_ok","1") && active("L-native","0"),"side decisions");
      check(by("R-notes").value==='Synthetic, "example"\nsecond line',"note");
      by("ap60").click();
      await wait(()=>ready("QA0002"));
      check(by("quickReview").hidden,"no AP shortcut on reopen");
      by("prev").click();
      await wait(()=>ready("QA0001"));
      check(active("projection","indeterminate") && by("apnotes").value==="Test only","AP decisions");
      by("review40").click();
      await wait(()=>ready("PA011"));
      return "Reopened both saved forms successfully.";
    }
    check(ready("PA011") && !by("form").querySelector('[aria-pressed=true]'),"empty form");
    check(by("bothClear").disabled && !canUndo(),"initials required");
    input("reviewer","  ");
    check(by("bothClear").disabled,"whitespace is not initials");
    input("reviewer","TS");
    await confirmBoth("PA011","TS","PA012");
    check(blank(await stored("PA012")),"blank shortcut leaves other film untouched");
    await undoTo("PA011",blank);
    check(!by("form").querySelector('[aria-pressed=true]') && !canUndo(),"undo blank form");
    input("reviewer","TS");
    for (const [id,v] of [
      ["projection","AP"],["projection","indeterminate"],["bilateral","no"],
      ["bilateral","uncertain"],["R-side_markers","missing"],["L-side_markers","conflicting"],
      ["L-hardware","nonobscuring"],["R-hardware","arthroplasty"],
      ["R-pa_ok","?"],["L-native","?"],["L-pa_ok","0"],["R-native","0"]
    ]) {
      const select = by(id).tagName==="SELECT";
      if (select) input(id,v); else tap(id,v);
      check(by("bothClear").disabled,"blocked by "+id+" "+v);
      by("bothClear").click();
      check(select ? by(id).value===v : active(id,v),"retain conflicting answer");
      if (select) input(id,""); else tap(id,v);
      check(!by("bothClear").disabled,"re-enable after clearing "+id);
    }
    tap("projection","PA");
    tap("bilateral","yes");
    for (const s of ["R","L"]) {
      input(s+"-side_markers","clear");
      input(s+"-hardware",s==="R"?"nonobscuring":"none");
      tap(s+"-pa_ok",s==="R"?"?":"1");
      tap(s+"-native",s==="R"?"1":"0");
    }
    input("R-notes",'Synthetic, "example"\nsecond line');
    check(by("count").textContent.includes("1 of 3"), "count");
    by("advance").click();
    await wait(()=>ready("PA012"));
    check(!by("form").querySelector('[aria-pressed=true]') && !by("R-notes").value,"no decisions copied");
    input("reviewer","DX");
    input("R-side_markers","clear");
    tap("L-native","1");
    for (const s of ["R","L"]) input(s+"-notes","Keep "+s);
    await confirmBoth("PA012","DX","PA013");
    check(blank(await stored("PA013")) && !by("L-notes").value,"auto-advance keeps next film blank");
    await undoTo("PA012",list=>list.length===2 && list.every(r=>
      r.reviewer==="DX" && r.notes==="Keep "+r.side && !r.projection && !r.bilateral &&
      !r.hardware && !r.pa_ok && r.side_markers===(r.side==="R"?"clear":"") &&
      r.native===(r.side==="L"?"1":"")));
    check(by("R-notes").value==="Keep R" && by("L-notes").value==="Keep L","keep separate notes");
    check(by("R-side_markers").value==="clear" && active("L-native","1") &&
      !active("R-native","1") && !active("projection","PA"),"undo repaints matching partial answers");
    await confirmBoth("PA012","DX","PA013");
    by("prev").click();
    await wait(()=>ready("PA012"));
    confirmed("PA012","DX");
    check(canUndo(),"navigation alone preserves undo");
    tap("L-pa_ok","1");
    check(!canUndo() && !active("L-pa_ok","1"),"manual edit on approved film expires undo");
    await confirmBoth("PA012","DX","PA013");
    const prior = await stored("PA012");
    check(blank(await stored("PA013")),"last film untouched before explicit approval");
    await confirmBoth("PA013","DX","PA013");
    confirmed("PA013","DX");
    await undoTo("PA013",blank);
    const previous = await stored("PA012");
    check(prior.every((r,i)=>Object.keys(r).every(k=>previous[i][k]===r[k])),
      "undo of consecutive approvals affects only the last film");
    by("prev").click();
    await wait(()=>ready("PA012"));
    confirmed("PA012","DX");
    by("ap60").click();
    await wait(()=>ready("QA0001"));
    check(by("full").hidden && !by("ap").hidden && !by("apnotes").value,"AP form");
    check(by("quickReview").hidden && by("bothClear").disabled,"AP has no shortcut");
    await confirmAP("QA0001","AP","");
    check(blankAP(await stored("QA0002")),"AP auto-advance does not edit next film");
    by("review40").click();
    await wait(()=>ready("PA012"));
    check(!canUndo(),"pending projection undo stays in AP queue");
    by("ap60").click();
    await wait(()=>ready("QA0002"));
    await undoTo("QA0001",blankAP);
    check(!active("projection","AP") && !by("apnotes").value,"AP undo restores prior film");
    input("reviewer","TS");
    input("apnotes","Test only");
    await confirmAP("QA0001","indeterminate","Test only");
    check(!by("apnotes").value,"AP note stays on submitted film");
    await confirmAP("QA0002","PA","");
    check(ready("QA0002") && active("projection","PA"),"last projection stays put");
    await undoTo("QA0002",blankAP);
    const submitted = await stored("QA0001");
    check(submitted[0].projection==="indeterminate" && submitted[0].notes==="Test only",
      "latest AP undo preserves the prior submission");
    check(await finishReview(),"close flush");
    return "Both synthetic film sets, autosave, navigation and close passed.";
    """#
    let reopen = CommandLine.arguments.contains("--reopen")
    view.callAsyncJavaScript(script, arguments:["reopen":reopen], in:nil, in:.page) { result in
        switch result {
        case .success(let response):
            print(response)
            if let dir = ProcessInfo.processInfo.environment["OAI_TEST_PREVIEW"] {
                view.takeSnapshot(with: nil) { image, _ in
                    if let data = image?.tiffRepresentation,
                       let png = NSBitmapImageRep(data:data)?.representation(using:.png, properties:[:]) {
                        try? png.write(to:URL(fileURLWithPath:dir).appendingPathComponent(reopen ? "reopened.png":"preview.png"))
                    }
                    exit(0)
                }
            } else { exit(0) }
        case .failure(let error):
            print("Synthetic page check failed", error as NSError)
            exit(1)
        }
    }
}
