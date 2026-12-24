import AppKit
import WebKit

// A file-backed Mac viewer. The web view has no browser storage, server, or remote origin.
private let queues = ["review40", "ap60"]
private let verifying = CommandLine.arguments.contains("--verify")

private final class ReviewWindow: NSObject, NSApplicationDelegate, NSWindowDelegate,
    WKNavigationDelegate, WKURLSchemeHandler, WKScriptMessageHandlerWithReply {
    let root = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("private", isDirectory: true)
    var stores = [String: ReviewStore]()
    var sources = [String: URL]()
    var window: NSWindow!
    var web: WKWebView!
    var ready = false
    var checkingClose = false

    func applicationDidFinishLaunching(_ note: Notification) {
        umask(0o077)
        do {
            for name in queues {
                let base = root.appendingPathComponent(name, isDirectory: true)
                let images = base.appendingPathComponent("review_images", isDirectory: true)
                guard images.resolvingSymlinksInPath().path == images.standardizedFileURL.path else {
                    throw CocoaError(.fileReadInvalidFileName)
                }
                let store = try ReviewStore(folder: base, apTagged: name == "ap60")
                let codes = Set(store.snapshot().compactMap { $0["review_code"] })
                #if !SELFTEST
                guard codes.count == (name == "ap60" ? 60 : 40) else {
                    throw CocoaError(.fileReadCorruptFile)
                }
                #endif
                for code in codes {
                    let file = images.appendingPathComponent(code + ".png")
                    let values = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
                    guard values.isRegularFile == true, values.isSymbolicLink == false else {
                        throw CocoaError(.fileReadCorruptFile)
                    }
                    sources["/\(name)/\(code).png"] = file.resolvingSymlinksInPath()
                }
                stores[name] = store
            }
        } catch {
            if verifying { print("Could not open the local review sets."); exit(1) }
            #if SELFTEST
            print("Could not load synthetic inputs")
            exit(1)
            #else
            let alert = NSAlert()
            alert.messageText = "Could not load both review sets"
            alert.informativeText = "Keep this app in the local tools folder. Check the two review CSVs and their review_images folders. No changes were made."
            alert.runModal()
            NSApp.terminate(nil)
            return
            #endif
        }
        let main = NSMenu()
        let item = NSMenuItem()
        main.addItem(item)
        let appMenu = NSMenu()
        item.submenu = appMenu
        appMenu.addItem(withTitle: "Quit OAI Review", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = NSMenu(title: "Edit")
        main.addItem(withTitle: "Edit", action: nil, keyEquivalent: "").submenu = edit
        for (title, action, key) in [("Undo", "undo:", "z"), ("Redo", "redo:", "Z"),
                                     ("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
                                     ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")] {
            edit.addItem(withTitle: title, action: Selector(action), keyEquivalent: key)
        }
        NSApp.mainMenu = main

        let cfg = WKWebViewConfiguration()
        if verifying { cfg.preferences.inactiveSchedulingPolicy = .none }
        #if SELFTEST
        cfg.preferences.inactiveSchedulingPolicy = .none
        #endif
        cfg.websiteDataStore = .nonPersistent()
        cfg.userContentController.addScriptMessageHandler(self, contentWorld: .page, name: "review")
        cfg.setURLSchemeHandler(self, forURLScheme: "oai-film")
        web = WKWebView(frame: .zero, configuration: cfg)
        web.navigationDelegate = self
        web.allowsLinkPreview = false
        let bounds = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1340, height: 830)
        let rect = NSRect(x: 0, y: 0, width: min(bounds.width - 24, 1640),
                          height: min(bounds.height - 58, 1060))
        window = NSWindow(contentRect: rect, styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "OAI Review"
        window.isReleasedWhenClosed = false
        window.isRestorable = false
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentMinSize = NSSize(width: 900, height: 560)
        window.contentView = web
        window.delegate = self
        window.center()
        #if !SELFTEST
        if !verifying {
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
        }
        #else
        window.alphaValue = 0.01
        window.ignoresMouseEvents = true
        window.orderBack(nil)
        #endif
        let page = Bundle.main.url(forResource: "review", withExtension: "html")!
        web.loadFileURL(page, allowingReadAccessTo: page)
    }

    // Only the bundled page may navigate. Images are served from an exact allowlist.
    func webView(_ view: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        let valid = !ready && action.targetFrame?.isMainFrame == true &&
                    action.request.url?.isFileURL == true &&
                    action.request.url?.path == Bundle.main.url(forResource: "review", withExtension: "html")?.path
        decisionHandler(valid ? .allow : .cancel)
    }
    func webView(_ view: WKWebView, start task: WKURLSchemeTask) {
        guard let url = task.request.url, url.host == "local",
              let file = sources[url.path],
              file.resolvingSymlinksInPath().path == file.path,
              let data = try? Data(contentsOf: file) else {
            task.didFailWithError(URLError(.fileDoesNotExist))
            return
        }
        task.didReceive(URLResponse(url: url, mimeType: "image/png", expectedContentLength: data.count,
                                    textEncodingName: nil))
        task.didReceive(data)
        task.didFinish()
    }
    func webView(_ view: WKWebView, stop task: WKURLSchemeTask) {}

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage,
                               replyHandler reply: @escaping (Any?, String?) -> Void) {
        guard message.frameInfo.isMainFrame, let body = message.body as? [String: Any],
              let batch = body["batch"] as? String, let store = stores[batch] else {
            reply(nil, "Invalid review request")
            return
        }
        switch body["action"] as? String {
        case "read":
            reply(store.snapshot(), nil)
        case "save":
            guard !verifying, let code = body["code"] as? String,
                  let rows = body["rows"] as? [[String: String]] else {
                reply(nil, "Invalid film entry")
                return
            }
            do {
                try store.save(code: code, rows: rows)
                reply(true, nil)
            } catch {
                reply(nil, "Check for an external edit or a disk error.")
            }
        default:
            reply(nil, "Unknown request")
        }
    }

    func webView(_ view: WKWebView, didFinish navigation: WKNavigation!) {
        ready = true
        if verifying {
            // Never expose film names, decisions or image data in diagnostic output.
            let check = """
            await initialized;
            await pic.decode();
            let total = 0;
            for (const [group, films] of Object.entries(sets)) {
                for (const key of films.keys()) {
                    const test = new Image();
                    test.src = "oai-film://local/" + group + "/" + key + ".png";
                    await test.decode();
                    if (!test.naturalWidth || !test.naturalHeight) return -1;
                    total++;
                }
            }
            return total;
            """
            view.callAsyncJavaScript(check, arguments: [:], in: nil, in: .page) { result in
                guard case let .success(value) = result, let number = value as? Int,
                      number == self.sources.count else {
                    print("One or more review images could not be verified.")
                    exit(1)
                }
                print("Validated both forms and decoded all \(number) review images. Saving disabled.")
                exit(0)
            }
            return
        }
        #if SELFTEST
        runSyntheticTest(view)
        #endif
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        NSApp.terminate(nil)
        return false
    }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard ready && web != nil else { return .terminateNow }
        if checkingClose { return .terminateLater }
        checkingClose = true
        web.callAsyncJavaScript("return await finishReview()", arguments: [:], in: nil, in: .page) { result in
            self.checkingClose = false
            if case let .success(value) = result, (value as? Bool) == true {
                sender.reply(toApplicationShouldTerminate: true)
                return
            }
            let alert = NSAlert()
            alert.messageText = "Changes may be unsaved"
            alert.informativeText = "Keep the window open to review the current entries, or discard unsaved changes and quit."
            alert.addButton(withTitle: "Keep open")
            alert.addButton(withTitle: "Discard and quit")
            let quit = alert.runModal() == .alertSecondButtonReturn
            if !quit { self.web.evaluateJavaScript("document.body.inert=false") }
            sender.reply(toApplicationShouldTerminate: quit)
        }
        return .terminateLater
    }
}

let application = NSApplication.shared
private let delegate = ReviewWindow()
application.delegate = delegate
#if SELFTEST
application.setActivationPolicy(.prohibited)
#else
application.setActivationPolicy(verifying ? .prohibited : .regular)
#endif
application.run()
