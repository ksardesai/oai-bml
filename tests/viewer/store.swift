// swiftc viewer/ReviewStore.swift tests/viewer/store.swift -o /tmp/review-store-test
// /tmp/review-store-test
import Darwin
import Foundation

@main
private struct StoreTests {
    private enum Failure: Error { case expectedRejection }

    static func rejected(_ action: () throws -> Void) throws {
        do { try action() } catch { return }
        throw Failure.expectedRejection
    }

    static func main() {
        do {
            try exercise()
            print("Synthetic review store checks passed.")
        } catch {
            print("Synthetic review store check failed.")
            exit(1)
        }
    }

    static func exercise() throws {
        let fm = FileManager.default
        let folder = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: folder) }
        let input = folder.appendingPathComponent("review.csv")
        let backup = folder.appendingPathComponent("review.original.csv")
        let apHeader = "review_code,reviewer,projection,notes\r\n"
        let untouched = "QA0001,\"Zoë\",,\"a,\"\"b\"\"\r\nc\""
        let original = Data(("\u{feff}" + apHeader + "QA0002,,,\r\n" + untouched).utf8)
        try original.write(to: input)
        let ap = try ReviewStore(folder: folder, apTagged: true)
        let stale = try ReviewStore(folder: folder, apTagged: true)
        let first = ap.snapshot()
        precondition(first[1]["notes"] == "a,\"b\"\r\nc")
        try ap.save(code: "QA0002", rows: [first[0]])
        precondition(!fm.fileExists(atPath: backup.path))
        var edited = first[0]
        edited["notes"] = "comma, \"quote\"\r\nnext line\nλ"
        try ap.save(code: "QA0002", rows: [edited])
        let saved = try Data(contentsOf: input)
        precondition(saved.starts(with: [239, 187, 191]))
        precondition(saved.suffix(untouched.utf8.count).elementsEqual(untouched.utf8))
        for file in [backup, input] {
            let attributes = try fm.attributesOfItem(atPath: file.path)
            precondition(attributes[.posixPermissions] as? Int == 0o600)
        }
        try rejected { try stale.save(code: "QA0002", rows: [edited]) }
        let reopened = try ReviewStore(folder: folder, apTagged: true)
        precondition(reopened.snapshot() == [edited, first[1]])
        edited["notes"] = "second edit"
        try reopened.save(code: "QA0002", rows: [edited])
        let preserved = try Data(contentsOf: backup)
        precondition(preserved == original)
        try original.write(to: input)
        try rejected { try reopened.save(code: "QA0002", rows: [first[0]]) }
        let external = try Data(contentsOf: input)
        precondition(external == original)

        let paHeader = "review_code,side,reviewer,projection,bilateral,side_markers,hardware,pa_ok,native,notes\n"
        let right = "PA011,R,,,,,,,,\n"
        let left = "PA011,L,,,,,,,,\n"
        try fm.removeItem(at: backup)
        try Data((paHeader + right + left).utf8).write(to: input)
        let pa = try ReviewStore(folder: folder, apTagged: false)
        let pair = pa.snapshot()
        try rejected { try pa.save(code: "PA011", rows: [pair[0]]) }
        try rejected { try pa.save(code: "PA011", rows: [pair[0], pair[0]]) }
        try rejected { try pa.save(code: "PA012", rows: pair) }
        for (key, value) in [
            ("review_code", "PA012"), ("side", "X"), ("extra", "value"),
            ("native", "yes"), ("pa_ok", "2"),
        ] {
            var invalid = pair
            invalid[0][key] = value
            try rejected { try pa.save(code: "PA011", rows: invalid) }
        }
        var missing = pair
        missing[0].removeValue(forKey: "reviewer")
        try rejected { try pa.save(code: "PA011", rows: missing) }
        precondition(!fm.fileExists(atPath: backup.path))
        var valid = pair
        valid[0]["native"] = "1"
        valid[1]["pa_ok"] = "0"
        try pa.save(code: "PA011", rows: valid.reversed())
        let reloaded = try ReviewStore(folder: folder, apTagged: false)
        precondition(reloaded.snapshot() == valid)
        for fixture in [
            paHeader + right, paHeader + right + right, paHeader + left + left,
            apHeader + "QA0001,,,\nQA0001,,,\n", apHeader + "QA123,,,\n",
            apHeader + "QA0001,,,\"bad", apHeader + "QA0001,,,\"bad\"field",
            "review_code,reviewer,side,notes\nQA0001,,,\n",
        ] {
            try Data(fixture.utf8).write(to: input)
            try rejected {
                _ = try ReviewStore(folder: folder, apTagged: !fixture.hasPrefix(paHeader))
            }
        }
        try fm.removeItem(at: input)
        try fm.createSymbolicLink(at: input, withDestinationURL: backup)
        try rejected { _ = try ReviewStore(folder: folder, apTagged: false) }
        try fm.removeItem(at: input)
        try fm.moveItem(at: backup, to: input)
        try fm.createSymbolicLink(at: backup, withDestinationURL: input)
        try rejected { _ = try ReviewStore(folder: folder, apTagged: false) }
        try fm.removeItem(at: backup)
        let alias = folder.appendingPathComponent("alias")
        try fm.createSymbolicLink(at: alias, withDestinationURL: folder)
        try rejected { _ = try ReviewStore(folder: alias, apTagged: false) }
    }
}
