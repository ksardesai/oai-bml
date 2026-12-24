import Darwin
import Foundation

/// Local review decisions only. All errors are independent of filenames and field values.
final class ReviewStore {
    private enum Problem: LocalizedError {
        case malformed, invalidEdit, inaccessible, changed, busy

        var errorDescription: String? {
            switch self {
            case .malformed: return "Invalid review form. Check the header, codes and sides."
            case .invalidEdit: return "Check the film, sides and decision values before saving."
            case .inaccessible: return "Cannot access a safe, local review file."
            case .changed: return "The review changed elsewhere. Reopen it before editing."
            case .busy: return "Another save is in progress. Try again."
            }
        }
    }

    private static let ap = ["review_code", "reviewer", "projection", "notes"]
    private static let pa = [
        "review_code", "side", "reviewer", "projection", "bilateral",
        "side_markers", "hardware", "pa_ok", "native", "notes",
    ]
    private static let filename = "review.csv"
    private static let backup = "review.original.csv"
    private let folder: URL
    private let columns: [String]
    private let mutex = NSLock()
    private var document: Document
    private var fileID: FileID

    private struct FileID: Equatable {
        let device: dev_t
        let inode: ino_t

        init(_ info: stat) {
            device = info.st_dev
            inode = info.st_ino
        }
    }

    init(folder: URL, apTagged: Bool) throws {
        self.folder = folder
        columns = apTagged ? Self.ap : Self.pa
        let directory = try Self.openFolder(folder)
        defer { close(directory) }
        _ = try Self.hasBackup(directory)
        let (bytes, id) = try Self.read(directory)
        document = try Document(bytes, columns: columns)
        fileID = id
    }

    func snapshot() -> [[String: String]] {
        mutex.lock()
        defer { mutex.unlock() }
        return document.rows
    }

    func save(code: String, rows: [[String: String]]) throws {
        mutex.lock()
        defer { mutex.unlock() }
        let indices = document.rows.indices.filter { document.rows[$0]["review_code"] == code }
        guard !indices.isEmpty, indices.count == rows.count,
              rows.allSatisfy({ $0["review_code"] == code && Set($0.keys) == Set(columns) })
        else { throw Problem.invalidEdit }

        // Replace only changed records. Keep the BOM, delimiters, quoting and all
        // other records byte-for-byte, even if a note spans multiple lines.
        var updated = document.bytes
        for i in indices.reversed() {
            let old = document.rows[i]
            guard let row = rows.first(where: { $0["side"] == old["side"] }) else {
                throw Problem.invalidEdit
            }
            for key in ["pa_ok", "native"] where old[key] != row[key] {
                guard let value = row[key], ["", "0", "1"].contains(value) else {
                    throw Problem.invalidEdit
                }
            }
            if row != old {
                let line = columns.map { Self.quote(row[$0]!) }.joined(separator: ",")
                updated.replaceSubrange(document.ranges[i], with: line.utf8)
            }
        }
        let directory = try Self.openFolder(folder)
        defer { close(directory) }
        // A lock on the directory survives atomic replacement of the CSV inode.
        guard flock(directory, LOCK_EX | LOCK_NB) == 0 else { throw Problem.busy }
        func checkCurrent() throws {
            let (bytes, id) = try Self.read(directory)
            guard id == fileID && bytes == document.bytes else { throw Problem.changed }
        }
        try checkCurrent()
        if updated == document.bytes { return }
        let replacement = try Document(updated, columns: columns)
        if try !Self.hasBackup(directory) {
            _ = try Self.publish(document.bytes, in: directory, original: true, check: checkCurrent)
        }
        fileID = try Self.publish(updated, in: directory, original: false, check: checkCurrent)
        document = replacement
    }

    private static func quote(_ text: String) -> String {
        guard text.utf8.contains(where: { [34, 44, 13, 10].contains($0) }) else { return text }
        return "\"" + text.replacingOccurrences(of: "\"", with: "\"\"", options: .literal) + "\""
    }

    private struct Document {
        let bytes: Data
        var rows: [[String: String]] = []
        var ranges: [Range<Int>] = []

        init(_ data: Data, columns: [String]) throws {
            bytes = data
            let apTagged = columns == ReviewStore.ap
            let expected: Set<String> = apTagged ? [""] : ["R", "L"]
            var sides = [String: Set<String>]()
            // CSV delimiters are ASCII bytes. CRLF inside quotes is field content.
            var cursor = data.starts(with: [0xef, 0xbb, 0xbf]) ? 3 : 0
            var header = true
            while cursor < data.count {
                let start = cursor
                var fields = [String]()
                while true {
                    var field = [UInt8]()
                    if cursor < data.count && data[cursor] == 34 {
                        cursor += 1
                        while true {
                            guard cursor < data.count else { throw Problem.malformed }
                            let byte = data[cursor]
                            cursor += 1
                            if byte == 34 {
                                if cursor == data.count || data[cursor] != 34 { break }
                                cursor += 1
                            }
                            field.append(byte)
                        }
                    } else {
                        while cursor < data.count && ![44, 13, 10].contains(data[cursor]) {
                            guard data[cursor] != 34 else { throw Problem.malformed }
                            field.append(data[cursor])
                            cursor += 1
                        }
                    }
                    guard let text = String(bytes: field, encoding: .utf8) else {
                        throw Problem.malformed
                    }
                    fields.append(text)
                    if cursor == data.count || data[cursor] != 44 { break }
                    cursor += 1
                }
                guard fields.count == columns.count else { throw Problem.malformed }
                if header {
                    guard fields == columns else { throw Problem.malformed }
                    header = false
                } else {
                    let code = fields[0]
                    let side = apTagged ? "" : fields[1]
                    guard code.hasPrefix(apTagged ? "QA" : "PA"),
                          code.utf8.count == (apTagged ? 6 : 5),
                          code.utf8.dropFirst(2).allSatisfy({ (48...57).contains($0) }),
                          expected.contains(side),
                          sides[code, default: []].insert(side).inserted
                    else { throw Problem.malformed }
                    rows.append(Dictionary(uniqueKeysWithValues: zip(columns, fields)))
                    ranges.append(start..<cursor)
                }
                if cursor < data.count {
                    let byte = data[cursor]
                    guard byte == 10 || byte == 13 else { throw Problem.malformed }
                    cursor += 1
                    if byte == 13 && cursor < data.count && data[cursor] == 10 { cursor += 1 }
                }
            }
            guard !rows.isEmpty, sides.values.allSatisfy({ $0 == expected }) else {
                throw Problem.malformed
            }
        }
    }

    private static func openFolder(_ folder: URL) throws -> Int32 {
        guard folder.isFileURL, (folder.host ?? "").isEmpty else { throw Problem.inaccessible }
        var path = folder.path
        guard !path.utf8.contains(0) else { throw Problem.inaccessible }
        // macOS exposes its temporary directories through these system aliases.
        if path.hasPrefix("/var/") || path.hasPrefix("/tmp/") { path = "/private" + path }
        let fd = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW_ANY)
        guard fd >= 0 else { throw Problem.inaccessible }
        return fd
    }

    private static func hasBackup(_ directory: Int32) throws -> Bool {
        var info = stat()
        if fstatat(directory, backup, &info, AT_SYMLINK_NOFOLLOW) != 0 {
            if errno == ENOENT { return false }
            throw Problem.inaccessible
        }
        guard info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1,
              info.st_mode & 0o777 == 0o600 else { throw Problem.inaccessible }
        return true
    }

    private static func read(_ directory: Int32) throws -> (Data, FileID) {
        let flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_SHLOCK
        let fd = openat(directory, filename, flags)
        guard fd >= 0 else { throw Problem.inaccessible }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
              info.st_nlink == 1 else { throw Problem.inaccessible }
        do {
            let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
            return (try handle.readToEnd() ?? Data(), FileID(info))
        } catch {
            throw Problem.inaccessible
        }
    }

    private static func publish(
        _ data: Data, in directory: Int32, original: Bool, check: () throws -> Void
    ) throws -> FileID {
        let name = ".review-" + UUID().uuidString
        let flags = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW
        let fd = openat(directory, name, flags, mode_t(0o600))
        guard fd >= 0 else { throw Problem.inaccessible }
        defer {
            close(fd)
            unlinkat(directory, name, 0)
        }
        guard fchmod(fd, 0o600) == 0 else { throw Problem.inaccessible }
        do {
            try FileHandle(fileDescriptor: fd, closeOnDealloc: false).write(contentsOf: data)
        } catch {
            throw Problem.inaccessible
        }
        var info = stat()
        guard fsync(fd) == 0, fstat(fd, &info) == 0 else { throw Problem.inaccessible }
        try check()
        let status = original
            ? renameatx_np(directory, name, directory, backup, UInt32(RENAME_EXCL))
            : renameat(directory, name, directory, filename)
        guard status == 0 else { throw Problem.inaccessible }
        return FileID(info)
    }
}
