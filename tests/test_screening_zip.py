"""Offline range checks with synthetic ZIP bytes and an in-memory HTTP stand-in."""

import io
import unittest
from contextlib import contextmanager
from unittest.mock import Mock
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from oai.screening_zip import MIB, Remote, Stop


def archive(compression=ZIP_DEFLATED):
    stream = io.BytesIO()
    skipped = []
    with ZipFile(stream, "w") as z:
        for name in ("skip-first.bin", "wanted.bin", "skip-last.bin"):
            if name == "wanted.bin":
                z.writestr(ZipInfo(name), b"selected" * 40, compress_type=compression)
            else:
                payload = bytes(256 * 1024)
                z.writestr(ZipInfo(name), payload, compress_type=ZIP_STORED)
                skipped.append((stream.tell() - len(payload), stream.tell()))
    return stream.getvalue(), skipped


class RangeServer:
    def __init__(self, data, status=206, headers=None, short=False):
        self.data = data
        self.status = status
        self.headers = headers or {}
        self.short = short
        self.requests = []
        self.closed = 0

    @contextmanager
    def request(self, start, end):
        if not 0 <= start <= end < len(self.data):
            raise AssertionError("Invalid range")
        headers = {
            "Content-Range": f"bytes {start}-{end}/{len(self.data)}",
            "Content-Length": str(end - start + 1),
        }
        for key, value in self.headers.items():
            if value is None:
                headers.pop(key)
            else:
                headers[key] = value
        body = self.data if self.status == 200 else self.data[start : end + 1]
        raw = Mock(wraps=io.BytesIO(body[:-1] if self.short else body))
        self.requests.append((start, end, raw))
        try:
            yield Mock(status_code=self.status, headers=headers, raw=raw)
        finally:
            self.closed += 1


class RemoteTest(unittest.TestCase):
    def test_zip_reads_only_directory_and_selected_member(self):
        for compression in (ZIP_STORED, ZIP_DEFLATED):
            with self.subTest(compression=compression):
                data, skipped = archive(compression)
                server = RangeServer(data)
                remote = Remote(len(data), server.request, 4096)
                with ZipFile(remote) as z:
                    self.assertEqual(len(z.infolist()), 3)
                    self.assertEqual(z.read("wanted.bin"), b"selected" * 40)
                self.assertEqual(remote.calls, len(server.requests))
                self.assertEqual(server.closed, remote.calls)
                self.assertLess(remote.used, 4096)
                self.assertEqual(
                    remote.used, sum(b - a + 1 for a, b, _ in server.requests)
                )
                for a, b, raw in server.requests:
                    raw.read.assert_called_once_with(b - a + 1)
                    for first, after in skipped:
                        self.assertTrue(b < first or a >= after)

    def test_no_fallback_for_ignored_range_or_http_error(self):
        data, _ = archive()
        for status in (200, 302, 403, 416, 500):
            with self.subTest(status=status):
                server = RangeServer(data, status=status)
                remote = Remote(len(data), server.request, 4096)
                with self.assertRaises(Stop):
                    ZipFile(remote)
                self.assertEqual(len(server.requests), 1)
                start, end, raw = server.requests[0]
                self.assertLess(end - start + 1, len(data))
                raw.read.assert_not_called()
                self.assertEqual(server.closed, 1)
                self.assertEqual(remote.tell(), start)

    def test_reject_invalid_headers_before_body(self):
        for header in (
            {"Content-Range": None},
            {"Content-Range": "bytes 0-2/8"},
            {"Content-Range": "bytes 1-3/9"},
            {"Content-Range": "bytes 1-4/8"},
            {"Content-Length": None},
            {"Content-Length": "2"},
            {"Content-Length": "4"},
            {"Content-Encoding": "gzip"},
        ):
            with self.subTest(header=header):
                server = RangeServer(b"abcdefgh", headers=header)
                remote = Remote(8, server.request, 10)
                remote.seek(1)
                with self.assertRaises(Stop):
                    remote.read(3)
                self.assertEqual(len(server.requests), 1)
                server.requests[0][2].read.assert_not_called()
                self.assertEqual(server.closed, 1)
                self.assertEqual(remote.tell(), 1)

    def test_short_body_does_not_advance_or_retry(self):
        server = RangeServer(b"abcdef", short=True)
        remote = Remote(6, server.request, 4)
        remote.seek(2)
        with self.assertRaises(Stop):
            remote.read(4)
        self.assertEqual(remote.tell(), 2)
        self.assertEqual(server.closed, 1)
        self.assertEqual(remote.used, 4)
        self.assertEqual(len(server.requests), 1)
        server.requests[0][2].read.assert_called_once_with(4)

    def test_budget_counts_repeated_bytes(self):
        server = RangeServer(b"abcdef")
        remote = Remote(6, server.request, 6)
        for _ in range(2):
            remote.seek(1)
            self.assertEqual(remote.read(3), b"bcd")
        with self.assertRaises(Stop):
            remote.read(1)
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(remote.tell(), 4)
        self.assertEqual(remote.used, 6)

    def test_oversize_read_rejected_without_request(self):
        request = Mock(side_effect=AssertionError("Transport reached"))
        remote = Remote(70 * MIB, request, 100 * MIB)
        for n in (64 * MIB + 1, -1, None):
            with self.subTest(size=n), self.assertRaises(Stop):
                remote.read(n)
        request.assert_not_called()
        self.assertEqual((remote.tell(), remote.used, remote.calls), (0, 0, 0))

    def test_request_count_limit(self):
        server = RangeServer(b"x" * 151)
        remote = Remote(151, server.request, 200)
        for _ in range(150):
            self.assertEqual(remote.read(1), b"x")
        with self.assertRaises(Stop):
            remote.read(1)
        self.assertEqual(len(server.requests), 150)
        self.assertEqual(remote.used, 150)

    def test_seeks_eof_and_inclusive_range(self):
        server = RangeServer(b"abcdef", headers={"Content-Encoding": "identity"})
        remote = Remote(6, server.request, 6)
        self.assertTrue(remote.readable() and remote.seekable())
        self.assertEqual(remote.read(0), b"")
        self.assertEqual(remote.seek(-2, io.SEEK_END), 4)
        with self.assertRaises(OSError):
            remote.seek(-5, io.SEEK_CUR)
        self.assertEqual(remote.tell(), 4)
        self.assertEqual(remote.read(10), b"ef")
        self.assertEqual(remote.read(), b"")
        remote.seek(8)
        self.assertEqual(remote.read(1), b"")
        self.assertEqual(len(server.requests), 1)
        self.assertEqual(server.requests[0][:2], (4, 5))
