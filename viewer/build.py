"""Build and sign OAI Review locally without opening the app or study data."""

import argparse
import os
import platform
import plistlib
import subprocess
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
NAME = "OAI Review"
MIN_MACOS = "14.0"
INFO = {
    "CFBundleDisplayName": NAME,
    "CFBundleExecutable": NAME,
    "CFBundleIdentifier": "com.local.oai-review",
    "CFBundleInfoDictionaryVersion": "6.0",
    "CFBundleName": NAME,
    "CFBundlePackageType": "APPL",
    "CFBundleShortVersionString": "1.2",
    "CFBundleVersion": "3",
    "LSMinimumSystemVersion": MIN_MACOS,
    "NSHighResolutionCapable": True,
}


def bundled_page() -> str:
    marker = "/* REVIEW_JS */"
    template = (SOURCE / "review.html").read_text(encoding="utf-8")
    script = (SOURCE / "review.js").read_text(encoding="utf-8")
    if (
        template.count(marker) != 1
        or not script.strip()
        or "</script" in script.lower()
    ):
        raise ValueError("Expected one script placeholder and an inline-safe script")
    return template.replace(marker, script)


def check_destination(path: Path) -> None:
    if path.is_symlink() or path.exists():
        raise FileExistsError("Preserve the existing OAI Review app")


def build(root: Path, *, selftest: bool) -> Path:
    if root.is_symlink():
        raise ValueError("Use a local root directory, not a symbolic link")
    root = root.resolve()
    if selftest:
        temp_roots = (Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve())
        if not any(folder in root.parents for folder in temp_roots):
            raise ValueError("--selftest requires a dedicated temporary subdirectory")

    tools = root / "tools"
    if tools.is_symlink():
        raise ValueError("The tools folder cannot be a symbolic link")
    destination = tools / f"{NAME}.app"
    check_destination(destination)
    page = bundled_page()
    tools.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".oai-review-", dir=tools) as tmp:
        stage = Path(tmp)
        app = stage / destination.name
        contents = app / "Contents"
        executable = contents / "MacOS" / NAME
        resources = contents / "Resources"
        executable.parent.mkdir(parents=True)
        resources.mkdir()
        (contents / "Info.plist").write_bytes(plistlib.dumps(INFO))
        (resources / "review.html").write_text(page, encoding="utf-8")

        compiler = [
            "/usr/bin/xcrun",
            "swiftc",
            "-target",
            f"{platform.machine()}-apple-macosx{MIN_MACOS}",
            "-module-name",
            "OAIReview",
            "-o",
            executable,
            SOURCE / "main.swift",
            SOURCE / "ReviewStore.swift",
        ]
        if selftest:
            compiler.extend(
                ["-D", "SELFTEST", SOURCE.parent / "tests/viewer/testBridge.swift"]
            )
        subprocess.run(compiler, check=True)
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", app], check=True)
        app.chmod(0o700)
        for entry in app.rglob("*"):
            entry.chmod(0o700 if entry.is_dir() or entry == executable else 0o600)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", app], check=True)
        check_destination(destination)
        app.rename(destination)
    return destination


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument(
        "--selftest", action="store_true", help="Build the synthetic test app"
    )
    args = cli.parse_args()
    print(build(args.root.expanduser(), selftest=args.selftest))
