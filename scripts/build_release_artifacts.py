#!/usr/bin/env python3
"""
Zero-dependency PEP-427 Wheel (`.whl`), Source Tarball (`.tar.gz`), SDK Bundle (`.zip`),
and `SHA256SUMS.txt` release builder for the public `surfaceos` Open-Core SDK.
"""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
import sys
import tarfile
from typing import Tuple
import zipfile


REPO_ROOT = Path(__file__).resolve().parent.parent
VERSION = "1.1.0"
DIST_INFO = f"surfaceos-{VERSION}.dist-info"


def _urlsafe_b64_sha256(data: bytes) -> Tuple[str, int]:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return f"sha256={b64}", len(data)


def build_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    license_bytes = (REPO_ROOT / "LICENSE").read_bytes()

    # 1. Build PEP-427 pure-Python wheel: surfaceos-1.0.0-py3-none-any.whl
    whl_name = f"surfaceos-{VERSION}-py3-none-any.whl"
    whl_path = out_dir / whl_name
    records = []

    metadata_text = (
        "Metadata-Version: 2.1\n"
        "Name: surfaceos\n"
        f"Version: {VERSION}\n"
        "Summary: Write-once physical & representational AI/computing SDK by Primorial Systems\n"
        "Home-page: https://primorialsystems.com\n"
        "Author: Sebastian Schepis / Primorial Systems\n"
        "Author-email: sschepis@gmail.com\n"
        "License: Apache-2.0\n"
        "Requires-Python: >=3.9\n"
        "Description-Content-Type: text/markdown\n\n"
        + readme_text
    ).encode("utf-8")

    wheel_meta = (
        "Wheel-Version: 1.0\n"
        f"Generator: surfaceos-release-builder ({VERSION})\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode("utf-8")

    entry_points_txt = (
        "[console_scripts]\n"
        "surfaceos-doctor = surfaceos.cli:main\n"
        "primorial-llm = surfaceos.llm.cli:main\n"
        "surfaceos-llm = surfaceos.llm.cli:main\n"
    ).encode("utf-8")

    src_root = REPO_ROOT / "src"
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in sorted(src_root.rglob("*.py")):
            rel = py_file.relative_to(src_root).as_posix()
            raw = py_file.read_bytes()
            zf.writestr(rel, raw)
            h, sz = _urlsafe_b64_sha256(raw)
            records.append(f"{rel},{h},{sz}")

        for arc_rel, payload in (
            (f"{DIST_INFO}/METADATA", metadata_text),
            (f"{DIST_INFO}/WHEEL", wheel_meta),
            (f"{DIST_INFO}/entry_points.txt", entry_points_txt),
            (f"{DIST_INFO}/LICENSE", license_bytes),
        ):
            zf.writestr(arc_rel, payload)
            h, sz = _urlsafe_b64_sha256(payload)
            records.append(f"{arc_rel},{h},{sz}")

        rec_rel = f"{DIST_INFO}/RECORD"
        records.append(f"{rec_rel},,")
        zf.writestr(rec_rel, ("\n".join(records) + "\n").encode("utf-8"))

    # 2. Build clean source sdist tarball (`surfaceos-1.0.0.tar.gz`) & SDK zip (`surfaceos-1.0.0-sdk.zip`)
    tar_name = f"surfaceos-{VERSION}.tar.gz"
    zip_name = f"surfaceos-{VERSION}-sdk.zip"
    tar_path = out_dir / tar_name
    zip_path = out_dir / zip_name

    include_files = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        if any(part in {".git", "__pycache__", "dist", "build"} for part in p.parts):
            continue
        if p.name == ".DS_Store" or p.suffix in {".pyc", ".pyo"}:
            continue
        include_files.append(p)

    prefix = f"surfaceos-{VERSION}"
    with tarfile.open(tar_path, "w:gz") as tf, zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as zf_sdk:
        for p in include_files:
            rel_str = f"{prefix}/{p.relative_to(REPO_ROOT).as_posix()}"
            raw = p.read_bytes()
            ti = tarfile.TarInfo(name=rel_str)
            ti.size = len(raw)
            ti.mode = 0o755 if p.suffix == ".py" and "scripts" in p.parts else 0o644
            tf.addfile(ti, io.BytesIO(raw))
            zf_sdk.writestr(rel_str, raw)

    # 3. Emit SHA256SUMS.txt
    sums_lines = []
    for fname in (whl_name, tar_name, zip_name):
        digest_hex = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        sums_lines.append(f"{digest_hex}  {fname}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    for line in sums_lines:
        print("Built:", line)


if __name__ == "__main__":
    target = (
        Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else (REPO_ROOT / "dist")
    )
    build_all(target)
