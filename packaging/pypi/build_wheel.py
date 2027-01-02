#!/usr/bin/env python3
"""Zero-dependency PEP 427 binary-wrapping Python wheel builder for kinetodiff.

Packages a precompiled static Go kinetodiff binary into a platform-specific
Python wheel (kinetodiff-<ver>-py3-none-<plat_tag>.whl) with:
  - kinetodiff/__init__.py   (__version__, binary_path())
  - kinetodiff/_cli.py       (console_scripts entry point forwarding argv & exit code)
  - kinetodiff/__main__.py   (python -m kinetodiff support)
  - kinetodiff/bin/kinetodiff[.exe]  (0755 POSIX executable mode preserved)
  - kinetodiff-<ver>.dist-info/{METADATA,WHEEL,entry_points.txt,LICENSE,RECORD}
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import re
import stat
import zipfile
from pathlib import Path

PACKAGE_NAME = "kinetodiff"
REPO_SLUG = "LynPtl/pt-go-kinetodiff"
SUPPORTED_PLAT_TAGS = (
    "manylinux2014_x86_64",
    "manylinux2014_aarch64",
    "macosx_11_0_x86_64",
    "macosx_11_0_arm64",
    "win_amd64",
)

# Deterministic zip timestamp (2027-01-02 00:00:00 UTC) for reproducible wheels.
FIXED_ZIP_TIME = (2027, 1, 2, 0, 0, 0)


def normalize_pep440_version(raw: str) -> str:
    """Convert a git release tag (e.g. 'v1.1.0', 'v0.0.0-dev', 'v1.1.0-rc1') to PEP 440."""
    v = raw.strip()
    if v.startswith(("v", "V")):
        v = v[1:]
    if not v:
        raise ValueError(f"Empty version string: {raw!r}")

    # Common git tag suffixes -> PEP 440 equivalents (supports e.g. v1.1.0-rc1, v1.1.0-rc.1, v1.2.0-beta.2, v0.0.0-dev)
    m = re.fullmatch(
        r"(\d+(?:\.\d+){1,3})(?:[-.]?(a|alpha|b|beta|rc|dev|post)(?:[.]?(\d+))?)?(?:\+([A-Za-z0-9.]+))?",
        v,
        flags=re.IGNORECASE,
    )
    if not m:
        raise ValueError(
            f"Version {raw!r} cannot be normalized to PEP 440 (expected e.g. v1.1.0, v1.1.0-rc1, v0.0.0-dev)"
        )

    release, pre_kind, pre_num, local = m.groups()
    out = release
    if pre_kind:
        kind = pre_kind.lower()
        num = pre_num if pre_num else "0"
        if kind in ("a", "alpha"):
            out += f"a{num}"
        elif kind in ("b", "beta"):
            out += f"b{num}"
        elif kind == "rc":
            out += f"rc{num}"
        elif kind == "dev":
            out += f".dev{num}"
        elif kind == "post":
            out += f".post{num}"
    if local:
        out += f"+{local}"
    return out


def validate_plat_tag(plat_tag: str) -> str:
    tag = plat_tag.strip()
    if not re.fullmatch(r"[A-Za-z0-9_]+", tag):
        raise ValueError(f"Invalid PEP 425 platform tag: {plat_tag!r}")
    return tag


def make_init_py(version: str, is_windows: bool) -> bytes:
    bin_name = "kinetodiff.exe" if is_windows else "kinetodiff"
    content = f'''"""kinetodiff — High-speed PyTorch Kineto trace analyzer and CI regression gate."""

from __future__ import annotations

from pathlib import Path

__version__ = {version!r}
_BINARY_NAME = {bin_name!r}


def binary_path() -> Path:
    """Return the absolute Path to the bundled kinetodiff native binary."""
    path = Path(__file__).resolve().parent / "bin" / _BINARY_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Bundled kinetodiff binary not found at {{path}}")
    return path


__all__ = ["__version__", "binary_path"]
'''
    return content.encode("utf-8")


def make_cli_py() -> bytes:
    content = '''"""CLI entry point forwarding arguments and exit codes to the bundled Go binary."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from typing import Sequence

from . import binary_path


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the bundled kinetodiff binary with exact arguments and return its exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    bin_file = binary_path()
    cmd = [str(bin_file), *args]

    # On POSIX, replace the Python process directly when invoked via the CLI entry point
    # so zero Python interpreter RSS stays resident during GB-scale trace analysis.
    if os.name != "nt" and argv is None:
        if not os.access(bin_file, os.X_OK):
            try:
                os.chmod(bin_file, os.stat(bin_file).st_mode | 0o111)
            except OSError:
                pass
        os.execv(str(bin_file), cmd)

    # Windows (and programmatic invocations with explicit argv): spawn and forward exit code.
    prev_sigint = None
    if hasattr(signal, "SIGINT"):
        try:
            prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (OSError, ValueError):
            prev_sigint = None
    try:
        proc = subprocess.Popen(cmd)
        try:
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                return proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait()
    finally:
        if prev_sigint is not None:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
            except (OSError, ValueError):
                pass


if __name__ == "__main__":
    raise SystemExit(main())
'''
    return content.encode("utf-8")


def make_main_py() -> bytes:
    content = '''"""Support `python -m kinetodiff ...`."""

from __future__ import annotations

from ._cli import main

if __name__ == "__main__":
    raise SystemExit(main())
'''
    return content.encode("utf-8")


def rewrite_readme_urls(readme_text: str, version: str) -> str:
    """Rewrite relative Markdown images and doc links to absolute GitHub URLs for PyPI rendering."""
    raw_base = f"https://raw.githubusercontent.com/{REPO_SLUG}/v{version}/"
    blob_base = f"https://github.com/{REPO_SLUG}/blob/v{version}/"

    def _clean_rel(path: str) -> str:
        return path[2:] if path.startswith("./") else path

    # Rewrite relative image links: ![alt](docs/assets/...) -> raw.githubusercontent.com
    text = re.sub(
        r"!\[([^\]]*)\]\((?!https?://|data:|#)([^)\s]+)\)",
        lambda m: f"![{m.group(1)}]({raw_base}{_clean_rel(m.group(2))})",
        readme_text,
    )
    # Rewrite relative doc/file links: [text](examples/...) -> github.com/.../blob/v<ver>/...
    text = re.sub(
        r"(?<!!)\[([^\]]+)\]\((?!https?://|mailto:|#)([^)\s]+)\)",
        lambda m: f"[{m.group(1)}]({blob_base}{_clean_rel(m.group(2))})",
        text,
    )
    return text


def make_metadata(version: str, readme_text: str) -> bytes:
    readme_norm = rewrite_readme_urls(readme_text.replace("\r\n", "\n").replace("\r", "\n"), version)
    headers = [
        "Metadata-Version: 2.1",
        f"Name: {PACKAGE_NAME}",
        f"Version: {version}",
        "Summary: High-speed zero-dependency Go analyzer, roofline engine, TraceDiff CI gate, and Web Studio for PyTorch Kineto traces",
        "Home-page: https://github.com/LynPtl/pt-go-kinetodiff",
        "Author: LynPtl",
        "License: MIT",
        "Project-URL: Homepage, https://github.com/LynPtl/pt-go-kinetodiff",
        "Project-URL: Repository, https://github.com/LynPtl/pt-go-kinetodiff",
        "Project-URL: Issues, https://github.com/LynPtl/pt-go-kinetodiff/issues",
        "Project-URL: Changelog, https://github.com/LynPtl/pt-go-kinetodiff/blob/main/CHANGELOG.md",
        "Keywords: pytorch,kineto,profiler,gpu,cuda,roofline,nccl,performance,hta,ci",
        "Classifier: Development Status :: 5 - Production/Stable",
        "Classifier: Intended Audience :: Developers",
        "Classifier: Intended Audience :: Science/Research",
        "Classifier: License :: OSI Approved :: MIT License",
        "Classifier: Operating System :: MacOS",
        "Classifier: Operating System :: Microsoft :: Windows",
        "Classifier: Operating System :: POSIX :: Linux",
        "Classifier: Programming Language :: Go",
        "Classifier: Programming Language :: Python :: 3",
        "Classifier: Programming Language :: Python :: 3.9",
        "Classifier: Programming Language :: Python :: 3.10",
        "Classifier: Programming Language :: Python :: 3.11",
        "Classifier: Programming Language :: Python :: 3.12",
        "Classifier: Programming Language :: Python :: 3.13",
        "Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Classifier: Topic :: System :: Benchmark",
        "Requires-Python: >=3.9",
        "Description-Content-Type: text/markdown",
    ]
    return ("\n".join(headers) + "\n\n" + readme_norm).encode("utf-8")


def make_wheel_meta(plat_tag: str) -> bytes:
    lines = [
        "Wheel-Version: 1.0",
        "Generator: kinetodiff-build-wheel",
        "Root-Is-Purelib: false",
        f"Tag: py3-none-{plat_tag}",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def make_entry_points() -> bytes:
    return b"[console_scripts]\nkinetodiff = kinetodiff._cli:main\n"


def record_entry(arcname: str, data: bytes) -> tuple[str, str, str]:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return (arcname, f"sha256={digest}", str(len(data)))


def add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes, mode: int, records: list[tuple[str, str, str]]) -> None:
    zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIME)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 3  # Unix so POSIX permissions are preserved on Linux/macOS
    zi.external_attr = (stat.S_IFREG | mode) << 16
    zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED)
    records.append(record_entry(arcname, data))


def build_wheel(
    version_raw: str,
    binary: Path,
    plat_tag: str,
    out_dir: Path,
    readme_path: Path | None = None,
    license_path: Path | None = None,
) -> Path:
    version = normalize_pep440_version(version_raw)
    plat_tag = validate_plat_tag(plat_tag)
    if not binary.is_file():
        raise FileNotFoundError(f"Binary not found: {binary}")

    repo_root = Path(__file__).resolve().parents[2]
    if readme_path is None:
        candidate = repo_root / "README.md"
        readme_path = candidate if candidate.is_file() else None
    if license_path is None:
        candidate = repo_root / "LICENSE"
        license_path = candidate if candidate.is_file() else None

    readme_text = readme_path.read_text(encoding="utf-8") if readme_path else "kinetodiff\n"
    license_bytes = license_path.read_bytes() if license_path else b"MIT License\n"

    is_windows = plat_tag.startswith("win")
    bin_arcname = f"{PACKAGE_NAME}/bin/kinetodiff.exe" if is_windows else f"{PACKAGE_NAME}/bin/kinetodiff"
    dist_info = f"{PACKAGE_NAME}-{version}.dist-info"
    wheel_name = f"{PACKAGE_NAME}-{version}-py3-none-{plat_tag}.whl"

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / wheel_name

    bin_bytes = binary.read_bytes()
    records: list[tuple[str, str, str]] = []

    with zipfile.ZipFile(wheel_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        add_bytes(zf, f"{PACKAGE_NAME}/__init__.py", make_init_py(version, is_windows), 0o644, records)
        add_bytes(zf, f"{PACKAGE_NAME}/_cli.py", make_cli_py(), 0o644, records)
        add_bytes(zf, f"{PACKAGE_NAME}/__main__.py", make_main_py(), 0o644, records)
        add_bytes(zf, bin_arcname, bin_bytes, 0o755, records)
        add_bytes(zf, f"{dist_info}/METADATA", make_metadata(version, readme_text), 0o644, records)
        add_bytes(zf, f"{dist_info}/WHEEL", make_wheel_meta(plat_tag), 0o644, records)
        add_bytes(zf, f"{dist_info}/entry_points.txt", make_entry_points(), 0o644, records)
        add_bytes(zf, f"{dist_info}/LICENSE", license_bytes, 0o644, records)

        record_arcname = f"{dist_info}/RECORD"
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        for row in records:
            writer.writerow(row)
        writer.writerow((record_arcname, "", ""))
        record_bytes = buf.getvalue().encode("utf-8")

        zi = zipfile.ZipInfo(filename=record_arcname, date_time=FIXED_ZIP_TIME)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.create_system = 3
        zi.external_attr = (stat.S_IFREG | 0o644) << 16
        zf.writestr(zi, record_bytes, compress_type=zipfile.ZIP_DEFLATED)

    return wheel_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a PEP 427 binary-wrapping wheel for kinetodiff.")
    p.add_argument("--version", required=True, help="Release version (e.g. v1.1.0 or 1.1.0)")
    p.add_argument("--binary", required=True, type=Path, help="Path to compiled kinetodiff[.exe] binary")
    p.add_argument(
        "--plat-tag",
        required=True,
        help=f"PEP 425 platform tag (e.g. {', '.join(SUPPORTED_PLAT_TAGS)})",
    )
    p.add_argument("--out-dir", required=True, type=Path, help="Destination directory for the .whl file")
    p.add_argument("--readme", type=Path, default=None, help="Optional path to README.md")
    p.add_argument("--license", type=Path, default=None, help="Optional path to LICENSE")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    wheel_path = build_wheel(
        version_raw=args.version,
        binary=args.binary,
        plat_tag=args.plat_tag,
        out_dir=args.out_dir,
        readme_path=args.readme,
        license_path=args.license,
    )
    print(wheel_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
