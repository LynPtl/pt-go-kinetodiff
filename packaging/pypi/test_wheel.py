#!/usr/bin/env python3
"""Automated verification suite for kinetodiff PEP 427 binary wheels.

Builds a wheel from a compiled kinetodiff binary, validates zip structure,
METADATA, WHEEL, entry_points.txt, POSIX 0755 permissions, and SHA256 RECORD
digests, installs/extracts the wheel, and executes real CLI commands (`version`,
`analyze --format json`, and a failing `diff` gate) to confirm end-to-end
execution and exit-code fidelity.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path

from build_wheel import SUPPORTED_PLAT_TAGS, build_wheel, normalize_pep440_version


def detect_host_plat_tag() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "windows":
        return "win_amd64"
    if sys_name == "darwin":
        return "macosx_11_0_arm64" if machine in ("arm64", "aarch64") else "macosx_11_0_x86_64"
    if sys_name == "linux":
        return "manylinux2014_aarch64" if machine in ("arm64", "aarch64") else "manylinux2014_x86_64"
    raise RuntimeError(f"Unsupported host platform: {sys_name}/{machine}")


def verify_wheel_contents(wheel_path: Path, expected_version: str, expected_plat: str) -> None:
    expected_name = f"kinetodiff-{expected_version}-py3-none-{expected_plat}.whl"
    assert wheel_path.name == expected_name, f"Expected {expected_name}, got {wheel_path.name}"

    dist_info = f"kinetodiff-{expected_version}.dist-info"
    is_win = expected_plat.startswith("win")
    expected_bin = "kinetodiff/bin/kinetodiff.exe" if is_win else "kinetodiff/bin/kinetodiff"

    with zipfile.ZipFile(wheel_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupted zip entry: {bad}"

        names = set(zf.namelist())
        required = {
            "kinetodiff/__init__.py",
            "kinetodiff/_cli.py",
            "kinetodiff/__main__.py",
            expected_bin,
            f"{dist_info}/METADATA",
            f"{dist_info}/WHEEL",
            f"{dist_info}/entry_points.txt",
            f"{dist_info}/LICENSE",
            f"{dist_info}/RECORD",
        }
        missing = required - names
        assert not missing, f"Missing required wheel files: {sorted(missing)}"

        # Check POSIX executable mode bits on bundled binary
        bin_info = zf.getinfo(expected_bin)
        unix_mode = (bin_info.external_attr >> 16) & 0o777
        assert bin_info.create_system == 3, f"Expected Unix create_system=3, got {bin_info.create_system}"
        assert unix_mode == 0o755, f"Expected binary mode 0o755, got {oct(unix_mode)}"

        # Validate METADATA
        metadata = zf.read(f"{dist_info}/METADATA").decode("utf-8")
        assert "Metadata-Version: 2.1\n" in metadata
        assert "Name: kinetodiff\n" in metadata
        assert f"Version: {expected_version}\n" in metadata
        assert "Requires-Python: >=3.9\n" in metadata
        assert "Description-Content-Type: text/markdown\n" in metadata
        assert "# kinetodiff" in metadata
        # Verify relative README images and doc links were rewritten for PyPI rendering
        assert (
            f"https://raw.githubusercontent.com/LynPtl/pt-go-kinetodiff/v{expected_version}/docs/assets/studio-demo.gif"
            in metadata
        )
        assert (
            f"https://github.com/LynPtl/pt-go-kinetodiff/blob/v{expected_version}/examples/github-action-pr-gate.yml"
            in metadata
        )
        assert (
            f"https://github.com/LynPtl/pt-go-kinetodiff/blob/v{expected_version}/CHANGELOG.md"
            in metadata
        )
        assert "](docs/assets/" not in metadata
        assert "](examples/" not in metadata
        assert "](packaging/" not in metadata
        assert "](CHANGELOG.md)" not in metadata

        # Validate WHEEL
        wheel_meta = zf.read(f"{dist_info}/WHEEL").decode("utf-8")
        assert "Wheel-Version: 1.0\n" in wheel_meta
        assert "Root-Is-Purelib: false\n" in wheel_meta
        assert f"Tag: py3-none-{expected_plat}\n" in wheel_meta

        # Validate entry_points.txt
        ep = zf.read(f"{dist_info}/entry_points.txt").decode("utf-8")
        assert "[console_scripts]" in ep
        assert "kinetodiff = kinetodiff._cli:main" in ep

        # Validate RECORD SHA256 hashes & byte sizes
        record_raw = zf.read(f"{dist_info}/RECORD").decode("utf-8")
        rows = list(csv.reader(io.StringIO(record_raw)))
        recorded_paths = set()
        for path_str, hash_spec, size_str in rows:
            recorded_paths.add(path_str)
            if path_str == f"{dist_info}/RECORD":
                assert hash_spec == "" and size_str == "", "RECORD self-entry must have empty hash and size"
                continue
            data = zf.read(path_str)
            expected_digest = (
                "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            )
            assert hash_spec == expected_digest, f"Hash mismatch for {path_str}: {hash_spec} != {expected_digest}"
            assert size_str == str(len(data)), f"Size mismatch for {path_str}: {size_str} != {len(data)}"

        assert recorded_paths == names, f"RECORD mismatch: {recorded_paths ^ names}"


def verify_installed_wheel(wheel_path: Path, repo_root: Path, expected_version: str) -> None:
    baseline = repo_root / "testdata" / "real" / "real_baseline.pt.trace.json.gz"
    sync_leak = repo_root / "testdata" / "real" / "real_sync_leak.pt.trace.json.gz"
    assert baseline.is_file(), f"Missing real fixture: {baseline}"
    assert sync_leak.is_file(), f"Missing real fixture: {sync_leak}"

    with tempfile.TemporaryDirectory(prefix="kd-wheel-test-") as tmp:
        tmp_dir = Path(tmp)
        venv_dir = tmp_dir / "venv"
        venv_python = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        venv_cli = venv_dir / ("Scripts/kinetodiff.exe" if os.name == "nt" else "bin/kinetodiff")

        installed_via_pip = False
        try:
            venv.create(venv_dir, with_pip=True, clear=True)
            pip_res = subprocess.run(
                [str(venv_python), "-m", "pip", "install", "--no-deps", "--no-index", "--force-reinstall", str(wheel_path)],
                capture_output=True,
                text=True,
            )
            if pip_res.returncode == 0 and venv_cli.is_file():
                installed_via_pip = True
            else:
                print(f"[warn] pip install in temp venv unavailable ({pip_res.stderr.strip()}); falling back to extracted site-packages")
        except Exception as exc:
            print(f"[warn] venv/pip creation unavailable ({exc}); falling back to extracted site-packages")

        if installed_via_pip:
            # 1. Verify console_scripts entry point (`kinetodiff version`)
            res_ver = subprocess.run([str(venv_cli), "version"], capture_output=True, text=True)
            assert res_ver.returncode == 0, f"kinetodiff version failed: {res_ver.stderr}"
            assert "kinetodiff" in res_ver.stdout, f"Unexpected version output: {res_ver.stdout!r}"

            # 2. Verify `python -m kinetodiff version` & package API
            res_mod = subprocess.run(
                [
                    str(venv_python),
                    "-c",
                    f"import kinetodiff; assert kinetodiff.__version__ == {expected_version!r}; assert kinetodiff.binary_path().is_file()",
                ],
                capture_output=True,
                text=True,
            )
            assert res_mod.returncode == 0, f"Package API check failed: {res_mod.stderr}"

            res_mver = subprocess.run([str(venv_python), "-m", "kinetodiff", "version"], capture_output=True, text=True)
            assert res_mver.returncode == 0, f"python -m kinetodiff version failed: {res_mver.stderr}"

            # 3. Verify real-trace `kinetodiff analyze --format json`
            res_an = subprocess.run(
                [str(venv_cli), "analyze", str(baseline), "--format", "json"],
                capture_output=True,
                text=True,
            )
            assert res_an.returncode == 0, f"kinetodiff analyze failed: {res_an.stderr}"
            rep = json.loads(res_an.stdout)
            assert rep.get("gpu_window_us", 0) > 0, f"Expected positive gpu_window_us in analyze JSON"

            # 4. Verify exit code 1 propagation on regression gate failure
            res_diff = subprocess.run(
                [
                    str(venv_cli),
                    "diff",
                    str(baseline),
                    str(sync_leak),
                    "--max-bubble-increase-pct",
                    "2.0",
                    "--max-sync-increase-ms",
                    "0.5",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            assert res_diff.returncode == 1, f"Expected exit code 1 on failing gate, got {res_diff.returncode}"
            print(f"[PASS] Full venv+pip install test passed ({venv_cli.name}, version={res_ver.stdout.strip()})")
        else:
            # Fallback: extract wheel directly and test `python -m kinetodiff`
            extract_dir = tmp_dir / "site"
            with zipfile.ZipFile(wheel_path, "r") as zf:
                zf.extractall(extract_dir)
            if os.name != "nt":
                os.chmod(extract_dir / "kinetodiff" / "bin" / "kinetodiff", 0o755)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(extract_dir)

            res_ver = subprocess.run([sys.executable, "-m", "kinetodiff", "version"], capture_output=True, text=True, env=env)
            assert res_ver.returncode == 0, f"python -m kinetodiff version failed: {res_ver.stderr}"
            assert "kinetodiff" in res_ver.stdout

            res_an = subprocess.run(
                [sys.executable, "-m", "kinetodiff", "analyze", str(baseline), "--format", "json"],
                capture_output=True,
                text=True,
                env=env,
            )
            assert res_an.returncode == 0, f"python -m kinetodiff analyze failed: {res_an.stderr}"
            rep = json.loads(res_an.stdout)
            assert rep.get("gpu_window_us", 0) > 0

            res_diff = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "kinetodiff",
                    "diff",
                    str(baseline),
                    str(sync_leak),
                    "--max-bubble-increase-pct",
                    "2.0",
                    "--max-sync-increase-ms",
                    "0.5",
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            assert res_diff.returncode == 1, f"Expected exit code 1 on failing gate, got {res_diff.returncode}"
            print(f"[PASS] Extracted wheel execution test passed (version={res_ver.stdout.strip()})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify kinetodiff PEP 427 wheel packaging.")
    parser.add_argument("--binary", required=True, type=Path, help="Path to compiled host kinetodiff[.exe] binary")
    parser.add_argument("--version", default="v1.1.0", help="Version tag to package (default: v1.1.0)")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    norm_ver = normalize_pep440_version(args.version)

    # Sanity-check version normalization edge cases (including dotted pre-releases)
    assert normalize_pep440_version("v1.1.0") == "1.1.0"
    assert normalize_pep440_version("v0.0.0-dev") == "0.0.0.dev0"
    assert normalize_pep440_version("v1.2.0-rc2") == "1.2.0rc2"
    assert normalize_pep440_version("v1.1.0-rc.1") == "1.1.0rc1"
    assert normalize_pep440_version("v1.2.0-beta.2") == "1.2.0b2"

    host_plat = detect_host_plat_tag()
    with tempfile.TemporaryDirectory(prefix="kd-wheel-build-") as dist_tmp:
        dist_dir = Path(dist_tmp)

        # Build & verify all 5 supported platform wheels (structure, tags, 0755 bits, METADATA URLs, RECORD hashes)
        host_wheel = None
        for plat in SUPPORTED_PLAT_TAGS:
            whl = build_wheel(args.version, args.binary, plat, dist_dir)
            verify_wheel_contents(whl, norm_ver, plat)
            if plat == host_plat:
                host_wheel = whl
        assert host_wheel is not None
        print(
            f"[PASS] All {len(SUPPORTED_PLAT_TAGS)} platform wheels verified "
            f"(host={host_wheel.name}, {host_wheel.stat().st_size:,} bytes)"
        )

        # Install/execute host wheel against real Tesla T4 fixtures
        verify_installed_wheel(host_wheel, repo_root, norm_ver)

    print("ALL WHEEL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
