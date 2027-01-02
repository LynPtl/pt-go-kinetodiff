# PyPI Binary-Wrapping Wheel Packaging (`packaging/pypi`)

`kinetodiff` distributes zero-dependency, self-contained **PEP 427 binary wheels** (`py3-none-<platform>`) that bundle the precompiled static Go binary for each platform (`manylinux2014_x86_64`, `manylinux2014_aarch64`, `macosx_11_0_x86_64`, `macosx_11_0_arm64`, `win_amd64`).

On Linux and macOS, the `kinetodiff` console script uses `os.execv` to replace the Python process directly with the native Go binary so zero Python RSS stays resident during GB-scale trace analysis. On Windows, it forwards exact arguments, signals, and exit codes (`0` pass, `1` regression gate failed, `2` error) via `subprocess`.

## Build a Wheel Locally

```bash
# 1. Build the static Go binary for your host platform
CGO_ENABLED=0 go build -trimpath -o kinetodiff ./cmd/kinetodiff

# 2. Package it into a PEP 427 wheel (no pip/build/setuptools dependencies needed)
python3 packaging/pypi/build_wheel.py \
  --version v1.1.0 \
  --binary ./kinetodiff \
  --plat-tag manylinux2014_x86_64 \
  --out-dir ./dist

# 3. Verify wheel structure, SHA256 RECORD hashes, POSIX 0755 bits, and CLI execution
python3 packaging/pypi/test_wheel.py --binary ./kinetodiff --version v1.1.0
```

Supported `--plat-tag` values:
- `manylinux2014_x86_64` (Linux amd64)
- `manylinux2014_aarch64` (Linux arm64)
- `macosx_11_0_x86_64` (macOS Intel, macOS 11+)
- `macosx_11_0_arm64` (macOS Apple Silicon)
- `win_amd64` (Windows amd64)

## Enabling 1-Click PyPI Trusted Publishing (OIDC)

Every GitHub Release tag (`v*`) automatically builds all 5 platform `.whl` files, hashes them into `SHA256SUMS.txt`, and attaches them to the GitHub Release.

To also auto-publish those wheels directly to PyPI with zero long-lived API tokens:

1. In PyPI (`https://pypi.org/manage/account/publishing/`), add a **Pending Publisher** (or Trusted Publisher on the `kinetodiff` project):
   - **PyPI Project Name:** `kinetodiff`
   - **Owner:** `LynPtl`
   - **Repository name:** `pt-go-kinetodiff`
   - **Workflow name:** `release.yml`
   - **Environment name:** `pypi`
2. In GitHub repository settings (**Settings → Secrets and variables → Actions → Variables**), add a repository variable:
   - `ENABLE_PYPI_PUBLISH` = `true`
3. Push the next `v*` release tag — the `publish-pypi` job in `.github/workflows/release.yml` will automatically upload all 5 platform wheels via `pypa/gh-action-pypi-publish@release/v1` using short-lived OIDC tokens.
