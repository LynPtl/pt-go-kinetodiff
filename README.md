# kinetodiff

**Zero-dependency, high-speed Go streaming analyzer, GPU hardware roofline engine, semantic Before/After `TraceDiff`, multi-rank distributed DDP/FSDP straggler analyzer (`kinetodiff cluster`), longitudinal CI trend & change-point detector (`kinetodiff trend`), local interactive Web Studio (`kinetodiff serve`), flamegraph exporter (`kinetodiff export`), CI performance regression gate, and air-gapped interactive HTML report generator for PyTorch Kineto / Chrome traces (`*.json`, `*.json.gz`).**

Validated head-to-head against **Meta Holistic Trace Analysis (HTA)** on real **NVIDIA Tesla T4 PyTorch 2.14.1+cu130** traces (including real **`torch.compile` Inductor/Triton**, **`torch.cuda.CUDAGraph`**, and full-feature **1.13 GiB** captures) — delivering **23x–69x faster execution** (**17x–61x lower Peak RSS**) on 10–85 MiB traces and **14.35x faster execution** (**7.64x lower Peak RSS**) at **1.13 GiB** full-feature scale, **477 MB/s streaming JSON parse throughput**, deterministic CI regression gating, and single-file interactive visualizations.

---

## Visual Showcase (Air-Gapped Single-File HTML Reports)

### 1. Real Tesla T4 Hardware Roofline, Timeline & Per-Step Jitter (`kinetodiff analyze`)
![Real Tesla T4 Roofline & Timeline Analysis](docs/assets/analyze-roofline.png)

### 2. Semantic Before / After TraceDiff & CI Performance Gate (`kinetodiff diff`)
![Real Tesla T4 TraceDiff & CI Gate Failure](docs/assets/diff-ci-gate.png)

### 3. Multi-Rank Distributed Straggler & NCCL Barrier Skew Dashboard (`kinetodiff cluster`)
![4-Rank Distributed Cluster Straggler Heatmap](docs/assets/cluster-heatmap.png)

### 4. Longitudinal CI Performance Trend & Change-Point Dashboard (`kinetodiff trend`)
![Longitudinal CI Performance Creep & Step Change-Point Dashboard](docs/assets/trend-creep.png)

### 5. Local Interactive Performance Studio (`kinetodiff serve`)
![KinetoDiff Local Web Studio Walkthrough](docs/assets/studio-demo.gif)

*Live capture of `kinetodiff serve` stepping through real Tesla T4 Analyze KPIs & Hardware Roofline, TraceDiff + Live CI Regression Gate failure, real 2×T4 DDP straggler + Step×Rank heatmap, and 8-commit Longitudinal Trend change-point detection.*

---

## Real NVIDIA Tesla T4 Head-to-Head: `kinetodiff` vs Meta HTA

Measured on **Google Colab NVIDIA Tesla T4** (`PyTorch 2.14.1+cu130`, `HolisticTraceAnalysis`, Linux amd64) using identical real Transformer AMP training traces in isolated subprocesses (`/usr/bin/time -v` for exact Peak RSS):

| Real PyTorch T4 Trace | Uncompressed Size | `kinetodiff` Time | Meta HTA Time | Speedup | `kinetodiff` Peak RSS | Meta HTA Peak RSS | RAM Savings | Compute % (`kd` / `HTA`) | Idle % (`kd` / `HTA`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_baseline` (3 steps) | 9.58 MiB | **0.080 s** | 5.558 s | **69.2x** | **12.6 MiB** | 771.4 MiB | **61.4x less** | 95.9% / 95.0% | 2.8% / 4.0% |
| `real_sync_leak` (`.item()`/`.cpu()`) | 9.66 MiB | **0.080 s** | 3.834 s | **48.0x** | **13.0 MiB** | 766.3 MiB | **58.9x less** | 92.6% / 91.4% | 6.1% / 7.4% |
| `real_unfused_ops` (tiny kernels) | 11.59 MiB | **0.086 s** | 4.929 s | **57.4x** | **14.0 MiB** | 769.0 MiB | **54.9x less** | 96.3% / 95.0% | 2.6% / 4.0% |
| `real_host_starve` (CPU/DataLoader) | 9.60 MiB | **0.077 s** | 4.038 s | **52.1x** | **13.9 MiB** | 766.1 MiB | **54.9x less** | 64.3% / 60.4% | 34.7% / 38.8% |
| `real_large_bench` (20 steps, 8L) | **84.49 MiB** | **0.542 s** | 12.545 s | **23.1x** | **60.6 MiB** | **1,011.6 MiB** | **16.7x less** | **95.4% / 94.3%** | **3.2% / 4.5%** |

> **Methodology note on small (~1 pp) boundary deltas:** Meta HTA trims incomplete boundary iterations around `ProfilerStep#*`, whereas `kinetodiff` analyzes the full profiled GPU window by default *and* supports `--clip-to-steps` (with optional `--skip-warmup-steps N`) for HTA-exact iteration-window alignment alongside exact per-step `ProfilerStep#*` breakdowns (`Mean`, `P50`, `P95`, `Max`, `Jitter CV%`). On `real_host_starve`, `--clip-to-steps` reduces the idle delta vs Meta HTA from `4.05 pp` down to **`1.41 pp`**, and idle root-cause share aligns within **0.8 pp** (`kinetodiff` Host+Sync = `95.2%` vs Meta HTA `host_wait` = `96.0%`).

### GB-Scale Real Trace Head-to-Head (`kinetodiff v1.0.0` vs Meta HTA `0.5.0` on Colab T4)

Measured on **Google Colab NVIDIA Tesla T4** (`PyTorch 2.14.1+cu130`, `HolisticTraceAnalysis 0.5.0`, official released `kinetodiff v1.0.0` `linux/amd64` binary) on a full-feature **`1.13 GiB`** (`1,153.87 MiB`, `19` steps, `3.10M` raw events, `record_shapes=True`, `profile_memory=True`, `438,862` `[memory]` events, `1,288,903` `Input Dims`) real Transformer AMP trace under verified **99% single-core CPU** and **warm page-cache** parity (`/usr/bin/time -v`, zero-poll `proc.wait()`):

| Tool / Mode | Wall Time (GNU Subprocess) | Peak RSS | RSS / Input | Speedup (vs HTA) | RAM Savings | Temporal Breakdown (`Compute` / `Non-Comp` / `Idle`) |
|---|---:|---:|---:|---:|---:|---:|
| **`kinetodiff v1.0.0`** (`analyze --format json`, 2 runs) | **7.72–9.47 s** (**8.60 s** mean) | **710.5 MiB** mean | **0.62×** | **14.35×** (`13.95×` inner; `12.66×–15.98×`) | **7.64× less** | `65.26%` / `0.94%` / `33.80%` |
| **`kinetodiff v1.0.0`** (single-pass HTML + JSON + Text) | **8.59 s** | **708.8 MiB** | **0.61×** | **14.36×** (`13.96×` inner) | **7.66× less** | `65.26%` / `0.94%` / `33.80%` |
| **Meta HTA `0.5.0`** (5-stage `compare_hta.py` runner) | `123.38 s` (`119.88 s` inner `run_hta()`) | `5,428.8 MiB` (`5.30 GiB`) | `4.70×` | `1.00×` | `1.00×` | `63.76%` / `0.79%` / `35.44%` |

- **Full-feature outputs in the same pass:** Alongside temporal & idle analysis, `kinetodiff` computed full **Hardware Roofline** (`20` kernels, **`18.33 TFLOPS` / `28.29% MFU`**) and **exact 0-byte-error VRAM peak attribution** (`3,192.64 MiB`, matching `torch.cuda.max_memory_allocated()`).
- **Metric parity (`<1.65 pp`, all 3 temporal metrics PASS):** `Compute +1.50 pp`, `Non-Compute +0.15 pp`, `GPU Idle -1.64 pp`. The `1.5–1.6 pp` residual stems from HTA `v0.5.0`'s `ceil(ts)/floor(end)` nanosecond rounding (`-206.4 ms` compute / `+234.1 ms` idle across `212.7k` GPU events).
- **Long-step scaling note (archived v1 runs):** On `1.13 GiB` traces with `record_shapes=False, profile_memory=False`, HTA's `O(events × steps)` `add_iteration()` degrades to `356 s` at `110` steps (`37.5×` speedup, `6.09×` RSS) and times out (`>900 s`) at `415` steps while `kinetodiff` finishes in `8.5 s` / `859.5 MiB`.

### Real 2×T4 Multi-GPU DDP / FSDP + NCCL Validation (`kinetodiff` vs Meta HTA `0.5.0`)

Measured on **Kaggle `GPU T4 x2`** (2 × NVIDIA Tesla T4, PyTorch `2.11.0+cu130`, CUDA `13.0`, NCCL `2.28.9`, `HolisticTraceAnalysis 0.5.0`) across 3 genuine 2-rank NCCL workloads (`ddp_balanced`, `ddp_straggler` with Rank 1 +24.7 ms/step compute slowdown, and `fsdp_balanced` with `FULL_SHARD` FP16 mixed precision + `BACKWARD_PRE`):

| 2×T4 NCCL Scenario | NCCL Collectives Verified (100% vs HTA) | `Comm-Compute Overlap %` (`kd` / `HTA`) | `--clip-to-steps` Δ vs HTA (`Comp` / `Idle`) | `kinetodiff cluster` Verdict | Peak VRAM (R0 / R1) | Speedup vs HTA (`kd` / `HTA`) |
|---|---|---:|---:|---|---:|---:|
| **`ddp_balanced`** | `AllReduce_f32_RING` (25 calls/rank) | `72.6–73.2%` / `71.9–72.5%` (**`+0.63 pp`**) | **`-0.01..+0.10 pp`** / **`-0.28..-0.33 pp`** | **`NONE`** (`+0.8%` compute skew) | Uniform `808.4 MiB` | **30.0×** (`0.23 s` vs `6.88 s`) |
| **`ddp_straggler`** | `AllReduce_f32_RING` (R0 `240.4 ms` vs R1 `119.6 ms`) | `54.7–75.9%` / `54.8–74.8%` (**`-0.08..+1.09 pp`**) | **`-0.70..+0.57 pp`** / **`-0.38..-0.81 pp`** | **`CRITICAL PERSISTENT_STRAGGLER` on R1** (100% steps, `+35.5%` skew, `120.81 ms` wasted wait, inverse barrier confirmed) | `808.4` / `836.4 MiB` | **20.1×** (`0.18 s` vs `3.69 s`) |
| **`fsdp_balanced`** | `AllGather_RING` (85), `ReduceScatter_f16_RING` (45), `AllReduce_f32_RING` (5) | `28.5–33.0%` / `27.7–31.2%` (**`+0.79..+1.77 pp`**) | **`+0.45..+0.73 pp`** / **`-0.09..-0.17 pp`** | **`WARN HOST_STRAGGLER` on R0** (`28.3%` Host Wait forcing R1 `+62.94 ms` barrier wait; compute `+0.9%` balanced) | Uniform **`487.6 MiB`** (**40% FSDP savings**) | **20.8×** (`0.16 s` vs `3.42 s`) |

- **Zero false positives/negatives across all 45–46 real GPU kernels:** every NCCL 2.28.9 collective (`AllReduce`, `AllGather`, `ReduceScatter`) is classified as `communication`, matching Meta HTA `0.5.0` 100%, with standalone Peak RSS of **`35.9–36.9 MiB`** (~16× lower than Meta HTA's `~600 MiB`).
- **Permanent multi-GPU CI regression fixtures:** Both real 2×T4 `ddp_straggler` and `fsdp_balanced` rank pairs are committed in `testdata/real/` (`ddp_straggler/`, `fsdp_balanced/`) and verified in `go test` for NCCL overlap parity, `--clip-to-steps` alignment, straggler attribution, Roofline precision, and 25-iteration byte-for-byte JSON determinism.

### Real Tesla T4 Roofline, `torch.compile` (Triton) & `CUDAGraph` Validation

All 6 real PyTorch 2.14.1+cu130 Tesla T4 fixtures are committed in `testdata/real/` and verified in `go test`:

| Real Tesla T4 Fixture | Highlights Verified Automatically by `kinetodiff` |
|---|---|
| `real_baseline.pt.trace.json.gz` | **23 roofline kernels** (8 compute-bound GEMMs up to **27.7 TFLOPS / 42.6% MFU**, 15 memory-bound LayerNorm/FMHA/elementwise), **14.65 TFLOPS** weighted (22.6% MFU) |
| `real_compiled_triton.pt.trace.json.gz` | **34/34 Inductor/Triton fused kernels normalized**, **393/393 (100%)** GPU events correlated across `cuLaunchKernel` (`cuda_driver`) + `cudaLaunchKernel`, **15.98 TFLOPS** weighted (24.6% MFU) |
| `real_cuda_graph.pt.trace.json.gz` | **426/426 (100%)** GPU events correlated & attributed through `cudaGraphLaunch` to `cuda_graph_step`, **97.6% Active GPU**, **0.024x** launch overhead ratio |

---

## Key Capabilities

- **Streaming Zero-Dependency Kineto Parser (`internal/parser`, `internal/trace`)**
  - Auto-detects gzip streams via magic bytes (`0x1f 0x8b`); handles both Kineto wrapper objects (`traceEvents`, `deviceProperties`, `distributedInfo`) and raw JSON arrays.
  - Custom 256 KiB direct-buffer JSON byte scanner with inline `nextNonWS`, zero-copy string/number fast paths, file-size-guided slice preallocation, and `StringTable` interning into flat, pointer-free `Event` structs (GC `noscan`).
  - Handles scientific notation timestamps, out-of-order events, negative durations, `B`/`E` stack pairing per `(pid, tid)`, `ac2g` async CPU-to-GPU flow arrows (`ph: "s"`/`"f"`), metadata tracks, `[memory]` instant samples (filtering CUDA `Device Type: 1` from CPU allocs), and graceful recovery of truncated/corrupted trace tails.
- **CUPTI Correlation & Host-to-Device Attribution (`internal/correlate`)**
  - Sweep-line stack reconstructs per-thread CPU operator containment trees and exact CPU self-time (excluding `gpu_user_annotation` tracks from host trees).
  - Links `user_annotation` / `python_function` / `cpu_op` → `cuda_runtime` / `cuda_driver` (`cudaLaunchKernel`, `cudaGraphLaunch`, `cuLaunchKernel`, etc.) → GPU `kernel` / `gpu_memcpy` / `gpu_memset` via `correlation`, with **`ac2g` flow fallback** and **`External id` fallback**.
  - Computes per-kernel launch queue latency (`kernel.ts - runtime.ts`, mean/P50/P95/P99) and attributes explicit host-device sync calls (`cudaStreamSynchronize`, `cudaDeviceSynchronize`, blocking `cudaMemcpy`) directly to their owning PyTorch operator (e.g., `aten::_local_scalar_dense` for `.item()`).
- **Meta-HTA-Aligned Performance Engine (`internal/analyze`)**
  - **Exact Sweep-Line Interval Union** per GPU device (never double-counts concurrent streams): `Compute`, `Non-Overlapped Comm`, `Non-Overlapped Memory`, `Active GPU`, and `Idle (GPU Bubble)`.
  - **GPU Idle / Bubble Taxonomy**: `Host Wait` (CPU/DataLoader/GIL starvation), `Kernel Wait` (short inter-kernel gaps, default `<= 30us`), and `Sync Stall` (explicit host-device synchronization queue drains), plus opt-in `--hta-compat-idle` (available on `analyze`, `diff`, `cluster`, and `trend`) to match Meta HTA `0.5.0` precedence for late-launch short gaps (`late_launch_short_gap_us` exposed transparently in both modes).
  - **Per-Step (`ProfilerStep#*`) Performance & Jitter Breakdown**: exact per-step duration, GPU active %, compute %, idle %, sync stall, kernel count, and step-to-step variance (`Jitter CV%`).
  - **Exact Comm-Compute Overlap Ratio**: `|Comm ∩ Compute| / |Comm|`.
  - **Small-Kernel Fragmentation & Launch-Bound Detection**: `<10us` / `<20us` / `<50us` shares, host launch overhead ratio, and top launch-bound CPU ops.
  - **Peak VRAM & Spike Attribution**: tracks allocated vs reserved bytes, caching allocator fragmentation ratio, and pinpoints the exact CPU operator & call stack active at peak VRAM.
  - **GPU Occupancy, Wave Quantization & Bandwidth Advisor**: computes NVIDIA 4-subpartition theoretical warp occupancy % and bottleneck limiter (`threads` / `registers` / `shared_memory` / `block_slots`), SM wave quantization efficiency from `deviceProperties` + longest-duration `KernelDetail`, and achieved `gpu_memcpy` bandwidth (`GB/s`).
  - **Hardware Roofline & Arithmetic Intensity Engine (`internal/analyze/roofline.go`)**: built-in NVIDIA GPU spec registry (T4, L4, L40S, A100, H100, H200, B200, RTX 3090/4090/5090 + `deviceProperties` fallback); estimates FLOPs & memory bytes from correlated PyTorch `Input Dims` (`aten::mm`, `addmm`, `bmm`, `linear`, `matmul`, Flash/MemEff Attention, LayerNorm, elementwise), classifies `compute_bound` vs `memory_bound`, computes Hardware MFU % and renders an interactive Log-Log Roofline Scatter Plot in HTML.
  - **Flamegraph Ecosystem Exporter (`kinetodiff export`)**: exports GPU, CPU, or Sync call-tree stacks to Brendan Gregg collapsed/folded stacks (`flamegraph.pl` / `inferno`) or Speedscope v0.0.1 JSON (`speedscope.app`).
  - **Optional HTA-Exact Step Clipping**: `--clip-to-steps` and `--skip-warmup-steps N` restrict GPU temporal and idle analysis strictly to complete `ProfilerStep#*` iteration windows.
  - **Automated Root-Cause Diagnosis**: severity-ranked (`CRITICAL`, `WARN`, `INFO`) findings with exact metrics, evidence, and concrete PyTorch/CUDA optimization recommendations.
- **Semantic Before/After `TraceDiff` & CI Regression Gate (`internal/diff`, `internal/gate`)**
  - Loads and analyzes Baseline and Candidate traces **in parallel**, normalizes PyTorch/Triton/Inductor JIT kernel hash suffixes & hex addresses (`--normalize-kernels`, opt-out via `--no-normalize-kernels`), and compares Executive KPIs, per-step latency & jitter, temporal categories, per-kernel latency distributions (`P50`/`P95`/`P99`, `added`/`removed`/`regressed`/`improved`), per-CPU-op attributed GPU & sync deltas, and merged differential call trees.
  - Strictly validated CI thresholds (`DisallowUnknownFields()`, range/NaN checks, newly added slow-kernel gating, `kernel_min_base_ms` noise floor) via CLI flags or JSON `--policy` file with deterministic exit codes: `0` (pass), `1` (regression gate failed), `2` (usage/parse/policy error).
- **Multi-Rank Distributed Straggler & NCCL Barrier Skew Engine (`internal/cluster`, `kinetodiff cluster`)**
  - Concurrently ingests a directory, glob, or list of per-rank traces (`rank_0..rank_N.pt.trace.json.gz`), resolving Rank IDs from `distributedInfo.rank` with filename regex & sorted index fallbacks.
  - Classifies **`PERSISTENT_STRAGGLER`** (hardware/thermal throttling or static shard lag, confirmed via inverse NCCL barrier wait signature) vs **`ROTATING_STRAGGLER`** (dynamic sequence length / batch imbalance across steps).
  - Computes cross-rank compute skew, per-collective NCCL barrier skew & wasted peer GPU-time (`sum(dur_r - min_dur)`), Rank-0 peak VRAM OOM hotspots, and supports distributed CI gates (`--max-compute-skew-pct`, `--max-comm-skew-pct`, `--max-mem-imbalance-pct`, `--min-cluster-active-pct`) plus an interactive **Cluster HTML Dashboard** (Per-Rank stacked breakdown chart + Step × Rank straggler heatmap).
- **Longitudinal CI Performance Trend & Change-Point Engine (`internal/trend`, `kinetodiff trend`)**
  - Catches cumulative "death-by-a-thousand-cuts" performance regressions across N commits/runs where individual PR diffs stay under single-PR thresholds.
  - Auto-detects both compact `kinetodiff analyze --format json` snapshots (instant load without trace re-parsing) and raw `.json`/`.json.gz` Kineto traces concurrently, dropping raw traces immediately after analysis to keep memory minimal even across 100+ runs.
  - Computes cumulative drift, OLS linear regression slope & $R^2$ goodness-of-fit, exact two-segment variance-reduction **step change-point detection** with culprit kernel attribution, per-kernel longitudinal drift tracking, longitudinal CI gates (`--max-cumulative-regression-pct`, `--max-slope-pct-per-run`, `--max-bubble-drift-pct`, `--max-vram-drift-pct`), and an air-gapped interactive **HTML Trend Dashboard** with OLS trendlines and change-point markers.
- **Zero-Dependency Local Interactive Performance Studio (`internal/server`, `kinetodiff serve`)**
  - Launches a loopback-bound (`127.0.0.1:8787`, never auto-opening the system browser) single-binary Web Studio unifying **Analyze**, **TraceDiff & CI Gate**, **Cluster Straggler**, **Longitudinal Trend**, and **1-Click Instant Demos**.
  - Features a searchable read-only workspace trace picker (strict canonical symlink confinement + `.json`/`.json.gz` filter, zero absolute host path leaks), drag-and-drop uploads with `http.MaxBytesReader` (HTTP `413`), Origin CSRF/DNS-rebinding protection (HTTP `403`), bounded concurrency semaphore, live CI Gate threshold tuning, 1-click Copy PR Markdown, and standalone `.html`/`.json`/`.md`/`.folded`/`.speedscope.json`/Policy JSON downloads.
- **Single-Pass Multi-Format Outputs & Air-Gapped Interactive HTML (`internal/report`)**
  - `text` (aligned terminal tables & progress bars), `json` (versioned schema `1.0`), `markdown` (GitHub PR Comment safe with dynamic code fences & HTML escaping), and single-file `html` (zero external CDNs, dark/light theme, CI gate banner, KPI cards, HTA stacked bars, root-cause findings, interactive Canvas Timeline & GPU Bubble Minimap with zoom/pan/bubble jump, Per-Step Jitter Chart, Memory Timeline with hover tooltips, keyboard-accessible searchable/sortable tables with safe CSV export, and interactive Flamegraph / Differential Call-Tree).
  - Emit multiple report formats in a **single parse pass** via `--out-md`, `--out-html`, `--out-json`, and `--out-text`, plus stdin (`-`) streaming and `--max-trace-bytes` DoS safety cap.

---

## Architecture

```mermaid
flowchart LR
    A["PyTorch Kineto Trace<br/>(.json / .json.gz)"] --> B["internal/parser<br/>Zero-Copy Byte Scanner +<br/>Size-Guided Prealloc"]
    B --> C["internal/trace<br/>Pointer-Free []Event +<br/>[]MemoryEvent + []FlowEvent"]
    C --> D["internal/correlate<br/>Sweep-Line CPU Tree +<br/>CUPTI / ac2g / External ID"]
    D --> E["internal/analyze<br/>Exact Sweep-Line Union +<br/>Idle Taxonomy + ProfilerSteps"]
    E --> F["internal/diff<br/>Semantic Before/After Diff +<br/>Differential Call-Tree"]
    E --> I["internal/cluster<br/>Multi-Rank Straggler +<br/>NCCL Barrier Skew"]
    E --> J["internal/trend<br/>Longitudinal OLS Creep +<br/>Change-Point Engine"]
    F --> G["internal/gate<br/>CI Regression Policy Engine"]
    E --> H["internal/report<br/>text | json | markdown | html"]
    I --> H
    J --> H
    G --> H
    H --> K["internal/server<br/>Local Web Studio<br/>(kinetodiff serve)"]
```

---

## Installation & Build

### Option 1: Pre-Built Static Binaries (GitHub Releases)

Download the pre-built zero-dependency static binary (`linux/amd64`, `linux/arm64`, `darwin/amd64`, `darwin/arm64`, `windows/amd64`) and verify against `SHA256SUMS.txt` from [GitHub Releases](https://github.com/LynPtl/pt-go-kinetodiff/releases).

### Option 2: Prebuilt Python Wheel (`pip install`)

Every GitHub Release ships zero-dependency, self-contained **PEP 427 binary wheels** (`py3-none-<platform>`) wrapping the static Go binary (using `os.execv` on Linux/macOS so zero Python RSS stays resident). Install directly from the `v1.1.0` GitHub Release (or via PyPI once published — see [`packaging/pypi/README.md`](packaging/pypi/README.md)):

```bash
# Linux x86_64 example (replace wheel tag for aarch64 / macosx_11_0_arm64 / macosx_11_0_x86_64 / win_amd64)
pip install https://github.com/LynPtl/pt-go-kinetodiff/releases/download/v1.1.0/kinetodiff-1.1.0-py3-none-manylinux2014_x86_64.whl

kinetodiff version
python -m kinetodiff analyze testdata/real/real_baseline.pt.trace.json.gz
```

### Option 3: Build From Source

Requires Go 1.24+ (zero third-party dependencies — builds cleanly offline):

```bash
git clone https://github.com/LynPtl/pt-go-kinetodiff.git
cd pt-go-kinetodiff
CGO_ENABLED=0 go build -trimpath -o kinetodiff ./cmd/kinetodiff
```

---

## Quickstart

### 1. Analyze Real Included Tesla T4 PyTorch Traces (or Generate Synthetic Demos)

```bash
# Analyze a real NVIDIA Tesla T4 PyTorch 2.14 trace included in testdata/real/
kinetodiff analyze testdata/real/real_host_starve.pt.trace.json.gz

# Self-contained interactive HTML report (works 100% offline)
kinetodiff analyze testdata/real/real_host_starve.pt.trace.json.gz --format html --out analyze_report.html

# Or generate synthetic demos across all 5 scenarios (or custom-size traces via --steps/--layers)
kinetodiff gen-demo --out-dir ./demo-traces --scenario all --scale small
kinetodiff gen-demo --out-dir ./stress-traces --scenario baseline --steps 10100 --layers 28
```

### 2. Before / After TraceDiff & CI Performance Gate

```bash
# Catch hidden .item() / .cpu() sync regressions even when GPU boost clocks shift wall time!
kinetodiff diff \
  testdata/real/real_baseline.pt.trace.json.gz \
  testdata/real/real_sync_leak.pt.trace.json.gz \
  --format html --out diff_report.html \
  --max-bubble-increase-pct 2.0 \
  --max-sync-increase-ms 0.5
```

### Sample Real `kinetodiff diff --format markdown` Output (T4 Baseline vs Sync Leak)

> Even though Tesla T4 GPU boost clock made the second run 7% shorter overall (which a naive wall-clock timer would miss!), `kinetodiff`'s CI gate catches the hidden `.item()` / `.cpu()` synchronization leak immediately:

```markdown
## kinetodiff Performance Diff — CI GATE FAILED

### CI Regression Gate
| Status | Rule | Actual | Threshold | Details |
|---|---|---|---|---|
| **FAIL** | `max_bubble_increase_pct` | `+3.24 pp` | `<= +2.00 pp` | GPU idle/bubble changed by +3.24 pp (limit <= +2.00 pp) |
| **FAIL** | `max_sync_increase_ms` | `+1.02 ms` | `<= +0.50 ms` | Sync stall changed by +1.02 ms (limit <= +0.50 ms) |

### Executive KPI Summary
| Metric | Baseline | Candidate | Delta | Status |
|---|---:|---:|---:|---|
| GPU Active | 97.17 % | 93.94 % | -3.24 % (-3.3%) | REGRESSED |
| GPU Bubble / Idle | 2.83 % | 6.06 % | +3.24 % (+114.4%) | REGRESSED |
| Host Wait | 0.00 % | 2.26 % | +2.26 % (new) | REGRESSED |
| Sync Stall | 2.12 ms | 3.14 ms | +1.02 ms (+48.0%) | REGRESSED |
| Peak Allocated VRAM | 730.81 MiB | 730.81 MiB | +0.00 MiB (+0.0%) | NEUTRAL |
| Mean Step Time | 46.77 ms | 43.36 ms | -3.41 ms (-7.3%) | IMPROVED |
```

### 3. Multi-Rank Distributed Straggler & NCCL Barrier Skew (`kinetodiff cluster`)

```bash
# Generate a realistic 4-rank DDP/FSDP cluster demo (Rank 3 persistent straggler + Rank 0 VRAM spike)
kinetodiff gen-demo --out-dir ./demo-cluster --scenario cluster-straggler --ranks 4

# Analyze all ranks concurrently and emit an interactive Cluster HTML Dashboard + Markdown + JSON in one pass
kinetodiff cluster ./demo-cluster \
  --max-compute-skew-pct 15.0 \
  --max-mem-imbalance-pct 20.0 \
  --out-html cluster_dashboard.html \
  --out-md cluster_summary.md \
  --out-json cluster_report.json
```

```text
  Rank    Active%  Comp(ms) Comm(ms)    Idle%    Ovlp% Step(ms)   PeakVRAM       Flag
  R0        99.1%     71.81    25.39     0.9%    15.7%    18.79   8.50 GiB   VRAM-MAX
  R1        99.1%     71.88    25.87     0.9%    15.4%    18.90   6.00 GiB
  R2        99.1%     71.87    25.62     0.9%    15.5%    18.85   6.00 GiB
  R3        99.1%     91.90     5.95     0.9%    66.9%    18.92   6.00 GiB  STRAGGLER

  [CRITICAL] Persistent Straggler Detected on Rank 3 (+28.0% compute skew, 59.02 ms wasted barrier wait)
  [CRITICAL] Rank 0 Peak VRAM Hotspot (Classic Rank-0 OOM Risk) (+41.7% VRAM spread, 2.50 GiB on Rank 0)
```

### 4. Longitudinal CI Performance Trend & Change-Point Detection (`kinetodiff trend`)

```bash
# Generate an 8-commit synthetic demo with +1.8%/run creep + sharp .item() sync change-point at run #6
kinetodiff gen-demo --out-dir ./demo-trend --scenario trend-creep --runs 8

# Analyze chronological traces (or compact analyze --format json snapshots) and enforce longitudinal CI budgets
kinetodiff trend ./demo-trend \
  --max-cumulative-regression-pct 15.0 \
  --max-slope-pct-per-run 2.0 \
  --max-bubble-drift-pct 3.0 \
  --max-vram-drift-pct 10.0 \
  --out-html trend_dashboard.html \
  --out-md trend_summary.md \
  --out-json trend_report.json
```

```text
  Primary (Mean St...): 7.48 -> 11.45 ms (+3.97 ms / +53.1%) | Slope: +9.02%/run (R^2=0.80)
  GPU Idle / Bubble   : 0.8% -> 15.6% (+14.8 pp) | Slope: +2.67 pp/run (R^2=0.71)
  Peak Allocated VRAM : 2192.0 -> 2622.1 MiB (+430.1 MiB / +19.6%) | R^2=1.00
  Change-Point        : RUN #6 (run_06_c6f2b5) — 7.74 ms -> 11.31 ms (+46.0%, VR 99.1%)

  [CRITICAL] Sharp Performance Step-Change Detected at run_06_c6f2b5 (+46.0% (+3.56 ms) @ run_06_c6f2b5 (VR 99%))
  [CRITICAL] Systematic Performance Creep Detected Across Runs (+53.1% cumulative (+9.02%/run, R^2=0.80))
  [CRITICAL] Growing GPU Idle Bubbles or Host-Device Sync Stalls (Idle +14.8 pp, Sync +5.10 ms)
  [WARN] Sustained Peak Allocated VRAM Growth Across Runs (+430.1 MiB (+19.6%, R^2=1.00))
```

### 5. Launch Local Interactive Web Studio (`kinetodiff serve`)

```bash
# Start the zero-dependency local Studio bound to loopback (prints listening URL; never auto-opens browser)
kinetodiff serve --addr 127.0.0.1:8787 --workspace .
```

### 6. Export Flamegraphs (`kinetodiff export`)

```bash
# Export Brendan Gregg folded stacks (compatible with flamegraph.pl / inferno)
kinetodiff export testdata/real/real_baseline.pt.trace.json.gz --format folded --metric gpu --out stacks.folded

# Export Speedscope v0.0.1 JSON (drag-and-drop into https://www.speedscope.app)
kinetodiff export testdata/real/real_baseline.pt.trace.json.gz --format speedscope --metric cpu --out trace.speedscope.json
```

### 7. Reusable GitHub Action (`action.yml`) & PR Auto-Comment

Use the official composite action (`uses: LynPtl/pt-go-kinetodiff@v1.1.0`) to download the `SHA256SUMS.txt`-verified release binary on Linux, macOS, or Windows runners, run `diff`, `analyze`, `cluster`, or `trend` in a single pass, append to `GITHUB_STEP_SUMMARY`, upsert a deduplicated PR comment (`<!-- kinetodiff-ci-report -->`), and enforce CI exit codes.

See complete templates in [`examples/github-action-pr-gate.yml`](examples/github-action-pr-gate.yml), [`examples/policy.json`](examples/policy.json), and [`examples/github-actions-kinetodiff.yml`](examples/github-actions-kinetodiff.yml) (build-from-source variant):

```yaml
name: GPU Performance Regression Gate
on: [pull_request]

permissions:
  contents: read
  pull-requests: write

jobs:
  kinetodiff-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Run TraceDiff CI Gate & Upsert PR Comment
        id: kd
        uses: LynPtl/pt-go-kinetodiff@v1.1.0
        with:
          mode: diff
          before: artifacts/baseline.pt.trace.json.gz
          after: artifacts/candidate.pt.trace.json.gz
          policy: examples/policy.json
          extra-args: '--clip-to-steps'
          comment-pr: 'true'
          fail-on-regression: 'true'
          github-token: ${{ secrets.GITHUB_TOKEN }}
      - name: Upload Interactive HTML & JSON Reports
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: kinetodiff-pr-reports
          path: |
            ${{ steps.kd.outputs.html-path }}
            ${{ steps.kd.outputs.json-path }}
            ${{ steps.kd.outputs.markdown-path }}
```

---

## Cross-Validation Against Meta HTA

Run `scripts/compare_hta.py` to validate `kinetodiff` metrics side-by-side against Meta Holistic Trace Analysis on any real PyTorch trace directory:

```bash
python scripts/compare_hta.py \
  --trace-dir /path/to/pytorch_traces \
  --kinetodiff ./kinetodiff \
  --clip-to-steps \
  --hta-compat-idle \
  --tolerance-pp 2.5 \
  --json-out hta_validation.json
```

---

## GB-Scale Local CLI Scaling (`60 MiB → 1 GiB` + Gzip + `--max-trace-bytes`)

Measured with the same compiled `kinetodiff` CLI binary across all tiers on **12th Gen Intel Core i7-12650H** (Windows 11 amd64, Go 1.27.5) using zero-poll `Stopwatch` wall time and exact OS-tracked `PeakWorkingSetSize` (`K32GetProcessMemoryInfo`, Windows RSS analogue — kept strictly separate from Go `testing.B` micro-benchmarks below):

| Tier / Mode | Input Size (Uncompressed) | Median Wall Time | Throughput (MB/s / MiB/s) | Median Peak Working Set | WS / Input | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`60 MiB`** (`analyze --format json`, 3 runs) | `59.87 MiB` (`316.8k` events) | **0.549 s** | **114.4 / 109.1** | **98.6 MiB** | **1.65×** | Full HTML+JSON+Text: **0.576 s** (`+5.0%`), `98.8 MiB` |
| **`1 GiB`** (`analyze --format json`, 2 runs) | `1,024.00 MiB` (`5.33M` events) | **12.24 s** | **87.8 / 83.7** | **1,674.0 MiB** | **1.63×** | Exact **`16.98×`** RSS scaling for **`17.10×`** input bytes; full multi-format: **12.58 s** (`+2.8%`) |
| **`1 GiB .json.gz`** (`analyze --format json`) | `1,024.00 MiB` (`73.26 MiB` gz, `13.98×`) | **14.10 s** | **76.1 / 72.6** | **1,675.0 MiB** | **1.64×** | `+15.3%` time, **`+0.06%`** RSS vs uncompressed (proves streaming decompression) |
| **`1 GiB` + `--max-trace-bytes 100MiB`** | `1,024.00 MiB` (capped at `100 MiB`) | **0.715 s** | — | **74.7 MiB** | **0.07×** | Fail-fast exit code **`2`**, **`22.4×`** lower Peak WS, zero panic |

---

## Go Micro-Benchmarks (`pprof` Pass #3)

Measured on **12th Gen Intel Core i7-12650H** (Windows amd64, Go 1.27.5) on a **59.87 MiB** uncompressed (**4.34 MiB** gzipped) multi-step Kineto trace (`synth.ScaleLarge`, 600 steps × 28 layers):

| Benchmark | Wave 1 | Wave 2 (`pprof` #2) | Wave 6 (`pprof` #3 + Full Roofline) | Total Improvement |
|---|---:|---:|---:|---:|
| `BenchmarkParseLargeTrace` (JSON streaming) | 366.7 MB/s (`171.2 ms`, 183.6 MiB) | 477.0 MB/s (`131.6 ms`, 41.7 MiB) | **452.0–466.8 MB/s** (**134.5 ms**, **41.7 MiB**, 723 allocs) | **+27.3% faster, -77.3% alloc** |
| `BenchmarkParseGzipLargeTrace` (`.json.gz`) | 273.8 MB/s (`229.3 ms`, 184.0 MiB) | 328.9 MB/s (`190.9 ms`, 42.7 MiB) | **326.8 MB/s** (**192.1 ms**, **42.7 MiB**, 8,258 allocs) | **+19.4% faster, -76.8% alloc** |
| `BenchmarkEndToEndLargeTrace` (Full pipeline + Steps + Roofline) | 208.0 MB/s (`301.8 ms`, 242.6 MiB) | 227.8 MB/s (`275.6 ms`, 107.8 MiB) | **272.8 MB/s** (**230.1 ms**, **111.6 MiB**, **25,615 allocs**) | **+31.2% faster (+62.6% vs Wave 5A), -95.6% allocs** |
| `BenchmarkCluster4Ranks` (4-Rank Concurrent Cluster) | — | — | **3.89 ms/op** (**4.36 MiB**, 2,777 allocs) | Sub-4ms 4-rank straggler detection |

### Verification & Fuzzing

```bash
go vet ./...
go test -race -count=1 ./...    # verified passing on Linux amd64 & CI
go test -fuzz=FuzzParseTrace -fuzztime=10s ./internal/parser
go test -fuzz=FuzzSweepLine -fuzztime=10s ./internal/analyze
go test -fuzz=FuzzCluster -fuzztime=10s ./internal/cluster
go test -fuzz=FuzzTrend -fuzztime=10s ./internal/trend
```

---

## Documentation & License

- [CHANGELOG.md](CHANGELOG.md) — Release history & `v1.1.0` highlights
- [packaging/pypi/README.md](packaging/pypi/README.md) — Python wheel build & PyPI Trusted Publishing (OIDC) guide
- [CONTRIBUTING.md](CONTRIBUTING.md) — Engineering standards, testing, fuzzing, and PR guidelines
- [LICENSE](LICENSE) — MIT License (`Copyright (c) 2026 LynPtl`)
