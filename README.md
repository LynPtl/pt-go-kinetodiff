# kinetodiff

**Zero-dependency, high-speed Go streaming analyzer, semantic Before/After `TraceDiff` engine, CI performance regression gate, and air-gapped interactive HTML report generator for PyTorch Kineto / Chrome traces (`*.json`, `*.json.gz`).**

Built to compete directly with heavy Python trace analyzers (Meta HTA, AMD TraceLens) while delivering **366+ MB/s streaming parse throughput**, **208+ MB/s end-to-end analysis**, compact pointer-free memory footprint, deterministic CI exit codes, and single-file interactive visualizations.

---

## Key Capabilities

- **Streaming Zero-Dependency Kineto Parser (`internal/parser`, `internal/trace`)**
  - Auto-detects gzip streams via magic bytes (`0x1f 0x8b`); handles both Kineto wrapper objects (`traceEvents`, `deviceProperties`, `distributedInfo`) and raw JSON arrays.
  - Custom 256 KiB direct-buffer JSON byte scanner with zero-copy string/number fast paths and `StringTable` interning into flat, pointer-free `Event` structs (GC `noscan`).
  - Handles scientific notation timestamps, out-of-order events, negative durations, `B`/`E` stack pairing per `(pid, tid)`, metadata tracks, `[memory]` instant samples, and graceful recovery of truncated/corrupted trace tails.
- **CUPTI Correlation & Host-to-Device Attribution (`internal/correlate`)**
  - Sweep-line stack reconstructs per-thread CPU operator containment trees and exact CPU self-time.
  - Links `user_annotation` / `python_function` / `cpu_op` → `cuda_runtime` / `cuda_driver` → GPU `kernel` / `gpu_memcpy` / `gpu_memset` via `correlation` (with `External id` fallback).
  - Computes per-kernel launch queue latency (`kernel.ts - runtime.ts`, mean/P50/P95/P99) and attributes explicit host-device sync calls (`cudaStreamSynchronize`, `cudaDeviceSynchronize`, blocking `cudaMemcpy`) to their owning PyTorch operator and call path.
- **Meta-HTA-Aligned Performance Engine (`internal/analyze`)**
  - **Exact Sweep-Line Interval Union** per GPU device (never double-counts concurrent streams): `Compute`, `Non-Overlapped Comm`, `Non-Overlapped Memory`, `Active GPU`, and `Idle (GPU Bubble)`.
  - **GPU Idle / Bubble Taxonomy**: `Host Wait` (CPU/DataLoader/GIL starvation), `Kernel Wait` (short inter-kernel gaps, default `<= 30us`), and `Sync Stall` (explicit host-device synchronization queue drains).
  - **Exact Comm-Compute Overlap Ratio**: `|Comm ∩ Compute| / |Comm|`.
  - **Small-Kernel Fragmentation & Launch-Bound Detection**: `<10us` / `<20us` / `<50us` shares, host launch overhead ratio, and top launch-bound CPU ops.
  - **Peak VRAM & Spike Attribution**: tracks allocated vs reserved bytes, caching allocator fragmentation ratio, and pinpoints the exact CPU operator active at peak VRAM.
  - **Automated Root-Cause Diagnosis**: severity-ranked (`CRITICAL`, `WARN`, `INFO`) findings with exact metrics, evidence, and concrete PyTorch/CUDA optimization recommendations.
- **Semantic Before/After `TraceDiff` & CI Regression Gate (`internal/diff`, `internal/gate`)**
  - Compares Baseline vs Candidate across Executive KPIs, temporal categories, per-kernel latency distributions (`P50`/`P95`/`P99`, `added`/`removed`/`regressed`/`improved`), per-CPU-op attributed GPU & sync deltas, and merged differential call trees.
  - Configurable CI thresholds via CLI flags or JSON `--policy` file with deterministic exit codes: `0` (pass), `1` (regression gate failed), `2` (usage/parse error).
- **Multi-Format Outputs & Air-Gapped Interactive HTML (`internal/report`)**
  - `text` (aligned terminal tables & progress bars), `json` (versioned schema `1.0`), `markdown` (GitHub PR Comment ready), and single-file `html` (zero external CDNs, dark/light theme, interactive Canvas Timeline & GPU Bubble Minimap with zoom/pan, Memory Timeline, searchable/sortable tables with CSV export, and interactive Flamegraph / Differential Call-Tree).

---

## Architecture

```mermaid
flowchart LR
    A["PyTorch Kineto Trace<br/>(.json / .json.gz)"] --> B["internal/parser<br/>Streaming Byte Scanner +<br/>StringTable Interning"]
    B --> C["internal/trace<br/>Pointer-Free []Event +<br/>[]MemoryEvent"]
    C --> D["internal/correlate<br/>Sweep-Line CPU Tree +<br/>CUPTI Correlation"]
    D --> E["internal/analyze<br/>Exact Sweep-Line Union +<br/>Idle Taxonomy + Diagnostics"]
    E --> F["internal/diff<br/>Semantic Before/After Diff +<br/>Differential Call-Tree"]
    F --> G["internal/gate<br/>CI Regression Policy Engine"]
    E --> H["internal/report<br/>text | json | markdown | html"]
    G --> H
```

---

## Installation & Build

Requires Go 1.24+ (zero third-party dependencies — builds cleanly offline):

```bash
git clone https://github.com/LynPtl/pt-go-kinetodiff.git
cd pt-go-kinetodiff
go build -o kinetodiff ./cmd/kinetodiff
```

---

## Quickstart

### 1. Generate Synthetic PyTorch Kineto Demo Traces

```bash
# Generate baseline + 4 realistic pathologies (sync-leak, tiny-kernels, dataloader-starve, comm-overlap)
kinetodiff gen-demo --out-dir ./demo-traces --scenario all --scale small
```

### 2. Single-Trace Analysis

```bash
# Terminal summary
kinetodiff analyze ./demo-traces/sync-leak_small.json

# Self-contained interactive HTML report (works 100% offline)
kinetodiff analyze ./demo-traces/sync-leak_small.json --format html --out analyze_report.html

# Structured JSON (schema v1.0)
kinetodiff analyze ./demo-traces/sync-leak_small.json --format json --out analyze.json
```

### 3. Before / After TraceDiff & CI Performance Gate

```bash
# Compare Baseline vs Candidate with CI regression thresholds
kinetodiff diff ./demo-traces/baseline_small.json ./demo-traces/sync-leak_small.json \
  --format html --out diff_report.html \
  --max-wall-regression-pct 5.0 \
  --max-bubble-increase-pct 3.0 \
  --max-sync-increase-ms 2.0 \
  --max-memory-increase-pct 10.0 \
  --max-kernel-regression-pct 15.0 \
  --min-overlap-pct 50.0

# Generate GitHub PR comment Markdown using a JSON policy file
kinetodiff diff baseline.json.gz candidate.json.gz \
  --policy .github/kinetodiff-policy.json \
  --format markdown --out pr_comment.md
```

Example `.github/kinetodiff-policy.json`:

```json
{
  "max_wall_regression_pct": 5.0,
  "max_bubble_increase_pct": 3.0,
  "max_sync_increase_ms": 2.0,
  "max_memory_increase_pct": 10.0,
  "max_kernel_regression_pct": 15.0,
  "kernel_min_impact_ms": 0.5,
  "min_overlap_pct": 55.0
}
```

### 4. GitHub Actions CI Regression Gate Snippet

```yaml
name: GPU Performance Regression Gate
on: [pull_request]

jobs:
  kinetodiff-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-go@v5
        with:
          go-version: '1.24'
      - name: Build kinetodiff
        run: go build -o kinetodiff ./cmd/kinetodiff
      - name: Run TraceDiff CI Gate
        id: gate
        continue-on-error: true
        run: |
          ./kinetodiff diff artifacts/baseline.json.gz artifacts/candidate.json.gz \
            --policy .github/kinetodiff-policy.json \
            --format markdown --out diff_summary.md
          echo "exit_code=$?" >> "$GITHUB_OUTPUT"
          ./kinetodiff diff artifacts/baseline.json.gz artifacts/candidate.json.gz \
            --policy .github/kinetodiff-policy.json \
            --format html --out diff_report.html || true
      - name: Upload Interactive HTML Report
        uses: actions/upload-artifact@v4
        with:
          name: kinetodiff-html-report
          path: diff_report.html
      - name: Enforce Gate Verdict
        if: steps.gate.outputs.exit_code != '0'
        run: |
          cat diff_summary.md >> "$GITHUB_STEP_SUMMARY"
          exit 1
```

---

## Cross-Validation Against Meta HTA

Validate `kinetodiff` metrics side-by-side against Meta Holistic Trace Analysis (`HolisticTraceAnalysis`) on real PyTorch traces:

```bash
python scripts/compare_hta.py \
  --trace-dir /path/to/pytorch_traces \
  --kinetodiff ./kinetodiff \
  --tolerance-pp 2.5 \
  --json-out hta_validation.json
```

---

## Measured Benchmarks

Measured on **12th Gen Intel Core i7-12650H** (Windows amd64, Go 1.27.5) on a realistic **59.87 MiB** uncompressed (**4.34 MiB** gzipped) synthetic PyTorch Kineto training trace (`synth.ScaleLarge`, 600 steps × 28 layers):

| Benchmark | Trace Size | Latency | Throughput | Alloc / op | Allocs / op |
|---|---:|---:|---:|---:|---:|
| `BenchmarkParseLargeTrace` (JSON streaming) | 59.87 MiB | **171.2 ms** | **366.7 MB/s** | 183.6 MiB | **764** |
| `BenchmarkParseGzipLargeTrace` (`.json.gz`) | 59.87 MiB | **229.3 ms** | **273.8 MB/s** | 184.0 MiB | **8,299** |
| `BenchmarkEndToEndLargeTrace` (Parse + Correlate + HTA Analyze + CallTree + Timeline + Diagnostics) | 59.87 MiB | **301.8 ms** | **208.0 MB/s** | 242.6 MiB | **35,293** |

Run locally:

```bash
go test -v -run '^$' -bench Benchmark -benchmem ./internal/analyze
```

### Fuzz & Correctness Verification

```bash
go vet ./...
go test ./...
go test -fuzz=FuzzParseTrace -fuzztime=10s ./internal/parser
go test -fuzz=FuzzSweepLine -fuzztime=10s ./internal/analyze
```

---

## License

MIT
