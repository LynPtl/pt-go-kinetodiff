# Changelog

All notable changes to `kinetodiff` (`pt-go-kinetodiff`) are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/) and [Conventional Commits](https://www.conventionalcommits.org/).

## [1.0.0] - 2026-12-29

### Added
- **Zero-Dependency Streaming Kineto Parser (`internal/parser`, `internal/trace`)**: 256 KiB direct-buffer JSON byte scanner with gzip auto-detection, safety caps (`--max-trace-bytes`), UTF-16 surrogate boundary handling, `B`/`E` stack pairing, `ac2g` flow parsing, `"Input type"` zero-alloc precision classification, and truncated-tail recovery (~450–470 MB/s parse throughput).
- **CUPTI Correlation & Attribution (`internal/correlate`)**: Sweep-line host containment trees with L1-resident stack self-time accounting, PID/device-scoped correlation disambiguation, `cudaGraphLaunch` 1-to-many attribution, `ac2g` flow and lazy `External id` fallbacks, and launch queue latency percentiles.
- **Meta-HTA-Aligned Performance Engine (`internal/analyze`)**:
  - Exact sweep-line GPU temporal union (`Compute`, `Non-Overlapped Comm`, `Non-Overlapped Memory`, `Active GPU`, `Idle`), idle bubble taxonomy (`Host Wait`, `Kernel Wait`, `Sync Stall`), per-step `ProfilerStep#*` jitter breakdown, and `--clip-to-steps` / `--skip-warmup-steps` alignment.
  - **GPU Occupancy, Wave Quantization & Bandwidth Advisor**: NVIDIA 4-subpartition register-file occupancy, `sm_7x`/`sm_8x+` shared-memory granularity rounding, SM wave efficiency, and `gpu_memcpy` achieved bandwidth (`GB/s`).
  - **Hardware Roofline & Arithmetic Intensity Engine**: Built-in NVIDIA GPU registry (T4, L4, L40S, A100 40GB/80GB/SXM, H100, H200, B200, RTX 3090/4090/5090 + `deviceProperties` fallback), FLOPs/bytes modeling for GEMM/Attention/LayerNorm/elementwise ops, MFU %, compute vs memory bound classification, and interactive log-log Roofline plot.
- **Semantic Before/After `TraceDiff` & CI Regression Gate (`internal/diff`, `internal/gate`)**: Parallel trace loading, dtype-safe Triton/Inductor/CUDA kernel normalization (`--normalize-kernels`), strictly validated JSON `--policy` engine with deterministic exit codes (`0` pass, `1` regression fail, `2` error), and single-pass multi-format output (`--out-html`, `--out-md`, `--out-json`, `--out-text`).
- **Multi-Rank Distributed Straggler & NCCL Skew Engine (`kinetodiff cluster`, `internal/cluster`)**: Concurrent rank ingestion, persistent (including multi-rank degraded node ties) vs rotating straggler classification, NCCL collective barrier skew & wasted wait analysis, Rank-0 VRAM OOM hotspot detection, distributed CI gate, and interactive Cluster HTML Dashboard (Per-Rank stacked breakdown + Step × Rank straggler heatmap).
- **Flamegraph Ecosystem Exporter (`kinetodiff export`)**: Exports GPU, CPU, or Sync call-tree stacks to Brendan Gregg folded stacks (`flamegraph.pl` / `inferno`) and Speedscope v0.0.1 JSON (`speedscope.app`).
- **Real Tesla T4 Validation Suite**: Committed real PyTorch 2.14.1+cu130 Tesla T4 traces (`real_baseline`, `real_sync_leak`, `real_unfused_ops`, `real_host_starve`, `real_compiled_triton`, `real_cuda_graph`) validated head-to-head against Meta HTA (23x–69x faster, 17x–61x lower Peak RSS).
- **Release Packaging & CI**: Cross-platform CI (`ubuntu-latest` with `-race` + fuzzing, `windows-latest`), automated GitHub Release workflow building static binaries + `SHA256SUMS.txt` across 5 targets, and documented `examples/policy.json` + `examples/github-actions-kinetodiff.yml`.
