# Contributing to `kinetodiff`

Thank you for your interest in contributing to `kinetodiff`!

## Engineering Principles

- **Zero External Dependencies:** `go.mod` must remain pure Go standard library only (Go 1.24+). This guarantees fast offline builds, tiny static binaries, and zero supply-chain risk in air-gapped GPU clusters.
- **Deterministic & Race-Free:** All analyses, map iterations, and concurrent multi-rank pipelines must produce deterministic output and pass `go test -race -count=1 ./...`.
- **Conventional Commits:** Prefix commit messages with `feat:`, `fix:`, `perf:`, `test:`, `docs:`, or `ci:`.
- **Line Endings:** Source files use LF (`eol=lf` enforced by `.gitattributes`). Run `gofmt -w .` before committing.

## Development Workflow

```bash
# Format, vet, and run the full test suite (including real T4 trace regression tests)
gofmt -l .
go vet ./...
go test -race -count=1 ./...

# Run fuzz targets
go test -run='^$' -fuzz=FuzzParseTrace -fuzztime=10s ./internal/parser
go test -run='^$' -fuzz=FuzzSweepLine -fuzztime=10s ./internal/analyze
go test -run='^$' -fuzz=FuzzCluster -fuzztime=10s ./internal/cluster
go test -run='^$' -fuzz=FuzzTrend -fuzztime=10s ./internal/trend

# Run throughput & allocation benchmarks
go test -run='^$' -bench=. -benchmem ./internal/analyze ./internal/cluster
```

## Reporting Issues & Submitting Pull Requests

- Include a minimal reproducing Kineto trace snippet (or `gen-demo` command) for bug reports.
- Add automated unit regression tests for every bug fix and new feature.
- Never commit compiled binaries, `.prof` files, or traces containing private local filesystem paths.
