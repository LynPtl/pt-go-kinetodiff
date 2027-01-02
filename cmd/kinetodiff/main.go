package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/cluster"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/gate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
	"github.com/LynPtl/pt-go-kinetodiff/internal/report"
	"github.com/LynPtl/pt-go-kinetodiff/internal/server"
	"github.com/LynPtl/pt-go-kinetodiff/internal/synth"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trend"
	"github.com/LynPtl/pt-go-kinetodiff/internal/version"
)

const (
	exitOK       = 0
	exitGateFail = 1
	exitErr      = 2
)

// optionalFloatFlag implements flag.Value for optional numeric thresholds
// without printing "(default NaN)" in --help, and rejecting NaN/Inf values.
type optionalFloatFlag struct {
	set bool
	val float64
}

func (f *optionalFloatFlag) String() string {
	if f == nil || !f.set {
		return ""
	}
	return strconv.FormatFloat(f.val, 'f', -1, 64)
}

func (f *optionalFloatFlag) Set(s string) error {
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil {
		return fmt.Errorf("invalid number %q", s)
	}
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return fmt.Errorf("value must be finite (got %q)", s)
	}
	f.val = v
	f.set = true
	return nil
}

func main() {
	os.Exit(runWithStdin(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	return runWithStdin(args, os.Stdin, stdout, stderr)
}

func runWithStdin(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return exitErr
	}

	switch args[0] {
	case "analyze":
		return runAnalyze(args[1:], stdin, stdout, stderr)
	case "diff":
		return runDiff(args[1:], stdin, stdout, stderr)
	case "cluster":
		return runCluster(args[1:], stdout, stderr)
	case "trend":
		return runTrend(args[1:], stdout, stderr)
	case "export":
		return runExport(args[1:], stdin, stdout, stderr)
	case "serve":
		return runServe(args[1:], stdout, stderr)
	case "gen-demo":
		return runGenDemo(args[1:], stdout, stderr)
	case "version", "--version", "-v":
		fmt.Fprintln(stdout, version.String())
		return exitOK
	case "help", "-h", "--help":
		printUsage(stdout)
		return exitOK
	default:
		fmt.Fprintf(stderr, "error: unknown command %q\n\n", args[0])
		printUsage(stderr)
		return exitErr
	}
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, `kinetodiff — High-speed PyTorch Kineto trace analyzer, Before/After TraceDiff engine, and CI regression gate.

Usage:
  kinetodiff analyze <trace.json[.gz] | -> [flags]
  kinetodiff diff <baseline.json[.gz] | -> <candidate.json[.gz] | -> [flags]
  kinetodiff cluster <dir-or-rank-traces...> [flags]
  kinetodiff trend <dir-or-run-files...> [flags]
  kinetodiff export <trace.json[.gz] | -> --format folded|speedscope [flags]
  kinetodiff serve [--addr 127.0.0.1:8787] [--workspace .] [flags]
  kinetodiff gen-demo --out-dir <dir> [flags]
  kinetodiff version

Commands:
  analyze   Analyze a single Kineto/Chrome trace (HTA-aligned sweep-line breakdown, roofline, bubbles, occupancy, memory, diagnostics)
  diff      Semantic Before/After comparison with parallel loading, kernel normalization, and CI regression gate
  cluster   Multi-rank distributed DDP/FSDP/TP straggler, NCCL barrier skew, and Rank-0 VRAM imbalance analysis
  trend     Longitudinal CI performance creep, OLS regression slope, and change-point detection across N commits/runs
  export    Export trace call-tree stacks to Brendan Gregg folded stacks or Speedscope v0.0.1 JSON
  serve     Launch zero-dependency local KinetoDiff Web Studio (analyze, diff, cluster, trend, instant demos)
  gen-demo  Generate realistic synthetic PyTorch Kineto demo traces (baseline, pathologies, cluster-straggler, or trend-creep)
  version   Print version and build metadata

Exit Codes:
  0  Success (or CI gate passed)
  1  CI performance regression gate failed
  2  Invalid usage or parse/I/O error

Run 'kinetodiff <command> --help' for command-specific flags.
`)
}

func normalizeFormat(f string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(f)) {
	case "text", "txt":
		return "text", true
	case "json":
		return "json", true
	case "markdown", "md":
		return "markdown", true
	case "html":
		return "html", true
	default:
		return "", false
	}
}

func parseTraceInput(path string, stdin io.Reader, opts parser.ParseOptions) (*trace.Trace, error) {
	if path == "-" {
		tr, err := parser.ParseReaderWithOptions(stdin, 0, opts)
		if err != nil {
			return nil, fmt.Errorf("parse trace from stdin: %w", err)
		}
		if tr.TraceName == "" {
			tr.TraceName = "stdin"
		}
		return tr, nil
	}
	return parser.ParseFileWithOptions(path, opts)
}

func runAnalyze(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("analyze", flag.ContinueOnError)
	fs.SetOutput(stderr)

	format := fs.String("format", "text", "Output format: text, json, markdown, html")
	outPath := fs.String("out", "", "Write primary report to file instead of stdout")
	outHTML := fs.String("out-html", "", "Write interactive HTML report to file in the same pass")
	outMD := fs.String("out-md", "", "Write Markdown report to file in the same pass")
	outJSON := fs.String("out-json", "", "Write JSON report to file in the same pass")
	outText := fs.String("out-text", "", "Write text report to file in the same pass")
	kernelWaitUs := fs.Float64("kernel-wait-us", 30.0, "Max inter-kernel gap (us) classified as Kernel Wait")
	htaCompatIdle := fs.Bool("hta-compat-idle", false, "Use Meta HTA 0.5.0 idle precedence (classify late-launch short gaps <= kernel-wait-us as Host Wait)")
	topN := fs.Int("top", 20, "Max rows in summary tables (0 = default/all)")
	clipToSteps := fs.Bool("clip-to-steps", false, "Clip GPU temporal/idle analysis strictly to ProfilerStep#* bounds (HTA parity)")
	skipWarmup := fs.Int("skip-warmup-steps", 0, "Number of initial ProfilerStep#* iterations to skip as warmup")
	maxTraceBytes := fs.Int64("max-trace-bytes", parser.DefaultMaxDecompressedBytes, "Max decompressed trace bytes safety cap")

	boolFlags := map[string]bool{
		"clip-to-steps":   true,
		"hta-compat-idle": true,
	}
	reordered := reorderFlags(args, boolFlags)
	if err := fs.Parse(reordered); err != nil {
		if err == flag.ErrHelp {
			return exitOK
		}
		return exitErr
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, "error: analyze requires exactly 1 trace path (or '-' for stdin): kinetodiff analyze <trace> [flags]")
		return exitErr
	}

	// Track which flags were explicitly set.
	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })

	// Pre-validate all flags BEFORE parsing or touching any output files.
	normFmt, ok := normalizeFormat(*format)
	if !ok {
		fmt.Fprintf(stderr, "error: unsupported format %q (valid: text, json, markdown, html)\n", *format)
		return exitErr
	}
	if math.IsNaN(*kernelWaitUs) || math.IsInf(*kernelWaitUs, 0) || *kernelWaitUs <= 0 {
		fmt.Fprintf(stderr, "error: --kernel-wait-us must be a finite number > 0 (got %v)\n", *kernelWaitUs)
		return exitErr
	}
	if *topN < 0 {
		fmt.Fprintf(stderr, "error: --top must be >= 0 (got %d)\n", *topN)
		return exitErr
	}
	if *skipWarmup < 0 {
		fmt.Fprintf(stderr, "error: --skip-warmup-steps must be >= 0 (got %d)\n", *skipWarmup)
		return exitErr
	}
	if *maxTraceBytes <= 0 {
		fmt.Fprintf(stderr, "error: --max-trace-bytes must be > 0 (got %d)\n", *maxTraceBytes)
		return exitErr
	}
	if err := validateOutputPaths(*outPath, *outHTML, *outMD, *outJSON, *outText); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	pOpts := parser.DefaultParseOptions()
	pOpts.MaxDecompressedBytes = *maxTraceBytes

	tracePath := fs.Arg(0)
	tr, err := parseTraceInput(tracePath, stdin, pOpts)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	opts := analyze.DefaultOptions()
	opts.KernelWaitThresholdUs = *kernelWaitUs
	opts.TopN = *topN
	opts.ClipToSteps = *clipToSteps
	opts.SkipWarmupSteps = *skipWarmup
	opts.HTACompatIdle = *htaCompatIdle
	rep := analyze.Analyze(tr, opts)

	htmlLimit := report.DefaultHTMLMaxTableRows
	if visited["top"] && *topN > 0 {
		htmlLimit = *topN
	}

	writeAnalyzeFmt := func(w io.Writer, f string) error {
		switch f {
		case "text":
			return report.WriteAnalyzeText(w, rep, *topN)
		case "json":
			return report.WriteAnalyzeJSON(w, rep)
		case "markdown":
			return report.WriteAnalyzeMarkdown(w, rep, *topN)
		case "html":
			return report.WriteAnalyzeHTMLWithLimit(w, rep, htmlLimit)
		default:
			return fmt.Errorf("unsupported format %q", f)
		}
	}

	hasMulti := *outHTML != "" || *outMD != "" || *outJSON != "" || *outText != ""
	if hasMulti {
		if *outHTML != "" {
			if err := writeReportFile(*outHTML, func(w io.Writer) error { return writeAnalyzeFmt(w, "html") }); err != nil {
				fmt.Fprintf(stderr, "error writing HTML report: %v\n", err)
				return exitErr
			}
		}
		if *outMD != "" {
			if err := writeReportFile(*outMD, func(w io.Writer) error { return writeAnalyzeFmt(w, "markdown") }); err != nil {
				fmt.Fprintf(stderr, "error writing Markdown report: %v\n", err)
				return exitErr
			}
		}
		if *outJSON != "" {
			if err := writeReportFile(*outJSON, func(w io.Writer) error { return writeAnalyzeFmt(w, "json") }); err != nil {
				fmt.Fprintf(stderr, "error writing JSON report: %v\n", err)
				return exitErr
			}
		}
		if *outText != "" {
			if err := writeReportFile(*outText, func(w io.Writer) error { return writeAnalyzeFmt(w, "text") }); err != nil {
				fmt.Fprintf(stderr, "error writing text report: %v\n", err)
				return exitErr
			}
		}
	}

	// Write primary output unless suppressed by multi-output flags with no explicit --out or --format.
	if !hasMulti || *outPath != "" || visited["format"] {
		if *outPath != "" {
			if err := writeReportFile(*outPath, func(w io.Writer) error { return writeAnalyzeFmt(w, normFmt) }); err != nil {
				fmt.Fprintf(stderr, "error writing report: %v\n", err)
				return exitErr
			}
		} else {
			if err := writeAnalyzeFmt(stdout, normFmt); err != nil {
				fmt.Fprintf(stderr, "error writing report: %v\n", err)
				return exitErr
			}
		}
	}

	return exitOK
}

func runDiff(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("diff", flag.ContinueOnError)
	fs.SetOutput(stderr)

	format := fs.String("format", "text", "Output format: text, json, markdown, html")
	outPath := fs.String("out", "", "Write primary report to file instead of stdout")
	outHTML := fs.String("out-html", "", "Write interactive HTML diff report to file in the same pass")
	outMD := fs.String("out-md", "", "Write Markdown diff report to file in the same pass")
	outJSON := fs.String("out-json", "", "Write JSON diff report to file in the same pass")
	outText := fs.String("out-text", "", "Write text diff report to file in the same pass")
	policyPath := fs.String("policy", "", "Path to JSON CI gate policy file")
	kernelWaitUs := fs.Float64("kernel-wait-us", 30.0, "Max inter-kernel gap (us) classified as Kernel Wait")
	htaCompatIdle := fs.Bool("hta-compat-idle", false, "Use Meta HTA 0.5.0 idle precedence (classify late-launch short gaps <= kernel-wait-us as Host Wait)")
	topN := fs.Int("top", 25, "Max rows in summary tables (0 = default/all)")
	clipToSteps := fs.Bool("clip-to-steps", false, "Clip GPU temporal/idle analysis strictly to ProfilerStep#* bounds")
	skipWarmup := fs.Int("skip-warmup-steps", 0, "Number of initial ProfilerStep#* iterations to skip as warmup")
	normalizeKernels := fs.Bool("normalize-kernels", true, "Normalize Triton/Inductor/CUDA JIT suffixes & hex addresses when matching kernels")
	noNormalizeKernels := fs.Bool("no-normalize-kernels", false, "Disable kernel name normalization (match raw kernel symbols)")
	maxTraceBytes := fs.Int64("max-trace-bytes", parser.DefaultMaxDecompressedBytes, "Max decompressed trace bytes safety cap")

	var (
		maxWallReg      optionalFloatFlag
		maxBubbleInc    optionalFloatFlag
		maxSyncInc      optionalFloatFlag
		maxMemInc       optionalFloatFlag
		maxKernelReg    optionalFloatFlag
		kernelMinImpact optionalFloatFlag
		kernelMinBase   optionalFloatFlag
		maxAddedKernel  optionalFloatFlag
		minOverlap      optionalFloatFlag
	)
	fs.Var(&maxWallReg, "max-wall-regression-pct", "Fail if GPU window / wall time regresses more than X%")
	fs.Var(&maxBubbleInc, "max-bubble-increase-pct", "Fail if GPU idle/bubble % increases by more than X pp")
	fs.Var(&maxSyncInc, "max-sync-increase-ms", "Fail if Sync Stall time increases by more than X ms")
	fs.Var(&maxMemInc, "max-memory-increase-pct", "Fail if peak allocated VRAM increases by more than X%")
	fs.Var(&maxKernelReg, "max-kernel-regression-pct", "Fail if any significant or newly added kernel regresses more than X%")
	fs.Var(&kernelMinImpact, "kernel-min-impact-ms", "Min absolute kernel delta (ms) for max-kernel-regression-pct (default 0.5)")
	fs.Var(&kernelMinBase, "kernel-min-base-ms", "Min baseline kernel time (ms) for % kernel regression gate (default 0.1)")
	fs.Var(&maxAddedKernel, "max-added-kernel-ms", "Fail if any newly added kernel exceeds X ms total GPU time")
	fs.Var(&minOverlap, "min-overlap-pct", "Fail if comm-compute overlap drops below X%")

	boolFlags := map[string]bool{
		"clip-to-steps":        true,
		"hta-compat-idle":      true,
		"normalize-kernels":    true,
		"no-normalize-kernels": true,
	}
	reordered := reorderFlags(args, boolFlags)
	if err := fs.Parse(reordered); err != nil {
		if err == flag.ErrHelp {
			return exitOK
		}
		return exitErr
	}
	if fs.NArg() != 2 {
		fmt.Fprintln(stderr, "error: diff requires exactly 2 trace paths: kinetodiff diff <baseline> <candidate> [flags]")
		return exitErr
	}

	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })

	// Pre-validate all flags and policy BEFORE parsing or creating output files.
	normFmt, ok := normalizeFormat(*format)
	if !ok {
		fmt.Fprintf(stderr, "error: unsupported format %q (valid: text, json, markdown, html)\n", *format)
		return exitErr
	}
	if math.IsNaN(*kernelWaitUs) || math.IsInf(*kernelWaitUs, 0) || *kernelWaitUs <= 0 {
		fmt.Fprintf(stderr, "error: --kernel-wait-us must be a finite number > 0 (got %v)\n", *kernelWaitUs)
		return exitErr
	}
	if *topN < 0 {
		fmt.Fprintf(stderr, "error: --top must be >= 0 (got %d)\n", *topN)
		return exitErr
	}
	if *skipWarmup < 0 {
		fmt.Fprintf(stderr, "error: --skip-warmup-steps must be >= 0 (got %d)\n", *skipWarmup)
		return exitErr
	}
	if *maxTraceBytes <= 0 {
		fmt.Fprintf(stderr, "error: --max-trace-bytes must be > 0 (got %d)\n", *maxTraceBytes)
		return exitErr
	}
	basePath := fs.Arg(0)
	candPath := fs.Arg(1)
	if basePath == "-" && candPath == "-" {
		fmt.Fprintln(stderr, "error: cannot read both baseline and candidate from stdin ('-')")
		return exitErr
	}

	var policy gate.Policy
	if *policyPath != "" {
		var err error
		policy, err = gate.LoadPolicy(*policyPath)
		if err != nil {
			fmt.Fprintf(stderr, "error: %v\n", err)
			return exitErr
		}
	}
	// CLI flags override policy file values.
	if maxWallReg.set {
		policy.MaxWallRegressionPct = gate.Float64Ptr(maxWallReg.val)
	}
	if maxBubbleInc.set {
		policy.MaxBubbleIncreasePct = gate.Float64Ptr(maxBubbleInc.val)
	}
	if maxSyncInc.set {
		policy.MaxSyncIncreaseMs = gate.Float64Ptr(maxSyncInc.val)
	}
	if maxMemInc.set {
		policy.MaxMemoryIncreasePct = gate.Float64Ptr(maxMemInc.val)
	}
	if maxKernelReg.set {
		policy.MaxKernelRegressionPct = gate.Float64Ptr(maxKernelReg.val)
	}
	if kernelMinImpact.set {
		policy.KernelMinImpactMs = gate.Float64Ptr(kernelMinImpact.val)
	}
	if kernelMinBase.set {
		policy.KernelMinBaseMs = gate.Float64Ptr(kernelMinBase.val)
	}
	if maxAddedKernel.set {
		policy.MaxAddedKernelMs = gate.Float64Ptr(maxAddedKernel.val)
	}
	if minOverlap.set {
		policy.MinOverlapPct = gate.Float64Ptr(minOverlap.val)
	}
	if err := policy.Validate(); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	if err := validateOutputPaths(*outPath, *outHTML, *outMD, *outJSON, *outText); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	pOpts := parser.DefaultParseOptions()
	pOpts.MaxDecompressedBytes = *maxTraceBytes

	aOpts := analyze.DefaultOptions()
	aOpts.KernelWaitThresholdUs = *kernelWaitUs
	aOpts.TopN = *topN
	aOpts.ClipToSteps = *clipToSteps
	aOpts.SkipWarmupSteps = *skipWarmup
	aOpts.HTACompatIdle = *htaCompatIdle

	// Load and analyze baseline and candidate in parallel (except when either reads from stdin).
	var baseRep, candRep *analyze.Report
	var baseErr, candErr error

	loadAndAnalyze := func(path string) (*analyze.Report, error) {
		tr, err := parseTraceInput(path, stdin, pOpts)
		if err != nil {
			return nil, err
		}
		return analyze.Analyze(tr, aOpts), nil
	}

	if basePath == "-" || candPath == "-" {
		baseRep, baseErr = loadAndAnalyze(basePath)
		if baseErr == nil {
			candRep, candErr = loadAndAnalyze(candPath)
		}
	} else {
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			baseRep, baseErr = loadAndAnalyze(basePath)
		}()
		go func() {
			defer wg.Done()
			candRep, candErr = loadAndAnalyze(candPath)
		}()
		wg.Wait()
	}

	if baseErr != nil {
		fmt.Fprintf(stderr, "error: %v\n", baseErr)
		return exitErr
	}
	if candErr != nil {
		fmt.Fprintf(stderr, "error: %v\n", candErr)
		return exitErr
	}

	dOpts := diff.DefaultOptions()
	dOpts.NormalizeKernels = *normalizeKernels && !*noNormalizeKernels
	dr := diff.Compare(baseRep, candRep, dOpts)

	var gateRes *diff.GateSummary
	if policy.HasRules() {
		gateRes = gate.Evaluate(dr, policy)
	}

	htmlLimit := report.DefaultHTMLMaxTableRows
	if visited["top"] && *topN > 0 {
		htmlLimit = *topN
	}

	writeDiffFmt := func(w io.Writer, f string) error {
		switch f {
		case "text":
			return report.WriteDiffText(w, dr, *topN)
		case "json":
			return report.WriteDiffJSON(w, dr)
		case "markdown":
			return report.WriteDiffMarkdown(w, dr, *topN)
		case "html":
			return report.WriteDiffHTMLWithLimit(w, dr, htmlLimit)
		default:
			return fmt.Errorf("unsupported format %q", f)
		}
	}

	hasMulti := *outHTML != "" || *outMD != "" || *outJSON != "" || *outText != ""
	if hasMulti {
		if *outHTML != "" {
			if err := writeReportFile(*outHTML, func(w io.Writer) error { return writeDiffFmt(w, "html") }); err != nil {
				fmt.Fprintf(stderr, "error writing HTML report: %v\n", err)
				return exitErr
			}
		}
		if *outMD != "" {
			if err := writeReportFile(*outMD, func(w io.Writer) error { return writeDiffFmt(w, "markdown") }); err != nil {
				fmt.Fprintf(stderr, "error writing Markdown report: %v\n", err)
				return exitErr
			}
		}
		if *outJSON != "" {
			if err := writeReportFile(*outJSON, func(w io.Writer) error { return writeDiffFmt(w, "json") }); err != nil {
				fmt.Fprintf(stderr, "error writing JSON report: %v\n", err)
				return exitErr
			}
		}
		if *outText != "" {
			if err := writeReportFile(*outText, func(w io.Writer) error { return writeDiffFmt(w, "text") }); err != nil {
				fmt.Fprintf(stderr, "error writing text report: %v\n", err)
				return exitErr
			}
		}
	}

	if !hasMulti || *outPath != "" || visited["format"] {
		if *outPath != "" {
			if err := writeReportFile(*outPath, func(w io.Writer) error { return writeDiffFmt(w, normFmt) }); err != nil {
				fmt.Fprintf(stderr, "error writing report: %v\n", err)
				return exitErr
			}
		} else {
			if err := writeDiffFmt(stdout, normFmt); err != nil {
				fmt.Fprintf(stderr, "error writing report: %v\n", err)
				return exitErr
			}
		}
	}

	if gateRes != nil && !gateRes.Passed {
		return exitGateFail
	}
	return exitOK
}

func runCluster(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cluster", flag.ContinueOnError)
	fs.SetOutput(stderr)

	format := fs.String("format", "text", "Output format: text, json, markdown, html")
	outPath := fs.String("out", "", "Write primary report to file instead of stdout")
	outHTML := fs.String("out-html", "", "Write interactive HTML cluster dashboard to file in the same pass")
	outMD := fs.String("out-md", "", "Write Markdown cluster summary to file in the same pass")
	outJSON := fs.String("out-json", "", "Write JSON cluster report to file in the same pass")
	outText := fs.String("out-text", "", "Write text cluster summary to file in the same pass")
	kernelWaitUs := fs.Float64("kernel-wait-us", 30.0, "Max inter-kernel gap (us) classified as Kernel Wait")
	htaCompatIdle := fs.Bool("hta-compat-idle", false, "Use Meta HTA 0.5.0 idle precedence (classify late-launch short gaps <= kernel-wait-us as Host Wait)")
	clipToSteps := fs.Bool("clip-to-steps", false, "Clip GPU temporal/idle analysis strictly to ProfilerStep#* bounds")
	skipWarmup := fs.Int("skip-warmup-steps", 0, "Number of initial ProfilerStep#* iterations to skip as warmup")
	maxTraceBytes := fs.Int64("max-trace-bytes", parser.DefaultMaxDecompressedBytes, "Max decompressed bytes safety cap per rank trace")
	workers := fs.Int("workers", 0, "Max concurrent rank parse/analyze workers (0 = NumCPU)")

	var (
		maxComputeSkew   optionalFloatFlag
		maxCommSkew      optionalFloatFlag
		maxMemImbalance  optionalFloatFlag
		minClusterActive optionalFloatFlag
	)
	fs.Var(&maxComputeSkew, "max-compute-skew-pct", "Fail if cross-rank compute skew exceeds X%")
	fs.Var(&maxCommSkew, "max-comm-skew-pct", "Fail if cross-rank NCCL comm skew exceeds X%")
	fs.Var(&maxMemImbalance, "max-mem-imbalance-pct", "Fail if cross-rank peak VRAM imbalance exceeds X%")
	fs.Var(&minClusterActive, "min-cluster-active-pct", "Fail if mean cluster GPU active % drops below X%")

	reordered := reorderFlags(args, map[string]bool{"clip-to-steps": true, "hta-compat-idle": true})
	if err := fs.Parse(reordered); err != nil {
		if err == flag.ErrHelp {
			return exitOK
		}
		return exitErr
	}
	if fs.NArg() < 1 {
		fmt.Fprintln(stderr, "error: cluster requires a directory, glob, or rank trace paths: kinetodiff cluster <dir-or-files...> [flags]")
		return exitErr
	}

	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })

	normFmt, ok := normalizeFormat(*format)
	if !ok {
		fmt.Fprintf(stderr, "error: unsupported format %q (valid: text, json, markdown, html)\n", *format)
		return exitErr
	}
	if math.IsNaN(*kernelWaitUs) || math.IsInf(*kernelWaitUs, 0) || *kernelWaitUs <= 0 {
		fmt.Fprintf(stderr, "error: --kernel-wait-us must be a finite number > 0 (got %v)\n", *kernelWaitUs)
		return exitErr
	}
	if *skipWarmup < 0 {
		fmt.Fprintf(stderr, "error: --skip-warmup-steps must be >= 0 (got %d)\n", *skipWarmup)
		return exitErr
	}
	if *maxTraceBytes <= 0 {
		fmt.Fprintf(stderr, "error: --max-trace-bytes must be > 0 (got %d)\n", *maxTraceBytes)
		return exitErr
	}
	if *workers < 0 {
		fmt.Fprintf(stderr, "error: --workers must be >= 0 (got %d)\n", *workers)
		return exitErr
	}

	var gatePol cluster.GatePolicy
	if maxComputeSkew.set {
		gatePol.MaxComputeSkewPct = cluster.Float64Ptr(maxComputeSkew.val)
	}
	if maxCommSkew.set {
		gatePol.MaxCommSkewPct = cluster.Float64Ptr(maxCommSkew.val)
	}
	if maxMemImbalance.set {
		gatePol.MaxMemImbalancePct = cluster.Float64Ptr(maxMemImbalance.val)
	}
	if minClusterActive.set {
		gatePol.MinClusterActivePct = cluster.Float64Ptr(minClusterActive.val)
	}
	if err := gatePol.Validate(); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	if err := validateOutputPaths(*outPath, *outHTML, *outMD, *outJSON, *outText); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	cOpts := cluster.DefaultOptions()
	cOpts.AnalyzeOptions.KernelWaitThresholdUs = *kernelWaitUs
	cOpts.AnalyzeOptions.ClipToSteps = *clipToSteps
	cOpts.AnalyzeOptions.SkipWarmupSteps = *skipWarmup
	cOpts.AnalyzeOptions.HTACompatIdle = *htaCompatIdle
	cOpts.ParseOptions.MaxDecompressedBytes = *maxTraceBytes
	if *workers > 0 {
		cOpts.MaxWorkers = *workers
	}

	cr, err := cluster.LoadAndAnalyze(fs.Args(), cOpts)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	var gateRes *diff.GateSummary
	if gatePol.HasRules() {
		gateRes = cluster.EvaluateGate(cr, gatePol)
	}

	writeClusterFmt := func(w io.Writer, f string) error {
		switch f {
		case "text":
			return report.WriteClusterText(w, cr)
		case "json":
			return report.WriteClusterJSON(w, cr)
		case "markdown":
			return report.WriteClusterMarkdown(w, cr)
		case "html":
			return report.WriteClusterHTML(w, cr)
		default:
			return fmt.Errorf("unsupported format %q", f)
		}
	}

	hasMulti := *outHTML != "" || *outMD != "" || *outJSON != "" || *outText != ""
	if hasMulti {
		if *outHTML != "" {
			if err := writeReportFile(*outHTML, func(w io.Writer) error { return writeClusterFmt(w, "html") }); err != nil {
				fmt.Fprintf(stderr, "error writing cluster HTML report: %v\n", err)
				return exitErr
			}
		}
		if *outMD != "" {
			if err := writeReportFile(*outMD, func(w io.Writer) error { return writeClusterFmt(w, "markdown") }); err != nil {
				fmt.Fprintf(stderr, "error writing cluster Markdown report: %v\n", err)
				return exitErr
			}
		}
		if *outJSON != "" {
			if err := writeReportFile(*outJSON, func(w io.Writer) error { return writeClusterFmt(w, "json") }); err != nil {
				fmt.Fprintf(stderr, "error writing cluster JSON report: %v\n", err)
				return exitErr
			}
		}
		if *outText != "" {
			if err := writeReportFile(*outText, func(w io.Writer) error { return writeClusterFmt(w, "text") }); err != nil {
				fmt.Fprintf(stderr, "error writing cluster text report: %v\n", err)
				return exitErr
			}
		}
	}

	if !hasMulti || *outPath != "" || visited["format"] {
		if *outPath != "" {
			if err := writeReportFile(*outPath, func(w io.Writer) error { return writeClusterFmt(w, normFmt) }); err != nil {
				fmt.Fprintf(stderr, "error writing cluster report: %v\n", err)
				return exitErr
			}
		} else {
			if err := writeClusterFmt(stdout, normFmt); err != nil {
				fmt.Fprintf(stderr, "error writing cluster report: %v\n", err)
				return exitErr
			}
		}
	}

	if gateRes != nil && !gateRes.Passed {
		return exitGateFail
	}
	return exitOK
}

func runTrend(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("trend", flag.ContinueOnError)
	fs.SetOutput(stderr)

	format := fs.String("format", "text", "Output format: text, json, markdown, html")
	outPath := fs.String("out", "", "Write primary report to file instead of stdout")
	outHTML := fs.String("out-html", "", "Write interactive HTML trend dashboard to file in the same pass")
	outMD := fs.String("out-md", "", "Write Markdown trend summary to file in the same pass")
	outJSON := fs.String("out-json", "", "Write JSON trend report to file in the same pass")
	outText := fs.String("out-text", "", "Write text trend summary to file in the same pass")
	labelsStr := fs.String("labels", "", "Optional comma-separated run/commit labels matching input order (e.g. c1,c2,c3)")
	topN := fs.Int("top", 15, "Max drifting kernel rows in text/markdown tables")
	kernelWaitUs := fs.Float64("kernel-wait-us", 30.0, "Max inter-kernel gap (us) classified as Kernel Wait")
	htaCompatIdle := fs.Bool("hta-compat-idle", false, "Use Meta HTA 0.5.0 idle precedence (classify late-launch short gaps <= kernel-wait-us as Host Wait)")
	clipToSteps := fs.Bool("clip-to-steps", false, "Clip GPU temporal/idle analysis strictly to ProfilerStep#* bounds")
	skipWarmup := fs.Int("skip-warmup-steps", 0, "Number of initial ProfilerStep#* iterations to skip as warmup")
	normalizeKernels := fs.Bool("normalize-kernels", true, "Normalize Triton/Inductor/CUDA JIT suffixes & hex addresses across runs")
	noNormalizeKernels := fs.Bool("no-normalize-kernels", false, "Disable kernel name normalization across runs")
	maxTraceBytes := fs.Int64("max-trace-bytes", parser.DefaultMaxDecompressedBytes, "Max decompressed bytes safety cap per trace")
	workers := fs.Int("workers", 0, "Max concurrent run parse/analyze workers (0 = NumCPU)")

	var (
		maxCumReg     optionalFloatFlag
		maxSlope      optionalFloatFlag
		maxBubbleDrft optionalFloatFlag
		maxVRAMDrft   optionalFloatFlag
	)
	fs.Var(&maxCumReg, "max-cumulative-regression-pct", "Fail if cumulative latency drift (first -> latest) exceeds X%")
	fs.Var(&maxSlope, "max-slope-pct-per-run", "Fail if OLS regression slope exceeds X%/run when R^2 >= 0.5")
	fs.Var(&maxBubbleDrft, "max-bubble-drift-pct", "Fail if GPU idle/bubble share drifts more than X pp")
	fs.Var(&maxVRAMDrft, "max-vram-drift-pct", "Fail if peak allocated VRAM drifts more than X%")

	reordered := reorderFlags(args, map[string]bool{
		"clip-to-steps":        true,
		"hta-compat-idle":      true,
		"normalize-kernels":    true,
		"no-normalize-kernels": true,
	})
	if err := fs.Parse(reordered); err != nil {
		if err == flag.ErrHelp {
			return exitOK
		}
		return exitErr
	}
	if fs.NArg() < 1 {
		fmt.Fprintln(stderr, "error: trend requires a directory, glob, or >=2 run paths: kinetodiff trend <dir-or-run-files...> [flags]")
		return exitErr
	}

	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })

	normFmt, ok := normalizeFormat(*format)
	if !ok {
		fmt.Fprintf(stderr, "error: unsupported format %q (valid: text, json, markdown, html)\n", *format)
		return exitErr
	}
	if math.IsNaN(*kernelWaitUs) || math.IsInf(*kernelWaitUs, 0) || *kernelWaitUs <= 0 {
		fmt.Fprintf(stderr, "error: --kernel-wait-us must be a finite number > 0 (got %v)\n", *kernelWaitUs)
		return exitErr
	}
	if *topN < 0 {
		fmt.Fprintf(stderr, "error: --top must be >= 0 (got %d)\n", *topN)
		return exitErr
	}
	if *skipWarmup < 0 {
		fmt.Fprintf(stderr, "error: --skip-warmup-steps must be >= 0 (got %d)\n", *skipWarmup)
		return exitErr
	}
	if *maxTraceBytes <= 0 {
		fmt.Fprintf(stderr, "error: --max-trace-bytes must be > 0 (got %d)\n", *maxTraceBytes)
		return exitErr
	}
	if *workers < 0 {
		fmt.Fprintf(stderr, "error: --workers must be >= 0 (got %d)\n", *workers)
		return exitErr
	}

	var gatePol trend.GatePolicy
	if maxCumReg.set {
		gatePol.MaxCumulativeRegressionPct = trend.Float64Ptr(maxCumReg.val)
	}
	if maxSlope.set {
		gatePol.MaxSlopePctPerRun = trend.Float64Ptr(maxSlope.val)
	}
	if maxBubbleDrft.set {
		gatePol.MaxBubbleDriftPct = trend.Float64Ptr(maxBubbleDrft.val)
	}
	if maxVRAMDrft.set {
		gatePol.MaxVRAMDriftPct = trend.Float64Ptr(maxVRAMDrft.val)
	}
	if err := gatePol.Validate(); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	if err := validateOutputPaths(*outPath, *outHTML, *outMD, *outJSON, *outText); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	tOpts := trend.DefaultOptions()
	tOpts.AnalyzeOptions.KernelWaitThresholdUs = *kernelWaitUs
	tOpts.AnalyzeOptions.ClipToSteps = *clipToSteps
	tOpts.AnalyzeOptions.SkipWarmupSteps = *skipWarmup
	tOpts.AnalyzeOptions.HTACompatIdle = *htaCompatIdle
	tOpts.ParseOptions.MaxDecompressedBytes = *maxTraceBytes
	tOpts.NormalizeKernels = *normalizeKernels && !*noNormalizeKernels
	if *workers > 0 {
		tOpts.MaxWorkers = *workers
	}
	if strings.TrimSpace(*labelsStr) != "" {
		tOpts.Labels = strings.Split(*labelsStr, ",")
	}

	trRep, err := trend.LoadSeries(fs.Args(), tOpts)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	var gateRes *diff.GateSummary
	if gatePol.HasRules() {
		gateRes = trend.EvaluateGate(trRep, gatePol)
	}

	htmlLimit := report.DefaultHTMLMaxTableRows
	if visited["top"] && *topN > 0 {
		htmlLimit = *topN
	}

	writeTrendFmt := func(w io.Writer, f string) error {
		switch f {
		case "text":
			return report.WriteTrendText(w, trRep, *topN)
		case "json":
			return report.WriteTrendJSON(w, trRep)
		case "markdown":
			return report.WriteTrendMarkdown(w, trRep, *topN)
		case "html":
			return report.WriteTrendHTMLWithLimit(w, trRep, htmlLimit)
		default:
			return fmt.Errorf("unsupported format %q", f)
		}
	}

	hasMulti := *outHTML != "" || *outMD != "" || *outJSON != "" || *outText != ""
	if hasMulti {
		if *outHTML != "" {
			if err := writeReportFile(*outHTML, func(w io.Writer) error { return writeTrendFmt(w, "html") }); err != nil {
				fmt.Fprintf(stderr, "error writing trend HTML report: %v\n", err)
				return exitErr
			}
		}
		if *outMD != "" {
			if err := writeReportFile(*outMD, func(w io.Writer) error { return writeTrendFmt(w, "markdown") }); err != nil {
				fmt.Fprintf(stderr, "error writing trend Markdown report: %v\n", err)
				return exitErr
			}
		}
		if *outJSON != "" {
			if err := writeReportFile(*outJSON, func(w io.Writer) error { return writeTrendFmt(w, "json") }); err != nil {
				fmt.Fprintf(stderr, "error writing trend JSON report: %v\n", err)
				return exitErr
			}
		}
		if *outText != "" {
			if err := writeReportFile(*outText, func(w io.Writer) error { return writeTrendFmt(w, "text") }); err != nil {
				fmt.Fprintf(stderr, "error writing trend text report: %v\n", err)
				return exitErr
			}
		}
	}

	if !hasMulti || *outPath != "" || visited["format"] {
		if *outPath != "" {
			if err := writeReportFile(*outPath, func(w io.Writer) error { return writeTrendFmt(w, normFmt) }); err != nil {
				fmt.Fprintf(stderr, "error writing trend report: %v\n", err)
				return exitErr
			}
		} else {
			if err := writeTrendFmt(stdout, normFmt); err != nil {
				fmt.Fprintf(stderr, "error writing trend report: %v\n", err)
				return exitErr
			}
		}
	}

	if gateRes != nil && !gateRes.Passed {
		return exitGateFail
	}
	return exitOK
}

func runExport(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("export", flag.ContinueOnError)
	fs.SetOutput(stderr)

	format := fs.String("format", "folded", "Export format: folded, speedscope")
	metric := fs.String("metric", "gpu", "Stack weight metric: gpu, cpu, sync")
	outPath := fs.String("out", "", "Write exported profile to file instead of stdout")
	clipToSteps := fs.Bool("clip-to-steps", false, "Clip analysis strictly to ProfilerStep#* bounds")
	skipWarmup := fs.Int("skip-warmup-steps", 0, "Number of initial ProfilerStep#* iterations to skip as warmup")
	maxTraceBytes := fs.Int64("max-trace-bytes", parser.DefaultMaxDecompressedBytes, "Max decompressed trace bytes safety cap")

	reordered := reorderFlags(args, map[string]bool{"clip-to-steps": true})
	if err := fs.Parse(reordered); err != nil {
		if err == flag.ErrHelp {
			return exitOK
		}
		return exitErr
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, "error: export requires exactly 1 trace path (or '-' for stdin): kinetodiff export <trace> --format folded|speedscope [flags]")
		return exitErr
	}

	normFmt, ok := report.NormalizeExportFormat(*format)
	if !ok {
		fmt.Fprintf(stderr, "error: unsupported export format %q (valid: folded, speedscope)\n", *format)
		return exitErr
	}
	normMetric, ok := report.NormalizeExportMetric(*metric)
	if !ok {
		fmt.Fprintf(stderr, "error: unsupported export metric %q (valid: gpu, cpu, sync)\n", *metric)
		return exitErr
	}
	if *skipWarmup < 0 {
		fmt.Fprintf(stderr, "error: --skip-warmup-steps must be >= 0 (got %d)\n", *skipWarmup)
		return exitErr
	}
	if *maxTraceBytes <= 0 {
		fmt.Fprintf(stderr, "error: --max-trace-bytes must be > 0 (got %d)\n", *maxTraceBytes)
		return exitErr
	}

	pOpts := parser.DefaultParseOptions()
	pOpts.MaxDecompressedBytes = *maxTraceBytes
	tr, err := parseTraceInput(fs.Arg(0), stdin, pOpts)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	aOpts := analyze.DefaultOptions()
	aOpts.ClipToSteps = *clipToSteps
	aOpts.SkipWarmupSteps = *skipWarmup
	rep := analyze.Analyze(tr, aOpts)

	writeFn := func(w io.Writer) error {
		if normFmt == "speedscope" {
			return report.WriteSpeedscopeJSON(w, rep, normMetric)
		}
		return report.WriteFoldedStacks(w, rep, normMetric)
	}

	if *outPath != "" {
		if err := writeReportFile(*outPath, writeFn); err != nil {
			fmt.Fprintf(stderr, "error writing exported profile: %v\n", err)
			return exitErr
		}
		return exitOK
	}
	if err := writeFn(stdout); err != nil {
		fmt.Fprintf(stderr, "error writing exported profile: %v\n", err)
		return exitErr
	}
	return exitOK
}

// validateOutputPaths checks that no two non-empty output flags resolve to the same canonical file path
// (preventing silent clobbering across --out, --out-html, --out-md, --out-json, --out-text).
func validateOutputPaths(paths ...string) error {
	seen := make(map[string]string, len(paths))
	for _, p := range paths {
		if strings.TrimSpace(p) == "" {
			continue
		}
		key := canonicalOutputPath(p)
		if prev, exists := seen[key]; exists {
			return fmt.Errorf("duplicate output file path %q conflicts with %q", p, prev)
		}
		seen[key] = p
	}
	return nil
}

func canonicalOutputPath(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		abs = filepath.Clean(p)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		abs = resolved
	} else if dirResolved, err := filepath.EvalSymlinks(filepath.Dir(abs)); err == nil {
		abs = filepath.Join(dirResolved, filepath.Base(abs))
	}
	abs = filepath.Clean(abs)
	if runtime.GOOS == "windows" || runtime.GOOS == "darwin" {
		return strings.ToLower(abs)
	}
	return abs
}

func runGenDemo(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("gen-demo", flag.ContinueOnError)
	fs.SetOutput(stderr)

	outDir := fs.String("out-dir", "", "Output directory for generated demo traces (required)")
	scenarioStr := fs.String("scenario", "all", "Scenario: all, baseline, sync-leak, tiny-kernels, dataloader-starve, comm-overlap, cluster-straggler, trend-creep")
	scaleStr := fs.String("scale", "small", "Scale: small (~2MB) or large (~60MB)")
	seed := fs.Int64("seed", 42, "Deterministic PRNG seed")
	gz := fs.Bool("gzip", false, "Write gzip-compressed .json.gz traces")
	ranks := fs.Int("ranks", 4, "Number of distributed ranks for cluster-straggler scenario (2..64)")
	runs := fs.Int("runs", 8, "Number of chronological runs for trend-creep scenario (2..64)")
	steps := fs.Int("steps", 0, "Override ProfilerStep count for baseline/pathology scenarios (0 = scale default)")
	layers := fs.Int("layers", 0, "Override layer count for baseline/pathology scenarios (0 = scale default)")

	reordered := reorderFlags(args, map[string]bool{"gzip": true})
	if err := fs.Parse(reordered); err != nil {
		if err == flag.ErrHelp {
			return exitOK
		}
		return exitErr
	}
	if *outDir == "" {
		fmt.Fprintln(stderr, "error: --out-dir is required for gen-demo")
		return exitErr
	}
	sc, err := synth.ParseScenario(*scenarioStr)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	scale, err := synth.ParseScale(*scaleStr)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	if *steps < 0 {
		fmt.Fprintf(stderr, "error: --steps must be >= 0 (got %d)\n", *steps)
		return exitErr
	}
	if *layers < 0 {
		fmt.Fprintf(stderr, "error: --layers must be >= 0 (got %d)\n", *layers)
		return exitErr
	}
	if (*steps > 0 || *layers > 0) && (sc == synth.ScenarioClusterStraggler || sc == synth.ScenarioTrendCreep) {
		fmt.Fprintf(stderr, "error: --steps and --layers are not supported for scenario %q\n", sc)
		return exitErr
	}

	paths, err := synth.GenerateDir(*outDir, synth.Config{
		Scenario: sc,
		Scale:    scale,
		Seed:     *seed,
		Gzip:     *gz,
		Ranks:    *ranks,
		Runs:     *runs,
		Steps:    *steps,
		Layers:   *layers,
	})
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	for _, p := range paths {
		fi, _ := os.Stat(p)
		var sizeMB float64
		if fi != nil {
			sizeMB = float64(fi.Size()) / (1024 * 1024)
		}
		fmt.Fprintf(stdout, "generated %s (%.2f MiB)\n", p, sizeMB)
	}
	return exitOK
}

func runServe(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)

	addr := fs.String("addr", server.DefaultAddr, "HTTP bind address (loopback default 127.0.0.1:8787; supports :0 ephemeral port)")
	workspace := fs.String("workspace", ".", "Read-only workspace root directory exposed to trace picker")
	maxUploadMB := fs.Int64("max-upload-mb", 256, "Maximum HTTP upload body size in MiB (> 0)")
	maxTraceBytes := fs.Int64("max-trace-bytes", parser.DefaultMaxDecompressedBytes, "Maximum decompressed trace size in bytes")

	if err := fs.Parse(reorderFlags(args, nil)); err != nil {
		if err == flag.ErrHelp {
			return exitOK
		}
		return exitErr
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(stderr, "error: serve does not accept positional arguments (got %q)\n", fs.Arg(0))
		return exitErr
	}
	if strings.TrimSpace(*addr) == "" {
		fmt.Fprintln(stderr, "error: --addr must not be empty")
		return exitErr
	}
	if *maxUploadMB <= 0 || *maxUploadMB > 4096 {
		fmt.Fprintf(stderr, "error: --max-upload-mb must be between 1 and 4096 (got %d)\n", *maxUploadMB)
		return exitErr
	}
	if *maxTraceBytes <= 0 {
		fmt.Fprintf(stderr, "error: --max-trace-bytes must be > 0 (got %d)\n", *maxTraceBytes)
		return exitErr
	}

	srv, err := server.New(server.Config{
		Addr:           *addr,
		WorkspaceDir:   *workspace,
		MaxUploadBytes: (*maxUploadMB) << 20,
		MaxTraceBytes:  *maxTraceBytes,
		LogOut:         stdout,
	})
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := srv.ListenAndServe(ctx); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	return exitOK
}

func writeReportFile(outPath string, fn func(w io.Writer) error) error {
	if dir := filepath.Dir(outPath); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create output directory %q: %w", dir, err)
		}
	}
	f, err := os.Create(outPath)
	if err != nil {
		return fmt.Errorf("create output file %q: %w", outPath, err)
	}
	wErr := fn(f)
	cErr := f.Close()
	if wErr != nil {
		return wErr
	}
	if cErr != nil {
		return fmt.Errorf("close output file %q: %w", outPath, cErr)
	}
	return nil
}

// reorderFlags moves flags before positional arguments so users can write
// `kinetodiff analyze trace.json --format html` in addition to `--format html trace.json`.
func reorderFlags(args []string, boolFlags map[string]bool) []string {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if strings.Contains(name, "=") || name == "h" || name == "help" || boolFlags[name] {
				continue
			}
			if i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
		} else {
			pos = append(pos, a)
		}
	}
	return append(flags, pos...)
}
