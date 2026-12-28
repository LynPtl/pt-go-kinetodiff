package main

import (
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/gate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
	"github.com/LynPtl/pt-go-kinetodiff/internal/report"
	"github.com/LynPtl/pt-go-kinetodiff/internal/synth"
	"github.com/LynPtl/pt-go-kinetodiff/internal/version"
)

const (
	exitOK       = 0
	exitGateFail = 1
	exitErr      = 2
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return exitErr
	}

	switch args[0] {
	case "analyze":
		return runAnalyze(args[1:], stdout, stderr)
	case "diff":
		return runDiff(args[1:], stdout, stderr)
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
  kinetodiff analyze <trace.json[.gz]> [flags]
  kinetodiff diff <baseline.json[.gz]> <candidate.json[.gz]> [flags]
  kinetodiff gen-demo --out-dir <dir> [flags]
  kinetodiff version

Commands:
  analyze   Analyze a single Kineto/Chrome trace (HTA-aligned sweep-line breakdown, bubbles, memory, diagnostics)
  diff      Semantic Before/After comparison with optional CI performance regression gate
  gen-demo  Generate realistic synthetic PyTorch Kineto demo traces (baseline + pathologies)
  version   Print version and build metadata

Exit Codes:
  0  Success (or CI gate passed)
  1  CI performance regression gate failed
  2  Invalid usage or parse/I/O error

Run 'kinetodiff <command> --help' for command-specific flags.
`)
}

func runAnalyze(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("analyze", flag.ContinueOnError)
	fs.SetOutput(stderr)

	format := fs.String("format", "text", "Output format: text, json, markdown, html")
	outPath := fs.String("out", "", "Write report to file instead of stdout")
	kernelWaitUs := fs.Float64("kernel-wait-us", 30.0, "Max inter-kernel gap (us) classified as Kernel Wait")
	topN := fs.Int("top", 20, "Max rows in text/markdown summary tables")

	reordered := reorderFlags(args, map[string]bool{})
	if err := fs.Parse(reordered); err != nil {
		if err == flag.ErrHelp {
			return exitOK
		}
		return exitErr
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, "error: analyze requires exactly 1 trace path: kinetodiff analyze <trace> [flags]")
		return exitErr
	}

	tracePath := fs.Arg(0)
	tr, err := parser.ParseFile(tracePath)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	opts := analyze.DefaultOptions()
	opts.KernelWaitThresholdUs = *kernelWaitUs
	opts.TopN = *topN
	rep := analyze.Analyze(tr, opts)

	dst, cleanup, err := openOutput(*outPath, stdout)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	defer cleanup()

	switch strings.ToLower(*format) {
	case "text", "txt":
		err = report.WriteAnalyzeText(dst, rep, *topN)
	case "json":
		err = report.WriteAnalyzeJSON(dst, rep)
	case "markdown", "md":
		err = report.WriteAnalyzeMarkdown(dst, rep, *topN)
	case "html":
		err = report.WriteAnalyzeHTML(dst, rep)
	default:
		fmt.Fprintf(stderr, "error: unsupported format %q (valid: text, json, markdown, html)\n", *format)
		return exitErr
	}
	if err != nil {
		fmt.Fprintf(stderr, "error writing report: %v\n", err)
		return exitErr
	}
	return exitOK
}

func runDiff(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("diff", flag.ContinueOnError)
	fs.SetOutput(stderr)

	format := fs.String("format", "text", "Output format: text, json, markdown, html")
	outPath := fs.String("out", "", "Write report to file instead of stdout")
	policyPath := fs.String("policy", "", "Path to JSON CI gate policy file")
	kernelWaitUs := fs.Float64("kernel-wait-us", 30.0, "Max inter-kernel gap (us) classified as Kernel Wait")
	topN := fs.Int("top", 25, "Max rows in text/markdown summary tables")

	unset := math.NaN()
	maxWallReg := fs.Float64("max-wall-regression-pct", unset, "Fail if GPU window / wall time regresses more than X%")
	maxBubbleInc := fs.Float64("max-bubble-increase-pct", unset, "Fail if GPU idle/bubble % increases by more than X pp")
	maxSyncInc := fs.Float64("max-sync-increase-ms", unset, "Fail if Sync Stall time increases by more than X ms")
	maxMemInc := fs.Float64("max-memory-increase-pct", unset, "Fail if peak allocated VRAM increases by more than X%")
	maxKernelReg := fs.Float64("max-kernel-regression-pct", unset, "Fail if any significant kernel regresses more than X%")
	kernelMinImpact := fs.Float64("kernel-min-impact-ms", unset, "Min absolute kernel delta (ms) for max-kernel-regression-pct (default 0.5)")
	minOverlap := fs.Float64("min-overlap-pct", unset, "Fail if comm-compute overlap drops below X%")

	reordered := reorderFlags(args, map[string]bool{})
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
	if !math.IsNaN(*maxWallReg) {
		policy.MaxWallRegressionPct = gate.Float64Ptr(*maxWallReg)
	}
	if !math.IsNaN(*maxBubbleInc) {
		policy.MaxBubbleIncreasePct = gate.Float64Ptr(*maxBubbleInc)
	}
	if !math.IsNaN(*maxSyncInc) {
		policy.MaxSyncIncreaseMs = gate.Float64Ptr(*maxSyncInc)
	}
	if !math.IsNaN(*maxMemInc) {
		policy.MaxMemoryIncreasePct = gate.Float64Ptr(*maxMemInc)
	}
	if !math.IsNaN(*maxKernelReg) {
		policy.MaxKernelRegressionPct = gate.Float64Ptr(*maxKernelReg)
	}
	if !math.IsNaN(*kernelMinImpact) {
		policy.KernelMinImpactMs = gate.Float64Ptr(*kernelMinImpact)
	}
	if !math.IsNaN(*minOverlap) {
		policy.MinOverlapPct = gate.Float64Ptr(*minOverlap)
	}

	baseTr, err := parser.ParseFile(fs.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	candTr, err := parser.ParseFile(fs.Arg(1))
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}

	aOpts := analyze.DefaultOptions()
	aOpts.KernelWaitThresholdUs = *kernelWaitUs
	aOpts.TopN = *topN

	baseRep := analyze.Analyze(baseTr, aOpts)
	candRep := analyze.Analyze(candTr, aOpts)
	dr := diff.Compare(baseRep, candRep, diff.DefaultOptions())

	var gateRes *diff.GateSummary
	if policy.HasRules() {
		gateRes = gate.Evaluate(dr, policy)
	}

	dst, cleanup, err := openOutput(*outPath, stdout)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return exitErr
	}
	defer cleanup()

	switch strings.ToLower(*format) {
	case "text", "txt":
		err = report.WriteDiffText(dst, dr, *topN)
	case "json":
		err = report.WriteDiffJSON(dst, dr)
	case "markdown", "md":
		err = report.WriteDiffMarkdown(dst, dr, *topN)
	case "html":
		err = report.WriteDiffHTML(dst, dr)
	default:
		fmt.Fprintf(stderr, "error: unsupported format %q (valid: text, json, markdown, html)\n", *format)
		return exitErr
	}
	if err != nil {
		fmt.Fprintf(stderr, "error writing report: %v\n", err)
		return exitErr
	}

	if gateRes != nil && !gateRes.Passed {
		return exitGateFail
	}
	return exitOK
}

func runGenDemo(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("gen-demo", flag.ContinueOnError)
	fs.SetOutput(stderr)

	outDir := fs.String("out-dir", "", "Output directory for generated demo traces (required)")
	scenarioStr := fs.String("scenario", "all", "Scenario: all, baseline, sync-leak, tiny-kernels, dataloader-starve, comm-overlap")
	scaleStr := fs.String("scale", "small", "Scale: small (~2MB) or large (~60MB)")
	seed := fs.Int64("seed", 42, "Deterministic PRNG seed")
	gz := fs.Bool("gzip", false, "Write gzip-compressed .json.gz traces")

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

	paths, err := synth.GenerateDir(*outDir, synth.Config{
		Scenario: sc,
		Scale:    scale,
		Seed:     *seed,
		Gzip:     *gz,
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

func openOutput(outPath string, fallback io.Writer) (io.Writer, func(), error) {
	if outPath == "" {
		return fallback, func() {}, nil
	}
	if dir := filepath.Dir(outPath); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, func() {}, fmt.Errorf("create output directory %q: %w", dir, err)
		}
	}
	f, err := os.Create(outPath)
	if err != nil {
		return nil, func() {}, fmt.Errorf("create output file %q: %w", outPath, err)
	}
	return f, func() { _ = f.Close() }, nil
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
