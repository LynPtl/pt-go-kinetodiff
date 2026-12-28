package trend

import (
	"bufio"
	"cmp"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
)

type discoveredFile struct {
	path        string
	fromDirScan bool
}

// DiscoverInputs resolves directories, globs, or explicit ordered file paths into a chronological list.
// Explicit arguments keep exact user order; directory and glob expansions use natural numeric-aware sort.
func DiscoverInputs(inputs []string) ([]discoveredFile, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("no input paths provided")
	}
	var out []discoveredFile
	seenDirScan := make(map[string]struct{}, 16)

	addIfNew := func(p string, fromDir bool) {
		key := canonicalPathKey(p)
		if fromDir {
			if _, ok := seenDirScan[key]; ok {
				return
			}
		}
		seenDirScan[key] = struct{}{}
		out = append(out, discoveredFile{path: p, fromDirScan: fromDir})
	}

	for _, raw := range inputs {
		fi, err := os.Stat(raw)
		if err == nil {
			if fi.IsDir() {
				entries, derr := os.ReadDir(raw)
				if derr != nil {
					return nil, fmt.Errorf("read directory %q: %w", raw, derr)
				}
				var dirFiles []string
				for _, e := range entries {
					full := filepath.Join(raw, e.Name())
					efi, serr := os.Stat(full)
					if serr != nil || efi.IsDir() {
						continue
					}
					if isCandidateFile(e.Name()) {
						dirFiles = append(dirFiles, full)
					}
				}
				slices.SortFunc(dirFiles, naturalCompare)
				for _, f := range dirFiles {
					addIfNew(f, true)
				}
				continue
			}
			addIfNew(raw, false)
			continue
		}

		// Glob pattern fallback.
		matches, gerr := filepath.Glob(raw)
		if gerr != nil {
			return nil, fmt.Errorf("invalid glob %q: %w", raw, gerr)
		}
		if len(matches) == 0 {
			return nil, fmt.Errorf("input path %q not found", raw)
		}
		slices.SortFunc(matches, naturalCompare)
		for _, m := range matches {
			mfi, merr := os.Stat(m)
			if merr == nil && !mfi.IsDir() && isCandidateFile(m) {
				addIfNew(m, true)
			}
		}
	}

	if len(out) == 0 {
		return nil, fmt.Errorf("no JSON or .json.gz trace/report files found in %v", inputs)
	}
	return out, nil
}

// naturalCompare performs deterministic natural numeric-aware ordering so run_2.json sorts
// before run_10.json and pr_99 before pr_100, while keeping ISO dates & zero-padded names identical.
func naturalCompare(a, b string) int {
	ia, ib := 0, 0
	na, nb := len(a), len(b)
	for ia < na && ib < nb {
		ca, cb := a[ia], b[ib]
		aDig := ca >= '0' && ca <= '9'
		bDig := cb >= '0' && cb <= '9'
		if aDig && bDig {
			ja := ia
			for ja < na && a[ja] >= '0' && a[ja] <= '9' {
				ja++
			}
			jb := ib
			for jb < nb && b[jb] >= '0' && b[jb] <= '9' {
				jb++
			}
			sa := ia
			for sa < ja-1 && a[sa] == '0' {
				sa++
			}
			sb := ib
			for sb < jb-1 && b[sb] == '0' {
				sb++
			}
			la, lb := ja-sa, jb-sb
			if la != lb {
				return cmp.Compare(la, lb)
			}
			if c := strings.Compare(a[sa:ja], b[sb:jb]); c != 0 {
				return c
			}
			if (ja - ia) != (jb - ib) {
				return cmp.Compare(ja-ia, jb-ib)
			}
			ia, ib = ja, jb
			continue
		}
		if ca != cb {
			return cmp.Compare(ca, cb)
		}
		ia++
		ib++
	}
	return cmp.Compare(na-ia, nb-ib)
}

func isCandidateFile(name string) bool {
	l := strings.ToLower(name)
	return strings.HasSuffix(l, ".json") || strings.HasSuffix(l, ".json.gz")
}

func canonicalPathKey(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		abs = filepath.Clean(p)
	}
	if r, err := filepath.EvalSymlinks(abs); err == nil {
		abs = r
	}
	abs = filepath.Clean(abs)
	if runtime.GOOS == "windows" || runtime.GOOS == "darwin" {
		return strings.ToLower(abs)
	}
	return abs
}

// DeriveRunLabel extracts a clean human-readable run/commit label from a file path.
func DeriveRunLabel(path string) string {
	base := filepath.Base(path)
	for _, suf := range []string{".pt.trace.json.gz", ".pt.trace.json", ".trace.json.gz", ".trace.json", ".report.json.gz", ".report.json", ".json.gz", ".json", ".gz"} {
		if strings.HasSuffix(strings.ToLower(base), suf) {
			base = base[:len(base)-len(suf)]
			break
		}
	}
	base = strings.TrimSpace(base)
	if base == "" {
		return filepath.Base(path)
	}
	return base
}

// LoadSeries concurrently loads >=2 chronological runs (accepting either kinetodiff analyze Report JSON
// or raw PyTorch Kineto .json/.json.gz traces) and runs longitudinal trend + change-point analysis.
func LoadSeries(inputs []string, opts Options) (*TrendReport, error) {
	items, err := DiscoverInputs(inputs)
	if err != nil {
		return nil, err
	}
	if len(items) < 2 {
		return nil, fmt.Errorf("trend requires at least 2 runs (found %d)", len(items))
	}

	workers := opts.MaxWorkers
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if workers > len(items) {
		workers = len(items)
	}
	if workers < 1 {
		workers = 1
	}

	type loadedItem struct {
		path       string
		sourceType string
		rep        *analyze.Report
		err        error
		skipped    bool
		skipMsg    string
	}

	results := make([]loadedItem, len(items))
	jobs := make(chan int, len(items))
	for i := range items {
		jobs <- i
	}
	close(jobs)

	var fatal atomic.Bool
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if fatal.Load() {
					return
				}
				it := items[idx]
				rep, srcType, lerr := loadSingleRun(it.path, opts)
				if lerr != nil {
					if it.fromDirScan && isNonTraceOrReportDirErr(lerr) {
						results[idx] = loadedItem{
							path:    it.path,
							skipped: true,
							skipMsg: fmt.Sprintf("skipped non-trace/non-report JSON file %q during directory scan", filepath.Base(it.path)),
						}
						continue
					}
					results[idx] = loadedItem{path: it.path, err: lerr}
					fatal.Store(true)
					return
				}
				if it.fromDirScan && srcType == "kineto_trace" &&
					rep.TraceStats.CompleteEvents == 0 && rep.TraceStats.MemoryEvents == 0 && len(rep.Kernels) == 0 {
					results[idx] = loadedItem{
						path:    it.path,
						skipped: true,
						skipMsg: fmt.Sprintf("skipped empty/non-trace JSON file %q during directory scan", filepath.Base(it.path)),
					}
					continue
				}
				results[idx] = loadedItem{path: it.path, sourceType: srcType, rep: rep}
			}
		}()
	}
	wg.Wait()

	var warnings []string
	runs := make([]RunInput, 0, len(results))
	for _, r := range results {
		if r.err != nil {
			return nil, r.err
		}
		if r.skipped {
			warnings = append(warnings, r.skipMsg)
			continue
		}
		if r.rep != nil {
			runs = append(runs, RunInput{
				Label:      DeriveRunLabel(r.path),
				SourceType: r.sourceType,
				FilePath:   r.path,
				Report:     r.rep,
			})
		}
	}

	if len(runs) < 2 {
		return nil, fmt.Errorf("trend requires at least 2 valid runs (found %d valid runs)", len(runs))
	}

	if len(opts.Labels) > 0 {
		if len(opts.Labels) != len(runs) {
			return nil, fmt.Errorf("--labels count (%d) must match number of loaded runs (%d)", len(opts.Labels), len(runs))
		}
		for i, lbl := range opts.Labels {
			trimmed := strings.TrimSpace(lbl)
			if trimmed != "" {
				runs[i].Label = trimmed
			}
		}
	}

	seriesName := opts.SeriesName
	if seriesName == "" {
		if len(inputs) == 1 {
			seriesName = inputs[0]
		} else {
			seriesName = fmt.Sprintf("%s .. %s", runs[0].Label, runs[len(runs)-1].Label)
		}
	}

	tr := AnalyzeReports(seriesName, runs, opts)
	tr.Warnings = append(warnings, tr.Warnings...)
	return tr, nil
}

// loadSingleRun auto-detects whether path is a pre-computed kinetodiff analyze Report JSON
// or a raw Kineto trace (.json / .json.gz), dropping raw *trace.Trace immediately after analysis.
func loadSingleRun(path string, opts Options) (*analyze.Report, string, error) {
	isReport, rep, err := tryLoadAnalyzeReportJSON(path, opts.ParseOptions.MaxDecompressedBytes)
	if err != nil {
		return nil, "", fmt.Errorf("read %q: %w", path, err)
	}
	if isReport {
		return rep, "report_json", nil
	}

	tr, perr := parser.ParseFileWithOptions(path, opts.ParseOptions)
	if perr != nil {
		return nil, "", perr
	}
	analyzed := analyze.Analyze(tr, opts.AnalyzeOptions)
	return analyzed, "kineto_trace", nil
}

// tryLoadAnalyzeReportJSON inspects top-level JSON keys via a streaming decoder (supporting gzip
// and arbitrary key ordering / >8 KiB metadata prefixes) and returns (true, rep, nil) if the file
// is a kinetodiff analyze Report JSON document. Caps report JSON buffering to 64 MiB.
func tryLoadAnalyzeReportJSON(path string, maxBytes int64) (bool, *analyze.Report, error) {
	const maxReportJSONBytes = int64(64 << 20)
	if maxBytes <= 0 {
		maxBytes = parser.DefaultMaxDecompressedBytes
	}
	reportLimit := maxBytes
	if reportLimit > maxReportJSONBytes {
		reportLimit = maxReportJSONBytes
	}

	openStream := func(limit int64) (io.Reader, func(), error) {
		f, err := os.Open(path)
		if err != nil {
			return nil, nil, err
		}
		br := bufio.NewReaderSize(f, 32*1024)
		magic, err := br.Peek(2)
		if err != nil && err != io.EOF {
			f.Close()
			return nil, nil, err
		}
		if len(magic) == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
			gzr, gerr := gzip.NewReader(br)
			if gerr != nil {
				f.Close()
				return nil, nil, nil // let parser handle malformed gzip
			}
			return io.LimitReader(bufio.NewReaderSize(gzr, 32*1024), limit+1), func() {
				gzr.Close()
				f.Close()
			}, nil
		}
		return io.LimitReader(br, limit+1), func() { f.Close() }, nil
	}

	r, cleanup, err := openStream(reportLimit)
	if err != nil || r == nil {
		return false, nil, err
	}
	isAnalyzeReport := inspectTopLevelAnalyzeReport(r)
	cleanup()
	if !isAnalyzeReport {
		return false, nil, nil
	}

	r2, cleanup2, err := openStream(reportLimit)
	if err != nil || r2 == nil {
		return false, nil, err
	}
	defer cleanup2()

	data, err := io.ReadAll(r2)
	if err != nil {
		return false, nil, err
	}
	if int64(len(data)) > reportLimit {
		return false, nil, fmt.Errorf("report JSON exceeds max bytes limit (%d)", reportLimit)
	}

	var rep analyze.Report
	if err := json.Unmarshal(data, &rep); err != nil {
		return false, nil, nil
	}
	if rep.SchemaVersion == "" {
		return false, nil, nil
	}
	if rep.TraceName == "" {
		rep.TraceName = filepath.Base(path)
	}
	return true, &rep, nil
}

// inspectTopLevelAnalyzeReport streams top-level JSON object keys without materializing nested subtrees.
func inspectTopLevelAnalyzeReport(r io.Reader) bool {
	dec := json.NewDecoder(r)
	tok, err := dec.Token()
	if err != nil {
		return false
	}
	delim, ok := tok.(json.Delim)
	if !ok || delim != '{' {
		return false
	}
	var hasSchemaVersion, hasTemporal bool
	for dec.More() {
		ktok, err := dec.Token()
		if err != nil {
			return false
		}
		key, ok := ktok.(string)
		if !ok {
			return false
		}
		switch key {
		case "traceEvents", "baseline_name", "cluster_name", "series_name":
			return false
		case "schema_version":
			hasSchemaVersion = true
		case "temporal":
			hasTemporal = true
		}
		if err := skipJSONValue(dec); err != nil {
			return false
		}
	}
	return hasSchemaVersion && hasTemporal
}

func skipJSONValue(dec *json.Decoder) error {
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	d, ok := tok.(json.Delim)
	if !ok {
		return nil
	}
	if d != '{' && d != '[' {
		return fmt.Errorf("unexpected delimiter %v", d)
	}
	depth := 1
	for depth > 0 {
		t, err := dec.Token()
		if err != nil {
			return err
		}
		if dd, ok := t.(json.Delim); ok {
			switch dd {
			case '{', '[':
				depth++
			case '}', ']':
				depth--
			}
		}
	}
	return nil
}

func isNonTraceOrReportDirErr(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, `missing required "traceEvents"`) ||
		strings.Contains(msg, `expected event object '{'`) ||
		strings.Contains(msg, `trace must start with '{' or '['`)
}

// AnalyzeReports computes longitudinal trend metrics, OLS regression slopes & R^2,
// two-segment change-point detection, per-kernel drift/culprits, and automated findings.
func AnalyzeReports(seriesName string, inputs []RunInput, opts Options) *TrendReport {
	tr := &TrendReport{
		SchemaVersion:     SchemaVersion,
		SeriesName:        seriesName,
		RunCount:          len(inputs),
		NormalizedKernels: opts.NormalizeKernels,
		Metrics:           make(map[string]MetricTrend, 10),
	}
	if len(inputs) == 0 {
		return tr
	}

	// Determine a consistent primary latency metric across ALL runs:
	// Prefer MeanStepUs when every run has ProfilerStep#* data; else GPUWindowUs ONLY when every run has GPU; else WallTimeUs.
	allHaveSteps := true
	anyHasSteps := false
	allHaveGPU := true
	anyHasGPU := false
	memCount := 0
	commCount := 0
	roofCount := 0
	minStepCount, maxStepCount := math.MaxInt, 0
	for _, inp := range inputs {
		r := inp.Report
		if r == nil {
			allHaveSteps = false
			allHaveGPU = false
			continue
		}
		if r.Steps.HasSteps && r.Steps.MeanStepUs > 0 {
			anyHasSteps = true
			if r.Steps.StepCount < minStepCount {
				minStepCount = r.Steps.StepCount
			}
			if r.Steps.StepCount > maxStepCount {
				maxStepCount = r.Steps.StepCount
			}
		} else {
			allHaveSteps = false
		}
		if r.GPUWindowUs > 0 {
			anyHasGPU = true
		} else {
			allHaveGPU = false
		}
		if r.Memory.HasMemoryEvents && r.Memory.PeakAllocatedBytes > 0 {
			memCount++
		}
		if r.Temporal.HasComm {
			commCount++
		}
		if r.Roofline.HasRoofline {
			roofCount++
		}
	}
	anyHasMemory := memCount > 0
	anyHasComm := commCount > 0
	anyHasRoofline := roofCount > 0

	if allHaveSteps {
		tr.PrimaryMetricID = "mean_step"
		tr.PrimaryMetricName = "Mean Step Latency"
		tr.PrimaryMetricUnit = "ms"
		if minStepCount != maxStepCount {
			tr.Warnings = append(tr.Warnings, fmt.Sprintf("Step counts vary across runs (%d to %d steps); per-kernel trends normalized to per-step duration", minStepCount, maxStepCount))
		}
	} else if allHaveGPU && anyHasGPU {
		tr.PrimaryMetricID = "gpu_window"
		tr.PrimaryMetricName = "GPU Execution Window"
		tr.PrimaryMetricUnit = "ms"
		if anyHasSteps {
			tr.Warnings = append(tr.Warnings, "ProfilerStep#* markers present on only a subset of runs; falling back to gpu_window as primary latency metric")
		}
	} else {
		tr.PrimaryMetricID = "wall_time"
		tr.PrimaryMetricName = "Trace Wall Time"
		tr.PrimaryMetricUnit = "ms"
		if anyHasGPU && !allHaveGPU {
			tr.Warnings = append(tr.Warnings, "Mixed CPU-only and GPU runs detected; falling back to wall_time as primary latency metric")
		}
	}
	if memCount > 0 && memCount < len(inputs) {
		tr.Warnings = append(tr.Warnings, fmt.Sprintf("Peak VRAM memory events present on only %d/%d runs; uninstrumented runs report 0 MiB", memCount, len(inputs)))
	}
	if commCount > 0 && commCount < len(inputs) {
		tr.Warnings = append(tr.Warnings, fmt.Sprintf("Collective communication events present on only %d/%d runs", commCount, len(inputs)))
	}
	if roofCount > 0 && roofCount < len(inputs) {
		tr.Warnings = append(tr.Warnings, fmt.Sprintf("Hardware Roofline metrics present on only %d/%d runs", roofCount, len(inputs)))
	}

	seenLabels := make(map[string]int, len(inputs))
	dupLabels := make([]string, 0)
	for i, inp := range inputs {
		lbl := strings.TrimSpace(inp.Label)
		if lbl == "" {
			lbl = fmt.Sprintf("run_%02d", i+1)
		}
		seenLabels[lbl]++
		if seenLabels[lbl] == 2 {
			dupLabels = append(dupLabels, lbl)
		}
	}
	if len(dupLabels) > 0 {
		tr.Warnings = append(tr.Warnings, fmt.Sprintf("Duplicate run labels detected (%s); provide distinct --labels for unambiguous commit attribution", strings.Join(dupLabels, ", ")))
	}

	runs := make([]RunPoint, 0, len(inputs))
	for i, inp := range inputs {
		r := inp.Report
		if r == nil {
			r = &analyze.Report{}
		}
		lbl := inp.Label
		if lbl == "" {
			lbl = fmt.Sprintf("run_%02d", i+1)
		}
		src := inp.SourceType
		if src == "" {
			src = "kineto_trace"
		}
		primUs := r.WallTimeUs
		if tr.PrimaryMetricID == "mean_step" {
			primUs = r.Steps.MeanStepUs
		} else if tr.PrimaryMetricID == "gpu_window" {
			primUs = r.GPUWindowUs
		}

		runs = append(runs, RunPoint{
			Index:            i,
			Label:            lbl,
			SourceType:       src,
			TraceName:        r.TraceName,
			FilePath:         inp.FilePath,
			WallTimeUs:       sanitizeFloat(r.WallTimeUs),
			GPUWindowUs:      sanitizeFloat(r.GPUWindowUs),
			PrimaryLatencyUs: sanitizeFloat(primUs),
			ActiveGPUPct:     sanitizeFloat(r.Temporal.ActiveGPUPct),
			ComputePct:       sanitizeFloat(r.Temporal.ComputePct),
			IdlePct:          sanitizeFloat(r.Temporal.IdlePct),
			HostWaitPct:      sanitizeFloat(r.Idle.HostWaitPct),
			SyncStallUs:      sanitizeFloat(r.Idle.SyncStallUs),
			SyncStallPct:     sanitizeFloat(r.Idle.SyncStallPct),
			CommOverlapPct:   sanitizeFloat(r.Temporal.CommComputeOverlapPct),
			HasComm:          r.Temporal.HasComm,
			PeakVRAMBytes:    r.Memory.PeakAllocatedBytes,
			HasMemory:        r.Memory.HasMemoryEvents && r.Memory.PeakAllocatedBytes > 0,
			RooflineMFUPct:   sanitizeFloat(r.Roofline.WeightedMFUPct),
			HasRoofline:      r.Roofline.HasRoofline,
			MeanStepUs:       sanitizeFloat(r.Steps.MeanStepUs),
			HasSteps:         r.Steps.HasSteps,
			KernelCount:      r.SmallKernels.TotalKernels,
		})
	}
	tr.Runs = runs

	// Extract series slices for each tracked metric (ms for durations, MiB for VRAM, % for ratios).
	n := len(runs)
	primMs := make([]float64, n)
	wallMs := make([]float64, n)
	gpuMs := make([]float64, n)
	stepMs := make([]float64, n)
	activePct := make([]float64, n)
	computePct := make([]float64, n)
	idlePct := make([]float64, n)
	hostWaitPct := make([]float64, n)
	syncMs := make([]float64, n)
	commOvlpPct := make([]float64, n)
	vramMiB := make([]float64, n)
	mfuPct := make([]float64, n)

	for i, rp := range runs {
		primMs[i] = sanitizeFloat(rp.PrimaryLatencyUs / 1000.0)
		wallMs[i] = sanitizeFloat(rp.WallTimeUs / 1000.0)
		gpuMs[i] = sanitizeFloat(rp.GPUWindowUs / 1000.0)
		stepMs[i] = sanitizeFloat(rp.MeanStepUs / 1000.0)
		activePct[i] = rp.ActiveGPUPct
		computePct[i] = rp.ComputePct
		idlePct[i] = rp.IdlePct
		hostWaitPct[i] = rp.HostWaitPct
		syncMs[i] = sanitizeFloat(rp.SyncStallUs / 1000.0)
		commOvlpPct[i] = rp.CommOverlapPct
		vramMiB[i] = sanitizeFloat(float64(rp.PeakVRAMBytes) / (1024.0 * 1024.0))
		mfuPct[i] = rp.RooflineMFUPct
	}

	addMetric := func(id, name, unit string, higherIsBetter bool, vals []float64, minAbsShift float64) MetricTrend {
		mt := computeMetricTrend(id, name, unit, higherIsBetter, vals, runs, minAbsShift)
		tr.Metrics[id] = mt
		tr.MetricList = append(tr.MetricList, mt)
		return mt
	}

	primaryMT := addMetric("primary_latency", tr.PrimaryMetricName, "ms", false, primMs, 0.5)
	addMetric("gpu_window", "GPU Execution Window", "ms", false, gpuMs, 0.5)
	addMetric("wall_time", "Trace Wall Time", "ms", false, wallMs, 0.5)
	if allHaveSteps {
		addMetric("mean_step", "Mean Step Latency", "ms", false, stepMs, 0.5)
	}
	addMetric("active_gpu_pct", "GPU Active", "%", true, activePct, 2.0)
	addMetric("compute_pct", "Compute Share", "%", true, computePct, 2.0)
	idleMT := addMetric("idle_pct", "GPU Idle / Bubble", "%", false, idlePct, 1.5)
	addMetric("host_wait_pct", "Host Wait", "%", false, hostWaitPct, 1.5)
	syncMT := addMetric("sync_stall_ms", "Sync Stall", "ms", false, syncMs, 0.5)
	if anyHasComm {
		addMetric("comm_overlap_pct", "Comm-Compute Overlap", "%", true, commOvlpPct, 3.0)
	}
	if anyHasMemory {
		addMetric("peak_vram_mib", "Peak Allocated VRAM", "MiB", false, vramMiB, 16.0)
	}
	if anyHasRoofline {
		addMetric("roofline_mfu_pct", "Roofline MFU", "%", true, mfuPct, 2.0)
	}

	// Build per-kernel longitudinal tracker (normalize per-step when primary metric is mean_step).
	tr.Kernels = buildKernelTrends(inputs, opts.NormalizeKernels, tr.PrimaryMetricID == "mean_step")

	// Select primary change-point: prefer regressive change-points (primary > 0, then sync > 0.5, then idle > 1.5),
	// falling back to an improving primary change-point only if no regressive change-point exists.
	if primaryMT.ChangePoint != nil && primaryMT.ChangePoint.Detected && primaryMT.ChangePoint.Delta > 0 {
		cp := *primaryMT.ChangePoint
		cp.TopCulprits = findChangePointCulprits(tr.Kernels, cp.RunIndex, cp.Delta*1000.0)
		tr.PrimaryChangePoint = &cp
		primaryMT.ChangePoint = &cp
		tr.Metrics["primary_latency"] = primaryMT
		tr.MetricList[0] = primaryMT
	} else if syncMT.ChangePoint != nil && syncMT.ChangePoint.Detected && syncMT.ChangePoint.Delta > 0.5 {
		cp := *syncMT.ChangePoint
		cp.TopCulprits = findChangePointCulprits(tr.Kernels, cp.RunIndex, cp.Delta*1000.0)
		tr.PrimaryChangePoint = &cp
	} else if idleMT.ChangePoint != nil && idleMT.ChangePoint.Detected && idleMT.ChangePoint.Delta > 1.5 {
		cp := *idleMT.ChangePoint
		cp.TopCulprits = findChangePointCulprits(tr.Kernels, cp.RunIndex, 0)
		tr.PrimaryChangePoint = &cp
	} else if primaryMT.ChangePoint != nil && primaryMT.ChangePoint.Detected {
		cp := *primaryMT.ChangePoint
		tr.PrimaryChangePoint = &cp
		primaryMT.ChangePoint = &cp
		tr.Metrics["primary_latency"] = primaryMT
		tr.MetricList[0] = primaryMT
	}

	// Automated longitudinal root-cause findings.
	tr.Findings = diagnoseTrend(tr)

	return tr
}

func computeMetricTrend(id, name, unit string, higherIsBetter bool, vals []float64, runs []RunPoint, minAbsShift float64) MetricTrend {
	n := len(vals)
	mt := MetricTrend{
		ID:             id,
		Name:           name,
		Unit:           unit,
		HigherIsBetter: higherIsBetter,
		Values:         vals,
		Direction:      "stable",
	}
	if n == 0 {
		return mt
	}

	minV, maxV, sum := vals[0], vals[0], 0.0
	for _, v := range vals {
		if v < minV {
			minV = v
		}
		if v > maxV {
			maxV = v
		}
		sum += v
	}
	mean := sum / float64(n)
	first, latest := vals[0], vals[n-1]
	cumDelta := latest - first

	var cumPct float64
	var cumPctNA bool
	if math.Abs(first) > 1e-9 {
		cumPct = (cumDelta / math.Abs(first)) * 100.0
	} else if math.Abs(cumDelta) > 1e-9 {
		cumPctNA = true
	}

	slope, intercept, r2, sseLin := olsLinear(vals)
	slopePct := 0.0
	if math.Abs(first) > 1e-9 {
		slopePct = (slope / math.Abs(first)) * 100.0
	} else if math.Abs(mean) > 1e-9 {
		slopePct = (slope / math.Abs(mean)) * 100.0
	}

	dir := "stable"
	// Significant drift direction considering both relative and absolute floors.
	isSignificant := math.Abs(cumDelta) >= minAbsShift && (cumPctNA || math.Abs(cumPct) >= 3.0 || (unit == "%" && math.Abs(cumDelta) >= 1.5))
	if isSignificant {
		if higherIsBetter {
			if cumDelta < 0 {
				dir = "regressing"
			} else {
				dir = "improving"
			}
		} else {
			if cumDelta > 0 {
				dir = "regressing"
			} else {
				dir = "improving"
			}
		}
	}

	mt.First = sanitizeFloat(first)
	mt.Latest = sanitizeFloat(latest)
	mt.Min = sanitizeFloat(minV)
	mt.Max = sanitizeFloat(maxV)
	mt.Mean = sanitizeFloat(mean)
	mt.CumulativeDelta = sanitizeFloat(cumDelta)
	mt.CumulativePct = sanitizeFloat(cumPct)
	mt.CumulativePctNA = cumPctNA
	mt.SlopePerRun = sanitizeFloat(slope)
	mt.Intercept = sanitizeFloat(intercept)
	mt.SlopePctPerRun = sanitizeFloat(slopePct)
	mt.R2 = sanitizeFloat(r2)
	mt.Direction = dir

	if cp := detectChangePoint(id, vals, runs, minAbsShift, sseLin, r2); cp != nil {
		mt.ChangePoint = cp
	}
	return mt
}

// olsLinear computes ordinary least squares regression on x = 0..N-1.
// Returns (slope, intercept, r2, sseLinear).
func olsLinear(vals []float64) (float64, float64, float64, float64) {
	n := len(vals)
	if n < 2 {
		return 0, 0, 0, 0
	}
	nf := float64(n)
	xMean := (nf - 1.0) / 2.0
	var ySum float64
	for _, y := range vals {
		ySum += y
	}
	yMean := ySum / nf

	var sxx, sxy, syy float64
	for i, y := range vals {
		dx := float64(i) - xMean
		dy := y - yMean
		sxx += dx * dx
		sxy += dx * dy
		syy += dy * dy
	}
	if sxx <= 1e-12 || syy <= 1e-12 {
		return 0, yMean, 0, 0
	}
	slope := sxy / sxx
	intercept := yMean - slope*xMean

	// With n < 3 there are 0 residual degrees of freedom (df = n - 2 = 0), so R^2 is undefined (return 0).
	if n < 3 {
		return sanitizeFloat(slope), sanitizeFloat(intercept), 0, 0
	}

	var sse float64
	for i, y := range vals {
		pred := intercept + slope*float64(i)
		diff := y - pred
		sse += diff * diff
	}
	r2 := 1.0 - sse/syy
	if r2 < 0 {
		r2 = 0
	}
	if r2 > 1 {
		r2 = 1
	}
	return sanitizeFloat(slope), sanitizeFloat(intercept), sanitizeFloat(r2), sanitizeFloat(sse)
}

// detectChangePoint scans split points k in [1, N-1] for the single two-segment mean-shift split
// maximizing variance reduction, while rejecting smooth linear ramps where OLS already fits better.
func detectChangePoint(metricID string, vals []float64, runs []RunPoint, minAbsShift, sseLin, r2 float64) *ChangePoint {
	n := len(vals)
	if n < 4 {
		return nil
	}

	var totalSum float64
	for _, v := range vals {
		totalSum += v
	}
	totalMean := totalSum / float64(n)
	var sseTotal float64
	for _, v := range vals {
		d := v - totalMean
		sseTotal += d * d
	}
	if math.IsNaN(sseTotal) || math.IsInf(sseTotal, 0) || sseTotal <= 1e-12 {
		return nil
	}

	bestK := -1
	bestSSE := math.Inf(1)
	var bestLeftMean, bestRightMean float64

	// Scan all candidate split points k (left = [0..k-1], right = [k..n-1]).
	for k := 1; k < n; k++ {
		var lSum, rSum float64
		for i := 0; i < k; i++ {
			lSum += vals[i]
		}
		for i := k; i < n; i++ {
			rSum += vals[i]
		}
		lMean := lSum / float64(k)
		rMean := rSum / float64(n-k)

		var lSSE, rSSE float64
		for i := 0; i < k; i++ {
			d := vals[i] - lMean
			lSSE += d * d
		}
		for i := k; i < n; i++ {
			d := vals[i] - rMean
			rSSE += d * d
		}
		splitSSE := lSSE + rSSE
		if !math.IsNaN(splitSSE) && !math.IsInf(splitSSE, 0) && splitSSE < bestSSE-1e-9 {
			bestSSE = splitSSE
			bestK = k
			bestLeftMean = lMean
			bestRightMean = rMean
		}
	}

	if bestK < 1 || math.IsNaN(bestSSE) || math.IsInf(bestSSE, 0) {
		return nil
	}

	vrPct := (sseTotal - bestSSE) / sseTotal * 100.0
	delta := bestRightMean - bestLeftMean
	absDelta := math.Abs(delta)
	if math.IsNaN(absDelta) || math.IsInf(absDelta, 0) || absDelta < minAbsShift {
		return nil
	}

	var deltaPct float64
	var deltaPctNA bool
	if math.Abs(bestLeftMean) > 1e-9 {
		deltaPct = (delta / math.Abs(bestLeftMean)) * 100.0
	} else {
		deltaPctNA = true
	}

	// Require strong finite variance reduction (>= 65%) and meaningful relative shift (>= 5% or zero-base jump).
	if math.IsNaN(vrPct) || math.IsInf(vrPct, 0) || !(vrPct >= 65.0) || (!deltaPctNA && !(math.Abs(deltaPct) >= 5.0)) {
		return nil
	}

	// Distinguish a genuine step change-point from a smooth pure linear ramp:
	// On a pure linear ramp [100, 102, 104, ...], sseLin == 0 while bestSSE > 0.
	// Require the two-segment step model to fit strictly better than OLS linear trend!
	if r2 >= 0.92 && bestSSE >= sseLin*0.90 {
		return nil
	}

	// Compute pooled within-segment standard deviation for standardized effect size.
	effectSize := 0.0
	if n > 2 {
		pooledVar := bestSSE / float64(n-2)
		if pooledVar > 1e-12 {
			effectSize = absDelta / math.Sqrt(pooledVar)
		} else {
			effectSize = 10.0 // exact step function with zero intra-segment noise
		}
	}
	if math.IsNaN(effectSize) || math.IsInf(effectSize, 0) || !(effectSize >= 1.5) {
		return nil
	}

	lbl := fmt.Sprintf("run_%02d", bestK+1)
	if bestK < len(runs) {
		lbl = runs[bestK].Label
	}

	return &ChangePoint{
		Detected:             true,
		RunIndex:             bestK,
		RunLabel:             lbl,
		MetricID:             metricID,
		BeforeMean:           sanitizeFloat(bestLeftMean),
		AfterMean:            sanitizeFloat(bestRightMean),
		Delta:                sanitizeFloat(delta),
		DeltaPct:             sanitizeFloat(deltaPct),
		DeltaPctNA:           deltaPctNA,
		VarianceReductionPct: sanitizeFloat(vrPct),
		EffectSize:           sanitizeFloat(effectSize),
	}
}

func buildKernelTrends(inputs []RunInput, normalize, perStep bool) []KernelTrend {
	n := len(inputs)
	type kAcc struct {
		name  string
		class string
		vals  []float64
	}
	m := make(map[string]*kAcc, 64)

	for runIdx, inp := range inputs {
		if inp.Report == nil {
			continue
		}
		stepDiv := 1.0
		if perStep && inp.Report.Steps.HasSteps && inp.Report.Steps.StepCount > 0 {
			stepDiv = float64(inp.Report.Steps.StepCount)
		}
		for _, k := range inp.Report.Kernels {
			name := k.Name
			if normalize {
				name = diff.NormalizeKernelName(name)
			}
			a, ok := m[name]
			if !ok {
				a = &kAcc{
					name:  name,
					class: k.Class,
					vals:  make([]float64, n),
				}
				m[name] = a
			}
			a.vals[runIdx] += k.TotalUs / stepDiv
		}
	}

	out := make([]KernelTrend, 0, len(m))
	for _, a := range m {
		present := 0
		for _, v := range a.vals {
			if v > 0 {
				present++
			}
		}
		firstUs := a.vals[0]
		latestUs := a.vals[n-1]
		deltaUs := latestUs - firstUs
		var deltaPct float64
		var deltaPctNA bool
		if firstUs > 1e-9 {
			deltaPct = (deltaUs / firstUs) * 100.0
		} else if latestUs > 1e-9 {
			deltaPctNA = true
		}

		slopeUs, _, r2, _ := olsLinear(a.vals)
		slopePct := 0.0
		if firstUs > 1e-9 {
			slopePct = (slopeUs / firstUs) * 100.0
		}

		status := "stable"
		switch {
		case firstUs == 0 && latestUs > 100.0:
			status = "added"
		case firstUs > 100.0 && latestUs == 0:
			status = "removed"
		case deltaUs >= 200.0 && (deltaPctNA || deltaPct >= 5.0):
			if n >= 3 && r2 >= 0.65 {
				status = "creeping"
			} else {
				status = "jumped"
			}
		case deltaUs <= -200.0 && deltaPct <= -5.0:
			status = "improving"
		}

		out = append(out, KernelTrend{
			Name:           a.name,
			Class:          a.class,
			ValuesUs:       a.vals,
			FirstUs:        sanitizeFloat(firstUs),
			LatestUs:       sanitizeFloat(latestUs),
			DeltaUs:        sanitizeFloat(deltaUs),
			DeltaPct:       sanitizeFloat(deltaPct),
			DeltaPctNA:     deltaPctNA,
			SlopeUsPerRun:  sanitizeFloat(slopeUs),
			SlopePctPerRun: sanitizeFloat(slopePct),
			R2:             sanitizeFloat(r2),
			RunsPresent:    present,
			Status:         status,
		})
	}

	slices.SortFunc(out, func(a, b KernelTrend) int {
		if c := cmp.Compare(math.Abs(b.DeltaUs), math.Abs(a.DeltaUs)); c != 0 {
			return c
		}
		if c := cmp.Compare(math.Abs(b.SlopeUsPerRun), math.Abs(a.SlopeUsPerRun)); c != 0 {
			return c
		}
		return cmp.Compare(a.Name, b.Name)
	})
	return out
}

func findChangePointCulprits(kernels []KernelTrend, splitIdx int, totalJumpUs float64) []CulpritKernel {
	if splitIdx < 1 || len(kernels) == 0 {
		return nil
	}
	var culprits []CulpritKernel
	for _, k := range kernels {
		if splitIdx >= len(k.ValuesUs) {
			continue
		}
		var bSum, aSum float64
		for i := 0; i < splitIdx; i++ {
			bSum += k.ValuesUs[i]
		}
		for i := splitIdx; i < len(k.ValuesUs); i++ {
			aSum += k.ValuesUs[i]
		}
		bMean := bSum / float64(splitIdx)
		aMean := aSum / float64(len(k.ValuesUs)-splitIdx)
		delta := aMean - bMean
		if delta <= 50.0 {
			continue
		}
		var dPct float64
		var dPctNA bool
		if bMean > 1e-9 {
			dPct = (delta / bMean) * 100.0
		} else {
			dPctNA = true
		}
		share := 0.0
		if totalJumpUs > 1e-6 {
			share = math.Min(100.0, (delta/totalJumpUs)*100.0)
		}
		culprits = append(culprits, CulpritKernel{
			Name:           k.Name,
			BeforeMeanUs:   sanitizeFloat(bMean),
			AfterMeanUs:    sanitizeFloat(aMean),
			DeltaUs:        sanitizeFloat(delta),
			DeltaPct:       sanitizeFloat(dPct),
			DeltaPctNA:     dPctNA,
			ShareOfJumpPct: sanitizeFloat(share),
		})
	}
	slices.SortFunc(culprits, func(a, b CulpritKernel) int {
		if c := cmp.Compare(b.DeltaUs, a.DeltaUs); c != 0 {
			return c
		}
		return cmp.Compare(a.Name, b.Name)
	})
	if len(culprits) > 5 {
		culprits = culprits[:5]
	}
	return culprits
}

func diagnoseTrend(tr *TrendReport) []analyze.Finding {
	var findings []analyze.Finding
	prim := tr.Metrics["primary_latency"]
	idle := tr.Metrics["idle_pct"]
	syncMT := tr.Metrics["sync_stall_ms"]
	vram, hasVRAM := tr.Metrics["peak_vram_mib"]

	// 1. Step Change-Point Detection
	if cp := tr.PrimaryChangePoint; cp != nil && cp.Detected && cp.Delta > 0 {
		sev := analyze.SeverityWarn
		if cp.DeltaPctNA || cp.DeltaPct >= 15.0 || cp.VarianceReductionPct >= 85.0 {
			sev = analyze.SeverityCritical
		}
		cpMetricName := cp.MetricID
		cpUnitSuffix := ""
		if mt, ok := tr.Metrics[cp.MetricID]; ok {
			if mt.Name != "" {
				cpMetricName = mt.Name
			}
			if mt.Unit != "" {
				if mt.Unit == "%" {
					cpUnitSuffix = "%"
				} else {
					cpUnitSuffix = " " + mt.Unit
				}
			}
		}
		deltaStr := fmt.Sprintf("+%.2f%s", cp.Delta, cpUnitSuffix)
		if !cp.DeltaPctNA {
			deltaStr = fmt.Sprintf("+%.1f%% (+%.2f%s)", cp.DeltaPct, cp.Delta, cpUnitSuffix)
		}
		ev := []string{
			fmt.Sprintf("Regime shift at run #%d (%s): mean jumped from %.2f%s -> %.2f%s (variance reduction %.1f%%, effect size %.1fx)",
				cp.RunIndex+1, cp.RunLabel, cp.BeforeMean, cpUnitSuffix, cp.AfterMean, cpUnitSuffix, cp.VarianceReductionPct, cp.EffectSize),
		}
		for i := 0; i < len(cp.TopCulprits) && i < 3; i++ {
			c := cp.TopCulprits[i]
			ev = append(ev, fmt.Sprintf("Culprit kernel %s: %.2f ms -> %.2f ms (+%.2f ms)",
				shortName(c.Name, 50), c.BeforeMeanUs/1000.0, c.AfterMeanUs/1000.0, c.DeltaUs/1000.0))
		}
		findings = append(findings, analyze.Finding{
			ID:             "step_changepoint",
			Severity:       sev,
			Category:       "Change-Point Regression",
			Title:          fmt.Sprintf("Sharp Performance Step-Change Detected at %s", cp.RunLabel),
			Metric:         fmt.Sprintf("%s @ %s (VR %.0f%%)", deltaStr, cp.RunLabel, cp.VarianceReductionPct),
			Summary:        fmt.Sprintf("A statistically significant step-function regression in %s occurred starting at run #%d (%s).", cpMetricName, cp.RunIndex+1, cp.RunLabel),
			Evidence:       ev,
			Recommendation: fmt.Sprintf("Run kinetodiff diff comparing %s against %s to pinpoint exact kernels, CPU ops, or sync calls introduced at this commit.", tr.Runs[max(0, cp.RunIndex-1)].Label, cp.RunLabel),
		})
	}

	fmtPctStr := func(pct float64, na bool, latestPos bool) string {
		if na {
			if latestPos {
				return "from 0"
			}
			return "N/A"
		}
		return fmt.Sprintf("%+.1f%%", pct)
	}

	// 2. Monotonic Performance Creep ("death by a thousand cuts") — requires >= 3 runs so R^2 has df >= 1.
	if tr.RunCount >= 3 && prim.CumulativeDelta > 0 && (prim.CumulativePct >= 8.0 || prim.CumulativePctNA) && prim.R2 >= 0.65 {
		sev := analyze.SeverityWarn
		if prim.CumulativePctNA || prim.CumulativePct >= 15.0 || prim.SlopePctPerRun >= 2.5 {
			sev = analyze.SeverityCritical
		}
		primPctLabel := fmtPctStr(prim.CumulativePct, prim.CumulativePctNA, prim.Latest > 0)
		ev := []string{
			fmt.Sprintf("%s drifted from %.2f %s (%s) to %.2f %s (%s): %s cumulative",
				prim.Name, prim.First, prim.Unit, tr.Runs[0].Label, prim.Latest, prim.Unit, tr.Runs[len(tr.Runs)-1].Label, primPctLabel),
			fmt.Sprintf("OLS slope: %+.2f %s/run (%+.2f%%/run), goodness-of-fit R^2 = %.2f across %d runs",
				prim.SlopePerRun, prim.Unit, prim.SlopePctPerRun, prim.R2, tr.RunCount),
		}
		emitted := 0
		for _, k := range tr.Kernels {
			if k.DeltaUs > 200.0 {
				ev = append(ev, fmt.Sprintf("Creeping kernel %s: %.2f -> %.2f ms (+%.2f ms, R^2=%.2f)",
					shortName(k.Name, 48), k.FirstUs/1000.0, k.LatestUs/1000.0, k.DeltaUs/1000.0, k.R2))
				emitted++
				if emitted >= 3 {
					break
				}
			}
		}
		findings = append(findings, analyze.Finding{
			ID:             "performance_creep",
			Severity:       sev,
			Category:       "Longitudinal Creep",
			Title:          "Systematic Performance Creep Detected Across Runs",
			Metric:         fmt.Sprintf("%s cumulative (%+.2f%%/run, R^2=%.2f)", primPctLabel, prim.SlopePctPerRun, prim.R2),
			Summary:        fmt.Sprintf("%s shows sustained monotonic upward drift across %d runs—the classic death-by-a-thousand-cuts pattern missed by single-PR diff gates.", prim.Name, tr.RunCount),
			Evidence:       ev,
			Recommendation: "Enforce longitudinal CI budgets (kinetodiff trend --max-cumulative-regression-pct and --max-slope-pct-per-run), inspect creeping kernels above, and audit recent compiler, kernel, or dataloader changes.",
		})
	}

	// 3. Peak VRAM Creep
	if hasVRAM && vram.CumulativeDelta >= 32.0 && (vram.CumulativePct >= 10.0 || vram.CumulativePctNA) && ((tr.RunCount >= 3 && vram.R2 >= 0.60) || vram.CumulativePct >= 20.0 || vram.CumulativePctNA) {
		sev := analyze.SeverityWarn
		if vram.CumulativePctNA || vram.CumulativePct >= 25.0 {
			sev = analyze.SeverityCritical
		}
		vramPctLabel := fmtPctStr(vram.CumulativePct, vram.CumulativePctNA, vram.Latest > 0)
		findings = append(findings, analyze.Finding{
			ID:       "vram_creep",
			Severity: sev,
			Category: "Memory Creep",
			Title:    "Sustained Peak Allocated VRAM Growth Across Runs",
			Metric:   fmt.Sprintf("+%.1f MiB (%s, R^2=%.2f)", vram.CumulativeDelta, vramPctLabel, vram.R2),
			Summary:  fmt.Sprintf("Peak allocated GPU memory grew from %.1f MiB (%s) to %.1f MiB (%s), increasing OOM risk on larger batches.", vram.First, tr.Runs[0].Label, vram.Latest, tr.Runs[len(tr.Runs)-1].Label),
			Evidence: []string{
				fmt.Sprintf("OLS VRAM slope: %+.1f MiB/run (%+.2f%%/run)", vram.SlopePerRun, vram.SlopePctPerRun),
			},
			Recommendation: "Check new intermediate activation tensors, widened model buffers, disabled activation checkpointing, or allocator fragmentation growth (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True).",
		})
	}

	// 4. GPU Idle / Bubble & Sync Stall Drift
	if idle.CumulativeDelta >= 3.0 || (syncMT.CumulativeDelta >= 2.0 && ((tr.RunCount >= 3 && syncMT.R2 >= 0.55) || syncMT.ChangePoint != nil)) {
		sev := analyze.SeverityWarn
		if idle.CumulativeDelta >= 8.0 || syncMT.CumulativeDelta >= 10.0 {
			sev = analyze.SeverityCritical
		}
		findings = append(findings, analyze.Finding{
			ID:       "bubble_creep",
			Severity: sev,
			Category: "Idle / Sync Drift",
			Title:    "Growing GPU Idle Bubbles or Host-Device Sync Stalls",
			Metric:   fmt.Sprintf("Idle %+.1f pp, Sync %+.2f ms", idle.CumulativeDelta, syncMT.CumulativeDelta),
			Summary:  fmt.Sprintf("GPU idle share drifted from %.1f%% to %.1f%% while Sync Stall moved from %.2f ms to %.2f ms across %d runs.", idle.First, idle.Latest, syncMT.First, syncMT.Latest, tr.RunCount),
			Evidence: []string{
				fmt.Sprintf("Idle OLS slope: %+.2f pp/run (R^2=%.2f); Sync OLS slope: %+.2f ms/run (R^2=%.2f)", idle.SlopePerRun, idle.R2, syncMT.SlopePerRun, syncMT.R2),
			},
			Recommendation: "Audit recently introduced .item(), .cpu(), logging/telemetry hooks, or Python host overhead starving the CUDA launch queue.",
		})
	}

	// 5. Healthy / Stable Trend Callout
	hasProblem := false
	for _, f := range findings {
		if f.Severity == analyze.SeverityCritical || f.Severity == analyze.SeverityWarn {
			hasProblem = true
			break
		}
	}
	if !hasProblem {
		primPctLabel := fmtPctStr(prim.CumulativePct, prim.CumulativePctNA, prim.Latest > 0)
		summary := fmt.Sprintf("%s remained stable or improved from %.2f %s to %.2f %s (%s) across %d runs.",
			prim.Name, prim.First, prim.Unit, prim.Latest, prim.Unit, primPctLabel, tr.RunCount)
		findings = append(findings, analyze.Finding{
			ID:             "trend_stable",
			Severity:       analyze.SeverityInfo,
			Category:       "Longitudinal Health",
			Title:          "Stable or Improving Longitudinal Performance Trend",
			Metric:         fmt.Sprintf("%s over %d runs (slope %+.2f%%/run)", primPctLabel, tr.RunCount, prim.SlopePctPerRun),
			Summary:        summary,
			Recommendation: "Continue archiving kinetodiff analyze --format json snapshots per merge commit to catch future subtle creep early.",
		})
	}

	sevRank := map[analyze.Severity]int{analyze.SeverityCritical: 0, analyze.SeverityWarn: 1, analyze.SeverityInfo: 2}
	slices.SortStableFunc(findings, func(a, b analyze.Finding) int {
		return cmp.Compare(sevRank[a.Severity], sevRank[b.Severity])
	})
	return findings
}

func sanitizeFloat(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return v
}

func shortName(s string, maxLen int) string {
	runes := []rune(s)
	if len(runes) <= maxLen {
		return s
	}
	if maxLen <= 3 {
		return string(runes[:maxLen])
	}
	return string(runes[:maxLen-3]) + "..."
}
