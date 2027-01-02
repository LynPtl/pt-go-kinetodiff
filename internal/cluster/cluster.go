package cluster

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
)

var reRankInFilename = regexp.MustCompile(`(?i)(?:^|[^a-z0-9])rank[_-]?(\d+)(?:$|[^0-9])`)

type discoveredTrace struct {
	path        string
	fromDirScan bool
}

func canonicalPathKey(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		abs = filepath.Clean(p)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		abs = resolved
	}
	if runtime.GOOS == "windows" {
		return strings.ToLower(abs)
	}
	return abs
}

// DiscoverTraces resolves directories, glob patterns, and explicit trace paths into
// a deterministic, deduplicated, sorted slice of .json / .json.gz trace file paths.
func DiscoverTraces(inputs []string) ([]string, error) {
	items, err := discoverTraceItems(inputs)
	if err != nil {
		return nil, err
	}
	out := make([]string, len(items))
	for i, it := range items {
		out[i] = it.path
	}
	return out, nil
}

func discoverTraceItems(inputs []string) ([]discoveredTrace, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("no trace paths or directories supplied")
	}
	seen := make(map[string]struct{}, 16)
	var out []discoveredTrace
	addFile := func(p string, fromDir bool) {
		key := canonicalPathKey(p)
		if _, ok := seen[key]; ok {
			return
		}
		seen[key] = struct{}{}
		out = append(out, discoveredTrace{path: filepath.Clean(p), fromDirScan: fromDir})
	}

	isTraceFile := func(name string) bool {
		l := strings.ToLower(name)
		return strings.HasSuffix(l, ".json") || strings.HasSuffix(l, ".json.gz")
	}

	for _, inp := range inputs {
		// Check os.Stat BEFORE glob expansion so directories containing glob metacharacters
		// (e.g. "runs[1]") are opened as real directories instead of treated as patterns.
		if fi, err := os.Stat(inp); err == nil {
			if fi.IsDir() {
				entries, derr := os.ReadDir(inp)
				if derr != nil {
					return nil, fmt.Errorf("read directory %q: %w", inp, derr)
				}
				for _, e := range entries {
					fullPath := filepath.Join(inp, e.Name())
					// Use os.Stat (not e.IsDir) so symlinks pointing to directories are skipped properly.
					sfi, serr := os.Stat(fullPath)
					if serr != nil || sfi.IsDir() {
						continue
					}
					if isTraceFile(e.Name()) {
						addFile(fullPath, true)
					}
				}
			} else {
				addFile(inp, false)
			}
			continue
		} else if !strings.ContainsAny(inp, "*?[") {
			return nil, fmt.Errorf("stat %q: %w", inp, err)
		}

		matches, err := filepath.Glob(inp)
		if err != nil {
			return nil, fmt.Errorf("invalid glob pattern %q: %w", inp, err)
		}
		sort.Strings(matches)
		for _, m := range matches {
			fi, serr := os.Stat(m)
			if serr == nil && !fi.IsDir() && isTraceFile(m) {
				addFile(m, true)
			}
		}
	}

	if len(out) == 0 {
		return nil, fmt.Errorf("no .json or .json.gz trace files found in %v", inputs)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].path < out[j].path })
	return out, nil
}

// LoadAndAnalyze parses and analyzes all rank traces concurrently using a bounded worker pool,
// assigns deterministic Rank IDs, and computes the full distributed ClusterReport.
func LoadAndAnalyze(inputs []string, opts Options) (*ClusterReport, error) {
	items, err := discoverTraceItems(inputs)
	if err != nil {
		return nil, err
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

	// Do NOT retain raw *trace.Trace in parsedItem so GC can reclaim each rank's raw trace
	// immediately after analyze.Analyze completes (P1-5).
	type parsedItem struct {
		path    string
		rep     *analyze.Report
		err     error
		skipped bool
		skipMsg string
	}

	results := make([]parsedItem, len(items))
	jobs := make(chan int, len(items))
	for i := range items {
		jobs <- i
	}
	close(jobs)

	var fatalErr atomic.Bool
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if fatalErr.Load() {
					return
				}
				it := items[idx]
				tr, perr := parser.ParseFileWithOptions(it.path, opts.ParseOptions)
				if perr != nil {
					// When scanning a directory/glob, skip sibling non-trace JSON files (e.g. policy.json,
					// cluster_report.json, numeric arrays [1,2,3]) with a warning instead of aborting (P1-6, P1-7).
					if it.fromDirScan && isNonTraceDirFileErr(perr) {
						results[idx] = parsedItem{
							path:    it.path,
							skipped: true,
							skipMsg: fmt.Sprintf("skipped non-trace JSON file %q during directory scan", filepath.Base(it.path)),
						}
						continue
					}
					results[idx] = parsedItem{path: it.path, err: perr}
					fatalErr.Store(true)
					return
				}
				// P1-7: Skip non-trace sibling JSON arrays (e.g. metrics.json = [{"step":1}]) that parsed
				// as empty raw arrays with zero trace events, memory samples, or flows.
				if it.fromDirScan && tr.Stats.CompleteEvents == 0 && tr.Stats.MemoryEvents == 0 && len(tr.Flows) == 0 {
					results[idx] = parsedItem{
						path:    it.path,
						skipped: true,
						skipMsg: fmt.Sprintf("skipped empty/non-trace JSON file %q during directory scan", filepath.Base(it.path)),
					}
					continue
				}
				rep := analyze.Analyze(tr, opts.AnalyzeOptions)
				results[idx] = parsedItem{path: it.path, rep: rep}
			}
		}()
	}
	wg.Wait()

	var warnings []string
	valid := make([]parsedItem, 0, len(results))
	for _, r := range results {
		if r.err != nil {
			return nil, r.err
		}
		if r.skipped {
			warnings = append(warnings, r.skipMsg)
			continue
		}
		if r.rep != nil {
			valid = append(valid, r)
		}
	}
	if len(valid) == 0 {
		return nil, fmt.Errorf("no valid Kineto trace files found in %v", inputs)
	}

	// Assign Rank IDs cleanly:
	// 1. Prefer trace distributedInfo.rank ONLY when HasInfo && HasRank && Rank >= 0 (P1-2).
	// 2. Fall back to filename regex rank[_-]?(\d+).
	// 3. Fall back to deterministic sorted index.
	assigned := make([]int, len(valid))
	hasRank := make([]bool, len(valid))
	rankSeen := make(map[int]int, len(valid))

	for i, r := range valid {
		if r.rep.DistributedInfo.HasInfo && r.rep.DistributedInfo.HasRank && r.rep.DistributedInfo.Rank >= 0 {
			assigned[i] = r.rep.DistributedInfo.Rank
			hasRank[i] = true
			rankSeen[assigned[i]]++
		}
	}

	metaCollision := false
	for _, cnt := range rankSeen {
		if cnt > 1 {
			metaCollision = true
			break
		}
	}
	if metaCollision {
		warnings = append(warnings, "duplicate distributedInfo.rank detected across traces; falling back to filename/sorted rank assignment")
		for i := range hasRank {
			hasRank[i] = false
		}
		rankSeen = make(map[int]int, len(valid))
	}

	for i, r := range valid {
		if hasRank[i] {
			continue
		}
		if rk, ok := extractRankFromFilename(filepath.Base(r.path)); ok && rankSeen[rk] == 0 {
			assigned[i] = rk
			hasRank[i] = true
			rankSeen[rk]++
		}
	}
	nextRank := 0
	for i := range valid {
		if hasRank[i] {
			continue
		}
		for rankSeen[nextRank] > 0 {
			nextRank++
		}
		assigned[i] = nextRank
		hasRank[i] = true
		rankSeen[nextRank]++
	}

	rankInputs := make([]RankInput, len(valid))
	for i, r := range valid {
		rankInputs[i] = RankInput{
			Rank:     assigned[i],
			FilePath: r.path,
			Report:   r.rep,
		}
	}

	clusterName := filepath.Dir(valid[0].path)
	if len(inputs) == 1 {
		clusterName = inputs[0]
	}

	rep := AnalyzeReports(clusterName, rankInputs)
	rep.Warnings = append(warnings, rep.Warnings...)
	return rep, nil
}

func extractRankFromFilename(base string) (int, bool) {
	m := reRankInFilename.FindStringSubmatch(base)
	if len(m) != 2 {
		return 0, false
	}
	v, err := strconv.Atoi(m[1])
	if err != nil || v < 0 {
		return 0, false
	}
	return v, true
}

// AnalyzeReports aggregates already-analyzed single-rank Reports into a deterministic ClusterReport.
func AnalyzeReports(clusterName string, inputs []RankInput) *ClusterReport {
	sorted := make([]RankInput, len(inputs))
	copy(sorted, inputs)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Rank != sorted[j].Rank {
			return sorted[i].Rank < sorted[j].Rank
		}
		return sorted[i].FilePath < sorted[j].FilePath
	})

	cr := &ClusterReport{
		SchemaVersion: SchemaVersion,
		ClusterName:   clusterName,
		WorldSize:     len(sorted),
		Ranks:         make([]RankSummary, 0, len(sorted)),
		Straggler:     StragglerAnalysis{Type: StragglerNone, PrimaryStragglerRank: -1},
	}
	if len(sorted) == 0 {
		return cr
	}

	for _, inp := range sorted {
		r := inp.Report
		if r == nil {
			continue
		}
		if cr.Backend == "" && r.DistributedInfo.Backend != "" {
			cr.Backend = r.DistributedInfo.Backend
		}
		if r.ClippedToSteps {
			cr.ClippedToSteps = true
			cr.SkippedWarmupSteps = r.SkippedWarmupSteps
		}
		rs := RankSummary{
			Rank:                 inp.Rank,
			TraceName:            r.TraceName,
			FilePath:             inp.FilePath,
			Backend:              r.DistributedInfo.Backend,
			WorldSizeMeta:        r.DistributedInfo.WorldSize,
			WallTimeUs:           sanitizeFloat(r.WallTimeUs),
			GPUWindowUs:          sanitizeFloat(r.GPUWindowUs),
			ActiveGPUUs:          sanitizeFloat(r.Temporal.ActiveGPUUs),
			ActiveGPUPct:         sanitizeFloat(r.Temporal.ActiveGPUPct),
			ComputeUs:            sanitizeFloat(r.Temporal.ComputeUs),
			ComputePct:           sanitizeFloat(r.Temporal.ComputePct),
			CommUs:               sanitizeFloat(r.Temporal.CommUs),
			CommPct:              sanitizeFloat(r.Temporal.CommPct),
			NonOverlappedCommUs:  sanitizeFloat(r.Temporal.NonOverlappedCommUs),
			NonOverlappedCommPct: sanitizeFloat(r.Temporal.NonOverlappedCommPct),
			MemoryUs:             sanitizeFloat(r.Temporal.MemoryUs),
			MemoryPct:            sanitizeFloat(r.Temporal.MemoryPct),
			NonOverlappedMemPct:  sanitizeFloat(r.Temporal.NonOverlappedMemPct),
			IdleUs:               sanitizeFloat(r.Temporal.IdleUs),
			IdlePct:              sanitizeFloat(r.Temporal.IdlePct),
			HostWaitPct:          sanitizeFloat(r.Idle.HostWaitPct),
			SyncStallUs:          sanitizeFloat(r.Idle.SyncStallUs),
			SyncStallPct:         sanitizeFloat(r.Idle.SyncStallPct),
			KernelWaitPct:        sanitizeFloat(r.Idle.KernelWaitPct),
			CommOverlapPct:       sanitizeFloat(r.Temporal.CommComputeOverlapPct),
			HasComm:              r.Temporal.HasComm,
			PeakVRAMBytes:        r.Memory.PeakAllocatedBytes,
			PeakReservedBytes:    r.Memory.PeakReservedBytes,
			PeakMemoryOp:         r.Memory.PeakOp,
			MeanStepUs:           sanitizeFloat(r.Steps.MeanStepUs),
			StepJitterCVPct:      sanitizeFloat(r.Steps.JitterCVPct),
			StepCount:            r.Steps.StepCount,
			KernelCount:          r.SmallKernels.TotalKernels,
		}
		cr.Ranks = append(cr.Ranks, rs)
	}

	cr.WorldSize = len(cr.Ranks)
	if cr.WorldSize == 0 {
		return cr
	}

	// Detect step-count mismatch across ranks early (including 0-step vs >0-step ranks, P2-5).
	if cr.WorldSize >= 2 {
		minSteps, maxSteps := math.MaxInt, 0
		for _, r := range cr.Ranks {
			if r.StepCount < minSteps {
				minSteps = r.StepCount
			}
			if r.StepCount > maxSteps {
				maxSteps = r.StepCount
			}
		}
		if maxSteps > 0 && maxSteps > minSteps {
			cr.Warnings = append(cr.Warnings,
				fmt.Sprintf("mismatched ProfilerStep counts across ranks (%d..%d steps); use --clip-to-steps or align profiler windows for exact whole-trace comparisons", minSteps, maxSteps))
		}
	}

	// 1. NCCL / RCCL Collective Barrier Skew Analysis (call-count aware, P1-8).
	var collWarnings []string
	cr.Collectives, collWarnings = buildCollectiveSkew(sorted)
	cr.Warnings = append(cr.Warnings, collWarnings...)

	// 2. Cluster-wide imbalance statistics.
	cr.Imbalance = buildImbalanceMetrics(cr.Ranks, cr.Collectives)

	// 3. Per-step cross-rank straggler detection (tie-safe, P0-3).
	cr.Straggler = buildStragglerAnalysis(sorted, cr.Ranks, cr.Imbalance)
	if cr.Straggler.PrimaryStragglerRank >= 0 {
		for i := range cr.Ranks {
			if cr.Ranks[i].Rank == cr.Straggler.PrimaryStragglerRank {
				cr.Ranks[i].IsPrimaryStraggler = true
			}
		}
	}

	// 4. Automated Distributed Root-Cause Diagnosis.
	cr.Findings = diagnoseCluster(cr)

	return cr
}

func buildCollectiveSkew(inputs []RankInput) ([]CollectiveSkewStat, []string) {
	type acc struct {
		name         string
		family       string
		calls        int
		perRankUs    map[int]float64
		perRankCalls map[int]int
	}
	m := make(map[string]*acc, 8)

	for _, inp := range inputs {
		if inp.Report == nil {
			continue
		}
		for _, k := range inp.Report.Kernels {
			if k.Class != "communication" {
				continue
			}
			norm := diff.NormalizeKernelName(k.Name)
			a, ok := m[norm]
			if !ok {
				a = &acc{
					name:         norm,
					family:       classifyCollectiveFamily(norm),
					perRankUs:    make(map[int]float64, len(inputs)),
					perRankCalls: make(map[int]int, len(inputs)),
				}
				m[norm] = a
			}
			a.calls += k.Calls
			a.perRankUs[inp.Rank] += k.TotalUs
			a.perRankCalls[inp.Rank] += k.Calls
		}
	}

	if len(m) == 0 {
		return nil, nil
	}

	var warnings []string
	out := make([]CollectiveSkewStat, 0, len(m))
	for _, a := range m {
		rks := make([]int, 0, len(a.perRankUs))
		for rk := range a.perRankUs {
			rks = append(rks, rk)
		}
		sort.Ints(rks)

		minCalls, maxCalls := math.MaxInt, 0
		for _, rk := range rks {
			c := a.perRankCalls[rk]
			if c < minCalls {
				minCalls = c
			}
			if c > maxCalls {
				maxCalls = c
			}
		}
		callMismatch := len(rks) >= 2 && minCalls > 0 && maxCalls > minCalls
		if callMismatch {
			warnings = append(warnings,
				fmt.Sprintf("collective %q had unequal call counts across ranks (%d..%d calls); normalizing barrier skew to %d aligned calls", a.name, minCalls, maxCalls, minCalls))
		}

		vals := make([]float64, 0, len(rks))
		minV := math.Inf(1)
		maxV := math.Inf(-1)
		minR := -1
		maxR := -1
		for _, rk := range rks {
			v := a.perRankUs[rk]
			// P1-8: When per-rank call counts diverge due to capture window misalignment,
			// scale each rank to the shared minCalls via its per-call mean duration!
			if callMismatch && a.perRankCalls[rk] > 0 {
				v = (v / float64(a.perRankCalls[rk])) * float64(minCalls)
			}
			vals = append(vals, v)
			if v < minV {
				minV = v
				minR = rk
			}
			if v > maxV {
				maxV = v
				maxR = rk
			}
		}
		sort.Float64s(vals)
		med := medianSorted(vals)
		spread := sanitizeFloat(maxV - minV)
		skewPct := skewPercent(minV, maxV)

		var wasted float64
		for _, v := range vals {
			if d := v - minV; d > 0 {
				wasted += d
			}
		}

		out = append(out, CollectiveSkewStat{
			Name:              a.name,
			Family:            a.family,
			RanksPresent:      len(a.perRankUs),
			TotalCalls:        a.calls,
			MinTotalUs:        sanitizeFloat(minV),
			MedianTotalUs:     sanitizeFloat(med),
			MaxTotalUs:        sanitizeFloat(maxV),
			SpreadUs:          spread,
			SkewPct:           skewPct,
			WastedWaitUs:      sanitizeFloat(wasted),
			MinRank:           minR,
			MaxRank:           maxR,
			CallCountMismatch: callMismatch,
			PerRankUs:         a.perRankUs,
			PerRankCalls:      a.perRankCalls,
		})
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].WastedWaitUs != out[j].WastedWaitUs {
			return out[i].WastedWaitUs > out[j].WastedWaitUs
		}
		if out[i].MaxTotalUs != out[j].MaxTotalUs {
			return out[i].MaxTotalUs > out[j].MaxTotalUs
		}
		return out[i].Name < out[j].Name
	})
	sort.Strings(warnings)
	return out, warnings
}

func classifyCollectiveFamily(name string) string {
	ln := strings.ToLower(name)
	switch {
	case strings.Contains(ln, "allreduce") || strings.Contains(ln, "all_reduce"):
		return "AllReduce"
	case strings.Contains(ln, "allgather") || strings.Contains(ln, "all_gather"):
		return "AllGather"
	case strings.Contains(ln, "reducescatter") || strings.Contains(ln, "reduce_scatter"):
		return "ReduceScatter"
	case strings.Contains(ln, "alltoall") || strings.Contains(ln, "all_to_all"):
		return "AllToAll"
	case strings.Contains(ln, "broadcast"):
		return "Broadcast"
	case strings.Contains(ln, "send") || strings.Contains(ln, "recv"):
		return "SendRecv"
	default:
		return "Collective"
	}
}

func buildImbalanceMetrics(ranks []RankSummary, collectives []CollectiveSkewStat) ImbalanceMetrics {
	var im ImbalanceMetrics
	n := len(ranks)
	if n == 0 {
		return im
	}

	im.ComputeMinRank = -1
	im.ComputeMaxRank = -1
	im.CommMinRank = -1
	im.CommMaxRank = -1
	im.PeakVRAMMinRank = -1
	im.PeakVRAMMaxRank = -1

	var activeSum, compPctSum, ovSum float64
	var ovCnt int
	minAct, maxAct := math.Inf(1), math.Inf(-1)

	compVals := make([]float64, 0, n)
	compMin, compMax := math.Inf(1), math.Inf(-1)

	commVals := make([]float64, 0, n)
	commMin, commMax := math.Inf(1), math.Inf(-1)

	stepMin, stepMax := math.Inf(1), math.Inf(-1)
	hasSteps := false

	var memMin int64 = math.MaxInt64
	var memMax int64 = -1

	anyHasComm := false
	for _, r := range ranks {
		if r.HasComm {
			anyHasComm = true
			break
		}
	}

	for _, r := range ranks {
		activeSum += r.ActiveGPUPct
		compPctSum += r.ComputePct
		if r.ActiveGPUPct < minAct {
			minAct = r.ActiveGPUPct
		}
		if r.ActiveGPUPct > maxAct {
			maxAct = r.ActiveGPUPct
		}

		compVals = append(compVals, r.ComputeUs)
		if r.ComputeUs < compMin {
			compMin = r.ComputeUs
			im.ComputeMinRank = r.Rank
		}
		if r.ComputeUs > compMax {
			compMax = r.ComputeUs
			im.ComputeMaxRank = r.Rank
		}

		if anyHasComm {
			im.HasComm = true
			if r.HasComm {
				ovSum += r.CommOverlapPct
				ovCnt++
			}
			commVals = append(commVals, r.CommUs)
			if r.CommUs < commMin {
				commMin = r.CommUs
				im.CommMinRank = r.Rank
			}
			if r.CommUs > commMax {
				commMax = r.CommUs
				im.CommMaxRank = r.Rank
			}
		}

		if r.StepCount > 0 && r.MeanStepUs > 0 {
			hasSteps = true
			if r.MeanStepUs < stepMin {
				stepMin = r.MeanStepUs
			}
			if r.MeanStepUs > stepMax {
				stepMax = r.MeanStepUs
			}
		}

		if r.PeakVRAMBytes > 0 {
			im.HasMemory = true
			if r.PeakVRAMBytes < memMin {
				memMin = r.PeakVRAMBytes
				im.PeakVRAMMinRank = r.Rank
			}
			if r.PeakVRAMBytes > memMax {
				memMax = r.PeakVRAMBytes
				im.PeakVRAMMaxRank = r.Rank
			}
		}
	}

	nf := float64(n)
	im.ClusterActiveGPUPct = sanitizeFloat(activeSum / nf)
	im.ClusterComputePct = sanitizeFloat(compPctSum / nf)
	if ovCnt > 0 {
		im.ClusterCommOverlapPct = sanitizeFloat(ovSum / float64(ovCnt))
	}
	im.ActiveGPUMinPct = sanitizeFloat(minAct)
	im.ActiveGPUMaxPct = sanitizeFloat(maxAct)
	im.ActiveGPUSpreadPP = sanitizeFloat(maxAct - minAct)

	sortComp := append([]float64(nil), compVals...)
	sort.Float64s(sortComp)
	im.ComputeMinUs = sanitizeFloat(compMin)
	im.ComputeMedianUs = sanitizeFloat(medianSorted(sortComp))
	im.ComputeMaxUs = sanitizeFloat(compMax)
	im.ComputeSpreadUs = sanitizeFloat(compMax - compMin)
	im.ComputeMinZero = compMin <= 0 && compMax > 0
	im.ComputeMaxMinRatio = safeRatio(compMax, compMin)
	im.ComputeSkewPct = skewPercent(compMin, compMax)
	im.ComputeCVPct = cvPercent(compVals)

	if len(commVals) > 0 {
		im.CommMinUs = sanitizeFloat(commMin)
		im.CommMaxUs = sanitizeFloat(commMax)
		im.CommSpreadUs = sanitizeFloat(commMax - commMin)
		im.CommMinZero = commMin <= 0 && commMax > 0
		im.CommMaxMinRatio = safeRatio(commMax, commMin)
		im.CommSkewPct = skewPercent(commMin, commMax)
		im.CommCVPct = cvPercent(commVals)
	}

	if hasSteps {
		im.StepTimeMinUs = sanitizeFloat(stepMin)
		im.StepTimeMaxUs = sanitizeFloat(stepMax)
		im.StepTimeSpreadUs = sanitizeFloat(stepMax - stepMin)
		im.StepTimeSkewPct = skewPercent(stepMin, stepMax)
	}

	if im.HasMemory && memMax >= memMin {
		im.PeakVRAMMinBytes = memMin
		im.PeakVRAMMaxBytes = memMax
		im.PeakVRAMSpreadBytes = memMax - memMin
		im.PeakVRAMMaxMinRatio = safeRatio(float64(memMax), float64(memMin))
		im.PeakVRAMImbalancePct = skewPercent(float64(memMin), float64(memMax))
	}

	for _, c := range collectives {
		im.TotalWastedBarrierWaitUs += c.WastedWaitUs
	}
	im.TotalWastedBarrierWaitUs = sanitizeFloat(im.TotalWastedBarrierWaitUs)

	return im
}

func buildStragglerAnalysis(inputs []RankInput, ranks []RankSummary, im ImbalanceMetrics) StragglerAnalysis {
	sa := StragglerAnalysis{
		Type:                 StragglerNone,
		PrimaryStragglerRank: -1,
		PeerBarrierWaitUs:    im.TotalWastedBarrierWaitUs,
	}
	if len(ranks) < 2 {
		return sa
	}

	type rankStep struct {
		rank int
		stat analyze.StepStat
	}
	byStepNum := make(map[int][]rankStep, 16)
	stepNames := make(map[int]string, 16)

	for _, inp := range inputs {
		if inp.Report == nil || !inp.Report.Steps.HasSteps {
			continue
		}
		for _, st := range inp.Report.Steps.Steps {
			byStepNum[st.StepNumber] = append(byStepNum[st.StepNumber], rankStep{rank: inp.Rank, stat: st})
			if _, ok := stepNames[st.StepNumber]; !ok {
				stepNames[st.StepNumber] = st.Name
			}
		}
	}

	stepNums := make([]int, 0, len(byStepNum))
	for num, list := range byStepNum {
		if len(list) >= 2 {
			stepNums = append(stepNums, num)
		}
	}
	sort.Ints(stepNums)

	slowCount := make(map[int]int, len(ranks))
	var stepSkewSum float64
	var significantSkewSteps int

	for _, num := range stepNums {
		list := byStepNum[num]
		sort.Slice(list, func(i, j int) bool { return list[i].rank < list[j].rank })

		useCompute := false
		for _, rs := range list {
			if rs.stat.ComputeUs > 0 {
				useCompute = true
				break
			}
		}
		metricName := "effective_us"
		valOf := func(st analyze.StepStat) float64 { return st.EffectiveUs }
		if useCompute {
			metricName = "compute_us"
			valOf = func(st analyze.StepStat) float64 { return st.ComputeUs }
		}

		minV, maxV := math.Inf(1), math.Inf(-1)
		fastR, slowR := -1, -1
		maxTieCount := 0
		for _, rs := range list {
			v := valOf(rs.stat)
			if v < minV {
				minV = v
				fastR = rs.rank
			}
			if v > maxV+1e-6 {
				maxV = v
				slowR = rs.rank
				maxTieCount = 1
			} else if math.Abs(v-maxV) <= 1e-6 {
				maxTieCount++
			}
		}
		spread := sanitizeFloat(maxV - minV)
		skew := skewPercent(minV, maxV)
		stepSkewSum += skew
		if skew >= 8.0 {
			significantSkewSteps++
		}

		// P0-3 & P1-6: Vote slowest rank(s) on steps with meaningful skew (>= 5%) whenever
		// NOT all ranks are tied (1 <= maxTieCount < len(list)). This blocks Rank-0 bias on
		// 0%-skew ties while still detecting degraded multi-GPU nodes where 2+ ranks lag equally!
		hasClearStragglerSet := slowR >= 0 && skew >= 5.0 && maxTieCount >= 1 && maxTieCount < len(list)
		if hasClearStragglerSet {
			for _, rs := range list {
				if math.Abs(valOf(rs.stat)-maxV) <= 1e-6 {
					slowCount[rs.rank]++
				}
			}
		} else {
			slowR = -1
		}

		cells := make([]StepRankCell, 0, len(list))
		for _, rs := range list {
			v := valOf(rs.stat)
			deltaUs := sanitizeFloat(v - minV)
			deltaPct := skewPercent(minV, v)
			cells = append(cells, StepRankCell{
				Rank:           rs.rank,
				ComputeUs:      sanitizeFloat(rs.stat.ComputeUs),
				EffectiveUs:    sanitizeFloat(rs.stat.EffectiveUs),
				ActivePct:      sanitizeFloat(rs.stat.GPUActivePct),
				DeltaFromMinUs: deltaUs,
				DeltaFromMinPc: deltaPct,
				IsSlowest:      hasClearStragglerSet && math.Abs(v-maxV) <= 1e-6,
			})
		}

		sa.StepMatrix = append(sa.StepMatrix, StepStragglerRow{
			StepNumber:   num,
			StepName:     stepNames[num],
			FastestRank:  fastR,
			SlowestRank:  slowR,
			MinComputeUs: sanitizeFloat(minV),
			MaxComputeUs: sanitizeFloat(maxV),
			SpreadUs:     spread,
			SkewPct:      skew,
			Metric:       metricName,
			Cells:        cells,
		})
	}

	sa.StepsAnalyzed = len(sa.StepMatrix)

	if im.HasComm && im.ComputeMaxRank >= 0 && im.CommMinRank == im.ComputeMaxRank && im.CommSkewPct >= 10.0 {
		sa.InverseCommConfirmed = true
	}

	if sa.StepsAnalyzed > 0 {
		meanStepSkew := stepSkewSum / float64(sa.StepsAnalyzed)
		bestRank := -1
		bestCnt := 0
		for rk, cnt := range slowCount {
			if cnt > bestCnt || (cnt == bestCnt && (bestRank < 0 || rk < bestRank)) {
				bestCnt = cnt
				bestRank = rk
			}
		}
		sharePct := float64(bestCnt) / float64(sa.StepsAnalyzed) * 100.0
		sa.SlowestStepSharePct = sanitizeFloat(sharePct)

		// Compute aggregate skew across matched steps (immune to whole-trace step-count mismatch)
		// so tiny per-step thermal drift that cancels out across steps never fires a false straggler.
		matchedRankSum := make(map[int]float64, len(ranks))
		for _, row := range sa.StepMatrix {
			for _, c := range row.Cells {
				v := c.EffectiveUs
				if row.Metric == "compute_us" {
					v = c.ComputeUs
				}
				matchedRankSum[c.Rank] += v
			}
		}
		matchedAggSkew := 0.0
		if len(matchedRankSum) >= 2 {
			mMin, mMax := math.Inf(1), math.Inf(-1)
			for _, r := range ranks {
				if v, ok := matchedRankSum[r.Rank]; ok {
					if v < mMin {
						mMin = v
					}
					if v > mMax {
						mMax = v
					}
				}
			}
			matchedAggSkew = skewPercent(mMin, mMax)
		}

		hostRank, _, _, _, _, hasHostStraggler := detectHostStraggler(ranks, im)

		// P0-3 + Bug #1: Gate persistent compute straggler on BOTH matched-step skew and meaningful
		// aggregate compute skew (>= 5%), and cross-check NCCL barrier direction so a victim rank
		// waiting longest at NCCL barriers (im.CommMaxRank) is never falsely blamed as a compute straggler.
		hasMeaningfulStepSkew := meanStepSkew >= 8.0 || (significantSkewSteps > 0 && (matchedAggSkew >= 5.0 || sharePct < 60.0))
		if hasMeaningfulStepSkew && bestCnt > 0 {
			if sharePct >= 60.0 {
				contradictsBarrier := im.HasComm && im.CommSkewPct >= 15.0 &&
					bestRank == im.CommMaxRank && im.CommMinRank >= 0 && im.CommMinRank != bestRank &&
					(hasHostStraggler || matchedAggSkew < 15.0)
				if matchedAggSkew >= 5.0 && !contradictsBarrier {
					sa.Type = StragglerPersistent
					sa.PrimaryStragglerRank = bestRank
					if bestRank >= 0 {
						for _, r := range ranks {
							if r.Rank == bestRank {
								sa.ExtraComputeUs = sanitizeFloat(math.Max(0, r.ComputeUs-im.ComputeMedianUs))
								break
							}
						}
					}
					return sa
				}
			} else {
				sa.Type = StragglerRotating
				sa.PrimaryStragglerRank = -1
				sa.ExtraComputeUs = sanitizeFloat(math.Max(0, im.ComputeMaxUs-im.ComputeMedianUs))
				return sa
			}
		}

		if hasHostStraggler {
			sa.Type = StragglerHost
			sa.PrimaryStragglerRank = hostRank
			sa.SlowestStepSharePct = 0
			sa.InverseCommConfirmed = true
		}
		return sa
	}

	// Fallback when traces have no ProfilerStep#* annotations: use whole-trace compute skew,
	// cross-checked against NCCL barrier direction and host-side starvation.
	hostRank, _, _, _, _, hasHostStraggler := detectHostStraggler(ranks, im)
	if (im.ComputeSkewPct >= 10.0 || im.ComputeMinZero) && im.ComputeMaxRank >= 0 {
		contradictsBarrier := im.HasComm && im.CommSkewPct >= 15.0 &&
			im.ComputeMaxRank == im.CommMaxRank && im.CommMinRank >= 0 && im.CommMinRank != im.ComputeMaxRank &&
			hasHostStraggler
		if !contradictsBarrier {
			sa.Type = StragglerPersistent
			sa.PrimaryStragglerRank = im.ComputeMaxRank
			sa.SlowestStepSharePct = 100.0
			sa.ExtraComputeUs = sanitizeFloat(math.Max(0, im.ComputeMaxUs-im.ComputeMedianUs))
			return sa
		}
	}
	if hasHostStraggler {
		sa.Type = StragglerHost
		sa.PrimaryStragglerRank = hostRank
		sa.SlowestStepSharePct = 0
		sa.InverseCommConfirmed = true
	}

	return sa
}

// detectHostStraggler identifies a Host-Side / CPU Straggler rank: the rank with the shortest
// NCCL collective time (im.CommMinRank, meaning it arrives last at barriers) also exhibits
// substantially higher Host Wait / GPU Idle than the peer waiting longest at barriers (im.CommMaxRank),
// producing meaningful wasted peer barrier wait (>= 5 ms and >= 15% comm skew).
func detectHostStraggler(ranks []RankSummary, im ImbalanceMetrics) (rank int, hostWaitPct, peerHostWaitPct, idlePct, peerIdlePct float64, ok bool) {
	if len(ranks) < 2 || !im.HasComm || im.CommSkewPct < 15.0 ||
		im.CommMinRank < 0 || im.CommMaxRank < 0 || im.CommMinRank == im.CommMaxRank ||
		im.TotalWastedBarrierWaitUs < 5000.0 {
		return -1, 0, 0, 0, 0, false
	}
	var minR, maxR *RankSummary
	for i := range ranks {
		if ranks[i].Rank == im.CommMinRank {
			minR = &ranks[i]
		}
		if ranks[i].Rank == im.CommMaxRank {
			maxR = &ranks[i]
		}
	}
	if minR == nil || maxR == nil {
		return -1, 0, 0, 0, 0, false
	}
	hostWaitDelta := minR.HostWaitPct - maxR.HostWaitPct
	idleDelta := minR.IdlePct - maxR.IdlePct
	if (hostWaitDelta >= 5.0 || idleDelta >= 5.0) && (minR.HostWaitPct >= 10.0 || minR.IdlePct >= 15.0) {
		return minR.Rank, minR.HostWaitPct, maxR.HostWaitPct, minR.IdlePct, maxR.IdlePct, true
	}
	return -1, 0, 0, 0, 0, false
}

func otherRanksPhrase(otherCount int) string {
	if otherCount <= 1 {
		return "1 other rank"
	}
	return fmt.Sprintf("all other %d ranks", otherCount)
}

func cleanCollectiveDisplayName(name string) string {
	if idx := strings.Index(name, "(ncclDevKernelArgsStorage<"); idx > 0 {
		if end := strings.Index(name[idx:], ")"); end > 0 {
			return strings.TrimSpace(name[:idx] + name[idx+end+1:])
		}
		return strings.TrimSpace(name[:idx])
	}
	return name
}

func diagnoseCluster(cr *ClusterReport) []analyze.Finding {
	var findings []analyze.Finding
	im := cr.Imbalance
	sa := cr.Straggler

	// 1. Persistent Hardware / Static-Shard Straggler
	if sa.Type == StragglerPersistent && sa.PrimaryStragglerRank >= 0 {
		sev := analyze.SeverityWarn
		if im.ComputeSkewPct >= 20.0 || (sa.InverseCommConfirmed && im.ComputeSkewPct >= 15.0) {
			sev = analyze.SeverityCritical
		}
		ev := []string{
			fmt.Sprintf("Rank %d was slowest compute rank on %.0f%% of steps (%d steps analyzed)",
				sa.PrimaryStragglerRank, sa.SlowestStepSharePct, sa.StepsAnalyzed),
			fmt.Sprintf("Compute time spread across %d ranks: min %.2f ms (Rank %d) vs max %.2f ms (Rank %d) (+%.1f%% skew, %.2fx)",
				cr.WorldSize, im.ComputeMinUs/1000.0, im.ComputeMinRank, im.ComputeMaxUs/1000.0, im.ComputeMaxRank,
				im.ComputeSkewPct, im.ComputeMaxMinRatio),
		}
		if sa.InverseCommConfirmed {
			ev = append(ev, fmt.Sprintf("Inverse NCCL barrier signature confirmed: Rank %d has shortest comm (%.2f ms) while peers wait up to %.2f ms (+%.1f%% comm skew, %.2f ms total peer GPU-time wasted)",
				im.CommMinRank, im.CommMinUs/1000.0, im.CommMaxUs/1000.0, im.CommSkewPct, im.TotalWastedBarrierWaitUs/1000.0))
		} else if im.TotalWastedBarrierWaitUs > 0 {
			ev = append(ev, fmt.Sprintf("Estimated peer GPU-time wasted waiting at collective barriers: %.2f ms", im.TotalWastedBarrierWaitUs/1000.0))
		}
		findings = append(findings, analyze.Finding{
			ID:       "cluster_persistent_straggler",
			Severity: sev,
			Category: "Distributed Straggler",
			Title:    fmt.Sprintf("Persistent Straggler Detected on Rank %d", sa.PrimaryStragglerRank),
			Metric:   fmt.Sprintf("+%.1f%% compute skew (%.2f ms wasted barrier wait)", im.ComputeSkewPct, im.TotalWastedBarrierWaitUs/1000.0),
			Summary: fmt.Sprintf("Rank %d consistently lags peer ranks in GPU compute (+%.2f ms above cluster median), forcing %s to block at NCCL synchronization barriers.",
				sa.PrimaryStragglerRank, sa.ExtraComputeUs/1000.0, otherRanksPhrase(cr.WorldSize-1)),
			Evidence:       ev,
			Recommendation: "Check GPU thermal/power throttling (nvidia-smi -q -d PERFORMANCE,TEMPERATURE), PCIe/NVLink link degradation, NUMA/CPU pinning contention on that rank, or uneven pipeline/tensor-parallel layer placement.",
		})
	}

	// 1b. Host-Side / CPU Straggler (host dispatch/DataLoader starvation forcing peers to wait at NCCL barriers)
	if sa.Type == StragglerHost && sa.PrimaryStragglerRank >= 0 {
		_, hostWaitPct, peerHostWaitPct, idlePct, peerIdlePct, _ := detectHostStraggler(cr.Ranks, im)
		sev := analyze.SeverityWarn
		if im.TotalWastedBarrierWaitUs >= 100000.0 || (hostWaitPct-peerHostWaitPct) >= 15.0 {
			sev = analyze.SeverityCritical
		}
		ev := []string{
			fmt.Sprintf("Rank %d has elevated Host Wait (%.1f%% vs %.1f%% on Rank %d) and GPU Idle (%.1f%% vs %.1f%%)",
				sa.PrimaryStragglerRank, hostWaitPct, peerHostWaitPct, im.CommMaxRank, idlePct, peerIdlePct),
			fmt.Sprintf("Inverse NCCL barrier signature: Rank %d has shortest comm (%.2f ms) while Rank %d waits %.2f ms (+%.1f%% comm skew, %.2f ms wasted peer barrier wait)",
				im.CommMinRank, im.CommMinUs/1000.0, im.CommMaxRank, im.CommMaxUs/1000.0, im.CommSkewPct, im.TotalWastedBarrierWaitUs/1000.0),
			fmt.Sprintf("GPU compute across ranks is balanced (+%.1f%% skew: %.2f ms .. %.2f ms), ruling out a GPU compute slowdown",
				im.ComputeSkewPct, im.ComputeMinUs/1000.0, im.ComputeMaxUs/1000.0),
		}
		findings = append(findings, analyze.Finding{
			ID:       "cluster_host_straggler",
			Severity: sev,
			Category: "Distributed Host Straggler",
			Title:    fmt.Sprintf("Host-Side / CPU Straggler Detected on Rank %d", sa.PrimaryStragglerRank),
			Metric:   fmt.Sprintf("%.1f%% Host Wait on Rank %d (+%.1f%% comm skew, %.2f ms wasted barrier wait)", hostWaitPct, sa.PrimaryStragglerRank, im.CommSkewPct, im.TotalWastedBarrierWaitUs/1000.0),
			Summary: fmt.Sprintf("Rank %d suffers host-side CPU/dispatch starvation (%.1f%% Host Wait, %.1f%% GPU Idle), arriving late to NCCL collectives and forcing %s to wait %.2f ms at barriers.",
				sa.PrimaryStragglerRank, hostWaitPct, idlePct, otherRanksPhrase(cr.WorldSize-1), im.TotalWastedBarrierWaitUs/1000.0),
			Evidence:       ev,
			Recommendation: "Pin per-rank CPU affinity / NUMA nodes (OMP_NUM_THREADS, taskset), check DataLoader worker contention or uneven host logging/checkpointing on the lagging rank, and reduce Python/FSDP dispatch overhead with torch.compile or CUDA Graphs.",
		})
	}

	// 2. Rotating Data / Dynamic-Shape Straggler
	if sa.Type == StragglerRotating {
		sev := analyze.SeverityWarn
		if im.StepTimeSkewPct >= 20.0 || im.ComputeSkewPct >= 20.0 {
			sev = analyze.SeverityCritical
		}
		var ev []string
		for i := 0; i < len(sa.StepMatrix) && len(ev) < 4; i++ {
			row := sa.StepMatrix[i]
			if row.SlowestRank >= 0 {
				ev = append(ev, fmt.Sprintf("%s: slowest Rank %d (%.2f ms) vs fastest Rank %d (%.2f ms, +%.1f%%)",
					row.StepName, row.SlowestRank, row.MaxComputeUs/1000.0, row.FastestRank, row.MinComputeUs/1000.0, row.SkewPct))
			}
		}
		if im.TotalWastedBarrierWaitUs > 0 {
			ev = append(ev, fmt.Sprintf("Estimated peer GPU-time wasted waiting at collective barriers: %.2f ms", im.TotalWastedBarrierWaitUs/1000.0))
		}
		findings = append(findings, analyze.Finding{
			ID:             "cluster_rotating_straggler",
			Severity:       sev,
			Category:       "Data / Load Imbalance",
			Title:          "Rotating Cross-Rank Straggler (Dynamic Sequence / Batch Imbalance)",
			Metric:         fmt.Sprintf("Slowest rank rotates across %d steps (max %.0f%% share)", sa.StepsAnalyzed, sa.SlowestStepSharePct),
			Summary:        "Different ranks become the bottleneck on different iterations, indicating per-step workload imbalance rather than a single degraded GPU.",
			Evidence:       ev,
			Recommendation: "Use length-grouped / sequence-packed batching (e.g. token-budget samplers), balance MoE expert capacity/load-balancing loss, or pad/bucket variable sequence lengths uniformly across distributed ranks.",
		})
	}

	// 3. Peak VRAM Memory Imbalance (Rank-0 OOM Risk)
	if im.HasMemory && cr.WorldSize >= 2 && im.PeakVRAMImbalancePct >= 10.0 && im.PeakVRAMSpreadBytes >= 64*1024*1024 {
		sev := analyze.SeverityWarn
		if im.PeakVRAMImbalancePct >= 25.0 {
			sev = analyze.SeverityCritical
		}
		title := fmt.Sprintf("Cross-Rank VRAM Memory Imbalance (Rank %d Hotspot)", im.PeakVRAMMaxRank)
		rec := "Audit per-rank activation/parameter sharding and ensure optimizer states and temporary buffers are evenly distributed."
		if im.PeakVRAMMaxRank == 0 {
			title = "Rank 0 Peak VRAM Hotspot (Classic Rank-0 OOM Risk)"
			rec = "Avoid gathering full tensors, metrics, or unsharded checkpoints onto Rank 0; use distributed checkpointing (torch.distributed.checkpoint) and reduce_scatter instead of all_gather-to-rank-0."
		}
		var peakOp string
		for _, r := range cr.Ranks {
			if r.Rank == im.PeakVRAMMaxRank {
				peakOp = r.PeakMemoryOp
				break
			}
		}
		ev := []string{
			fmt.Sprintf("Max Peak VRAM: %s on Rank %d vs Min %s on Rank %d (+%.1f%% / %.2fx)",
				analyze.FormatBytes(im.PeakVRAMMaxBytes), im.PeakVRAMMaxRank,
				analyze.FormatBytes(im.PeakVRAMMinBytes), im.PeakVRAMMinRank,
				im.PeakVRAMImbalancePct, im.PeakVRAMMaxMinRatio),
		}
		if peakOp != "" {
			ev = append(ev, fmt.Sprintf("Peak operator on Rank %d: %s", im.PeakVRAMMaxRank, peakOp))
		}
		findings = append(findings, analyze.Finding{
			ID:             "cluster_memory_imbalance",
			Severity:       sev,
			Category:       "Distributed Memory",
			Title:          title,
			Metric:         fmt.Sprintf("+%.1f%% VRAM spread (%s on Rank %d)", im.PeakVRAMImbalancePct, analyze.FormatBytes(im.PeakVRAMSpreadBytes), im.PeakVRAMMaxRank),
			Summary:        fmt.Sprintf("Rank %d consumes %s more peak VRAM than Rank %d, constraining cluster-wide maximum batch size.", im.PeakVRAMMaxRank, analyze.FormatBytes(im.PeakVRAMSpreadBytes), im.PeakVRAMMinRank),
			Evidence:       ev,
			Recommendation: rec,
		})
	}

	// 4. Low Cluster-Wide Comm-Compute Overlap
	if im.HasComm && im.ClusterCommOverlapPct < 60.0 {
		var maxCommPct float64
		for _, r := range cr.Ranks {
			if r.CommPct > maxCommPct {
				maxCommPct = r.CommPct
			}
		}
		if maxCommPct >= 5.0 {
			sev := analyze.SeverityWarn
			if im.ClusterCommOverlapPct < 25.0 {
				sev = analyze.SeverityCritical
			}
			var ev []string
			for i := 0; i < len(cr.Collectives) && i < 3; i++ {
				c := cr.Collectives[i]
				ev = append(ev, fmt.Sprintf("%s (%s): min %.2f ms (Rank %d) .. max %.2f ms (Rank %d), wasted wait %.2f ms",
					cleanCollectiveDisplayName(c.Name), c.Family, c.MinTotalUs/1000.0, c.MinRank, c.MaxTotalUs/1000.0, c.MaxRank, c.WastedWaitUs/1000.0))
			}
			findings = append(findings, analyze.Finding{
				ID:             "cluster_low_comm_overlap",
				Severity:       sev,
				Category:       "Collective Overlap",
				Title:          "Low Cluster-Wide Comm-Compute Overlap",
				Metric:         fmt.Sprintf("%.1f%% mean overlap across %d ranks", im.ClusterCommOverlapPct, cr.WorldSize),
				Summary:        "NCCL/RCCL collective kernels are largely exposed rather than hidden behind backward/forward compute.",
				Evidence:       ev,
				Recommendation: "Tune DDP bucket_cap_mb or FSDP backward_prefetch=BACKWARD_PRE, launch collectives asynchronously on dedicated NCCL streams, and remove unnecessary barriers between compute and communication.",
			})
		}
	}

	// 5. Healthy balanced cluster callout if no CRITICAL/WARN findings fired.
	hasProblem := false
	for _, f := range findings {
		if f.Severity == analyze.SeverityCritical || f.Severity == analyze.SeverityWarn {
			hasProblem = true
			break
		}
	}
	if !hasProblem {
		findings = append(findings, analyze.Finding{
			ID:             "cluster_balanced",
			Severity:       analyze.SeverityInfo,
			Category:       "Cluster Health",
			Title:          "Well-Balanced Multi-Rank Distributed Execution",
			Metric:         fmt.Sprintf("%d ranks, %.1f%% mean GPU active, %.1f%% compute skew", cr.WorldSize, im.ClusterActiveGPUPct, im.ComputeSkewPct),
			Summary:        "No persistent straggler ranks, rotating step imbalances, or Rank-0 memory hotspots detected across the cluster.",
			Recommendation: "Focus next optimizations on per-rank single-GPU efficiency (Tensor Core occupancy, kernel fusion, FP8/BF16 mixed precision).",
		})
	}

	sevRank := map[analyze.Severity]int{analyze.SeverityCritical: 0, analyze.SeverityWarn: 1, analyze.SeverityInfo: 2}
	sort.SliceStable(findings, func(i, j int) bool {
		return sevRank[findings[i].Severity] < sevRank[findings[j].Severity]
	})
	return findings
}

func sanitizeFloat(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return v
}

func safeRatio(num, denom float64) float64 {
	if denom <= 0 || math.IsNaN(num) || math.IsInf(num, 0) || math.IsNaN(denom) || math.IsInf(denom, 0) {
		// P1-3: Never return misleading 1.0 (1.00x) when denominator is 0!
		return 0
	}
	return sanitizeFloat(num / denom)
}

func skewPercent(minV, maxV float64) float64 {
	if maxV <= minV || math.IsNaN(minV) || math.IsNaN(maxV) || math.IsInf(minV, 0) || math.IsInf(maxV, 0) {
		return 0
	}
	if minV <= 0 {
		return 100.0
	}
	return sanitizeFloat(((maxV - minV) / minV) * 100.0)
}

func medianSorted(sorted []float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) / 2.0
}

func cvPercent(vals []float64) float64 {
	if len(vals) < 2 {
		return 0
	}
	var sum float64
	for _, v := range vals {
		sum += v
	}
	mean := sum / float64(len(vals))
	if mean <= 0 {
		return 0
	}
	var varSum float64
	for _, v := range vals {
		d := v - mean
		varSum += d * d
	}
	return sanitizeFloat(math.Sqrt(varSum/float64(len(vals))) / mean * 100.0)
}

// isNonTraceDirFileErr reports whether a parse error during directory scanning indicates
// a sibling non-trace JSON file (policy.json, numeric array [1,2,3], etc.) rather than I/O or limit errors.
func isNonTraceDirFileErr(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, `missing required "traceEvents"`) ||
		strings.Contains(msg, `expected event object '{'`) ||
		strings.Contains(msg, `trace must start with '{' or '['`)
}
