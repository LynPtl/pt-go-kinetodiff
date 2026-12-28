package analyze

import (
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/correlate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

// StepStat summarizes performance and GPU utilization for one ProfilerStep#* iteration.
type StepStat struct {
	Name         string  `json:"name"`
	StepNumber   int     `json:"step_number"`
	HostStartUs  float64 `json:"host_start_us"`
	HostDurUs    float64 `json:"host_dur_us"`
	GPUStartUs   float64 `json:"gpu_start_us,omitempty"`
	GPUDurUs     float64 `json:"gpu_dur_us,omitempty"`
	EffectiveUs  float64 `json:"effective_us"`
	GPUActiveUs  float64 `json:"gpu_active_us"`
	GPUActivePct float64 `json:"gpu_active_pct"`
	ComputeUs    float64 `json:"compute_us"`
	ComputePct   float64 `json:"compute_pct"`
	IdleUs       float64 `json:"idle_us"`
	IdlePct      float64 `json:"idle_pct"`
	SyncStallUs  float64 `json:"sync_stall_us"`
	KernelCount  int     `json:"kernel_count"`
}

// StepSummary aggregates per-step durations and step-to-step variance (jitter).
type StepSummary struct {
	HasSteps    bool       `json:"has_steps"`
	StepCount   int        `json:"step_count"`
	MeanStepUs  float64    `json:"mean_step_us"`
	MinStepUs   float64    `json:"min_step_us"`
	P50StepUs   float64    `json:"p50_step_us"`
	P95StepUs   float64    `json:"p95_step_us"`
	MaxStepUs   float64    `json:"max_step_us"`
	StdDevUs    float64    `json:"std_dev_us"`
	JitterCVPct float64    `json:"jitter_cv_pct"` // coefficient of variation: stddev / mean * 100
	Steps       []StepStat `json:"steps,omitempty"`
}

// buildStepSummary extracts ProfilerStep#* host & GPU spans and computes exact per-step
// sweep-line GPU efficiency and step-to-step jitter.
func buildStepSummary(tr *trace.Trace, idx *correlate.Index, allGPUIntervals, compIntervals []Interval) StepSummary {
	type rawStep struct {
		name      string
		num       int
		hasHost   bool
		hostStart float64
		hostDur   float64
		hasGPU    bool
		gpuStart  float64
		gpuDur    float64
	}

	stepMap := make(map[string]*rawStep, 16)
	events := tr.Events

	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete || ev.Dur <= 0 {
			continue
		}
		if ev.Kind != trace.KindUserAnnotation && ev.Kind != trace.KindGPUUserAnnotation {
			continue
		}
		name := tr.EventName(*ev)
		if !strings.HasPrefix(name, "ProfilerStep#") {
			continue
		}
		rs, ok := stepMap[name]
		if !ok {
			num := parseStepNumber(name)
			rs = &rawStep{name: name, num: num}
			stepMap[name] = rs
		}
		if ev.Kind == trace.KindGPUUserAnnotation {
			if !rs.hasGPU || ev.Dur > rs.gpuDur {
				rs.hasGPU = true
				rs.gpuStart = ev.TS
				rs.gpuDur = ev.Dur
			}
		} else {
			if !rs.hasHost || ev.Dur > rs.hostDur {
				rs.hasHost = true
				rs.hostStart = ev.TS
				rs.hostDur = ev.Dur
			}
		}
	}

	if len(stepMap) == 0 {
		return StepSummary{}
	}

	// Sort GPU events by TS for fast per-step kernel counts.
	gpuTS := make([]float64, 0, len(events)/4)
	for i := range events {
		ev := &events[i]
		if ev.Phase == trace.PhaseComplete && ev.Kind.IsGPU() && ev.Dur > 0 {
			gpuTS = append(gpuTS, ev.TS)
		}
	}
	sort.Float64s(gpuTS)

	// Build merged host sync intervals for per-step sync stall estimate.
	syncRaw := make([]Interval, 0, len(idx.SyncEvents))
	for _, sIdx := range idx.SyncEvents {
		sev := &events[sIdx]
		if sev.Dur > 0 {
			syncRaw = append(syncRaw, Interval{Start: sev.TS, End: sev.End()})
		}
	}
	syncMerged := MergeIntervals(syncRaw)

	raws := make([]*rawStep, 0, len(stepMap))
	for _, rs := range stepMap {
		raws = append(raws, rs)
	}
	sort.Slice(raws, func(i, j int) bool {
		if raws[i].num != raws[j].num {
			return raws[i].num < raws[j].num
		}
		return raws[i].name < raws[j].name
	})

	steps := make([]StepStat, 0, len(raws))
	durs := make([]float64, 0, len(raws))
	var sum float64

	for _, rs := range raws {
		winStart := rs.hostStart
		winDur := rs.hostDur
		if rs.hasGPU {
			winStart = rs.gpuStart
			winDur = rs.gpuDur
		}
		winEnd := winStart + winDur

		activeUs := intersectSingleWindow(allGPUIntervals, winStart, winEnd)
		compUs := intersectSingleWindow(compIntervals, winStart, winEnd)
		idleUs := winDur - activeUs
		if idleUs < 0 {
			idleUs = 0
		}
		syncStallUs := syncOverlapInWindow(allGPUIntervals, syncMerged, winStart, winEnd)

		lo := sort.SearchFloat64s(gpuTS, winStart)
		hi := sort.SearchFloat64s(gpuTS, winEnd)
		kCount := hi - lo
		if kCount < 0 {
			kCount = 0
		}

		st := StepStat{
			Name:         rs.name,
			StepNumber:   rs.num,
			HostStartUs:  rs.hostStart,
			HostDurUs:    rs.hostDur,
			GPUStartUs:   rs.gpuStart,
			GPUDurUs:     rs.gpuDur,
			EffectiveUs:  winDur,
			GPUActiveUs:  activeUs,
			GPUActivePct: pct(activeUs, winDur),
			ComputeUs:    compUs,
			ComputePct:   pct(compUs, winDur),
			IdleUs:       idleUs,
			IdlePct:      pct(idleUs, winDur),
			SyncStallUs:  syncStallUs,
			KernelCount:  kCount,
		}
		steps = append(steps, st)
		durs = append(durs, winDur)
		sum += winDur
	}

	sortedDurs := make([]float64, len(durs))
	copy(sortedDurs, durs)
	sort.Float64s(sortedDurs)

	mean := sum / float64(len(durs))
	var varSum float64
	for _, d := range durs {
		diff := d - mean
		varSum += diff * diff
	}
	stdDev := math.Sqrt(varSum / float64(len(durs)))
	cvPct := 0.0
	if mean > 0 {
		cvPct = (stdDev / mean) * 100.0
	}

	return StepSummary{
		HasSteps:    true,
		StepCount:   len(steps),
		MeanStepUs:  mean,
		MinStepUs:   sortedDurs[0],
		P50StepUs:   percentile(sortedDurs, 0.50),
		P95StepUs:   percentile(sortedDurs, 0.95),
		MaxStepUs:   sortedDurs[len(sortedDurs)-1],
		StdDevUs:    stdDev,
		JitterCVPct: cvPct,
		Steps:       steps,
	}
}

func parseStepNumber(name string) int {
	after, ok := strings.CutPrefix(name, "ProfilerStep#")
	if !ok {
		return 0
	}
	// Strip any trailing suffix like " (forward)" if present.
	for i := 0; i < len(after); i++ {
		if after[i] < '0' || after[i] > '9' {
			after = after[:i]
			break
		}
	}
	n, err := strconv.Atoi(after)
	if err != nil {
		return 0
	}
	return n
}

// intersectSingleWindow computes exact overlap of sorted disjoint intervals with [winStart, winEnd) in O(log N + K).
func intersectSingleWindow(sorted []Interval, winStart, winEnd float64) float64 {
	if len(sorted) == 0 || winEnd <= winStart {
		return 0
	}
	idx := sort.Search(len(sorted), func(i int) bool {
		return sorted[i].End > winStart
	})
	var total float64
	for i := idx; i < len(sorted) && sorted[i].Start < winEnd; i++ {
		lo := sorted[i].Start
		if winStart > lo {
			lo = winStart
		}
		hi := sorted[i].End
		if winEnd < hi {
			hi = winEnd
		}
		if hi > lo {
			total += hi - lo
		}
	}
	return total
}

// syncOverlapInWindow computes exact overlap of idle gaps in [winStart, winEnd) with syncMerged in O(log N + K).
func syncOverlapInWindow(active, syncMerged []Interval, winStart, winEnd float64) float64 {
	if len(syncMerged) == 0 || winEnd <= winStart {
		return 0
	}
	sIdx := sort.Search(len(syncMerged), func(i int) bool {
		return syncMerged[i].End > winStart
	})
	if sIdx >= len(syncMerged) || syncMerged[sIdx].Start >= winEnd {
		return 0
	}
	// Slice active intervals overlapping [winStart, winEnd) and subtract locally.
	aLo := sort.Search(len(active), func(i int) bool { return active[i].End > winStart })
	aHi := aLo
	for aHi < len(active) && active[aHi].Start < winEnd {
		aHi++
	}
	sHi := sIdx
	for sHi < len(syncMerged) && syncMerged[sHi].Start < winEnd {
		sHi++
	}
	idleLocal := SubtractIntervals([]Interval{{Start: winStart, End: winEnd}}, active[aLo:aHi])
	return IntersectDuration(idleLocal, syncMerged[sIdx:sHi])
}
