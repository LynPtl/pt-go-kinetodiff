package analyze

import (
	"cmp"
	"math"
	"slices"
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

type rawStep struct {
	name          string
	num           int
	hasHost       bool
	hostStart     float64
	hostDur       float64
	hasGPU        bool
	gpuStart      float64
	gpuDur        float64
	hasGPUAnnot   bool
	annotGPUStart float64
	annotGPUDur   float64
	hasCorrGPU    bool
	corrGPUStart  float64
	corrGPUEnd    float64
}

func (rs *rawStep) effectiveWindow() (float64, float64) {
	if rs.hasGPU {
		return rs.gpuStart, rs.gpuDur
	}
	return rs.hostStart, rs.hostDur
}

// deviceStepIntervals carries per-device merged GPU active, compute, and classified sync stall
// intervals so multi-GPU ProfilerStep#* breakdowns average per device instead of merging GPUs.
type deviceStepIntervals struct {
	DeviceID         int32
	ActiveIntervals  []Interval
	ComputeIntervals []Interval
	SyncStallGaps    []Interval
}

func extractRawSteps(tr *trace.Trace, idx *correlate.Index) []*rawStep {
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
			if !rs.hasGPUAnnot || ev.Dur > rs.annotGPUDur {
				rs.hasGPUAnnot = true
				rs.annotGPUStart = ev.TS
				rs.annotGPUDur = ev.Dur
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
		return nil
	}

	raws := make([]*rawStep, 0, len(stepMap))
	for _, rs := range stepMap {
		raws = append(raws, rs)
	}
	slices.SortFunc(raws, func(a, b *rawStep) int {
		if c := cmp.Compare(a.num, b.num); c != 0 {
			return c
		}
		return cmp.Compare(a.name, b.name)
	})

	// Correlate GPU events to each ProfilerStep#N via host runtime launch timestamp (matching
	// Meta HTA iteration assignment). PyTorch 2.11 DDP/FSDP gpu_user_annotation spans can start
	// after the entire forward pass (at loss/backward), so deriving each step's GPU window from
	// [min_gpu_ts_in_step, max_gpu_end_in_step] captures the complete forward + backward + optimizer pass.
	if idx != nil {
		hostSteps := make([]int, 0, len(raws))
		for i, rs := range raws {
			if rs.hasHost {
				hostSteps = append(hostSteps, i)
			}
		}
		if len(hostSteps) > 0 {
			slices.SortFunc(hostSteps, func(a, b int) int {
				if c := cmp.Compare(raws[a].hostStart, raws[b].hostStart); c != 0 {
					return c
				}
				return cmp.Compare(raws[b].hostDur, raws[a].hostDur)
			})
			for i := range events {
				ev := &events[i]
				if ev.Phase != trace.PhaseComplete || !ev.Kind.IsGPU() || ev.Dur <= 0 {
					continue
				}
				rtIdx := idx.RuntimeOfGPU[i]
				if rtIdx < 0 {
					continue
				}
				rtTS := events[rtIdx].TS
				pos := sort.Search(len(hostSteps), func(k int) bool {
					return raws[hostSteps[k]].hostStart > rtTS
				}) - 1
				for k := pos; k >= 0; k-- {
					rs := raws[hostSteps[k]]
					if rtTS <= rs.hostStart+rs.hostDur {
						if !rs.hasCorrGPU {
							rs.hasCorrGPU = true
							rs.corrGPUStart = ev.TS
							rs.corrGPUEnd = ev.End()
						} else {
							if ev.TS < rs.corrGPUStart {
								rs.corrGPUStart = ev.TS
							}
							if end := ev.End(); end > rs.corrGPUEnd {
								rs.corrGPUEnd = end
							}
						}
						break
					}
					if rs.hostStart+rs.hostDur < rtTS-1e6 {
						break
					}
				}
			}
		}
	}

	for _, rs := range raws {
		if rs.hasCorrGPU && rs.corrGPUEnd > rs.corrGPUStart {
			rs.hasGPU = true
			rs.gpuStart = rs.corrGPUStart
			rs.gpuDur = rs.corrGPUEnd - rs.corrGPUStart
		} else if rs.hasGPUAnnot {
			rs.hasGPU = true
			rs.gpuStart = rs.annotGPUStart
			rs.gpuDur = rs.annotGPUDur
		}
	}
	return raws
}

// buildStepSummary extracts ProfilerStep#* host & GPU spans and computes exact per-device
// averaged sweep-line GPU efficiency, consistent sync stall, and step-to-step jitter.
func buildStepSummary(tr *trace.Trace, raws []*rawStep, devData []deviceStepIntervals, gpuIncluded []bool, skipWarmup int) StepSummary {
	if len(raws) == 0 {
		return StepSummary{}
	}
	if skipWarmup > 0 {
		if skipWarmup >= len(raws) {
			skipWarmup = len(raws) - 1
		}
		raws = raws[skipWarmup:]
	}

	events := tr.Events
	// Sort included GPU events by TS for fast per-step kernel counts (P1-10: respect gpuIncluded!).
	gpuTS := make([]float64, 0, len(events)/4)
	for i := range events {
		ev := &events[i]
		if ev.Phase == trace.PhaseComplete && ev.Kind.IsGPU() && ev.Dur > 0 {
			if len(gpuIncluded) > 0 && !gpuIncluded[i] {
				continue
			}
			gpuTS = append(gpuTS, ev.TS)
		}
	}
	slices.Sort(gpuTS)

	steps := make([]StepStat, 0, len(raws))
	durs := make([]float64, 0, len(raws))
	var sum float64
	numDevs := float64(len(devData))

	for _, rs := range raws {
		winStart, winDur := rs.effectiveWindow()
		winEnd := winStart + winDur

		var activeUs, compUs, syncStallUs, idleUs float64
		if numDevs > 0 {
			var activeSum, compSum, syncSum float64
			for _, d := range devData {
				activeSum += intersectSingleWindow(d.ActiveIntervals, winStart, winEnd)
				compSum += intersectSingleWindow(d.ComputeIntervals, winStart, winEnd)
				syncSum += intersectSingleWindow(d.SyncStallGaps, winStart, winEnd)
			}
			activeUs = activeSum / numDevs
			compUs = compSum / numDevs
			syncStallUs = syncSum / numDevs
			idleUs = winDur - activeUs
			if idleUs < 0 {
				idleUs = 0
			}
		}

		lo := sort.SearchFloat64s(gpuTS, winStart)
		hi := sort.SearchFloat64s(gpuTS, winEnd)
		kCount := hi - lo
		if kCount < 0 {
			kCount = 0
		}

		st := StepStat{
			Name:         rs.name,
			StepNumber:   rs.num,
			HostStartUs:  sanitizeFloat(rs.hostStart),
			HostDurUs:    sanitizeFloat(rs.hostDur),
			GPUStartUs:   sanitizeFloat(rs.gpuStart),
			GPUDurUs:     sanitizeFloat(rs.gpuDur),
			EffectiveUs:  sanitizeFloat(winDur),
			GPUActiveUs:  sanitizeFloat(activeUs),
			GPUActivePct: pct(activeUs, winDur),
			ComputeUs:    sanitizeFloat(compUs),
			ComputePct:   pct(compUs, winDur),
			IdleUs:       sanitizeFloat(idleUs),
			IdlePct:      pct(idleUs, winDur),
			SyncStallUs:  sanitizeFloat(syncStallUs),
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
		cvPct = sanitizeFloat((stdDev / mean) * 100.0)
	}

	return StepSummary{
		HasSteps:    true,
		StepCount:   len(steps),
		MeanStepUs:  sanitizeFloat(mean),
		MinStepUs:   sanitizeFloat(sortedDurs[0]),
		P50StepUs:   percentile(sortedDurs, 0.50),
		P95StepUs:   percentile(sortedDurs, 0.95),
		MaxStepUs:   sanitizeFloat(sortedDurs[len(sortedDurs)-1]),
		StdDevUs:    sanitizeFloat(stdDev),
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
