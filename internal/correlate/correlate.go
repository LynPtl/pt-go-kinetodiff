package correlate

import (
	"math"
	"sort"

	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

// Stats summarizes correlation and attribution coverage across a trace.
type Stats struct {
	TotalGPUEvents         int     `json:"total_gpu_events"`
	CorrelatedGPUEvents    int     `json:"correlated_gpu_events"`
	AttributedGPUEvents    int     `json:"attributed_gpu_events"`
	ExternalIDFallbacks    int     `json:"external_id_fallbacks"`
	FlowFallbacks          int     `json:"flow_fallbacks"`
	TotalSyncEvents        int     `json:"total_sync_events"`
	AttributedSyncEvents   int     `json:"attributed_sync_events"`
	NegativeClockSkewCount int     `json:"negative_clock_skew_count"`
	MeanLaunchLatencyUs    float64 `json:"mean_launch_latency_us"`
	P50LaunchLatencyUs     float64 `json:"p50_launch_latency_us"`
	P95LaunchLatencyUs     float64 `json:"p95_launch_latency_us"`
	P99LaunchLatencyUs     float64 `json:"p99_launch_latency_us"`
}

// Index holds reconstructed host call trees and CUPTI host-to-device links.
type Index struct {
	Trace           *trace.Trace
	ParentIdx       []int32 // host parent event index, -1 if none
	OwnerCPUOp      []int32 // owning cpu_op (or annotation/python fallback), -1 if none
	RuntimeOfGPU    []int32 // linked cuda_runtime/driver index for GPU events, -1 if none
	LaunchLatencyUs []float64
	SelfTimeUs      []float64
	SyncEvents      []int32
	ThreadSpans     map[trace.PIDTID][]int32
	Stats           Stats
}

// Build constructs the CPU containment tree and CUPTI correlation index for tr.
func Build(tr *trace.Trace) *Index {
	n := len(tr.Events)
	idx := &Index{
		Trace:           tr,
		ParentIdx:       make([]int32, n),
		OwnerCPUOp:      make([]int32, n),
		RuntimeOfGPU:    make([]int32, n),
		LaunchLatencyUs: make([]float64, n),
		SelfTimeUs:      make([]float64, n),
		ThreadSpans:     make(map[trace.PIDTID][]int32, 16),
	}
	for i := 0; i < n; i++ {
		idx.ParentIdx[i] = -1
		idx.OwnerCPUOp[i] = -1
		idx.RuntimeOfGPU[i] = -1
		idx.LaunchLatencyUs[i] = math.NaN()
	}

	// Step 1: Bucket host spans by (PID, TID) and index correlation / external IDs.
	corrToRuntime := make(map[int64]int32, n/4)
	extToCPUOp := make(map[int64]int32, n/4)

	for i := range tr.Events {
		ev := &tr.Events[i]
		if ev.Phase != trace.PhaseComplete {
			continue
		}
		if ev.Kind.IsHostSpan() {
			key := trace.PIDTID{PID: ev.PID, TID: ev.TID}
			idx.ThreadSpans[key] = append(idx.ThreadSpans[key], int32(i))
		}
		if ev.Kind == trace.KindCUDARuntime || ev.Kind == trace.KindCUDADriver {
			if ev.HasCorrelation() {
				corrToRuntime[ev.Correlation] = int32(i)
			}
			if ev.IsSync() {
				idx.SyncEvents = append(idx.SyncEvents, int32(i))
			}
		}
	}

	// Step 2: Reconstruct per-thread CPU containment tree via sweep-line stack.
	events := tr.Events
	for _, spans := range idx.ThreadSpans {
		sort.Slice(spans, func(a, b int) bool {
			ea := &events[spans[a]]
			eb := &events[spans[b]]
			if ea.TS != eb.TS {
				return ea.TS < eb.TS
			}
			if ea.Dur != eb.Dur {
				return ea.Dur > eb.Dur // enclosing span first
			}
			pa := kindNestPriority(ea.Kind)
			pb := kindNestPriority(eb.Kind)
			if pa != pb {
				return pa < pb
			}
			return spans[a] < spans[b]
		})

		stack := make([]int32, 0, 32)
		childSum := make(map[int32]float64, len(spans)/2)

		for _, evIdx := range spans {
			ev := &events[evIdx]

			// Pop closed spans. Adjacent spans (top.End == ev.TS) do not nest.
			for len(stack) > 0 {
				topIdx := stack[len(stack)-1]
				top := &events[topIdx]
				topEnd := top.End()
				if topEnd < ev.TS-1e-9 || (math.Abs(topEnd-ev.TS) <= 1e-9 && (ev.Dur > 0 || top.Dur > 0)) {
					stack = stack[:len(stack)-1]
				} else {
					break
				}
			}

			if len(stack) > 0 {
				parent := stack[len(stack)-1]
				idx.ParentIdx[evIdx] = parent
				// Clamp overlap to parent bounds before subtracting from parent's self time.
				childEnd := ev.End()
				if pEnd := events[parent].End(); childEnd > pEnd {
					childEnd = pEnd
				}
				if childEnd > ev.TS {
					childSum[parent] += childEnd - ev.TS
				}
			}

			// Determine nearest owning cpu_op (or annotation/python fallback).
			if ev.Kind == trace.KindCPUOp {
				idx.OwnerCPUOp[evIdx] = evIdx
				// Leaf-most cpu_op overwrites extToCPUOp because children are visited after parents.
				if ev.HasExternalID() {
					extToCPUOp[ev.ExternalID] = evIdx
				}
			} else {
				owner := int32(-1)
				fallback := int32(-1)
				for s := len(stack) - 1; s >= 0; s-- {
					cand := stack[s]
					ck := events[cand].Kind
					if ck == trace.KindCPUOp {
						owner = cand
						break
					}
					if fallback < 0 && (ck == trace.KindUserAnnotation || ck == trace.KindPythonFunc) {
						fallback = cand
					}
				}
				if owner >= 0 {
					idx.OwnerCPUOp[evIdx] = owner
				} else {
					idx.OwnerCPUOp[evIdx] = fallback
				}
			}

			stack = append(stack, evIdx)
		}

		for _, evIdx := range spans {
			self := events[evIdx].Dur - childSum[evIdx]
			if self < 0 {
				self = 0
			}
			idx.SelfTimeUs[evIdx] = self
		}
	}

	// Sort SyncEvents by timestamp for fast sweep-line overlap with GPU idle gaps.
	sort.Slice(idx.SyncEvents, func(a, b int) bool {
		return events[idx.SyncEvents[a]].TS < events[idx.SyncEvents[b]].TS
	})
	idx.Stats.TotalSyncEvents = len(idx.SyncEvents)
	for _, sIdx := range idx.SyncEvents {
		if idx.OwnerCPUOp[sIdx] >= 0 {
			idx.Stats.AttributedSyncEvents++
		}
	}

	// Step 3: Build ac2g flow fallback maps (if present) and link GPU events -> runtime API -> owning CPU op.
	flowToRuntime := buildFlowToRuntime(tr, idx)
	gpuFlowIDs := buildGPUFlowIndex(tr)

	latencies := make([]float64, 0, n/4)
	var latSum float64

	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete || !ev.Kind.IsGPU() {
			continue
		}
		idx.Stats.TotalGPUEvents++

		rtIdx := int32(-1)
		viaFlow := false
		if ev.HasCorrelation() {
			if r, ok := corrToRuntime[ev.Correlation]; ok {
				rtIdx = r
			}
		}
		if rtIdx < 0 && len(flowToRuntime) > 0 {
			// Try matching via ac2g flow finish event at same (PID, TID, TS) or Correlation==Flow.ID.
			if ev.HasCorrelation() {
				if r, ok := flowToRuntime[ev.Correlation]; ok {
					rtIdx = r
					viaFlow = true
				}
			}
			if rtIdx < 0 {
				if fid, ok := lookupGPUFlow(gpuFlowIDs, ev.PID, ev.TID, ev.TS); ok {
					if r, ok2 := flowToRuntime[fid]; ok2 {
						rtIdx = r
						viaFlow = true
					}
				}
			}
		}

		if rtIdx >= 0 {
			idx.RuntimeOfGPU[i] = rtIdx
			idx.Stats.CorrelatedGPUEvents++
			if viaFlow {
				idx.Stats.FlowFallbacks++
			}

			lat := ev.TS - events[rtIdx].TS
			idx.LaunchLatencyUs[i] = lat
			if lat < 0 {
				idx.Stats.NegativeClockSkewCount++
			} else {
				latencies = append(latencies, lat)
				latSum += lat
			}

			if owner := idx.OwnerCPUOp[rtIdx]; owner >= 0 {
				idx.OwnerCPUOp[i] = owner
				idx.Stats.AttributedGPUEvents++
				continue
			}
		}

		// Fallback attribution via PyTorch External id.
		if ev.HasExternalID() {
			if opIdx, ok := extToCPUOp[ev.ExternalID]; ok {
				idx.OwnerCPUOp[i] = opIdx
				idx.Stats.AttributedGPUEvents++
				idx.Stats.ExternalIDFallbacks++
			}
		}
	}

	if len(latencies) > 0 {
		sort.Float64s(latencies)
		idx.Stats.MeanLaunchLatencyUs = latSum / float64(len(latencies))
		idx.Stats.P50LaunchLatencyUs = percentileSorted(latencies, 0.50)
		idx.Stats.P95LaunchLatencyUs = percentileSorted(latencies, 0.95)
		idx.Stats.P99LaunchLatencyUs = percentileSorted(latencies, 0.99)
	}

	return idx
}

func kindNestPriority(k trace.EventKind) int {
	switch k {
	case trace.KindUserAnnotation:
		return 0
	case trace.KindPythonFunc:
		return 1
	case trace.KindCPUOp:
		return 2
	case trace.KindCUDARuntime:
		return 3
	case trace.KindCUDADriver:
		return 4
	default:
		return 5
	}
}

// CallPath returns the root-to-leaf call stack names for a host or GPU event.
// If skipRuntime is true, low-level cuda_runtime/driver frames are omitted.
func (idx *Index) CallPath(evIdx int32, skipRuntime bool, maxDepth int) []string {
	if evIdx < 0 || int(evIdx) >= len(idx.Trace.Events) {
		return nil
	}
	cur := evIdx
	if idx.Trace.Events[cur].Kind.IsGPU() {
		if idx.OwnerCPUOp[cur] >= 0 {
			cur = idx.OwnerCPUOp[cur]
		} else if idx.RuntimeOfGPU[cur] >= 0 {
			cur = idx.RuntimeOfGPU[cur]
		} else {
			return nil
		}
	}

	rev := make([]string, 0, 16)
	seen := 0
	for cur >= 0 && seen < 128 {
		seen++
		ev := idx.Trace.Events[cur]
		if !skipRuntime || (ev.Kind != trace.KindCUDARuntime && ev.Kind != trace.KindCUDADriver) {
			name := idx.Trace.EventName(ev)
			if name != "" {
				rev = append(rev, name)
			}
		}
		cur = idx.ParentIdx[cur]
	}

	// Reverse to root -> leaf.
	for i, j := 0, len(rev)-1; i < j; i, j = i+1, j-1 {
		rev[i], rev[j] = rev[j], rev[i]
	}
	if maxDepth > 0 && len(rev) > maxDepth {
		rev = rev[len(rev)-maxDepth:]
	}
	return rev
}

// ActiveCPUOpAt returns the deepest host span (preferring cpu_op) active on (pid, tid) at ts.
// If pid/tid has no spans, falls back to searching all host threads.
func (idx *Index) ActiveCPUOpAt(pid, tid int64, ts float64) int32 {
	if op := idx.findActiveInSpans(idx.ThreadSpans[trace.PIDTID{PID: pid, TID: tid}], ts); op >= 0 {
		return op
	}
	// Fallback: memory events sometimes carry device PID or main thread TID mismatch.
	for _, spans := range idx.ThreadSpans {
		if op := idx.findActiveInSpans(spans, ts); op >= 0 {
			return op
		}
	}
	return -1
}

func (idx *Index) findActiveInSpans(spans []int32, ts float64) int32 {
	if len(spans) == 0 {
		return -1
	}
	events := idx.Trace.Events
	// Binary search first index with TS > ts.
	hi := sort.Search(len(spans), func(i int) bool {
		return events[spans[i]].TS > ts
	})
	bestCPUOp := int32(-1)
	bestFallback := int32(-1)
	// Walk backward through spans starting at or before ts.
	// Limit scan window for long threads, checking enclosing spans.
	scanned := 0
	for i := hi - 1; i >= 0 && scanned < 2048; i-- {
		scanned++
		evIdx := spans[i]
		ev := &events[evIdx]
		if ev.End() < ts {
			continue
		}
		if ev.Kind == trace.KindCPUOp {
			bestCPUOp = evIdx
			break
		}
		if bestFallback < 0 && (ev.Kind == trace.KindUserAnnotation || ev.Kind == trace.KindPythonFunc) {
			bestFallback = evIdx
		}
	}
	if bestCPUOp >= 0 {
		return bestCPUOp
	}
	return bestFallback
}

func percentileSorted(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 {
		return sorted[0]
	}
	pos := p * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

type gpuFlowPoint struct {
	ts float64
	id int64
}

func buildFlowToRuntime(tr *trace.Trace, idx *Index) map[int64]int32 {
	if len(tr.Flows) == 0 {
		return nil
	}
	out := make(map[int64]int32, len(tr.Flows)/2)
	events := tr.Events
	for _, fl := range tr.Flows {
		if fl.Phase != trace.PhaseFlowStart {
			continue
		}
		spans := idx.ThreadSpans[trace.PIDTID{PID: fl.PID, TID: fl.TID}]
		if len(spans) == 0 {
			continue
		}
		hi := sort.Search(len(spans), func(i int) bool {
			return events[spans[i]].TS > fl.TS+1e-3
		})
		for i := hi - 1; i >= 0 && hi-i <= 64; i-- {
			evIdx := spans[i]
			ev := &events[evIdx]
			if ev.End() < fl.TS-1e-3 {
				continue
			}
			if ev.Kind == trace.KindCUDARuntime || ev.Kind == trace.KindCUDADriver {
				out[fl.ID] = evIdx
				break
			}
		}
	}
	return out
}

func buildGPUFlowIndex(tr *trace.Trace) map[trace.PIDTID][]gpuFlowPoint {
	if len(tr.Flows) == 0 {
		return nil
	}
	m := make(map[trace.PIDTID][]gpuFlowPoint, 8)
	for _, fl := range tr.Flows {
		if fl.Phase != trace.PhaseFlowEnd {
			continue
		}
		k := trace.PIDTID{PID: fl.PID, TID: fl.TID}
		m[k] = append(m[k], gpuFlowPoint{ts: fl.TS, id: fl.ID})
	}
	for _, pts := range m {
		sort.Slice(pts, func(i, j int) bool { return pts[i].ts < pts[j].ts })
	}
	return m
}

func lookupGPUFlow(idx map[trace.PIDTID][]gpuFlowPoint, pid, tid int64, ts float64) (int64, bool) {
	pts := idx[trace.PIDTID{PID: pid, TID: tid}]
	if len(pts) == 0 {
		return 0, false
	}
	pos := sort.Search(len(pts), func(i int) bool { return pts[i].ts >= ts-1.0 })
	if pos < len(pts) && math.Abs(pts[pos].ts-ts) <= 1.0 {
		return pts[pos].id, true
	}
	return 0, false
}
