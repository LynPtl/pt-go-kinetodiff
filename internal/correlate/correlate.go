package correlate

import (
	"cmp"
	"math"
	"slices"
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
	DeviceHostPID   map[int32]int64 // inferred GPU device -> primary host PID mapping (for multi-rank/multi-GPU scoping)
	Stats           Stats

	// Deterministic sorted keys & prefix-max-end arrays for exact O(log N + depth) ActiveCPUOpAt.
	sortedThreadKeys []trace.PIDTID
	threadPrefixMax  map[trace.PIDTID][]float64
}

type pidExtKey struct {
	pid   int64
	extID int64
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
		DeviceHostPID:   make(map[int32]int64, 4),
		threadPrefixMax: make(map[trace.PIDTID][]float64, 16),
	}
	for i := 0; i < n; i++ {
		idx.ParentIdx[i] = -1
		idx.OwnerCPUOp[i] = -1
		idx.RuntimeOfGPU[i] = -1
		idx.LaunchLatencyUs[i] = math.NaN()
	}

	// Step 1: Bucket host spans by (PID, TID) and index correlation candidates / external IDs.
	// Store the first runtime index inline in corrFirst (zero slice allocations for the 99.99% unique case)
	// and spill to corrMulti only when a correlation ID collides (e.g., merged multi-rank traces).
	corrFirst := make(map[int64]int32, n/4)
	var corrMulti map[int64][]int32
	// Lazily build External ID maps ONLY if an unattributed GPU event needs fallback (P1-1).
	var extByPID map[pidExtKey]int32
	var extFirst map[int64]int32
	var extMulti map[int64][]int32
	extBuilt := false

	hostPIDSet := make(map[int64]struct{}, 4)
	gpuDevSet := make(map[int32]struct{}, 4)
	devHostVotes := make(map[int32]map[int64]int, 4)
	addDevVote := func(dev int32, hostPID int64) {
		m, ok := devHostVotes[dev]
		if !ok {
			m = make(map[int64]int, 2)
			devHostVotes[dev] = m
		}
		m[hostPID]++
	}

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
			hostPIDSet[ev.PID] = struct{}{}
			if ev.HasCorrelation() {
				c := ev.Correlation
				if prev, exists := corrFirst[c]; !exists {
					corrFirst[c] = int32(i)
				} else {
					if corrMulti == nil {
						corrMulti = make(map[int64][]int32, 64)
					}
					if len(corrMulti[c]) == 0 {
						corrMulti[c] = []int32{prev, int32(i)}
					} else {
						corrMulti[c] = append(corrMulti[c], int32(i))
					}
				}
			}
			if ev.HasDevice() {
				addDevVote(ev.Device, ev.PID)
			}
			if ev.IsSync() {
				idx.SyncEvents = append(idx.SyncEvents, int32(i))
			}
		}
		if ev.Kind.IsGPU() {
			dev := ev.Device
			if !ev.HasDevice() {
				dev = 0
			}
			gpuDevSet[dev] = struct{}{}
		}
	}

	// Deterministic sorted thread keys.
	idx.sortedThreadKeys = make([]trace.PIDTID, 0, len(idx.ThreadSpans))
	for k := range idx.ThreadSpans {
		idx.sortedThreadKeys = append(idx.sortedThreadKeys, k)
	}
	sort.Slice(idx.sortedThreadKeys, func(i, j int) bool {
		if idx.sortedThreadKeys[i].PID != idx.sortedThreadKeys[j].PID {
			return idx.sortedThreadKeys[i].PID < idx.sortedThreadKeys[j].PID
		}
		return idx.sortedThreadKeys[i].TID < idx.sortedThreadKeys[j].TID
	})

	// Step 2: Reconstruct per-thread CPU containment tree via sweep-line stack
	// using L1-resident stack slots for exact child interval union (zero map allocs).
	type stackEntry struct {
		evIdx        int32
		childSum     float64
		lastChildEnd float64
		hasChild     bool
	}
	events := tr.Events
	stack := make([]stackEntry, 0, 64)

	for _, key := range idx.sortedThreadKeys {
		spans := idx.ThreadSpans[key]
		cmpSpan := func(a, b int32) int {
			ea := &events[a]
			eb := &events[b]
			if c := cmp.Compare(ea.TS, eb.TS); c != 0 {
				return c
			}
			if c := cmp.Compare(eb.Dur, ea.Dur); c != 0 { // enclosing span first
				return c
			}
			if c := cmp.Compare(kindNestPriority(ea.Kind), kindNestPriority(eb.Kind)); c != 0 {
				return c
			}
			return cmp.Compare(a, b)
		}
		if !slices.IsSortedFunc(spans, cmpSpan) {
			slices.SortFunc(spans, cmpSpan)
		}

		stack = stack[:0]
		prefMax := make([]float64, len(spans))
		runMax := math.Inf(-1)

		popTop := func() {
			top := &stack[len(stack)-1]
			self := events[top.evIdx].Dur - top.childSum
			if self < 0 {
				self = 0
			}
			idx.SelfTimeUs[top.evIdx] = self
			stack = stack[:len(stack)-1]
		}

		for si, evIdx := range spans {
			ev := &events[evIdx]
			if end := ev.End(); end > runMax {
				runMax = end
			}
			prefMax[si] = runMax

			// Pop closed spans (or partially overlapping non-enclosing siblings where ev extends past top.End).
			// Adjacent spans (top.End == ev.TS) do not nest.
			// For zero-duration spans at identical timestamps (top.Dur == 0 && ev.Dur == 0),
			// pop top unless top has strictly higher nesting priority (e.g., cpu_op enclosing 0-dur launch).
			evEnd := ev.End()
			for len(stack) > 0 {
				topIdx := stack[len(stack)-1].evIdx
				top := &events[topIdx]
				topEnd := top.End()
				if topEnd < ev.TS-1e-9 {
					popTop()
					continue
				}
				if math.Abs(topEnd-ev.TS) <= 1e-9 {
					if ev.Dur > 0 || top.Dur > 0 {
						popTop()
						continue
					}
					if kindNestPriority(top.Kind) >= kindNestPriority(ev.Kind) {
						popTop()
						continue
					}
				}
				// Non-enclosing overlap: if ev extends meaningfully beyond top.End, top is an overlapping sibling, not a parent.
				if evEnd > topEnd+1e-6 && ev.Dur > 0 {
					popTop()
					continue
				}
				break
			}

			if len(stack) > 0 {
				pSlot := &stack[len(stack)-1]
				parent := pSlot.evIdx
				idx.ParentIdx[evIdx] = parent
				// Compute exact interval union of direct children to prevent double-counting overlapping siblings.
				childStart := ev.TS
				childEnd := ev.End()
				if pStart := events[parent].TS; childStart < pStart {
					childStart = pStart
				}
				if pEnd := events[parent].End(); childEnd > pEnd {
					childEnd = pEnd
				}
				if childEnd > childStart {
					if pSlot.hasChild && childStart < pSlot.lastChildEnd {
						if childEnd > pSlot.lastChildEnd {
							pSlot.childSum += childEnd - pSlot.lastChildEnd
							pSlot.lastChildEnd = childEnd
						}
					} else {
						pSlot.childSum += childEnd - childStart
						pSlot.lastChildEnd = childEnd
						pSlot.hasChild = true
					}
				}
			}

			// Determine nearest owning cpu_op (or annotation/python fallback).
			if ev.Kind == trace.KindCPUOp {
				idx.OwnerCPUOp[evIdx] = evIdx
			} else {
				owner := int32(-1)
				fallback := int32(-1)
				for s := len(stack) - 1; s >= 0; s-- {
					cand := stack[s].evIdx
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

			stack = append(stack, stackEntry{evIdx: evIdx})
		}

		for len(stack) > 0 {
			popTop()
		}

		idx.threadPrefixMax[key] = prefMax
	}

	ensureExtMaps := func() {
		if extBuilt {
			return
		}
		extBuilt = true
		extByPID = make(map[pidExtKey]int32, 64)
		for _, key := range idx.sortedThreadKeys {
			for _, evIdx := range idx.ThreadSpans[key] {
				ev := &events[evIdx]
				if ev.Kind == trace.KindCPUOp && ev.HasExternalID() {
					extByPID[pidExtKey{pid: ev.PID, extID: ev.ExternalID}] = evIdx
				}
			}
		}
		if len(extByPID) == 0 {
			return
		}
		extFirst = make(map[int64]int32, len(extByPID))
		extKeys := make([]pidExtKey, 0, len(extByPID))
		for k := range extByPID {
			extKeys = append(extKeys, k)
		}
		slices.SortFunc(extKeys, func(a, b pidExtKey) int {
			if c := cmp.Compare(a.extID, b.extID); c != 0 {
				return c
			}
			return cmp.Compare(a.pid, b.pid)
		})
		for _, k := range extKeys {
			opIdx := extByPID[k]
			if prev, exists := extFirst[k.extID]; !exists {
				extFirst[k.extID] = opIdx
			} else {
				if extMulti == nil {
					extMulti = make(map[int64][]int32, 64)
				}
				if len(extMulti[k.extID]) == 0 {
					extMulti[k.extID] = []int32{prev, opIdx}
				} else {
					extMulti[k.extID] = append(extMulti[k.extID], opIdx)
				}
			}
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

	// Step 3: Build ac2g flow fallback maps and infer device -> hostPID affinity for multi-rank traces.
	flowToRuntime := buildFlowToRuntime(tr, idx)
	gpuFlowIDs := buildGPUFlowIndex(tr)

	// Vote device -> hostPID from unique (unambiguous) correlations.
	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete || !ev.Kind.IsGPU() || !ev.HasCorrelation() {
			continue
		}
		if corrMulti != nil {
			if _, multi := corrMulti[ev.Correlation]; multi {
				continue
			}
		}
		if rtIdx, ok := corrFirst[ev.Correlation]; ok {
			dev := ev.Device
			if !ev.HasDevice() {
				dev = 0
			}
			addDevVote(dev, events[rtIdx].PID)
		}
	}
	for dev, votes := range devHostVotes {
		var bestPID int64
		bestCnt := -1
		for pid, cnt := range votes {
			if cnt > bestCnt || (cnt == bestCnt && pid < bestPID) {
				bestCnt = cnt
				bestPID = pid
			}
		}
		if bestCnt > 0 {
			idx.DeviceHostPID[dev] = bestPID
		}
	}

	// Build rank-order fallback when distinct host PIDs == distinct GPU devices (common in merged multi-rank traces
	// where every rank starts correlation IDs at 1).
	sortedHostPIDs := make([]int64, 0, len(hostPIDSet))
	for pid := range hostPIDSet {
		sortedHostPIDs = append(sortedHostPIDs, pid)
	}
	sort.Slice(sortedHostPIDs, func(i, j int) bool { return sortedHostPIDs[i] < sortedHostPIDs[j] })
	sortedGPUDevs := make([]int32, 0, len(gpuDevSet))
	for d := range gpuDevSet {
		sortedGPUDevs = append(sortedGPUDevs, d)
	}
	sort.Slice(sortedGPUDevs, func(i, j int) bool { return sortedGPUDevs[i] < sortedGPUDevs[j] })

	pidToRank := make(map[int64]int, len(sortedHostPIDs))
	for r, pid := range sortedHostPIDs {
		pidToRank[pid] = r
	}
	devToRank := make(map[int32]int, len(sortedGPUDevs))
	for r, d := range sortedGPUDevs {
		devToRank[d] = r
	}
	if len(sortedHostPIDs) > 1 && len(sortedHostPIDs) == len(sortedGPUDevs) {
		for r, d := range sortedGPUDevs {
			if _, exists := idx.DeviceHostPID[d]; !exists {
				idx.DeviceHostPID[d] = sortedHostPIDs[r]
			}
		}
	}

	// Track which device claimed each runtime event ONLY when multi-candidate collisions exist
	// (avoids allocating a large map on standard single-rank traces).
	var claimedDevice map[int32]int32
	if corrMulti != nil || len(flowToRuntime) > 0 {
		claimedDevice = make(map[int32]int32, 64)
	}

	pickBestRuntime := func(cands []int32, gpuEv *trace.Event) int32 {
		if len(cands) == 0 {
			return -1
		}
		if len(cands) == 1 {
			return cands[0]
		}
		dev := gpuEv.Device
		if !gpuEv.HasDevice() {
			dev = 0
		}
		preferredHostPID, hasPreferredHost := idx.DeviceHostPID[dev]
		wantRank, hasDevRank := devToRank[dev]
		rankMatchAvail := len(sortedHostPIDs) == len(sortedGPUDevs) && len(sortedGPUDevs) > 1

		best := int32(-1)
		bestTier := 999
		bestDist := math.Inf(1)

		for _, rtIdx := range cands {
			rt := &events[rtIdx]
			lat := gpuEv.TS - rt.TS
			tier := 50

			// Strongest match: exact explicit device match or exact PID match.
			if rt.HasDevice() && gpuEv.HasDevice() && rt.Device == gpuEv.Device {
				tier = 0
			} else if rt.PID == gpuEv.PID {
				tier = 1
			} else if hasPreferredHost && rt.PID == preferredHostPID {
				tier = 2
			} else if rankMatchAvail && hasDevRank && pidToRank[rt.PID] == wantRank {
				tier = 3
			} else {
				tier = 10
			}

			// Penalize candidates already claimed by a different GPU device.
			if claimedDevice != nil {
				if otherDev, claimed := claimedDevice[rtIdx]; claimed && otherDev != dev {
					tier += 20
				}
			}
			// Prefer non-negative launch latency (rt.TS <= gpu.TS) over negative skew.
			if lat < -1e-6 {
				tier += 5
			}
			dist := math.Abs(lat)
			if tier < bestTier || (tier == bestTier && dist < bestDist) {
				bestTier = tier
				bestDist = dist
				best = rtIdx
			}
		}
		return best
	}

	latencies := make([]float64, 0, n/4)
	var latSum float64

	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete || !ev.Kind.IsGPU() {
			continue
		}
		idx.Stats.TotalGPUEvents++
		dev := ev.Device
		if !ev.HasDevice() {
			dev = 0
		}

		rtIdx := int32(-1)
		viaFlow := false
		if ev.HasCorrelation() {
			if corrMulti != nil {
				if cands := corrMulti[ev.Correlation]; len(cands) > 0 {
					rtIdx = pickBestRuntime(cands, ev)
				}
			}
			if rtIdx < 0 {
				if r, ok := corrFirst[ev.Correlation]; ok {
					rtIdx = r
				}
			}
		}
		if rtIdx < 0 && len(flowToRuntime) > 0 {
			// Try matching via ac2g flow finish event at same (PID, TID, TS) or Correlation==Flow.ID.
			if ev.HasCorrelation() {
				if cands := flowToRuntime[ev.Correlation]; len(cands) > 0 {
					rtIdx = pickBestRuntime(cands, ev)
					viaFlow = rtIdx >= 0
				}
			}
			if rtIdx < 0 {
				if fid, ok := lookupGPUFlow(gpuFlowIDs, ev.PID, ev.TID, ev.TS); ok {
					if cands := flowToRuntime[fid]; len(cands) > 0 {
						rtIdx = pickBestRuntime(cands, ev)
						viaFlow = rtIdx >= 0
					}
				}
			}
		}

		if rtIdx >= 0 {
			idx.RuntimeOfGPU[i] = rtIdx
			if claimedDevice != nil {
				claimedDevice[rtIdx] = dev
			}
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

		// Fallback attribution via PyTorch External id (scoped by PID / device host PID first).
		if ev.HasExternalID() {
			ensureExtMaps()
			opIdx := int32(-1)
			if candidate, ok := extByPID[pidExtKey{pid: ev.PID, extID: ev.ExternalID}]; ok {
				opIdx = candidate
			} else if hostPID, ok := idx.DeviceHostPID[dev]; ok {
				if candidate, ok2 := extByPID[pidExtKey{pid: hostPID, extID: ev.ExternalID}]; ok2 {
					opIdx = candidate
				}
			}
			if opIdx < 0 {
				if extMulti != nil {
					if cands := extMulti[ev.ExternalID]; len(cands) > 0 {
						opIdx = pickBestRuntime(cands, ev)
					}
				}
				if opIdx < 0 {
					if c, ok := extFirst[ev.ExternalID]; ok {
						opIdx = c
					}
				}
			}
			if opIdx >= 0 {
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
// If pid/tid has no spans, falls back to searching all host threads in deterministic (PID, TID) order.
func (idx *Index) ActiveCPUOpAt(pid, tid int64, ts float64) int32 {
	key := trace.PIDTID{PID: pid, TID: tid}
	if op := idx.findActiveInThread(key, ts); op >= 0 {
		return op
	}
	// Deterministic fallback across sorted (PID, TID) keys.
	for _, k := range idx.sortedThreadKeys {
		if k == key {
			continue
		}
		if op := idx.findActiveInThread(k, ts); op >= 0 {
			return op
		}
	}
	return -1
}

// findActiveInThread finds the deepest active enclosing span at ts in O(log N + depth)
// using precomputed prefixMaxEnd and ParentIdx climbing (no arbitrary backward scan cliff).
func (idx *Index) findActiveInThread(key trace.PIDTID, ts float64) int32 {
	spans := idx.ThreadSpans[key]
	if len(spans) == 0 {
		return -1
	}
	events := idx.Trace.Events
	// Binary search first index with TS > ts.
	hi := sort.Search(len(spans), func(i int) bool {
		return events[spans[i]].TS > ts
	})
	if hi == 0 {
		return -1
	}

	prefMax := idx.threadPrefixMax[key]
	if len(prefMax) == len(spans) && prefMax[hi-1] < ts {
		return -1
	}

	bestCPUOp := int32(-1)
	bestFallback := int32(-1)

	checkChain := func(startEvIdx int32) {
		cur := startEvIdx
		steps := 0
		for cur >= 0 && steps < 256 {
			steps++
			ev := &events[cur]
			if ev.End() >= ts {
				if ev.Kind == trace.KindCPUOp {
					bestCPUOp = cur
					return
				}
				if bestFallback < 0 && (ev.Kind == trace.KindUserAnnotation || ev.Kind == trace.KindPythonFunc) {
					bestFallback = cur
				}
			}
			cur = idx.ParentIdx[cur]
		}
	}

	// 1. Climb ParentIdx chain from the latest span starting <= ts.
	// For strictly nested call trees this finds the exact deepest enclosing span in O(depth).
	checkChain(spans[hi-1])
	if bestCPUOp >= 0 {
		return bestCPUOp
	}

	// 2. If non-strictly nested spans exist, binary search the earliest index where prefixMaxEnd >= ts
	// and check its chain (and a bounded tail of recent spans before hi-1).
	if len(prefMax) == len(spans) {
		firstCover := sort.Search(hi, func(i int) bool {
			return prefMax[i] >= ts
		})
		if firstCover < hi {
			// Check recent preceding spans down to firstCover, stopping early once prefixMaxEnd < ts.
			limit := hi - 2
			checked := 0
			for i := limit; i >= firstCover && checked < 64; i-- {
				if prefMax[i] < ts {
					break
				}
				checked++
				evIdx := spans[i]
				if events[evIdx].End() >= ts {
					checkChain(evIdx)
					if bestCPUOp >= 0 {
						return bestCPUOp
					}
				}
			}
			// Always check firstCover itself (guaranteed to have End() >= ts by prefixMax definition).
			if events[spans[firstCover]].End() >= ts {
				checkChain(spans[firstCover])
				if bestCPUOp >= 0 {
					return bestCPUOp
				}
			}
		}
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
	ts   float64
	id   int64
	used bool
}

func buildFlowToRuntime(tr *trace.Trace, idx *Index) map[int64][]int32 {
	if len(tr.Flows) == 0 {
		return nil
	}
	out := make(map[int64][]int32, len(tr.Flows)/2)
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
				out[fl.ID] = append(out[fl.ID], evIdx)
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

// lookupGPUFlow scans all ac2g flow finish endpoints within [ts-1.0, ts+1.0]
// and returns the closest-timestamp match (preferring unconsumed 1:1 endpoints).
func lookupGPUFlow(idx map[trace.PIDTID][]gpuFlowPoint, pid, tid int64, ts float64) (int64, bool) {
	pts := idx[trace.PIDTID{PID: pid, TID: tid}]
	if len(pts) == 0 {
		return 0, false
	}
	pos := sort.Search(len(pts), func(i int) bool { return pts[i].ts >= ts-1.0 })
	bestIdx := -1
	bestDist := math.Inf(1)
	for i := pos; i < len(pts) && pts[i].ts <= ts+1.0; i++ {
		d := math.Abs(pts[i].ts - ts)
		// Prefer unconsumed points; if both same consumed state, pick closest timestamp.
		if bestIdx < 0 ||
			(!pts[i].used && pts[bestIdx].used) ||
			(pts[i].used == pts[bestIdx].used && d < bestDist) {
			bestIdx = i
			bestDist = d
		}
	}
	if bestIdx >= 0 {
		pts[bestIdx].used = true
		return pts[bestIdx].id, true
	}
	return 0, false
}
