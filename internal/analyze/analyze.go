package analyze

import (
	"math"
	"sort"

	"github.com/LynPtl/pt-go-kinetodiff/internal/correlate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

// Analyze runs the complete Meta-HTA-aligned analysis pipeline on a parsed Trace.
func Analyze(tr *trace.Trace, opts Options) *Report {
	if opts.KernelWaitThresholdUs <= 0 {
		opts.KernelWaitThresholdUs = 30.0
	}
	if opts.TopN <= 0 {
		opts.TopN = 25
	}
	if opts.MaxTimelineSpans <= 0 {
		opts.MaxTimelineSpans = 1500
	}

	idx := correlate.Build(tr)
	rep := &Report{
		SchemaVersion:   SchemaVersion,
		TraceName:       tr.TraceName,
		TraceStats:      tr.Stats,
		CorrelateStats:  idx.Stats,
		DeviceProps:     tr.DeviceProps,
		DistributedInfo: tr.DistributedInfo,
	}

	events := tr.Events
	devNames := make(map[int32]string, len(tr.DeviceProps))
	for _, dp := range tr.DeviceProps {
		devNames[int32(dp.ID)] = dp.Name
	}

	// Global trace wall bounds & device GPU event bucketing.
	traceStart := math.Inf(1)
	traceEnd := math.Inf(-1)
	gpuStart := math.Inf(1)
	gpuEnd := math.Inf(-1)

	devGPUEvents := make(map[int32][]int32, 4)

	for i := range events {
		ev := &events[i]
		if ev.TS > 0 || ev.Dur > 0 {
			if ev.TS < traceStart {
				traceStart = ev.TS
			}
			if end := ev.End(); end > traceEnd {
				traceEnd = end
			}
		}
		if ev.Phase == trace.PhaseComplete && ev.Kind.IsGPU() && ev.Dur > 0 {
			dev := ev.Device
			if !ev.HasDevice() {
				dev = 0
			}
			devGPUEvents[dev] = append(devGPUEvents[dev], int32(i))
			if ev.TS < gpuStart {
				gpuStart = ev.TS
			}
			if end := ev.End(); end > gpuEnd {
				gpuEnd = end
			}
		}
	}

	if !math.IsInf(traceStart, 1) && traceEnd >= traceStart {
		rep.TraceStartUs = traceStart
		rep.TraceEndUs = traceEnd
		rep.WallTimeUs = traceEnd - traceStart
	}
	if !math.IsInf(gpuStart, 1) && gpuEnd >= gpuStart {
		rep.GPUStartUs = gpuStart
		rep.GPUEndUs = gpuEnd
		rep.GPUWindowUs = gpuEnd - gpuStart
	}

	// Build host sync intervals for idle bubble attribution.
	type syncSpan struct {
		start   float64
		end     float64
		evIdx   int32
		ownerOp string
		api     string
	}
	syncSpans := make([]syncSpan, 0, len(idx.SyncEvents))
	syncIntervalsRaw := make([]Interval, 0, len(idx.SyncEvents))
	for _, sIdx := range idx.SyncEvents {
		sev := &events[sIdx]
		if sev.Dur <= 0 {
			continue
		}
		ownerName := ""
		if owner := idx.OwnerCPUOp[sIdx]; owner >= 0 {
			ownerName = tr.EventName(events[owner])
		}
		syncSpans = append(syncSpans, syncSpan{
			start:   sev.TS,
			end:     sev.End(),
			evIdx:   sIdx,
			ownerOp: ownerName,
			api:     tr.EventName(*sev),
		})
		syncIntervalsRaw = append(syncIntervalsRaw, Interval{Start: sev.TS, End: sev.End()})
	}
	syncMerged := MergeIntervals(syncIntervalsRaw)

	// Per-device exact sweep-line analysis.
	devIDs := make([]int32, 0, len(devGPUEvents))
	for d := range devGPUEvents {
		devIDs = append(devIDs, d)
	}
	sort.Slice(devIDs, func(i, j int) bool { return devIDs[i] < devIDs[j] })

	var allBubbles []BubbleEvent
	var globalActiveIntervals []Interval
	var globalCompIntervals []Interval
	rep.Devices = make([]DeviceBreakdown, 0, len(devIDs))

	for _, devID := range devIDs {
		evIndices := devGPUEvents[devID]
		// Sort by TS asc, Dur desc for gap neighbor lookup.
		sort.Slice(evIndices, func(a, b int) bool {
			ea, eb := &events[evIndices[a]], &events[evIndices[b]]
			if ea.TS != eb.TS {
				return ea.TS < eb.TS
			}
			return ea.Dur > eb.Dur
		})

		streamSet := make(map[int32]struct{}, 8)
		compRaw := make([]Interval, 0, len(evIndices))
		commRaw := make([]Interval, 0, len(evIndices)/8)
		memRaw := make([]Interval, 0, len(evIndices)/8)
		otherRaw := make([]Interval, 0, 16)
		allRaw := make([]Interval, 0, len(evIndices))

		for _, eIdx := range evIndices {
			ev := &events[eIdx]
			if ev.HasStream() {
				streamSet[ev.Stream] = struct{}{}
			}
			iv := Interval{Start: ev.TS, End: ev.End()}
			allRaw = append(allRaw, iv)
			switch ev.KernelClass {
			case trace.ClassCompute:
				compRaw = append(compRaw, iv)
			case trace.ClassComm:
				commRaw = append(commRaw, iv)
			case trace.ClassMemcpy, trace.ClassMemset:
				memRaw = append(memRaw, iv)
			default:
				otherRaw = append(otherRaw, iv)
			}
		}

		streams := make([]int32, 0, len(streamSet))
		for s := range streamSet {
			streams = append(streams, s)
		}
		sort.Slice(streams, func(i, j int) bool { return streams[i] < streams[j] })

		allMerged := MergeIntervals(allRaw)
		compMerged := MergeIntervals(compRaw)
		globalActiveIntervals = append(globalActiveIntervals, allMerged...)
		globalCompIntervals = append(globalCompIntervals, compMerged...)
		commMerged := MergeIntervals(commRaw)
		memMerged := MergeIntervals(memRaw)
		otherMerged := MergeIntervals(otherRaw)

		devStart := allMerged[0].Start
		devEnd := allMerged[len(allMerged)-1].End
		win := devEnd - devStart

		activeUs := TotalDuration(allMerged)
		compUs := TotalDuration(compMerged)
		commUs := TotalDuration(commMerged)
		memUs := TotalDuration(memMerged)
		otherUs := TotalDuration(otherMerged)

		overlapUs := IntersectDuration(commMerged, compMerged)
		nonOverlappedComm := SubtractIntervals(commMerged, compMerged)
		nonOverlappedCommUs := TotalDuration(nonOverlappedComm)

		compOrComm := UnionTwo(compMerged, commMerged)
		nonOverlappedMem := SubtractIntervals(memMerged, compOrComm)
		nonOverlappedMemUs := TotalDuration(nonOverlappedMem)

		compCommMem := UnionTwo(compOrComm, memMerged)
		nonOverlappedOther := SubtractIntervals(otherMerged, compCommMem)
		nonOverlappedOtherUs := TotalDuration(nonOverlappedOther)

		idleGaps := SubtractIntervals([]Interval{{Start: devStart, End: devEnd}}, allMerged)
		idleUs := TotalDuration(idleGaps)

		tb := TemporalBreakdown{
			WindowUs:              win,
			ActiveGPUUs:           activeUs,
			ActiveGPUPct:          pct(activeUs, win),
			IdleUs:                idleUs,
			IdlePct:               pct(idleUs, win),
			ComputeUs:             compUs,
			ComputePct:            pct(compUs, win),
			CommUs:                commUs,
			CommPct:               pct(commUs, win),
			NonOverlappedCommUs:   nonOverlappedCommUs,
			NonOverlappedCommPct:  pct(nonOverlappedCommUs, win),
			MemoryUs:              memUs,
			MemoryPct:             pct(memUs, win),
			NonOverlappedMemUs:    nonOverlappedMemUs,
			NonOverlappedMemPct:   pct(nonOverlappedMemUs, win),
			OtherGPUUs:            otherUs,
			NonOverlappedOtherUs:  nonOverlappedOtherUs,
			NonOverlappedOtherPct: pct(nonOverlappedOtherUs, win),
			CommComputeOverlapUs:  overlapUs,
			CommComputeOverlapPct: pct(overlapUs, commUs),
			HasComm:               commUs > 0,
		}

		// Classify each idle gap into SyncStall / KernelWait / HostWait.
		var devIdle IdleBreakdown
		devIdle.TotalIdleUs = idleUs
		devIdle.TotalIdlePct = pct(idleUs, win)
		devIdle.GapCount = len(idleGaps)

		// Maintain a rolling cursor over sorted GPU events for fast neighbor lookup.
		evCursor := 0
		syncCursor := 0

		for _, gap := range idleGaps {
			gapDur := gap.End - gap.Start
			if gapDur <= 0 {
				continue
			}

			// Find prev kernel ending near gap.Start and next kernel starting at gap.End.
			for evCursor < len(evIndices) && events[evIndices[evCursor]].End() < gap.Start-1e-6 {
				evCursor++
			}
			prevName := ""
			if evCursor < len(evIndices) {
				// Pick event ending closest to gap.Start
				bestPrev := -1
				for k := evCursor; k < len(evIndices) && events[evIndices[k]].TS <= gap.Start+1e-6; k++ {
					if math.Abs(events[evIndices[k]].End()-gap.Start) <= 1e-3 {
						bestPrev = k
						break
					}
					bestPrev = k
				}
				if bestPrev >= 0 {
					prevName = tr.EventName(events[evIndices[bestPrev]])
				}
			}
			// Find next kernel starting at/near gap.End.
			nextIdx := int32(-1)
			nextName := ""
			nextPos := sort.Search(len(evIndices), func(k int) bool {
				return events[evIndices[k]].TS >= gap.End-1e-3
			})
			if nextPos < len(evIndices) {
				nextIdx = evIndices[nextPos]
				nextName = tr.EventName(events[nextIdx])
			}

			// Determine host runtime launch time of next kernel if correlated.
			var nextLaunchTS float64
			hasNextLaunch := false
			if nextIdx >= 0 && idx.RuntimeOfGPU[nextIdx] >= 0 {
				nextLaunchTS = events[idx.RuntimeOfGPU[nextIdx]].TS
				hasNextLaunch = true
			}

			// Check for overlapping or immediately draining host-device sync call.
			// Distinguish real sync queue-drains from normal micro KernelWait gaps while
			// previously-queued kernels are still executing on the GPU stream.
			for syncCursor < len(syncSpans) && syncSpans[syncCursor].end < gap.Start-50.0 {
				syncCursor++
			}
			matchedSync := -1
			for k := syncCursor; k < len(syncSpans) && syncSpans[k].start <= gap.End; k++ {
				sp := syncSpans[k]
				if sp.end < gap.Start-50.0 || sp.start > gap.End {
					continue
				}
				if gapDur <= opts.KernelWaitThresholdUs {
					// Micro-gaps between already-queued kernels during a sync are KernelWait,
					// not SyncStall; only attribute to sync if the next kernel was launched
					// after sync started and the gap occurs at/after queue drain.
					if hasNextLaunch && nextLaunchTS >= sp.start-1.0 && gap.Start >= sp.end-50.0 {
						matchedSync = k
						break
					}
					continue
				}
				if !hasNextLaunch || nextLaunchTS >= sp.start-1.0 {
					matchedSync = k
					break
				}
			}

			var bKind BubbleKind
			var culpritOp, syncAPI string

			if matchedSync >= 0 {
				sp := syncSpans[matchedSync]
				culpritOp = sp.ownerOp
				syncAPI = sp.api
				// Check if sync drained queue cleanly or if a huge unrelated host gap followed after sync ended.
				directOverlap := IntersectDuration([]Interval{gap}, syncMerged)
				if hasNextLaunch && nextLaunchTS-sp.end > 2000.0 && directOverlap < gapDur*0.5 {
					// Split: sync portion + trailing host wait portion.
					syncPart := directOverlap
					if tail := sp.end - gap.Start; tail > syncPart {
						syncPart = math.Min(gapDur, tail)
					}
					if syncPart < 0 {
						syncPart = 0
					}
					if syncPart > gapDur {
						syncPart = gapDur
					}
					devIdle.SyncStallUs += syncPart
					devIdle.HostWaitUs += gapDur - syncPart
					if syncPart >= gapDur-syncPart {
						bKind = BubbleSyncStall
					} else {
						bKind = BubbleHostWait
					}
				} else {
					bKind = BubbleSyncStall
					devIdle.SyncStallUs += gapDur
				}
			} else if gapDur <= opts.KernelWaitThresholdUs && (!hasNextLaunch || nextLaunchTS <= gap.Start+opts.KernelWaitThresholdUs) {
				bKind = BubbleKernelWait
				devIdle.KernelWaitUs += gapDur
			} else {
				bKind = BubbleHostWait
				devIdle.HostWaitUs += gapDur
			}

			// Only retain detailed BubbleEvent structs for meaningful gaps or until top-K fills,
			// avoiding thousands of allocations for sub-threshold kernel-wait micro-gaps.
			if bKind != BubbleKernelWait || gapDur >= opts.KernelWaitThresholdUs*0.8 || len(devIdle.TopBubbles) < 40 {
				bev := BubbleEvent{
					DeviceID:   devID,
					StartUs:    gap.Start,
					RelStartUs: gap.Start - rep.GPUStartUs,
					DurUs:      gapDur,
					Kind:       bKind,
					PrevKernel: prevName,
					NextKernel: nextName,
					CulpritOp:  culpritOp,
					SyncAPI:    syncAPI,
				}
				devIdle.TopBubbles = append(devIdle.TopBubbles, bev)
				allBubbles = append(allBubbles, bev)
			}
		}

		devIdle.HostWaitPct = pct(devIdle.HostWaitUs, win)
		devIdle.HostWaitShare = pct(devIdle.HostWaitUs, idleUs)
		devIdle.KernelWaitPct = pct(devIdle.KernelWaitUs, win)
		devIdle.KernelWaitShare = pct(devIdle.KernelWaitUs, idleUs)
		devIdle.SyncStallPct = pct(devIdle.SyncStallUs, win)
		devIdle.SyncStallShare = pct(devIdle.SyncStallUs, idleUs)

		sort.Slice(devIdle.TopBubbles, func(i, j int) bool {
			return devIdle.TopBubbles[i].DurUs > devIdle.TopBubbles[j].DurUs
		})
		if len(devIdle.TopBubbles) > 20 {
			devIdle.TopBubbles = devIdle.TopBubbles[:20]
		}

		rep.Devices = append(rep.Devices, DeviceBreakdown{
			DeviceID:    devID,
			DeviceName:  devNames[devID],
			Streams:     streams,
			KernelCount: len(evIndices),
			WindowStart: devStart,
			WindowEnd:   devEnd,
			Temporal:    tb,
			Idle:        devIdle,
		})
	}

	// Aggregate global Temporal & Idle across devices (exact single-device if 1 GPU, mean-weighted by window if multi-GPU).
	aggregateGlobalTemporalAndIdle(rep, allBubbles)

	// Per-step (ProfilerStep#*) performance & jitter breakdown.
	rep.Steps = buildStepSummary(tr, idx, MergeIntervals(globalActiveIntervals), MergeIntervals(globalCompIntervals))

	// Per-kernel, small-kernel, per-CPU-op, and sync call breakdowns.
	buildKernelAndOpBreakdowns(rep, tr, idx)

	// Memory peak & spike attribution + downsampled memory timeline.
	buildMemorySummary(rep, tr, idx)

	// Aggregated hierarchical Call-Tree / Flamegraph.
	rep.CallTree = buildCallTree(tr, idx)

	// Compact interactive Timeline payload.
	rep.Timeline = buildTimelineData(rep, tr, idx, allBubbles, opts.MaxTimelineSpans)

	// Automated Root-Cause Diagnosis Engine.
	rep.Findings = diagnose(rep)

	return rep
}

func aggregateGlobalTemporalAndIdle(rep *Report, allBubbles []BubbleEvent) {
	if len(rep.Devices) == 0 {
		return
	}
	if len(rep.Devices) == 1 {
		rep.Temporal = rep.Devices[0].Temporal
		rep.Idle = rep.Devices[0].Idle
		return
	}
	// Multi-GPU: sum device-time across devices and normalize by total device-window.
	var winSum, activeSum, idleSum, compSum, commSum, nonOvCommSum, memSum, nonOvMemSum, otherSum, nonOvOtherSum, ovSum float64
	var hostW, kernW, syncS float64
	var gapCount int
	hasComm := false
	for _, d := range rep.Devices {
		winSum += d.Temporal.WindowUs
		activeSum += d.Temporal.ActiveGPUUs
		idleSum += d.Temporal.IdleUs
		compSum += d.Temporal.ComputeUs
		commSum += d.Temporal.CommUs
		nonOvCommSum += d.Temporal.NonOverlappedCommUs
		memSum += d.Temporal.MemoryUs
		nonOvMemSum += d.Temporal.NonOverlappedMemUs
		otherSum += d.Temporal.OtherGPUUs
		nonOvOtherSum += d.Temporal.NonOverlappedOtherUs
		ovSum += d.Temporal.CommComputeOverlapUs
		if d.Temporal.HasComm {
			hasComm = true
		}
		hostW += d.Idle.HostWaitUs
		kernW += d.Idle.KernelWaitUs
		syncS += d.Idle.SyncStallUs
		gapCount += d.Idle.GapCount
	}
	n := float64(len(rep.Devices))
	rep.Temporal = TemporalBreakdown{
		WindowUs:              winSum / n,
		ActiveGPUUs:           activeSum / n,
		ActiveGPUPct:          pct(activeSum, winSum),
		IdleUs:                idleSum / n,
		IdlePct:               pct(idleSum, winSum),
		ComputeUs:             compSum / n,
		ComputePct:            pct(compSum, winSum),
		CommUs:                commSum / n,
		CommPct:               pct(commSum, winSum),
		NonOverlappedCommUs:   nonOvCommSum / n,
		NonOverlappedCommPct:  pct(nonOvCommSum, winSum),
		MemoryUs:              memSum / n,
		MemoryPct:             pct(memSum, winSum),
		NonOverlappedMemUs:    nonOvMemSum / n,
		NonOverlappedMemPct:   pct(nonOvMemSum, winSum),
		OtherGPUUs:            otherSum / n,
		NonOverlappedOtherUs:  nonOvOtherSum / n,
		NonOverlappedOtherPct: pct(nonOvOtherSum, winSum),
		CommComputeOverlapUs:  ovSum / n,
		CommComputeOverlapPct: pct(ovSum, commSum),
		HasComm:               hasComm,
	}

	sort.Slice(allBubbles, func(i, j int) bool {
		return allBubbles[i].DurUs > allBubbles[j].DurUs
	})
	top := allBubbles
	if len(top) > 30 {
		top = top[:30]
	}
	rep.Idle = IdleBreakdown{
		TotalIdleUs:     idleSum / n,
		TotalIdlePct:    pct(idleSum, winSum),
		GapCount:        gapCount,
		HostWaitUs:      hostW / n,
		HostWaitPct:     pct(hostW, winSum),
		HostWaitShare:   pct(hostW, idleSum),
		KernelWaitUs:    kernW / n,
		KernelWaitPct:   pct(kernW, winSum),
		KernelWaitShare: pct(kernW, idleSum),
		SyncStallUs:     syncS / n,
		SyncStallPct:    pct(syncS, winSum),
		SyncStallShare:  pct(syncS, idleSum),
		TopBubbles:      top,
	}
}

func buildKernelAndOpBreakdowns(rep *Report, tr *trace.Trace, idx *correlate.Index) {
	type kernelAcc struct {
		name      string
		class     string
		durs      []float64
		totalUs   float64
		latSum    float64
		latCount  int
		bytes     int64
		regs      int32
		shmem     int32
		grid      [3]int32
		block     [3]int32
		hasDetail bool
		owners    map[string]int
	}

	type opAcc struct {
		name          string
		calls         int
		totalCPUUs    float64
		selfCPUUs     float64
		gpuCount      int
		gpuTotalUs    float64
		syncCount     int
		syncTotalUs   float64
		smallCount    int
		hostLaunchUs  float64
		inputDimsSamp string
	}

	type syncAcc struct {
		api      string
		ownerOp  string
		calls    int
		totalUs  float64
		maxUs    float64
		callPath []string
	}

	kMap := make(map[uint32]*kernelAcc, 256)
	opMap := make(map[string]*opAcc, 256)
	syncMap := make(map[string]*syncAcc, 32)

	getOp := func(name string) *opAcc {
		if a, ok := opMap[name]; ok {
			return a
		}
		a := &opAcc{name: name}
		opMap[name] = a
		return a
	}

	var smallStats SmallKernelStats
	var under20UsTime float64
	var totalKernelDur float64

	events := tr.Events
	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete {
			continue
		}

		// CPU Op aggregation
		if ev.Kind == trace.KindCPUOp {
			name := tr.EventName(*ev)
			if name == "" {
				continue
			}
			oa := getOp(name)
			oa.calls++
			oa.totalCPUUs += ev.Dur
			oa.selfCPUUs += idx.SelfTimeUs[i]
			if oa.inputDimsSamp == "" && ev.InputDimsID != 0 {
				oa.inputDimsSamp = tr.Strings.Get(ev.InputDimsID)
			}
		}

		// CUDA Runtime launch overhead & sync calls
		if ev.Kind == trace.KindCUDARuntime || ev.Kind == trace.KindCUDADriver {
			name := tr.EventName(*ev)
			if isLaunchAPI(name) {
				smallStats.HostLaunchTotalUs += ev.Dur
				if owner := idx.OwnerCPUOp[i]; owner >= 0 {
					getOp(tr.EventName(events[owner])).hostLaunchUs += ev.Dur
				}
			}
			if ev.IsSync() {
				ownerName := ""
				if owner := idx.OwnerCPUOp[i]; owner >= 0 {
					ownerName = tr.EventName(events[owner])
					oa := getOp(ownerName)
					oa.syncCount++
					oa.syncTotalUs += ev.Dur
				}
				key := name + "\x00" + ownerName
				sa, ok := syncMap[key]
				if !ok {
					sa = &syncAcc{
						api:      name,
						ownerOp:  ownerName,
						callPath: idx.CallPath(int32(i), true, 8),
					}
					syncMap[key] = sa
				}
				sa.calls++
				sa.totalUs += ev.Dur
				if ev.Dur > sa.maxUs {
					sa.maxUs = ev.Dur
				}
			}
		}

		// GPU Kernel / Memcpy / Memset aggregation
		if ev.Kind.IsGPU() {
			ka, ok := kMap[ev.NameID]
			if !ok {
				ka = &kernelAcc{
					name:   tr.EventName(*ev),
					class:  ev.KernelClass.String(),
					owners: make(map[string]int, 4),
				}
				kMap[ev.NameID] = ka
			}
			ka.durs = append(ka.durs, ev.Dur)
			ka.totalUs += ev.Dur
			ka.bytes += ev.Bytes
			if !ka.hasDetail {
				if kd, ok := tr.KernelDetailFor(*ev); ok {
					ka.regs = kd.RegistersPerThread
					ka.shmem = kd.SharedMemory
					ka.grid = kd.Grid
					ka.block = kd.Block
					ka.hasDetail = true
				}
			}
			if lat := idx.LaunchLatencyUs[i]; !math.IsNaN(lat) && lat >= 0 {
				ka.latSum += lat
				ka.latCount++
			}

			// Small-kernel fragmentation metrics (computed on kernel events).
			if ev.Kind == trace.KindKernel {
				smallStats.TotalKernels++
				totalKernelDur += ev.Dur
				if ev.Dur < 10.0 {
					smallStats.Under10UsCount++
				}
				if ev.Dur < 20.0 {
					smallStats.Under20UsCount++
					under20UsTime += ev.Dur
				}
				if ev.Dur < 50.0 {
					smallStats.Under50UsCount++
				}
			}

			if owner := idx.OwnerCPUOp[i]; owner >= 0 {
				ownerName := tr.EventName(events[owner])
				ka.owners[ownerName]++
				oa := getOp(ownerName)
				oa.gpuCount++
				oa.gpuTotalUs += ev.Dur
				if ev.Kind == trace.KindKernel && ev.Dur < 20.0 {
					oa.smallCount++
				}
			}
		}
	}

	// Finalize SmallKernelStats.
	smallStats.KernelTotalUs = totalKernelDur
	if smallStats.TotalKernels > 0 {
		tot := float64(smallStats.TotalKernels)
		smallStats.Under10UsPct = float64(smallStats.Under10UsCount) / tot * 100.0
		smallStats.Under20UsPct = float64(smallStats.Under20UsCount) / tot * 100.0
		smallStats.Under50UsPct = float64(smallStats.Under50UsCount) / tot * 100.0
	}
	smallStats.Under20UsTimeShare = pct(under20UsTime, totalKernelDur)
	if totalKernelDur > 0 {
		smallStats.LaunchOverheadRatio = smallStats.HostLaunchTotalUs / totalKernelDur
	}

	var launchOps []LaunchBoundOp
	for _, oa := range opMap {
		if oa.gpuCount >= 10 && oa.smallCount > 0 {
			meanK := oa.gpuTotalUs / float64(oa.gpuCount)
			ratio := 0.0
			if oa.gpuTotalUs > 0 {
				ratio = oa.hostLaunchUs / oa.gpuTotalUs
			}
			launchOps = append(launchOps, LaunchBoundOp{
				Name:            oa.name,
				KernelCount:     oa.gpuCount,
				SmallCount:      oa.smallCount,
				TotalKernelUs:   oa.gpuTotalUs,
				MeanKernelUs:    meanK,
				HostLaunchUs:    oa.hostLaunchUs,
				LaunchOverheadX: ratio,
			})
		}
	}
	sort.Slice(launchOps, func(i, j int) bool {
		if launchOps[i].SmallCount != launchOps[j].SmallCount {
			return launchOps[i].SmallCount > launchOps[j].SmallCount
		}
		return launchOps[i].HostLaunchUs > launchOps[j].HostLaunchUs
	})
	if len(launchOps) > 10 {
		launchOps = launchOps[:10]
	}
	smallStats.TopLaunchBoundOps = launchOps
	rep.SmallKernels = smallStats

	// Finalize Kernels slice.
	activeDenom := rep.Temporal.ActiveGPUUs
	if activeDenom <= 0 {
		activeDenom = totalKernelDur
	}
	rep.Kernels = make([]KernelStat, 0, len(kMap))
	for _, ka := range kMap {
		sort.Float64s(ka.durs)
		avgLat := 0.0
		if ka.latCount > 0 {
			avgLat = ka.latSum / float64(ka.latCount)
		}
		type oc struct {
			name string
			cnt  int
		}
		ocs := make([]oc, 0, len(ka.owners))
		for k, v := range ka.owners {
			ocs = append(ocs, oc{k, v})
		}
		sort.Slice(ocs, func(i, j int) bool {
			if ocs[i].cnt != ocs[j].cnt {
				return ocs[i].cnt > ocs[j].cnt
			}
			return ocs[i].name < ocs[j].name
		})
		topOwners := make([]string, 0, minInt(3, len(ocs)))
		for i := 0; i < len(ocs) && i < 3; i++ {
			topOwners = append(topOwners, ocs[i].name)
		}

		rep.Kernels = append(rep.Kernels, KernelStat{
			Name:               ka.name,
			Class:              ka.class,
			Calls:              len(ka.durs),
			TotalUs:            ka.totalUs,
			ShareOfActivePct:   pct(ka.totalUs, activeDenom),
			MeanUs:             ka.totalUs / float64(len(ka.durs)),
			MinUs:              ka.durs[0],
			P50Us:              percentile(ka.durs, 0.50),
			P95Us:              percentile(ka.durs, 0.95),
			P99Us:              percentile(ka.durs, 0.99),
			MaxUs:              ka.durs[len(ka.durs)-1],
			AvgLaunchLatencyUs: avgLat,
			TotalBytes:         ka.bytes,
			RegistersPerThread: ka.regs,
			SharedMemoryBytes:  ka.shmem,
			SampleGrid:         ka.grid,
			SampleBlock:        ka.block,
			TopOwnerOps:        topOwners,
		})
	}
	sort.Slice(rep.Kernels, func(i, j int) bool {
		if rep.Kernels[i].TotalUs != rep.Kernels[j].TotalUs {
			return rep.Kernels[i].TotalUs > rep.Kernels[j].TotalUs
		}
		return rep.Kernels[i].Name < rep.Kernels[j].Name
	})

	// Finalize CPUOps slice.
	rep.CPUOps = make([]CPUOpStat, 0, len(opMap))
	for _, oa := range opMap {
		if oa.calls == 0 && oa.gpuCount == 0 && oa.syncCount == 0 {
			continue
		}
		meanCPU := 0.0
		if oa.calls > 0 {
			meanCPU = oa.totalCPUUs / float64(oa.calls)
		}
		rep.CPUOps = append(rep.CPUOps, CPUOpStat{
			Name:             oa.name,
			Calls:            oa.calls,
			TotalCPUUs:       oa.totalCPUUs,
			SelfCPUUs:        oa.selfCPUUs,
			MeanCPUUs:        meanCPU,
			GPUKernelCount:   oa.gpuCount,
			GPUKernelTotalUs: oa.gpuTotalUs,
			SyncCount:        oa.syncCount,
			SyncTotalUs:      oa.syncTotalUs,
			SmallKernelCount: oa.smallCount,
			InputDimsSample:  oa.inputDimsSamp,
		})
	}
	sort.Slice(rep.CPUOps, func(i, j int) bool {
		// Sort primarily by attributed GPU time + CPU self time for most impactful ops first.
		si := rep.CPUOps[i].GPUKernelTotalUs + rep.CPUOps[i].SelfCPUUs
		sj := rep.CPUOps[j].GPUKernelTotalUs + rep.CPUOps[j].SelfCPUUs
		if si != sj {
			return si > sj
		}
		return rep.CPUOps[i].Name < rep.CPUOps[j].Name
	})

	// Finalize SyncCalls slice.
	rep.SyncCalls = make([]SyncCallStat, 0, len(syncMap))
	for _, sa := range syncMap {
		rep.SyncCalls = append(rep.SyncCalls, SyncCallStat{
			API:      sa.api,
			OwnerOp:  sa.ownerOp,
			Calls:    sa.calls,
			TotalUs:  sa.totalUs,
			MeanUs:   sa.totalUs / float64(sa.calls),
			MaxUs:    sa.maxUs,
			CallPath: sa.callPath,
		})
	}
	sort.Slice(rep.SyncCalls, func(i, j int) bool {
		if rep.SyncCalls[i].TotalUs != rep.SyncCalls[j].TotalUs {
			return rep.SyncCalls[i].TotalUs > rep.SyncCalls[j].TotalUs
		}
		return rep.SyncCalls[i].API < rep.SyncCalls[j].API
	})
}

func buildMemorySummary(rep *Report, tr *trace.Trace, idx *correlate.Index) {
	if len(tr.MemoryEvents) == 0 {
		return
	}
	// Prefer GPU memory events (DeviceType == 1 or Device >= 0) if present; else include all.
	hasGPU := false
	for _, m := range tr.MemoryEvents {
		if m.DeviceType == 1 || (m.DeviceType < 0 && m.Device >= 0) {
			hasGPU = true
			break
		}
	}

	filtered := make([]trace.MemoryEvent, 0, len(tr.MemoryEvents))
	for _, m := range tr.MemoryEvents {
		if hasGPU && m.DeviceType == 0 {
			continue // skip CPU memory events when GPU memory events exist
		}
		filtered = append(filtered, m)
	}
	if len(filtered) == 0 {
		return
	}
	sort.Slice(filtered, func(i, j int) bool {
		return filtered[i].TS < filtered[j].TS
	})

	baseTS := rep.GPUStartUs
	if baseTS == 0 {
		baseTS = rep.TraceStartUs
	}

	var ms MemorySummary
	ms.HasMemoryEvents = true
	ms.EventCount = len(filtered)

	peakIdx := -1
	maxSingleIdx := -1
	var peakReservedAtPeak int64

	for i, m := range filtered {
		if m.TotalAllocated > ms.PeakAllocatedBytes {
			ms.PeakAllocatedBytes = m.TotalAllocated
			peakReservedAtPeak = m.TotalReserved
			peakIdx = i
		}
		if m.TotalReserved > ms.PeakReservedBytes {
			ms.PeakReservedBytes = m.TotalReserved
		}
		if m.Bytes > ms.MaxSingleAllocBytes {
			ms.MaxSingleAllocBytes = m.Bytes
			maxSingleIdx = i
		}
	}

	if ms.PeakAllocatedBytes > 0 {
		denom := ms.PeakAllocatedBytes
		res := ms.PeakReservedBytes
		if peakReservedAtPeak > 0 {
			res = peakReservedAtPeak
		}
		ms.FragmentationRatio = float64(res) / float64(denom)
	}

	if peakIdx >= 0 {
		pm := filtered[peakIdx]
		ms.PeakTimestampUs = pm.TS
		ms.PeakRelTimestampUs = pm.TS - baseTS
		ms.PeakDevice = pm.Device
		if opIdx := idx.ActiveCPUOpAt(pm.PID, pm.TID, pm.TS); opIdx >= 0 {
			ms.PeakOp = tr.EventName(tr.Events[opIdx])
			ms.PeakCallPath = idx.CallPath(opIdx, true, 10)
		}
	}
	if maxSingleIdx >= 0 {
		mm := filtered[maxSingleIdx]
		if opIdx := idx.ActiveCPUOpAt(mm.PID, mm.TID, mm.TS); opIdx >= 0 {
			ms.MaxAllocOp = tr.EventName(tr.Events[opIdx])
		}
	}

	// Downsample memory timeline to <= 200 points while preserving the exact peak point.
	const maxPoints = 200
	if len(filtered) <= maxPoints {
		ms.Timeline = make([]MemorySamplePoint, len(filtered))
		for i, m := range filtered {
			ms.Timeline[i] = MemorySamplePoint{
				RelTSUs:        m.TS - baseTS,
				AllocatedBytes: m.TotalAllocated,
				ReservedBytes:  m.TotalReserved,
			}
		}
	} else {
		step := float64(len(filtered)-1) / float64(maxPoints-1)
		ms.Timeline = make([]MemorySamplePoint, 0, maxPoints+1)
		peakIncluded := false
		for i := 0; i < maxPoints; i++ {
			k := int(math.Round(float64(i) * step))
			if k == peakIdx {
				peakIncluded = true
			}
			m := filtered[k]
			ms.Timeline = append(ms.Timeline, MemorySamplePoint{
				RelTSUs:        m.TS - baseTS,
				AllocatedBytes: m.TotalAllocated,
				ReservedBytes:  m.TotalReserved,
			})
		}
		if !peakIncluded && peakIdx >= 0 {
			pm := filtered[peakIdx]
			ms.Timeline = append(ms.Timeline, MemorySamplePoint{
				RelTSUs:        pm.TS - baseTS,
				AllocatedBytes: pm.TotalAllocated,
				ReservedBytes:  pm.TotalReserved,
			})
			sort.Slice(ms.Timeline, func(i, j int) bool {
				return ms.Timeline[i].RelTSUs < ms.Timeline[j].RelTSUs
			})
		}
	}

	rep.Memory = ms
}

func buildCallTree(tr *trace.Trace, idx *correlate.Index) *CallTreeNode {
	events := tr.Events
	n := len(events)
	if n == 0 {
		return nil
	}

	// Build direct children adjacency for host spans (excluding low-level runtime frames from visual tree,
	// while propagating GPU & Sync time up to their owning host frames).
	childrenOf := make([][]int32, n)
	gpuDurOf := make([]float64, n)
	syncDurOf := make([]float64, n)
	var roots []int32

	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete {
			continue
		}
		if ev.Kind.IsGPU() {
			if owner := idx.OwnerCPUOp[i]; owner >= 0 {
				gpuDurOf[owner] += ev.Dur
			}
			continue
		}
		if ev.Kind == trace.KindCUDARuntime || ev.Kind == trace.KindCUDADriver {
			if ev.IsSync() {
				if owner := idx.OwnerCPUOp[i]; owner >= 0 {
					syncDurOf[owner] += ev.Dur
				}
			}
			continue
		}
		if ev.Kind == trace.KindCPUOp || ev.Kind == trace.KindUserAnnotation || ev.Kind == trace.KindPythonFunc {
			p := idx.ParentIdx[i]
			// Walk past any intermediate runtime parent if present.
			for p >= 0 && (events[p].Kind == trace.KindCUDARuntime || events[p].Kind == trace.KindCUDADriver) {
				p = idx.ParentIdx[p]
			}
			if p >= 0 {
				childrenOf[p] = append(childrenOf[p], int32(i))
			} else {
				roots = append(roots, int32(i))
			}
		}
	}

	if len(roots) == 0 {
		return nil
	}

	type aggNode struct {
		node     *CallTreeNode
		childMap map[string]*aggNode
	}

	rootAgg := &aggNode{
		node:     &CallTreeNode{Name: "root", Kind: "root"},
		childMap: make(map[string]*aggNode, 16),
	}

	var walk func(evIdx int32, parent *aggNode, depth int) (float64, float64)
	walk = func(evIdx int32, parent *aggNode, depth int) (float64, float64) {
		ev := &events[evIdx]
		name := tr.EventName(*ev)
		if name == "" {
			name = "<unnamed>"
		}
		ag, ok := parent.childMap[name]
		if !ok {
			ag = &aggNode{
				node: &CallTreeNode{
					Name: name,
					Kind: ev.Kind.String(),
				},
				childMap: make(map[string]*aggNode, 4),
			}
			parent.childMap[name] = ag
		}
		ag.node.Calls++
		ag.node.TotalCPUUs += ev.Dur
		ag.node.SelfCPUUs += idx.SelfTimeUs[evIdx]

		subGPU := gpuDurOf[evIdx]
		subSync := syncDurOf[evIdx]
		if depth < 14 {
			for _, cIdx := range childrenOf[evIdx] {
				cg, cs := walk(cIdx, ag, depth+1)
				subGPU += cg
				subSync += cs
			}
		}
		ag.node.GPUUs += subGPU
		ag.node.SyncUs += subSync
		return subGPU, subSync
	}

	for _, rIdx := range roots {
		cg, cs := walk(rIdx, rootAgg, 1)
		rootAgg.node.TotalCPUUs += events[rIdx].Dur
		rootAgg.node.GPUUs += cg
		rootAgg.node.SyncUs += cs
		rootAgg.node.Calls++
	}

	// Convert aggNode map hierarchy into sorted, pruned CallTreeNode hierarchy.
	var materialize func(a *aggNode, depth int) *CallTreeNode
	materialize = func(a *aggNode, depth int) *CallTreeNode {
		if len(a.childMap) == 0 {
			return a.node
		}
		kids := make([]*aggNode, 0, len(a.childMap))
		for _, c := range a.childMap {
			kids = append(kids, c)
		}
		sort.Slice(kids, func(i, j int) bool {
			wi := kids[i].node.TotalCPUUs + kids[i].node.GPUUs
			wj := kids[j].node.TotalCPUUs + kids[j].node.GPUUs
			if wi != wj {
				return wi > wj
			}
			return kids[i].node.Name < kids[j].node.Name
		})
		limit := 24
		if depth >= 6 {
			limit = 12
		}
		if len(kids) > limit {
			kids = kids[:limit]
		}
		a.node.Children = make([]*CallTreeNode, 0, len(kids))
		for _, k := range kids {
			a.node.Children = append(a.node.Children, materialize(k, depth+1))
		}
		return a.node
	}

	return materialize(rootAgg, 0)
}

func buildTimelineData(rep *Report, tr *trace.Trace, idx *correlate.Index, bubbles []BubbleEvent, maxSpans int) TimelineData {
	events := tr.Events
	base := rep.GPUStartUs

	gpuIndices := make([]int32, 0, len(events)/3)
	for i := range events {
		ev := &events[i]
		if ev.Phase == trace.PhaseComplete && ev.Kind.IsGPU() && ev.Dur > 0 {
			gpuIndices = append(gpuIndices, int32(i))
		}
	}

	td := TimelineData{
		WindowUs:   rep.GPUWindowUs,
		TotalSpans: len(gpuIndices),
	}

	if len(gpuIndices) > 0 {
		selected := gpuIndices
		if len(gpuIndices) > maxSpans {
			td.Sampled = true
			// Retain top longest kernels (60% budget) + evenly strided chronological coverage (40% budget).
			topBudget := maxSpans * 6 / 10
			strideBudget := maxSpans - topBudget

			byDur := make([]int32, len(gpuIndices))
			copy(byDur, gpuIndices)
			sort.Slice(byDur, func(i, j int) bool {
				return events[byDur[i]].Dur > events[byDur[j]].Dur
			})

			picked := make(map[int32]struct{}, maxSpans)
			for i := 0; i < topBudget && i < len(byDur); i++ {
				picked[byDur[i]] = struct{}{}
			}

			// Sort chronologically for stride sampling.
			sort.Slice(gpuIndices, func(i, j int) bool {
				return events[gpuIndices[i]].TS < events[gpuIndices[j]].TS
			})
			step := float64(len(gpuIndices)) / float64(strideBudget)
			for i := 0; i < strideBudget; i++ {
				k := int(float64(i) * step)
				if k < len(gpuIndices) {
					picked[gpuIndices[k]] = struct{}{}
				}
			}

			selected = make([]int32, 0, len(picked))
			for id := range picked {
				selected = append(selected, id)
			}
		}

		sort.Slice(selected, func(i, j int) bool {
			return events[selected[i]].TS < events[selected[j]].TS
		})

		td.Spans = make([]TimelineSpan, 0, len(selected))
		for _, eIdx := range selected {
			ev := &events[eIdx]
			dev := ev.Device
			if !ev.HasDevice() {
				dev = 0
			}
			ownerName := ""
			if owner := idx.OwnerCPUOp[eIdx]; owner >= 0 {
				ownerName = tr.EventName(events[owner])
			}
			td.Spans = append(td.Spans, TimelineSpan{
				DeviceID:   dev,
				Stream:     ev.Stream,
				RelStartUs: ev.TS - base,
				DurUs:      ev.Dur,
				Class:      ev.KernelClass.String(),
				Name:       tr.EventName(*ev),
				OwnerOp:    ownerName,
			})
		}
	}

	// Keep top 120 bubbles for timeline overlay.
	if len(bubbles) > 0 {
		cp := make([]BubbleEvent, len(bubbles))
		copy(cp, bubbles)
		sort.Slice(cp, func(i, j int) bool {
			return cp[i].DurUs > cp[j].DurUs
		})
		if len(cp) > 120 {
			cp = cp[:120]
		}
		sort.Slice(cp, func(i, j int) bool {
			return cp[i].RelStartUs < cp[j].RelStartUs
		})
		td.Bubbles = cp
	}

	// Keep top 100 longest sync markers within GPU window.
	if len(idx.SyncEvents) > 0 {
		syncs := make([]int32, len(idx.SyncEvents))
		copy(syncs, idx.SyncEvents)
		sort.Slice(syncs, func(i, j int) bool {
			return events[syncs[i]].Dur > events[syncs[j]].Dur
		})
		if len(syncs) > 100 {
			syncs = syncs[:100]
		}
		sort.Slice(syncs, func(i, j int) bool {
			return events[syncs[i]].TS < events[syncs[j]].TS
		})
		td.SyncMarkers = make([]TimelineSyncMarker, 0, len(syncs))
		for _, sIdx := range syncs {
			ev := &events[sIdx]
			ownerName := ""
			if owner := idx.OwnerCPUOp[sIdx]; owner >= 0 {
				ownerName = tr.EventName(events[owner])
			}
			td.SyncMarkers = append(td.SyncMarkers, TimelineSyncMarker{
				RelStartUs: ev.TS - base,
				DurUs:      ev.Dur,
				API:        tr.EventName(*ev),
				OwnerOp:    ownerName,
			})
		}
	}

	return td
}

func isLaunchAPI(name string) bool {
	switch name {
	case "cudaLaunchKernel", "cudaLaunchKernelExC", "cudaLaunchCooperativeKernel",
		"cudaGraphLaunch", "cuGraphLaunch", "hipGraphLaunch",
		"cudaMemcpyAsync", "cudaMemsetAsync",
		"cuLaunchKernel", "cuLaunchKernelEx", "hipLaunchKernel", "hipModuleLaunchKernel":
		return true
	}
	return false
}

func pct(part, total float64) float64 {
	if total <= 0 {
		return 0
	}
	return (part / total) * 100.0
}

func percentile(sorted []float64, p float64) float64 {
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

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
