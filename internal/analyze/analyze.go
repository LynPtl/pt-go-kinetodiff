package analyze

import (
	"cmp"
	"fmt"
	"math"
	"slices"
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
	if opts.SkipWarmupSteps < 0 {
		opts.SkipWarmupSteps = 0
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
	devPropsByID := make(map[int32]*trace.DeviceProperty, len(tr.DeviceProps))
	for i := range tr.DeviceProps {
		dp := &tr.DeviceProps[i]
		devNames[int32(dp.ID)] = dp.Name
		devPropsByID[int32(dp.ID)] = dp
	}

	// Extract ProfilerStep#* spans upfront so --clip-to-steps can align GPU windows cleanly
	// to complete ProfilerStep#* iterations (matching Meta HTA: keeping GPU events launched
	// within retained steps without letting deleted pre-step warmup kernels fabricate idle gaps).
	rawSteps := extractRawSteps(tr, idx)
	var clipWindows []Interval
	var hostClipWindows []Interval
	var clipHostStart, clipHostEnd float64
	var clipGPUStart, clipGPUEnd float64
	hasClipHostBounds := false
	hasClipGPUBounds := false
	effectiveSkip := 0
	if opts.ClipToSteps && len(rawSteps) == 0 {
		rep.TraceStats.Warnings = append(rep.TraceStats.Warnings,
			"--clip-to-steps requested but no ProfilerStep#* events found; analyzing full trace")
	}
	if opts.ClipToSteps && len(rawSteps) > 0 {
		effectiveSkip = opts.SkipWarmupSteps
		if effectiveSkip >= len(rawSteps) {
			effectiveSkip = len(rawSteps) - 1
			rep.TraceStats.Warnings = append(rep.TraceStats.Warnings,
				fmt.Sprintf("--skip-warmup-steps=%d exceeds total steps (%d); clamped to %d", opts.SkipWarmupSteps, len(rawSteps), effectiveSkip))
		}
		retained := rawSteps[effectiveSkip:]
		clipStart := math.Inf(1)
		clipEnd := math.Inf(-1)
		hStart := math.Inf(1)
		hEnd := math.Inf(-1)
		gStart := math.Inf(1)
		gEnd := math.Inf(-1)
		for _, rs := range retained {
			if rs.hasHost {
				if rs.hostStart < hStart {
					hStart = rs.hostStart
				}
				if he := rs.hostStart + rs.hostDur; he > hEnd {
					hEnd = he
				}
				if rs.hostStart < clipStart {
					clipStart = rs.hostStart
				}
				if he := rs.hostStart + rs.hostDur; he > clipEnd {
					clipEnd = he
				}
			}
			if rs.hasGPU {
				if rs.gpuStart < gStart {
					gStart = rs.gpuStart
				}
				if ge := rs.gpuStart + rs.gpuDur; ge > gEnd {
					gEnd = ge
				}
				if !rs.hasHost || rs.hasGPUAnnot {
					if rs.gpuStart < clipStart {
						clipStart = rs.gpuStart
					}
					if ge := rs.gpuStart + rs.gpuDur; ge > clipEnd {
						clipEnd = ge
					}
				}
			}
		}
		if !math.IsInf(clipStart, 1) && !math.IsInf(clipEnd, -1) && clipEnd > clipStart {
			clipWindows = []Interval{{Start: clipStart, End: clipEnd}}
			hostClipWindows = []Interval{{Start: clipStart, End: clipEnd}}
			rep.ClippedToSteps = true
			rep.SkippedWarmupSteps = effectiveSkip
			if !math.IsInf(hStart, 1) && !math.IsInf(hEnd, -1) {
				clipHostStart = hStart
				clipHostEnd = hEnd
				hasClipHostBounds = true
			}
			if !math.IsInf(gStart, 1) && !math.IsInf(gEnd, -1) {
				clipGPUStart = gStart
				clipGPUEnd = gEnd
				hasClipGPUBounds = true
			}
		}
	} else if opts.SkipWarmupSteps > 0 {
		if len(rawSteps) == 0 {
			rep.TraceStats.Warnings = append(rep.TraceStats.Warnings,
				fmt.Sprintf("--skip-warmup-steps=%d ignored: no ProfilerStep#* events found", opts.SkipWarmupSteps))
		} else {
			effectiveSkip = opts.SkipWarmupSteps
			if effectiveSkip >= len(rawSteps) {
				effectiveSkip = len(rawSteps) - 1
				rep.TraceStats.Warnings = append(rep.TraceStats.Warnings,
					fmt.Sprintf("--skip-warmup-steps=%d exceeds total steps (%d); clamped to %d", opts.SkipWarmupSteps, len(rawSteps), effectiveSkip))
			}
			rep.SkippedWarmupSteps = effectiveSkip
		}
	}

	// Global trace wall bounds & device GPU event bucketing.
	traceStart := math.Inf(1)
	traceEnd := math.Inf(-1)
	gpuStart := math.Inf(1)
	gpuEnd := math.Inf(-1)

	devGPUEvents := make(map[int32][]int32, 4)
	maxDroppedPreStepEnd := make(map[int32]float64, 4)
	globalDroppedPreStepEnd := math.Inf(-1)
	var gpuIncluded []bool
	if len(clipWindows) > 0 {
		gpuIncluded = make([]bool, len(events))
	}

	recordDroppedPreStep := func(dev int32, endTS float64) {
		if prev, ok := maxDroppedPreStepEnd[dev]; !ok || endTS > prev {
			maxDroppedPreStepEnd[dev] = endTS
		}
		if endTS > globalDroppedPreStepEnd {
			globalDroppedPreStepEnd = endTS
		}
	}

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
			// When --clip-to-steps is active, exclude GPU kernels launched before the first retained
			// step or after the last retained step (matching Meta HTA iteration-based filtering).
			// Uncorrelated warmup-tail kernels ending before correlated clipGPUStart are excluded and
			// tracked so their execution span is never miscounted as phantom GPU idle / SyncStall.
			if hasClipHostBounds {
				if rtIdx := idx.RuntimeOfGPU[i]; rtIdx >= 0 {
					rtTS := events[rtIdx].TS
					if rtTS < clipHostStart {
						recordDroppedPreStep(dev, ev.End())
						continue
					}
					if rtTS > clipHostEnd {
						continue
					}
				} else if hasClipGPUBounds {
					if ev.End() <= clipGPUStart+1e-3 {
						recordDroppedPreStep(dev, ev.End())
						continue
					}
					if ev.TS >= clipGPUEnd-1e-3 {
						continue
					}
				} else if ev.End() <= clipWindows[0].Start || ev.TS >= clipWindows[len(clipWindows)-1].End {
					continue
				}
			}
			if len(clipWindows) > 0 {
				if intersectSingleWindow(clipWindows, ev.TS, ev.End()) <= 0 {
					continue
				}
				gpuIncluded[i] = true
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

	// Adjust clipped GPU window start past excluded pre-step warmup kernels (capped at first retained GPU
	// event) so dropped warmup-tail compute never creates phantom idle/SyncStall gaps inside baseWindow,
	// while preserving genuine post-warmup HostWait starvation before the first retained kernel.
	if len(clipWindows) > 0 && len(devGPUEvents) > 0 && !math.IsInf(gpuStart, 1) {
		adjStart := clipWindows[0].Start
		if !math.IsInf(globalDroppedPreStepEnd, -1) && globalDroppedPreStepEnd > adjStart {
			if globalDroppedPreStepEnd < gpuStart {
				adjStart = globalDroppedPreStepEnd
			} else {
				adjStart = gpuStart
			}
		}
		if adjStart < clipWindows[0].End {
			clipWindows = []Interval{{Start: adjStart, End: clipWindows[0].End}}
		}
	}

	if !math.IsInf(traceStart, 1) && !math.IsInf(traceEnd, -1) && traceEnd >= traceStart {
		rep.TraceStartUs = sanitizeFloat(traceStart)
		rep.TraceEndUs = sanitizeFloat(traceEnd)
		rep.WallTimeUs = sanitizeFloat(traceEnd - traceStart)
	}
	if len(clipWindows) > 0 && len(devGPUEvents) > 0 {
		rep.GPUStartUs = sanitizeFloat(clipWindows[0].Start)
		rep.GPUEndUs = sanitizeFloat(clipWindows[len(clipWindows)-1].End)
		rep.GPUWindowUs = sanitizeFloat(TotalDuration(clipWindows))
	} else if !math.IsInf(gpuStart, 1) && !math.IsInf(gpuEnd, -1) && gpuEnd >= gpuStart {
		rep.GPUStartUs = sanitizeFloat(gpuStart)
		rep.GPUEndUs = sanitizeFloat(gpuEnd)
		rep.GPUWindowUs = sanitizeFloat(gpuEnd - gpuStart)
	}

	// Build host sync intervals for idle bubble attribution (carrying PID/Device for multi-GPU scoping).
	type syncSpan struct {
		start     float64
		end       float64
		evIdx     int32
		pid       int64
		device    int32
		hasDevice bool
		ownerOp   string
		api       string
	}
	allSyncSpans := make([]syncSpan, 0, len(idx.SyncEvents))
	syncPIDSet := make(map[int64]struct{}, 4)
	for _, sIdx := range idx.SyncEvents {
		sev := &events[sIdx]
		if sev.Dur <= 0 {
			continue
		}
		ownerName := ""
		if owner := idx.OwnerCPUOp[sIdx]; owner >= 0 {
			ownerName = tr.EventName(events[owner])
		}
		allSyncSpans = append(allSyncSpans, syncSpan{
			start:     sev.TS,
			end:       sev.End(),
			evIdx:     sIdx,
			pid:       sev.PID,
			device:    sev.Device,
			hasDevice: sev.HasDevice(),
			ownerOp:   ownerName,
			api:       tr.EventName(*sev),
		})
		syncPIDSet[sev.PID] = struct{}{}
	}
	multiPIDSyncs := len(syncPIDSet) > 1

	// Per-device exact sweep-line analysis.
	devIDs := make([]int32, 0, len(devGPUEvents))
	for d := range devGPUEvents {
		devIDs = append(devIDs, d)
	}
	sort.Slice(devIDs, func(i, j int) bool { return devIDs[i] < devIDs[j] })

	var allBubbles []BubbleEvent
	devStepData := make([]deviceStepIntervals, 0, len(devIDs))
	rep.Devices = make([]DeviceBreakdown, 0, len(devIDs))

	for _, devID := range devIDs {
		evIndices := devGPUEvents[devID]
		// Sort by TS asc, Dur desc for gap neighbor lookup (generic slices.SortFunc, zero reflection).
		slices.SortFunc(evIndices, func(a, b int32) int {
			ea, eb := &events[a], &events[b]
			if c := cmp.Compare(ea.TS, eb.TS); c != 0 {
				return c
			}
			return cmp.Compare(eb.Dur, ea.Dur)
		})

		// Scope sync spans to this device/hostPID on multi-GPU/multi-rank traces.
		hostPID, hasHostPID := idx.DeviceHostPID[devID]
		syncSpans := allSyncSpans
		if len(devIDs) > 1 && len(allSyncSpans) > 0 {
			scoped := make([]syncSpan, 0, len(allSyncSpans))
			for _, sp := range allSyncSpans {
				if sp.hasDevice && sp.device != devID {
					continue
				}
				if multiPIDSyncs && hasHostPID && sp.pid != hostPID {
					continue
				}
				scoped = append(scoped, sp)
			}
			syncSpans = scoped
		}
		syncIntervalsRaw := make([]Interval, 0, len(syncSpans))
		for _, sp := range syncSpans {
			syncIntervalsRaw = append(syncIntervalsRaw, Interval{Start: sp.start, End: sp.end})
		}
		syncMerged := MergeIntervals(syncIntervalsRaw)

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
		commMerged := MergeIntervals(commRaw)
		memMerged := MergeIntervals(memRaw)
		otherMerged := MergeIntervals(otherRaw)

		var baseWindow []Interval
		var devStart, devEnd, win float64
		if len(clipWindows) > 0 {
			devClip := clipWindows
			if len(hostClipWindows) > 0 && len(allMerged) > 0 {
				dStart := hostClipWindows[0].Start
				if dropEnd, ok := maxDroppedPreStepEnd[devID]; ok && dropEnd > dStart {
					if dropEnd < allMerged[0].Start {
						dStart = dropEnd
					} else {
						dStart = allMerged[0].Start
					}
				}
				if dStart < clipWindows[0].End {
					devClip = []Interval{{Start: dStart, End: clipWindows[0].End}}
				}
			}
			baseWindow = devClip
			devStart = devClip[0].Start
			devEnd = devClip[len(devClip)-1].End
			win = TotalDuration(devClip)
			allMerged = IntersectIntervals(allMerged, devClip)
			compMerged = IntersectIntervals(compMerged, devClip)
			commMerged = IntersectIntervals(commMerged, devClip)
			memMerged = IntersectIntervals(memMerged, devClip)
			otherMerged = IntersectIntervals(otherMerged, devClip)
		} else {
			devStart = allMerged[0].Start
			devEnd = allMerged[len(allMerged)-1].End
			win = devEnd - devStart
			baseWindow = []Interval{{Start: devStart, End: devEnd}}
		}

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

		idleGaps := SubtractIntervals(baseWindow, allMerged)
		idleUs := TotalDuration(idleGaps)

		tb := TemporalBreakdown{
			WindowUs:              sanitizeFloat(win),
			ActiveGPUUs:           sanitizeFloat(activeUs),
			ActiveGPUPct:          pct(activeUs, win),
			IdleUs:                sanitizeFloat(idleUs),
			IdlePct:               pct(idleUs, win),
			ComputeUs:             sanitizeFloat(compUs),
			ComputePct:            pct(compUs, win),
			CommUs:                sanitizeFloat(commUs),
			CommPct:               pct(commUs, win),
			NonOverlappedCommUs:   sanitizeFloat(nonOverlappedCommUs),
			NonOverlappedCommPct:  pct(nonOverlappedCommUs, win),
			MemoryUs:              sanitizeFloat(memUs),
			MemoryPct:             pct(memUs, win),
			NonOverlappedMemUs:    sanitizeFloat(nonOverlappedMemUs),
			NonOverlappedMemPct:   pct(nonOverlappedMemUs, win),
			OtherGPUUs:            sanitizeFloat(otherUs),
			NonOverlappedOtherUs:  sanitizeFloat(nonOverlappedOtherUs),
			NonOverlappedOtherPct: pct(nonOverlappedOtherUs, win),
			CommComputeOverlapUs:  sanitizeFloat(overlapUs),
			CommComputeOverlapPct: pct(overlapUs, commUs),
			HasComm:               commUs > 0,
		}

		// Classify each idle gap into SyncStall / KernelWait / HostWait.
		var devIdle IdleBreakdown
		devIdle.TotalIdleUs = sanitizeFloat(idleUs)
		devIdle.TotalIdlePct = pct(idleUs, win)
		devIdle.GapCount = len(idleGaps)

		syncStallIntervals := make([]Interval, 0, len(syncSpans))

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

			// Determine host runtime launch time & negative clock skew status of next kernel.
			var nextLaunchTS float64
			hasNextLaunch := false
			hasNegClockSkew := false
			if nextIdx >= 0 && idx.RuntimeOfGPU[nextIdx] >= 0 {
				nextLaunchTS = events[idx.RuntimeOfGPU[nextIdx]].TS
				hasNextLaunch = true
				if lat := idx.LaunchLatencyUs[nextIdx]; !math.IsNaN(lat) && lat < 0 {
					hasNegClockSkew = true
				}
			}

			// Check for overlapping or immediately draining host-device sync call.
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
				directOverlap := IntersectDuration([]Interval{gap}, syncMerged)
				if hasNextLaunch && nextLaunchTS-sp.end > 2000.0 && directOverlap < gapDur*0.5 {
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
					if syncPart > 0 {
						syncStallIntervals = append(syncStallIntervals, Interval{Start: gap.Start, End: gap.Start + syncPart})
					}
					if syncPart >= gapDur-syncPart {
						bKind = BubbleSyncStall
					} else {
						bKind = BubbleHostWait
					}
				} else {
					bKind = BubbleSyncStall
					devIdle.SyncStallUs += gapDur
					syncStallIntervals = append(syncStallIntervals, gap)
				}
			} else {
				// Record non-sync short gaps (<= KernelWaitThresholdUs) where the host launched
				// the next kernel after the previous kernel finished (gap.Start < nextLaunchTS <= gap.End).
				// This is the exact overlap zone between kinetodiff's default classification (KernelWait)
				// and Meta HTA 0.5.0's precedence (HostWait when ts_runtime > prev_end_ts).
				if hasNextLaunch && !hasNegClockSkew &&
					nextLaunchTS > gap.Start && nextLaunchTS <= gap.End &&
					gapDur <= opts.KernelWaitThresholdUs {
					devIdle.LateLaunchShortGapUs += gapDur
				}

				if opts.HTACompatIdle {
					// Meta HTA 0.5.0 precedence for non-sync gaps:
					// 1) nextLaunchTS > gap.Start (without negative clock skew) -> HostWait
					// 2) gapDur <= KernelWaitThresholdUs -> KernelWait
					// 3) otherwise (long queued gap; HTA "other") -> HostWait to preserve 3-bucket v1.0 conservation.
					if hasNextLaunch && !hasNegClockSkew && nextLaunchTS > gap.Start {
						bKind = BubbleHostWait
						devIdle.HostWaitUs += gapDur
					} else if gapDur <= opts.KernelWaitThresholdUs {
						bKind = BubbleKernelWait
						devIdle.KernelWaitUs += gapDur
					} else {
						bKind = BubbleHostWait
						devIdle.HostWaitUs += gapDur
					}
				} else if gapDur <= opts.KernelWaitThresholdUs && (!hasNextLaunch || hasNegClockSkew || nextLaunchTS <= gap.End) {
					bKind = BubbleKernelWait
					devIdle.KernelWaitUs += gapDur
				} else {
					bKind = BubbleHostWait
					devIdle.HostWaitUs += gapDur
				}
			}

			if bKind != BubbleKernelWait || gapDur >= opts.KernelWaitThresholdUs*0.8 || len(devIdle.TopBubbles) < 40 {
				bev := BubbleEvent{
					DeviceID:   devID,
					StartUs:    sanitizeFloat(gap.Start),
					RelStartUs: sanitizeFloat(gap.Start - rep.GPUStartUs),
					DurUs:      sanitizeFloat(gapDur),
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

		devIdle.HostWaitUs = sanitizeFloat(devIdle.HostWaitUs)
		devIdle.KernelWaitUs = sanitizeFloat(devIdle.KernelWaitUs)
		devIdle.SyncStallUs = sanitizeFloat(devIdle.SyncStallUs)
		devIdle.LateLaunchShortGapUs = sanitizeFloat(devIdle.LateLaunchShortGapUs)
		devIdle.HTACompatIdle = opts.HTACompatIdle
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
			WindowStart: sanitizeFloat(devStart),
			WindowEnd:   sanitizeFloat(devEnd),
			Temporal:    tb,
			Idle:        devIdle,
		})

		devStepData = append(devStepData, deviceStepIntervals{
			DeviceID:         devID,
			ActiveIntervals:  allMerged,
			ComputeIntervals: compMerged,
			SyncStallGaps:    MergeIntervals(syncStallIntervals),
		})
	}

	// Aggregate global Temporal & Idle across devices.
	aggregateGlobalTemporalAndIdle(rep, allBubbles)

	// Per-step (ProfilerStep#*) performance & jitter breakdown (per-device averaged, consistent SyncStall, P1-10 gpuIncluded).
	rep.Steps = buildStepSummary(tr, rawSteps, devStepData, gpuIncluded, effectiveSkip)

	// Per-kernel (with occupancy, wave efficiency, bandwidth), small-kernel, per-CPU-op, and sync breakdowns.
	buildKernelAndOpBreakdowns(rep, tr, idx, devPropsByID, gpuIncluded, hostClipWindows)

	// Memory peak & spike attribution + per-device downsampled memory timeline + running-sum fallback.
	buildMemorySummary(rep, tr, idx, hostClipWindows)

	// Aggregated hierarchical Call-Tree / Flamegraph (full rollup up to depth 128).
	rep.CallTree = buildCallTree(tr, idx, gpuIncluded, hostClipWindows)

	// Compact interactive Timeline payload.
	rep.Timeline = buildTimelineData(rep, tr, idx, allBubbles, opts.MaxTimelineSpans, gpuIncluded, hostClipWindows)

	// Hardware Roofline & Arithmetic Intensity Engine (multi-GPU device spec aware).
	rep.Roofline = buildRooflineSummary(tr, idx, devPropsByID, gpuIncluded, clipWindows)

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
	var winSum, activeSum, idleSum, compSum, commSum, nonOvCommSum, memSum, nonOvMemSum, otherSum, nonOvOtherSum, ovSum float64
	var hostW, kernW, syncS, lateShortSum float64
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
		lateShortSum += d.Idle.LateLaunchShortGapUs
		gapCount += d.Idle.GapCount
	}
	n := float64(len(rep.Devices))
	rep.Temporal = TemporalBreakdown{
		WindowUs:              sanitizeFloat(winSum / n),
		ActiveGPUUs:           sanitizeFloat(activeSum / n),
		ActiveGPUPct:          pct(activeSum, winSum),
		IdleUs:                sanitizeFloat(idleSum / n),
		IdlePct:               pct(idleSum, winSum),
		ComputeUs:             sanitizeFloat(compSum / n),
		ComputePct:            pct(compSum, winSum),
		CommUs:                sanitizeFloat(commSum / n),
		CommPct:               pct(commSum, winSum),
		NonOverlappedCommUs:   sanitizeFloat(nonOvCommSum / n),
		NonOverlappedCommPct:  pct(nonOvCommSum, winSum),
		MemoryUs:              sanitizeFloat(memSum / n),
		MemoryPct:             pct(memSum, winSum),
		NonOverlappedMemUs:    sanitizeFloat(nonOvMemSum / n),
		NonOverlappedMemPct:   pct(nonOvMemSum, winSum),
		OtherGPUUs:            sanitizeFloat(otherSum / n),
		NonOverlappedOtherUs:  sanitizeFloat(nonOvOtherSum / n),
		NonOverlappedOtherPct: pct(nonOvOtherSum, winSum),
		CommComputeOverlapUs:  sanitizeFloat(ovSum / n),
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
		TotalIdleUs:          sanitizeFloat(idleSum / n),
		TotalIdlePct:         pct(idleSum, winSum),
		GapCount:             gapCount,
		HostWaitUs:           sanitizeFloat(hostW / n),
		HostWaitPct:          pct(hostW, winSum),
		HostWaitShare:        pct(hostW, idleSum),
		KernelWaitUs:         sanitizeFloat(kernW / n),
		KernelWaitPct:        pct(kernW, winSum),
		KernelWaitShare:      pct(kernW, idleSum),
		SyncStallUs:          sanitizeFloat(syncS / n),
		SyncStallPct:         pct(syncS, winSum),
		SyncStallShare:       pct(syncS, idleSum),
		LateLaunchShortGapUs: sanitizeFloat(lateShortSum / n),
		HTACompatIdle:        rep.Devices[0].Idle.HTACompatIdle,
		TopBubbles:           top,
	}
}

func overlapsClipWindows(clipWindows []Interval, start, end float64) bool {
	if len(clipWindows) == 0 {
		return true
	}
	return intersectSingleWindow(clipWindows, start, end) > 0
}

func buildKernelAndOpBreakdowns(rep *Report, tr *trace.Trace, idx *correlate.Index, devPropsByID map[int32]*trace.DeviceProperty, gpuIncluded []bool, clipWindows []Interval) {
	type kernelAcc struct {
		name         string
		class        string
		durs         []float64
		totalUs      float64
		latSum       float64
		latCount     int
		bytes        int64
		regs         int32
		shmem        int32
		grid         [3]int32
		block        [3]int32
		deviceID     int32
		hasDetail    bool
		maxDetailDur float64
		owners       map[string]int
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
		effDur := ev.Dur
		if len(clipWindows) > 0 {
			if ev.Kind.IsGPU() {
				if !gpuIncluded[i] {
					continue
				}
			}
			effDur = intersectSingleWindow(clipWindows, ev.TS, ev.End())
			if effDur <= 0 {
				continue
			}
		}

		// CPU Op aggregation
		if ev.Kind == trace.KindCPUOp {
			name := tr.EventName(*ev)
			if name == "" {
				continue
			}
			oa := getOp(name)
			oa.calls++
			oa.totalCPUUs += effDur
			selfUs := idx.SelfTimeUs[i]
			if len(clipWindows) > 0 && selfUs > effDur {
				selfUs = effDur
			}
			oa.selfCPUUs += selfUs
			if oa.inputDimsSamp == "" && ev.InputDimsID != 0 {
				oa.inputDimsSamp = tr.Strings.Get(ev.InputDimsID)
			}
		}

		// CUDA Runtime launch overhead & sync calls
		if ev.Kind == trace.KindCUDARuntime || ev.Kind == trace.KindCUDADriver {
			name := tr.EventName(*ev)
			if isLaunchAPI(name) {
				smallStats.HostLaunchTotalUs += effDur
				if owner := idx.OwnerCPUOp[i]; owner >= 0 {
					getOp(tr.EventName(events[owner])).hostLaunchUs += effDur
				}
			}
			if ev.IsSync() {
				ownerName := ""
				if owner := idx.OwnerCPUOp[i]; owner >= 0 {
					ownerName = tr.EventName(events[owner])
					oa := getOp(ownerName)
					oa.syncCount++
					oa.syncTotalUs += effDur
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
				sa.totalUs += effDur
				if effDur > sa.maxUs {
					sa.maxUs = effDur
				}
			}
		}

		// GPU Kernel / Memcpy / Memset aggregation
		if ev.Kind.IsGPU() {
			dev := ev.Device
			if !ev.HasDevice() {
				dev = 0
			}
			ka, ok := kMap[ev.NameID]
			if !ok {
				ka = &kernelAcc{
					name:     tr.EventName(*ev),
					class:    ev.KernelClass.String(),
					deviceID: dev,
					owners:   make(map[string]int, 4),
				}
				kMap[ev.NameID] = ka
			}
			ka.durs = append(ka.durs, effDur)
			ka.totalUs += effDur
			if ev.Bytes > 0 {
				if len(clipWindows) > 0 && ev.Dur > 0 && effDur < ev.Dur {
					ka.bytes += int64(math.Round(float64(ev.Bytes) * (effDur / ev.Dur)))
				} else {
					ka.bytes += ev.Bytes
				}
			}
			// Sample KernelDetail from the longest-duration invocation so tiny warmup shapes
			// never poison occupancy/wave efficiency metrics (Wave 4B P1-4).
			if !ka.hasDetail || effDur > ka.maxDetailDur {
				if kd, ok := tr.KernelDetailFor(*ev); ok {
					ka.regs = kd.RegistersPerThread
					ka.shmem = kd.SharedMemory
					ka.grid = kd.Grid
					ka.block = kd.Block
					ka.deviceID = dev
					ka.hasDetail = true
					ka.maxDetailDur = effDur
				}
			}
			if lat := idx.LaunchLatencyUs[i]; !math.IsNaN(lat) && lat >= 0 {
				ka.latSum += lat
				ka.latCount++
			}

			// Small-kernel fragmentation metrics (computed on kernel events).
			if ev.Kind == trace.KindKernel {
				smallStats.TotalKernels++
				totalKernelDur += effDur
				if effDur < 10.0 {
					smallStats.Under10UsCount++
				}
				if effDur < 20.0 {
					smallStats.Under20UsCount++
					under20UsTime += effDur
				}
				if effDur < 50.0 {
					smallStats.Under50UsCount++
				}
			}

			if owner := idx.OwnerCPUOp[i]; owner >= 0 {
				ownerName := tr.EventName(events[owner])
				ka.owners[ownerName]++
				oa := getOp(ownerName)
				oa.gpuCount++
				oa.gpuTotalUs += effDur
				if ev.Kind == trace.KindKernel && effDur < 20.0 {
					oa.smallCount++
				}
			}
		}
	}

	// Finalize SmallKernelStats.
	smallStats.KernelTotalUs = sanitizeFloat(totalKernelDur)
	smallStats.HostLaunchTotalUs = sanitizeFloat(smallStats.HostLaunchTotalUs)
	if smallStats.TotalKernels > 0 {
		tot := float64(smallStats.TotalKernels)
		smallStats.Under10UsPct = sanitizeFloat(float64(smallStats.Under10UsCount) / tot * 100.0)
		smallStats.Under20UsPct = sanitizeFloat(float64(smallStats.Under20UsCount) / tot * 100.0)
		smallStats.Under50UsPct = sanitizeFloat(float64(smallStats.Under50UsCount) / tot * 100.0)
	}
	smallStats.Under20UsTimeShare = pct(under20UsTime, totalKernelDur)
	if totalKernelDur > 0 {
		smallStats.LaunchOverheadRatio = sanitizeFloat(smallStats.HostLaunchTotalUs / totalKernelDur)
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
				TotalKernelUs:   sanitizeFloat(oa.gpuTotalUs),
				MeanKernelUs:    sanitizeFloat(meanK),
				HostLaunchUs:    sanitizeFloat(oa.hostLaunchUs),
				LaunchOverheadX: sanitizeFloat(ratio),
			})
		}
	}
	sort.Slice(launchOps, func(i, j int) bool {
		if launchOps[i].SmallCount != launchOps[j].SmallCount {
			return launchOps[i].SmallCount > launchOps[j].SmallCount
		}
		if launchOps[i].HostLaunchUs != launchOps[j].HostLaunchUs {
			return launchOps[i].HostLaunchUs > launchOps[j].HostLaunchUs
		}
		return launchOps[i].Name < launchOps[j].Name
	})
	if len(launchOps) > 10 {
		launchOps = launchOps[:10]
	}
	smallStats.TopLaunchBoundOps = launchOps
	rep.SmallKernels = smallStats

	// Finalize Kernels slice.
	// Use total active GPU time summed across ALL devices so ShareOfActivePct never inflates by N GPUs.
	var totalActiveAcrossDevicesUs float64
	for _, d := range rep.Devices {
		totalActiveAcrossDevicesUs += d.Temporal.ActiveGPUUs
	}
	activeDenom := totalActiveAcrossDevicesUs
	if activeDenom <= 0 {
		activeDenom = totalKernelDur
	}

	var fallbackDevProp *trace.DeviceProperty
	if len(tr.DeviceProps) > 0 {
		fallbackDevProp = &tr.DeviceProps[0]
	}

	rep.Kernels = make([]KernelStat, 0, len(kMap))
	for _, ka := range kMap {
		sort.Float64s(ka.durs)
		avgLat := 0.0
		if ka.latCount > 0 {
			avgLat = sanitizeFloat(ka.latSum / float64(ka.latCount))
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

		ks := KernelStat{
			Name:               ka.name,
			Class:              ka.class,
			Calls:              len(ka.durs),
			TotalUs:            sanitizeFloat(ka.totalUs),
			ShareOfActivePct:   pct(ka.totalUs, activeDenom),
			MeanUs:             sanitizeFloat(ka.totalUs / float64(len(ka.durs))),
			MinUs:              sanitizeFloat(ka.durs[0]),
			P50Us:              percentile(ka.durs, 0.50),
			P95Us:              percentile(ka.durs, 0.95),
			P99Us:              percentile(ka.durs, 0.99),
			MaxUs:              sanitizeFloat(ka.durs[len(ka.durs)-1]),
			AvgLaunchLatencyUs: avgLat,
			TotalBytes:         ka.bytes,
			RegistersPerThread: ka.regs,
			SharedMemoryBytes:  ka.shmem,
			SampleGrid:         ka.grid,
			SampleBlock:        ka.block,
			TopOwnerOps:        topOwners,
		}

		dp := devPropsByID[ka.deviceID]
		if dp == nil {
			dp = fallbackDevProp
		}
		computeKernelHardwareMetrics(&ks, dp)

		rep.Kernels = append(rep.Kernels, ks)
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
			meanCPU = sanitizeFloat(oa.totalCPUUs / float64(oa.calls))
		}
		rep.CPUOps = append(rep.CPUOps, CPUOpStat{
			Name:             oa.name,
			Calls:            oa.calls,
			TotalCPUUs:       sanitizeFloat(oa.totalCPUUs),
			SelfCPUUs:        sanitizeFloat(oa.selfCPUUs),
			MeanCPUUs:        meanCPU,
			GPUKernelCount:   oa.gpuCount,
			GPUKernelTotalUs: sanitizeFloat(oa.gpuTotalUs),
			SyncCount:        oa.syncCount,
			SyncTotalUs:      sanitizeFloat(oa.syncTotalUs),
			SmallKernelCount: oa.smallCount,
			InputDimsSample:  oa.inputDimsSamp,
		})
	}
	sort.Slice(rep.CPUOps, func(i, j int) bool {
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
			TotalUs:  sanitizeFloat(sa.totalUs),
			MeanUs:   sanitizeFloat(sa.totalUs / float64(sa.calls)),
			MaxUs:    sanitizeFloat(sa.maxUs),
			CallPath: sa.callPath,
		})
	}
	sort.Slice(rep.SyncCalls, func(i, j int) bool {
		if rep.SyncCalls[i].TotalUs != rep.SyncCalls[j].TotalUs {
			return rep.SyncCalls[i].TotalUs > rep.SyncCalls[j].TotalUs
		}
		if rep.SyncCalls[i].API != rep.SyncCalls[j].API {
			return rep.SyncCalls[i].API < rep.SyncCalls[j].API
		}
		return rep.SyncCalls[i].OwnerOp < rep.SyncCalls[j].OwnerOp
	})
}

// computeKernelHardwareMetrics computes theoretical warp occupancy, occupancy limiter,
// wave quantization efficiency, and achieved memcpy/memset bandwidth (GB/s).
func computeKernelHardwareMetrics(ks *KernelStat, dp *trace.DeviceProperty) {
	// Achieved bandwidth for memory transfers (GB/s = bytes / (us * 1000)).
	if (ks.Class == "memcpy" || ks.Class == "memset") && ks.TotalBytes > 0 && ks.TotalUs > 0 {
		ks.AchievedBandwidthGBs = sanitizeFloat(float64(ks.TotalBytes) / (ks.TotalUs * 1000.0))
	}

	// Grid total blocks (overflow-safe int64 multiplication).
	if ks.SampleGrid[0] > 0 {
		gx := int64(ks.SampleGrid[0])
		gy := int64(ks.SampleGrid[1])
		if gy <= 0 {
			gy = 1
		}
		gz := int64(ks.SampleGrid[2])
		if gz <= 0 {
			gz = 1
		}
		ks.TotalBlocks = mulInt64Safe(mulInt64Safe(gx, gy), gz)
	}

	if dp == nil || dp.MaxThreadsPerMP <= 0 || ks.SampleBlock[0] <= 0 {
		return
	}
	warpSize := dp.WarpSize
	if warpSize <= 0 {
		warpSize = 32
	}
	bx := int64(ks.SampleBlock[0])
	by := int64(ks.SampleBlock[1])
	if by <= 0 {
		by = 1
	}
	bz := int64(ks.SampleBlock[2])
	if bz <= 0 {
		bz = 1
	}
	tpb64 := mulInt64Safe(mulInt64Safe(bx, by), bz)
	if tpb64 <= 0 || tpb64 > int64(dp.MaxThreadsPerMP) {
		return
	}
	threadsPerBlock := int(tpb64)

	warpsPerBlock := (threadsPerBlock + warpSize - 1) / warpSize
	maxWarpsPerSM := dp.MaxThreadsPerMP / warpSize
	if maxWarpsPerSM <= 0 || warpsPerBlock <= 0 {
		return
	}

	// Architecture-aware max resident blocks per SM (sm_75 Turing = 16, sm_86/87 = 16, sm_89/120 = 24, sm_80/90/100 = 32).
	maxBlocksPerSM := 32
	if dp.ComputeMajor == 7 && dp.ComputeMinor == 5 {
		maxBlocksPerSM = 16
	} else if dp.ComputeMajor == 8 && (dp.ComputeMinor == 6 || dp.ComputeMinor == 7) {
		maxBlocksPerSM = 16
	} else if (dp.ComputeMajor == 8 && dp.ComputeMinor == 9) || dp.ComputeMajor == 12 {
		maxBlocksPerSM = 24
	}

	blocksByThreads := maxWarpsPerSM / warpsPerBlock
	limiter := "threads"
	if blocksByThreads > maxBlocksPerSM {
		blocksByThreads = maxBlocksPerSM
		limiter = "block_slots"
	}
	activeBlocks := blocksByThreads

	// NVIDIA 4-subpartition register-file occupancy (256-register allocation granularity per warp).
	if ks.RegistersPerThread > 0 && dp.RegsPerMP > 0 {
		regsPerWarp := int(ks.RegistersPerThread) * warpSize
		regsPerWarp = ((regsPerWarp + 255) / 256) * 256
		if regsPerWarp > 0 {
			regsPerSub := dp.RegsPerMP / 4
			if regsPerSub >= regsPerWarp {
				maxWarpsByRegs := (regsPerSub / regsPerWarp) * 4
				blocksByRegs := maxWarpsByRegs / warpsPerBlock
				if blocksByRegs < activeBlocks {
					activeBlocks = blocksByRegs
					limiter = "registers"
				}
			} else {
				activeBlocks = 0
				limiter = "registers"
			}
		}
	}

	// Shared memory limit with hardware allocation granularity rounding (256B on sm_7x, 128B on sm_8x+).
	if ks.SharedMemoryBytes > 0 && dp.SharedMemPerMP > 0 {
		gran := 128
		if dp.ComputeMajor == 7 {
			gran = 256
		}
		roundedShmem := ((int(ks.SharedMemoryBytes) + gran - 1) / gran) * gran
		if roundedShmem > 0 {
			blocksByShmem := dp.SharedMemPerMP / roundedShmem
			if blocksByShmem < activeBlocks {
				activeBlocks = blocksByShmem
				limiter = "shared_memory"
			}
		}
	}

	if activeBlocks < 1 {
		activeBlocks = 1
	}

	occ := float64(activeBlocks*warpsPerBlock) / float64(maxWarpsPerSM) * 100.0
	if occ > 100.0 {
		occ = 100.0
	}
	ks.TheoreticalOccupancyPct = sanitizeFloat(occ)
	ks.OccupancyLimiter = limiter

	// Wave quantization efficiency across SMs (overflow-safe).
	if ks.TotalBlocks > 0 && dp.NumSMs > 0 {
		fullWave := mulInt64Safe(int64(dp.NumSMs), int64(activeBlocks))
		if fullWave > 0 {
			waves := (ks.TotalBlocks-1)/fullWave + 1
			waveCap := mulInt64Safe(waves, fullWave)
			if waves > 0 && waveCap > 0 {
				ks.WaveEfficiencyPct = sanitizeFloat(float64(ks.TotalBlocks) / float64(waveCap) * 100.0)
			}
		}
	}
}

func mulInt64Safe(a, b int64) int64 {
	if a <= 0 || b <= 0 {
		return 0
	}
	if a > math.MaxInt64/b {
		return math.MaxInt64
	}
	return a * b
}

func pointInClipWindows(clipWindows []Interval, ts float64) bool {
	if len(clipWindows) == 0 {
		return true
	}
	for _, w := range clipWindows {
		if ts >= w.Start && ts <= w.End {
			return true
		}
	}
	return false
}

func buildMemorySummary(rep *Report, tr *trace.Trace, idx *correlate.Index, clipWindows []Interval) {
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

	byDev := make(map[int32][]trace.MemoryEvent, 4)
	for _, m := range tr.MemoryEvents {
		// When GPU memory events exist, exclude CPU (DeviceType==0) and unknown-device CPU events (DeviceType<0 && Device<0).
		if hasGPU && (m.DeviceType == 0 || (m.DeviceType < 0 && m.Device < 0)) {
			continue
		}
		dev := m.Device
		byDev[dev] = append(byDev[dev], m)
	}
	if len(byDev) == 0 {
		return
	}

	baseTS := rep.GPUStartUs
	if baseTS == 0 {
		baseTS = rep.TraceStartUs
	}

	devKeys := make([]int32, 0, len(byDev))
	for d := range byDev {
		devKeys = append(devKeys, d)
	}
	sort.Slice(devKeys, func(i, j int) bool { return devKeys[i] < devKeys[j] })

	type devMemResult struct {
		summary      DeviceMemorySummary
		peakEvent    trace.MemoryEvent
		hasPeakEvent bool
		maxAllocEv   trace.MemoryEvent
		hasMaxAlloc  bool
	}

	results := make([]devMemResult, 0, len(devKeys))
	bestDevIdx := 0
	totalFiltered := 0

	for _, dev := range devKeys {
		allEvs := byDev[dev]
		sort.SliceStable(allEvs, func(i, j int) bool {
			return allEvs[i].TS < allEvs[j].TS
		})

		hasExplicitTotal := false
		for _, m := range allEvs {
			if m.TotalAllocated > 0 || m.TotalReserved > 0 {
				hasExplicitTotal = true
				break
			}
		}

		// Accumulate running sum across all events so pre-window baseline is preserved,
		// then retain only events falling within clipWindows (if active).
		evs := make([]trace.MemoryEvent, 0, len(allEvs))
		allocSeries := make([]int64, 0, len(allEvs))
		resSeries := make([]int64, 0, len(allEvs))
		var running int64
		for _, m := range allEvs {
			var allocVal, resVal int64
			if hasExplicitTotal {
				allocVal = m.TotalAllocated
				resVal = m.TotalReserved
			} else {
				running += m.Bytes
				if running < 0 {
					running = 0
				}
				allocVal = running
				resVal = running
			}
			if !pointInClipWindows(clipWindows, m.TS) {
				continue
			}
			evs = append(evs, m)
			allocSeries = append(allocSeries, allocVal)
			resSeries = append(resSeries, resVal)
		}
		if len(evs) == 0 {
			continue
		}
		totalFiltered += len(evs)

		var dms DeviceMemorySummary
		dms.DeviceID = dev
		dms.EventCount = len(evs)
		dms.UsedRunningSum = !hasExplicitTotal

		peakIdx := -1
		maxSingleIdx := -1
		var peakReservedAtPeak int64
		for i, m := range evs {
			if allocSeries[i] > dms.PeakAllocatedBytes {
				dms.PeakAllocatedBytes = allocSeries[i]
				peakReservedAtPeak = resSeries[i]
				peakIdx = i
			}
			if resSeries[i] > dms.PeakReservedBytes {
				dms.PeakReservedBytes = resSeries[i]
			}
			if m.Bytes > dms.MaxSingleAllocBytes {
				dms.MaxSingleAllocBytes = m.Bytes
				maxSingleIdx = i
			}
		}

		if dms.PeakAllocatedBytes > 0 {
			res := dms.PeakReservedBytes
			if peakReservedAtPeak > 0 {
				res = peakReservedAtPeak
			}
			dms.FragmentationRatio = sanitizeFloat(float64(res) / float64(dms.PeakAllocatedBytes))
		}

		// Downsample per-device timeline to <= 200 points preserving exact peak point.
		const maxPoints = 200
		if len(evs) <= maxPoints {
			dms.Timeline = make([]MemorySamplePoint, len(evs))
			for i, m := range evs {
				dms.Timeline[i] = MemorySamplePoint{
					RelTSUs:        sanitizeFloat(m.TS - baseTS),
					AllocatedBytes: allocSeries[i],
					ReservedBytes:  resSeries[i],
				}
			}
		} else {
			step := float64(len(evs)-1) / float64(maxPoints-1)
			dms.Timeline = make([]MemorySamplePoint, 0, maxPoints+1)
			peakIncluded := false
			for i := 0; i < maxPoints; i++ {
				k := int(math.Round(float64(i) * step))
				if k == peakIdx {
					peakIncluded = true
				}
				dms.Timeline = append(dms.Timeline, MemorySamplePoint{
					RelTSUs:        sanitizeFloat(evs[k].TS - baseTS),
					AllocatedBytes: allocSeries[k],
					ReservedBytes:  resSeries[k],
				})
			}
			if !peakIncluded && peakIdx >= 0 {
				dms.Timeline = append(dms.Timeline, MemorySamplePoint{
					RelTSUs:        sanitizeFloat(evs[peakIdx].TS - baseTS),
					AllocatedBytes: allocSeries[peakIdx],
					ReservedBytes:  resSeries[peakIdx],
				})
				sort.Slice(dms.Timeline, func(i, j int) bool {
					return dms.Timeline[i].RelTSUs < dms.Timeline[j].RelTSUs
				})
			}
		}

		r := devMemResult{summary: dms}
		if peakIdx >= 0 {
			r.peakEvent = evs[peakIdx]
			r.hasPeakEvent = true
		}
		if maxSingleIdx >= 0 {
			r.maxAllocEv = evs[maxSingleIdx]
			r.hasMaxAlloc = true
		}
		results = append(results, r)

		if len(results) > 1 {
			curBest := results[bestDevIdx].summary
			if dms.PeakAllocatedBytes > curBest.PeakAllocatedBytes ||
				(dms.PeakAllocatedBytes == curBest.PeakAllocatedBytes && dms.MaxSingleAllocBytes > curBest.MaxSingleAllocBytes) {
				bestDevIdx = len(results) - 1
			}
		}
	}

	if len(results) == 0 {
		return
	}
	best := results[bestDevIdx]
	ms := MemorySummary{
		HasMemoryEvents:     true,
		EventCount:          totalFiltered,
		PeakAllocatedBytes:  best.summary.PeakAllocatedBytes,
		PeakReservedBytes:   best.summary.PeakReservedBytes,
		MaxSingleAllocBytes: best.summary.MaxSingleAllocBytes,
		FragmentationRatio:  best.summary.FragmentationRatio,
		PeakDevice:          best.summary.DeviceID,
		UsedRunningSum:      best.summary.UsedRunningSum,
		Timeline:            best.summary.Timeline,
	}
	if len(results) > 1 {
		ms.Devices = make([]DeviceMemorySummary, len(results))
		for i, r := range results {
			ms.Devices[i] = r.summary
		}
	}

	if best.hasPeakEvent {
		pm := best.peakEvent
		ms.PeakTimestampUs = sanitizeFloat(pm.TS)
		ms.PeakRelTimestampUs = sanitizeFloat(pm.TS - baseTS)
		if opIdx := idx.ActiveCPUOpAt(pm.PID, pm.TID, pm.TS); opIdx >= 0 {
			ms.PeakOp = tr.EventName(tr.Events[opIdx])
			ms.PeakCallPath = idx.CallPath(opIdx, true, 10)
		}
	}
	if best.hasMaxAlloc {
		mm := best.maxAllocEv
		if opIdx := idx.ActiveCPUOpAt(mm.PID, mm.TID, mm.TS); opIdx >= 0 {
			ms.MaxAllocOp = tr.EventName(tr.Events[opIdx])
		}
	}

	rep.Memory = ms
}

func buildCallTree(tr *trace.Trace, idx *correlate.Index, gpuIncluded []bool, clipWindows []Interval) *CallTreeNode {
	events := tr.Events
	n := len(events)
	if n == 0 {
		return nil
	}

	// Intrusive flat linked-list tree (firstChild/nextSibling) eliminates per-parent [][]int32 heap slices (P1-1).
	firstChild := make([]int32, n)
	nextSibling := make([]int32, n)
	for i := range firstChild {
		firstChild[i] = -1
		nextSibling[i] = -1
	}
	gpuDurOf := make([]float64, n)
	syncDurOf := make([]float64, n)
	effDurOf := make([]float64, n)
	includedHost := make([]bool, n)
	var roots []int32

	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete {
			continue
		}
		if ev.Kind.IsGPU() {
			if len(clipWindows) > 0 && !gpuIncluded[i] {
				continue
			}
			d := ev.Dur
			if len(clipWindows) > 0 {
				d = intersectSingleWindow(clipWindows, ev.TS, ev.End())
				if d <= 0 {
					continue
				}
			}
			if owner := idx.OwnerCPUOp[i]; owner >= 0 {
				gpuDurOf[owner] += d
				// P1-10: Retain pre-window owner & ancestor chain so clipped GPU time is never dropped!
				if len(clipWindows) > 0 && !includedHost[owner] {
					for a := owner; a >= 0 && !includedHost[a]; a = idx.ParentIdx[a] {
						ak := events[a].Kind
						if ak == trace.KindCPUOp || ak == trace.KindUserAnnotation || ak == trace.KindPythonFunc {
							includedHost[a] = true
						}
					}
				}
			}
			continue
		}
		if ev.Kind == trace.KindCUDARuntime || ev.Kind == trace.KindCUDADriver {
			if ev.IsSync() {
				d := ev.Dur
				if len(clipWindows) > 0 {
					d = intersectSingleWindow(clipWindows, ev.TS, ev.End())
					if d <= 0 {
						continue
					}
				}
				if owner := idx.OwnerCPUOp[i]; owner >= 0 {
					syncDurOf[owner] += d
				}
			}
			continue
		}
		if ev.Kind == trace.KindCPUOp || ev.Kind == trace.KindUserAnnotation || ev.Kind == trace.KindPythonFunc {
			d := ev.Dur
			if len(clipWindows) > 0 {
				d = intersectSingleWindow(clipWindows, ev.TS, ev.End())
				if d <= 0 {
					continue
				}
			}
			effDurOf[i] = d
			includedHost[i] = true
		}
	}

	for i := range events {
		if !includedHost[i] {
			continue
		}
		p := idx.ParentIdx[i]
		for p >= 0 && (!includedHost[p] || events[p].Kind == trace.KindCUDARuntime || events[p].Kind == trace.KindCUDADriver) {
			p = idx.ParentIdx[p]
		}
		if p >= 0 {
			nextSibling[i] = firstChild[p]
			firstChild[p] = int32(i)
		} else {
			roots = append(roots, int32(i))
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

	// Separate GPU/Sync rollup (depth up to 128) from visual tree depth cap (36)
	// so real 20-40 frame PyTorch with_stack=True traces roll up 100% accurately!
	const (
		maxRollupDepth = 128
		maxVisualDepth = 36
	)

	var rollupOnly func(evIdx int32, depth int) (float64, float64)
	rollupOnly = func(evIdx int32, depth int) (float64, float64) {
		g := gpuDurOf[evIdx]
		s := syncDurOf[evIdx]
		if depth < maxRollupDepth {
			for cIdx := firstChild[evIdx]; cIdx >= 0; cIdx = nextSibling[cIdx] {
				cg, cs := rollupOnly(cIdx, depth+1)
				g += cg
				s += cs
			}
		}
		return g, s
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
		d := effDurOf[evIdx]
		ag.node.TotalCPUUs += d
		selfUs := idx.SelfTimeUs[evIdx]
		if len(clipWindows) > 0 && selfUs > d {
			selfUs = d
		}
		ag.node.SelfCPUUs += selfUs

		subGPU := gpuDurOf[evIdx]
		subSync := syncDurOf[evIdx]
		if depth < maxVisualDepth {
			for cIdx := firstChild[evIdx]; cIdx >= 0; cIdx = nextSibling[cIdx] {
				cg, cs := walk(cIdx, ag, depth+1)
				subGPU += cg
				subSync += cs
			}
		} else if depth < maxRollupDepth {
			for cIdx := firstChild[evIdx]; cIdx >= 0; cIdx = nextSibling[cIdx] {
				cg, cs := rollupOnly(cIdx, depth+1)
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
		rootAgg.node.TotalCPUUs += effDurOf[rIdx]
		rootAgg.node.GPUUs += cg
		rootAgg.node.SyncUs += cs
		rootAgg.node.Calls++
	}

	var materialize func(a *aggNode, depth int) *CallTreeNode
	materialize = func(a *aggNode, depth int) *CallTreeNode {
		a.node.TotalCPUUs = sanitizeFloat(a.node.TotalCPUUs)
		a.node.SelfCPUUs = sanitizeFloat(a.node.SelfCPUUs)
		a.node.GPUUs = sanitizeFloat(a.node.GPUUs)
		a.node.SyncUs = sanitizeFloat(a.node.SyncUs)
		if len(a.childMap) == 0 || depth >= maxVisualDepth {
			return a.node
		}
		kids := make([]*aggNode, 0, len(a.childMap))
		for _, c := range a.childMap {
			kids = append(kids, c)
		}
		slices.SortFunc(kids, func(a, b *aggNode) int {
			wi := a.node.TotalCPUUs + a.node.GPUUs
			wj := b.node.TotalCPUUs + b.node.GPUUs
			if c := cmp.Compare(wj, wi); c != 0 {
				return c
			}
			return cmp.Compare(a.node.Name, b.node.Name)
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

func buildTimelineData(rep *Report, tr *trace.Trace, idx *correlate.Index, bubbles []BubbleEvent, maxSpans int, gpuIncluded []bool, clipWindows []Interval) TimelineData {
	events := tr.Events
	base := rep.GPUStartUs

	gpuIndices := make([]int32, 0, len(events)/3)
	for i := range events {
		ev := &events[i]
		if ev.Phase == trace.PhaseComplete && ev.Kind.IsGPU() && ev.Dur > 0 {
			if len(clipWindows) > 0 && !gpuIncluded[i] {
				continue
			}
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
			topBudget := maxSpans * 6 / 10
			strideBudget := maxSpans - topBudget

			// O(N log topBudget) min-heap selection avoids copying & sorting all GPU spans (P1-1).
			heap := make([]int32, 0, topBudget)
			siftUp := func(i int) {
				for i > 0 {
					p := (i - 1) >> 1
					if events[heap[i]].Dur >= events[heap[p]].Dur {
						break
					}
					heap[i], heap[p] = heap[p], heap[i]
					i = p
				}
			}
			siftDown := func(i int) {
				n := len(heap)
				for {
					l := (i << 1) + 1
					if l >= n {
						break
					}
					sm := l
					if r := l + 1; r < n && events[heap[r]].Dur < events[heap[l]].Dur {
						sm = r
					}
					if events[heap[i]].Dur <= events[heap[sm]].Dur {
						break
					}
					heap[i], heap[sm] = heap[sm], heap[i]
					i = sm
				}
			}
			for _, id := range gpuIndices {
				if len(heap) < topBudget {
					heap = append(heap, id)
					siftUp(len(heap) - 1)
				} else if topBudget > 0 && events[id].Dur > events[heap[0]].Dur {
					heap[0] = id
					siftDown(0)
				}
			}

			picked := make(map[int32]struct{}, maxSpans)
			for _, id := range heap {
				picked[id] = struct{}{}
			}

			slices.SortFunc(gpuIndices, func(a, b int32) int {
				if c := cmp.Compare(events[a].TS, events[b].TS); c != 0 {
					return c
				}
				return cmp.Compare(a, b)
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

		slices.SortFunc(selected, func(a, b int32) int {
			if c := cmp.Compare(events[a].TS, events[b].TS); c != 0 {
				return c
			}
			return cmp.Compare(a, b)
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
				RelStartUs: sanitizeFloat(ev.TS - base),
				DurUs:      sanitizeFloat(ev.Dur),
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
		syncs := make([]int32, 0, len(idx.SyncEvents))
		for _, sIdx := range idx.SyncEvents {
			ev := &events[sIdx]
			if len(clipWindows) > 0 && !overlapsClipWindows(clipWindows, ev.TS, ev.End()) {
				continue
			}
			syncs = append(syncs, sIdx)
		}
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
				RelStartUs: sanitizeFloat(ev.TS - base),
				DurUs:      sanitizeFloat(ev.Dur),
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

func sanitizeFloat(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return v
}

func pct(part, total float64) float64 {
	if total <= 0 || math.IsNaN(part) || math.IsInf(part, 0) || math.IsNaN(total) || math.IsInf(total, 0) {
		return 0
	}
	return sanitizeFloat((part / total) * 100.0)
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 {
		return sanitizeFloat(sorted[0])
	}
	pos := p * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sanitizeFloat(sorted[lo])
	}
	frac := pos - float64(lo)
	return sanitizeFloat(sorted[lo]*(1-frac) + sorted[hi]*frac)
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
