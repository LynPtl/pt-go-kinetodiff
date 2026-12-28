package analyze

import (
	"fmt"
	"sort"
	"strings"
)

// diagnose evaluates a completed Report and produces severity-ranked findings
// with exact metrics, top culprits, and actionable PyTorch/CUDA recommendations.
func diagnose(r *Report) []Finding {
	var findings []Finding

	// 1. Explicit Host-Device Sync Stalls
	var totalSyncHostUs float64
	var totalSyncCalls int
	for _, sc := range r.SyncCalls {
		totalSyncHostUs += sc.TotalUs
		totalSyncCalls += sc.Calls
	}
	if r.Idle.SyncStallPct >= 3.0 || (r.Idle.SyncStallPct >= 2.0 && r.Idle.SyncStallUs >= 2000.0) || (r.GPUWindowUs > 0 && totalSyncHostUs/r.GPUWindowUs*100 >= 12.0 && r.Idle.SyncStallPct >= 2.0) {
		sev := SeverityWarn
		if r.Idle.SyncStallPct >= 15.0 || r.Idle.SyncStallUs >= 20000.0 {
			sev = SeverityCritical
		}
		var ev []string
		for i := 0; i < len(r.SyncCalls) && i < 4; i++ {
			sc := r.SyncCalls[i]
			owner := sc.OwnerOp
			if owner == "" {
				owner = "<unattributed>"
			}
			ev = append(ev, fmt.Sprintf("%s in %s: %d calls, %.2f ms total (mean %.2f ms)",
				sc.API, owner, sc.Calls, sc.TotalUs/1000.0, sc.MeanUs/1000.0))
		}
		findings = append(findings, Finding{
			ID:       "sync_stall",
			Severity: sev,
			Category: "Synchronization",
			Title:    "Explicit Host-Device Synchronization Stalls",
			Metric:   fmt.Sprintf("%.1f%% GPU window (%.2f ms idle, %d sync calls)", r.Idle.SyncStallPct, r.Idle.SyncStallUs/1000.0, totalSyncCalls),
			Summary: fmt.Sprintf("Host-device synchronization calls drained the GPU execution queue and caused %.2f ms (%.1f%%) of GPU bubble time.",
				r.Idle.SyncStallUs/1000.0, r.Idle.SyncStallPct),
			Evidence:       ev,
			Recommendation: "Eliminate implicit GPU syncs in training/inference loops (.item(), .cpu(), .numpy(), Python print/logging on CUDA tensors, dynamic bool tensor checks). Use tensor.to(device, non_blocking=True) with pin_memory=True and defer scalar metric logging across N steps.",
		})
	}

	// 2. Host Wait / CPU Starvation GPU Bubbles
	if r.Idle.HostWaitPct >= 10.0 {
		sev := SeverityWarn
		if r.Idle.HostWaitPct >= 25.0 {
			sev = SeverityCritical
		}
		var ev []string
		shown := 0
		for _, b := range r.Idle.TopBubbles {
			if b.Kind != BubbleHostWait {
				continue
			}
			ev = append(ev, fmt.Sprintf("Gap @ +%.2f ms: %.2f ms idle (between %s -> %s)",
				b.RelStartUs/1000.0, b.DurUs/1000.0, shortName(b.PrevKernel, 40), shortName(b.NextKernel, 40)))
			shown++
			if shown >= 4 {
				break
			}
		}
		findings = append(findings, Finding{
			ID:       "host_wait_starvation",
			Severity: sev,
			Category: "GPU Idle / Starvation",
			Title:    "GPU Starved Waiting on Host (CPU / DataLoader / Python Overhead)",
			Metric:   fmt.Sprintf("%.1f%% GPU window (%.2f ms Host Wait)", r.Idle.HostWaitPct, r.Idle.HostWaitUs/1000.0),
			Summary: fmt.Sprintf("The GPU was idle waiting on host kernel submissions for %.2f ms (%.1f%% of GPU window, %.1f%% of all idle time).",
				r.Idle.HostWaitUs/1000.0, r.Idle.HostWaitPct, r.Idle.HostWaitShare),
			Evidence:       ev,
			Recommendation: "Profile CPU DataLoader/preprocessing latency; increase DataLoader num_workers, enable pin_memory=True and persistent_workers=True, prefetch batches on a dedicated CUDA stream, and reduce Python/GIL dispatch overhead with torch.compile or CUDA Graphs.",
		})
	}

	// 3. Small-Kernel Fragmentation & Launch-Bound Execution
	if r.SmallKernels.TotalKernels >= 50 && (r.SmallKernels.Under20UsPct >= 40.0 || r.SmallKernels.LaunchOverheadRatio >= 0.35 || r.Idle.KernelWaitPct >= 8.0) {
		sev := SeverityWarn
		if r.SmallKernels.Under10UsPct >= 50.0 || r.SmallKernels.LaunchOverheadRatio >= 0.75 {
			sev = SeverityCritical
		}
		var ev []string
		ev = append(ev, fmt.Sprintf("%d/%d kernels (%.1f%%) <20us; %d (%.1f%%) <10us; launch overhead ratio %.2fx",
			r.SmallKernels.Under20UsCount, r.SmallKernels.TotalKernels, r.SmallKernels.Under20UsPct,
			r.SmallKernels.Under10UsCount, r.SmallKernels.Under10UsPct, r.SmallKernels.LaunchOverheadRatio))
		for i := 0; i < len(r.SmallKernels.TopLaunchBoundOps) && i < 3; i++ {
			op := r.SmallKernels.TopLaunchBoundOps[i]
			ev = append(ev, fmt.Sprintf("Op %s: %d kernels (mean %.1f us), host launch %.2f ms vs GPU %.2f ms",
				op.Name, op.KernelCount, op.MeanKernelUs, op.HostLaunchUs/1000.0, op.TotalKernelUs/1000.0))
		}
		findings = append(findings, Finding{
			ID:       "small_kernel_fragmentation",
			Severity: sev,
			Category: "Kernel Launch Overhead",
			Title:    "Small-Kernel Fragmentation & CPU Launch-Bound Execution",
			Metric:   fmt.Sprintf("%.1f%% kernels <20us (%.1f%% <10us), %.2fx launch ratio", r.SmallKernels.Under20UsPct, r.SmallKernels.Under10UsPct, r.SmallKernels.LaunchOverheadRatio),
			Summary: fmt.Sprintf("High volume of tiny GPU kernels causes %.1f%% Kernel Wait gaps and heavy cudaLaunchKernel CPU overhead.",
				r.Idle.KernelWaitPct),
			Evidence:       ev,
			Recommendation: "Fuse pointwise/elementwise chains with torch.compile (Inductor) or custom Triton kernels, use fused optimizers (AdamW(fused=True)), and capture static decode/forward steps with torch.cuda.CUDAGraph.",
		})
	}

	// 4. Poor Communication-Computation Overlap
	if r.Temporal.HasComm && r.Temporal.CommPct >= 5.0 && r.Temporal.CommComputeOverlapPct < 60.0 {
		sev := SeverityWarn
		if r.Temporal.NonOverlappedCommPct >= 15.0 || r.Temporal.CommComputeOverlapPct < 25.0 {
			sev = SeverityCritical
		}
		var ev []string
		for _, k := range r.Kernels {
			if k.Class == "communication" {
				ev = append(ev, fmt.Sprintf("%s: %d calls, %.2f ms total (mean %.2f ms)",
					shortName(k.Name, 60), k.Calls, k.TotalUs/1000.0, k.MeanUs/1000.0))
				if len(ev) >= 3 {
					break
				}
			}
		}
		findings = append(findings, Finding{
			ID:       "poor_comm_overlap",
			Severity: sev,
			Category: "Distributed Communication",
			Title:    "Exposed Collective Communication (Low Comm-Compute Overlap)",
			Metric:   fmt.Sprintf("%.1f%% comm-compute overlap (%.1f%% non-overlapped comm)", r.Temporal.CommComputeOverlapPct, r.Temporal.NonOverlappedCommPct),
			Summary: fmt.Sprintf("Only %.1f%% of %.2f ms collective communication overlapped with compute, leaving %.2f ms (%.1f%% of GPU window) exposed.",
				r.Temporal.CommComputeOverlapPct, r.Temporal.CommUs/1000.0, r.Temporal.NonOverlappedCommUs/1000.0, r.Temporal.NonOverlappedCommPct),
			Evidence:       ev,
			Recommendation: "Tune DDP bucket_cap_mb / FSDP limit_all_gathers and backward_prefetch=BACKWARD_PRE, launch collectives asynchronously (async_op=True) on dedicated NCCL streams, and avoid barrier/sync calls between compute and communication.",
		})
	}

	// 5. Memory Fragmentation / Peak VRAM Spike Attribution
	if r.Memory.HasMemoryEvents && r.Memory.PeakAllocatedBytes > 0 {
		if r.Memory.FragmentationRatio >= 1.50 && r.Memory.PeakReservedBytes >= 256*1024*1024 {
			ev := []string{
				fmt.Sprintf("Peak allocated: %s, peak reserved: %s (%.2fx fragmentation)",
					FormatBytes(r.Memory.PeakAllocatedBytes), FormatBytes(r.Memory.PeakReservedBytes), r.Memory.FragmentationRatio),
			}
			if r.Memory.PeakOp != "" {
				ev = append(ev, fmt.Sprintf("Active op at peak: %s (%s)", r.Memory.PeakOp, strings.Join(r.Memory.PeakCallPath, " > ")))
			}
			findings = append(findings, Finding{
				ID:       "memory_fragmentation",
				Severity: SeverityWarn,
				Category: "GPU Memory",
				Title:    "Elevated Caching Allocator Fragmentation (Reserved >> Allocated)",
				Metric:   fmt.Sprintf("%.2fx reserved/allocated (%s reserved)", r.Memory.FragmentationRatio, FormatBytes(r.Memory.PeakReservedBytes)),
				Summary: fmt.Sprintf("PyTorch CUDA caching allocator reserved %.2fx more VRAM than peak live allocations.",
					r.Memory.FragmentationRatio),
				Evidence:       ev,
				Recommendation: "Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to reduce allocator fragmentation, avoid variable-shape intermediate buffers where possible, or apply activation checkpointing on the peak operator.",
			})
		} else if r.Memory.PeakOp != "" {
			findings = append(findings, Finding{
				ID:             "memory_peak_attribution",
				Severity:       SeverityInfo,
				Category:       "GPU Memory",
				Title:          "Peak GPU Memory Attribution",
				Metric:         fmt.Sprintf("%s allocated (%s reserved)", FormatBytes(r.Memory.PeakAllocatedBytes), FormatBytes(r.Memory.PeakReservedBytes)),
				Summary:        fmt.Sprintf("Peak allocated memory occurred during %s at +%.2f ms.", r.Memory.PeakOp, r.Memory.PeakRelTimestampUs/1000.0),
				Evidence:       []string{fmt.Sprintf("Call path: %s", strings.Join(r.Memory.PeakCallPath, " > "))},
				Recommendation: "If VRAM-constrained, target activation checkpointing or lower-precision intermediates at this operator.",
			})
		}
	}

	// 6. High Step-to-Step Jitter (ProfilerStep#* variance)
	if r.Steps.HasSteps && r.Steps.StepCount >= 3 && r.Steps.JitterCVPct >= 15.0 {
		sev := SeverityWarn
		if r.Steps.JitterCVPct >= 30.0 {
			sev = SeverityCritical
		}
		var slowest StepStat
		for _, st := range r.Steps.Steps {
			if st.EffectiveUs > slowest.EffectiveUs {
				slowest = st
			}
		}
		findings = append(findings, Finding{
			ID:       "step_jitter",
			Severity: sev,
			Category: "Step Variance / Jitter",
			Title:    "High Step-to-Step Execution Jitter Across ProfilerSteps",
			Metric:   fmt.Sprintf("CV %.1f%% (mean %.2f ms, max %.2f ms in %s)", r.Steps.JitterCVPct, r.Steps.MeanStepUs/1000.0, slowest.EffectiveUs/1000.0, slowest.Name),
			Summary: fmt.Sprintf("Iteration latency varied significantly across %d steps (min %.2f ms, P50 %.2f ms, max %.2f ms).",
				r.Steps.StepCount, r.Steps.MinStepUs/1000.0, r.Steps.P50StepUs/1000.0, r.Steps.MaxStepUs/1000.0),
			Evidence: []string{
				fmt.Sprintf("Slowest step %s: %.2f ms (GPU active %.1f%%, idle %.1f%%)", slowest.Name, slowest.EffectiveUs/1000.0, slowest.GPUActivePct, slowest.IdlePct),
			},
			Recommendation: "Skip warmup iterations before profiling, check intermittent DataLoader stalls, Python GC pauses (gc.disable() / manual collection), or dynamic tensor shapes triggering re-compilation / allocator retries.",
		})
	}

	// 7. Trace Integrity Warning (Truncated tail / unclosed B events)
	if r.TraceStats.TruncatedTail || r.TraceStats.UnclosedBEvents > 0 {
		findings = append(findings, Finding{
			ID:             "trace_integrity_warning",
			Severity:       SeverityInfo,
			Category:       "Trace Integrity",
			Title:          "Partial or Truncated Trace Recovered",
			Metric:         fmt.Sprintf("%d warnings", len(r.TraceStats.Warnings)),
			Summary:        "The trace contained a truncated tail or unclosed B/E spans; kinetodiff recovered all valid preceding events.",
			Evidence:       r.TraceStats.Warnings,
			Recommendation: "Ensure profiler context exits cleanly (with torch.profiler.profile(...) as prof:) before process termination so the final trace footer flushes completely.",
		})
	}

	// 7. Healthy GPU utilization callout if no CRITICAL/WARN findings fired.
	hasProblem := false
	for _, f := range findings {
		if f.Severity == SeverityCritical || f.Severity == SeverityWarn {
			hasProblem = true
			break
		}
	}
	if !hasProblem && r.GPUWindowUs > 0 {
		findings = append(findings, Finding{
			ID:             "healthy_gpu_utilization",
			Severity:       SeverityInfo,
			Category:       "Summary",
			Title:          "Healthy GPU Execution Efficiency",
			Metric:         fmt.Sprintf("%.1f%% GPU active (%.1f%% compute, %.1f%% idle)", r.Temporal.ActiveGPUPct, r.Temporal.ComputePct, r.Temporal.IdlePct),
			Summary:        "No critical host starvation, sync stalls, launch fragmentation, or exposed communication bottlenecks detected.",
			Recommendation: "Focus next optimizations on top individual compute kernels (Tensor Core occupancy, FP8/BF16 mixed precision, FlashAttention, or memory bandwidth).",
		})
	}

	// Sort findings by severity (CRITICAL > WARN > INFO), preserving relative order.
	sevRank := map[Severity]int{SeverityCritical: 0, SeverityWarn: 1, SeverityInfo: 2}
	sort.SliceStable(findings, func(i, j int) bool {
		return sevRank[findings[i].Severity] < sevRank[findings[j].Severity]
	})
	return findings
}

// FormatBytes returns a compact human-readable byte string (B, KiB, MiB, GiB).
func FormatBytes(b int64) string {
	const (
		KiB = 1024
		MiB = 1024 * KiB
		GiB = 1024 * MiB
	)
	switch {
	case b >= GiB:
		return fmt.Sprintf("%.2f GiB", float64(b)/float64(GiB))
	case b >= MiB:
		return fmt.Sprintf("%.1f MiB", float64(b)/float64(MiB))
	case b >= KiB:
		return fmt.Sprintf("%.1f KiB", float64(b)/float64(KiB))
	default:
		return fmt.Sprintf("%d B", b)
	}
}

func shortName(s string, maxLen int) string {
	if s == "" {
		return "<none>"
	}
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen-3] + "..."
}
