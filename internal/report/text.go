package report

import (
	"fmt"
	"io"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
)

// WriteAnalyzeText writes a clean, aligned terminal report for single-trace analysis.
func WriteAnalyzeText(w io.Writer, rep *analyze.Report, topN int) error {
	if topN <= 0 {
		topN = 15
	}
	var b strings.Builder

	fmt.Fprintf(&b, "================================================================================\n")
	fmt.Fprintf(&b, " KINETODIFF TRACE ANALYSIS: %s\n", rep.TraceName)
	fmt.Fprintf(&b, "================================================================================\n")
	fmt.Fprintf(&b, "  Trace Wall Time     : %10.2f ms   |  Parsed Events : %d (%d memory)\n",
		rep.WallTimeUs/1000.0, rep.TraceStats.CompleteEvents, rep.TraceStats.MemoryEvents)
	fmt.Fprintf(&b, "  GPU Execution Window: %10.2f ms   |  GPUs Detected : %d\n",
		rep.GPUWindowUs/1000.0, len(rep.Devices))
	if rep.ClippedToSteps {
		fmt.Fprintf(&b, "  Window Alignment    : Clipped to ProfilerSteps (warmup skipped: %d)\n", rep.SkippedWarmupSteps)
	}
	fmt.Fprintf(&b, "  CUPTI Correlation   : %d/%d GPU events linked (%d attributed to CPU ops)\n",
		rep.CorrelateStats.CorrelatedGPUEvents, rep.CorrelateStats.TotalGPUEvents, rep.CorrelateStats.AttributedGPUEvents)
	if rep.CorrelateStats.CorrelatedGPUEvents > 0 {
		fmt.Fprintf(&b, "  Launch Queue Latency: mean %.1f us | P50 %.1f us | P95 %.1f us | P99 %.1f us\n",
			rep.CorrelateStats.MeanLaunchLatencyUs, rep.CorrelateStats.P50LaunchLatencyUs,
			rep.CorrelateStats.P95LaunchLatencyUs, rep.CorrelateStats.P99LaunchLatencyUs)
	}

	// Temporal Breakdown
	t := rep.Temporal
	fmt.Fprintf(&b, "\n--- GPU TEMPORAL BREAKDOWN (EXACT SWEEP-LINE UNION) ----------------------------\n")
	writeBarRow(&b, "GPU Active (Total)", t.ActiveGPUUs/1000.0, t.ActiveGPUPct)
	writeBarRow(&b, "  Compute", t.ComputeUs/1000.0, t.ComputePct)
	writeBarRow(&b, "  Non-Overlapped Comm", t.NonOverlappedCommUs/1000.0, t.NonOverlappedCommPct)
	writeBarRow(&b, "  Non-Overlapped Mem", t.NonOverlappedMemUs/1000.0, t.NonOverlappedMemPct)
	writeBarRow(&b, "GPU Idle (Bubbles)", t.IdleUs/1000.0, t.IdlePct)
	writeBarRow(&b, "  Host Wait", rep.Idle.HostWaitUs/1000.0, rep.Idle.HostWaitPct)
	writeBarRow(&b, "  Sync Stall", rep.Idle.SyncStallUs/1000.0, rep.Idle.SyncStallPct)
	writeBarRow(&b, "  Kernel Wait", rep.Idle.KernelWaitUs/1000.0, rep.Idle.KernelWaitPct)
	if rep.Idle.HTACompatIdle || rep.Idle.LateLaunchShortGapUs > 0 {
		mode := "default (short gaps -> Kernel Wait)"
		if rep.Idle.HTACompatIdle {
			mode = "hta-compat (late-launch short gaps -> Host Wait)"
		}
		fmt.Fprintf(&b, "  Idle Classification : %s | Late-launch short gaps: %.2f ms\n",
			mode, rep.Idle.LateLaunchShortGapUs/1000.0)
	}
	if t.HasComm {
		fmt.Fprintf(&b, "  Comm-Compute Overlap: %.1f%% (%.2f ms overlapped of %.2f ms total comm)\n",
			t.CommComputeOverlapPct, t.CommComputeOverlapUs/1000.0, t.CommUs/1000.0)
	}

	// Small Kernels & Memory
	sk := rep.SmallKernels
	fmt.Fprintf(&b, "\n--- LAUNCH & MEMORY SUMMARY ----------------------------------------------------\n")
	fmt.Fprintf(&b, "  Kernels: %d total | <10us: %d (%.1f%%) | <20us: %d (%.1f%%) | Launch Ratio: %.2fx\n",
		sk.TotalKernels, sk.Under10UsCount, sk.Under10UsPct, sk.Under20UsCount, sk.Under20UsPct, sk.LaunchOverheadRatio)
	if rep.Memory.HasMemoryEvents {
		fmt.Fprintf(&b, "  VRAM Peak: %s allocated | %s reserved (%.2fx frag) | Peak Op: %s\n",
			analyze.FormatBytes(rep.Memory.PeakAllocatedBytes),
			analyze.FormatBytes(rep.Memory.PeakReservedBytes),
			rep.Memory.FragmentationRatio,
			orNone(rep.Memory.PeakOp))
	}

	// Per-Step Breakdown
	if rep.Steps.HasSteps {
		st := rep.Steps
		fmt.Fprintf(&b, "\n--- PER-STEP PERFORMANCE & JITTER (%d ProfilerSteps) ----------------------------\n", st.StepCount)
		fmt.Fprintf(&b, "  Mean: %.2f ms | P50: %.2f ms | P95: %.2f ms | Max: %.2f ms | Jitter CV: %.1f%%\n",
			st.MeanStepUs/1000.0, st.P50StepUs/1000.0, st.P95StepUs/1000.0, st.MaxStepUs/1000.0, st.JitterCVPct)
		fmt.Fprintf(&b, "  %-18s %10s %10s %9s %9s %9s %8s\n",
			"Step", "Dur(ms)", "Active%", "Comp%", "Idle%", "Sync(ms)", "Kernels")
		for _, s := range st.Steps {
			fmt.Fprintf(&b, "  %-18s %10.2f %9.1f%% %8.1f%% %8.1f%% %9.2f %8d\n",
				trunc(s.Name, 18), s.EffectiveUs/1000.0, s.GPUActivePct, s.ComputePct,
				s.IdlePct, s.SyncStallUs/1000.0, s.KernelCount)
		}
	}

	// Hardware Roofline Summary
	if rep.Roofline.HasRoofline {
		rl := rep.Roofline
		fmt.Fprintf(&b, "\n--- GPU HARDWARE ROOFLINE (%s) -----------------------------------\n", rl.GPU.Name)
		fmt.Fprintf(&b, "  Peak FP16: %.0f TFLOPS | Peak HBM: %.0f GB/s | Ridge: %.1f F/B | Weighted: %.2f TFLOPS (%.1f%% MFU)\n",
			rl.GPU.PeakFP16TFLOPS, rl.GPU.PeakHBMBandwidthGBs, rl.GPU.RidgePointFP16, rl.WeightedTFLOPS, rl.WeightedMFUPct)
		fmt.Fprintf(&b, "  Analyzed: %d kernels (%d compute-bound, %d memory-bound) | Mean AI: %.1f FLOPs/Byte\n",
			rl.AnalyzedKernels, rl.ComputeBoundCount, rl.MemoryBoundCount, rl.MeanIntensity)
		fmt.Fprintf(&b, "  %-32s %-18s %7s %7s %7s %13s\n", "Kernel", "Op", "TFLOPS", "MFU%", "AI", "Bound")
		limit := topN
		if limit > 8 {
			limit = 8
		}
		for i := 0; i < len(rl.Points) && i < limit; i++ {
			p := rl.Points[i]
			fmt.Fprintf(&b, "  %-32s %-18s %7.2f %6.1f%% %7.1f %13s\n",
				trunc(p.KernelName, 32), trunc(p.OwnerOp, 18), p.AchievedTFLOPS, p.HardwareMFUPct, p.ArithmeticIntensity, p.Bound)
		}
	}

	// Findings
	if len(rep.Findings) > 0 {
		fmt.Fprintf(&b, "\n--- AUTOMATED ROOT-CAUSE FINDINGS ----------------------------------------------\n")
		for _, f := range rep.Findings {
			fmt.Fprintf(&b, "  [%s] %s (%s)\n", f.Severity, f.Title, f.Metric)
			fmt.Fprintf(&b, "     %s\n", f.Summary)
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "     - %s\n", ev)
			}
			fmt.Fprintf(&b, "     Fix: %s\n", f.Recommendation)
		}
	}

	// Top Kernels
	if len(rep.Kernels) > 0 {
		hasHW := false
		for i := 0; i < len(rep.Kernels) && i < topN; i++ {
			if rep.Kernels[i].TheoreticalOccupancyPct > 0 || rep.Kernels[i].AchievedBandwidthGBs > 0 {
				hasHW = true
				break
			}
		}
		fmt.Fprintf(&b, "\n--- TOP GPU KERNELS ------------------------------------------------------------\n")
		if hasHW {
			fmt.Fprintf(&b, "  %-38s %-7s %6s %9s %6s %8s %8s %11s\n",
				"Kernel", "Class", "Calls", "Total(ms)", "Share", "Mean(us)", "P95(us)", "Occ/BW")
		} else {
			fmt.Fprintf(&b, "  %-42s %-7s %6s %9s %6s %8s %8s %8s\n",
				"Kernel", "Class", "Calls", "Total(ms)", "Share", "Mean(us)", "P95(us)", "P99(us)")
		}
		for i := 0; i < len(rep.Kernels) && i < topN; i++ {
			k := rep.Kernels[i]
			if hasHW {
				fmt.Fprintf(&b, "  %-38s %-7s %6d %9.2f %5.1f%% %8.1f %8.1f %11s\n",
					trunc(k.Name, 38), trunc(k.Class, 7), k.Calls, k.TotalUs/1000.0,
					k.ShareOfActivePct, k.MeanUs, k.P95Us, formatKernelHW(k))
			} else {
				fmt.Fprintf(&b, "  %-42s %-7s %6d %9.2f %5.1f%% %8.1f %8.1f %8.1f\n",
					trunc(k.Name, 42), trunc(k.Class, 7), k.Calls, k.TotalUs/1000.0,
					k.ShareOfActivePct, k.MeanUs, k.P95Us, k.P99Us)
			}
		}
	}

	// Top CPU Ops
	if len(rep.CPUOps) > 0 {
		fmt.Fprintf(&b, "\n--- TOP CPU OPERATORS (WITH ATTRIBUTED GPU & SYNC) -----------------------------\n")
		fmt.Fprintf(&b, "  %-36s %6s %9s %9s %9s %9s\n",
			"CPU Operator", "Calls", "CPU(ms)", "Self(ms)", "GPU(ms)", "Sync(ms)")
		for i := 0; i < len(rep.CPUOps) && i < topN; i++ {
			o := rep.CPUOps[i]
			fmt.Fprintf(&b, "  %-36s %6d %9.2f %9.2f %9.2f %9.2f\n",
				trunc(o.Name, 36), o.Calls, o.TotalCPUUs/1000.0, o.SelfCPUUs/1000.0,
				o.GPUKernelTotalUs/1000.0, o.SyncTotalUs/1000.0)
		}
	}

	_, err := io.WriteString(w, b.String())
	return err
}

// WriteDiffText writes a clean terminal Before/After TraceDiff & CI Gate report.
func WriteDiffText(w io.Writer, dr *diff.DiffReport, topN int) error {
	if topN <= 0 {
		topN = 15
	}
	var b strings.Builder

	fmt.Fprintf(&b, "================================================================================\n")
	fmt.Fprintf(&b, " KINETODIFF TRACE DIFF\n")
	fmt.Fprintf(&b, "  Baseline : %s\n", dr.BaselineName)
	fmt.Fprintf(&b, "  Candidate: %s\n", dr.CandidateName)
	fmt.Fprintf(&b, "  Speedup  : %.2fx (GPU window %+.2f ms / %+.1f%%)\n",
		dr.Executive.SpeedupFactor, dr.Executive.GPUWindowDeltaUs/1000.0, dr.Executive.GPUWindowDeltaPct)
	fmt.Fprintf(&b, "================================================================================\n")

	// CI Gate Verdict
	if dr.Gate != nil && dr.Gate.Evaluated {
		verdict := "PASS"
		if !dr.Gate.Passed {
			verdict = "FAIL"
		}
		fmt.Fprintf(&b, "\n--- CI REGRESSION GATE: [%s] (%d passed, %d failed) -------------------------\n",
			verdict, dr.Gate.PassedCount, dr.Gate.FailedCount)
		for _, r := range dr.Gate.Rules {
			tag := "PASS"
			if !r.Passed {
				tag = "FAIL"
			}
			fmt.Fprintf(&b, "  [%s] %-26s actual=%-14s limit=%-12s %s\n",
				tag, r.Rule, r.Actual, r.Threshold, r.Message)
		}
	}

	// Executive KPIs
	fmt.Fprintf(&b, "\n--- EXECUTIVE KPI DELTA --------------------------------------------------------\n")
	fmt.Fprintf(&b, "  %-24s %11s %11s %12s %10s %10s\n",
		"Metric", "Baseline", "Candidate", "Delta", "Delta%", "Status")
	for _, k := range dr.Executive.KPIs {
		pctStr := fmtDeltaPct(k.DeltaPct, k.DeltaPctNA, k.Cand > 0)
		fmt.Fprintf(&b, "  %-24s %9.2f%-2s %9.2f%-2s %+10.2f%-2s %10s %10s\n",
			k.Name, k.Base, k.Unit, k.Cand, k.Unit, k.Delta, k.Unit, pctStr, strings.ToUpper(k.Status))
	}

	// Category Diff
	fmt.Fprintf(&b, "\n--- GPU TEMPORAL CATEGORY DIFF -------------------------------------------------\n")
	fmt.Fprintf(&b, "  %-26s %10s %10s %11s %9s\n", "Category", "Base(ms)", "Cand(ms)", "Delta(ms)", "Delta(pp)")
	for _, c := range dr.Categories {
		fmt.Fprintf(&b, "  %-26s %10.2f %10.2f %+11.2f %+8.1fpp\n",
			c.Category, c.BaseUs/1000.0, c.CandUs/1000.0, c.DeltaUs/1000.0, c.DeltaPP)
	}

	// Diff Findings
	if len(dr.Findings) > 0 {
		fmt.Fprintf(&b, "\n--- DIFF ROOT-CAUSE FINDINGS ---------------------------------------------------\n")
		for _, f := range dr.Findings {
			fmt.Fprintf(&b, "  [%s] %s (%s)\n", f.Severity, f.Title, f.Metric)
			fmt.Fprintf(&b, "     %s\n", f.Summary)
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "     - %s\n", ev)
			}
		}
	}

	// Top Kernel Diffs
	if len(dr.Kernels) > 0 {
		fmt.Fprintf(&b, "\n--- TOP KERNEL DELTAS (BY IMPACT) ----------------------------------------------\n")
		fmt.Fprintf(&b, "  %-38s %-9s %9s %9s %10s %8s %9s\n",
			"Kernel", "Status", "Base(ms)", "Cand(ms)", "Delta(ms)", "Delta%", "Calls")
		for i := 0; i < len(dr.Kernels) && i < topN; i++ {
			k := dr.Kernels[i]
			pctStr := fmtDeltaPct(k.DeltaTotalPct, k.DeltaPctNA, k.CandTotalUs > 0)
			fmt.Fprintf(&b, "  %-38s %-9s %9.2f %9.2f %+10.2f %8s %4d->%-4d\n",
				trunc(k.Name, 38), string(k.Status), k.BaseTotalUs/1000.0, k.CandTotalUs/1000.0,
				k.DeltaTotalUs/1000.0, pctStr, k.BaseCalls, k.CandCalls)
		}
	}

	// Top CPU Op Diffs
	if len(dr.CPUOps) > 0 {
		fmt.Fprintf(&b, "\n--- TOP CPU OPERATOR DELTAS ----------------------------------------------------\n")
		fmt.Fprintf(&b, "  %-34s %-9s %10s %10s %10s\n",
			"CPU Operator", "Status", "dGPU(ms)", "dCPU(ms)", "dSync(ms)")
		for i := 0; i < len(dr.CPUOps) && i < topN; i++ {
			o := dr.CPUOps[i]
			fmt.Fprintf(&b, "  %-34s %-9s %+10.2f %+10.2f %+10.2f\n",
				trunc(o.Name, 34), string(o.Status), o.DeltaGPUUs/1000.0, o.DeltaCPUUs/1000.0, o.DeltaSyncUs/1000.0)
		}
	}

	_, err := io.WriteString(w, b.String())
	return err
}

func writeBarRow(b *strings.Builder, label string, ms, pctVal float64) {
	const barW = 24
	filled := int((pctVal / 100.0) * barW)
	if filled < 0 {
		filled = 0
	}
	if filled > barW {
		filled = barW
	}
	bar := strings.Repeat("#", filled) + strings.Repeat(".", barW-filled)
	fmt.Fprintf(b, "  %-22s %9.2f ms (%5.1f%%) [%s]\n", label, ms, pctVal, bar)
}

func trunc(s string, maxLen int) string {
	runes := []rune(s)
	if len(runes) <= maxLen {
		return s
	}
	if maxLen <= 3 {
		return string(runes[:maxLen])
	}
	return string(runes[:maxLen-3]) + "..."
}

func orNone(s string) string {
	if s == "" {
		return "<none>"
	}
	return s
}
