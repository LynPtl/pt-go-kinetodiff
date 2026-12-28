package report

import (
	"fmt"
	"io"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
)

// WriteAnalyzeMarkdown writes a GitHub-flavored Markdown report for a single trace.
func WriteAnalyzeMarkdown(w io.Writer, rep *analyze.Report, topN int) error {
	if topN <= 0 {
		topN = 15
	}
	var b strings.Builder
	t := rep.Temporal

	fmt.Fprintf(&b, "## kinetodiff Performance Analysis: %s\n\n", mdCode(rep.TraceName))
	fmt.Fprintf(&b, "| Metric | Value |\n|---|---:|\n")
	fmt.Fprintf(&b, "| GPU Execution Window | **%.2f ms** |\n", rep.GPUWindowUs/1000.0)
	fmt.Fprintf(&b, "| Trace Wall Time | %.2f ms |\n", rep.WallTimeUs/1000.0)
	fmt.Fprintf(&b, "| GPU Active | **%.1f%%** (%.2f ms) |\n", t.ActiveGPUPct, t.ActiveGPUUs/1000.0)
	fmt.Fprintf(&b, "| Compute | %.1f%% (%.2f ms) |\n", t.ComputePct, t.ComputeUs/1000.0)
	fmt.Fprintf(&b, "| GPU Idle (Bubbles) | **%.1f%%** (%.2f ms) |\n", t.IdlePct, t.IdleUs/1000.0)
	fmt.Fprintf(&b, "| Idle Breakdown | Host Wait %.1f%% / Sync Stall %.1f%% / Kernel Wait %.1f%% |\n",
		rep.Idle.HostWaitPct, rep.Idle.SyncStallPct, rep.Idle.KernelWaitPct)
	if t.HasComm {
		fmt.Fprintf(&b, "| Comm-Compute Overlap | **%.1f%%** (%.2f ms / %.2f ms) |\n",
			t.CommComputeOverlapPct, t.CommComputeOverlapUs/1000.0, t.CommUs/1000.0)
	}
	fmt.Fprintf(&b, "| Small Kernels (<20us) | %.1f%% (%d / %d, launch ratio %.2fx) |\n",
		rep.SmallKernels.Under20UsPct, rep.SmallKernels.Under20UsCount, rep.SmallKernels.TotalKernels, rep.SmallKernels.LaunchOverheadRatio)
	if rep.Memory.HasMemoryEvents {
		fmt.Fprintf(&b, "| Peak Allocated VRAM | **%s** (Reserved %s, Peak Op: %s) |\n",
			analyze.FormatBytes(rep.Memory.PeakAllocatedBytes),
			analyze.FormatBytes(rep.Memory.PeakReservedBytes),
			mdCode(orNone(rep.Memory.PeakOp)))
	}
	if rep.Steps.HasSteps {
		fmt.Fprintf(&b, "| Per-Step Latency (%d steps) | Mean **%.2f ms** / P50 %.2f ms / P95 %.2f ms / Jitter CV **%.1f%%** |\n",
			rep.Steps.StepCount, rep.Steps.MeanStepUs/1000.0, rep.Steps.P50StepUs/1000.0,
			rep.Steps.P95StepUs/1000.0, rep.Steps.JitterCVPct)
	}
	if rep.Roofline.HasRoofline {
		rl := rep.Roofline
		fmt.Fprintf(&b, "| GPU Hardware Roofline | **%.1f TFLOPS** (%.1f%% MFU, %d compute-bound / %d memory-bound on %s) |\n",
			rl.WeightedTFLOPS, rl.WeightedMFUPct, rl.ComputeBoundCount, rl.MemoryBoundCount, mdEscape(rl.GPU.Name))
	}

	if len(rep.Findings) > 0 {
		fmt.Fprintf(&b, "\n### Root-Cause Findings\n\n")
		for _, f := range rep.Findings {
			fmt.Fprintf(&b, "- **[%s] %s** — %s\n  %s\n", f.Severity, mdEscape(f.Title), mdCode(f.Metric), mdEscape(f.Summary))
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "  - %s\n", mdEscape(ev))
			}
			fmt.Fprintf(&b, "  - *Recommendation:* %s\n", mdEscape(f.Recommendation))
		}
	}

	if len(rep.Kernels) > 0 {
		hasHW := false
		for i := 0; i < len(rep.Kernels) && i < topN; i++ {
			if rep.Kernels[i].TheoreticalOccupancyPct > 0 || rep.Kernels[i].AchievedBandwidthGBs > 0 {
				hasHW = true
				break
			}
		}
		fmt.Fprintf(&b, "\n### Top GPU Kernels\n\n")
		if hasHW {
			fmt.Fprintf(&b, "| Kernel | Class | Calls | Total (ms) | Share | Mean (us) | P95 (us) | Occ / BW |\n")
			fmt.Fprintf(&b, "|---|---|---:|---:|---:|---:|---:|---:|\n")
		} else {
			fmt.Fprintf(&b, "| Kernel | Class | Calls | Total (ms) | Share | Mean (us) | P95 (us) | P99 (us) |\n")
			fmt.Fprintf(&b, "|---|---|---:|---:|---:|---:|---:|---:|\n")
		}
		for i := 0; i < len(rep.Kernels) && i < topN; i++ {
			k := rep.Kernels[i]
			if hasHW {
				fmt.Fprintf(&b, "| %s | %s | %d | %.2f | %.1f%% | %.1f | %.1f | %s |\n",
					mdCode(trunc(k.Name, 64)), mdEscape(k.Class), k.Calls, k.TotalUs/1000.0, k.ShareOfActivePct, k.MeanUs, k.P95Us, formatKernelHW(k))
			} else {
				fmt.Fprintf(&b, "| %s | %s | %d | %.2f | %.1f%% | %.1f | %.1f | %.1f |\n",
					mdCode(trunc(k.Name, 64)), mdEscape(k.Class), k.Calls, k.TotalUs/1000.0, k.ShareOfActivePct, k.MeanUs, k.P95Us, k.P99Us)
			}
		}
	}

	if rep.Roofline.HasRoofline && len(rep.Roofline.Points) > 0 {
		rl := rep.Roofline
		fmt.Fprintf(&b, "\n### GPU Hardware Roofline (%s: %.0f TFLOPS FP16 / %.0f GB/s HBM, Ridge %.0f F/B)\n\n",
			mdEscape(rl.GPU.Name), rl.GPU.PeakFP16TFLOPS, rl.GPU.PeakHBMBandwidthGBs, rl.GPU.RidgePointFP16)
		fmt.Fprintf(&b, "| Kernel | Op | Prec | TFLOPS | MFU %% | AI (F/B) | BW (GB/s) | Bound |\n")
		fmt.Fprintf(&b, "|---|---|---|---:|---:|---:|---:|---|\n")
		limit := topN
		if limit > 10 {
			limit = 10
		}
		for i := 0; i < len(rl.Points) && i < limit; i++ {
			p := rl.Points[i]
			fmt.Fprintf(&b, "| %s | %s | %s | %.2f | %.1f%% | %.1f | %.1f | %s |\n",
				mdCode(trunc(p.KernelName, 48)), mdCode(p.OwnerOp), p.Precision,
				p.AchievedTFLOPS, p.HardwareMFUPct, p.ArithmeticIntensity, p.AchievedBandwidthGBs, p.Bound)
		}
	}

	_, err := io.WriteString(w, b.String())
	return err
}

// WriteDiffMarkdown writes a GitHub PR Comment ready Markdown TraceDiff + CI Gate report.
func WriteDiffMarkdown(w io.Writer, dr *diff.DiffReport, topN int) error {
	if topN <= 0 {
		topN = 15
	}
	var b strings.Builder

	headerBadge := "NEUTRAL"
	if dr.Executive.GPUWindowDeltaPct <= -2.0 {
		headerBadge = fmt.Sprintf("FASTER (%.2fx)", dr.Executive.SpeedupFactor)
	} else if dr.Executive.GPUWindowDeltaPct >= 2.0 {
		headerBadge = fmt.Sprintf("REGRESSED (%+.1f%%)", dr.Executive.GPUWindowDeltaPct)
	}
	if dr.Gate != nil && dr.Gate.Evaluated {
		if dr.Gate.Passed {
			headerBadge = "CI GATE PASSED"
		} else {
			headerBadge = "CI GATE FAILED"
		}
	}

	fmt.Fprintf(&b, "## kinetodiff Performance Diff — %s\n\n", headerBadge)
	fmt.Fprintf(&b, "- **Baseline:** %s\n", mdCode(dr.BaselineName))
	fmt.Fprintf(&b, "- **Candidate:** %s\n", mdCode(dr.CandidateName))
	fmt.Fprintf(&b, "- **Speedup:** **%.2fx** (GPU window `%+.2f ms` / `%+.1f%%`)\n\n",
		dr.Executive.SpeedupFactor, dr.Executive.GPUWindowDeltaUs/1000.0, dr.Executive.GPUWindowDeltaPct)

	if dr.Gate != nil && dr.Gate.Evaluated {
		fmt.Fprintf(&b, "### CI Regression Gate\n\n")
		fmt.Fprintf(&b, "| Status | Rule | Actual | Threshold | Details |\n|---|---|---|---|---|\n")
		for _, r := range dr.Gate.Rules {
			st := "PASS"
			if !r.Passed {
				st = "**FAIL**"
			}
			fmt.Fprintf(&b, "| %s | %s | %s | %s | %s |\n",
				st, mdCode(r.Rule), mdCode(r.Actual), mdCode(r.Threshold), mdEscape(r.Message))
		}
		fmt.Fprintf(&b, "\n")
	}

	fmt.Fprintf(&b, "### Executive KPI Summary\n\n")
	fmt.Fprintf(&b, "| Metric | Baseline | Candidate | Delta | Status |\n|---|---:|---:|---:|---|\n")
	for _, k := range dr.Executive.KPIs {
		pctStr := fmtDeltaPct(k.DeltaPct, k.DeltaPctNA, k.Cand > 0)
		fmt.Fprintf(&b, "| %s | %.2f %s | %.2f %s | %+.2f %s (%s) | %s |\n",
			mdEscape(k.Name), k.Base, k.Unit, k.Cand, k.Unit, k.Delta, k.Unit, pctStr, strings.ToUpper(k.Status))
	}

	if len(dr.Findings) > 0 {
		fmt.Fprintf(&b, "\n### Root-Cause Diff Findings\n\n")
		for _, f := range dr.Findings {
			fmt.Fprintf(&b, "- **[%s] %s** (%s): %s\n", f.Severity, mdEscape(f.Title), mdCode(f.Metric), mdEscape(f.Summary))
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "  - %s\n", mdEscape(ev))
			}
		}
	}

	if len(dr.Kernels) > 0 {
		fmt.Fprintf(&b, "\n### Top Kernel Changes\n\n")
		fmt.Fprintf(&b, "| Kernel | Status | Base (ms) | Cand (ms) | Delta (ms) | Delta %% | Calls |\n")
		fmt.Fprintf(&b, "|---|---|---:|---:|---:|---:|---:|\n")
		for i := 0; i < len(dr.Kernels) && i < topN; i++ {
			k := dr.Kernels[i]
			pctStr := fmtDeltaPct(k.DeltaTotalPct, k.DeltaPctNA, k.CandTotalUs > 0)
			fmt.Fprintf(&b, "| %s | %s | %.2f | %.2f | %+.2f | %s | %d -> %d |\n",
				mdCode(trunc(k.Name, 56)), k.Status, k.BaseTotalUs/1000.0, k.CandTotalUs/1000.0,
				k.DeltaTotalUs/1000.0, pctStr, k.BaseCalls, k.CandCalls)
		}
	}

	if len(dr.CPUOps) > 0 {
		fmt.Fprintf(&b, "\n<details>\n<summary>Top CPU Operator Changes (click to expand)</summary>\n\n")
		fmt.Fprintf(&b, "| CPU Operator | Status | GPU Delta (ms) | CPU Delta (ms) | Sync Delta (ms) |\n")
		fmt.Fprintf(&b, "|---|---|---:|---:|---:|\n")
		for i := 0; i < len(dr.CPUOps) && i < topN; i++ {
			o := dr.CPUOps[i]
			fmt.Fprintf(&b, "| %s | %s | %+.2f | %+.2f | %+.2f |\n",
				mdCode(trunc(o.Name, 52)), o.Status, o.DeltaGPUUs/1000.0, o.DeltaCPUUs/1000.0, o.DeltaSyncUs/1000.0)
		}
		fmt.Fprintf(&b, "\n</details>\n")
	}

	_, err := io.WriteString(w, b.String())
	return err
}

// mdEscape safely escapes untrusted trace text embedded in GitHub-Flavored Markdown prose/tables,
// preventing table breakage, inline code breakout, and raw HTML injection.
func mdEscape(s string) string {
	s = strings.ReplaceAll(s, "\r", "")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\\", "\\\\")
	s = strings.ReplaceAll(s, "|", "\\|")
	s = strings.ReplaceAll(s, "`", "\\`")
	s = strings.ReplaceAll(s, "<", "&lt;")
	s = strings.ReplaceAll(s, ">", "&gt;")
	return s
}

// mdCode renders s as a GFM inline code span with a dynamic multi-backtick fence
// strictly longer than any backtick run inside s, safe for table cells and PR comments.
func mdCode(s string) string {
	if s == "" {
		s = "<unnamed>"
	}
	s = strings.ReplaceAll(s, "\r", "")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\\", "\\\\")
	s = strings.ReplaceAll(s, "|", "\\|")
	maxRun := 0
	curRun := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '`' {
			curRun++
			if curRun > maxRun {
				maxRun = curRun
			}
		} else {
			curRun = 0
		}
	}
	fence := strings.Repeat("`", maxRun+1)
	if len(s) > 0 && (s[0] == '`' || s[len(s)-1] == '`' || s[0] == ' ' || s[len(s)-1] == ' ') {
		return fence + " " + s + " " + fence
	}
	return fence + s + fence
}

func fmtDeltaPct(v float64, na bool, candPos bool) string {
	if na {
		if candPos {
			return "new"
		}
		return "N/A"
	}
	return fmt.Sprintf("%+.1f%%", v)
}

func formatKernelHW(k analyze.KernelStat) string {
	if k.AchievedBandwidthGBs > 0 {
		return fmt.Sprintf("%.1f GB/s", k.AchievedBandwidthGBs)
	}
	if k.TheoreticalOccupancyPct > 0 {
		if k.WaveEfficiencyPct > 0 {
			return fmt.Sprintf("%.0f%% / w%.0f%%", k.TheoreticalOccupancyPct, k.WaveEfficiencyPct)
		}
		return fmt.Sprintf("%.0f%%", k.TheoreticalOccupancyPct)
	}
	return "-"
}
