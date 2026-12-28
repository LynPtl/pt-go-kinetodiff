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

	fmt.Fprintf(&b, "## kinetodiff Performance Analysis: `%s`\n\n", mdEscape(rep.TraceName))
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
		fmt.Fprintf(&b, "| Peak Allocated VRAM | **%s** (Reserved %s, Peak Op: `%s`) |\n",
			analyze.FormatBytes(rep.Memory.PeakAllocatedBytes),
			analyze.FormatBytes(rep.Memory.PeakReservedBytes),
			mdEscape(orNone(rep.Memory.PeakOp)))
	}
	if rep.Steps.HasSteps {
		fmt.Fprintf(&b, "| Per-Step Latency (%d steps) | Mean **%.2f ms** / P50 %.2f ms / P95 %.2f ms / Jitter CV **%.1f%%** |\n",
			rep.Steps.StepCount, rep.Steps.MeanStepUs/1000.0, rep.Steps.P50StepUs/1000.0,
			rep.Steps.P95StepUs/1000.0, rep.Steps.JitterCVPct)
	}

	if len(rep.Findings) > 0 {
		fmt.Fprintf(&b, "\n### Root-Cause Findings\n\n")
		for _, f := range rep.Findings {
			fmt.Fprintf(&b, "- **[%s] %s** — `%s`\n  %s\n", f.Severity, mdEscape(f.Title), mdEscape(f.Metric), mdEscape(f.Summary))
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "  - %s\n", mdEscape(ev))
			}
			fmt.Fprintf(&b, "  - *Recommendation:* %s\n", mdEscape(f.Recommendation))
		}
	}

	if len(rep.Kernels) > 0 {
		fmt.Fprintf(&b, "\n### Top GPU Kernels\n\n")
		fmt.Fprintf(&b, "| Kernel | Class | Calls | Total (ms) | Share | Mean (us) | P95 (us) | P99 (us) |\n")
		fmt.Fprintf(&b, "|---|---|---:|---:|---:|---:|---:|---:|\n")
		for i := 0; i < len(rep.Kernels) && i < topN; i++ {
			k := rep.Kernels[i]
			fmt.Fprintf(&b, "| `%s` | %s | %d | %.2f | %.1f%% | %.1f | %.1f | %.1f |\n",
				mdEscape(trunc(k.Name, 64)), k.Class, k.Calls, k.TotalUs/1000.0, k.ShareOfActivePct, k.MeanUs, k.P95Us, k.P99Us)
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
	fmt.Fprintf(&b, "- **Baseline:** `%s`\n", mdEscape(dr.BaselineName))
	fmt.Fprintf(&b, "- **Candidate:** `%s`\n", mdEscape(dr.CandidateName))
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
			fmt.Fprintf(&b, "| %s | `%s` | `%s` | `%s` | %s |\n",
				st, r.Rule, r.Actual, r.Threshold, mdEscape(r.Message))
		}
		fmt.Fprintf(&b, "\n")
	}

	fmt.Fprintf(&b, "### Executive KPI Summary\n\n")
	fmt.Fprintf(&b, "| Metric | Baseline | Candidate | Delta | Status |\n|---|---:|---:|---:|---|\n")
	for _, k := range dr.Executive.KPIs {
		fmt.Fprintf(&b, "| %s | %.2f %s | %.2f %s | %+.2f %s (%+.1f%%) | %s |\n",
			k.Name, k.Base, k.Unit, k.Cand, k.Unit, k.Delta, k.Unit, k.DeltaPct, strings.ToUpper(k.Status))
	}

	if len(dr.Findings) > 0 {
		fmt.Fprintf(&b, "\n### Root-Cause Diff Findings\n\n")
		for _, f := range dr.Findings {
			fmt.Fprintf(&b, "- **[%s] %s** (`%s`): %s\n", f.Severity, mdEscape(f.Title), mdEscape(f.Metric), mdEscape(f.Summary))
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
			fmt.Fprintf(&b, "| `%s` | %s | %.2f | %.2f | %+.2f | %+.1f%% | %d -> %d |\n",
				mdEscape(trunc(k.Name, 56)), k.Status, k.BaseTotalUs/1000.0, k.CandTotalUs/1000.0,
				k.DeltaTotalUs/1000.0, k.DeltaTotalPct, k.BaseCalls, k.CandCalls)
		}
	}

	if len(dr.CPUOps) > 0 {
		fmt.Fprintf(&b, "\n<details>\n<summary>Top CPU Operator Changes (click to expand)</summary>\n\n")
		fmt.Fprintf(&b, "| CPU Operator | Status | GPU Delta (ms) | CPU Delta (ms) | Sync Delta (ms) |\n")
		fmt.Fprintf(&b, "|---|---|---:|---:|---:|\n")
		for i := 0; i < len(dr.CPUOps) && i < topN; i++ {
			o := dr.CPUOps[i]
			fmt.Fprintf(&b, "| `%s` | %s | %+.2f | %+.2f | %+.2f |\n",
				mdEscape(trunc(o.Name, 52)), o.Status, o.DeltaGPUUs/1000.0, o.DeltaCPUUs/1000.0, o.DeltaSyncUs/1000.0)
		}
		fmt.Fprintf(&b, "\n</details>\n")
	}

	_, err := io.WriteString(w, b.String())
	return err
}

func mdEscape(s string) string {
	s = strings.ReplaceAll(s, "|", "\\|")
	s = strings.ReplaceAll(s, "\n", " ")
	return s
}
