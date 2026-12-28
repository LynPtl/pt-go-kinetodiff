package report

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"fmt"
	"html"
	"io"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trend"
	"github.com/LynPtl/pt-go-kinetodiff/internal/version"
)

//go:embed assets/trend.html
var trendHTMLTemplate string

type trendHTMLPayload struct {
	Mode         string             `json:"mode"`
	Version      string             `json:"version"`
	TotalKernels int                `json:"total_kernels"`
	Trend        *trend.TrendReport `json:"trend"`
}

// WriteTrendJSON writes a formatted JSON representation of a TrendReport.
func WriteTrendJSON(w io.Writer, tr *trend.TrendReport) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(tr)
}

// WriteTrendHTML renders a self-contained, air-gapped interactive Longitudinal Trend HTML dashboard.
func WriteTrendHTML(w io.Writer, tr *trend.TrendReport) error {
	return WriteTrendHTMLWithLimit(w, tr, DefaultHTMLMaxTableRows)
}

// WriteTrendHTMLWithLimit renders a Trend HTML dashboard capping embedded kernels to maxKernels
// (<= 0 uses DefaultHTMLMaxTableRows) without mutating the caller's TrendReport.
func WriteTrendHTMLWithLimit(w io.Writer, tr *trend.TrendReport, maxKernels int) error {
	if maxKernels <= 0 {
		maxKernels = DefaultHTMLMaxTableRows
	}
	trimmed := tr
	totalKernels := 0
	if tr != nil {
		totalKernels = len(tr.Kernels)
		if len(tr.Kernels) > maxKernels {
			cp := *tr
			cp.Kernels = tr.Kernels[:maxKernels]
			trimmed = &cp
		}
	}
	payload := trendHTMLPayload{
		Mode:         "trend",
		Version:      version.Version,
		TotalKernels: totalKernels,
		Trend:        trimmed,
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(true)
	if err := enc.Encode(payload); err != nil {
		return fmt.Errorf("marshal trend HTML payload: %w", err)
	}
	safeJSON := strings.ReplaceAll(buf.String(), "</", `<\/`)
	title := fmt.Sprintf("kinetodiff Trend (%d runs) — %s", trimmed.RunCount, trimmed.SeriesName)

	replacer := strings.NewReplacer(
		"__TITLE__", html.EscapeString(title),
		"__DATA_JSON__", safeJSON,
	)
	_, err := replacer.WriteString(w, trendHTMLTemplate)
	return err
}

// WriteTrendText writes a clean, aligned terminal report for longitudinal trend & change-point analysis.
func WriteTrendText(w io.Writer, tr *trend.TrendReport, topN int) error {
	if topN <= 0 {
		topN = 15
	}
	var b strings.Builder
	prim := tr.Metrics["primary_latency"]
	idle := tr.Metrics["idle_pct"]
	vram, hasVRAM := tr.Metrics["peak_vram_mib"]

	fmt.Fprintf(&b, "================================================================================\n")
	fmt.Fprintf(&b, " KINETODIFF LONGITUDINAL TREND: %s (%d runs)\n", tr.SeriesName, tr.RunCount)
	fmt.Fprintf(&b, "================================================================================\n")
	if tr.RunCount > 0 {
		fmt.Fprintf(&b, "  Window              : %s -> %s (%d runs)\n",
			tr.Runs[0].Label, tr.Runs[tr.RunCount-1].Label, tr.RunCount)
	}
	primPctStr := fmtDeltaPct(prim.CumulativePct, prim.CumulativePctNA, prim.Latest > 0)
	fmt.Fprintf(&b, "  Primary Metric      : %s: %.2f -> %.2f %s (%+.2f %s / %s) | Slope: %+.2f%%/run (R^2=%.2f)\n",
		prim.Name, prim.First, prim.Latest, prim.Unit, prim.CumulativeDelta, prim.Unit,
		primPctStr, prim.SlopePctPerRun, prim.R2)
	fmt.Fprintf(&b, "  GPU Idle / Bubble   : %.1f%% -> %.1f%% (%+.1f pp) | Slope: %+.2f pp/run (R^2=%.2f)\n",
		idle.First, idle.Latest, idle.CumulativeDelta, idle.SlopePerRun, idle.R2)
	if hasVRAM {
		vramPctStr := fmtDeltaPct(vram.CumulativePct, vram.CumulativePctNA, vram.Latest > 0)
		fmt.Fprintf(&b, "  Peak Allocated VRAM : %.1f -> %.1f MiB (%+.1f MiB / %s) | R^2=%.2f\n",
			vram.First, vram.Latest, vram.CumulativeDelta, vramPctStr, vram.R2)
	}
	if cp := tr.PrimaryChangePoint; cp != nil && cp.Detected {
		cpPct := fmtDeltaPct(cp.DeltaPct, cp.DeltaPctNA, cp.AfterMean > 0)
		cpUnit := ""
		if mt, ok := tr.Metrics[cp.MetricID]; ok && mt.Unit != "" {
			if mt.Unit == "%" {
				cpUnit = "%"
			} else {
				cpUnit = " " + mt.Unit
			}
		}
		fmt.Fprintf(&b, "  Change-Point        : RUN #%d (%s) — %.2f%s -> %.2f%s (%s, VR %.1f%%)\n",
			cp.RunIndex+1, cp.RunLabel, cp.BeforeMean, cpUnit, cp.AfterMean, cpUnit, cpPct, cp.VarianceReductionPct)
	} else {
		fmt.Fprintf(&b, "  Change-Point        : None detected\n")
	}

	if tr.Gate != nil && tr.Gate.Evaluated {
		verdict := "PASS"
		if !tr.Gate.Passed {
			verdict = "FAIL"
		}
		fmt.Fprintf(&b, "\n--- TREND CI GATE: [%s] (%d passed, %d failed) --------------------------------\n",
			verdict, tr.Gate.PassedCount, tr.Gate.FailedCount)
		for _, r := range tr.Gate.Rules {
			tag := "PASS"
			if !r.Passed {
				tag = "FAIL"
			}
			fmt.Fprintf(&b, "  [%s] %-30s actual=%-18s limit=%-14s %s\n",
				tag, r.Rule, r.Actual, r.Threshold, r.Message)
		}
	}

	if len(tr.Warnings) > 0 {
		fmt.Fprintf(&b, "\n--- WARNINGS -------------------------------------------------------------------\n")
		for _, wmsg := range tr.Warnings {
			fmt.Fprintf(&b, "  [WARN] %s\n", wmsg)
		}
	}

	if len(tr.Findings) > 0 {
		fmt.Fprintf(&b, "\n--- AUTOMATED LONGITUDINAL FINDINGS --------------------------------------------\n")
		for _, f := range tr.Findings {
			fmt.Fprintf(&b, "  [%s] %s (%s)\n", f.Severity, f.Title, f.Metric)
			fmt.Fprintf(&b, "     %s\n", f.Summary)
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "     - %s\n", ev)
			}
			fmt.Fprintf(&b, "     Fix: %s\n", f.Recommendation)
		}
	}

	// Run-by-run table
	fmt.Fprintf(&b, "\n--- RUN-BY-RUN HISTORY ---------------------------------------------------------\n")
	fmt.Fprintf(&b, "  %-3s %-20s %10s %8s %8s %9s %10s %-12s\n",
		"#", "Label", "Lat(ms)", "Active%", "Idle%", "Sync(ms)", "PeakVRAM", "Source")
	for _, r := range tr.Runs {
		mark := ""
		if tr.PrimaryChangePoint != nil && tr.PrimaryChangePoint.Detected && r.Index == tr.PrimaryChangePoint.RunIndex {
			mark = "*"
		}
		fmt.Fprintf(&b, "  %-3s %-20s %10.2f %7.1f%% %7.1f%% %9.2f %10s %-12s\n",
			fmt.Sprintf("%d%s", r.Index+1, mark), trunc(r.Label, 20),
			r.PrimaryLatencyUs/1000.0, r.ActiveGPUPct, r.IdlePct, r.SyncStallUs/1000.0,
			analyze.FormatBytes(r.PeakVRAMBytes), trunc(r.SourceType, 12))
	}

	// Top drifting kernels
	if len(tr.Kernels) > 0 {
		fmt.Fprintf(&b, "\n--- TOP DRIFTING KERNELS -------------------------------------------------------\n")
		fmt.Fprintf(&b, "  %-36s %-9s %9s %9s %10s %8s %6s\n",
			"Kernel", "Status", "First(ms)", "Last(ms)", "Delta(ms)", "Delta%", "R^2")
		for i := 0; i < len(tr.Kernels) && i < topN; i++ {
			k := tr.Kernels[i]
			pctStr := fmtDeltaPct(k.DeltaPct, k.DeltaPctNA, k.LatestUs > 0)
			fmt.Fprintf(&b, "  %-36s %-9s %9.2f %9.2f %+10.2f %8s %6.2f\n",
				trunc(k.Name, 36), k.Status, k.FirstUs/1000.0, k.LatestUs/1000.0,
				k.DeltaUs/1000.0, pctStr, k.R2)
		}
	}

	_, err := io.WriteString(w, b.String())
	return err
}

// WriteTrendMarkdown writes a GitHub PR / CI summary safe Markdown report for longitudinal trend analysis.
func WriteTrendMarkdown(w io.Writer, tr *trend.TrendReport, topN int) error {
	if topN <= 0 {
		topN = 15
	}
	var b strings.Builder
	prim := tr.Metrics["primary_latency"]
	idle := tr.Metrics["idle_pct"]
	vram, hasVRAM := tr.Metrics["peak_vram_mib"]

	badge := strings.ToUpper(prim.Direction)
	if tr.PrimaryChangePoint != nil && tr.PrimaryChangePoint.Detected && tr.PrimaryChangePoint.Delta > 0 {
		badge = "CHANGE-POINT DETECTED"
	}
	if tr.Gate != nil && tr.Gate.Evaluated {
		if tr.Gate.Passed {
			badge = "CI GATE PASSED"
		} else {
			badge = "CI GATE FAILED"
		}
	}

	fmt.Fprintf(&b, "## kinetodiff Longitudinal Performance Trend (%d Runs) — %s\n\n", tr.RunCount, badge)
	fmt.Fprintf(&b, "- **Series:** %s\n", mdCode(tr.SeriesName))
	if tr.RunCount > 0 {
		fmt.Fprintf(&b, "- **Range:** %s -> %s\n", mdCode(tr.Runs[0].Label), mdCode(tr.Runs[tr.RunCount-1].Label))
	}

	primPct := fmtDeltaPct(prim.CumulativePct, prim.CumulativePctNA, prim.Latest > 0)
	fmt.Fprintf(&b, "\n| Metric | First | Latest | Cumulative Drift | OLS Slope | R² |\n|---|---:|---:|---:|---:|---:|\n")
	fmt.Fprintf(&b, "| %s | %.2f %s | %.2f %s | **%+.2f %s (%s)** | %+.2f%%/run | %.2f |\n",
		mdEscape(prim.Name), prim.First, prim.Unit, prim.Latest, prim.Unit,
		prim.CumulativeDelta, prim.Unit, primPct, prim.SlopePctPerRun, prim.R2)
	fmt.Fprintf(&b, "| GPU Idle / Bubble | %.1f%% | %.1f%% | **%+.1f pp** | %+.2f pp/run | %.2f |\n",
		idle.First, idle.Latest, idle.CumulativeDelta, idle.SlopePerRun, idle.R2)
	if hasVRAM {
		vramPct := fmtDeltaPct(vram.CumulativePct, vram.CumulativePctNA, vram.Latest > 0)
		fmt.Fprintf(&b, "| Peak Allocated VRAM | %.1f MiB | %.1f MiB | **%+.1f MiB (%s)** | %+.2f%%/run | %.2f |\n",
			vram.First, vram.Latest, vram.CumulativeDelta, vramPct, vram.SlopePctPerRun, vram.R2)
	}

	if cp := tr.PrimaryChangePoint; cp != nil && cp.Detected {
		cpPct := fmtDeltaPct(cp.DeltaPct, cp.DeltaPctNA, cp.AfterMean > 0)
		cpUnit := ""
		if mt, ok := tr.Metrics[cp.MetricID]; ok && mt.Unit != "" {
			if mt.Unit == "%" {
				cpUnit = "%"
			} else {
				cpUnit = " " + mt.Unit
			}
		}
		fmt.Fprintf(&b, "\n> **Detected Step Change-Point:** Run #%d (%s) — mean shifted `%.2f%s -> %.2f%s` (`%s`, variance reduction `%.1f%%`)\n",
			cp.RunIndex+1, mdCode(cp.RunLabel), cp.BeforeMean, cpUnit, cp.AfterMean, cpUnit, cpPct, cp.VarianceReductionPct)
	}

	if tr.Gate != nil && tr.Gate.Evaluated {
		fmt.Fprintf(&b, "\n### Trend CI Gate\n\n")
		fmt.Fprintf(&b, "| Status | Rule | Actual | Threshold | Details |\n|---|---|---|---|---|\n")
		for _, r := range tr.Gate.Rules {
			st := "PASS"
			if !r.Passed {
				st = "**FAIL**"
			}
			fmt.Fprintf(&b, "| %s | %s | %s | %s | %s |\n",
				st, mdCode(r.Rule), mdCode(r.Actual), mdCode(r.Threshold), mdEscape(r.Message))
		}
	}

	if len(tr.Warnings) > 0 {
		fmt.Fprintf(&b, "\n### Warnings\n\n")
		for _, wmsg := range tr.Warnings {
			fmt.Fprintf(&b, "- %s\n", mdEscape(wmsg))
		}
	}

	if len(tr.Findings) > 0 {
		fmt.Fprintf(&b, "\n### Automated Longitudinal Findings\n\n")
		for _, f := range tr.Findings {
			fmt.Fprintf(&b, "- **[%s] %s** — %s\n  %s\n", f.Severity, mdEscape(f.Title), mdCode(f.Metric), mdEscape(f.Summary))
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "  - %s\n", mdEscape(ev))
			}
			fmt.Fprintf(&b, "  - *Recommendation:* %s\n", mdEscape(f.Recommendation))
		}
	}

	fmt.Fprintf(&b, "\n### Run-by-Run History\n\n")
	fmt.Fprintf(&b, "| # | Run | %s (ms) | GPU Active %% | Idle %% | Sync (ms) | Peak VRAM |\n", mdEscape(prim.Name))
	fmt.Fprintf(&b, "|---:|---|---:|---:|---:|---:|---:|\n")
	for _, r := range tr.Runs {
		lbl := mdCode(r.Label)
		if tr.PrimaryChangePoint != nil && tr.PrimaryChangePoint.Detected && r.Index == tr.PrimaryChangePoint.RunIndex {
			lbl += " **CP**"
		}
		fmt.Fprintf(&b, "| %d | %s | %.2f | %.1f%% | %.1f%% | %.2f | %s |\n",
			r.Index+1, lbl, r.PrimaryLatencyUs/1000.0, r.ActiveGPUPct, r.IdlePct,
			r.SyncStallUs/1000.0, analyze.FormatBytes(r.PeakVRAMBytes))
	}

	if len(tr.Kernels) > 0 {
		fmt.Fprintf(&b, "\n### Top Drifting Kernels\n\n")
		fmt.Fprintf(&b, "| Kernel | Status | First (ms) | Latest (ms) | Delta (ms) | Delta %% | R² |\n")
		fmt.Fprintf(&b, "|---|---|---:|---:|---:|---:|---:|\n")
		for i := 0; i < len(tr.Kernels) && i < topN; i++ {
			k := tr.Kernels[i]
			pctStr := fmtDeltaPct(k.DeltaPct, k.DeltaPctNA, k.LatestUs > 0)
			fmt.Fprintf(&b, "| %s | %s | %.2f | %.2f | %+.2f | %s | %.2f |\n",
				mdCode(trunc(k.Name, 54)), mdEscape(k.Status), k.FirstUs/1000.0, k.LatestUs/1000.0,
				k.DeltaUs/1000.0, pctStr, k.R2)
		}
	}

	_, err := io.WriteString(w, b.String())
	return err
}
