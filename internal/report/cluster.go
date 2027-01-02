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
	"github.com/LynPtl/pt-go-kinetodiff/internal/cluster"
	"github.com/LynPtl/pt-go-kinetodiff/internal/version"
)

//go:embed assets/cluster.html
var clusterHTMLTemplate string

type clusterHTMLPayload struct {
	Mode    string                 `json:"mode"`
	Version string                 `json:"version"`
	Cluster *cluster.ClusterReport `json:"cluster"`
}

// WriteClusterJSON writes a formatted JSON representation of a ClusterReport.
func WriteClusterJSON(w io.Writer, cr *cluster.ClusterReport) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(cr)
}

// WriteClusterHTML renders a self-contained, air-gapped interactive Multi-Rank Cluster HTML dashboard.
func WriteClusterHTML(w io.Writer, cr *cluster.ClusterReport) error {
	payload := clusterHTMLPayload{
		Mode:    "cluster",
		Version: version.Version,
		Cluster: cr,
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(true)
	if err := enc.Encode(payload); err != nil {
		return fmt.Errorf("marshal cluster HTML payload: %w", err)
	}
	safeJSON := strings.ReplaceAll(buf.String(), "</", `<\/`)
	title := fmt.Sprintf("kinetodiff Cluster (%d ranks) — %s", cr.WorldSize, cr.ClusterName)

	replacer := strings.NewReplacer(
		"__TITLE__", html.EscapeString(title),
		"__DATA_JSON__", safeJSON,
	)
	_, err := replacer.WriteString(w, clusterHTMLTemplate)
	return err
}

// WriteClusterText writes a clean aligned terminal report for multi-rank cluster analysis.
func WriteClusterText(w io.Writer, cr *cluster.ClusterReport) error {
	var b strings.Builder
	im := cr.Imbalance
	sa := cr.Straggler

	fmt.Fprintf(&b, "================================================================================\n")
	fmt.Fprintf(&b, " KINETODIFF CLUSTER ANALYSIS: %s (%d ranks)\n", cr.ClusterName, cr.WorldSize)
	fmt.Fprintf(&b, "================================================================================\n")
	backend := cr.Backend
	if backend == "" {
		backend = "unknown"
	}
	fmt.Fprintf(&b, "  Backend / World     : %-10s |  Ranks Analyzed : %d\n", backend, cr.WorldSize)
	fmt.Fprintf(&b, "  Cluster GPU Active  : %6.1f%%    |  Active Spread  : %.1f pp (%.1f%% .. %.1f%%)\n",
		im.ClusterActiveGPUPct, im.ActiveGPUSpreadPP, im.ActiveGPUMinPct, im.ActiveGPUMaxPct)
	if im.ComputeMinZero {
		fmt.Fprintf(&b, "  Compute Skew        : UNBOUNDED (min=0) | Range: %.2f ms (R%d) .. %.2f ms (R%d) [CV %.1f%%]\n",
			im.ComputeMinUs/1000.0, im.ComputeMinRank, im.ComputeMaxUs/1000.0, im.ComputeMaxRank, im.ComputeCVPct)
	} else {
		fmt.Fprintf(&b, "  Compute Skew        : +%5.1f%%    |  Range: %.2f ms (R%d) .. %.2f ms (R%d) [%.2fx, CV %.1f%%]\n",
			im.ComputeSkewPct, im.ComputeMinUs/1000.0, im.ComputeMinRank, im.ComputeMaxUs/1000.0, im.ComputeMaxRank,
			im.ComputeMaxMinRatio, im.ComputeCVPct)
	}
	if im.HasComm {
		if im.CommMinZero {
			fmt.Fprintf(&b, "  NCCL Comm Skew      : UNBOUNDED (min=0) | Wasted Barrier Wait: %.2f ms | Mean Overlap: %.1f%%\n",
				im.TotalWastedBarrierWaitUs/1000.0, im.ClusterCommOverlapPct)
		} else {
			fmt.Fprintf(&b, "  NCCL Comm Skew      : +%5.1f%%    |  Wasted Barrier Wait: %.2f ms | Mean Overlap: %.1f%%\n",
				im.CommSkewPct, im.TotalWastedBarrierWaitUs/1000.0, im.ClusterCommOverlapPct)
		}
	}
	if im.HasMemory {
		if im.PeakVRAMSpreadBytes == 0 {
			fmt.Fprintf(&b, "  Peak VRAM Imbalance : +  0.0%%    |  %s\n",
				formatUniformPeakVRAM(im.PeakVRAMMaxBytes, cr.WorldSize))
		} else {
			fmt.Fprintf(&b, "  Peak VRAM Imbalance : +%5.1f%%    |  Min %s (R%d) .. Max %s (R%d) [%.2fx]\n",
				im.PeakVRAMImbalancePct, analyze.FormatBytes(im.PeakVRAMMinBytes), im.PeakVRAMMinRank,
				analyze.FormatBytes(im.PeakVRAMMaxBytes), im.PeakVRAMMaxRank, im.PeakVRAMMaxMinRatio)
		}
	}
	fmt.Fprintf(&b, "  Straggler Verdict   : %s", strings.ToUpper(string(sa.Type)))
	if sa.PrimaryStragglerRank >= 0 {
		if sa.Type == cluster.StragglerHost {
			fmt.Fprintf(&b, " (Rank %d host-side lag; %.2f ms peer barrier wait)", sa.PrimaryStragglerRank, im.TotalWastedBarrierWaitUs/1000.0)
		} else {
			fmt.Fprintf(&b, " (Rank %d slowest on %.0f%% of %d steps)", sa.PrimaryStragglerRank, sa.SlowestStepSharePct, sa.StepsAnalyzed)
		}
	}
	fmt.Fprintf(&b, "\n")

	// Cluster CI Gate
	if cr.Gate != nil && cr.Gate.Evaluated {
		verdict := "PASS"
		if !cr.Gate.Passed {
			verdict = "FAIL"
		}
		fmt.Fprintf(&b, "\n--- CLUSTER CI GATE: [%s] (%d passed, %d failed) ------------------------------\n",
			verdict, cr.Gate.PassedCount, cr.Gate.FailedCount)
		for _, r := range cr.Gate.Rules {
			tag := "PASS"
			if !r.Passed {
				tag = "FAIL"
			}
			fmt.Fprintf(&b, "  [%s] %-24s actual=%-10s limit=%-12s %s\n", tag, r.Rule, r.Actual, r.Threshold, r.Message)
		}
	}

	// Warnings
	if len(cr.Warnings) > 0 {
		fmt.Fprintf(&b, "\n--- WARNINGS -------------------------------------------------------------------\n")
		for _, wmsg := range cr.Warnings {
			fmt.Fprintf(&b, "  [WARN] %s\n", wmsg)
		}
	}

	// Findings
	if len(cr.Findings) > 0 {
		fmt.Fprintf(&b, "\n--- AUTOMATED DISTRIBUTED FINDINGS ---------------------------------------------\n")
		for _, f := range cr.Findings {
			fmt.Fprintf(&b, "  [%s] %s (%s)\n", f.Severity, f.Title, f.Metric)
			fmt.Fprintf(&b, "     %s\n", f.Summary)
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "     - %s\n", ev)
			}
			fmt.Fprintf(&b, "     Fix: %s\n", f.Recommendation)
		}
	}

	// Per-Rank Table
	fmt.Fprintf(&b, "\n--- PER-RANK BREAKDOWN ---------------------------------------------------------\n")
	fmt.Fprintf(&b, "  %-6s %8s %9s %8s %8s %8s %8s %10s %10s\n",
		"Rank", "Active%", "Comp(ms)", "Comm(ms)", "Idle%", "Ovlp%", "Step(ms)", "PeakVRAM", "Flag")
	for _, r := range cr.Ranks {
		flag := ""
		if r.IsPrimaryStraggler {
			flag = "STRAGGLER"
		} else if im.HasMemory && im.PeakVRAMImbalancePct >= 10.0 && r.Rank == im.PeakVRAMMaxRank {
			flag = "VRAM-MAX"
		}
		fmt.Fprintf(&b, "  R%-5d %7.1f%% %9.2f %8.2f %7.1f%% %7.1f%% %8.2f %10s %10s\n",
			r.Rank, r.ActiveGPUPct, r.ComputeUs/1000.0, r.CommUs/1000.0,
			r.IdlePct, r.CommOverlapPct, r.MeanStepUs/1000.0,
			analyze.FormatBytes(r.PeakVRAMBytes), flag)
	}

	// NCCL Collectives
	if len(cr.Collectives) > 0 {
		fmt.Fprintf(&b, "\n--- NCCL / RCCL COLLECTIVE BARRIER SKEW ----------------------------------------\n")
		fmt.Fprintf(&b, "  %-36s %-13s %8s %8s %8s %9s\n",
			"Collective Kernel", "Family", "Min(ms)", "Max(ms)", "Skew%", "Wasted(ms)")
		for i := 0; i < len(cr.Collectives) && i < 15; i++ {
			c := cr.Collectives[i]
			fmt.Fprintf(&b, "  %-36s %-13s %8.2f %8.2f %+7.1f%% %9.2f\n",
				trunc(cleanCollectiveDisplayName(c.Name), 36), trunc(c.Family, 13),
				c.MinTotalUs/1000.0, c.MaxTotalUs/1000.0, c.SkewPct, c.WastedWaitUs/1000.0)
		}
	}

	_, err := io.WriteString(w, b.String())
	return err
}

// WriteClusterMarkdown writes a GitHub PR Comment safe Markdown report for multi-rank cluster analysis.
func WriteClusterMarkdown(w io.Writer, cr *cluster.ClusterReport) error {
	var b strings.Builder
	im := cr.Imbalance
	sa := cr.Straggler

	badge := strings.ToUpper(string(sa.Type))
	if cr.Gate != nil && cr.Gate.Evaluated {
		if cr.Gate.Passed {
			badge = "CI GATE PASSED"
		} else {
			badge = "CI GATE FAILED"
		}
	}

	fmt.Fprintf(&b, "## kinetodiff Cluster Analysis (%d Ranks) — %s\n\n", cr.WorldSize, badge)
	fmt.Fprintf(&b, "- **Cluster:** %s\n", mdCode(cr.ClusterName))
	if cr.Backend != "" {
		fmt.Fprintf(&b, "- **Backend:** %s\n", mdCode(cr.Backend))
	}
	fmt.Fprintf(&b, "\n| Metric | Value |\n|---|---:|\n")
	fmt.Fprintf(&b, "| Cluster Mean GPU Active | **%.1f%%** (spread %.1f pp) |\n", im.ClusterActiveGPUPct, im.ActiveGPUSpreadPP)
	if im.ComputeMinZero {
		fmt.Fprintf(&b, "| Compute Skew (Max vs Min) | **UNBOUNDED (min=0)** (%.2f ms R%d .. %.2f ms R%d) |\n",
			im.ComputeMinUs/1000.0, im.ComputeMinRank, im.ComputeMaxUs/1000.0, im.ComputeMaxRank)
	} else {
		fmt.Fprintf(&b, "| Compute Skew (Max vs Min) | **+%.1f%%** (%.2f ms R%d .. %.2f ms R%d, %.2fx) |\n",
			im.ComputeSkewPct, im.ComputeMinUs/1000.0, im.ComputeMinRank, im.ComputeMaxUs/1000.0, im.ComputeMaxRank, im.ComputeMaxMinRatio)
	}
	if im.HasComm {
		if im.CommMinZero {
			fmt.Fprintf(&b, "| Wasted NCCL Barrier Wait | **%.2f ms** (comm skew **UNBOUNDED (min=0)**, overlap %.1f%%) |\n",
				im.TotalWastedBarrierWaitUs/1000.0, im.ClusterCommOverlapPct)
		} else {
			fmt.Fprintf(&b, "| Wasted NCCL Barrier Wait | **%.2f ms** (comm skew +%.1f%%, overlap %.1f%%) |\n",
				im.TotalWastedBarrierWaitUs/1000.0, im.CommSkewPct, im.ClusterCommOverlapPct)
		}
	}
	if im.HasMemory {
		if im.PeakVRAMSpreadBytes == 0 {
			fmt.Fprintf(&b, "| Peak VRAM Imbalance | **+0.0%%** (%s) |\n",
				formatUniformPeakVRAM(im.PeakVRAMMaxBytes, cr.WorldSize))
		} else {
			fmt.Fprintf(&b, "| Peak VRAM Imbalance | **+%.1f%%** (%s R%d .. %s R%d) |\n",
				im.PeakVRAMImbalancePct, analyze.FormatBytes(im.PeakVRAMMinBytes), im.PeakVRAMMinRank,
				analyze.FormatBytes(im.PeakVRAMMaxBytes), im.PeakVRAMMaxRank)
		}
	}
	if sa.PrimaryStragglerRank >= 0 {
		if sa.Type == cluster.StragglerHost {
			fmt.Fprintf(&b, "| Primary Straggler | **Rank %d** (host-side lag; %.2f ms peer barrier wait) |\n",
				sa.PrimaryStragglerRank, im.TotalWastedBarrierWaitUs/1000.0)
		} else {
			fmt.Fprintf(&b, "| Primary Straggler | **Rank %d** (slowest on %.0f%% of %d steps) |\n",
				sa.PrimaryStragglerRank, sa.SlowestStepSharePct, sa.StepsAnalyzed)
		}
	}

	if cr.Gate != nil && cr.Gate.Evaluated {
		fmt.Fprintf(&b, "\n### Cluster CI Gate\n\n")
		fmt.Fprintf(&b, "| Status | Rule | Actual | Threshold | Details |\n|---|---|---|---|---|\n")
		for _, r := range cr.Gate.Rules {
			st := "PASS"
			if !r.Passed {
				st = "**FAIL**"
			}
			fmt.Fprintf(&b, "| %s | %s | %s | %s | %s |\n",
				st, mdCode(r.Rule), mdCode(r.Actual), mdCode(r.Threshold), mdEscape(r.Message))
		}
	}

	if len(cr.Warnings) > 0 {
		fmt.Fprintf(&b, "\n### Warnings\n\n")
		for _, wmsg := range cr.Warnings {
			fmt.Fprintf(&b, "- %s\n", mdEscape(wmsg))
		}
	}

	if len(cr.Findings) > 0 {
		fmt.Fprintf(&b, "\n### Distributed Root-Cause Findings\n\n")
		for _, f := range cr.Findings {
			fmt.Fprintf(&b, "- **[%s] %s** — %s\n  %s\n", f.Severity, mdEscape(f.Title), mdCode(f.Metric), mdEscape(f.Summary))
			for _, ev := range f.Evidence {
				fmt.Fprintf(&b, "  - %s\n", mdEscape(ev))
			}
			fmt.Fprintf(&b, "  - *Recommendation:* %s\n", mdEscape(f.Recommendation))
		}
	}

	fmt.Fprintf(&b, "\n### Per-Rank Summary\n\n")
	fmt.Fprintf(&b, "| Rank | Active %% | Compute (ms) | Comm (ms) | Idle %% | Overlap %% | Mean Step (ms) | Peak VRAM | Flag |\n")
	fmt.Fprintf(&b, "|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
	for _, r := range cr.Ranks {
		flag := ""
		if r.IsPrimaryStraggler {
			flag = "**STRAGGLER**"
		} else if im.HasMemory && im.PeakVRAMImbalancePct >= 10.0 && r.Rank == im.PeakVRAMMaxRank {
			flag = "VRAM-MAX"
		}
		fmt.Fprintf(&b, "| Rank %d | %.1f%% | %.2f | %.2f | %.1f%% | %.1f%% | %.2f | %s | %s |\n",
			r.Rank, r.ActiveGPUPct, r.ComputeUs/1000.0, r.CommUs/1000.0,
			r.IdlePct, r.CommOverlapPct, r.MeanStepUs/1000.0,
			analyze.FormatBytes(r.PeakVRAMBytes), flag)
	}

	if len(cr.Collectives) > 0 {
		fmt.Fprintf(&b, "\n### NCCL / RCCL Collective Barrier Skew\n\n")
		fmt.Fprintf(&b, "| Collective | Family | Calls | Min (ms) | Max (ms) | Skew %% | Wasted Wait (ms) |\n")
		fmt.Fprintf(&b, "|---|---|---:|---:|---:|---:|---:|\n")
		for i := 0; i < len(cr.Collectives) && i < 15; i++ {
			c := cr.Collectives[i]
			fmt.Fprintf(&b, "| %s | %s | %d | %.2f (R%d) | %.2f (R%d) | +%.1f%% | %.2f |\n",
				mdCode(trunc(cleanCollectiveDisplayName(c.Name), 56)), mdEscape(c.Family), c.TotalCalls,
				c.MinTotalUs/1000.0, c.MinRank, c.MaxTotalUs/1000.0, c.MaxRank,
				c.SkewPct, c.WastedWaitUs/1000.0)
		}
	}

	_, err := io.WriteString(w, b.String())
	return err
}

func formatUniformPeakVRAM(bytes int64, worldSize int) string {
	if worldSize <= 1 {
		return fmt.Sprintf("Uniform %s (1 rank)", analyze.FormatBytes(bytes))
	}
	return fmt.Sprintf("Uniform %s across all %d ranks", analyze.FormatBytes(bytes), worldSize)
}

// cleanCollectiveDisplayName strips verbose CUDA/NCCL template parameter storage suffixes
// (e.g. `(ncclDevKernelArgsStorage<4096ul>)`) so meaningful precision/algo tokens like
// `_f16_RING` / `_f32_RING` remain visible in fixed-width cluster tables.
func cleanCollectiveDisplayName(name string) string {
	if idx := strings.Index(name, "(ncclDevKernelArgsStorage<"); idx > 0 {
		if end := strings.Index(name[idx:], ")"); end > 0 {
			return strings.TrimSpace(name[:idx] + name[idx+end+1:])
		}
		return strings.TrimSpace(name[:idx])
	}
	return name
}
