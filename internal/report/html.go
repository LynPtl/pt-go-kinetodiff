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
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/version"
)

//go:embed assets/report.html
var htmlTemplate string

// DefaultHTMLMaxTableRows bounds kernel/CPU-op rows embedded in HTML reports
// so massive Inductor/Triton traces never freeze the browser (full JSON keeps all rows).
const DefaultHTMLMaxTableRows = 500

type htmlPayload struct {
	Mode    string           `json:"mode"` // "analyze" or "diff"
	Version string           `json:"version"`
	Analyze *analyze.Report  `json:"analyze,omitempty"`
	Diff    *diff.DiffReport `json:"diff,omitempty"`
}

// WriteAnalyzeHTML renders a single self-contained, air-gapped interactive HTML report.
func WriteAnalyzeHTML(w io.Writer, rep *analyze.Report) error {
	return WriteAnalyzeHTMLWithLimit(w, rep, DefaultHTMLMaxTableRows)
}

// WriteAnalyzeHTMLWithLimit renders a single-trace HTML report capping embedded table rows to maxRows (<=0 uses default).
func WriteAnalyzeHTMLWithLimit(w io.Writer, rep *analyze.Report, maxRows int) error {
	if maxRows <= 0 {
		maxRows = DefaultHTMLMaxTableRows
	}
	trimmed := trimAnalyzeForHTML(rep, maxRows, false)
	payload := htmlPayload{
		Mode:    "analyze",
		Version: version.Version,
		Analyze: trimmed,
	}
	title := fmt.Sprintf("kinetodiff — %s", rep.TraceName)
	return renderHTML(w, title, payload)
}

// WriteDiffHTML renders a single self-contained, air-gapped interactive Before/After HTML report.
func WriteDiffHTML(w io.Writer, dr *diff.DiffReport) error {
	return WriteDiffHTMLWithLimit(w, dr, DefaultHTMLMaxTableRows)
}

// WriteDiffHTMLWithLimit renders a Before/After HTML report stripping redundant baseline/candidate
// kernel/op tables (already represented in dr.Kernels / dr.CPUOps) and capping table rows to maxRows.
func WriteDiffHTMLWithLimit(w io.Writer, dr *diff.DiffReport, maxRows int) error {
	if maxRows <= 0 {
		maxRows = DefaultHTMLMaxTableRows
	}
	trimmed := trimDiffForHTML(dr, maxRows)
	payload := htmlPayload{
		Mode:    "diff",
		Version: version.Version,
		Diff:    trimmed,
	}
	title := fmt.Sprintf("kinetodiff Diff — %s vs %s", dr.BaselineName, dr.CandidateName)
	return renderHTML(w, title, payload)
}

func trimAnalyzeForHTML(rep *analyze.Report, maxRows int, stripTables bool) *analyze.Report {
	if rep == nil {
		return nil
	}
	cp := *rep
	if stripTables {
		cp.Kernels = nil
		cp.CPUOps = nil
		cp.SyncCalls = nil
		return &cp
	}
	if maxRows > 0 {
		if len(cp.Kernels) > maxRows {
			cp.Kernels = cp.Kernels[:maxRows]
		}
		if len(cp.CPUOps) > maxRows {
			cp.CPUOps = cp.CPUOps[:maxRows]
		}
		if len(cp.SyncCalls) > maxRows {
			cp.SyncCalls = cp.SyncCalls[:maxRows]
		}
	}
	return &cp
}

func trimDiffForHTML(dr *diff.DiffReport, maxRows int) *diff.DiffReport {
	if dr == nil {
		return nil
	}
	cp := *dr
	if maxRows > 0 {
		if len(cp.Kernels) > maxRows {
			cp.Kernels = cp.Kernels[:maxRows]
		}
		if len(cp.CPUOps) > maxRows {
			cp.CPUOps = cp.CPUOps[:maxRows]
		}
	}
	// Deduplicate embedded payload: Diff HTML uses dr.Kernels & dr.CPUOps directly,
	// so baseline/candidate only need temporal, steps, memory, and timeline summaries.
	cp.Baseline = trimAnalyzeForHTML(dr.Baseline, 0, true)
	cp.Candidate = trimAnalyzeForHTML(dr.Candidate, 0, true)
	return &cp
}

func renderHTML(w io.Writer, title string, payload htmlPayload) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(true)
	if err := enc.Encode(payload); err != nil {
		return fmt.Errorf("marshal HTML payload: %w", err)
	}
	// Extra defense against closing script tags inside JSON strings.
	safeJSON := strings.ReplaceAll(buf.String(), "</", `<\/`)

	// Single-pass Replacer prevents cross-placeholder substitution if TraceName contains "__DATA_JSON__".
	replacer := strings.NewReplacer(
		"__TITLE__", html.EscapeString(title),
		"__DATA_JSON__", safeJSON,
	)
	_, err := replacer.WriteString(w, htmlTemplate)
	return err
}
