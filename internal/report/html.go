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

type htmlPayload struct {
	Mode    string           `json:"mode"` // "analyze" or "diff"
	Version string           `json:"version"`
	Analyze *analyze.Report  `json:"analyze,omitempty"`
	Diff    *diff.DiffReport `json:"diff,omitempty"`
}

// WriteAnalyzeHTML renders a single self-contained, air-gapped interactive HTML report.
func WriteAnalyzeHTML(w io.Writer, rep *analyze.Report) error {
	payload := htmlPayload{
		Mode:    "analyze",
		Version: version.Version,
		Analyze: rep,
	}
	title := fmt.Sprintf("kinetodiff — %s", rep.TraceName)
	return renderHTML(w, title, payload)
}

// WriteDiffHTML renders a single self-contained, air-gapped interactive Before/After HTML report.
func WriteDiffHTML(w io.Writer, dr *diff.DiffReport) error {
	payload := htmlPayload{
		Mode:    "diff",
		Version: version.Version,
		Diff:    dr,
	}
	title := fmt.Sprintf("kinetodiff Diff — %s vs %s", dr.BaselineName, dr.CandidateName)
	return renderHTML(w, title, payload)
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

	out := strings.Replace(htmlTemplate, "__TITLE__", html.EscapeString(title), 1)
	out = strings.Replace(out, "__DATA_JSON__", safeJSON, 1)

	_, err := io.WriteString(w, out)
	return err
}
