package report

import (
	"encoding/json"
	"io"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
)

// WriteAnalyzeJSON writes a formatted JSON representation of a single-trace Report.
func WriteAnalyzeJSON(w io.Writer, rep *analyze.Report) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(rep)
}

// WriteDiffJSON writes a formatted JSON representation of a Before/After DiffReport.
func WriteDiffJSON(w io.Writer, dr *diff.DiffReport) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(dr)
}
