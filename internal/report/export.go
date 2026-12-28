package report

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
)

// NormalizeExportFormat validates and normalizes flamegraph export formats.
func NormalizeExportFormat(f string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(f)) {
	case "folded", "collapsed":
		return "folded", true
	case "speedscope", "speedscope.json":
		return "speedscope", true
	default:
		return "", false
	}
}

// NormalizeExportMetric validates and normalizes flamegraph export metrics.
func NormalizeExportMetric(m string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(m)) {
	case "gpu":
		return "gpu", true
	case "cpu":
		return "cpu", true
	case "sync":
		return "sync", true
	default:
		return "", false
	}
}

type exportSample struct {
	frames []string
	weight float64 // microseconds
}

func collectExportSamples(rep *analyze.Report, metric string) ([]exportSample, float64) {
	var samples []exportSample
	var totalUs float64

	metricVal := func(n *analyze.CallTreeNode) float64 {
		switch metric {
		case "cpu":
			return n.TotalCPUUs
		case "sync":
			return n.SyncUs
		default:
			return n.GPUUs
		}
	}

	if rep.CallTree != nil {
		var walk func(n *analyze.CallTreeNode, stack []string)
		walk = func(n *analyze.CallTreeNode, stack []string) {
			nextStack := stack
			if n.Kind != "root" && n.Name != "" {
				nextStack = append(stack, sanitizeStackFrame(n.Name))
			}
			var childSum float64
			for _, ch := range n.Children {
				childSum += metricVal(ch)
			}
			var self float64
			if metric == "cpu" && n.Kind != "root" {
				// P1-5: Preserve residual CPU time from truncated CallTree children (TotalCPUUs - childSum)
				// so exported profiles never silently drop pruned subtrees!
				residual := n.TotalCPUUs - childSum
				if residual < 0 {
					residual = 0
				}
				self = math.Max(n.SelfCPUUs, residual)
			} else {
				self = metricVal(n) - childSum
			}
			if self > 0 && len(nextStack) > 0 {
				cp := make([]string, len(nextStack))
				copy(cp, nextStack)
				samples = append(samples, exportSample{frames: cp, weight: self})
				totalUs += self
			}
			for _, ch := range n.Children {
				walk(ch, nextStack)
			}
		}
		walk(rep.CallTree, nil)
	}

	// Fallback for GPU-only traces without CPU call trees.
	if len(samples) == 0 && metric == "gpu" && len(rep.Kernels) > 0 {
		for _, k := range rep.Kernels {
			if k.TotalUs <= 0 {
				continue
			}
			frames := []string{"gpu", sanitizeStackFrame(k.Class), sanitizeStackFrame(k.Name)}
			samples = append(samples, exportSample{frames: frames, weight: k.TotalUs})
			totalUs += k.TotalUs
		}
	}

	// Fallback for sync metric when CallTree has no sync attribution but SyncCalls exist.
	if len(samples) == 0 && metric == "sync" && len(rep.SyncCalls) > 0 {
		for _, sc := range rep.SyncCalls {
			if sc.TotalUs <= 0 {
				continue
			}
			owner := sc.OwnerOp
			if owner == "" {
				owner = "<unattributed>"
			}
			frames := []string{"sync", sanitizeStackFrame(owner), sanitizeStackFrame(sc.API)}
			samples = append(samples, exportSample{frames: frames, weight: sc.TotalUs})
			totalUs += sc.TotalUs
		}
	}

	return samples, totalUs
}

func sanitizeStackFrame(s string) string {
	s = strings.ReplaceAll(s, "\r", "")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, ";", "_")
	s = strings.TrimSpace(s)
	if s == "" {
		return "<unnamed>"
	}
	return s
}

// WriteFoldedStacks writes Brendan Gregg collapsed stack format (`frame1;frame2;leaf <us>`),
// directly compatible with flamegraph.pl and inferno.
func WriteFoldedStacks(w io.Writer, rep *analyze.Report, metric string) error {
	normMetric, ok := NormalizeExportMetric(metric)
	if !ok {
		return fmt.Errorf("unsupported export metric %q (valid: gpu, cpu, sync)", metric)
	}
	samples, _ := collectExportSamples(rep, normMetric)

	// Merge identical stack paths deterministically while preserving order.
	order := make([]string, 0, len(samples))
	totals := make(map[string]float64, len(samples))
	for _, s := range samples {
		key := strings.Join(s.frames, ";")
		if _, exists := totals[key]; !exists {
			order = append(order, key)
		}
		totals[key] += s.weight
	}

	var b strings.Builder
	for _, key := range order {
		if totals[key] <= 0 {
			continue
		}
		us := int64(math.Round(totals[key]))
		if us < 1 {
			us = 1
		}
		fmt.Fprintf(&b, "%s %d\n", key, us)
	}
	_, err := io.WriteString(w, b.String())
	return err
}

type speedscopeFile struct {
	Schema             string              `json:"$schema"`
	Version            string              `json:"version"`
	Exporter           string              `json:"exporter"`
	Name               string              `json:"name"`
	ActiveProfileIndex int                 `json:"activeProfileIndex"`
	Shared             speedscopeShared    `json:"shared"`
	Profiles           []speedscopeProfile `json:"profiles"`
}

type speedscopeShared struct {
	Frames []speedscopeFrame `json:"frames"`
}

type speedscopeFrame struct {
	Name string `json:"name"`
}

type speedscopeProfile struct {
	Type       string    `json:"type"`
	Name       string    `json:"name"`
	Unit       string    `json:"unit"`
	StartValue float64   `json:"startValue"`
	EndValue   float64   `json:"endValue"`
	Samples    [][]int   `json:"samples"`
	Weights    []float64 `json:"weights"`
}

// WriteSpeedscopeJSON writes a Speedscope v0.0.1 sampled profile JSON file
// directly loadable in https://www.speedscope.app.
func WriteSpeedscopeJSON(w io.Writer, rep *analyze.Report, metric string) error {
	normMetric, ok := NormalizeExportMetric(metric)
	if !ok {
		return fmt.Errorf("unsupported export metric %q (valid: gpu, cpu, sync)", metric)
	}
	samples, _ := collectExportSamples(rep, normMetric)

	frameIdx := make(map[string]int, 128)
	frames := make([]speedscopeFrame, 0, 128)
	internFrame := func(name string) int {
		if id, exists := frameIdx[name]; exists {
			return id
		}
		id := len(frames)
		frameIdx[name] = id
		frames = append(frames, speedscopeFrame{Name: name})
		return id
	}

	ssSamples := make([][]int, 0, len(samples))
	ssWeights := make([]float64, 0, len(samples))
	var roundedSum float64
	for _, s := range samples {
		if s.weight <= 0 {
			continue
		}
		ids := make([]int, len(s.frames))
		for i, f := range s.frames {
			ids[i] = internFrame(f)
		}
		wRounded := math.Round(s.weight*100) / 100
		if wRounded <= 0 {
			wRounded = 0.01
		}
		ssSamples = append(ssSamples, ids)
		ssWeights = append(ssWeights, wRounded)
		roundedSum += wRounded
	}

	traceName := rep.TraceName
	if traceName == "" {
		traceName = "trace"
	}

	doc := speedscopeFile{
		Schema:             "https://www.speedscope.app/file-format-schema.json",
		Version:            "0.0.1",
		Exporter:           "kinetodiff",
		Name:               traceName,
		ActiveProfileIndex: 0,
		Shared:             speedscopeShared{Frames: frames},
		Profiles: []speedscopeProfile{
			{
				Type:       "sampled",
				Name:       fmt.Sprintf("%s (%s)", traceName, normMetric),
				Unit:       "microseconds",
				StartValue: 0,
				EndValue:   math.Round(roundedSum*100) / 100,
				Samples:    ssSamples,
				Weights:    ssWeights,
			},
		},
	}

	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(doc)
}
