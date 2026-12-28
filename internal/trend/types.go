package trend

import (
	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
)

// SchemaVersion identifies the JSON output schema version for TrendReport.
const SchemaVersion = "1.0"

// Options controls longitudinal trend ingestion and analysis.
type Options struct {
	ParseOptions     parser.ParseOptions
	AnalyzeOptions   analyze.Options
	NormalizeKernels bool
	Labels           []string
	MaxWorkers       int
	SeriesName       string
}

// DefaultOptions returns standard defaults for longitudinal CI trend analysis.
func DefaultOptions() Options {
	return Options{
		ParseOptions:     parser.DefaultParseOptions(),
		AnalyzeOptions:   analyze.DefaultOptions(),
		NormalizeKernels: true,
	}
}

// RunInput feeds a pre-analyzed Report directly into AnalyzeReports (used by tests & API callers).
type RunInput struct {
	Label      string
	SourceType string
	FilePath   string
	Report     *analyze.Report
}

// RunPoint captures the key performance KPIs for a single run/commit in the series.
type RunPoint struct {
	Index            int     `json:"index"`
	Label            string  `json:"label"`
	SourceType       string  `json:"source_type"` // "report_json" | "kineto_trace"
	TraceName        string  `json:"trace_name"`
	FilePath         string  `json:"file_path,omitempty"`
	WallTimeUs       float64 `json:"wall_time_us"`
	GPUWindowUs      float64 `json:"gpu_window_us"`
	PrimaryLatencyUs float64 `json:"primary_latency_us"`
	ActiveGPUPct     float64 `json:"active_gpu_pct"`
	ComputePct       float64 `json:"compute_pct"`
	IdlePct          float64 `json:"idle_pct"`
	HostWaitPct      float64 `json:"host_wait_pct"`
	SyncStallUs      float64 `json:"sync_stall_us"`
	SyncStallPct     float64 `json:"sync_stall_pct"`
	CommOverlapPct   float64 `json:"comm_overlap_pct"`
	HasComm          bool    `json:"has_comm"`
	PeakVRAMBytes    int64   `json:"peak_vram_bytes"`
	HasMemory        bool    `json:"has_memory"`
	RooflineMFUPct   float64 `json:"roofline_mfu_pct"`
	HasRoofline      bool    `json:"has_roofline"`
	MeanStepUs       float64 `json:"mean_step_us"`
	HasSteps         bool    `json:"has_steps"`
	KernelCount      int     `json:"kernel_count"`
}

// CulpritKernel identifies a GPU kernel driving a detected step change-point jump.
type CulpritKernel struct {
	Name           string  `json:"name"`
	BeforeMeanUs   float64 `json:"before_mean_us"`
	AfterMeanUs    float64 `json:"after_mean_us"`
	DeltaUs        float64 `json:"delta_us"`
	DeltaPct       float64 `json:"delta_pct"`
	DeltaPctNA     bool    `json:"delta_pct_na,omitempty"`
	ShareOfJumpPct float64 `json:"share_of_jump_pct"`
}

// ChangePoint describes a statistically significant two-segment mean-shift split.
type ChangePoint struct {
	Detected             bool            `json:"detected"`
	RunIndex             int             `json:"run_index"` // 0-based index of first run in new regime
	RunLabel             string          `json:"run_label"`
	MetricID             string          `json:"metric_id"`
	BeforeMean           float64         `json:"before_mean"`
	AfterMean            float64         `json:"after_mean"`
	Delta                float64         `json:"delta"`
	DeltaPct             float64         `json:"delta_pct"`
	DeltaPctNA           bool            `json:"delta_pct_na,omitempty"`
	VarianceReductionPct float64         `json:"variance_reduction_pct"`
	EffectSize           float64         `json:"effect_size"`
	TopCulprits          []CulpritKernel `json:"top_culprits,omitempty"`
}

// MetricTrend summarizes longitudinal drift, OLS regression slope, R^2, and change-point for one metric.
type MetricTrend struct {
	ID              string       `json:"id"`
	Name            string       `json:"name"`
	Unit            string       `json:"unit"`
	HigherIsBetter  bool         `json:"higher_is_better"`
	Values          []float64    `json:"values"`
	First           float64      `json:"first"`
	Latest          float64      `json:"latest"`
	Min             float64      `json:"min"`
	Max             float64      `json:"max"`
	Mean            float64      `json:"mean"`
	CumulativeDelta float64      `json:"cumulative_delta"`
	CumulativePct   float64      `json:"cumulative_pct"`
	CumulativePctNA bool         `json:"cumulative_pct_na,omitempty"`
	SlopePerRun     float64      `json:"slope_per_run"`
	Intercept       float64      `json:"intercept"`
	SlopePctPerRun  float64      `json:"slope_pct_per_run"`
	R2              float64      `json:"r2"`
	Direction       string       `json:"direction"` // "regressing" | "improving" | "stable"
	ChangePoint     *ChangePoint `json:"change_point,omitempty"`
}

// KernelTrend tracks a single (optionally normalized) GPU kernel's total duration across runs.
type KernelTrend struct {
	Name           string    `json:"name"`
	Class          string    `json:"class"`
	ValuesUs       []float64 `json:"values_us"`
	FirstUs        float64   `json:"first_us"`
	LatestUs       float64   `json:"latest_us"`
	DeltaUs        float64   `json:"delta_us"`
	DeltaPct       float64   `json:"delta_pct"`
	DeltaPctNA     bool      `json:"delta_pct_na,omitempty"`
	SlopeUsPerRun  float64   `json:"slope_us_per_run"`
	SlopePctPerRun float64   `json:"slope_pct_per_run"`
	R2             float64   `json:"r2"`
	RunsPresent    int       `json:"runs_present"`
	Status         string    `json:"status"` // "creeping" | "jumped" | "improving" | "stable" | "added" | "removed"
}

// TrendReport is the complete longitudinal CI performance trend & change-point report.
type TrendReport struct {
	SchemaVersion      string                 `json:"schema_version"`
	SeriesName         string                 `json:"series_name"`
	RunCount           int                    `json:"run_count"`
	PrimaryMetricID    string                 `json:"primary_metric_id"`
	PrimaryMetricName  string                 `json:"primary_metric_name"`
	PrimaryMetricUnit  string                 `json:"primary_metric_unit"`
	NormalizedKernels  bool                   `json:"normalized_kernels"`
	Runs               []RunPoint             `json:"runs"`
	Metrics            map[string]MetricTrend `json:"metrics"`
	MetricList         []MetricTrend          `json:"metric_list"`
	PrimaryChangePoint *ChangePoint           `json:"primary_change_point,omitempty"`
	Kernels            []KernelTrend          `json:"kernels,omitempty"`
	Findings           []analyze.Finding      `json:"findings,omitempty"`
	Gate               *diff.GateSummary      `json:"gate,omitempty"`
	Warnings           []string               `json:"warnings,omitempty"`
}
