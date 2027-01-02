package cluster

import (
	"runtime"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
)

// SchemaVersion identifies the JSON output schema version for ClusterReport.
const SchemaVersion = "1.0"

// StragglerType classifies the distributed slowdown pattern across ranks.
type StragglerType string

const (
	StragglerNone       StragglerType = "none"
	StragglerPersistent StragglerType = "persistent_straggler"
	StragglerRotating   StragglerType = "rotating_straggler"
	StragglerHost       StragglerType = "host_straggler"
)

// Options controls multi-rank cluster ingestion and analysis.
type Options struct {
	AnalyzeOptions analyze.Options
	ParseOptions   parser.ParseOptions
	MaxWorkers     int // <= 0 uses runtime.NumCPU()
}

// DefaultOptions returns production defaults aligned with single-trace analysis.
func DefaultOptions() Options {
	return Options{
		AnalyzeOptions: analyze.DefaultOptions(),
		ParseOptions:   parser.DefaultParseOptions(),
		MaxWorkers:     runtime.NumCPU(),
	}
}

// RankInput pairs a rank identifier and source file path with its analyzed Report.
type RankInput struct {
	Rank     int
	FilePath string
	Report   *analyze.Report
}

// RankSummary captures key performance, communication, idle, step, and memory metrics for one rank.
type RankSummary struct {
	Rank                 int     `json:"rank"`
	TraceName            string  `json:"trace_name"`
	FilePath             string  `json:"file_path,omitempty"`
	Backend              string  `json:"backend,omitempty"`
	WorldSizeMeta        int     `json:"world_size_meta,omitempty"`
	WallTimeUs           float64 `json:"wall_time_us"`
	GPUWindowUs          float64 `json:"gpu_window_us"`
	ActiveGPUUs          float64 `json:"active_gpu_us"`
	ActiveGPUPct         float64 `json:"active_gpu_pct"`
	ComputeUs            float64 `json:"compute_us"`
	ComputePct           float64 `json:"compute_pct"`
	CommUs               float64 `json:"comm_us"`
	CommPct              float64 `json:"comm_pct"`
	NonOverlappedCommUs  float64 `json:"non_overlapped_comm_us"`
	NonOverlappedCommPct float64 `json:"non_overlapped_comm_pct"`
	MemoryUs             float64 `json:"memory_us"`
	MemoryPct            float64 `json:"memory_pct"`
	NonOverlappedMemPct  float64 `json:"non_overlapped_memory_pct"`
	IdleUs               float64 `json:"idle_us"`
	IdlePct              float64 `json:"idle_pct"`
	HostWaitPct          float64 `json:"host_wait_pct"`
	SyncStallUs          float64 `json:"sync_stall_us"`
	SyncStallPct         float64 `json:"sync_stall_pct"`
	KernelWaitPct        float64 `json:"kernel_wait_pct"`
	CommOverlapPct       float64 `json:"comm_overlap_pct"`
	HasComm              bool    `json:"has_comm"`
	PeakVRAMBytes        int64   `json:"peak_vram_bytes"`
	PeakReservedBytes    int64   `json:"peak_reserved_bytes"`
	PeakMemoryOp         string  `json:"peak_memory_op,omitempty"`
	MeanStepUs           float64 `json:"mean_step_us"`
	StepJitterCVPct      float64 `json:"step_jitter_cv_pct"`
	StepCount            int     `json:"step_count"`
	KernelCount          int     `json:"kernel_count"`
	IsPrimaryStraggler   bool    `json:"is_primary_straggler,omitempty"`
}

// ImbalanceMetrics summarizes cross-rank compute, communication, step, and memory skew.
type ImbalanceMetrics struct {
	ClusterActiveGPUPct      float64 `json:"cluster_active_gpu_pct"`
	ClusterComputePct        float64 `json:"cluster_compute_pct"`
	ClusterCommOverlapPct    float64 `json:"cluster_comm_overlap_pct"`
	HasComm                  bool    `json:"has_comm"`
	ActiveGPUMinPct          float64 `json:"active_gpu_min_pct"`
	ActiveGPUMaxPct          float64 `json:"active_gpu_max_pct"`
	ActiveGPUSpreadPP        float64 `json:"active_gpu_spread_pp"`
	ComputeMinUs             float64 `json:"compute_min_us"`
	ComputeMedianUs          float64 `json:"compute_median_us"`
	ComputeMaxUs             float64 `json:"compute_max_us"`
	ComputeSpreadUs          float64 `json:"compute_spread_us"`
	ComputeMaxMinRatio       float64 `json:"compute_max_min_ratio"`
	ComputeSkewPct           float64 `json:"compute_skew_pct"` // (max - min) / min * 100
	ComputeMinZero           bool    `json:"compute_min_zero,omitempty"`
	ComputeCVPct             float64 `json:"compute_cv_pct"`
	ComputeMinRank           int     `json:"compute_min_rank"`
	ComputeMaxRank           int     `json:"compute_max_rank"`
	CommMinUs                float64 `json:"comm_min_us"`
	CommMaxUs                float64 `json:"comm_max_us"`
	CommSpreadUs             float64 `json:"comm_spread_us"`
	CommMaxMinRatio          float64 `json:"comm_max_min_ratio"`
	CommSkewPct              float64 `json:"comm_skew_pct"` // (max - min) / min * 100
	CommMinZero              bool    `json:"comm_min_zero,omitempty"`
	CommCVPct                float64 `json:"comm_cv_pct"`
	CommMinRank              int     `json:"comm_min_rank"`
	CommMaxRank              int     `json:"comm_max_rank"`
	StepTimeMinUs            float64 `json:"step_time_min_us"`
	StepTimeMaxUs            float64 `json:"step_time_max_us"`
	StepTimeSpreadUs         float64 `json:"step_time_spread_us"`
	StepTimeSkewPct          float64 `json:"step_time_skew_pct"`
	HasMemory                bool    `json:"has_memory"`
	PeakVRAMMinBytes         int64   `json:"peak_vram_min_bytes"`
	PeakVRAMMaxBytes         int64   `json:"peak_vram_max_bytes"`
	PeakVRAMSpreadBytes      int64   `json:"peak_vram_spread_bytes"`
	PeakVRAMMaxMinRatio      float64 `json:"peak_vram_max_min_ratio"`
	PeakVRAMImbalancePct     float64 `json:"peak_vram_imbalance_pct"` // (max - min) / min * 100
	PeakVRAMMinRank          int     `json:"peak_vram_min_rank"`
	PeakVRAMMaxRank          int     `json:"peak_vram_max_rank"`
	TotalWastedBarrierWaitUs float64 `json:"total_wasted_barrier_wait_us"`
}

// StepRankCell represents one rank's performance within a single matched ProfilerStep.
type StepRankCell struct {
	Rank           int     `json:"rank"`
	ComputeUs      float64 `json:"compute_us"`
	EffectiveUs    float64 `json:"effective_us"`
	ActivePct      float64 `json:"active_pct"`
	DeltaFromMinUs float64 `json:"delta_from_min_us"`
	DeltaFromMinPc float64 `json:"delta_from_min_pct"`
	IsSlowest      bool    `json:"is_slowest,omitempty"`
}

// StepStragglerRow holds cross-rank measurements for one synchronized ProfilerStep number.
type StepStragglerRow struct {
	StepNumber   int            `json:"step_number"`
	StepName     string         `json:"step_name"`
	FastestRank  int            `json:"fastest_rank"`
	SlowestRank  int            `json:"slowest_rank"`
	MinComputeUs float64        `json:"min_compute_us"`
	MaxComputeUs float64        `json:"max_compute_us"`
	SpreadUs     float64        `json:"spread_us"`
	SkewPct      float64        `json:"skew_pct"`
	Metric       string         `json:"metric"` // "compute_us" or "effective_us"
	Cells        []StepRankCell `json:"cells"`
}

// StragglerAnalysis classifies persistent vs rotating straggler behavior across steps and ranks.
type StragglerAnalysis struct {
	Type                 StragglerType      `json:"type"`
	PrimaryStragglerRank int                `json:"primary_straggler_rank"` // -1 if none
	SlowestStepSharePct  float64            `json:"slowest_step_share_pct"`
	ExtraComputeUs       float64            `json:"extra_compute_us"`
	PeerBarrierWaitUs    float64            `json:"peer_barrier_wait_us"`
	InverseCommConfirmed bool               `json:"inverse_comm_confirmed,omitempty"`
	StepsAnalyzed        int                `json:"steps_analyzed"`
	StepMatrix           []StepStragglerRow `json:"step_matrix,omitempty"`
}

// CollectiveSkewStat captures cross-rank barrier skew for one NCCL/RCCL collective kernel.
type CollectiveSkewStat struct {
	Name              string          `json:"name"`
	Family            string          `json:"family"`
	RanksPresent      int             `json:"ranks_present"`
	TotalCalls        int             `json:"total_calls"`
	MinTotalUs        float64         `json:"min_total_us"`
	MedianTotalUs     float64         `json:"median_total_us"`
	MaxTotalUs        float64         `json:"max_total_us"`
	SpreadUs          float64         `json:"spread_us"`
	SkewPct           float64         `json:"skew_pct"`
	WastedWaitUs      float64         `json:"wasted_wait_us"` // sum_r(dur_r - min_dur)
	MinRank           int             `json:"min_rank"`
	MaxRank           int             `json:"max_rank"`
	CallCountMismatch bool            `json:"call_count_mismatch,omitempty"`
	PerRankUs         map[int]float64 `json:"per_rank_us,omitempty"`
	PerRankCalls      map[int]int     `json:"per_rank_calls,omitempty"`
}

// ClusterReport is the complete multi-rank distributed analysis output.
type ClusterReport struct {
	SchemaVersion      string               `json:"schema_version"`
	ClusterName        string               `json:"cluster_name"`
	WorldSize          int                  `json:"world_size"`
	Backend            string               `json:"backend,omitempty"`
	ClippedToSteps     bool                 `json:"clipped_to_steps,omitempty"`
	SkippedWarmupSteps int                  `json:"skipped_warmup_steps,omitempty"`
	Warnings           []string             `json:"warnings,omitempty"`
	Ranks              []RankSummary        `json:"ranks"`
	Imbalance          ImbalanceMetrics     `json:"imbalance"`
	Straggler          StragglerAnalysis    `json:"straggler"`
	Collectives        []CollectiveSkewStat `json:"collectives,omitempty"`
	Findings           []analyze.Finding    `json:"findings"`
	Gate               *diff.GateSummary    `json:"gate,omitempty"`
}
