package analyze

import (
	"github.com/LynPtl/pt-go-kinetodiff/internal/correlate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

// SchemaVersion identifies the JSON output schema version for Report.
const SchemaVersion = "1.0"

// Options controls analyzer parameters.
type Options struct {
	// KernelWaitThresholdUs is the maximum inter-kernel gap duration (us) classified
	// as Kernel Wait rather than Host Wait (aligned with Meta HTA default 30us).
	KernelWaitThresholdUs float64
	// TopN limits top culprit tables in summaries (0 = keep all).
	TopN int
	// MaxTimelineSpans bounds GPU spans retained for interactive HTML timeline rendering.
	MaxTimelineSpans int
	// ClipToSteps restricts GPU temporal and idle analysis strictly to complete ProfilerStep#*
	// iteration windows (for HTA-exact iteration boundary alignment).
	ClipToSteps bool
	// SkipWarmupSteps skips the first N ProfilerStep#* iterations when ClipToSteps is enabled
	// (or when computing step summary statistics if > 0).
	SkipWarmupSteps int
	// HTACompatIdle aligns non-sync idle gap classification precedence with Meta HTA 0.5.0:
	// gaps where the host launched the next kernel after the previous kernel ended
	// (nextLaunchTS > gap.Start, excluding negative clock skew) are classified as Host Wait
	// even when gapDur <= KernelWaitThresholdUs.
	HTACompatIdle bool
}

// DefaultOptions returns industry-standard HTA-aligned defaults.
func DefaultOptions() Options {
	return Options{
		KernelWaitThresholdUs: 30.0,
		TopN:                  25,
		MaxTimelineSpans:      1500,
	}
}

// TemporalBreakdown holds exact sweep-line GPU temporal metrics.
// Exclusive* + IdleUs == WindowUs (sums strictly to 100%).
// Raw* values are exact per-category unions (may overlap across concurrent streams).
type TemporalBreakdown struct {
	WindowUs              float64 `json:"window_us"`
	ActiveGPUUs           float64 `json:"active_gpu_us"`
	ActiveGPUPct          float64 `json:"active_gpu_pct"`
	IdleUs                float64 `json:"idle_us"`
	IdlePct               float64 `json:"idle_pct"`
	ComputeUs             float64 `json:"compute_us"`
	ComputePct            float64 `json:"compute_pct"`
	CommUs                float64 `json:"comm_us"`
	CommPct               float64 `json:"comm_pct"`
	NonOverlappedCommUs   float64 `json:"non_overlapped_comm_us"`
	NonOverlappedCommPct  float64 `json:"non_overlapped_comm_pct"`
	MemoryUs              float64 `json:"memory_us"`
	MemoryPct             float64 `json:"memory_pct"`
	NonOverlappedMemUs    float64 `json:"non_overlapped_memory_us"`
	NonOverlappedMemPct   float64 `json:"non_overlapped_memory_pct"`
	OtherGPUUs            float64 `json:"other_gpu_us"`
	NonOverlappedOtherUs  float64 `json:"non_overlapped_other_us"`
	NonOverlappedOtherPct float64 `json:"non_overlapped_other_pct"`
	CommComputeOverlapUs  float64 `json:"comm_compute_overlap_us"`
	CommComputeOverlapPct float64 `json:"comm_compute_overlap_pct"`
	HasComm               bool    `json:"has_comm"`
}

// DeviceBreakdown holds per-GPU sweep-line temporal and idle breakdowns.
type DeviceBreakdown struct {
	DeviceID    int32             `json:"device_id"`
	DeviceName  string            `json:"device_name,omitempty"`
	Streams     []int32           `json:"streams"`
	KernelCount int               `json:"kernel_count"`
	WindowStart float64           `json:"window_start_us"`
	WindowEnd   float64           `json:"window_end_us"`
	Temporal    TemporalBreakdown `json:"temporal"`
	Idle        IdleBreakdown     `json:"idle"`
}

// BubbleKind categorizes a GPU idle gap (Meta HTA taxonomy + explicit Sync Stall).
type BubbleKind string

const (
	BubbleHostWait   BubbleKind = "host_wait"
	BubbleKernelWait BubbleKind = "kernel_wait"
	BubbleSyncStall  BubbleKind = "sync_stall"
)

// BubbleEvent describes a single significant GPU idle gap.
type BubbleEvent struct {
	DeviceID   int32      `json:"device_id"`
	StartUs    float64    `json:"start_us"`
	RelStartUs float64    `json:"rel_start_us"`
	DurUs      float64    `json:"dur_us"`
	Kind       BubbleKind `json:"kind"`
	PrevKernel string     `json:"prev_kernel,omitempty"`
	NextKernel string     `json:"next_kernel,omitempty"`
	CulpritOp  string     `json:"culprit_op,omitempty"`
	SyncAPI    string     `json:"sync_api,omitempty"`
}

// IdleBreakdown decomposes GPU idle time into Host Wait, Kernel Wait, and Sync Stall.
type IdleBreakdown struct {
	TotalIdleUs          float64       `json:"total_idle_us"`
	TotalIdlePct         float64       `json:"total_idle_pct"`
	GapCount             int           `json:"gap_count"`
	HostWaitUs           float64       `json:"host_wait_us"`
	HostWaitPct          float64       `json:"host_wait_pct"` // % of GPU window
	HostWaitShare        float64       `json:"host_wait_share_pct"`
	KernelWaitUs         float64       `json:"kernel_wait_us"`
	KernelWaitPct        float64       `json:"kernel_wait_pct"`
	KernelWaitShare      float64       `json:"kernel_wait_share_pct"`
	SyncStallUs          float64       `json:"sync_stall_us"`
	SyncStallPct         float64       `json:"sync_stall_pct"`
	SyncStallShare       float64       `json:"sync_stall_share_pct"`
	LateLaunchShortGapUs float64       `json:"late_launch_short_gap_us,omitempty"`
	HTACompatIdle        bool          `json:"hta_compat_idle,omitempty"`
	TopBubbles           []BubbleEvent `json:"top_bubbles,omitempty"`
}

// LaunchBoundOp identifies a CPU operator launching excessive tiny kernels.
type LaunchBoundOp struct {
	Name            string  `json:"name"`
	KernelCount     int     `json:"kernel_count"`
	SmallCount      int     `json:"small_kernel_count"`
	TotalKernelUs   float64 `json:"total_kernel_us"`
	MeanKernelUs    float64 `json:"mean_kernel_us"`
	HostLaunchUs    float64 `json:"host_launch_us"`
	LaunchOverheadX float64 `json:"launch_overhead_ratio"`
}

// SmallKernelStats summarizes tiny-kernel fragmentation and CPU launch pressure.
type SmallKernelStats struct {
	TotalKernels        int             `json:"total_kernels"`
	Under10UsCount      int             `json:"under_10us_count"`
	Under10UsPct        float64         `json:"under_10us_pct"`
	Under20UsCount      int             `json:"under_20us_count"`
	Under20UsPct        float64         `json:"under_20us_pct"`
	Under50UsCount      int             `json:"under_50us_count"`
	Under50UsPct        float64         `json:"under_50us_pct"`
	Under20UsTimeShare  float64         `json:"under_20us_time_share_pct"`
	HostLaunchTotalUs   float64         `json:"host_launch_total_us"`
	KernelTotalUs       float64         `json:"kernel_total_us"`
	LaunchOverheadRatio float64         `json:"launch_overhead_ratio"`
	TopLaunchBoundOps   []LaunchBoundOp `json:"top_launch_bound_ops,omitempty"`
}

// MemorySamplePoint is a downsampled point on the GPU memory timeline.
type MemorySamplePoint struct {
	RelTSUs        float64 `json:"rel_ts_us"`
	AllocatedBytes int64   `json:"allocated_bytes"`
	ReservedBytes  int64   `json:"reserved_bytes"`
}

// DeviceMemorySummary tracks memory peak and downsampled timeline for a single GPU device.
type DeviceMemorySummary struct {
	DeviceID            int32               `json:"device_id"`
	EventCount          int                 `json:"event_count"`
	PeakAllocatedBytes  int64               `json:"peak_allocated_bytes"`
	PeakReservedBytes   int64               `json:"peak_reserved_bytes"`
	MaxSingleAllocBytes int64               `json:"max_single_alloc_bytes"`
	FragmentationRatio  float64             `json:"fragmentation_ratio"`
	UsedRunningSum      bool                `json:"used_running_sum,omitempty"`
	Timeline            []MemorySamplePoint `json:"timeline,omitempty"`
}

// MemorySummary captures peak VRAM usage, fragmentation, and peak spike attribution.
type MemorySummary struct {
	HasMemoryEvents     bool                  `json:"has_memory_events"`
	EventCount          int                   `json:"event_count"`
	PeakAllocatedBytes  int64                 `json:"peak_allocated_bytes"`
	PeakReservedBytes   int64                 `json:"peak_reserved_bytes"`
	MaxSingleAllocBytes int64                 `json:"max_single_alloc_bytes"`
	FragmentationRatio  float64               `json:"fragmentation_ratio"` // reserved / allocated at peak
	PeakTimestampUs     float64               `json:"peak_timestamp_us"`
	PeakRelTimestampUs  float64               `json:"peak_rel_timestamp_us"`
	PeakDevice          int32                 `json:"peak_device"`
	PeakOp              string                `json:"peak_op,omitempty"`
	PeakCallPath        []string              `json:"peak_call_path,omitempty"`
	MaxAllocOp          string                `json:"max_alloc_op,omitempty"`
	UsedRunningSum      bool                  `json:"used_running_sum,omitempty"`
	Timeline            []MemorySamplePoint   `json:"timeline,omitempty"`
	Devices             []DeviceMemorySummary `json:"devices,omitempty"`
}

// KernelStat aggregates execution metrics for a unique GPU kernel/memcpy/memset name.
type KernelStat struct {
	Name                    string   `json:"name"`
	Class                   string   `json:"class"`
	Calls                   int      `json:"calls"`
	TotalUs                 float64  `json:"total_us"`
	ShareOfActivePct        float64  `json:"share_of_active_pct"`
	MeanUs                  float64  `json:"mean_us"`
	MinUs                   float64  `json:"min_us"`
	P50Us                   float64  `json:"p50_us"`
	P95Us                   float64  `json:"p95_us"`
	P99Us                   float64  `json:"p99_us"`
	MaxUs                   float64  `json:"max_us"`
	AvgLaunchLatencyUs      float64  `json:"avg_launch_latency_us"`
	TotalBytes              int64    `json:"total_bytes,omitempty"`
	RegistersPerThread      int32    `json:"registers_per_thread,omitempty"`
	SharedMemoryBytes       int32    `json:"shared_memory_bytes,omitempty"`
	SampleGrid              [3]int32 `json:"sample_grid,omitempty"`
	SampleBlock             [3]int32 `json:"sample_block,omitempty"`
	TotalBlocks             int64    `json:"total_blocks,omitempty"`
	TheoreticalOccupancyPct float64  `json:"theoretical_occupancy_pct,omitempty"`
	OccupancyLimiter        string   `json:"occupancy_limiter,omitempty"`
	WaveEfficiencyPct       float64  `json:"wave_efficiency_pct,omitempty"`
	AchievedBandwidthGBs    float64  `json:"achieved_bandwidth_gbs,omitempty"`
	TopOwnerOps             []string `json:"top_owner_ops,omitempty"`
}

// CPUOpStat aggregates host and attributed device metrics for a unique CPU operator.
type CPUOpStat struct {
	Name             string  `json:"name"`
	Calls            int     `json:"calls"`
	TotalCPUUs       float64 `json:"total_cpu_us"`
	SelfCPUUs        float64 `json:"self_cpu_us"`
	MeanCPUUs        float64 `json:"mean_cpu_us"`
	GPUKernelCount   int     `json:"gpu_kernel_count"`
	GPUKernelTotalUs float64 `json:"gpu_kernel_total_us"`
	SyncCount        int     `json:"sync_count"`
	SyncTotalUs      float64 `json:"sync_total_us"`
	SmallKernelCount int     `json:"small_kernel_count"`
	InputDimsSample  string  `json:"input_dims_sample,omitempty"`
}

// SyncCallStat aggregates explicit host-device synchronization calls by API and owning op.
type SyncCallStat struct {
	API      string   `json:"api"`
	OwnerOp  string   `json:"owner_op"`
	Calls    int      `json:"calls"`
	TotalUs  float64  `json:"total_us"`
	MeanUs   float64  `json:"mean_us"`
	MaxUs    float64  `json:"max_us"`
	CallPath []string `json:"call_path,omitempty"`
}

// CallTreeNode is an aggregated hierarchical node for flamegraph / call-tree visualization.
type CallTreeNode struct {
	Name       string          `json:"name"`
	Kind       string          `json:"kind,omitempty"`
	Calls      int             `json:"calls"`
	TotalCPUUs float64         `json:"total_cpu_us"`
	SelfCPUUs  float64         `json:"self_cpu_us"`
	GPUUs      float64         `json:"gpu_us"`
	SyncUs     float64         `json:"sync_us"`
	Children   []*CallTreeNode `json:"children,omitempty"`
}

// TimelineSpan is a compact span for interactive HTML5 Canvas timeline rendering.
type TimelineSpan struct {
	DeviceID   int32   `json:"d"`
	Stream     int32   `json:"s"`
	RelStartUs float64 `json:"t"`
	DurUs      float64 `json:"dur"`
	Class      string  `json:"c"`
	Name       string  `json:"n"`
	OwnerOp    string  `json:"op,omitempty"`
}

// TimelineSyncMarker marks a host-device sync event on the timeline.
type TimelineSyncMarker struct {
	RelStartUs float64 `json:"t"`
	DurUs      float64 `json:"dur"`
	API        string  `json:"api"`
	OwnerOp    string  `json:"op,omitempty"`
}

// TimelineData packages timeline spans, bubbles, and sync markers for HTML reports.
type TimelineData struct {
	WindowUs    float64              `json:"window_us"`
	Spans       []TimelineSpan       `json:"spans"`
	Bubbles     []BubbleEvent        `json:"bubbles"`
	SyncMarkers []TimelineSyncMarker `json:"sync_markers"`
	TotalSpans  int                  `json:"total_spans"`
	Sampled     bool                 `json:"sampled"`
}

// Severity classifies automated root-cause findings.
type Severity string

const (
	SeverityCritical Severity = "CRITICAL"
	SeverityWarn     Severity = "WARN"
	SeverityInfo     Severity = "INFO"
)

// Finding is a structured, actionable root-cause performance diagnosis.
type Finding struct {
	ID             string   `json:"id"`
	Severity       Severity `json:"severity"`
	Category       string   `json:"category"`
	Title          string   `json:"title"`
	Metric         string   `json:"metric"`
	Summary        string   `json:"summary"`
	Evidence       []string `json:"evidence,omitempty"`
	Recommendation string   `json:"recommendation"`
}

// Report is the complete single-trace performance analysis result.
type Report struct {
	SchemaVersion      string                 `json:"schema_version"`
	TraceName          string                 `json:"trace_name"`
	TraceStats         trace.ParseStats       `json:"trace_stats"`
	CorrelateStats     correlate.Stats        `json:"correlate_stats"`
	DeviceProps        []trace.DeviceProperty `json:"device_properties,omitempty"`
	DistributedInfo    trace.DistributedInfo  `json:"distributed_info,omitempty"`
	WallTimeUs         float64                `json:"wall_time_us"`
	GPUWindowUs        float64                `json:"gpu_window_us"`
	TraceStartUs       float64                `json:"trace_start_us"`
	TraceEndUs         float64                `json:"trace_end_us"`
	GPUStartUs         float64                `json:"gpu_start_us"`
	GPUEndUs           float64                `json:"gpu_end_us"`
	ClippedToSteps     bool                   `json:"clipped_to_steps,omitempty"`
	SkippedWarmupSteps int                    `json:"skipped_warmup_steps,omitempty"`
	Temporal           TemporalBreakdown      `json:"temporal"`
	Devices            []DeviceBreakdown      `json:"devices"`
	Idle               IdleBreakdown          `json:"idle"`
	Steps              StepSummary            `json:"steps"`
	SmallKernels       SmallKernelStats       `json:"small_kernels"`
	Memory             MemorySummary          `json:"memory"`
	Kernels            []KernelStat           `json:"kernels"`
	CPUOps             []CPUOpStat            `json:"cpu_ops"`
	SyncCalls          []SyncCallStat         `json:"sync_calls,omitempty"`
	CallTree           *CallTreeNode          `json:"call_tree,omitempty"`
	Timeline           TimelineData           `json:"timeline"`
	Roofline           RooflineSummary        `json:"roofline"`
	Findings           []Finding              `json:"findings"`
}
