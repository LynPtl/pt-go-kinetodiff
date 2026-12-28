package diff

import (
	"fmt"
	"math"
	"sort"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
)

// SchemaVersion identifies the JSON output schema version for DiffReport.
const SchemaVersion = "1.0"

// ChangeStatus classifies a matched item across Baseline and Candidate.
type ChangeStatus string

const (
	StatusAdded     ChangeStatus = "added"
	StatusRemoved   ChangeStatus = "removed"
	StatusRegressed ChangeStatus = "regressed"
	StatusImproved  ChangeStatus = "improved"
	StatusUnchanged ChangeStatus = "unchanged"
)

// Options controls semantic diff thresholds.
type Options struct {
	// ChangeThresholdPct is the minimum relative % change to mark an item regressed/improved.
	ChangeThresholdPct float64
	// ChangeThresholdUs is the minimum absolute us delta to avoid noise on tiny items.
	ChangeThresholdUs float64
	// NormalizeKernels normalizes Triton/Inductor/CUDA JIT suffixes and pointer addresses
	// so semantically identical kernels match across traces (default true).
	NormalizeKernels bool
}

// DefaultOptions returns sensible noise-resistant diff thresholds.
func DefaultOptions() Options {
	return Options{
		ChangeThresholdPct: 2.0,
		ChangeThresholdUs:  50.0,
		NormalizeKernels:   true,
	}
}

// KPIDelta tracks a single top-level executive metric across Baseline and Candidate.
type KPIDelta struct {
	ID             string  `json:"id"`
	Name           string  `json:"name"`
	Unit           string  `json:"unit"`
	Base           float64 `json:"base"`
	Cand           float64 `json:"cand"`
	Delta          float64 `json:"delta"`
	DeltaPct       float64 `json:"delta_pct"`
	DeltaPctNA     bool    `json:"delta_pct_na,omitempty"`
	HigherIsBetter bool    `json:"higher_is_better"`
	Status         string  `json:"status"` // "improved", "regressed", "neutral"
}

// ExecutiveDiff summarizes high-level speedup/regression KPIs.
type ExecutiveDiff struct {
	BaseWallUs           float64    `json:"base_wall_us"`
	CandWallUs           float64    `json:"cand_wall_us"`
	WallDeltaUs          float64    `json:"wall_delta_us"`
	WallDeltaPct         float64    `json:"wall_delta_pct"`
	BaseGPUWindowUs      float64    `json:"base_gpu_window_us"`
	CandGPUWindowUs      float64    `json:"cand_gpu_window_us"`
	GPUWindowDeltaUs     float64    `json:"gpu_window_delta_us"`
	GPUWindowDeltaPct    float64    `json:"gpu_window_delta_pct"`
	SpeedupFactor        float64    `json:"speedup_factor"`
	IdlePctDeltaPP       float64    `json:"idle_pct_delta_pp"`
	HostWaitPctDeltaPP   float64    `json:"host_wait_pct_delta_pp"`
	SyncStallDeltaUs     float64    `json:"sync_stall_delta_us"`
	MemoryPeakDeltaBytes int64      `json:"memory_peak_delta_bytes"`
	MemoryPeakDeltaPct   float64    `json:"memory_peak_delta_pct"`
	CommOverlapDeltaPP   float64    `json:"comm_overlap_delta_pp"`
	KPIs                 []KPIDelta `json:"kpis"`
}

// CategoryDiff compares GPU temporal breakdown categories.
type CategoryDiff struct {
	Category   string  `json:"category"`
	BaseUs     float64 `json:"base_us"`
	CandUs     float64 `json:"cand_us"`
	DeltaUs    float64 `json:"delta_us"`
	DeltaPct   float64 `json:"delta_pct"`
	DeltaPctNA bool    `json:"delta_pct_na,omitempty"`
	BasePct    float64 `json:"base_pct"`
	CandPct    float64 `json:"cand_pct"`
	DeltaPP    float64 `json:"delta_pp"`
}

// KernelDiff compares a single GPU kernel across Baseline and Candidate.
type KernelDiff struct {
	Name          string       `json:"name"`
	Class         string       `json:"class"`
	Status        ChangeStatus `json:"status"`
	BaseCalls     int          `json:"base_calls"`
	CandCalls     int          `json:"cand_calls"`
	DeltaCalls    int          `json:"delta_calls"`
	BaseTotalUs   float64      `json:"base_total_us"`
	CandTotalUs   float64      `json:"cand_total_us"`
	DeltaTotalUs  float64      `json:"delta_total_us"`
	DeltaTotalPct float64      `json:"delta_total_pct"`
	DeltaPctNA    bool         `json:"delta_pct_na,omitempty"`
	BaseMeanUs    float64      `json:"base_mean_us"`
	CandMeanUs    float64      `json:"cand_mean_us"`
	DeltaMeanUs   float64      `json:"delta_mean_us"`
	DeltaMeanPct  float64      `json:"delta_mean_pct"`
	BaseP50Us     float64      `json:"base_p50_us"`
	CandP50Us     float64      `json:"cand_p50_us"`
	BaseP95Us     float64      `json:"base_p95_us"`
	CandP95Us     float64      `json:"cand_p95_us"`
	BaseP99Us     float64      `json:"base_p99_us"`
	CandP99Us     float64      `json:"cand_p99_us"`
	TopOwnerOps   []string     `json:"top_owner_ops,omitempty"`
}

// CPUOpDiff compares a single CPU operator (CPU + attributed GPU + sync) across traces.
type CPUOpDiff struct {
	Name           string       `json:"name"`
	Status         ChangeStatus `json:"status"`
	BaseCalls      int          `json:"base_calls"`
	CandCalls      int          `json:"cand_calls"`
	DeltaCalls     int          `json:"delta_calls"`
	BaseCPUUs      float64      `json:"base_cpu_us"`
	CandCPUUs      float64      `json:"cand_cpu_us"`
	DeltaCPUUs     float64      `json:"delta_cpu_us"`
	DeltaCPUPct    float64      `json:"delta_cpu_pct"`
	BaseSelfCPUUs  float64      `json:"base_self_cpu_us"`
	CandSelfCPUUs  float64      `json:"cand_self_cpu_us"`
	DeltaSelfCPUUs float64      `json:"delta_self_cpu_us"`
	BaseGPUUs      float64      `json:"base_gpu_us"`
	CandGPUUs      float64      `json:"cand_gpu_us"`
	DeltaGPUUs     float64      `json:"delta_gpu_us"`
	DeltaGPUPct    float64      `json:"delta_gpu_pct"`
	DeltaPctNA     bool         `json:"delta_pct_na,omitempty"`
	BaseSyncUs     float64      `json:"base_sync_us"`
	CandSyncUs     float64      `json:"cand_sync_us"`
	DeltaSyncUs    float64      `json:"delta_sync_us"`
}

// DiffCallTreeNode represents a merged Before/After frame in the differential flamegraph.
type DiffCallTreeNode struct {
	Name       string              `json:"name"`
	Kind       string              `json:"kind,omitempty"`
	BaseCalls  int                 `json:"base_calls"`
	CandCalls  int                 `json:"cand_calls"`
	BaseCPUUs  float64             `json:"base_cpu_us"`
	CandCPUUs  float64             `json:"cand_cpu_us"`
	DeltaCPUUs float64             `json:"delta_cpu_us"`
	BaseGPUUs  float64             `json:"base_gpu_us"`
	CandGPUUs  float64             `json:"cand_gpu_us"`
	DeltaGPUUs float64             `json:"delta_gpu_us"`
	DeltaPct   float64             `json:"delta_pct"`
	DeltaPctNA bool                `json:"delta_pct_na,omitempty"`
	Children   []*DiffCallTreeNode `json:"children,omitempty"`
}

// GateSummary is populated by internal/gate when CI thresholds are evaluated.
type GateSummary struct {
	Evaluated   bool             `json:"evaluated"`
	Passed      bool             `json:"passed"`
	PassedCount int              `json:"passed_count"`
	FailedCount int              `json:"failed_count"`
	Rules       []GateRuleResult `json:"rules,omitempty"`
}

// GateRuleResult describes one evaluated CI regression rule.
type GateRuleResult struct {
	Rule        string  `json:"rule"`
	Passed      bool    `json:"passed"`
	Actual      string  `json:"actual"`
	Threshold   string  `json:"threshold"`
	ActualValue float64 `json:"actual_value"`
	LimitValue  float64 `json:"limit_value"`
	Culprit     string  `json:"culprit,omitempty"`
	Message     string  `json:"message"`
}

// StepDiff compares per-step ProfilerStep#* latency and jitter across Baseline and Candidate.
type StepDiff struct {
	HasSteps         bool    `json:"has_steps"`
	BaseStepCount    int     `json:"base_step_count"`
	CandStepCount    int     `json:"cand_step_count"`
	BaseMeanStepUs   float64 `json:"base_mean_step_us"`
	CandMeanStepUs   float64 `json:"cand_mean_step_us"`
	DeltaMeanStepUs  float64 `json:"delta_mean_step_us"`
	DeltaMeanStepPct float64 `json:"delta_mean_step_pct"`
	BaseP50StepUs    float64 `json:"base_p50_step_us"`
	CandP50StepUs    float64 `json:"cand_p50_step_us"`
	BaseP95StepUs    float64 `json:"base_p95_step_us"`
	CandP95StepUs    float64 `json:"cand_p95_step_us"`
	BaseJitterCVPct  float64 `json:"base_jitter_cv_pct"`
	CandJitterCVPct  float64 `json:"cand_jitter_cv_pct"`
}

// DiffReport is the full semantic Before/After comparison between two analyzed traces.
type DiffReport struct {
	SchemaVersion     string            `json:"schema_version"`
	BaselineName      string            `json:"baseline_name"`
	CandidateName     string            `json:"candidate_name"`
	KernelsNormalized bool              `json:"kernels_normalized,omitempty"`
	Executive         ExecutiveDiff     `json:"executive"`
	Steps             StepDiff          `json:"steps"`
	Categories        []CategoryDiff    `json:"categories"`
	Kernels           []KernelDiff      `json:"kernels"`
	CPUOps            []CPUOpDiff       `json:"cpu_ops"`
	DiffCallTree      *DiffCallTreeNode `json:"diff_call_tree,omitempty"`
	Findings          []analyze.Finding `json:"findings"`
	Gate              *GateSummary      `json:"gate,omitempty"`
	Baseline          *analyze.Report   `json:"baseline,omitempty"`
	Candidate         *analyze.Report   `json:"candidate,omitempty"`
}

// Compare computes a complete semantic Before/After TraceDiff between base and cand.
func Compare(base, cand *analyze.Report, opts Options) *DiffReport {
	if opts.ChangeThresholdPct <= 0 {
		opts.ChangeThresholdPct = 2.0
	}
	if opts.ChangeThresholdUs <= 0 {
		opts.ChangeThresholdUs = 50.0
	}

	dr := &DiffReport{
		SchemaVersion:     SchemaVersion,
		BaselineName:      base.TraceName,
		CandidateName:     cand.TraceName,
		KernelsNormalized: opts.NormalizeKernels,
		Baseline:          base,
		Candidate:         cand,
	}

	dr.Executive = buildExecutiveDiff(base, cand)
	dr.Steps = buildStepDiff(base, cand)
	dr.Categories = buildCategoryDiffs(base, cand)
	dr.Kernels = buildKernelDiffs(base.Kernels, cand.Kernels, opts)
	dr.CPUOps = buildCPUOpDiffs(base.CPUOps, cand.CPUOps, opts)
	dr.DiffCallTree = mergeCallTrees(base.CallTree, cand.CallTree)
	dr.Findings = buildDiffFindings(dr)

	return dr
}

func buildExecutiveDiff(base, cand *analyze.Report) ExecutiveDiff {
	wallDelta := sanitizeFloat(cand.WallTimeUs - base.WallTimeUs)
	wallDeltaPct, _ := pctDeltaSafe(base.WallTimeUs, cand.WallTimeUs)
	gpuDelta := sanitizeFloat(cand.GPUWindowUs - base.GPUWindowUs)
	gpuDeltaPct, _ := pctDeltaSafe(base.GPUWindowUs, cand.GPUWindowUs)

	speedup := 1.0
	if base.GPUWindowUs > 0 && cand.GPUWindowUs > 0 {
		speedup = sanitizeFloat(base.GPUWindowUs / cand.GPUWindowUs)
	} else if base.WallTimeUs > 0 && cand.WallTimeUs > 0 {
		speedup = sanitizeFloat(base.WallTimeUs / cand.WallTimeUs)
	}

	memDelta := cand.Memory.PeakAllocatedBytes - base.Memory.PeakAllocatedBytes
	memDeltaPct, _ := pctDeltaSafe(float64(base.Memory.PeakAllocatedBytes), float64(cand.Memory.PeakAllocatedBytes))

	exec := ExecutiveDiff{
		BaseWallUs:           sanitizeFloat(base.WallTimeUs),
		CandWallUs:           sanitizeFloat(cand.WallTimeUs),
		WallDeltaUs:          wallDelta,
		WallDeltaPct:         wallDeltaPct,
		BaseGPUWindowUs:      sanitizeFloat(base.GPUWindowUs),
		CandGPUWindowUs:      sanitizeFloat(cand.GPUWindowUs),
		GPUWindowDeltaUs:     gpuDelta,
		GPUWindowDeltaPct:    gpuDeltaPct,
		SpeedupFactor:        speedup,
		IdlePctDeltaPP:       sanitizeFloat(cand.Temporal.IdlePct - base.Temporal.IdlePct),
		HostWaitPctDeltaPP:   sanitizeFloat(cand.Idle.HostWaitPct - base.Idle.HostWaitPct),
		SyncStallDeltaUs:     sanitizeFloat(cand.Idle.SyncStallUs - base.Idle.SyncStallUs),
		MemoryPeakDeltaBytes: memDelta,
		MemoryPeakDeltaPct:   memDeltaPct,
		CommOverlapDeltaPP:   sanitizeFloat(cand.Temporal.CommComputeOverlapPct - base.Temporal.CommComputeOverlapPct),
	}

	makeKPI := func(id, name, unit string, b, c float64, higherBetter bool, ppMode bool, minAbsDelta float64) KPIDelta {
		b = sanitizeFloat(b)
		c = sanitizeFloat(c)
		d := sanitizeFloat(c - b)
		dp, dpNA := pctDeltaSafe(b, c)
		status := "neutral"
		absD := math.Abs(d)

		significant := false
		if ppMode {
			significant = absD >= 0.5
		} else if absD >= minAbsDelta {
			if dpNA || math.Abs(dp) >= 1.0 {
				significant = true
			}
		}

		if significant {
			if (higherBetter && d > 0) || (!higherBetter && d < 0) {
				status = "improved"
			} else if d != 0 {
				status = "regressed"
			}
		}
		return KPIDelta{
			ID:             id,
			Name:           name,
			Unit:           unit,
			Base:           b,
			Cand:           c,
			Delta:          d,
			DeltaPct:       dp,
			DeltaPctNA:     dpNA,
			HigherIsBetter: higherBetter,
			Status:         status,
		}
	}

	exec.KPIs = []KPIDelta{
		makeKPI("gpu_window", "GPU Window Time", "ms", base.GPUWindowUs/1000.0, cand.GPUWindowUs/1000.0, false, false, 0.05),
		makeKPI("wall_time", "Trace Wall Time", "ms", base.WallTimeUs/1000.0, cand.WallTimeUs/1000.0, false, false, 0.05),
		makeKPI("gpu_active", "GPU Active", "%", base.Temporal.ActiveGPUPct, cand.Temporal.ActiveGPUPct, true, true, 0.5),
		makeKPI("compute_pct", "Compute Share", "%", base.Temporal.ComputePct, cand.Temporal.ComputePct, true, true, 0.5),
		makeKPI("idle_pct", "GPU Bubble / Idle", "%", base.Temporal.IdlePct, cand.Temporal.IdlePct, false, true, 0.5),
		makeKPI("host_wait", "Host Wait", "%", base.Idle.HostWaitPct, cand.Idle.HostWaitPct, false, true, 0.5),
		makeKPI("sync_stall", "Sync Stall", "ms", base.Idle.SyncStallUs/1000.0, cand.Idle.SyncStallUs/1000.0, false, false, 0.05),
		makeKPI("small_kernels", "Kernels <20us", "%", base.SmallKernels.Under20UsPct, cand.SmallKernels.Under20UsPct, false, true, 0.5),
	}

	if base.Temporal.HasComm || cand.Temporal.HasComm {
		exec.KPIs = append(exec.KPIs,
			makeKPI("comm_overlap", "Comm-Compute Overlap", "%", base.Temporal.CommComputeOverlapPct, cand.Temporal.CommComputeOverlapPct, true, true, 0.5),
		)
	}
	if base.Memory.HasMemoryEvents || cand.Memory.HasMemoryEvents {
		const mib = 1024.0 * 1024.0
		exec.KPIs = append(exec.KPIs,
			makeKPI("peak_vram", "Peak Allocated VRAM", "MiB", float64(base.Memory.PeakAllocatedBytes)/mib, float64(cand.Memory.PeakAllocatedBytes)/mib, false, false, 0.1),
		)
	}

	if base.Steps.HasSteps && cand.Steps.HasSteps {
		exec.KPIs = append(exec.KPIs,
			makeKPI("mean_step", "Mean Step Time", "ms", base.Steps.MeanStepUs/1000.0, cand.Steps.MeanStepUs/1000.0, false, false, 0.05),
		)
	}

	return exec
}

func buildStepDiff(base, cand *analyze.Report) StepDiff {
	if !base.Steps.HasSteps && !cand.Steps.HasSteps {
		return StepDiff{}
	}
	dp, _ := pctDeltaSafe(base.Steps.MeanStepUs, cand.Steps.MeanStepUs)
	return StepDiff{
		HasSteps:         true,
		BaseStepCount:    base.Steps.StepCount,
		CandStepCount:    cand.Steps.StepCount,
		BaseMeanStepUs:   sanitizeFloat(base.Steps.MeanStepUs),
		CandMeanStepUs:   sanitizeFloat(cand.Steps.MeanStepUs),
		DeltaMeanStepUs:  sanitizeFloat(cand.Steps.MeanStepUs - base.Steps.MeanStepUs),
		DeltaMeanStepPct: dp,
		BaseP50StepUs:    sanitizeFloat(base.Steps.P50StepUs),
		CandP50StepUs:    sanitizeFloat(cand.Steps.P50StepUs),
		BaseP95StepUs:    sanitizeFloat(base.Steps.P95StepUs),
		CandP95StepUs:    sanitizeFloat(cand.Steps.P95StepUs),
		BaseJitterCVPct:  sanitizeFloat(base.Steps.JitterCVPct),
		CandJitterCVPct:  sanitizeFloat(cand.Steps.JitterCVPct),
	}
}

func buildCategoryDiffs(base, cand *analyze.Report) []CategoryDiff {
	makeCat := func(name string, bUs, cUs, bPct, cPct float64) CategoryDiff {
		dp, na := pctDeltaSafe(bUs, cUs)
		return CategoryDiff{
			Category:   name,
			BaseUs:     sanitizeFloat(bUs),
			CandUs:     sanitizeFloat(cUs),
			DeltaUs:    sanitizeFloat(cUs - bUs),
			DeltaPct:   dp,
			DeltaPctNA: na,
			BasePct:    sanitizeFloat(bPct),
			CandPct:    sanitizeFloat(cPct),
			DeltaPP:    sanitizeFloat(cPct - bPct),
		}
	}
	return []CategoryDiff{
		makeCat("Compute", base.Temporal.ComputeUs, cand.Temporal.ComputeUs, base.Temporal.ComputePct, cand.Temporal.ComputePct),
		makeCat("Non-Overlapped Comm", base.Temporal.NonOverlappedCommUs, cand.Temporal.NonOverlappedCommUs, base.Temporal.NonOverlappedCommPct, cand.Temporal.NonOverlappedCommPct),
		makeCat("Memory (Memcpy/Memset)", base.Temporal.NonOverlappedMemUs, cand.Temporal.NonOverlappedMemUs, base.Temporal.NonOverlappedMemPct, cand.Temporal.NonOverlappedMemPct),
		makeCat("Idle: Host Wait", base.Idle.HostWaitUs, cand.Idle.HostWaitUs, base.Idle.HostWaitPct, cand.Idle.HostWaitPct),
		makeCat("Idle: Sync Stall", base.Idle.SyncStallUs, cand.Idle.SyncStallUs, base.Idle.SyncStallPct, cand.Idle.SyncStallPct),
		makeCat("Idle: Kernel Wait", base.Idle.KernelWaitUs, cand.Idle.KernelWaitUs, base.Idle.KernelWaitPct, cand.Idle.KernelWaitPct),
	}
}

func buildKernelDiffs(base, cand []analyze.KernelStat, opts Options) []KernelDiff {
	if opts.NormalizeKernels {
		base = aggregateNormalizedKernels(base)
		cand = aggregateNormalizedKernels(cand)
	}

	bMap := make(map[string]analyze.KernelStat, len(base))
	for _, k := range base {
		bMap[k.Name] = k
	}
	cMap := make(map[string]analyze.KernelStat, len(cand))
	for _, k := range cand {
		cMap[k.Name] = k
	}

	names := make(map[string]struct{}, len(base)+len(cand))
	for _, k := range base {
		names[k.Name] = struct{}{}
	}
	for _, k := range cand {
		names[k.Name] = struct{}{}
	}

	out := make([]KernelDiff, 0, len(names))
	for name := range names {
		bk, inB := bMap[name]
		ck, inC := cMap[name]

		totPct, totNA := pctDeltaSafe(bk.TotalUs, ck.TotalUs)
		meanPct, _ := pctDeltaSafe(bk.MeanUs, ck.MeanUs)

		kd := KernelDiff{
			Name:          name,
			BaseCalls:     bk.Calls,
			CandCalls:     ck.Calls,
			DeltaCalls:    ck.Calls - bk.Calls,
			BaseTotalUs:   sanitizeFloat(bk.TotalUs),
			CandTotalUs:   sanitizeFloat(ck.TotalUs),
			DeltaTotalUs:  sanitizeFloat(ck.TotalUs - bk.TotalUs),
			DeltaTotalPct: totPct,
			DeltaPctNA:    totNA,
			BaseMeanUs:    sanitizeFloat(bk.MeanUs),
			CandMeanUs:    sanitizeFloat(ck.MeanUs),
			DeltaMeanUs:   sanitizeFloat(ck.MeanUs - bk.MeanUs),
			DeltaMeanPct:  meanPct,
			BaseP50Us:     sanitizeFloat(bk.P50Us),
			CandP50Us:     sanitizeFloat(ck.P50Us),
			BaseP95Us:     sanitizeFloat(bk.P95Us),
			CandP95Us:     sanitizeFloat(ck.P95Us),
			BaseP99Us:     sanitizeFloat(bk.P99Us),
			CandP99Us:     sanitizeFloat(ck.P99Us),
		}
		if inC {
			kd.Class = ck.Class
			kd.TopOwnerOps = ck.TopOwnerOps
		} else {
			kd.Class = bk.Class
			kd.TopOwnerOps = bk.TopOwnerOps
		}

		switch {
		case !inB && inC:
			kd.Status = StatusAdded
		case inB && !inC:
			kd.Status = StatusRemoved
		case math.Abs(kd.DeltaTotalUs) < opts.ChangeThresholdUs || (!kd.DeltaPctNA && math.Abs(kd.DeltaTotalPct) < opts.ChangeThresholdPct):
			kd.Status = StatusUnchanged
		case kd.DeltaTotalUs > 0:
			kd.Status = StatusRegressed
		default:
			kd.Status = StatusImproved
		}
		out = append(out, kd)
	}

	sort.Slice(out, func(i, j int) bool {
		ai := math.Abs(out[i].DeltaTotalUs)
		aj := math.Abs(out[j].DeltaTotalUs)
		if ai != aj {
			return ai > aj
		}
		return out[i].Name < out[j].Name
	})
	return out
}

func buildCPUOpDiffs(base, cand []analyze.CPUOpStat, opts Options) []CPUOpDiff {
	bMap := make(map[string]analyze.CPUOpStat, len(base))
	for _, o := range base {
		bMap[o.Name] = o
	}
	cMap := make(map[string]analyze.CPUOpStat, len(cand))
	for _, o := range cand {
		cMap[o.Name] = o
	}
	names := make(map[string]struct{}, len(base)+len(cand))
	for _, o := range base {
		names[o.Name] = struct{}{}
	}
	for _, o := range cand {
		names[o.Name] = struct{}{}
	}

	out := make([]CPUOpDiff, 0, len(names))
	for name := range names {
		bo, inB := bMap[name]
		co, inC := cMap[name]

		cpuPct, cpuNA := pctDeltaSafe(bo.TotalCPUUs, co.TotalCPUUs)
		gpuPct, gpuNA := pctDeltaSafe(bo.GPUKernelTotalUs, co.GPUKernelTotalUs)

		od := CPUOpDiff{
			Name:           name,
			BaseCalls:      bo.Calls,
			CandCalls:      co.Calls,
			DeltaCalls:     co.Calls - bo.Calls,
			BaseCPUUs:      sanitizeFloat(bo.TotalCPUUs),
			CandCPUUs:      sanitizeFloat(co.TotalCPUUs),
			DeltaCPUUs:     sanitizeFloat(co.TotalCPUUs - bo.TotalCPUUs),
			DeltaCPUPct:    cpuPct,
			BaseSelfCPUUs:  sanitizeFloat(bo.SelfCPUUs),
			CandSelfCPUUs:  sanitizeFloat(co.SelfCPUUs),
			DeltaSelfCPUUs: sanitizeFloat(co.SelfCPUUs - bo.SelfCPUUs),
			BaseGPUUs:      sanitizeFloat(bo.GPUKernelTotalUs),
			CandGPUUs:      sanitizeFloat(co.GPUKernelTotalUs),
			DeltaGPUUs:     sanitizeFloat(co.GPUKernelTotalUs - bo.GPUKernelTotalUs),
			DeltaGPUPct:    gpuPct,
			DeltaPctNA:     gpuNA,
			BaseSyncUs:     sanitizeFloat(bo.SyncTotalUs),
			CandSyncUs:     sanitizeFloat(co.SyncTotalUs),
			DeltaSyncUs:    sanitizeFloat(co.SyncTotalUs - bo.SyncTotalUs),
		}

		primaryDelta := od.DeltaGPUUs
		primaryPct := od.DeltaGPUPct
		primaryNA := gpuNA
		if math.Abs(od.DeltaCPUUs) > math.Abs(primaryDelta) {
			primaryDelta = od.DeltaCPUUs
			primaryPct = od.DeltaCPUPct
			primaryNA = cpuNA
		}

		switch {
		case !inB && inC:
			od.Status = StatusAdded
		case inB && !inC:
			od.Status = StatusRemoved
		case math.Abs(primaryDelta) < opts.ChangeThresholdUs || (!primaryNA && math.Abs(primaryPct) < opts.ChangeThresholdPct):
			od.Status = StatusUnchanged
		case primaryDelta > 0:
			od.Status = StatusRegressed
		default:
			od.Status = StatusImproved
		}
		out = append(out, od)
	}

	sort.Slice(out, func(i, j int) bool {
		si := math.Abs(out[i].DeltaGPUUs) + math.Abs(out[i].DeltaSelfCPUUs) + math.Abs(out[i].DeltaSyncUs)
		sj := math.Abs(out[j].DeltaGPUUs) + math.Abs(out[j].DeltaSelfCPUUs) + math.Abs(out[j].DeltaSyncUs)
		if si != sj {
			return si > sj
		}
		return out[i].Name < out[j].Name
	})
	return out
}

func mergeCallTrees(base, cand *analyze.CallTreeNode) *DiffCallTreeNode {
	if base == nil && cand == nil {
		return nil
	}
	node := &DiffCallTreeNode{}
	if cand != nil {
		node.Name = cand.Name
		node.Kind = cand.Kind
		node.CandCalls = cand.Calls
		node.CandCPUUs = sanitizeFloat(cand.TotalCPUUs)
		node.CandGPUUs = sanitizeFloat(cand.GPUUs)
	}
	if base != nil {
		if node.Name == "" {
			node.Name = base.Name
			node.Kind = base.Kind
		}
		node.BaseCalls = base.Calls
		node.BaseCPUUs = sanitizeFloat(base.TotalCPUUs)
		node.BaseGPUUs = sanitizeFloat(base.GPUUs)
	}
	node.DeltaCPUUs = sanitizeFloat(node.CandCPUUs - node.BaseCPUUs)
	node.DeltaGPUUs = sanitizeFloat(node.CandGPUUs - node.BaseGPUUs)
	if node.BaseGPUUs > 0 || node.CandGPUUs > 0 {
		node.DeltaPct, node.DeltaPctNA = pctDeltaSafe(node.BaseGPUUs, node.CandGPUUs)
	} else {
		node.DeltaPct, node.DeltaPctNA = pctDeltaSafe(node.BaseCPUUs, node.CandCPUUs)
	}

	bKids := make(map[string]*analyze.CallTreeNode)
	if base != nil {
		for _, c := range base.Children {
			bKids[c.Name] = c
		}
	}
	cKids := make(map[string]*analyze.CallTreeNode)
	if cand != nil {
		for _, c := range cand.Children {
			cKids[c.Name] = c
		}
	}
	names := make(map[string]struct{}, len(bKids)+len(cKids))
	for k := range bKids {
		names[k] = struct{}{}
	}
	for k := range cKids {
		names[k] = struct{}{}
	}

	if len(names) > 0 {
		kids := make([]*DiffCallTreeNode, 0, len(names))
		for name := range names {
			kids = append(kids, mergeCallTrees(bKids[name], cKids[name]))
		}
		sort.Slice(kids, func(i, j int) bool {
			wi := math.Max(kids[i].BaseCPUUs+kids[i].BaseGPUUs, kids[i].CandCPUUs+kids[i].CandGPUUs)
			wj := math.Max(kids[j].BaseCPUUs+kids[j].BaseGPUUs, kids[j].CandCPUUs+kids[j].CandGPUUs)
			if wi != wj {
				return wi > wj
			}
			return kids[i].Name < kids[j].Name
		})
		node.Children = kids
	}
	return node
}

func buildDiffFindings(dr *DiffReport) []analyze.Finding {
	var findings []analyze.Finding
	ex := dr.Executive

	// 1. Overall wall / GPU window shift
	if ex.GPUWindowDeltaPct >= 5.0 {
		sev := analyze.SeverityWarn
		if ex.GPUWindowDeltaPct >= 15.0 {
			sev = analyze.SeverityCritical
		}
		findings = append(findings, analyze.Finding{
			ID:             "diff_gpu_window_regression",
			Severity:       sev,
			Category:       "Overall Regression",
			Title:          "GPU Execution Window Regressed",
			Metric:         fmt.Sprintf("%+.1f%% (%+.2f ms, %.2fx)", ex.GPUWindowDeltaPct, ex.GPUWindowDeltaUs/1000.0, ex.SpeedupFactor),
			Summary:        fmt.Sprintf("Candidate GPU window increased from %.2f ms to %.2f ms.", ex.BaseGPUWindowUs/1000.0, ex.CandGPUWindowUs/1000.0),
			Recommendation: "Inspect the top regressed categories (Sync Stall, Host Wait, Non-Overlapped Comm, or top regressed kernels) below.",
		})
	} else if ex.GPUWindowDeltaPct <= -5.0 {
		findings = append(findings, analyze.Finding{
			ID:             "diff_gpu_window_improvement",
			Severity:       analyze.SeverityInfo,
			Category:       "Overall Speedup",
			Title:          "GPU Execution Window Improved",
			Metric:         fmt.Sprintf("%+.1f%% (%+.2f ms, %.2fx speedup)", ex.GPUWindowDeltaPct, ex.GPUWindowDeltaUs/1000.0, ex.SpeedupFactor),
			Summary:        fmt.Sprintf("Candidate GPU window improved from %.2f ms to %.2f ms.", ex.BaseGPUWindowUs/1000.0, ex.CandGPUWindowUs/1000.0),
			Recommendation: "Verify numeric equivalence and check remaining idle bubbles or top compute kernels for further wins.",
		})
	}

	// 2. Sync Stall regression
	if ex.SyncStallDeltaUs >= 1000.0 {
		sev := analyze.SeverityWarn
		if ex.SyncStallDeltaUs >= 10000.0 {
			sev = analyze.SeverityCritical
		}
		// Sort CPU ops copy by DeltaSyncUs desc to surface the true worst sync culprits.
		syncOps := make([]CPUOpDiff, 0, 8)
		for _, op := range dr.CPUOps {
			if op.DeltaSyncUs > 500.0 {
				syncOps = append(syncOps, op)
			}
		}
		sort.Slice(syncOps, func(i, j int) bool {
			return syncOps[i].DeltaSyncUs > syncOps[j].DeltaSyncUs
		})
		var ev []string
		for i := 0; i < len(syncOps) && i < 3; i++ {
			op := syncOps[i]
			ev = append(ev, fmt.Sprintf("CPU op %s: sync %+.2f ms (%.2f -> %.2f ms)",
				op.Name, op.DeltaSyncUs/1000.0, op.BaseSyncUs/1000.0, op.CandSyncUs/1000.0))
		}
		findings = append(findings, analyze.Finding{
			ID:             "diff_sync_regression",
			Severity:       sev,
			Category:       "Synchronization Regression",
			Title:          "New Host-Device Sync Stalls Introduced",
			Metric:         fmt.Sprintf("%+.2f ms sync idle", ex.SyncStallDeltaUs/1000.0),
			Summary:        fmt.Sprintf("GPU sync-induced idle time jumped by %+.2f ms compared to baseline.", ex.SyncStallDeltaUs/1000.0),
			Evidence:       ev,
			Recommendation: "Audit newly added .item() / .cpu() / blocking cudaMemcpy or cudaStreamSynchronize calls in the attributed CPU ops.",
		})
	}

	// 3. GPU Bubble / Host Wait increase
	if ex.IdlePctDeltaPP >= 3.0 {
		sev := analyze.SeverityWarn
		if ex.IdlePctDeltaPP >= 10.0 {
			sev = analyze.SeverityCritical
		}
		findings = append(findings, analyze.Finding{
			ID:             "diff_bubble_increase",
			Severity:       sev,
			Category:       "GPU Bubble Regression",
			Title:          "GPU Idle / Bubble Rate Increased",
			Metric:         fmt.Sprintf("%+.1f pp idle (Host Wait %+.1f pp)", ex.IdlePctDeltaPP, ex.HostWaitPctDeltaPP),
			Summary:        fmt.Sprintf("GPU idle rose from %.1f%% to %.1f%%.", dr.Baseline.Temporal.IdlePct, dr.Candidate.Temporal.IdlePct),
			Recommendation: "Compare the interactive Before/After Timeline Minimap to pinpoint newly introduced gaps and check CPU host dispatch or DataLoader overhead.",
		})
	}

	// 4. Communication overlap regression
	if dr.Candidate.Temporal.HasComm && ex.CommOverlapDeltaPP <= -10.0 {
		sev := analyze.SeverityWarn
		if ex.CommOverlapDeltaPP <= -25.0 {
			sev = analyze.SeverityCritical
		}
		findings = append(findings, analyze.Finding{
			ID:             "diff_comm_overlap_drop",
			Severity:       sev,
			Category:       "Communication Overlap",
			Title:          "Comm-Compute Overlap Degraded",
			Metric:         fmt.Sprintf("%+.1f pp (%.1f%% -> %.1f%%)", ex.CommOverlapDeltaPP, dr.Baseline.Temporal.CommComputeOverlapPct, dr.Candidate.Temporal.CommComputeOverlapPct),
			Summary:        "Collective communication is overlapping significantly less with compute kernels in the candidate trace.",
			Recommendation: "Check for stream serialization, newly introduced sync points before NCCL calls, or changed DDP/FSDP bucket boundaries.",
		})
	}

	// 5. Top individual kernel regressions
	var regKernels []string
	totalRegMatches := 0
	for _, k := range dr.Kernels {
		if (k.Status == StatusRegressed || k.Status == StatusAdded) && k.DeltaTotalUs >= 500.0 {
			totalRegMatches++
			if len(regKernels) < 4 {
				pctLabel := fmt.Sprintf("%+.1f%%", k.DeltaTotalPct)
				if k.DeltaPctNA {
					pctLabel = "new"
				}
				regKernels = append(regKernels, fmt.Sprintf("%s [%s]: %+.2f ms (%s), calls %d -> %d",
					k.Name, k.Status, k.DeltaTotalUs/1000.0, pctLabel, k.BaseCalls, k.CandCalls))
			}
		}
	}
	if totalRegMatches > 0 {
		findings = append(findings, analyze.Finding{
			ID:             "diff_kernel_regressions",
			Severity:       analyze.SeverityWarn,
			Category:       "Kernel Regressions",
			Title:          "Top Regressed or Newly Added GPU Kernels",
			Metric:         fmt.Sprintf("%d significant kernel regressions", totalRegMatches),
			Summary:        "One or more individual GPU kernels significantly increased total execution time.",
			Evidence:       regKernels,
			Recommendation: "Check if kernel dispatch switched to a slower fallback (e.g. non-TensorCore GEMM, unfused elementwise loop, or higher call count).",
		})
	}

	// 6. Peak VRAM regression
	if dr.Baseline.Memory.HasMemoryEvents && dr.Candidate.Memory.HasMemoryEvents && ex.MemoryPeakDeltaPct >= 10.0 {
		sev := analyze.SeverityWarn
		if ex.MemoryPeakDeltaPct >= 25.0 {
			sev = analyze.SeverityCritical
		}
		findings = append(findings, analyze.Finding{
			ID:             "diff_memory_regression",
			Severity:       sev,
			Category:       "Memory Regression",
			Title:          "Peak GPU Memory Allocated Increased",
			Metric:         fmt.Sprintf("%+.1f%% (%s -> %s)", ex.MemoryPeakDeltaPct, analyze.FormatBytes(dr.Baseline.Memory.PeakAllocatedBytes), analyze.FormatBytes(dr.Candidate.Memory.PeakAllocatedBytes)),
			Summary:        fmt.Sprintf("Peak allocated VRAM grew by %s (peak op in candidate: %s).", analyze.FormatBytes(ex.MemoryPeakDeltaBytes), dr.Candidate.Memory.PeakOp),
			Recommendation: "Review newly retained tensors/activations or larger intermediate buffers around the candidate peak operator.",
		})
	}

	return findings
}

func pctDeltaSafe(base, cand float64) (float64, bool) {
	if math.IsNaN(base) || math.IsInf(base, 0) || math.IsNaN(cand) || math.IsInf(cand, 0) {
		return 0, true
	}
	if base == 0 {
		if cand == 0 {
			return 0, false
		}
		return 0, true
	}
	return sanitizeFloat(((cand - base) / math.Abs(base)) * 100.0), false
}

func sanitizeFloat(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return v
}
