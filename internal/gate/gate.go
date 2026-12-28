package gate

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
)

// Policy defines configurable CI performance regression thresholds.
// Nil pointer fields disable that specific rule.
type Policy struct {
	MaxWallRegressionPct   *float64 `json:"max_wall_regression_pct,omitempty"`
	MaxBubbleIncreasePct   *float64 `json:"max_bubble_increase_pct,omitempty"`
	MaxSyncIncreaseMs      *float64 `json:"max_sync_increase_ms,omitempty"`
	MaxMemoryIncreasePct   *float64 `json:"max_memory_increase_pct,omitempty"`
	MaxKernelRegressionPct *float64 `json:"max_kernel_regression_pct,omitempty"`
	KernelMinImpactMs      *float64 `json:"kernel_min_impact_ms,omitempty"`
	MinOverlapPct          *float64 `json:"min_overlap_pct,omitempty"`
}

// HasRules reports whether at least one gate threshold is configured.
func (p Policy) HasRules() bool {
	return p.MaxWallRegressionPct != nil ||
		p.MaxBubbleIncreasePct != nil ||
		p.MaxSyncIncreaseMs != nil ||
		p.MaxMemoryIncreasePct != nil ||
		p.MaxKernelRegressionPct != nil ||
		p.MinOverlapPct != nil
}

// LoadPolicy loads a JSON CI policy file from path.
func LoadPolicy(path string) (Policy, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Policy{}, fmt.Errorf("read gate policy %q: %w", path, err)
	}
	var p Policy
	if err := json.Unmarshal(data, &p); err != nil {
		return Policy{}, fmt.Errorf("parse gate policy %q: %w", path, err)
	}
	return p, nil
}

// Evaluate checks a DiffReport against Policy, attaches the summary to dr.Gate,
// and returns the GateSummary.
func Evaluate(dr *diff.DiffReport, p Policy) *diff.GateSummary {
	if !p.HasRules() {
		return nil
	}

	res := &diff.GateSummary{
		Evaluated: true,
		Passed:    true,
	}

	addRule := func(r diff.GateRuleResult) {
		res.Rules = append(res.Rules, r)
		if r.Passed {
			res.PassedCount++
		} else {
			res.FailedCount++
			res.Passed = false
		}
	}

	ex := dr.Executive

	// 1. Max Wall / GPU Window Regression %
	if p.MaxWallRegressionPct != nil {
		limit := *p.MaxWallRegressionPct
		actual := ex.GPUWindowDeltaPct
		metricLabel := "GPU window"
		if ex.BaseGPUWindowUs <= 0 || ex.CandGPUWindowUs <= 0 {
			actual = ex.WallDeltaPct
			metricLabel = "Wall time"
		}
		passed := actual <= limit
		addRule(diff.GateRuleResult{
			Rule:        "max_wall_regression_pct",
			Passed:      passed,
			Actual:      fmt.Sprintf("%+.2f%%", actual),
			Threshold:   fmt.Sprintf("<= %+.2f%%", limit),
			ActualValue: actual,
			LimitValue:  limit,
			Message:     fmt.Sprintf("%s changed by %+.2f%% (limit <= %+.2f%%)", metricLabel, actual, limit),
		})
	}

	// 2. Max GPU Bubble / Idle Increase (percentage points)
	if p.MaxBubbleIncreasePct != nil {
		limit := *p.MaxBubbleIncreasePct
		actual := ex.IdlePctDeltaPP
		passed := actual <= limit
		addRule(diff.GateRuleResult{
			Rule:        "max_bubble_increase_pct",
			Passed:      passed,
			Actual:      fmt.Sprintf("%+.2f pp", actual),
			Threshold:   fmt.Sprintf("<= %+.2f pp", limit),
			ActualValue: actual,
			LimitValue:  limit,
			Message:     fmt.Sprintf("GPU idle/bubble changed by %+.2f pp (limit <= %+.2f pp)", actual, limit),
		})
	}

	// 3. Max Sync Stall Increase (ms)
	if p.MaxSyncIncreaseMs != nil {
		limit := *p.MaxSyncIncreaseMs
		actual := ex.SyncStallDeltaUs / 1000.0
		passed := actual <= limit
		culprit := ""
		if !passed {
			for _, op := range dr.CPUOps {
				if op.DeltaSyncUs > 0 {
					culprit = op.Name
					break
				}
			}
		}
		addRule(diff.GateRuleResult{
			Rule:        "max_sync_increase_ms",
			Passed:      passed,
			Actual:      fmt.Sprintf("%+.2f ms", actual),
			Threshold:   fmt.Sprintf("<= %+.2f ms", limit),
			ActualValue: actual,
			LimitValue:  limit,
			Culprit:     culprit,
			Message:     fmt.Sprintf("Sync stall changed by %+.2f ms (limit <= %+.2f ms)", actual, limit),
		})
	}

	// 4. Max Peak Memory Increase %
	if p.MaxMemoryIncreasePct != nil {
		limit := *p.MaxMemoryIncreasePct
		if dr.Baseline != nil && dr.Candidate != nil &&
			dr.Baseline.Memory.HasMemoryEvents && dr.Candidate.Memory.HasMemoryEvents &&
			dr.Baseline.Memory.PeakAllocatedBytes > 0 {
			actual := ex.MemoryPeakDeltaPct
			passed := actual <= limit
			culprit := ""
			if !passed {
				culprit = dr.Candidate.Memory.PeakOp
			}
			addRule(diff.GateRuleResult{
				Rule:        "max_memory_increase_pct",
				Passed:      passed,
				Actual:      fmt.Sprintf("%+.2f%%", actual),
				Threshold:   fmt.Sprintf("<= %+.2f%%", limit),
				ActualValue: actual,
				LimitValue:  limit,
				Culprit:     culprit,
				Message:     fmt.Sprintf("Peak allocated VRAM changed by %+.2f%% (limit <= %+.2f%%)", actual, limit),
			})
		} else {
			addRule(diff.GateRuleResult{
				Rule:       "max_memory_increase_pct",
				Passed:     true,
				Actual:     "N/A",
				Threshold:  fmt.Sprintf("<= %+.2f%%", limit),
				LimitValue: limit,
				Message:    "Skipped: trace pair lacks GPU memory events",
			})
		}
	}

	// 5. Max Individual Kernel Regression % (for kernels exceeding KernelMinImpactMs)
	if p.MaxKernelRegressionPct != nil {
		limit := *p.MaxKernelRegressionPct
		minImpactUs := 500.0 // 0.5 ms default noise floor
		if p.KernelMinImpactMs != nil && *p.KernelMinImpactMs >= 0 {
			minImpactUs = *p.KernelMinImpactMs * 1000.0
		}
		worstPct := 0.0
		worstName := ""
		worstDeltaMs := 0.0
		for _, k := range dr.Kernels {
			if k.Status == diff.StatusRegressed && k.DeltaTotalUs >= minImpactUs && k.BaseTotalUs > 0 {
				if k.DeltaTotalPct > worstPct {
					worstPct = k.DeltaTotalPct
					worstName = k.Name
					worstDeltaMs = k.DeltaTotalUs / 1000.0
				}
			}
		}
		passed := worstPct <= limit
		msg := fmt.Sprintf("Worst kernel regression %+.2f%% (limit <= %+.2f%%)", worstPct, limit)
		if worstName != "" {
			msg = fmt.Sprintf("Worst kernel %q regressed %+.2f%% (%+.2f ms, limit <= %+.2f%%)", worstName, worstPct, worstDeltaMs, limit)
		}
		addRule(diff.GateRuleResult{
			Rule:        "max_kernel_regression_pct",
			Passed:      passed,
			Actual:      fmt.Sprintf("%+.2f%%", worstPct),
			Threshold:   fmt.Sprintf("<= %+.2f%%", limit),
			ActualValue: worstPct,
			LimitValue:  limit,
			Culprit:     worstName,
			Message:     msg,
		})
	}

	// 6. Min Communication-Computation Overlap %
	if p.MinOverlapPct != nil {
		limit := *p.MinOverlapPct
		if dr.Candidate != nil && dr.Candidate.Temporal.HasComm {
			actual := dr.Candidate.Temporal.CommComputeOverlapPct
			passed := actual >= limit
			addRule(diff.GateRuleResult{
				Rule:        "min_overlap_pct",
				Passed:      passed,
				Actual:      fmt.Sprintf("%.1f%%", actual),
				Threshold:   fmt.Sprintf(">= %.1f%%", limit),
				ActualValue: actual,
				LimitValue:  limit,
				Message:     fmt.Sprintf("Comm-compute overlap is %.1f%% (minimum >= %.1f%%)", actual, limit),
			})
		} else {
			addRule(diff.GateRuleResult{
				Rule:       "min_overlap_pct",
				Passed:     true,
				Actual:     "N/A",
				Threshold:  fmt.Sprintf(">= %.1f%%", limit),
				LimitValue: limit,
				Message:    "Skipped: candidate trace has no collective communication kernels",
			})
		}
	}

	dr.Gate = res
	return res
}

// Float64Ptr is a convenience helper for constructing Policy thresholds.
func Float64Ptr(v float64) *float64 { return &v }
