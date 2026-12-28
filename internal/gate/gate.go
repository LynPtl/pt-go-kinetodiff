package gate

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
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
	KernelMinBaseMs        *float64 `json:"kernel_min_base_ms,omitempty"`
	MaxAddedKernelMs       *float64 `json:"max_added_kernel_ms,omitempty"`
	MinOverlapPct          *float64 `json:"min_overlap_pct,omitempty"`
}

// HasRules reports whether at least one gate threshold is configured.
func (p Policy) HasRules() bool {
	return p.MaxWallRegressionPct != nil ||
		p.MaxBubbleIncreasePct != nil ||
		p.MaxSyncIncreaseMs != nil ||
		p.MaxMemoryIncreasePct != nil ||
		p.MaxKernelRegressionPct != nil ||
		p.MaxAddedKernelMs != nil ||
		p.MinOverlapPct != nil
}

// Validate checks that all configured policy thresholds are finite and within valid ranges.
func (p Policy) Validate() error {
	checkFinite := func(name string, v *float64) error {
		if v == nil {
			return nil
		}
		if math.IsNaN(*v) || math.IsInf(*v, 0) {
			return fmt.Errorf("invalid gate policy: %s must be a finite number (got %v)", name, *v)
		}
		return nil
	}
	fields := []struct {
		name string
		val  *float64
	}{
		{"max_wall_regression_pct", p.MaxWallRegressionPct},
		{"max_bubble_increase_pct", p.MaxBubbleIncreasePct},
		{"max_sync_increase_ms", p.MaxSyncIncreaseMs},
		{"max_memory_increase_pct", p.MaxMemoryIncreasePct},
		{"max_kernel_regression_pct", p.MaxKernelRegressionPct},
		{"kernel_min_impact_ms", p.KernelMinImpactMs},
		{"kernel_min_base_ms", p.KernelMinBaseMs},
		{"max_added_kernel_ms", p.MaxAddedKernelMs},
		{"min_overlap_pct", p.MinOverlapPct},
	}
	for _, f := range fields {
		if err := checkFinite(f.name, f.val); err != nil {
			return err
		}
	}
	if p.KernelMinImpactMs != nil && *p.KernelMinImpactMs < 0 {
		return fmt.Errorf("invalid gate policy: kernel_min_impact_ms must be >= 0 (got %v)", *p.KernelMinImpactMs)
	}
	if p.KernelMinBaseMs != nil && *p.KernelMinBaseMs < 0 {
		return fmt.Errorf("invalid gate policy: kernel_min_base_ms must be >= 0 (got %v)", *p.KernelMinBaseMs)
	}
	if p.MaxAddedKernelMs != nil && *p.MaxAddedKernelMs < 0 {
		return fmt.Errorf("invalid gate policy: max_added_kernel_ms must be >= 0 (got %v)", *p.MaxAddedKernelMs)
	}
	if p.MinOverlapPct != nil && (*p.MinOverlapPct < 0 || *p.MinOverlapPct > 100) {
		return fmt.Errorf("invalid gate policy: min_overlap_pct must be within [0, 100] (got %v)", *p.MinOverlapPct)
	}
	return nil
}

// LoadPolicy loads and strictly validates a JSON CI policy file from path.
// Unknown fields, trailing JSON tokens, invalid ranges, and empty policies are rejected
// so a typo can never silently disable a CI regression gate.
func LoadPolicy(path string) (Policy, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Policy{}, fmt.Errorf("read gate policy %q: %w", path, err)
	}
	var p Policy
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&p); err != nil {
		return Policy{}, fmt.Errorf("parse gate policy %q: %w", path, err)
	}
	// Reject trailing tokens after the policy object.
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return Policy{}, fmt.Errorf("parse gate policy %q: unexpected trailing data after JSON object", path)
	}
	if err := p.Validate(); err != nil {
		return Policy{}, fmt.Errorf("gate policy %q: %w", path, err)
	}
	if !p.HasRules() {
		return Policy{}, fmt.Errorf("gate policy %q defines no active threshold rules", path)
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

	// 3. Max Sync Stall Increase (ms) — select the true max DeltaSyncUs culprit.
	if p.MaxSyncIncreaseMs != nil {
		limit := *p.MaxSyncIncreaseMs
		actual := ex.SyncStallDeltaUs / 1000.0
		passed := actual <= limit
		culprit := ""
		maxSyncDelta := 0.0
		if !passed {
			for _, op := range dr.CPUOps {
				if op.DeltaSyncUs > maxSyncDelta {
					maxSyncDelta = op.DeltaSyncUs
					culprit = op.Name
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

	// 5. Max Individual Kernel Regression % (evaluated directly from numeric deltas with
	// configurable minImpactUs & minBaseUs floors, plus gating StatusAdded slow kernels).
	if p.MaxKernelRegressionPct != nil {
		limit := *p.MaxKernelRegressionPct
		minImpactUs := 500.0 // 0.5 ms default absolute delta floor
		if p.KernelMinImpactMs != nil && *p.KernelMinImpactMs >= 0 {
			minImpactUs = *p.KernelMinImpactMs * 1000.0
		}
		minBaseUs := 100.0 // 0.1 ms default baseline floor to avoid tiny-baseline % explosions
		if p.KernelMinBaseMs != nil && *p.KernelMinBaseMs >= 0 {
			minBaseUs = *p.KernelMinBaseMs * 1000.0
		}

		worstPct := 0.0
		worstName := ""
		worstDeltaMs := 0.0

		worstAddedUs := 0.0
		worstAddedName := ""

		for _, k := range dr.Kernels {
			if k.DeltaTotalUs < minImpactUs {
				continue
			}
			if k.BaseTotalUs <= 0 || k.Status == diff.StatusAdded {
				if k.CandTotalUs > worstAddedUs {
					worstAddedUs = k.CandTotalUs
					worstAddedName = k.Name
				}
				continue
			}
			if k.BaseTotalUs < minBaseUs {
				// P0-4: Close the (0, minBaseUs) blind spot! A tiny-baseline kernel that explodes
				// by >= minImpactUs (e.g. 0.05ms -> 50ms) must NOT silently bypass CI gates:
				// evaluate it against the conservative minBaseUs floor (and/or added-kernel budget).
				if p.MaxAddedKernelMs != nil {
					if k.DeltaTotalUs > worstAddedUs {
						worstAddedUs = k.DeltaTotalUs
						worstAddedName = k.Name
					}
					continue
				}
				if minBaseUs > 0 {
					// Conservative lower-bound regression % using minBaseUs as denominator.
					regPct := (k.DeltaTotalUs / minBaseUs) * 100.0
					if regPct > worstPct {
						worstPct = regPct
						worstName = k.Name
						worstDeltaMs = k.DeltaTotalUs / 1000.0
					}
				}
				continue
			}
			regPct := (k.DeltaTotalUs / k.BaseTotalUs) * 100.0
			if regPct > worstPct {
				worstPct = regPct
				worstName = k.Name
				worstDeltaMs = k.DeltaTotalUs / 1000.0
			}
		}

		// If no separate MaxAddedKernelMs budget is configured, a newly added kernel exceeding
		// minImpactUs cannot bypass max_kernel_regression_pct.
		if p.MaxAddedKernelMs == nil && worstAddedUs >= minImpactUs && worstAddedName != "" && worstPct <= limit {
			addRule(diff.GateRuleResult{
				Rule:        "max_kernel_regression_pct",
				Passed:      false,
				Actual:      fmt.Sprintf("NEW (+%.2f ms)", worstAddedUs/1000.0),
				Threshold:   fmt.Sprintf("<= %+.2f%% (no new kernel >= %.2f ms)", limit, minImpactUs/1000.0),
				ActualValue: worstAddedUs / 1000.0,
				LimitValue:  limit,
				Culprit:     worstAddedName,
				Message:     fmt.Sprintf("Newly added kernel %q adds +%.2f ms (exceeds impact floor %.2f ms)", worstAddedName, worstAddedUs/1000.0, minImpactUs/1000.0),
			})
		} else {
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
	}

	// 6. Max Newly Added (or Sub-Floor Exploding) Kernel Budget (ms)
	if p.MaxAddedKernelMs != nil {
		limitMs := *p.MaxAddedKernelMs
		minBaseUs := 100.0
		if p.KernelMinBaseMs != nil && *p.KernelMinBaseMs >= 0 {
			minBaseUs = *p.KernelMinBaseMs * 1000.0
		}
		worstAddedMs := 0.0
		worstAddedName := ""
		for _, k := range dr.Kernels {
			if k.Status == diff.StatusAdded || k.BaseTotalUs <= 0 {
				candMs := k.CandTotalUs / 1000.0
				if candMs > worstAddedMs {
					worstAddedMs = candMs
					worstAddedName = k.Name
				}
			} else if k.BaseTotalUs < minBaseUs && k.DeltaTotalUs > 0 {
				deltaMs := k.DeltaTotalUs / 1000.0
				if deltaMs > worstAddedMs {
					worstAddedMs = deltaMs
					worstAddedName = k.Name
				}
			}
		}
		passed := worstAddedMs <= limitMs
		msg := fmt.Sprintf("Largest newly added kernel +%.2f ms (limit <= %.2f ms)", worstAddedMs, limitMs)
		if worstAddedName != "" {
			msg = fmt.Sprintf("Largest newly added kernel %q is +%.2f ms (limit <= %.2f ms)", worstAddedName, worstAddedMs, limitMs)
		}
		addRule(diff.GateRuleResult{
			Rule:        "max_added_kernel_ms",
			Passed:      passed,
			Actual:      fmt.Sprintf("+%.2f ms", worstAddedMs),
			Threshold:   fmt.Sprintf("<= %.2f ms", limitMs),
			ActualValue: worstAddedMs,
			LimitValue:  limitMs,
			Culprit:     worstAddedName,
			Message:     msg,
		})
	}

	// 7. Min Communication-Computation Overlap %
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
