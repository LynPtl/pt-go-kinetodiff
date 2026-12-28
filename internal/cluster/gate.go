package cluster

import (
	"fmt"
	"math"

	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
)

// GatePolicy defines optional CI regression thresholds for multi-rank cluster balance.
type GatePolicy struct {
	MaxComputeSkewPct   *float64 `json:"max_compute_skew_pct,omitempty"`
	MaxCommSkewPct      *float64 `json:"max_comm_skew_pct,omitempty"`
	MaxMemImbalancePct  *float64 `json:"max_mem_imbalance_pct,omitempty"`
	MinClusterActivePct *float64 `json:"min_cluster_active_pct,omitempty"`
}

// HasRules reports whether at least one cluster gate threshold is configured.
func (p GatePolicy) HasRules() bool {
	return p.MaxComputeSkewPct != nil ||
		p.MaxCommSkewPct != nil ||
		p.MaxMemImbalancePct != nil ||
		p.MinClusterActivePct != nil
}

// Validate checks that all configured cluster gate thresholds are finite and within valid ranges.
func (p GatePolicy) Validate() error {
	check := func(name string, v *float64, minV, maxV float64) error {
		if v == nil {
			return nil
		}
		if math.IsNaN(*v) || math.IsInf(*v, 0) {
			return fmt.Errorf("invalid cluster gate: %s must be finite (got %v)", name, *v)
		}
		if *v < minV || *v > maxV {
			return fmt.Errorf("invalid cluster gate: %s must be within [%v, %v] (got %v)", name, minV, maxV, *v)
		}
		return nil
	}
	if err := check("max_compute_skew_pct", p.MaxComputeSkewPct, 0, math.MaxFloat64); err != nil {
		return err
	}
	if err := check("max_comm_skew_pct", p.MaxCommSkewPct, 0, math.MaxFloat64); err != nil {
		return err
	}
	if err := check("max_mem_imbalance_pct", p.MaxMemImbalancePct, 0, math.MaxFloat64); err != nil {
		return err
	}
	if err := check("min_cluster_active_pct", p.MinClusterActivePct, 0, 100); err != nil {
		return err
	}
	return nil
}

// Evaluate checks a ClusterReport against GatePolicy, attaches the result to cr.Gate, and returns it.
func EvaluateGate(cr *ClusterReport, p GatePolicy) *diff.GateSummary {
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

	im := cr.Imbalance

	if p.MaxComputeSkewPct != nil {
		limit := *p.MaxComputeSkewPct
		actual := im.ComputeSkewPct
		passed := actual <= limit
		culprit := ""
		if !passed && im.ComputeMaxRank >= 0 {
			culprit = fmt.Sprintf("rank_%d", im.ComputeMaxRank)
		}
		addRule(diff.GateRuleResult{
			Rule:        "max_compute_skew_pct",
			Passed:      passed,
			Actual:      fmt.Sprintf("%.2f%%", actual),
			Threshold:   fmt.Sprintf("<= %.2f%%", limit),
			ActualValue: actual,
			LimitValue:  limit,
			Culprit:     culprit,
			Message:     fmt.Sprintf("Cross-rank compute skew is %.2f%% (Rank %d slowest vs Rank %d fastest, limit <= %.2f%%)", actual, im.ComputeMaxRank, im.ComputeMinRank, limit),
		})
	}

	if p.MaxCommSkewPct != nil {
		limit := *p.MaxCommSkewPct
		if im.HasComm {
			actual := im.CommSkewPct
			passed := actual <= limit
			culprit := ""
			if !passed && im.CommMaxRank >= 0 {
				culprit = fmt.Sprintf("rank_%d", im.CommMaxRank)
			}
			addRule(diff.GateRuleResult{
				Rule:        "max_comm_skew_pct",
				Passed:      passed,
				Actual:      fmt.Sprintf("%.2f%%", actual),
				Threshold:   fmt.Sprintf("<= %.2f%%", limit),
				ActualValue: actual,
				LimitValue:  limit,
				Culprit:     culprit,
				Message:     fmt.Sprintf("Cross-rank comm skew is %.2f%% (limit <= %.2f%%)", actual, limit),
			})
		} else {
			addRule(diff.GateRuleResult{
				Rule:       "max_comm_skew_pct",
				Passed:     true,
				Actual:     "N/A",
				Threshold:  fmt.Sprintf("<= %.2f%%", limit),
				LimitValue: limit,
				Message:    "Skipped: cluster traces contain no collective communication kernels",
			})
		}
	}

	if p.MaxMemImbalancePct != nil {
		limit := *p.MaxMemImbalancePct
		if im.HasMemory {
			actual := im.PeakVRAMImbalancePct
			passed := actual <= limit
			culprit := ""
			if !passed && im.PeakVRAMMaxRank >= 0 {
				culprit = fmt.Sprintf("rank_%d", im.PeakVRAMMaxRank)
			}
			addRule(diff.GateRuleResult{
				Rule:        "max_mem_imbalance_pct",
				Passed:      passed,
				Actual:      fmt.Sprintf("%.2f%%", actual),
				Threshold:   fmt.Sprintf("<= %.2f%%", limit),
				ActualValue: actual,
				LimitValue:  limit,
				Culprit:     culprit,
				Message:     fmt.Sprintf("Peak VRAM imbalance is %.2f%% (Rank %d max vs Rank %d min, limit <= %.2f%%)", actual, im.PeakVRAMMaxRank, im.PeakVRAMMinRank, limit),
			})
		} else {
			addRule(diff.GateRuleResult{
				Rule:       "max_mem_imbalance_pct",
				Passed:     true,
				Actual:     "N/A",
				Threshold:  fmt.Sprintf("<= %.2f%%", limit),
				LimitValue: limit,
				Message:    "Skipped: cluster traces contain no GPU memory events",
			})
		}
	}

	if p.MinClusterActivePct != nil {
		limit := *p.MinClusterActivePct
		actual := im.ClusterActiveGPUPct
		passed := actual >= limit
		addRule(diff.GateRuleResult{
			Rule:        "min_cluster_active_pct",
			Passed:      passed,
			Actual:      fmt.Sprintf("%.2f%%", actual),
			Threshold:   fmt.Sprintf(">= %.2f%%", limit),
			ActualValue: actual,
			LimitValue:  limit,
			Message:     fmt.Sprintf("Mean cluster GPU active is %.2f%% (minimum >= %.2f%%)", actual, limit),
		})
	}

	cr.Gate = res
	return res
}

// Float64Ptr is a convenience helper for constructing GatePolicy thresholds.
func Float64Ptr(v float64) *float64 { return &v }
