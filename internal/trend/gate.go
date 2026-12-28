package trend

import (
	"fmt"
	"math"

	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
)

// GatePolicy defines optional CI failure thresholds for longitudinal trend regression gates.
type GatePolicy struct {
	MaxCumulativeRegressionPct *float64 `json:"max_cumulative_regression_pct,omitempty"`
	MaxSlopePctPerRun          *float64 `json:"max_slope_pct_per_run,omitempty"`
	MaxBubbleDriftPct          *float64 `json:"max_bubble_drift_pct,omitempty"`
	MaxVRAMDriftPct            *float64 `json:"max_vram_drift_pct,omitempty"`
}

// Float64Ptr is a convenience helper for constructing GatePolicy thresholds.
func Float64Ptr(v float64) *float64 { return &v }

// HasRules reports whether at least one trend CI gate threshold is configured.
func (p GatePolicy) HasRules() bool {
	return p.MaxCumulativeRegressionPct != nil ||
		p.MaxSlopePctPerRun != nil ||
		p.MaxBubbleDriftPct != nil ||
		p.MaxVRAMDriftPct != nil
}

// Validate rejects NaN, Inf, and negative threshold values.
func (p GatePolicy) Validate() error {
	checkNonNeg := func(name string, v *float64) error {
		if v == nil {
			return nil
		}
		if math.IsNaN(*v) || math.IsInf(*v, 0) {
			return fmt.Errorf("trend gate %s must be finite (got %v)", name, *v)
		}
		if *v < 0 {
			return fmt.Errorf("trend gate %s must be >= 0 (got %v)", name, *v)
		}
		return nil
	}
	if err := checkNonNeg("max_cumulative_regression_pct", p.MaxCumulativeRegressionPct); err != nil {
		return err
	}
	if err := checkNonNeg("max_slope_pct_per_run", p.MaxSlopePctPerRun); err != nil {
		return err
	}
	if err := checkNonNeg("max_bubble_drift_pct", p.MaxBubbleDriftPct); err != nil {
		return err
	}
	if err := checkNonNeg("max_vram_drift_pct", p.MaxVRAMDriftPct); err != nil {
		return err
	}
	return nil
}

// EvaluateGate checks a TrendReport against GatePolicy and attaches the result to tr.Gate.
func EvaluateGate(tr *TrendReport, p GatePolicy) *diff.GateSummary {
	if !p.HasRules() {
		return nil
	}
	gs := &diff.GateSummary{
		Evaluated: true,
		Passed:    true,
	}
	addRule := func(name string, passed bool, actual, threshold string, actualVal, limitVal float64, msg string) {
		gs.Rules = append(gs.Rules, diff.GateRuleResult{
			Rule:        name,
			Passed:      passed,
			Actual:      actual,
			Threshold:   threshold,
			ActualValue: sanitizeFloat(actualVal),
			LimitValue:  sanitizeFloat(limitVal),
			Message:     msg,
		})
		if passed {
			gs.PassedCount++
		} else {
			gs.FailedCount++
			gs.Passed = false
		}
	}

	prim := tr.Metrics["primary_latency"]
	idle := tr.Metrics["idle_pct"]
	vram, hasVRAM := tr.Metrics["peak_vram_mib"]

	if p.MaxCumulativeRegressionPct != nil {
		lim := *p.MaxCumulativeRegressionPct
		if prim.CumulativePctNA && prim.CumulativeDelta > 0 {
			addRule("max_cumulative_regression_pct", false, "UNBOUNDED (base=0)", fmt.Sprintf("<= +%.2f%%", lim),
				prim.CumulativeDelta, lim,
				fmt.Sprintf("%s grew from 0 to %.2f %s", prim.Name, prim.Latest, prim.Unit))
		} else {
			pass := prim.CumulativePct <= lim
			addRule("max_cumulative_regression_pct", pass,
				fmt.Sprintf("%+.2f%%", prim.CumulativePct), fmt.Sprintf("<= +%.2f%%", lim),
				prim.CumulativePct, lim,
				fmt.Sprintf("%s changed %+.2f%% (%.2f -> %.2f %s across %d runs)", prim.Name, prim.CumulativePct, prim.First, prim.Latest, prim.Unit, tr.RunCount))
		}
	}

	if p.MaxSlopePctPerRun != nil {
		lim := *p.MaxSlopePctPerRun
		if tr.RunCount < 3 {
			addRule("max_slope_pct_per_run", true,
				fmt.Sprintf("%+.2f%%/run (N=%d)", prim.SlopePctPerRun, tr.RunCount), fmt.Sprintf("<= +%.2f%%/run", lim),
				prim.SlopePctPerRun, lim,
				"Skipped: OLS slope gate requires >= 3 runs")
		} else if prim.R2 < 0.50 {
			addRule("max_slope_pct_per_run", true,
				fmt.Sprintf("%+.2f%%/run (R^2=%.2f)", prim.SlopePctPerRun, prim.R2), fmt.Sprintf("<= +%.2f%%/run", lim),
				prim.SlopePctPerRun, lim,
				fmt.Sprintf("Non-linear/noisy series (R^2=%.2f < 0.50); slope gate skipped to avoid false positives", prim.R2))
		} else if prim.CumulativePctNA && prim.SlopePerRun > 0 {
			addRule("max_slope_pct_per_run", false,
				fmt.Sprintf("UNBOUNDED (base=0, R^2=%.2f)", prim.R2), fmt.Sprintf("<= +%.2f%%/run", lim),
				prim.SlopePctPerRun, lim,
				fmt.Sprintf("%s grew linearly from 0 at %+.2f %s/run with R^2=%.2f", prim.Name, prim.SlopePerRun, prim.Unit, prim.R2))
		} else {
			pass := prim.SlopePctPerRun <= lim
			addRule("max_slope_pct_per_run", pass,
				fmt.Sprintf("%+.2f%%/run (R^2=%.2f)", prim.SlopePctPerRun, prim.R2), fmt.Sprintf("<= +%.2f%%/run", lim),
				prim.SlopePctPerRun, lim,
				fmt.Sprintf("%s OLS regression slope is %+.2f%%/run with R^2=%.2f", prim.Name, prim.SlopePctPerRun, prim.R2))
		}
	}

	if p.MaxBubbleDriftPct != nil {
		lim := *p.MaxBubbleDriftPct
		pass := idle.CumulativeDelta <= lim
		addRule("max_bubble_drift_pct", pass,
			fmt.Sprintf("%+.2f pp", idle.CumulativeDelta), fmt.Sprintf("<= +%.2f pp", lim),
			idle.CumulativeDelta, lim,
			fmt.Sprintf("GPU idle/bubble drifted %+.2f pp (%.1f%% -> %.1f%%)", idle.CumulativeDelta, idle.First, idle.Latest))
	}

	if p.MaxVRAMDriftPct != nil {
		lim := *p.MaxVRAMDriftPct
		if !hasVRAM {
			addRule("max_vram_drift_pct", true, "N/A", fmt.Sprintf("<= +%.2f%%", lim),
				0, lim, "No memory events recorded across series")
		} else if vram.CumulativePctNA && vram.CumulativeDelta > 0 {
			addRule("max_vram_drift_pct", false, "UNBOUNDED (base=0)", fmt.Sprintf("<= +%.2f%%", lim),
				vram.CumulativeDelta, lim,
				fmt.Sprintf("Peak VRAM grew from 0 to %.1f MiB", vram.Latest))
		} else {
			pass := vram.CumulativePct <= lim
			addRule("max_vram_drift_pct", pass,
				fmt.Sprintf("%+.2f%%", vram.CumulativePct), fmt.Sprintf("<= +%.2f%%", lim),
				vram.CumulativePct, lim,
				fmt.Sprintf("Peak allocated VRAM drifted %+.2f%% (%.1f -> %.1f MiB)", vram.CumulativePct, vram.First, vram.Latest))
		}
	}

	tr.Gate = gs
	return gs
}
