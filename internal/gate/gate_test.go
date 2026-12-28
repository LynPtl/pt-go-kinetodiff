package gate

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
)

func TestEvaluatePolicyPassAndFail(t *testing.T) {
	dr := &diff.DiffReport{
		Baseline: &analyze.Report{
			Memory: analyze.MemorySummary{HasMemoryEvents: true, PeakAllocatedBytes: 1000},
		},
		Candidate: &analyze.Report{
			Temporal: analyze.TemporalBreakdown{HasComm: true, CommComputeOverlapPct: 35.0},
			Memory:   analyze.MemorySummary{HasMemoryEvents: true, PeakAllocatedBytes: 1200, PeakOp: "aten::linear"},
		},
		Executive: diff.ExecutiveDiff{
			BaseGPUWindowUs:    10000,
			CandGPUWindowUs:    11200,
			GPUWindowDeltaPct:  12.0,
			IdlePctDeltaPP:     6.5,
			SyncStallDeltaUs:   4500, // 4.5 ms
			MemoryPeakDeltaPct: 20.0,
		},
		Kernels: []diff.KernelDiff{
			{Name: "gemm_slow", Status: diff.StatusRegressed, BaseTotalUs: 2000, CandTotalUs: 2800, DeltaTotalUs: 800, DeltaTotalPct: 40.0},
		},
		CPUOps: []diff.CPUOpDiff{
			{Name: "aten::item", DeltaSyncUs: 4500},
		},
	}

	strict := Policy{
		MaxWallRegressionPct:   Float64Ptr(5.0),
		MaxBubbleIncreasePct:   Float64Ptr(3.0),
		MaxSyncIncreaseMs:      Float64Ptr(2.0),
		MaxMemoryIncreasePct:   Float64Ptr(10.0),
		MaxKernelRegressionPct: Float64Ptr(15.0),
		MinOverlapPct:          Float64Ptr(50.0),
	}

	res := Evaluate(dr, strict)
	if res == nil || res.Passed || res.FailedCount != 6 || res.PassedCount != 0 {
		t.Fatalf("expected all 6 strict rules to fail, got %+v", res)
	}

	relaxed := Policy{
		MaxWallRegressionPct:   Float64Ptr(15.0),
		MaxBubbleIncreasePct:   Float64Ptr(10.0),
		MaxSyncIncreaseMs:      Float64Ptr(5.0),
		MaxMemoryIncreasePct:   Float64Ptr(25.0),
		MaxKernelRegressionPct: Float64Ptr(50.0),
		MinOverlapPct:          Float64Ptr(30.0),
	}
	res2 := Evaluate(dr, relaxed)
	if res2 == nil || !res2.Passed || res2.PassedCount != 6 || res2.FailedCount != 0 {
		t.Fatalf("expected all 6 relaxed rules to pass, got %+v", res2)
	}
}

func TestLoadPolicyJSON(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "policy.json")
	content := `{"max_wall_regression_pct": 5.0, "max_sync_increase_ms": 1.5, "min_overlap_pct": 60.0}`
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := LoadPolicy(path)
	if err != nil {
		t.Fatalf("LoadPolicy: %v", err)
	}
	if !p.HasRules() || *p.MaxWallRegressionPct != 5.0 || *p.MaxSyncIncreaseMs != 1.5 || *p.MinOverlapPct != 60.0 {
		t.Fatalf("unexpected loaded policy: %+v", p)
	}
}

func TestStrictPolicyValidationRejectsTyposEmptyAndInvalidRanges(t *testing.T) {
	dir := t.TempDir()
	cases := []struct {
		name    string
		content string
	}{
		{"typo_unknown_field_repro6", `{"max_wall_regression_pcnt": 0.1}`},
		{"empty_policy", `{}`},
		{"trailing_garbage", `{"max_wall_regression_pct": 5.0} {"extra": 1}`},
		{"negative_min_impact", `{"max_kernel_regression_pct": 5.0, "kernel_min_impact_ms": -1}`},
		{"negative_min_base", `{"max_kernel_regression_pct": 5.0, "kernel_min_base_ms": -0.5}`},
		{"overlap_over_100", `{"min_overlap_pct": 120.0}`},
		{"overlap_negative", `{"min_overlap_pct": -5.0}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(dir, tc.name+".json")
			if err := os.WriteFile(p, []byte(tc.content), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := LoadPolicy(p); err == nil {
				t.Fatalf("expected LoadPolicy to reject %s (%s)", tc.name, tc.content)
			}
		})
	}

	// Validate NaN / Inf rejection directly on Policy.Validate.
	zero := 0.0
	if err := (Policy{MaxWallRegressionPct: Float64Ptr(zero / zero)}).Validate(); err == nil {
		t.Fatalf("expected Validate to reject NaN")
	}
	if err := (Policy{MaxWallRegressionPct: Float64Ptr(1.0 / zero)}).Validate(); err == nil {
		t.Fatalf("expected Validate to reject +Inf")
	}
}

func TestAddedSlowKernelAndTinyBaseFloorAndTrueSyncCulprit(t *testing.T) {
	// P0-2 Repro #11: Brand-new 200ms slow fallback kernel MUST fail max_kernel_regression_pct!
	drAdded := &diff.DiffReport{
		Kernels: []diff.KernelDiff{
			{Name: "slow_fallback_200ms", Status: diff.StatusAdded, BaseTotalUs: 0, CandTotalUs: 200000, DeltaTotalUs: 200000},
		},
	}
	res := Evaluate(drAdded, Policy{MaxKernelRegressionPct: Float64Ptr(5.0)})
	if res == nil || res.Passed {
		t.Fatalf("expected brand-new 200ms kernel to FAIL max_kernel_regression_pct, got %+v", res)
	}
	if res.Rules[0].Culprit != "slow_fallback_200ms" {
		t.Fatalf("expected culprit slow_fallback_200ms, got %q", res.Rules[0].Culprit)
	}

	// P0-2: Tiny baseline (10us -> 520us, +5100%) should NOT trigger false alarm under default 0.1ms base floor,
	// while explicit max_added_kernel_ms enforces added kernel budget independently.
	drTinyBase := &diff.DiffReport{
		Kernels: []diff.KernelDiff{
			{Name: "tiny_init_k", Status: diff.StatusRegressed, BaseTotalUs: 10, CandTotalUs: 520, DeltaTotalUs: 510, DeltaTotalPct: 5100},
			{Name: "small_new_k", Status: diff.StatusAdded, BaseTotalUs: 0, CandTotalUs: 2000, DeltaTotalUs: 2000},
		},
	}
	resTiny := Evaluate(drTinyBase, Policy{
		MaxKernelRegressionPct: Float64Ptr(10.0),
		MaxAddedKernelMs:       Float64Ptr(5.0),
	})
	if resTiny == nil || !resTiny.Passed {
		t.Fatalf("expected tiny baseline filtered by minBaseUs and 2ms added kernel under 5ms budget to PASS, got %+v", resTiny)
	}

	// P0-2: Strict user threshold (1.5%) evaluated directly on numeric deltas even if Status is StatusUnchanged.
	drStrictNum := &diff.DiffReport{
		Kernels: []diff.KernelDiff{
			{Name: "steady_gemm", Status: diff.StatusUnchanged, BaseTotalUs: 40000, CandTotalUs: 40700, DeltaTotalUs: 700, DeltaTotalPct: 1.75},
		},
	}
	resStrict := Evaluate(drStrictNum, Policy{MaxKernelRegressionPct: Float64Ptr(1.5)})
	if resStrict == nil || resStrict.Passed {
		t.Fatalf("expected 1.75%% delta to FAIL strict 1.5%% threshold even when Status==unchanged, got %+v", resStrict)
	}

	// P0-4 Repro: Kernel in (0, minBaseUs) dead-zone (0.05ms -> 50ms, +49.95ms) MUST fail BOTH rules!
	drExplode := &diff.DiffReport{
		Kernels: []diff.KernelDiff{
			{Name: "exploding_kernel", Status: diff.StatusRegressed, BaseTotalUs: 50, CandTotalUs: 50000, DeltaTotalUs: 49950, DeltaTotalPct: 99900},
		},
	}
	resExplode := Evaluate(drExplode, Policy{
		MaxKernelRegressionPct: Float64Ptr(10.0),
		MaxAddedKernelMs:       Float64Ptr(2.0),
	})
	if resExplode == nil || resExplode.Passed {
		t.Fatalf("P0-4: exploding 0.05ms->50ms kernel bypassed gate: %+v", resExplode)
	}
	// Also fail when ONLY max_kernel_regression_pct is configured.
	resExplodePct := Evaluate(drExplode, Policy{
		MaxKernelRegressionPct: Float64Ptr(10.0),
	})
	if resExplodePct == nil || resExplodePct.Passed {
		t.Fatalf("P0-4: exploding 0.05ms->50ms kernel bypassed max_kernel_regression_pct: %+v", resExplodePct)
	}

	// P1-10: Sync stall culprit must pick true max DeltaSyncUs, not first op with DeltaSyncUs > 0.
	drSync := &diff.DiffReport{
		Executive: diff.ExecutiveDiff{SyncStallDeltaUs: 15000},
		CPUOps: []diff.CPUOpDiff{
			{Name: "aten::mm", DeltaGPUUs: 50000, DeltaSyncUs: 1},
			{Name: "aten::item", DeltaGPUUs: 0, DeltaSyncUs: 14999},
		},
	}
	resSync := Evaluate(drSync, Policy{MaxSyncIncreaseMs: Float64Ptr(5.0)})
	if resSync == nil || resSync.Passed || resSync.Rules[0].Culprit != "aten::item" {
		t.Fatalf("expected true max sync culprit aten::item, got %+v", resSync)
	}
}
