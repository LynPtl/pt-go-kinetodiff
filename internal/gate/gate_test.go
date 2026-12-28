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
