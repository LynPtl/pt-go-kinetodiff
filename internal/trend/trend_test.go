package trend

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/synth"
)

func makeRunRep(name string, gpuMs, idlePct, syncMs, vramMiB, gemmMs float64) *analyze.Report {
	gpuUs := gpuMs * 1000.0
	activePct := 100.0 - idlePct
	return &analyze.Report{
		SchemaVersion: analyze.SchemaVersion,
		TraceName:     name,
		WallTimeUs:    gpuUs + 500,
		GPUWindowUs:   gpuUs,
		Temporal: analyze.TemporalBreakdown{
			WindowUs:     gpuUs,
			ActiveGPUUs:  gpuUs * activePct / 100.0,
			ActiveGPUPct: activePct,
			ComputeUs:    gpuUs * activePct / 100.0,
			ComputePct:   activePct,
			IdleUs:       gpuUs * idlePct / 100.0,
			IdlePct:      idlePct,
		},
		Idle: analyze.IdleBreakdown{
			TotalIdleUs:  gpuUs * idlePct / 100.0,
			TotalIdlePct: idlePct,
			SyncStallUs:  syncMs * 1000.0,
			SyncStallPct: (syncMs / math.Max(1, gpuMs)) * 100.0,
		},
		Memory: analyze.MemorySummary{
			HasMemoryEvents:    vramMiB > 0,
			PeakAllocatedBytes: int64(vramMiB * 1024 * 1024),
			PeakReservedBytes:  int64(vramMiB * 1.1 * 1024 * 1024),
		},
		Steps: analyze.StepSummary{
			HasSteps:   true,
			StepCount:  3,
			MeanStepUs: gpuUs / 3.0,
		},
		Kernels: []analyze.KernelStat{
			{Name: "turing_fp16_gemm_128x128", Class: "compute", Calls: 12, TotalUs: gemmMs * 1000.0},
		},
	}
}

func TestMonotonicCreepDetectionAndGate(t *testing.T) {
	// Classic death-by-a-thousand-cuts: +2% per commit over 8 commits (~+14% cumulative)
	// Every single adjacent diff is <2%, yet cumulative drift & OLS slope are unmistakable!
	var runs []RunInput
	for i := 0; i < 8; i++ {
		scale := 1.0 + 0.02*float64(i)
		runs = append(runs, RunInput{
			Label:  "c" + itoa(i+1),
			Report: makeRunRep("c"+itoa(i+1), 100.0*scale, 4.0+0.6*float64(i), 1.0, 500.0+25.0*float64(i), 80.0*scale),
		})
	}

	tr := AnalyzeReports("creep-demo", runs, DefaultOptions())
	prim := tr.Metrics["primary_latency"]
	if math.Abs(prim.CumulativePct-14.0) > 0.2 {
		t.Fatalf("CumulativePct = %.2f%%, want ~14.0%%", prim.CumulativePct)
	}
	if prim.R2 < 0.99 {
		t.Fatalf("expected linear creep R^2 >= 0.99, got %.3f", prim.R2)
	}
	if math.Abs(prim.SlopePctPerRun-2.0) > 0.05 {
		t.Fatalf("SlopePctPerRun = %.3f%%, want ~2.0%%", prim.SlopePctPerRun)
	}
	// Smooth pure linear ramp must NOT fabricate a false step change-point!
	if tr.PrimaryChangePoint != nil {
		t.Fatalf("pure linear ramp falsely triggered change-point: %+v", tr.PrimaryChangePoint)
	}

	foundCreep, foundVRAM, foundBubble := false, false, false
	for _, f := range tr.Findings {
		switch f.ID {
		case "performance_creep":
			foundCreep = true
		case "vram_creep":
			foundVRAM = true
		case "bubble_creep":
			foundBubble = true
		}
	}
	if !foundCreep || !foundVRAM || !foundBubble {
		t.Fatalf("expected performance_creep, vram_creep, bubble_creep findings; got %+v", tr.Findings)
	}

	// Gate fails under strict thresholds, passes under relaxed thresholds.
	strict := GatePolicy{
		MaxCumulativeRegressionPct: Float64Ptr(10.0),
		MaxSlopePctPerRun:          Float64Ptr(1.5),
		MaxBubbleDriftPct:          Float64Ptr(3.0),
		MaxVRAMDriftPct:            Float64Ptr(20.0),
	}
	gs := EvaluateGate(tr, strict)
	if gs == nil || gs.Passed || gs.FailedCount != 4 {
		t.Fatalf("expected all 4 strict trend rules to fail, got %+v", gs)
	}
	relaxed := GatePolicy{
		MaxCumulativeRegressionPct: Float64Ptr(20.0),
		MaxSlopePctPerRun:          Float64Ptr(3.0),
		MaxBubbleDriftPct:          Float64Ptr(6.0),
		MaxVRAMDriftPct:            Float64Ptr(50.0),
	}
	gs2 := EvaluateGate(tr, relaxed)
	if gs2 == nil || !gs2.Passed || gs2.PassedCount != 4 {
		t.Fatalf("expected all 4 relaxed trend rules to pass, got %+v", gs2)
	}
}

func TestSharpStepChangePointAndCulpritKernel(t *testing.T) {
	// Flat for runs 0..4 (~100ms), sharp +30% jump at run 5 (c6) caused by gemm regression!
	var runs []RunInput
	for i := 0; i < 8; i++ {
		gpuMs := 100.0
		gemmMs := 70.0
		if i >= 5 {
			gpuMs = 130.0
			gemmMs = 100.0
		}
		runs = append(runs, RunInput{
			Label:  "c" + itoa(i+1),
			Report: makeRunRep("c"+itoa(i+1), gpuMs, 3.0, 0.5, 512.0, gemmMs),
		})
	}

	tr := AnalyzeReports("step-jump", runs, DefaultOptions())
	if tr.PrimaryChangePoint == nil || !tr.PrimaryChangePoint.Detected {
		t.Fatalf("expected sharp change-point detection, got nil")
	}
	if tr.PrimaryChangePoint.RunIndex != 5 || tr.PrimaryChangePoint.RunLabel != "c6" {
		t.Fatalf("change-point at idx=%d (%s), want idx=5 (c6)", tr.PrimaryChangePoint.RunIndex, tr.PrimaryChangePoint.RunLabel)
	}
	if len(tr.PrimaryChangePoint.TopCulprits) == 0 || tr.PrimaryChangePoint.TopCulprits[0].Name != "turing_fp16_gemm_128x128" {
		t.Fatalf("expected turing_fp16_gemm_128x128 culprit, got %+v", tr.PrimaryChangePoint.TopCulprits)
	}
	foundCP := false
	for _, f := range tr.Findings {
		if f.ID == "step_changepoint" {
			foundCP = true
		}
	}
	if !foundCP {
		t.Fatalf("expected step_changepoint finding, got %+v", tr.Findings)
	}
}

func TestFlatImprovingZeroBaseMixedIngestionAndGateValidation(t *testing.T) {
	// 1. Flat/improving 2-run minimum -> trend_stable, zero panics.
	imp := AnalyzeReports("improving", []RunInput{
		{Label: "r1", Report: makeRunRep("r1", 100, 10, 5, 500, 70)},
		{Label: "r2", Report: makeRunRep("r2", 85, 5, 1, 480, 60)},
	}, DefaultOptions())
	if imp.Metrics["primary_latency"].Direction != "improving" {
		t.Fatalf("expected improving direction, got %+v", imp.Metrics["primary_latency"])
	}
	if len(imp.Findings) == 0 || imp.Findings[0].ID != "trend_stable" {
		t.Fatalf("expected trend_stable finding, got %+v", imp.Findings)
	}

	// 2. Zero-base safety (no NaN/Inf, CumulativePctNA=true, gate fails cleanly).
	zb := AnalyzeReports("zero-base", []RunInput{
		{Label: "r1", Report: makeRunRep("r1", 0, 0, 0, 0, 0)},
		{Label: "r2", Report: makeRunRep("r2", 50, 10, 5, 256, 30)},
	}, DefaultOptions())
	if !zb.Metrics["primary_latency"].CumulativePctNA {
		t.Fatalf("expected CumulativePctNA=true on 0->50ms")
	}
	if gs := EvaluateGate(zb, GatePolicy{MaxCumulativeRegressionPct: Float64Ptr(5.0)}); gs == nil || gs.Passed {
		t.Fatalf("expected zero-base jump to fail gate, got %+v", gs)
	}

	// 3. Mixed input ingestion: pre-computed analyze Report JSON + raw Kineto trace JSON + sibling non-trace skipped!
	dir := t.TempDir()
	rep1 := makeRunRep("run_01", 100, 4, 1, 500, 70)
	repBytes, _ := json.Marshal(rep1)
	_ = os.WriteFile(filepath.Join(dir, "run_01.report.json"), repBytes, 0o644)
	rawTrace := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":100,"dur":40000},
		{"ph":"X","cat":"kernel","name":"turing_fp16_gemm_128x128","pid":0,"tid":7,"ts":200,"dur":38000,"args":{"device":0,"stream":7}}
	]}`
	_ = os.WriteFile(filepath.Join(dir, "run_02.pt.trace.json"), []byte(rawTrace), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "policy.json"), []byte(`{"max_wall_regression_pct":5}`), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "version.json"), []byte(`"1.0.0"`), 0o644)

	loaded, err := LoadSeries([]string{dir}, DefaultOptions())
	if err != nil {
		t.Fatalf("LoadSeries mixed dir failed: %v", err)
	}
	if loaded.RunCount != 2 || loaded.Runs[0].SourceType != "report_json" || loaded.Runs[1].SourceType != "kineto_trace" {
		t.Fatalf("unexpected mixed source types: %+v", loaded.Runs)
	}
	if len(loaded.Warnings) < 2 {
		t.Fatalf("expected >=2 warnings for skipped sibling files, got %v", loaded.Warnings)
	}

	// 4. GatePolicy.Validate rejects NaN, Inf, negative.
	zero := 0.0
	for _, bad := range []GatePolicy{
		{MaxCumulativeRegressionPct: Float64Ptr(zero / zero)},
		{MaxSlopePctPerRun: Float64Ptr(1.0 / zero)},
		{MaxBubbleDriftPct: Float64Ptr(-1.0)},
		{MaxVRAMDriftPct: Float64Ptr(-0.5)},
	} {
		if err := bad.Validate(); err == nil {
			t.Fatalf("expected GatePolicy.Validate to reject %+v", bad)
		}
	}
}

func TestTrendCreepSynthEndToEnd(t *testing.T) {
	dir := t.TempDir()
	if _, err := synth.GenerateDir(dir, synth.Config{Scenario: synth.ScenarioTrendCreep, Seed: 42, Runs: 8}); err != nil {
		t.Fatal(err)
	}
	tr, err := LoadSeries([]string{dir}, DefaultOptions())
	if err != nil {
		t.Fatalf("LoadSeries(trend-creep): %v", err)
	}
	if tr.RunCount != 8 {
		t.Fatalf("RunCount = %d, want 8", tr.RunCount)
	}
	if tr.PrimaryChangePoint == nil || tr.PrimaryChangePoint.RunIndex != 5 {
		t.Fatalf("expected change-point at run index 5 (run_06_c6f2b5), got %+v", tr.PrimaryChangePoint)
	}
	foundCreep, foundCP, foundVRAM, foundBubble := false, false, false, false
	for _, f := range tr.Findings {
		switch f.ID {
		case "performance_creep":
			foundCreep = true
		case "step_changepoint":
			foundCP = true
		case "vram_creep":
			foundVRAM = true
		case "bubble_creep":
			foundBubble = true
		}
	}
	if !foundCreep || !foundCP || !foundVRAM || !foundBubble {
		t.Fatalf("expected all 4 trend findings on trend-creep demo; got %+v", tr.Findings)
	}
	t.Logf("trend-creep demo: primary %s %.2f->%.2f ms (%+.1f%%, R^2=%.2f), change-point @ %s (VR=%.1f%%)",
		tr.PrimaryMetricName, tr.Metrics["primary_latency"].First, tr.Metrics["primary_latency"].Latest,
		tr.Metrics["primary_latency"].CumulativePct, tr.Metrics["primary_latency"].R2,
		tr.PrimaryChangePoint.RunLabel, tr.PrimaryChangePoint.VarianceReductionPct)
}

func FuzzTrend(f *testing.F) {
	f.Add([]byte{4, 10, 20, 30, 40, 50, 60, 70, 80})
	f.Add([]byte{8, 100, 100, 100, 100, 100, 150, 150, 150})
	f.Add([]byte{2, 0, 0, 5, 5})

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 3 {
			return
		}
		nRuns := int(data[0]%12) + 2
		pos := 1
		nextF := func() float64 {
			if pos+1 >= len(data) {
				pos = 1
			}
			if pos+1 >= len(data) {
				return 1.0
			}
			v := binary.LittleEndian.Uint16(data[pos : pos+2])
			pos += 2
			return float64(v) / 100.0
		}
		runs := make([]RunInput, nRuns)
		for i := 0; i < nRuns; i++ {
			gpuMs := nextF()
			idle := math.Mod(nextF(), 100.0)
			syncMs := nextF() / 10.0
			vram := nextF() * 10.0
			gemm := gpuMs * 0.7
			runs[i] = RunInput{
				Label:  "r" + itoa(i),
				Report: makeRunRep("r"+itoa(i), gpuMs, idle, syncMs, vram, gemm),
			}
		}
		tr := AnalyzeReports("fuzz", runs, DefaultOptions())
		if tr.RunCount != nRuns {
			t.Fatalf("RunCount=%d want %d", tr.RunCount, nRuns)
		}
		for _, mt := range tr.MetricList {
			if math.IsNaN(mt.R2) || math.IsInf(mt.R2, 0) || mt.R2 < 0 || mt.R2 > 1 {
				t.Fatalf("invalid R2=%v for %s", mt.R2, mt.ID)
			}
			if math.IsNaN(mt.SlopePerRun) || math.IsInf(mt.SlopePerRun, 0) {
				t.Fatalf("non-finite slope for %s", mt.ID)
			}
		}
	})
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	return string(buf[i:])
}
