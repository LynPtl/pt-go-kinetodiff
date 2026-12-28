package trend

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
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
	rZero := makeRunRep("r1", 0, 0, 0, 0, 0)
	rZero.WallTimeUs = 0
	zb := AnalyzeReports("zero-base", []RunInput{
		{Label: "r1", Report: rZero},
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

func TestWave7BAuditP0Regressions(t *testing.T) {
	// P0-1: N==2 must have R^2 == 0 (0 residual df), skip slope gate, NOT fire performance_creep, and NOT label kernel "creeping".
	tr2 := AnalyzeReports("two-runs", []RunInput{
		{Label: "r1", Report: makeRunRep("r1", 100.0, 4.0, 0.5, 500, 70.0)},
		{Label: "r2", Report: makeRunRep("r2", 108.5, 4.0, 0.5, 500, 78.5)},
	}, DefaultOptions())
	if tr2.Metrics["primary_latency"].R2 != 0 {
		t.Fatalf("P0-1: expected R^2==0 for N==2, got %.4f", tr2.Metrics["primary_latency"].R2)
	}
	gs2 := EvaluateGate(tr2, GatePolicy{MaxSlopePctPerRun: Float64Ptr(2.0)})
	if gs2 == nil || !gs2.Passed || !strings.Contains(gs2.Rules[0].Message, ">= 3 runs") {
		t.Fatalf("P0-1: expected slope gate skipped for N==2, got %+v", gs2)
	}
	for _, f := range tr2.Findings {
		if f.ID == "performance_creep" {
			t.Fatalf("P0-1: false performance_creep finding on N==2: %+v", f)
		}
	}
	if len(tr2.Kernels) > 0 && tr2.Kernels[0].Status == "creeping" {
		t.Fatalf("P0-1: 2-run kernel should not be labeled creeping: %+v", tr2.Kernels[0])
	}

	// P0-2: Unpadded numbered runs run_1.json .. run_10.json must sort naturally (run_2 before run_10).
	natDir := t.TempDir()
	for i := 1; i <= 10; i++ {
		rep := makeRunRep("run_"+itoa(i), 100.0+float64(i)*5.0, 4.0, 0.5, 500, 70.0+float64(i)*3.0)
		b, _ := json.Marshal(rep)
		_ = os.WriteFile(filepath.Join(natDir, "run_"+itoa(i)+".json"), b, 0o644)
	}
	trNat, err := LoadSeries([]string{natDir}, DefaultOptions())
	if err != nil {
		t.Fatalf("P0-2: LoadSeries natural sort failed: %v", err)
	}
	if trNat.Runs[1].Label != "run_2" || trNat.Runs[9].Label != "run_10" {
		t.Fatalf("P0-2: expected natural order run_1..run_10, got runs[1]=%q runs[9]=%q", trNat.Runs[1].Label, trNat.Runs[9].Label)
	}
	if trNat.Metrics["primary_latency"].R2 < 0.99 {
		t.Fatalf("P0-2: expected R^2 ~ 1.0 after natural sort, got %.4f", trNat.Metrics["primary_latency"].R2)
	}
	if gsNat := EvaluateGate(trNat, GatePolicy{MaxSlopePctPerRun: Float64Ptr(2.0)}); gsNat == nil || gsNat.Passed {
		t.Fatalf("P0-2: expected slope gate FAIL on monotonic run_1..run_10, got %+v", gsNat)
	}

	// P0-3: Sorted-key (jq -S) and >8 KiB metadata analyze --format json snapshots must auto-detect as report_json!
	sortDir := t.TempDir()
	repBig := makeRunRep("big1", 100.0, 4.0, 0.5, 500, 70.0)
	for i := 0; i < 60; i++ {
		repBig.Kernels = append(repBig.Kernels, analyze.KernelStat{
			Name: "kernel_padding_" + itoa(i) + "_" + strings.Repeat("X", 150), Class: "compute", TotalUs: 100,
		})
	}
	// Go map[string]any marshals keys in strictly alphabetical order (like jq -S), pushing "schema_version" and "temporal" past 10 KiB!
	bRaw, _ := json.Marshal(repBig)
	var m map[string]any
	_ = json.Unmarshal(bRaw, &m)
	sortedBytes, _ := json.Marshal(m)
	if len(sortedBytes) <= 8192 {
		t.Fatalf("test setup: expected sorted JSON > 8192 bytes, got %d", len(sortedBytes))
	}
	_ = os.WriteFile(filepath.Join(sortDir, "snap_1.json"), sortedBytes, 0o644)
	_ = os.WriteFile(filepath.Join(sortDir, "snap_2.json"), sortedBytes, 0o644)
	trSort, err := LoadSeries([]string{sortDir}, DefaultOptions())
	if err != nil {
		t.Fatalf("P0-3: sorted-key >8KiB analyze report JSON failed to load: %v", err)
	}
	if trSort.RunCount != 2 || trSort.Runs[0].SourceType != "report_json" || trSort.Runs[1].SourceType != "report_json" {
		t.Fatalf("P0-3: expected both runs loaded as report_json, got %+v", trSort.Runs)
	}

	// P0-4: N==3 pure linear ramp [100, 110, 120] must NOT fabricate a step change-point!
	tr3 := AnalyzeReports("linear-3", []RunInput{
		{Label: "r1", Report: makeRunRep("r1", 100, 4, 0.5, 500, 70)},
		{Label: "r2", Report: makeRunRep("r2", 110, 4, 0.5, 500, 77)},
		{Label: "r3", Report: makeRunRep("r3", 120, 4, 0.5, 500, 84)},
	}, DefaultOptions())
	if tr3.PrimaryChangePoint != nil && tr3.PrimaryChangePoint.Detected {
		t.Fatalf("P0-4: N==3 linear ramp fabricated change-point: %+v", tr3.PrimaryChangePoint)
	}
}

func TestWave7BAuditP1AndP2Regressions(t *testing.T) {
	// P1-1: Zero-base VRAM jump [0,0,0,0,8192] emits CRITICAL vram_creep without "+0.0%",
	// and 50-run linear [0, 100, ..., 4900] fails max_slope_pct_per_run with UNBOUNDED (base=0).
	vramRuns := make([]RunInput, 5)
	for i := 0; i < 5; i++ {
		mb := 0.0
		if i == 4 {
			mb = 8192.0
		}
		vramRuns[i] = RunInput{Label: "r" + itoa(i+1), Report: makeRunRep("r"+itoa(i+1), 50, 4, 0.5, mb, 35)}
	}
	trV := AnalyzeReports("vram-zero-jump", vramRuns, DefaultOptions())
	foundVramCrit := false
	for _, f := range trV.Findings {
		if f.ID == "vram_creep" {
			if f.Severity != analyze.SeverityCritical {
				t.Fatalf("P1-1: expected CRITICAL vram_creep on 0->8GiB jump, got %s", f.Severity)
			}
			if strings.Contains(f.Metric, "+0.0%") {
				t.Fatalf("P1-1: vram_creep metric should not print +0.0%%: %s", f.Metric)
			}
			foundVramCrit = true
		}
	}
	if !foundVramCrit {
		t.Fatalf("P1-1: vram_creep finding suppressed on [0,0,0,0,8192 MiB]: %+v", trV.Findings)
	}

	lin50 := make([]RunInput, 50)
	for i := 0; i < 50; i++ {
		r := makeRunRep("r"+itoa(i+1), float64(i)*100.0, 2, 0, 500, float64(i)*70.0)
		if i == 0 {
			r.WallTimeUs = 0
		}
		lin50[i] = RunInput{Label: "r" + itoa(i+1), Report: r}
	}
	tr50 := AnalyzeReports("zero-base-50", lin50, DefaultOptions())
	gs50 := EvaluateGate(tr50, GatePolicy{MaxSlopePctPerRun: Float64Ptr(5.0)})
	if gs50 == nil || gs50.Passed || !strings.Contains(gs50.Rules[0].Actual, "UNBOUNDED") {
		t.Fatalf("P1-1: expected zero-base 50-run linear explosion to FAIL slope gate as UNBOUNDED, got %+v", gs50)
	}

	// P1-2: Mixed CPU-only + GPU runs must fall back to wall_time (not -100% gpu_window) and emit warning.
	cpuOnly := &analyze.Report{SchemaVersion: "1.0", TraceName: "cpu_only", WallTimeUs: 500_000}
	trMix := AnalyzeReports("mixed-cpu-gpu", []RunInput{
		{Label: "g1", Report: makeRunRep("g1", 40, 4, 0, 500, 30)},
		{Label: "g2", Report: makeRunRep("g2", 40, 4, 0, 500, 30)},
		{Label: "g3", Report: makeRunRep("g3", 40, 4, 0, 500, 30)},
		{Label: "c4", Report: cpuOnly},
	}, DefaultOptions())
	if trMix.PrimaryMetricID != "wall_time" {
		t.Fatalf("P1-2: expected wall_time fallback on mixed CPU/GPU, got %q", trMix.PrimaryMetricID)
	}
	if gsMix := EvaluateGate(trMix, GatePolicy{MaxCumulativeRegressionPct: Float64Ptr(5.0)}); gsMix == nil || gsMix.Passed {
		t.Fatalf("P1-2: expected 11x wall regression to FAIL gate, got %+v", gsMix)
	}
	if len(trMix.Warnings) == 0 {
		t.Fatalf("P1-2: expected warning for mixed CPU/GPU runs")
	}

	// P1-3: Unequal step counts [2 steps, 2 steps, 6 steps] at identical 10ms/step normalize kernel trends per-step & warn.
	makeStepped := func(name string, steps int) *analyze.Report {
		r := makeRunRep(name, float64(steps)*10.0, 2, 0, 500, float64(steps)*7.0)
		r.Steps = analyze.StepSummary{HasSteps: true, StepCount: steps, MeanStepUs: 10_000}
		return r
	}
	trStep := AnalyzeReports("unequal-steps", []RunInput{
		{Label: "s1", Report: makeStepped("s1", 2)},
		{Label: "s2", Report: makeStepped("s2", 2)},
		{Label: "s3", Report: makeStepped("s3", 6)},
	}, DefaultOptions())
	if len(trStep.Kernels) == 0 || math.Abs(trStep.Kernels[0].DeltaPct) > 0.1 {
		t.Fatalf("P1-3: expected 0%% per-step kernel drift on unequal step counts, got %+v", trStep.Kernels)
	}
	hasStepWarn := false
	for _, w := range trStep.Warnings {
		if strings.Contains(w, "Step counts vary") {
			hasStepWarn = true
		}
	}
	if !hasStepWarn {
		t.Fatalf("P1-3: expected step count mismatch warning, got %v", trStep.Warnings)
	}

	// P1-4 + P2-2: Glob skips .txt and .tar.gz; mixed explicit + dir does not duplicate explicit file.
	gDir := t.TempDir()
	r1b, _ := json.Marshal(makeRunRep("r1", 50, 4, 0, 500, 35))
	r2b, _ := json.Marshal(makeRunRep("r2", 55, 4, 0, 500, 38))
	f1 := filepath.Join(gDir, "run_1.json")
	f2 := filepath.Join(gDir, "run_2.json")
	_ = os.WriteFile(f1, r1b, 0o644)
	_ = os.WriteFile(f2, r2b, 0o644)
	_ = os.WriteFile(filepath.Join(gDir, "notes.txt"), nil, 0o644)
	_ = os.WriteFile(filepath.Join(gDir, "archive.tar.gz"), []byte("not-gzip"), 0o644)
	if _, err := LoadSeries([]string{filepath.Join(gDir, "*")}, DefaultOptions()); err != nil {
		t.Fatalf("P1-4: glob with .txt and .tar.gz siblings failed: %v", err)
	}
	trDedup, err := LoadSeries([]string{f1, gDir}, DefaultOptions())
	if err != nil || trDedup.RunCount != 2 {
		t.Fatalf("P2-2: mixed explicit + dir duplicated file: err=%v RunCount=%d", err, trDedup.RunCount)
	}

	// P1-7: Latency improvement [-50%] must NOT shadow concurrent regressive sync change-point [+14.5ms].
	shadowRuns := make([]RunInput, 8)
	for i := 0; i < 8; i++ {
		lat, syncMs := 100.0, 0.5
		if i >= 4 {
			lat, syncMs = 50.0, 15.0
		}
		shadowRuns[i] = RunInput{Label: "r" + itoa(i+1), Report: makeRunRep("r"+itoa(i+1), lat, 5, syncMs, 500, lat*0.7)}
	}
	trShadow := AnalyzeReports("shadow-cp", shadowRuns, DefaultOptions())
	if trShadow.PrimaryChangePoint == nil || trShadow.PrimaryChangePoint.MetricID != "sync_stall_ms" || trShadow.PrimaryChangePoint.Delta <= 0 {
		t.Fatalf("P1-7: expected regressive sync_stall_ms change-point, got %+v", trShadow.PrimaryChangePoint)
	}

	// P1-8 + P1-9 + P2-3 + P2-5: Creeping kernel behind 3 improving kernels is still listed; ActualValue/LimitValue populated;
	// no raw backticks in recommendations; duplicate labels emit warning.
	kRuns := make([]RunInput, 5)
	for i := 0; i < 5; i++ {
		r := makeRunRep("k"+itoa(i+1), 100.0+float64(i)*5.0, 4, 0.5, 500, 0)
		r.Kernels = []analyze.KernelStat{
			{Name: "imp_1", Class: "compute", TotalUs: float64(50_000 - i*5_000)},
			{Name: "imp_2", Class: "compute", TotalUs: float64(40_000 - i*4_000)},
			{Name: "imp_3", Class: "compute", TotalUs: float64(30_000 - i*3_000)},
			{Name: "creep_k4", Class: "compute", TotalUs: float64(10_000 + i*2_000)},
		}
		lbl := "same"
		if i > 1 {
			lbl = "r" + itoa(i+1)
		}
		kRuns[i] = RunInput{Label: lbl, Report: r}
	}
	trK := AnalyzeReports("creep-behind-imp", kRuns, DefaultOptions())
	gsK := EvaluateGate(trK, GatePolicy{MaxCumulativeRegressionPct: Float64Ptr(5.0), MaxSlopePctPerRun: Float64Ptr(1.0)})
	if gsK == nil || len(gsK.Rules) != 2 || gsK.Rules[0].ActualValue == 0 || gsK.Rules[0].LimitValue != 5.0 {
		t.Fatalf("P1-9: GateRuleResult ActualValue/LimitValue not populated: %+v", gsK)
	}
	foundCreepK4 := false
	for _, f := range trK.Findings {
		if strings.Contains(f.Recommendation, "`") {
			t.Fatalf("P2-3: raw backtick found in Recommendation: %s", f.Recommendation)
		}
		if f.ID == "performance_creep" {
			for _, ev := range f.Evidence {
				if strings.Contains(ev, "creep_k4") {
					foundCreepK4 = true
				}
			}
		}
	}
	if !foundCreepK4 {
		t.Fatalf("P1-8: creep_k4 omitted from performance_creep evidence: %+v", trK.Findings)
	}
	hasDupWarn := false
	for _, w := range trK.Warnings {
		if strings.Contains(w, "Duplicate run labels") {
			hasDupWarn = true
		}
	}
	if !hasDupWarn {
		t.Fatalf("P2-5: expected duplicate run labels warning, got %v", trK.Warnings)
	}

	// P2-6: Extreme float values (~1e200) must not fail open into a NaN/bogus ChangePoint.
	if cp := detectChangePoint("primary_latency", []float64{1e200, 1e200, 2e200, 2e200}, nil, 0.5, 0, 0); cp != nil {
		t.Fatalf("P2-6: extreme 1e200 floats fabricated ChangePoint: %+v", cp)
	}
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
