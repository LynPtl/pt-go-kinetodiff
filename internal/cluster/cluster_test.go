package cluster

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/synth"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

func makeRankReport(rank, world int, compPerStep []float64, commUs float64, peakMem int64, activePct float64) *analyze.Report {
	var totalComp float64
	steps := make([]analyze.StepStat, len(compPerStep))
	for i, c := range compPerStep {
		totalComp += c
		steps[i] = analyze.StepStat{
			Name:         "ProfilerStep#" + itoa(i+1),
			StepNumber:   i + 1,
			EffectiveUs:  c + commUs/float64(max(1, len(compPerStep))),
			ComputeUs:    c,
			GPUActivePct: activePct,
		}
	}
	var meanStep float64
	if len(steps) > 0 {
		for _, s := range steps {
			meanStep += s.EffectiveUs
		}
		meanStep /= float64(len(steps))
	}
	var kernels []analyze.KernelStat
	if commUs > 0 {
		kernels = append(kernels, analyze.KernelStat{
			Name:    "ncclDevKernel_AllReduce_Sum_f16_RING_LL",
			Class:   "communication",
			Calls:   len(compPerStep) * 4,
			TotalUs: commUs,
		})
	}
	return &analyze.Report{
		TraceName:       "rank_" + itoa(rank) + ".pt.trace.json.gz",
		DistributedInfo: trace.DistributedInfo{Backend: "nccl", Rank: rank, WorldSize: world, HasInfo: true},
		WallTimeUs:      totalComp + commUs + 1000,
		GPUWindowUs:     totalComp + commUs,
		Temporal: analyze.TemporalBreakdown{
			WindowUs:              totalComp + commUs,
			ActiveGPUUs:           (totalComp + commUs) * (activePct / 100.0),
			ActiveGPUPct:          activePct,
			ComputeUs:             totalComp,
			ComputePct:            activePct * 0.8,
			CommUs:                commUs,
			CommPct:               activePct * 0.2,
			CommComputeOverlapPct: 45.0,
			HasComm:               commUs > 0,
		},
		Memory: analyze.MemorySummary{
			HasMemoryEvents:    peakMem > 0,
			PeakAllocatedBytes: peakMem,
			PeakReservedBytes:  int64(float64(peakMem) * 1.15),
			PeakOp:             "aten::cat",
		},
		Steps: analyze.StepSummary{
			HasSteps:   len(steps) > 0,
			StepCount:  len(steps),
			MeanStepUs: meanStep,
			Steps:      steps,
		},
		Kernels: kernels,
	}
}

func TestPersistentStragglerAndRank0OOMAndBarrierSkew(t *testing.T) {
	// 4 ranks: Rank 3 has +30% compute slowdown on all 5 steps; Ranks 0..2 wait longer in NCCL AllReduce;
	// Rank 0 has +40% Peak VRAM (classic Rank-0 OOM hotspot).
	const gib = 1024 * 1024 * 1024
	inputs := []RankInput{
		{Rank: 0, Report: makeRankReport(0, 4, []float64{10000, 10000, 10000, 10000, 10000}, 20000, 14*gib, 92.0)},
		{Rank: 1, Report: makeRankReport(1, 4, []float64{10100, 9950, 10050, 10000, 10000}, 19800, 10*gib, 91.5)},
		{Rank: 2, Report: makeRankReport(2, 4, []float64{10000, 10100, 9950, 10050, 10000}, 19900, 10*gib, 91.8)},
		{Rank: 3, Report: makeRankReport(3, 4, []float64{13000, 13100, 12900, 13000, 13000}, 5000, 10*gib, 95.0)},
	}

	cr := AnalyzeReports("demo-4rank", inputs)
	if cr.WorldSize != 4 {
		t.Fatalf("WorldSize = %d, want 4", cr.WorldSize)
	}
	if cr.Straggler.Type != StragglerPersistent || cr.Straggler.PrimaryStragglerRank != 3 {
		t.Fatalf("expected PERSISTENT_STRAGGLER on Rank 3, got %+v", cr.Straggler)
	}
	if !cr.Straggler.InverseCommConfirmed {
		t.Fatalf("expected InverseCommConfirmed=true when Rank 3 has max compute and min NCCL comm")
	}
	if cr.Straggler.SlowestStepSharePct != 100.0 {
		t.Fatalf("SlowestStepSharePct = %.1f, want 100.0", cr.Straggler.SlowestStepSharePct)
	}
	if !cr.Ranks[3].IsPrimaryStraggler {
		t.Fatalf("expected Rank 3 marked IsPrimaryStraggler")
	}
	if math.Abs(cr.Imbalance.ComputeSkewPct-30.0) > 0.5 {
		t.Fatalf("ComputeSkewPct = %.2f%%, want ~30%%", cr.Imbalance.ComputeSkewPct)
	}
	// Wasted wait across 3 peer ranks: (20000-5000) + (19800-5000) + (19900-5000) = 44700 us
	if math.Abs(cr.Imbalance.TotalWastedBarrierWaitUs-44700.0) > 1.0 {
		t.Fatalf("TotalWastedBarrierWaitUs = %.1f, want 44700", cr.Imbalance.TotalWastedBarrierWaitUs)
	}
	if cr.Imbalance.PeakVRAMMaxRank != 0 || math.Abs(cr.Imbalance.PeakVRAMImbalancePct-40.0) > 0.1 {
		t.Fatalf("expected Rank 0 +40%% VRAM imbalance, got rank=%d pct=%.2f%%", cr.Imbalance.PeakVRAMMaxRank, cr.Imbalance.PeakVRAMImbalancePct)
	}

	// Verify both persistent straggler and Rank-0 memory findings fired.
	foundStraggler, foundMem := false, false
	for _, f := range cr.Findings {
		if f.ID == "cluster_persistent_straggler" && f.Severity == analyze.SeverityCritical {
			foundStraggler = true
		}
		if f.ID == "cluster_memory_imbalance" && f.Severity == analyze.SeverityCritical {
			foundMem = true
		}
	}
	if !foundStraggler || !foundMem {
		t.Fatalf("expected CRITICAL straggler & memory findings, got %+v", cr.Findings)
	}

	// Evaluate Cluster Gate: strict fails, relaxed passes.
	strict := GatePolicy{
		MaxComputeSkewPct:   Float64Ptr(15.0),
		MaxCommSkewPct:      Float64Ptr(50.0),
		MaxMemImbalancePct:  Float64Ptr(20.0),
		MinClusterActivePct: Float64Ptr(95.0),
	}
	g := EvaluateGate(cr, strict)
	if g == nil || g.Passed || g.FailedCount != 4 {
		t.Fatalf("expected all 4 strict cluster rules to fail, got %+v", g)
	}
	relaxed := GatePolicy{
		MaxComputeSkewPct:   Float64Ptr(35.0),
		MaxCommSkewPct:      Float64Ptr(350.0),
		MaxMemImbalancePct:  Float64Ptr(50.0),
		MinClusterActivePct: Float64Ptr(85.0),
	}
	g2 := EvaluateGate(cr, relaxed)
	if g2 == nil || !g2.Passed || g2.PassedCount != 4 {
		t.Fatalf("expected all 4 relaxed cluster rules to pass, got %+v", g2)
	}

	// 25-iteration byte-for-byte JSON determinism on fast synthetic 4-rank ClusterReport.
	var firstSynth []byte
	for i := 0; i < 25; i++ {
		b, err := json.Marshal(AnalyzeReports("demo-4rank", inputs))
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			firstSynth = b
		} else if !bytes.Equal(b, firstSynth) {
			t.Fatalf("synthetic cluster iter %d: non-deterministic JSON output", i)
		}
	}
}

func TestRotatingStragglerDetection(t *testing.T) {
	// Different rank is slow on each step (data/sequence length imbalance).
	inputs := []RankInput{
		{Rank: 0, Report: makeRankReport(0, 4, []float64{14000, 10000, 10000, 10000}, 6000, 0, 90.0)},
		{Rank: 1, Report: makeRankReport(1, 4, []float64{10000, 14500, 10000, 10000}, 6000, 0, 90.0)},
		{Rank: 2, Report: makeRankReport(2, 4, []float64{10000, 10000, 14200, 10000}, 6000, 0, 90.0)},
		{Rank: 3, Report: makeRankReport(3, 4, []float64{10000, 10000, 10000, 14300}, 6000, 0, 90.0)},
	}
	cr := AnalyzeReports("rotating", inputs)
	if cr.Straggler.Type != StragglerRotating {
		t.Fatalf("expected ROTATING_STRAGGLER, got %+v", cr.Straggler)
	}
	if cr.Straggler.PrimaryStragglerRank != -1 {
		t.Fatalf("expected PrimaryStragglerRank=-1 for rotating straggler, got %d", cr.Straggler.PrimaryStragglerRank)
	}
	foundRot := false
	for _, f := range cr.Findings {
		if f.ID == "cluster_rotating_straggler" {
			foundRot = true
		}
	}
	if !foundRot {
		t.Fatalf("expected cluster_rotating_straggler finding, got %+v", cr.Findings)
	}
}

func TestEdgeCasesSingleRankMismatchedStepsZeroNCCLAndFilenameRankFallback(t *testing.T) {
	// 1. Single rank -> no straggler, no panic.
	one := AnalyzeReports("single", []RankInput{
		{Rank: 0, Report: makeRankReport(0, 1, []float64{10000, 10000}, 0, 0, 95.0)},
	})
	if one.WorldSize != 1 || one.Straggler.Type != StragglerNone {
		t.Fatalf("single rank unexpected: %+v", one.Straggler)
	}

	// 2. Mismatched step counts & zero NCCL across 2 ranks.
	mismatched := AnalyzeReports("mismatch", []RankInput{
		{Rank: 0, Report: makeRankReport(0, 2, []float64{10000, 10000, 10000}, 0, 0, 92.0)},
		{Rank: 1, Report: makeRankReport(1, 2, []float64{10100}, 0, 0, 92.0)},
	})
	if mismatched.Straggler.StepsAnalyzed != 1 {
		t.Fatalf("expected 1 overlapping step analyzed, got %d", mismatched.Straggler.StepsAnalyzed)
	}
	if len(mismatched.Collectives) != 0 {
		t.Fatalf("expected 0 collectives on zero-NCCL cluster")
	}

	// 3. Missing distributedInfo -> LoadAndAnalyze falls back cleanly to filename rank_(\d+).
	dir := t.TempDir()
	rawA := `{"traceEvents":[{"ph":"X","cat":"kernel","name":"gemm","pid":0,"tid":7,"ts":100,"dur":1000,"args":{"device":0,"stream":7}}]}`
	rawB := `{"traceEvents":[{"ph":"X","cat":"kernel","name":"gemm","pid":0,"tid":7,"ts":100,"dur":1500,"args":{"device":0,"stream":7}}]}`
	_ = os.WriteFile(filepath.Join(dir, "trace_rank_2.json"), []byte(rawA), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "trace_rank_5.json"), []byte(rawB), 0o644)

	cr, err := LoadAndAnalyze([]string{dir}, DefaultOptions())
	if err != nil {
		t.Fatalf("LoadAndAnalyze: %v", err)
	}
	if cr.WorldSize != 2 || cr.Ranks[0].Rank != 2 || cr.Ranks[1].Rank != 5 {
		t.Fatalf("expected filename fallback ranks [2, 5], got %+v", cr.Ranks)
	}
	if cr.Straggler.Type != StragglerPersistent || cr.Straggler.PrimaryStragglerRank != 5 {
		t.Fatalf("expected whole-trace fallback persistent straggler on Rank 5, got %+v", cr.Straggler)
	}

	// 4. Gate Validate rejects NaN, Inf, negative, and >100 active%.
	zero := 0.0
	for _, bad := range []GatePolicy{
		{MaxComputeSkewPct: Float64Ptr(zero / zero)},
		{MaxCommSkewPct: Float64Ptr(1.0 / zero)},
		{MaxMemImbalancePct: Float64Ptr(-1.0)},
		{MinClusterActivePct: Float64Ptr(105.0)},
	} {
		if err := bad.Validate(); err == nil {
			t.Fatalf("expected GatePolicy.Validate to reject %+v", bad)
		}
	}
}

func TestWave4BClusterRegressions(t *testing.T) {
	// P0-3a: Mismatched step counts (10 vs 5) where every matched step has 0% skew must NOT
	// fabricate a PERSISTENT_STRAGGLER; instead it emits a step-count mismatch warning.
	r0 := makeRankReport(0, 2, []float64{10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000}, 2000, 0, 90.0)
	r1 := makeRankReport(1, 2, []float64{10000, 10000, 10000, 10000, 10000}, 2000, 0, 90.0)
	crMismatch := AnalyzeReports("step-mismatch", []RankInput{
		{Rank: 0, Report: r0},
		{Rank: 1, Report: r1},
	})
	if crMismatch.Straggler.Type != StragglerNone {
		t.Fatalf("P0-3a: expected StragglerNone on 0%%-skew matched steps, got %+v", crMismatch.Straggler)
	}
	if len(crMismatch.Warnings) == 0 {
		t.Fatalf("P0-3a: expected step-count mismatch warning, got none")
	}

	// P0-3b: 9 exact-tie steps + 1 spike on Rank 2 must NOT blame Rank 0 as persistent straggler.
	tied0 := []float64{10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000}
	tied1 := []float64{10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000}
	tied2 := []float64{10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 25000}
	crTie := AnalyzeReports("tie-steps", []RankInput{
		{Rank: 0, Report: makeRankReport(0, 3, tied0, 4000, 0, 90.0)},
		{Rank: 1, Report: makeRankReport(1, 3, tied1, 4000, 0, 90.0)},
		{Rank: 2, Report: makeRankReport(2, 3, tied2, 4000, 0, 90.0)},
	})
	if crTie.Straggler.PrimaryStragglerRank == 0 {
		t.Fatalf("P0-3b: Rank 0 falsely blamed on exact-tie steps: %+v", crTie.Straggler)
	}

	// P1-3: Dead 0-GPU rank must report ComputeMinZero=true, ratio 0 (not 1.0), and FAIL gate.
	deadRep := makeRankReport(1, 2, []float64{0, 0}, 0, 0, 0)
	deadRep.Temporal.ComputeUs = 0
	deadRep.Temporal.CommUs = 0
	liveRep := makeRankReport(0, 2, []float64{10000, 10000}, 5000, 0, 90.0)
	crDead := AnalyzeReports("dead-rank", []RankInput{
		{Rank: 0, Report: liveRep},
		{Rank: 1, Report: deadRep},
	})
	if !crDead.Imbalance.ComputeMinZero || crDead.Imbalance.ComputeMaxMinRatio != 0 {
		t.Fatalf("P1-3: expected ComputeMinZero=true and ratio=0, got %+v", crDead.Imbalance)
	}
	if !crDead.Imbalance.CommMinZero || crDead.Imbalance.CommMaxMinRatio != 0 {
		t.Fatalf("P1-3: expected CommMinZero=true and ratio=0, got %+v", crDead.Imbalance)
	}
	gDead := EvaluateGate(crDead, GatePolicy{
		MaxComputeSkewPct: Float64Ptr(150.0),
		MaxCommSkewPct:    Float64Ptr(150.0),
	})
	if gDead == nil || gDead.Passed || gDead.FailedCount != 2 {
		t.Fatalf("P1-3: expected both skew gates to FAIL on dead 0-GPU rank, got %+v", gDead)
	}

	// P1-8: Divergent collective call counts (10x1ms vs 5x1ms) must emit warning and report 0% aligned skew.
	repC0 := makeRankReport(0, 2, []float64{10000}, 0, 0, 90.0)
	repC0.Kernels = []analyze.KernelStat{{Name: "ncclDevKernel_AllReduce_Sum_f16", Class: "communication", Calls: 10, TotalUs: 10000}}
	repC1 := makeRankReport(1, 2, []float64{10000}, 0, 0, 90.0)
	repC1.Kernels = []analyze.KernelStat{{Name: "ncclDevKernel_AllReduce_Sum_f16", Class: "communication", Calls: 5, TotalUs: 5000}}
	crColl := AnalyzeReports("coll-mismatch", []RankInput{
		{Rank: 0, Report: repC0},
		{Rank: 1, Report: repC1},
	})
	if len(crColl.Collectives) != 1 {
		t.Fatalf("P1-8: expected 1 collective entry, got %d", len(crColl.Collectives))
	}
	if !crColl.Collectives[0].CallCountMismatch {
		t.Fatalf("P1-8: expected CallCountMismatch=true, got %+v", crColl.Collectives[0])
	}
	if crColl.Collectives[0].SkewPct > 0.1 || crColl.Collectives[0].WastedWaitUs > 0.1 {
		t.Fatalf("P1-8: expected ~0%% aligned skew & ~0 wasted wait on identical 1ms/call, got %+v", crColl.Collectives[0])
	}

	// P1-2 + P1-6: Directory with non-trace JSON (policy.json) + omitted/null distributedInfo.rank + duplicate path args.
	dir := t.TempDir()
	traceNullRank := `{"distributedInfo":{"backend":"nccl","rank":null,"world_size":2},"traceEvents":[{"ph":"X","cat":"kernel","name":"gemm","pid":0,"tid":7,"ts":100,"dur":1000,"args":{"device":0,"stream":7}}]}`
	traceOmitRank := `{"distributedInfo":{"backend":"nccl","world_size":2},"traceEvents":[{"ph":"X","cat":"kernel","name":"gemm","pid":0,"tid":7,"ts":100,"dur":1000,"args":{"device":0,"stream":7}}]}`
	policyJSON := `{"max_step_regression_pct": 10.0}`
	p7 := filepath.Join(dir, "rank_7.json")
	p8 := filepath.Join(dir, "rank_8.json")
	_ = os.WriteFile(p7, []byte(traceNullRank), 0o644)
	_ = os.WriteFile(p8, []byte(traceOmitRank), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "policy.json"), []byte(policyJSON), 0o644)

	crDir, err := LoadAndAnalyze([]string{dir}, DefaultOptions())
	if err != nil {
		t.Fatalf("P1-6: LoadAndAnalyze dir with sibling policy.json failed: %v", err)
	}
	if crDir.WorldSize != 2 || crDir.Ranks[0].Rank != 7 || crDir.Ranks[1].Rank != 8 {
		t.Fatalf("P1-2: expected filename fallback ranks [7,8] when distributedInfo.rank is null/omitted, got %+v", crDir.Ranks)
	}
	if len(crDir.Warnings) == 0 {
		t.Fatalf("P1-6: expected warning for skipped sibling policy.json")
	}

	// Duplicate path arguments (same file passed twice via different forms) must deduplicate to WorldSize=1.
	crDedup, err := LoadAndAnalyze([]string{p7, filepath.Join(dir, ".", "rank_7.json")}, DefaultOptions())
	if err != nil {
		t.Fatalf("P1-6 dedup: %v", err)
	}
	if crDedup.WorldSize != 1 {
		t.Fatalf("P1-6 dedup: expected WorldSize=1 for duplicate paths, got %d", crDedup.WorldSize)
	}

	// Wave 5B P1-6: Degraded 2-GPU node (Ranks 2 & 3 both tied at +100% skew) must detect
	// PERSISTENT_STRAGGLER instead of falsely emitting cluster_balanced!
	crTwoStrag := AnalyzeReports("two-stragglers", []RankInput{
		{Rank: 0, Report: makeRankReport(0, 4, []float64{5000, 5000}, 4000, 0, 90.0)},
		{Rank: 1, Report: makeRankReport(1, 4, []float64{5000, 5000}, 4000, 0, 90.0)},
		{Rank: 2, Report: makeRankReport(2, 4, []float64{10000, 10000}, 1000, 0, 95.0)},
		{Rank: 3, Report: makeRankReport(3, 4, []float64{10000, 10000}, 1000, 0, 95.0)},
	})
	if crTwoStrag.Straggler.Type != StragglerPersistent {
		t.Fatalf("P1-6: expected PERSISTENT_STRAGGLER when Ranks 2&3 lag +100%%, got %+v", crTwoStrag.Straggler)
	}
	for _, f := range crTwoStrag.Findings {
		if f.ID == "cluster_balanced" {
			t.Fatalf("P1-6: falsely emitted cluster_balanced on +100%% skew cluster")
		}
	}

	// Wave 5B P1-7 + Wave 6B P2-2: Sibling JSON arrays AND scalar JSON files ("1.0.0", 42, null)
	// in a cluster directory must be skipped with warnings instead of injecting ghost ranks or aborting!
	arrDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(arrDir, "rank_0.json"), []byte(traceOmitRank), 0o644)
	_ = os.WriteFile(filepath.Join(arrDir, "rank_1.json"), []byte(traceOmitRank), 0o644)
	_ = os.WriteFile(filepath.Join(arrDir, "metrics.json"), []byte(`[{"step":1,"loss":0.42}]`), 0o644)
	_ = os.WriteFile(filepath.Join(arrDir, "nums.json"), []byte(`[1, 2, 3]`), 0o644)
	_ = os.WriteFile(filepath.Join(arrDir, "version.json"), []byte(`"1.0.0"`), 0o644)
	_ = os.WriteFile(filepath.Join(arrDir, "count.json"), []byte(`42`), 0o644)
	_ = os.WriteFile(filepath.Join(arrDir, "empty.json"), []byte(`null`), 0o644)
	crArr, err := LoadAndAnalyze([]string{arrDir}, DefaultOptions())
	if err != nil {
		t.Fatalf("P1-7/P2-2: LoadAndAnalyze failed on dir with sibling JSON arrays/scalars: %v", err)
	}
	if crArr.WorldSize != 2 || crArr.Imbalance.ComputeMinZero {
		t.Fatalf("P1-7/P2-2: ghost rank injected from sibling JSON: world=%d minZero=%v", crArr.WorldSize, crArr.Imbalance.ComputeMinZero)
	}
	if len(crArr.Warnings) < 5 {
		t.Fatalf("P1-7/P2-2: expected >=5 warnings for skipped sibling JSON files, got %v", crArr.Warnings)
	}

	// Wave 5B P2-5: 0-step rank vs 2-step rank must emit step-count mismatch warning.
	crZeroStep := AnalyzeReports("zero-step-mismatch", []RankInput{
		{Rank: 0, Report: makeRankReport(0, 2, nil, 0, 0, 90.0)},
		{Rank: 1, Report: makeRankReport(1, 2, []float64{10000, 10000}, 0, 0, 90.0)},
	})
	foundStepWarn := false
	for _, w := range crZeroStep.Warnings {
		if len(w) > 0 && w[0] == 'm' {
			foundStepWarn = true
		}
	}
	if !foundStepWarn {
		t.Fatalf("P2-5: expected step-count mismatch warning for 0 vs 2 steps, got %v", crZeroStep.Warnings)
	}
}

func FuzzCluster(f *testing.F) {
	f.Add([]byte{4, 3, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100})
	f.Add([]byte{1, 0, 5, 5})
	f.Add([]byte{8, 5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 4 {
			return
		}
		nRanks := int(data[0]%8) + 1
		nSteps := int(data[1] % 6)
		inputs := make([]RankInput, nRanks)
		pos := 2
		nextU16 := func() float64 {
			if pos+1 >= len(data) {
				pos = 2
			}
			if pos+1 >= len(data) {
				return 100
			}
			v := binary.LittleEndian.Uint16(data[pos : pos+2])
			pos += 2
			return float64(v)
		}
		for r := 0; r < nRanks; r++ {
			comps := make([]float64, nSteps)
			for s := 0; s < nSteps; s++ {
				comps[s] = nextU16()
			}
			comm := nextU16()
			mem := int64(nextU16()) * 1024 * 1024
			act := math.Mod(nextU16(), 100.0)
			inputs[r] = RankInput{Rank: r, Report: makeRankReport(r, nRanks, comps, comm, mem, act)}
		}
		cr := AnalyzeReports("fuzz", inputs)
		if cr.WorldSize != nRanks {
			t.Fatalf("WorldSize=%d, want %d", cr.WorldSize, nRanks)
		}
		if math.IsNaN(cr.Imbalance.ComputeSkewPct) || math.IsInf(cr.Imbalance.ComputeSkewPct, 0) {
			t.Fatalf("non-finite ComputeSkewPct")
		}
	})
}

func BenchmarkCluster4Ranks(b *testing.B) {
	dir := b.TempDir()
	paths, err := synth.GenerateDir(dir, synth.Config{
		Scenario: synth.ScenarioClusterStraggler,
		Scale:    synth.ScaleSmall,
		Seed:     42,
		Ranks:    4,
	})
	if err != nil {
		b.Fatal(err)
	}
	var totalBytes int64
	for _, p := range paths {
		if fi, err := os.Stat(p); err == nil {
			totalBytes += fi.Size()
		}
	}
	b.SetBytes(totalBytes)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		cr, err := LoadAndAnalyze([]string{dir}, DefaultOptions())
		if err != nil {
			b.Fatal(err)
		}
		if cr.Straggler.Type != StragglerPersistent || cr.Straggler.PrimaryStragglerRank != 3 {
			b.Fatalf("expected persistent straggler on Rank 3, got %+v", cr.Straggler)
		}
	}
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

func TestBug1HostStragglerDirectionAndSingularGrammar(t *testing.T) {
	// Reproduce the exact Bug #1 FSDP failure mode:
	// - Total compute is nearly identical (+0.9% skew), with small noisy per-step drift making Rank 1
	//   marginally slower on 3/5 steps (+8.7%, +8.6%, +7.7%) while Rank 0 was slower on 2/5 steps.
	// - Rank 0 is genuinely host-starved (28.3% Host Wait, 33.5% Idle) with shortest NCCL comm (95 ms),
	//   forcing Rank 1 (17.6% Host Wait, 22.5% Idle) to wait 158 ms (+66% comm skew, 63 ms wasted wait).
	// Expected: NEVER blame Rank 1 as compute PERSISTENT_STRAGGLER; diagnose HOST_STRAGGLER on Rank 0
	// with singular "1 other rank" grammar!
	r0 := makeRankReport(0, 2, []float64{36000, 35500, 31000, 31000, 31500}, 95000, 488<<20, 66.5)
	r0.Temporal.IdlePct = 33.5
	r0.Idle.HostWaitPct = 28.3
	r1 := makeRankReport(1, 2, []float64{35000, 34000, 33700, 33660, 33920}, 158000, 488<<20, 77.5)
	r1.Temporal.IdlePct = 22.5
	r1.Idle.HostWaitPct = 17.6

	cr := AnalyzeReports("fsdp-host-starve-repro", []RankInput{
		{Rank: 0, Report: r0},
		{Rank: 1, Report: r1},
	})
	if cr.Straggler.Type != StragglerHost || cr.Straggler.PrimaryStragglerRank != 0 {
		t.Fatalf("Bug #1: expected HOST_STRAGGLER on Rank 0, got %+v", cr.Straggler)
	}
	if cr.Straggler.SlowestStepSharePct != 0 {
		t.Fatalf("Bug #1: expected SlowestStepSharePct=0 for HOST_STRAGGLER, got %.1f", cr.Straggler.SlowestStepSharePct)
	}
	if !cr.Straggler.InverseCommConfirmed {
		t.Fatalf("Bug #1: expected InverseCommConfirmed=true on host straggler")
	}
	if !cr.Ranks[0].IsPrimaryStraggler || cr.Ranks[1].IsPrimaryStraggler {
		t.Fatalf("Bug #1: expected Rank 0 (not Rank 1) flagged IsPrimaryStraggler: R0=%v R1=%v",
			cr.Ranks[0].IsPrimaryStraggler, cr.Ranks[1].IsPrimaryStraggler)
	}
	foundHost := false
	for _, f := range cr.Findings {
		if f.ID == "cluster_persistent_straggler" {
			t.Fatalf("Bug #1: falsely emitted compute cluster_persistent_straggler: %+v", f)
		}
		if f.ID == "cluster_host_straggler" {
			foundHost = true
			if strings.Contains(f.Summary, "1 ranks") || !strings.Contains(f.Summary, "1 other rank") {
				t.Fatalf("Bug #5: expected singular '1 other rank' in summary, got %q", f.Summary)
			}
		}
	}
	if !foundHost {
		t.Fatalf("Bug #1: expected cluster_host_straggler finding, got %+v", cr.Findings)
	}

	// Verify singular/plural helper directly.
	if got := otherRanksPhrase(1); got != "1 other rank" {
		t.Fatalf("otherRanksPhrase(1) = %q, want '1 other rank'", got)
	}
	if got := otherRanksPhrase(3); got != "all other 3 ranks" {
		t.Fatalf("otherRanksPhrase(3) = %q, want 'all other 3 ranks'", got)
	}
}

func TestReal2xT4DDPStragglerAndFSDPCluster(t *testing.T) {
	// 1. Real 2x Tesla T4 DDP Straggler (Rank 1 +24.7 ms/step extra compute, real NCCL AllReduce).
	ddpDir := filepath.Join("..", "..", "testdata", "real", "ddp_straggler")
	crDDP, err := LoadAndAnalyze([]string{ddpDir}, DefaultOptions())
	if err != nil {
		t.Fatalf("LoadAndAnalyze(ddp_straggler): %v", err)
	}
	if crDDP.WorldSize != 2 || crDDP.Backend != "nccl" {
		t.Fatalf("ddp_straggler: world=%d backend=%q, want 2/nccl", crDDP.WorldSize, crDDP.Backend)
	}
	if crDDP.Straggler.Type != StragglerPersistent || crDDP.Straggler.PrimaryStragglerRank != 1 {
		t.Fatalf("ddp_straggler: expected PERSISTENT_STRAGGLER on Rank 1, got %+v", crDDP.Straggler)
	}
	if !crDDP.Straggler.InverseCommConfirmed || crDDP.Straggler.SlowestStepSharePct != 100.0 {
		t.Fatalf("ddp_straggler: expected InverseCommConfirmed=true & 100%% share, got %+v", crDDP.Straggler)
	}
	if crDDP.Imbalance.ComputeSkewPct < 30.0 || crDDP.Imbalance.TotalWastedBarrierWaitUs < 100000.0 {
		t.Fatalf("ddp_straggler: unexpected imbalance: %+v", crDDP.Imbalance)
	}
	if len(crDDP.Collectives) == 0 || crDDP.Collectives[0].Family != "AllReduce" {
		t.Fatalf("ddp_straggler: expected NCCL AllReduce collective, got %+v", crDDP.Collectives)
	}
	foundDDPCrit := false
	for _, f := range crDDP.Findings {
		if f.ID == "cluster_persistent_straggler" && f.Severity == analyze.SeverityCritical {
			foundDDPCrit = true
			if strings.Contains(f.Summary, "1 ranks") {
				t.Fatalf("ddp_straggler: plural grammar bug in summary: %q", f.Summary)
			}
		}
	}
	if !foundDDPCrit {
		t.Fatalf("ddp_straggler: expected CRITICAL cluster_persistent_straggler finding, got %+v", crDDP.Findings)
	}

	// 2. Real 2x Tesla T4 FSDP Balanced (FULL_SHARD: AllGather + ReduceScatter + AllReduce, uniform 487.6 MiB VRAM,
	//    Rank 0 host-starved forcing Rank 1 to wait 62.94 ms at NCCL barriers).
	fsdpDir := filepath.Join("..", "..", "testdata", "real", "fsdp_balanced")
	crFSDP, err := LoadAndAnalyze([]string{fsdpDir}, DefaultOptions())
	if err != nil {
		t.Fatalf("LoadAndAnalyze(fsdp_balanced): %v", err)
	}
	if crFSDP.WorldSize != 2 || crFSDP.Backend != "nccl" {
		t.Fatalf("fsdp_balanced: world=%d backend=%q, want 2/nccl", crFSDP.WorldSize, crFSDP.Backend)
	}
	if crFSDP.Straggler.Type == StragglerPersistent {
		t.Fatalf("fsdp_balanced: Bug #1 regression — false compute PERSISTENT_STRAGGLER: %+v", crFSDP.Straggler)
	}
	if crFSDP.Straggler.Type != StragglerHost || crFSDP.Straggler.PrimaryStragglerRank != 0 || !crFSDP.Straggler.InverseCommConfirmed {
		t.Fatalf("fsdp_balanced: expected HOST_STRAGGLER on Rank 0 with InverseCommConfirmed, got %+v", crFSDP.Straggler)
	}
	if crFSDP.Straggler.SlowestStepSharePct != 0 {
		t.Fatalf("fsdp_balanced: expected SlowestStepSharePct=0 for HOST_STRAGGLER, got %.1f", crFSDP.Straggler.SlowestStepSharePct)
	}
	if crFSDP.Imbalance.PeakVRAMSpreadBytes != 0 {
		t.Fatalf("fsdp_balanced: expected uniform FSDP PeakVRAMSpreadBytes=0, got %d", crFSDP.Imbalance.PeakVRAMSpreadBytes)
	}
	families := make(map[string]bool)
	for _, c := range crFSDP.Collectives {
		families[c.Family] = true
	}
	for _, want := range []string{"AllGather", "ReduceScatter", "AllReduce"} {
		if !families[want] {
			t.Fatalf("fsdp_balanced: missing NCCL collective family %q (got %+v)", want, crFSDP.Collectives)
		}
	}

	// 3. 5-iteration byte-for-byte JSON determinism on real multi-rank ClusterReports
	// (>99.9% detection probability on map iteration nondeterminism while keeping -race CI fast).
	var firstDDP, firstFSDP []byte
	for i := 0; i < 5; i++ {
		c1, err := LoadAndAnalyze([]string{ddpDir}, DefaultOptions())
		if err != nil {
			t.Fatal(err)
		}
		b1, err := json.Marshal(c1)
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			firstDDP = b1
		} else if !bytes.Equal(b1, firstDDP) {
			t.Fatalf("ddp_straggler cluster iter %d: non-deterministic JSON output", i)
		}

		c2, err := LoadAndAnalyze([]string{fsdpDir}, DefaultOptions())
		if err != nil {
			t.Fatal(err)
		}
		b2, err := json.Marshal(c2)
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			firstFSDP = b2
		} else if !bytes.Equal(b2, firstFSDP) {
			t.Fatalf("fsdp_balanced cluster iter %d: non-deterministic JSON output", i)
		}
	}
}
