package cluster

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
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
