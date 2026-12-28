package analyze_test

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
)

func loadRealTrace(t *testing.T, filename string) *analyze.Report {
	t.Helper()
	path := filepath.Join("..", "..", "testdata", "real", filename)
	tr, err := parser.ParseFile(path)
	if err != nil {
		t.Fatalf("ParseFile(%s): %v", filename, err)
	}
	if !tr.Stats.Gzipped {
		t.Errorf("%s: expected gzipped=true", filename)
	}
	if tr.Stats.TruncatedTail {
		t.Errorf("%s: unexpected truncated tail warnings: %v", filename, tr.Stats.Warnings)
	}
	if len(tr.Flows) == 0 {
		t.Errorf("%s: expected real PyTorch ac2g flow events to be parsed", filename)
	}
	return analyze.Analyze(tr, analyze.DefaultOptions())
}

func TestRealT4PyTorchTracesAndHTAParity(t *testing.T) {
	base := loadRealTrace(t, "real_baseline.pt.trace.json.gz")
	syncLeak := loadRealTrace(t, "real_sync_leak.pt.trace.json.gz")
	unfused := loadRealTrace(t, "real_unfused_ops.pt.trace.json.gz")
	hostStarve := loadRealTrace(t, "real_host_starve.pt.trace.json.gz")

	// 1. Real Tesla T4 device metadata & ProfilerStep#* extraction.
	if len(base.DeviceProps) == 0 || base.DeviceProps[0].Name != "Tesla T4" {
		t.Fatalf("expected Tesla T4 device property, got %+v", base.DeviceProps)
	}
	if !base.Steps.HasSteps || base.Steps.StepCount != 3 {
		t.Fatalf("expected 3 ProfilerStep#* entries in real_baseline, got %+v", base.Steps)
	}
	if base.Steps.MeanStepUs <= 30000 {
		t.Fatalf("unexpected mean step duration: %.2f us", base.Steps.MeanStepUs)
	}

	// 2. Exclusive sweep-line breakdown sums strictly to 100% on real traces.
	for name, r := range map[string]*analyze.Report{
		"baseline":    base,
		"sync_leak":   syncLeak,
		"unfused_ops": unfused,
		"host_starve": hostStarve,
	} {
		tb := r.Temporal
		sum := tb.ComputePct + tb.NonOverlappedCommPct + tb.NonOverlappedMemPct + tb.NonOverlappedOtherPct + tb.IdlePct
		if math.Abs(sum-100.0) > 1e-6 {
			t.Errorf("%s: exclusive temporal percentages sum to %.6f, want 100.0", name, sum)
		}
		if !r.Memory.HasMemoryEvents || r.Memory.PeakAllocatedBytes < 500*1024*1024 {
			t.Errorf("%s: expected real GPU VRAM peak > 500 MiB, got %d", name, r.Memory.PeakAllocatedBytes)
		}
		if r.Memory.PeakOp == "" {
			t.Errorf("%s: expected PeakOp attribution on real PyTorch trace", name)
		}
	}

	// 3. Clean baseline must NOT emit false-positive CRITICAL/WARN sync_stall findings.
	for _, f := range base.Findings {
		if f.ID == "sync_stall" && (f.Severity == analyze.SeverityWarn || f.Severity == analyze.SeverityCritical) {
			t.Errorf("clean real_baseline emitted false-positive sync_stall %s: %s", f.Severity, f.Metric)
		}
	}

	// 4. Real Meta HTA parity checks (verified on Colab T4 with HolisticTraceAnalysis):
	//    - real_baseline: HTA compute=94.96%, idle=3.97%
	//    - real_host_starve: HTA compute=60.38%, idle=38.77%, host_wait share=96%, kernel_wait share=4%
	if base.Temporal.ComputePct < 93.0 || base.Temporal.ComputePct > 98.0 {
		t.Errorf("real_baseline ComputePct = %.2f%%, expected ~95-96%%", base.Temporal.ComputePct)
	}
	if hostStarve.Temporal.IdlePct < 30.0 {
		t.Errorf("real_host_starve IdlePct = %.2f%%, expected >= 30%%", hostStarve.Temporal.IdlePct)
	}
	if hostStarve.Idle.HostWaitShare < 85.0 {
		t.Errorf("real_host_starve HostWaitShare = %.2f%%, expected >= 85%% (HTA=96%%)", hostStarve.Idle.HostWaitShare)
	}

	// 5. Pathology discrimination across real traces:
	//    - sync_leak has >2x idle % and 4x more sync calls than baseline.
	if syncLeak.Temporal.IdlePct <= base.Temporal.IdlePct+2.0 {
		t.Errorf("real_sync_leak IdlePct=%.2f%% did not clearly exceed baseline %.2f%%", syncLeak.Temporal.IdlePct, base.Temporal.IdlePct)
	}
	if syncLeak.CorrelateStats.TotalSyncEvents <= base.CorrelateStats.TotalSyncEvents*2 {
		t.Errorf("real_sync_leak sync calls=%d vs baseline=%d", syncLeak.CorrelateStats.TotalSyncEvents, base.CorrelateStats.TotalSyncEvents)
	}
	//    - unfused_ops launches significantly more kernels than baseline.
	if unfused.SmallKernels.TotalKernels <= base.SmallKernels.TotalKernels+300 {
		t.Errorf("real_unfused_ops kernels=%d vs baseline=%d", unfused.SmallKernels.TotalKernels, base.SmallKernels.TotalKernels)
	}

	// 6. Semantic TraceDiff on real baseline vs real host_starve & real sync_leak.
	drStarve := diff.Compare(base, hostStarve, diff.DefaultOptions())
	if !drStarve.Steps.HasSteps || drStarve.Executive.IdlePctDeltaPP < 25.0 {
		t.Errorf("expected >25 pp idle jump in baseline->host_starve diff, got %.2f pp", drStarve.Executive.IdlePctDeltaPP)
	}
	drSync := diff.Compare(base, syncLeak, diff.DefaultOptions())
	if drSync.Executive.IdlePctDeltaPP < 2.0 {
		t.Errorf("expected >2 pp idle jump in baseline->sync_leak diff, got %.2f pp", drSync.Executive.IdlePctDeltaPP)
	}

	// 7. Hardware Roofline Engine verification on real Tesla T4 Transformer trace!
	if !base.Roofline.HasRoofline || base.Roofline.AnalyzedKernels < 5 {
		t.Fatalf("expected Roofline analysis with >=5 kernels on real_baseline, got %+v", base.Roofline)
	}
	if base.Roofline.GPU.PeakFP16TFLOPS != 65.0 || base.Roofline.GPU.PeakHBMBandwidthGBs != 300.0 {
		t.Errorf("expected Tesla T4 roofline spec (65 TFLOPS, 300 GB/s), got %+v", base.Roofline.GPU)
	}
	if base.Roofline.ComputeBoundCount == 0 || base.Roofline.MemoryBoundCount == 0 {
		t.Errorf("expected both compute-bound (GEMM/FMHA) and memory-bound (LayerNorm/elementwise) kernels on real_baseline, got compute=%d mem=%d",
			base.Roofline.ComputeBoundCount, base.Roofline.MemoryBoundCount)
	}
	if base.Roofline.WeightedTFLOPS <= 5.0 || base.Roofline.WeightedTFLOPS > 80.0 {
		t.Errorf("unexpected real T4 weighted TFLOPS: %.2f", base.Roofline.WeightedTFLOPS)
	}
	t.Logf("Real T4 Roofline: %d kernels (%d compute-bound, %d memory-bound), weighted=%.2f TFLOPS (%.1f%% MFU), mean AI=%.1f F/B",
		base.Roofline.AnalyzedKernels, base.Roofline.ComputeBoundCount, base.Roofline.MemoryBoundCount,
		base.Roofline.WeightedTFLOPS, base.Roofline.WeightedMFUPct, base.Roofline.MeanIntensity)
	for i := 0; i < len(base.Roofline.Points) && i < 6; i++ {
		p := base.Roofline.Points[i]
		t.Logf("  Roofline[%d]: %s (%s, %s) -> %.2f TFLOPS (%.1f%% MFU), AI=%.1f F/B, %.1f GB/s [%s]",
			i, p.KernelName[:min(42, len(p.KernelName))], p.OwnerOp, p.Precision, p.AchievedTFLOPS, p.HardwareMFUPct, p.ArithmeticIntensity, p.AchievedBandwidthGBs, p.Bound)
	}
}

func TestRealT4ClipToStepsHTAParity(t *testing.T) {
	// P2-1: Verify --clip-to-steps aligns GPU temporal breakdown tightly with Meta HTA ground truth
	// measured on Colab T4 (HTA ground truth: baseline compute=94.96% idle=3.97%; host_starve compute=60.38% idle=38.77%).
	cases := []struct {
		file       string
		htaCompPct float64
		htaIdlePct float64
	}{
		{"real_baseline.pt.trace.json.gz", 94.96, 3.97},
		{"real_sync_leak.pt.trace.json.gz", 91.40, 7.40},
		{"real_unfused_ops.pt.trace.json.gz", 95.00, 4.00},
		{"real_host_starve.pt.trace.json.gz", 60.38, 38.77},
	}

	for _, tc := range cases {
		path := filepath.Join("..", "..", "testdata", "real", tc.file)
		tr, err := parser.ParseFile(path)
		if err != nil {
			t.Fatalf("ParseFile(%s): %v", tc.file, err)
		}
		fullRep := analyze.Analyze(tr, analyze.DefaultOptions())
		clipOpts := analyze.DefaultOptions()
		clipOpts.ClipToSteps = true
		clipRep := analyze.Analyze(tr, clipOpts)

		if !clipRep.ClippedToSteps {
			t.Fatalf("%s: expected ClippedToSteps=true", tc.file)
		}
		tb := clipRep.Temporal
		sum := tb.ComputePct + tb.NonOverlappedCommPct + tb.NonOverlappedMemPct + tb.NonOverlappedOtherPct + tb.IdlePct
		if math.Abs(sum-100.0) > 1e-6 {
			t.Errorf("%s (--clip-to-steps): exclusive pct sum = %.6f, want 100.0", tc.file, sum)
		}
		t.Logf("%s | full: comp=%.2f%% idle=%.2f%% | clip-to-steps: comp=%.2f%% idle=%.2f%% | Meta HTA: comp=%.2f%% idle=%.2f%% | delta_clip: comp=%+.2fpp idle=%+.2fpp",
			tc.file,
			fullRep.Temporal.ComputePct, fullRep.Temporal.IdlePct,
			clipRep.Temporal.ComputePct, clipRep.Temporal.IdlePct,
			tc.htaCompPct, tc.htaIdlePct,
			clipRep.Temporal.ComputePct-tc.htaCompPct,
			clipRep.Temporal.IdlePct-tc.htaIdlePct,
		)
		if math.Abs(clipRep.Temporal.IdlePct-tc.htaIdlePct) > 2.5 {
			t.Errorf("%s (--clip-to-steps): IdlePct=%.2f%% drifted >2.5pp from Meta HTA %.2f%%", tc.file, clipRep.Temporal.IdlePct, tc.htaIdlePct)
		}
	}

	// Verify --skip-warmup-steps=1 reduces 3 steps to 2 steps cleanly.
	path := filepath.Join("..", "..", "testdata", "real", "real_baseline.pt.trace.json.gz")
	tr, err := parser.ParseFile(path)
	if err != nil {
		t.Fatal(err)
	}
	opts := analyze.DefaultOptions()
	opts.ClipToSteps = true
	opts.SkipWarmupSteps = 1
	rep := analyze.Analyze(tr, opts)
	if rep.Steps.StepCount != 2 || rep.SkippedWarmupSteps != 1 {
		t.Fatalf("expected 2 steps with SkippedWarmupSteps=1, got count=%d skipped=%d", rep.Steps.StepCount, rep.SkippedWarmupSteps)
	}
}

func TestRealT4TorchCompileTritonAndCUDAGraphTraces(t *testing.T) {
	// 1. Real PyTorch 2.14.1+cu130 torch.compile (Inductor/Triton) on Tesla T4.
	tritonRep := loadRealTrace(t, "real_compiled_triton.pt.trace.json.gz")
	if len(tritonRep.DeviceProps) == 0 || tritonRep.DeviceProps[0].Name != "Tesla T4" {
		t.Fatalf("real_compiled_triton: expected Tesla T4 deviceProperties, got %+v", tritonRep.DeviceProps)
	}
	tritonKernelCount := 0
	normalizedChanged := 0
	for _, k := range tritonRep.Kernels {
		if len(k.Name) >= 7 && k.Name[:7] == "triton_" {
			tritonKernelCount++
			if diff.NormalizeKernelName(k.Name) != k.Name {
				normalizedChanged++
			}
		}
	}
	if tritonKernelCount < 5 || normalizedChanged < 5 {
		t.Fatalf("real_compiled_triton: expected >=5 Triton kernels with suffix normalization, got triton=%d normalized=%d", tritonKernelCount, normalizedChanged)
	}
	if !tritonRep.Roofline.HasRoofline || tritonRep.Roofline.AnalyzedKernels < 3 {
		t.Fatalf("real_compiled_triton: expected Roofline points on real compiled T4 trace, got %+v", tritonRep.Roofline)
	}
	tbT := tritonRep.Temporal
	sumT := tbT.ComputePct + tbT.NonOverlappedCommPct + tbT.NonOverlappedMemPct + tbT.NonOverlappedOtherPct + tbT.IdlePct
	if math.Abs(sumT-100.0) > 1e-6 {
		t.Errorf("real_compiled_triton: exclusive temporal pct sum = %.6f, want 100.0", sumT)
	}
	t.Logf("Real T4 torch.compile (Triton): %d unique Triton kernels (%d normalized), Active=%.1f%%, Correlated=%d/%d, Roofline=%d kernels (%.2f TFLOPS, %.1f%% MFU)",
		tritonKernelCount, normalizedChanged, tritonRep.Temporal.ActiveGPUPct,
		tritonRep.CorrelateStats.CorrelatedGPUEvents, tritonRep.CorrelateStats.TotalGPUEvents,
		tritonRep.Roofline.AnalyzedKernels, tritonRep.Roofline.WeightedTFLOPS, tritonRep.Roofline.WeightedMFUPct)
	for i := 0; i < len(tritonRep.Roofline.Points) && i < 5; i++ {
		p := tritonRep.Roofline.Points[i]
		t.Logf("  Triton Roofline[%d]: %s (%s, %s) -> %.2f TFLOPS (%.1f%% MFU), AI=%.1f F/B [%s]",
			i, p.KernelName[:min(42, len(p.KernelName))], p.OwnerOp, p.Precision, p.AchievedTFLOPS, p.HardwareMFUPct, p.ArithmeticIntensity, p.Bound)
	}

	// 2. Real PyTorch 2.14.1+cu130 torch.cuda.CUDAGraph capture+replay on Tesla T4.
	graphPath := filepath.Join("..", "..", "testdata", "real", "real_cuda_graph.pt.trace.json.gz")
	graphTr, err := parser.ParseFile(graphPath)
	if err != nil {
		t.Fatalf("ParseFile(real_cuda_graph): %v", err)
	}
	graphRep := analyze.Analyze(graphTr, analyze.DefaultOptions())
	if graphRep.SmallKernels.TotalKernels < 300 {
		t.Fatalf("real_cuda_graph: expected >=300 replayed GPU kernels, got %d", graphRep.SmallKernels.TotalKernels)
	}
	if graphRep.CorrelateStats.CorrelatedGPUEvents < 300 {
		t.Fatalf("real_cuda_graph: expected >=300 GPU kernels correlated via cudaGraphLaunch, got %d/%d",
			graphRep.CorrelateStats.CorrelatedGPUEvents, graphRep.CorrelateStats.TotalGPUEvents)
	}
	if graphRep.CorrelateStats.AttributedGPUEvents < 300 {
		t.Fatalf("real_cuda_graph: expected >=300 GPU kernels attributed to cuda_graph_step via cudaGraphLaunch, got %d",
			graphRep.CorrelateStats.AttributedGPUEvents)
	}
	foundGraphStepOp := false
	for _, op := range graphRep.CPUOps {
		if op.Name == "cuda_graph_step" && op.GPUKernelCount >= 300 {
			foundGraphStepOp = true
			break
		}
	}
	if !foundGraphStepOp {
		t.Fatalf("real_cuda_graph: expected cuda_graph_step CPU op to own >=300 GPU kernels via cudaGraphLaunch, got %+v", graphRep.CPUOps)
	}
	tb := graphRep.Temporal
	sum := tb.ComputePct + tb.NonOverlappedCommPct + tb.NonOverlappedMemPct + tb.NonOverlappedOtherPct + tb.IdlePct
	if math.Abs(sum-100.0) > 1e-6 {
		t.Errorf("real_cuda_graph: exclusive temporal pct sum = %.6f, want 100.0", sum)
	}
	t.Logf("Real T4 CUDAGraph: %d kernels, Correlated=%d/%d, Attributed=%d, Active=%.1f%%, Idle=%.1f%%, LaunchRatio=%.3fx",
		graphRep.SmallKernels.TotalKernels, graphRep.CorrelateStats.CorrelatedGPUEvents,
		graphRep.CorrelateStats.TotalGPUEvents, graphRep.CorrelateStats.AttributedGPUEvents,
		graphRep.Temporal.ActiveGPUPct, graphRep.Temporal.IdlePct, graphRep.SmallKernels.LaunchOverheadRatio)
}
