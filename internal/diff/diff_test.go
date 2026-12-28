package diff

import (
	"math"
	"strings"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
)

func TestCompareBaselineVsRegressedCandidate(t *testing.T) {
	baseJSON := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":1000,"dur":1000},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":1010,"dur":200},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1020,"dur":10,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"gemm_fast","pid":0,"tid":7,"ts":1040,"dur":800,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1050,"dur":10,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"ncclAllReduce","pid":0,"tid":8,"ts":1080,"dur":400,"args":{"correlation":2,"device":0,"stream":8}}
	]}`

	// Candidate: gemm_fast slows down to 1000us, sync stall added (600us), ncclAllReduce no longer overlaps.
	candJSON := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":1000,"dur":2500},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":1010,"dur":200},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1020,"dur":10,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"gemm_fast","pid":0,"tid":7,"ts":1040,"dur":1000,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cpu_op","name":"aten::item","pid":1,"tid":1,"ts":2020,"dur":620},
		{"ph":"X","cat":"cuda_runtime","name":"cudaStreamSynchronize","pid":1,"tid":1,"ts":2030,"dur":600,"args":{"correlation":9}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":2635,"dur":10,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"ncclAllReduce","pid":0,"tid":8,"ts":2650,"dur":400,"args":{"correlation":2,"device":0,"stream":8}}
	]}`

	bTr, err := parser.ParseReader(strings.NewReader(baseJSON))
	if err != nil {
		t.Fatal(err)
	}
	cTr, err := parser.ParseReader(strings.NewReader(candJSON))
	if err != nil {
		t.Fatal(err)
	}
	bRep := analyze.Analyze(bTr, analyze.DefaultOptions())
	cRep := analyze.Analyze(cTr, analyze.DefaultOptions())

	dr := Compare(bRep, cRep, DefaultOptions())

	if dr.Executive.GPUWindowDeltaPct <= 100.0 {
		t.Fatalf("expected >100%% GPU window regression, got %.2f%%", dr.Executive.GPUWindowDeltaPct)
	}
	if dr.Executive.SpeedupFactor >= 0.5 {
		t.Fatalf("expected speedup < 0.5x, got %.2fx", dr.Executive.SpeedupFactor)
	}
	if math.Abs(dr.Executive.CommOverlapDeltaPP-(-100.0)) > 1e-6 {
		t.Fatalf("expected comm overlap delta -100 pp, got %.2f", dr.Executive.CommOverlapDeltaPP)
	}
	if len(dr.Kernels) != 2 {
		t.Fatalf("expected 2 kernel diffs, got %d", len(dr.Kernels))
	}
	var foundGemm bool
	for _, k := range dr.Kernels {
		if k.Name == "gemm_fast" {
			foundGemm = true
			if k.Status != StatusRegressed || math.Abs(k.DeltaTotalPct-25.0) > 1e-6 {
				t.Fatalf("unexpected gemm_fast diff: %+v", k)
			}
		}
	}
	if !foundGemm {
		t.Fatal("gemm_fast missing from kernel diffs")
	}
	if dr.DiffCallTree == nil || len(dr.DiffCallTree.Children) == 0 {
		t.Fatal("expected merged diff call tree")
	}
	if len(dr.Findings) == 0 {
		t.Fatal("expected diff findings")
	}
}

func TestKernelNameNormalizationAndNoiseFloors(t *testing.T) {
	// P2-2: Triton/Inductor numeric/hash suffixes and hex pointer addresses should normalize
	// so semantically identical kernels match across traces instead of false added/removed churn.
	if got := NormalizeKernelName("triton_poi_fused_add_mul_12"); got != "triton_poi_fused_add_mul" {
		t.Fatalf("NormalizeKernelName triton = %q", got)
	}
	if got := NormalizeKernelName("triton_red_fused_sum_0_1a2b3c4d"); got != "triton_red_fused_sum" {
		t.Fatalf("NormalizeKernelName triton hash = %q", got)
	}
	if got := NormalizeKernelName("kernel_ptr_0x7f8a12340000_deadbeef99"); got != "kernel_ptr_0xADDR" {
		t.Fatalf("NormalizeKernelName ptr+hash = %q", got)
	}
	// Meaningful GEMM dimensions (including tiles ending in 0xNNNN like 1280x1024, 1280x4096, 640x1024!) must NOT be corrupted!
	if got := NormalizeKernelName("ampere_sgemm_128x64_nn"); got != "ampere_sgemm_128x64_nn" {
		t.Fatalf("NormalizeKernelName altered GEMM dims: %q", got)
	}
	// P0-2 Repro: 1280x1024 and 1280x4096 must NEVER collapse to 1280xADDR!
	if got := NormalizeKernelName("cutlass_gemm_1280x1024_tn"); got != "cutlass_gemm_1280x1024_tn" {
		t.Fatalf("P0-2: 1280x1024 corrupted to %q", got)
	}
	if got := NormalizeKernelName("cutlass_gemm_1280x4096_tn"); got != "cutlass_gemm_1280x4096_tn" {
		t.Fatalf("P0-2: 1280x4096 corrupted to %q", got)
	}
	if got := NormalizeKernelName("sdpa_640x1024_fp16"); got != "sdpa_640x1024_fp16" {
		t.Fatalf("P0-2: 640x1024 corrupted to %q", got)
	}
	// P2-4: Uppercase hex suffixes, Inductor specialization suffixes, and non-_fused_ Triton templates.
	if got := NormalizeKernelName("triton_poi_fused_add_0__0d1d"); got != "triton_poi_fused_add" {
		t.Fatalf("P2-4: Inductor specialization suffix not stripped: %q", got)
	}
	if got := NormalizeKernelName("triton_mm_0"); got != "triton_mm" {
		t.Fatalf("P2-4: non-fused triton suffix not stripped: %q", got)
	}
	if got := NormalizeKernelName("custom_kernel_DEADBEEF12"); got != "custom_kernel" {
		t.Fatalf("P2-4: uppercase hex hash suffix not stripped: %q", got)
	}

	baseRep := &analyze.Report{
		TraceName:   "base",
		GPUWindowUs: 10000,
		Idle:        analyze.IdleBreakdown{SyncStallUs: 1.0}, // 0.001 ms
		Kernels: []analyze.KernelStat{
			{Name: "triton_poi_fused_gelu_0", Class: "compute", Calls: 10, TotalUs: 1000, MeanUs: 100},
		},
	}
	candRep := &analyze.Report{
		TraceName:   "cand",
		GPUWindowUs: 10500,
		Idle:        analyze.IdleBreakdown{SyncStallUs: 2.0, HostWaitPct: 2.5}, // 0.002 ms sync (noise), new host wait
		Kernels: []analyze.KernelStat{
			{Name: "triton_poi_fused_gelu_42", Class: "compute", Calls: 10, TotalUs: 1500, MeanUs: 150},
		},
	}

	dr := Compare(baseRep, candRep, DefaultOptions())
	if !dr.KernelsNormalized {
		t.Fatalf("expected KernelsNormalized=true")
	}
	if len(dr.Kernels) != 1 || dr.Kernels[0].Name != "triton_poi_fused_gelu" || dr.Kernels[0].Status != StatusRegressed {
		t.Fatalf("expected normalized matched regressed triton kernel, got %+v", dr.Kernels)
	}

	// Verify opt-out (--no-normalize-kernels) keeps them distinct.
	rawOpts := DefaultOptions()
	rawOpts.NormalizeKernels = false
	drRaw := Compare(baseRep, candRep, rawOpts)
	if len(drRaw.Kernels) != 2 {
		t.Fatalf("expected 2 unnormalized kernels (added+removed), got %d", len(drRaw.Kernels))
	}

	// P1-10: Sync stall 0.001ms -> 0.002ms must remain "neutral" (absolute noise floor 0.05ms),
	// and HostWait 0% -> 2.5% must set DeltaPctNA=true instead of fake +100%.
	for _, k := range dr.Executive.KPIs {
		if k.ID == "sync_stall" && k.Status != "neutral" {
			t.Errorf("tiny sync delta 0.001->0.002ms should be neutral, got %q", k.Status)
		}
		if k.ID == "host_wait" && !k.DeltaPctNA {
			t.Errorf("host_wait 0->2.5%% should set DeltaPctNA=true, got %+v", k)
		}
	}

	// Wave 5B P0-3: Precision/dtype suffixes MUST NOT be stripped by reTrailingHexHash!
	dtypeCases := []string{
		"cutlass_gemm_f16f16f32",
		"cutlass_gemm_f32f32f32",
		"custom_attn_bf16bf16",
		"custom_attn_bf16f32bf16",
		"fp8_gemm_e4m3e4m3",
		"fp8_gemm_e5m2e4m3",
	}
	for _, name := range dtypeCases {
		if got := NormalizeKernelName(name); got != name {
			t.Errorf("P0-3: NormalizeKernelName(%q) = %q, must preserve dtype suffix", name, got)
		}
	}
	// Verify FP16->FP32 regression does NOT collapse into unchanged during Compare.
	bPrec := &analyze.Report{
		TraceName:   "fp16",
		GPUWindowUs: 1000,
		Kernels:     []analyze.KernelStat{{Name: "cutlass_gemm_f16f16f32", Class: "compute", Calls: 1, TotalUs: 1000}},
	}
	cPrec := &analyze.Report{
		TraceName:   "fp32",
		GPUWindowUs: 1000,
		Kernels:     []analyze.KernelStat{{Name: "cutlass_gemm_f32f32f32", Class: "compute", Calls: 1, TotalUs: 1000}},
	}
	drPrec := Compare(bPrec, cPrec, DefaultOptions())
	if len(drPrec.Kernels) != 2 {
		t.Fatalf("P0-3: FP16 and FP32 kernels collapsed into %d entry: %+v", len(drPrec.Kernels), drPrec.Kernels)
	}
}
