package analyze

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

func TestSweepLineExactUnionOverlapAndSubtract(t *testing.T) {
	// Stream 7 compute: [0, 100], [150, 250] => 200us
	// Stream 8 comm:    [50, 180]            => 130us
	// Overlap(comm, compute) = [50, 100] (50) + [150, 180] (30) = 80us => 61.538%
	// Active union = [0, 250] => 250us, Idle = 0us!
	comp := MergeIntervals([]Interval{{0, 100}, {150, 250}, {10, 50}})
	comm := MergeIntervals([]Interval{{50, 180}})
	all := UnionTwo(comp, comm)

	if got := TotalDuration(comp); math.Abs(got-200) > 1e-9 {
		t.Fatalf("comp duration = %v, want 200", got)
	}
	if got := TotalDuration(comm); math.Abs(got-130) > 1e-9 {
		t.Fatalf("comm duration = %v, want 130", got)
	}
	if got := IntersectDuration(comm, comp); math.Abs(got-80) > 1e-9 {
		t.Fatalf("overlap = %v, want 80", got)
	}
	if got := TotalDuration(all); math.Abs(got-250) > 1e-9 {
		t.Fatalf("all union = %v, want 250", got)
	}
	nonOv := SubtractIntervals(comm, comp)
	if got := TotalDuration(nonOv); math.Abs(got-50) > 1e-9 {
		t.Fatalf("non-overlapped comm = %v, want 50", got)
	}
}

func TestAnalyzeEndToEndHTABreakdownAndDiagnostics(t *testing.T) {
	// Scenario:
	// - Compute kernel 1: [1000, 1200] (200us)
	// - Comm kernel:      [1100, 1300] (200us) -> 100us overlapped with compute, 100us exposed (50% overlap!)
	// - Sync stall:       cudaStreamSynchronize [1250, 1600] inside aten::item -> GPU idle gap [1300, 1650] (350us)
	// - Compute kernel 2: [1650, 1800] (150us)
	// - Kernel wait gap:  [1800, 1815] (15us <= 30us)
	// - Compute kernel 3: [1815, 1900] (85us)
	// - Host wait gap:    [1900, 2400] (500us > 30us, next kernel launched at 2380)
	// - Compute kernel 4: [2400, 2500] (100us)
	// Total GPU window = [1000, 2500] = 1500us.
	// Active = 300 ([1000,1300]) + 150 ([1650,1800]) + 85 ([1815,1900]) + 100 ([2400,2500]) = 635us.
	// Idle   = 350 (sync) + 15 (kernel wait) + 500 (host wait) = 865us.
	// Check: 635 + 865 = 1500us!
	raw := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":950,"dur":1600},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":970,"dur":100,"args":{"External id":1}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":980,"dur":10,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"gemm_k","pid":0,"tid":7,"ts":1000,"dur":200,"args":{"correlation":1,"device":0,"stream":7}},

		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1080,"dur":10,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"ncclDevKernel_AllReduce","pid":0,"tid":8,"ts":1100,"dur":200,"args":{"correlation":2,"device":0,"stream":8}},

		{"ph":"X","cat":"cpu_op","name":"aten::item","pid":1,"tid":1,"ts":1240,"dur":370,"args":{"External id":2}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaStreamSynchronize","pid":1,"tid":1,"ts":1250,"dur":350,"args":{"correlation":3}},

		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1630,"dur":10,"args":{"correlation":4}},
		{"ph":"X","cat":"kernel","name":"gemm_k","pid":0,"tid":7,"ts":1650,"dur":150,"args":{"correlation":4,"device":0,"stream":7}},

		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1790,"dur":10,"args":{"correlation":5}},
		{"ph":"X","cat":"kernel","name":"relu_k","pid":0,"tid":7,"ts":1815,"dur":85,"args":{"correlation":5,"device":0,"stream":7}},

		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":2380,"dur":10,"args":{"correlation":6}},
		{"ph":"X","cat":"kernel","name":"relu_k","pid":0,"tid":7,"ts":2400,"dur":100,"args":{"correlation":6,"device":0,"stream":7}},

		{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":1000,"args":{"Device Id":0,"Device Type":1,"Bytes":104857600,"Total Allocated":524288000,"Total Reserved":1073741824}}
	]}`

	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader: %v", err)
	}
	rep := Analyze(tr, DefaultOptions())

	if math.Abs(rep.Temporal.WindowUs-1500) > 1e-6 {
		t.Fatalf("WindowUs = %v, want 1500", rep.Temporal.WindowUs)
	}
	if math.Abs(rep.Temporal.ActiveGPUUs-635) > 1e-6 {
		t.Fatalf("ActiveGPUUs = %v, want 635", rep.Temporal.ActiveGPUUs)
	}
	if math.Abs(rep.Temporal.IdleUs-865) > 1e-6 {
		t.Fatalf("IdleUs = %v, want 865", rep.Temporal.IdleUs)
	}
	if math.Abs(rep.Temporal.CommComputeOverlapPct-50.0) > 1e-6 {
		t.Fatalf("CommComputeOverlapPct = %v, want 50.0", rep.Temporal.CommComputeOverlapPct)
	}
	// Verify exclusive percentages sum strictly to 100%.
	sumPct := rep.Temporal.ComputePct + rep.Temporal.NonOverlappedCommPct + rep.Temporal.NonOverlappedMemPct + rep.Temporal.NonOverlappedOtherPct + rep.Temporal.IdlePct
	if math.Abs(sumPct-100.0) > 1e-6 {
		t.Fatalf("exclusive breakdown percentages sum to %v, want 100.0", sumPct)
	}
	if math.Abs(rep.Idle.SyncStallUs-350) > 1e-6 {
		t.Fatalf("SyncStallUs = %v, want 350", rep.Idle.SyncStallUs)
	}
	if math.Abs(rep.Idle.KernelWaitUs-15) > 1e-6 {
		t.Fatalf("KernelWaitUs = %v, want 15", rep.Idle.KernelWaitUs)
	}
	if math.Abs(rep.Idle.HostWaitUs-500) > 1e-6 {
		t.Fatalf("HostWaitUs = %v, want 500", rep.Idle.HostWaitUs)
	}
	if rep.Memory.PeakOp != "aten::mm" {
		t.Fatalf("PeakOp = %q, want aten::mm", rep.Memory.PeakOp)
	}
	if len(rep.Findings) == 0 {
		t.Fatalf("expected automated findings to fire")
	}
	// P0-10: Step SyncStallUs must match classified Report.Idle.SyncStallUs.
	if !rep.Steps.HasSteps || math.Abs(rep.Steps.Steps[0].SyncStallUs-350) > 1e-6 {
		t.Fatalf("Step[0].SyncStallUs = %v, want 350", rep.Steps.Steps[0].SyncStallUs)
	}
}

func TestMultiGPUStepsAndShareOfActivePct(t *testing.T) {
	// P0-10 & P1-1 Repro #5: 2 GPUs each 50% active over [0, 1000] during ProfilerStep#1.
	// GPU 0 active [0, 250] U [750, 1000] = 500us; GPU 1 active [250, 750] = 500us.
	// Step GPU active MUST be 50% (NOT 100%!), and kernel ShareOfActivePct MUST be 100% (NOT 200%!).
	raw := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":0,"dur":1000},
		{"ph":"X","cat":"kernel","name":"shared_gemm","pid":0,"tid":7,"ts":0,"dur":250,"args":{"device":0,"stream":7}},
		{"ph":"X","cat":"kernel","name":"shared_gemm","pid":0,"tid":7,"ts":750,"dur":250,"args":{"device":0,"stream":7}},
		{"ph":"X","cat":"kernel","name":"shared_gemm","pid":1,"tid":7,"ts":250,"dur":500,"args":{"device":1,"stream":7}}
	]}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	rep := Analyze(tr, DefaultOptions())
	if !rep.Steps.HasSteps || len(rep.Steps.Steps) != 1 {
		t.Fatalf("expected 1 step, got %+v", rep.Steps)
	}
	st := rep.Steps.Steps[0]
	if math.Abs(st.GPUActivePct-50.0) > 0.1 || math.Abs(st.IdlePct-50.0) > 0.1 {
		t.Fatalf("2-GPU step active=%.2f%% idle=%.2f%%, want 50%%/50%%", st.GPUActivePct, st.IdlePct)
	}
	if len(rep.Kernels) != 1 {
		t.Fatalf("expected 1 kernel, got %d", len(rep.Kernels))
	}
	if rep.Kernels[0].ShareOfActivePct > 100.01 {
		t.Fatalf("2-GPU ShareOfActivePct = %.2f%%, must not exceed 100%%", rep.Kernels[0].ShareOfActivePct)
	}
	if math.Abs(rep.Kernels[0].ShareOfActivePct-100.0) > 0.1 {
		t.Fatalf("2-GPU ShareOfActivePct = %.2f%%, want 100.0%%", rep.Kernels[0].ShareOfActivePct)
	}
}

func TestDeepCallTreeRollupBeyondDepth14(t *testing.T) {
	// P1-2 Repro #13: 18 nested python_function frames above aten::mm -> 400us GEMM.
	// Root CallTree.GPUUs MUST roll up the full 400us!
	var sb strings.Builder
	sb.WriteString(`{"traceEvents":[`)
	for d := 0; d < 18; d++ {
		if d > 0 {
			sb.WriteByte(',')
		}
		sb.WriteString(`{"ph":"X","cat":"python_function","name":"frame_`)
		sb.WriteString(strings.Repeat("x", d+1))
		sb.WriteString(`","pid":1,"tid":1,"ts":100,"dur":`)
		sb.WriteString(strconvItoa(1000 - d*10))
		sb.WriteByte('}')
	}
	sb.WriteString(`,{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":100,"dur":200}`)
	sb.WriteString(`,{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":110,"dur":10,"args":{"correlation":1}}`)
	sb.WriteString(`,{"ph":"X","cat":"kernel","name":"deep_gemm","pid":0,"tid":7,"ts":120,"dur":400,"args":{"correlation":1,"device":0,"stream":7}}`)
	sb.WriteString(`]}`)

	tr, err := parser.ParseReader(strings.NewReader(sb.String()))
	if err != nil {
		t.Fatal(err)
	}
	rep := Analyze(tr, DefaultOptions())
	if rep.CallTree == nil {
		t.Fatal("expected non-nil CallTree")
	}
	if math.Abs(rep.CallTree.GPUUs-400.0) > 1e-6 {
		t.Fatalf("CallTree root GPUUs = %v, want 400.0 across 18+ frame stack", rep.CallTree.GPUUs)
	}
}

func TestMemoryRunningSumFallbackAndPerDeviceIsolation(t *testing.T) {
	// P1-3 Repro #8: [memory] events with Bytes only (no Total Allocated) must compute peak via running sum.
	raw := `{"traceEvents":[
		{"ph":"X","cat":"cpu_op","name":"aten::empty","pid":1,"tid":1,"ts":90,"dur":50},
		{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":100,"args":{"Device Id":0,"Device Type":1,"Bytes":104857600}},
		{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":110,"args":{"Device Id":0,"Device Type":1,"Bytes":52428800}},
		{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":120,"args":{"Device Id":0,"Device Type":1,"Bytes":-52428800}},
		{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":105,"args":{"Device Id":1,"Device Type":1,"Bytes":10485760}},
		{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":106,"args":{"Bytes":999999999}}
	]}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	rep := Analyze(tr, DefaultOptions())
	if !rep.Memory.HasMemoryEvents {
		t.Fatal("expected HasMemoryEvents=true")
	}
	wantPeak := int64(104857600 + 52428800)
	if rep.Memory.PeakAllocatedBytes != wantPeak {
		t.Fatalf("PeakAllocatedBytes = %d, want %d", rep.Memory.PeakAllocatedBytes, wantPeak)
	}
	if !rep.Memory.UsedRunningSum {
		t.Fatalf("expected UsedRunningSum=true")
	}
	if rep.Memory.PeakDevice != 0 {
		t.Fatalf("PeakDevice = %d, want 0", rep.Memory.PeakDevice)
	}
	if len(rep.Memory.Devices) != 2 {
		t.Fatalf("expected 2 per-device memory summaries (excluding unknown CPU event), got %d", len(rep.Memory.Devices))
	}
}

func TestNegativeClockSkewKernelWaitClassification(t *testing.T) {
	// P1-5 Repro #10: Negative host/GPU clock skew (rt.ts=1060 > kernel.ts=1010) on a 10us gap
	// MUST classify as KernelWait (10us), NOT HostWait!
	raw := `{"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1050,"dur":5,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":900,"dur":100,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1060,"dur":5,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"k2","pid":0,"tid":7,"ts":1010,"dur":100,"args":{"correlation":2,"device":0,"stream":7}}
	]}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	rep := Analyze(tr, DefaultOptions())
	if math.Abs(rep.Idle.KernelWaitUs-10.0) > 1e-6 || rep.Idle.HostWaitUs != 0 {
		t.Fatalf("got KernelWaitUs=%v HostWaitUs=%v, want KernelWaitUs=10 HostWaitUs=0", rep.Idle.KernelWaitUs, rep.Idle.HostWaitUs)
	}
}

func TestHardwareOccupancyWaveQuantizationBandwidthAndCPUOnly(t *testing.T) {
	// P2-3: Occupancy, wave quantization, and memcpy bandwidth advisor.
	raw := `{
		"deviceProperties":[{
			"id":0,"name":"Tesla T4","computeMajor":7,"computeMinor":5,"numSms":40,
			"maxThreadsPerMultiprocessor":1024,"regsPerMultiprocessor":65536,
			"sharedMemPerMultiprocessor":65536,"warpSize":32
		}],
		"traceEvents":[
			{"ph":"X","cat":"kernel","name":"heavy_reg_small_grid","pid":0,"tid":7,"ts":100,"dur":5000,
			 "args":{"device":0,"stream":7,"grid":[10,1,1],"block":[128,1,1],"registers per thread":255,"shared memory":0}},
			{"ph":"X","cat":"gpu_memcpy","name":"Memcpy HtoD (Pageable)","pid":0,"tid":7,"ts":5100,"dur":3000,
			 "args":{"device":0,"stream":7,"Bytes":3000000}}
		]
	}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	rep := Analyze(tr, DefaultOptions())
	var gotKern, gotMem bool
	for _, k := range rep.Kernels {
		switch k.Name {
		case "heavy_reg_small_grid":
			gotKern = true
			if k.OccupancyLimiter != "registers" {
				t.Errorf("expected registers limiter, got %q", k.OccupancyLimiter)
			}
			if k.TheoreticalOccupancyPct <= 0 || k.TheoreticalOccupancyPct >= 30.0 {
				t.Errorf("expected low occupancy <30%%, got %.2f%%", k.TheoreticalOccupancyPct)
			}
			if k.WaveEfficiencyPct <= 0 || k.WaveEfficiencyPct >= 30.0 {
				t.Errorf("expected low wave efficiency (10 blocks on 40 SMs), got %.2f%%", k.WaveEfficiencyPct)
			}
		case "Memcpy HtoD (Pageable)":
			gotMem = true
			// 3,000,000 bytes / (3000 us * 1000) = 1.0 GB/s
			if math.Abs(k.AchievedBandwidthGBs-1.0) > 1e-6 {
				t.Errorf("AchievedBandwidthGBs = %v, want 1.0", k.AchievedBandwidthGBs)
			}
		}
	}
	if !gotKern || !gotMem {
		t.Fatalf("missing expected kernels: gotKern=%v gotMem=%v", gotKern, gotMem)
	}

	// Verify FormatBytes negative handling & UTF-8 rune-safe shortName (P1-12).
	if got := FormatBytes(-536870912); got != "-512.0 MiB" {
		t.Errorf("FormatBytes(-536870912) = %q, want -512.0 MiB", got)
	}
	if got := shortName("αβγδεζηθικ", 6); got != "αβγ..." {
		t.Errorf("shortName UTF-8 = %q, want αβγ...", got)
	}

	// Verify CPU-only trace emits friendly INFO finding.
	cpuOnly := `{"traceEvents":[{"ph":"X","cat":"cpu_op","name":"aten::add","pid":1,"tid":1,"ts":10,"dur":500}]}`
	cpuTr, err := parser.ParseReader(strings.NewReader(cpuOnly))
	if err != nil {
		t.Fatal(err)
	}
	cpuRep := Analyze(cpuTr, DefaultOptions())
	foundCPUInfo := false
	for _, f := range cpuRep.Findings {
		if f.ID == "cpu_only_trace" {
			foundCPUInfo = true
		}
	}
	if !foundCPUInfo {
		t.Fatalf("expected cpu_only_trace INFO finding, got %+v", cpuRep.Findings)
	}
}

func strconvItoa(v int) string {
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

func FuzzSweepLine(f *testing.F) {
	f.Add([]byte{0, 10, 5, 15, 20, 30, 25, 28})
	f.Add([]byte{100, 50, 10, 10, 0, 255})

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 4 {
			return
		}
		// Decode pairs of uint16 into intervals for A and B.
		var a, b []Interval
		for i := 0; i+3 < len(data); i += 4 {
			x := float64(binary.LittleEndian.Uint16(data[i : i+2]))
			y := float64(binary.LittleEndian.Uint16(data[i+2 : i+4]))
			iv := Interval{Start: x, End: y}
			if (i/4)%2 == 0 {
				a = append(a, iv)
			} else {
				b = append(b, iv)
			}
		}

		ma := MergeIntervals(a)
		mb := MergeIntervals(b)

		// Invariant 1: strictly sorted and disjoint.
		for i := 1; i < len(ma); i++ {
			if ma[i].Start <= ma[i-1].End {
				t.Fatalf("MergeIntervals not strictly disjoint: %+v", ma)
			}
		}

		// Invariant 2: TotalDuration(merged) <= raw sum of positive intervals.
		var rawSum float64
		for _, iv := range a {
			if iv.End > iv.Start {
				rawSum += iv.End - iv.Start
			}
		}
		da := TotalDuration(ma)
		if da > rawSum+1e-6 {
			t.Fatalf("merged duration %v > raw sum %v", da, rawSum)
		}

		// Invariant 3: Intersection symmetry and upper bound.
		iab := IntersectDuration(ma, mb)
		iba := IntersectDuration(mb, ma)
		if math.Abs(iab-iba) > 1e-6 {
			t.Fatalf("asymmetric intersection: %v vs %v", iab, iba)
		}
		db := TotalDuration(mb)
		if iab > math.Min(da, db)+1e-6 {
			t.Fatalf("intersection %v exceeds min(%v, %v)", iab, da, db)
		}

		// Invariant 4: Complement conservation: |ma \ mb| + |ma ∩ mb| == |ma|.
		diff := SubtractIntervals(ma, mb)
		dd := TotalDuration(diff)
		if math.Abs((dd+iab)-da) > 1e-6 {
			t.Fatalf("conservation violated: diff(%v) + inter(%v) != base(%v)", dd, iab, da)
		}
	})
}

func TestWave4BAnalyzeRegressionsAndRoofline(t *testing.T) {
	// P1-1: ClipToSteps + SkipWarmupSteps=1 must exclude warmup memory spike, warmup-only kernel,
	// warmup CallTree node, and clip spillover kernel durations consistently!
	clipJSON := `{
		"deviceProperties": [{
			"id": 0, "name": "Tesla T4", "computeMajor": 7, "computeMinor": 5,
			"numSms": 40, "maxThreadsPerMultiprocessor": 1024, "regsPerMultiprocessor": 65536,
			"sharedMemPerMultiprocessor": 65536, "warpSize": 32
		}],
		"traceEvents": [
			{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":100,"dur":900},
			{"ph":"X","cat":"cpu_op","name":"warmup_only_op","pid":1,"tid":1,"ts":150,"dur":300},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":200,"dur":20,"args":{"correlation":1}},
			{"ph":"X","cat":"kernel","name":"warmup_kernel","pid":0,"tid":7,"ts":220,"dur":400,"args":{"device":0,"stream":7,"correlation":1}},
			{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":300,"args":{"Device Type":1,"Device Id":0,"Bytes":2147483648,"Total Allocated":2147483648,"Total Reserved":2147483648}},

			{"ph":"X","cat":"user_annotation","name":"ProfilerStep#2","pid":1,"tid":1,"ts":2000,"dur":1000},
			{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":2050,"dur":100,"args":{"Input Dims":[[1024,1024],[1024,1024]],"External id":10}},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":2060,"dur":15,"args":{"correlation":2,"External id":10}},
			{"ph":"X","cat":"kernel","name":"turing_fp16_s1688gemm_128x128","pid":0,"tid":7,"ts":2100,"dur":1500,"args":{"device":0,"stream":7,"correlation":2,"External id":10,"grid":[64,1,1],"block":[256,1,1],"registers per thread":64,"shared memory":16384}},
			{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":2200,"args":{"Device Type":1,"Device Id":0,"Bytes":268435456,"Total Allocated":268435456,"Total Reserved":300000000}}
		]
	}`
	tr, err := parser.ParseReader(strings.NewReader(clipJSON))
	if err != nil {
		t.Fatalf("ParseBytes: %v", err)
	}
	opts := DefaultOptions()
	opts.ClipToSteps = true
	opts.SkipWarmupSteps = 1
	rep := Analyze(tr, opts)

	// Warmup 2 GiB memory spike must NOT leak into clipped MemorySummary (only 256 MiB inside Step 2).
	if rep.Memory.PeakAllocatedBytes != 268435456 {
		t.Fatalf("P1-1: warmup memory spike leaked into clipped report: got %d, want 268435456", rep.Memory.PeakAllocatedBytes)
	}
	// Warmup kernel must be absent, and Step 2 spillover kernel (2100..3600 clipped to 2000..3000) must be 900 us!
	if len(rep.Kernels) != 1 || rep.Kernels[0].Name != "turing_fp16_s1688gemm_128x128" {
		t.Fatalf("P1-1: expected only Step 2 kernel in clipped report, got %+v", rep.Kernels)
	}
	if math.Abs(rep.Kernels[0].TotalUs-900.0) > 1e-6 {
		t.Fatalf("P1-1: spillover kernel duration = %.2f us, want 900.0 us", rep.Kernels[0].TotalUs)
	}
	// CallTree must NOT contain ProfilerStep#1 or warmup_only_op.
	if rep.CallTree != nil {
		for _, ch := range rep.CallTree.Children {
			if ch.Name == "ProfilerStep#1" || ch.Name == "warmup_only_op" {
				t.Fatalf("P1-1: skipped warmup node %q leaked into CallTree", ch.Name)
			}
		}
	}

	// B1 Roofline check on the same T4 trace (aten::mm 1024x1024x1024 in fp16 over 900 us):
	// FLOPs = 2*1024^3 = 2.147483648e9; Bytes = 2*(3*1024^2) = 6,291,456; AI = 341.33 FLOPs/Byte > T4 ridge 216.7 -> compute_bound!
	if !rep.Roofline.HasRoofline || len(rep.Roofline.Points) != 1 {
		t.Fatalf("B1: expected 1 roofline point, got %+v", rep.Roofline)
	}
	pt := rep.Roofline.Points[0]
	if pt.Bound != "compute_bound" || pt.Precision != "fp16" {
		t.Fatalf("B1: expected fp16 compute_bound point, got %+v", pt)
	}
	if math.Abs(pt.ArithmeticIntensity-341.333) > 0.5 {
		t.Fatalf("B1: AI = %.2f, want ~341.33", pt.ArithmeticIntensity)
	}
	if rep.Roofline.GPU.PeakFP16TFLOPS != 65.0 || rep.Roofline.GPU.PeakHBMBandwidthGBs != 300.0 {
		t.Fatalf("B1: unexpected T4 GPU spec: %+v", rep.Roofline.GPU)
	}

	// P2-4: Clamped --skip-warmup-steps and 0-step --clip-to-steps emit warnings.
	optsClamp := DefaultOptions()
	optsClamp.ClipToSteps = true
	optsClamp.SkipWarmupSteps = 99
	repClamp := Analyze(tr, optsClamp)
	if repClamp.SkippedWarmupSteps != 1 || len(repClamp.TraceStats.Warnings) == 0 {
		t.Fatalf("P2-4: expected clamped warning, got skipped=%d warnings=%v", repClamp.SkippedWarmupSteps, repClamp.TraceStats.Warnings)
	}
	trNoSteps, _ := parser.ParseReader(strings.NewReader(`{"traceEvents":[{"ph":"X","cat":"kernel","name":"k","pid":0,"tid":7,"ts":10,"dur":100,"args":{"device":0,"stream":7}}]}`))
	repNoSteps := Analyze(trNoSteps, opts)
	if len(repNoSteps.TraceStats.Warnings) == 0 {
		t.Fatalf("P2-4: expected warning when --clip-to-steps finds 0 steps")
	}
}

func TestWave4BOccupancyLongestSampleSubpartitionAndOverflow(t *testing.T) {
	// P1-4: Verify longest-duration KernelDetail sampling (first call tiny warmup grid=[1,1,1],
	// second call main grid=[160,1,1]), 4-subpartition register occupancy, shmem granularity rounding,
	// sm_87 maxBlocksPerSM=16, and overflow-safe int64 TotalBlocks.
	dpT4 := &trace.DeviceProperty{
		Name: "Tesla T4", ComputeMajor: 7, ComputeMinor: 5,
		NumSMs: 40, MaxThreadsPerMP: 1024, RegsPerMP: 65536, SharedMemPerMP: 65536, WarpSize: 32,
	}
	// Overflowing grid must saturate safely to MaxInt64, never wrap negative!
	ksOverflow := KernelStat{
		Class: "compute", SampleGrid: [3]int32{2147483647, 2147483647, 2147483647},
		SampleBlock: [3]int32{256, 1, 1}, RegistersPerThread: 32,
	}
	computeKernelHardwareMetrics(&ksOverflow, dpT4)
	if ksOverflow.TotalBlocks <= 0 {
		t.Fatalf("P1-4: grid multiplication overflowed to %d", ksOverflow.TotalBlocks)
	}

	// sm_87 (Orin) must cap maxBlocksPerSM at 16 (block=32 -> 1 warp -> 16 blocks = 16/48 warps = 33.33%).
	dpOrin := &trace.DeviceProperty{
		Name: "Orin", ComputeMajor: 8, ComputeMinor: 7,
		NumSMs: 16, MaxThreadsPerMP: 1536, RegsPerMP: 65536, SharedMemPerMP: 167936, WarpSize: 32,
	}
	ksOrin := KernelStat{Class: "compute", SampleGrid: [3]int32{64, 1, 1}, SampleBlock: [3]int32{32, 1, 1}}
	computeKernelHardwareMetrics(&ksOrin, dpOrin)
	if ksOrin.OccupancyLimiter != "block_slots" || math.Abs(ksOrin.TheoreticalOccupancyPct-33.3333) > 0.1 {
		t.Fatalf("P1-4: sm_87 occupancy = %.2f%% (%s), want ~33.33%% (block_slots)", ksOrin.TheoreticalOccupancyPct, ksOrin.OccupancyLimiter)
	}

	// sm_75 shmem 256B granularity rounding: 32769 bytes rounds up to 33024 -> only 1 block fits in 65536!
	ksShmem := KernelStat{Class: "compute", SampleGrid: [3]int32{40, 1, 1}, SampleBlock: [3]int32{256, 1, 1}, SharedMemoryBytes: 32769}
	computeKernelHardwareMetrics(&ksShmem, dpT4)
	if ksShmem.OccupancyLimiter != "shared_memory" || math.Abs(ksShmem.TheoreticalOccupancyPct-25.0) > 0.1 {
		t.Fatalf("P1-4: shmem rounding occupancy = %.2f%% (%s), want 25.0%% (shared_memory)", ksShmem.TheoreticalOccupancyPct, ksShmem.OccupancyLimiter)
	}

	// Longest-duration sampling: call 1 has dur=10us grid=[1,1,1], call 2 has dur=5000us grid=[160,1,1].
	raw := `{
		"deviceProperties":[{"id":0,"name":"Tesla T4","computeMajor":7,"computeMinor":5,"numSms":40,"maxThreadsPerMultiprocessor":1024,"regsPerMultiprocessor":65536,"sharedMemPerMultiprocessor":65536,"warpSize":32}],
		"traceEvents":[
			{"ph":"X","cat":"kernel","name":"my_gemm","pid":0,"tid":7,"ts":100,"dur":10,"args":{"device":0,"stream":7,"grid":[1,1,1],"block":[256,1,1],"registers per thread":32}},
			{"ph":"X","cat":"kernel","name":"my_gemm","pid":0,"tid":7,"ts":200,"dur":5000,"args":{"device":0,"stream":7,"grid":[160,1,1],"block":[256,1,1],"registers per thread":32}}
		]
	}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	rep := Analyze(tr, DefaultOptions())
	if len(rep.Kernels) != 1 || rep.Kernels[0].TotalBlocks != 160 || rep.Kernels[0].WaveEfficiencyPct != 100.0 {
		t.Fatalf("P1-4: expected longest invocation grid=[160,1,1] (100%% wave eff), got %+v", rep.Kernels[0])
	}
}

func TestWave5BRooflineAndClipRegressions(t *testing.T) {
	// P0-1: aten::linear -> child aten::t (no Input Dims, 10us transpose) + child aten::addmm (2000us GEMM)
	// MUST NOT double-count FLOPs or produce >10,000% MFU!
	p01JSON := `{
		"deviceProperties":[{"id":0,"name":"Tesla T4","computeMajor":7,"computeMinor":5,"numSms":40,"maxThreadsPerMultiprocessor":1024,"regsPerMultiprocessor":65536,"sharedMemPerMultiprocessor":65536,"warpSize":32}],
		"traceEvents":[
			{"ph":"X","cat":"cpu_op","name":"aten::linear","pid":1,"tid":1,"ts":100,"dur":2500,"args":{"Input Dims":[[2048,4096],[4096,4096],[4096]],"Input type":["c10::Half","c10::Half","c10::Half"]}},
			{"ph":"X","cat":"cpu_op","name":"aten::t","pid":1,"tid":1,"ts":110,"dur":20},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":115,"dur":5,"args":{"correlation":1}},
			{"ph":"X","cat":"kernel","name":"copy_transpose_fp16_kernel","pid":0,"tid":7,"ts":120,"dur":10,"args":{"device":0,"stream":7,"correlation":1}},
			{"ph":"X","cat":"cpu_op","name":"aten::addmm","pid":1,"tid":1,"ts":200,"dur":100,"args":{"Input Dims":[[4096],[2048,4096],[4096,4096]],"Input type":["c10::Half","c10::Half","c10::Half"]}},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":210,"dur":10,"args":{"correlation":2}},
			{"ph":"X","cat":"kernel","name":"turing_fp16_gemm","pid":0,"tid":7,"ts":220,"dur":2000,"args":{"device":0,"stream":7,"correlation":2}}
		]
	}`
	tr01, err := parser.ParseReader(strings.NewReader(p01JSON))
	if err != nil {
		t.Fatal(err)
	}
	rep01 := Analyze(tr01, DefaultOptions())
	wantFlops := 2.0 * 2048 * 4096 * 4096
	if len(rep01.Roofline.Points) != 1 || math.Abs(rep01.Roofline.TotalFLOPs-wantFlops)/wantFlops > 1e-6 {
		t.Fatalf("P0-1: expected 1 roofline point with exact FLOPs=%.3e, got n=%d flops=%.3e points=%+v",
			wantFlops, len(rep01.Roofline.Points), rep01.Roofline.TotalFLOPs, rep01.Roofline.Points)
	}
	if rep01.Roofline.Points[0].HardwareMFUPct > 100.0 {
		t.Fatalf("P0-1: unrealistic MFU %.1f%%", rep01.Roofline.Points[0].HardwareMFUPct)
	}

	// P0-2: Blackwell B200 (sm_100) FP8 kernel must use 2x FP16 peak = 4500 TFLOPS (NOT 2250!).
	b200JSON := `{
		"deviceProperties":[{"id":0,"name":"NVIDIA B200","computeMajor":10,"computeMinor":0,"numSms":148,"maxThreadsPerMultiprocessor":2048,"regsPerMultiprocessor":65536,"sharedMemPerMultiprocessor":233472,"warpSize":32}],
		"traceEvents":[
			{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":10,"dur":100,"args":{"Input Dims":[[4096,4096],[4096,4096]],"Input type":["c10::Float8_e4m3fn","c10::Float8_e4m3fn"]}},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":20,"dur":10,"args":{"correlation":1}},
			{"ph":"X","cat":"kernel","name":"cutlass_fp8_e4m3_gemm_nt","pid":0,"tid":7,"ts":30,"dur":50,"args":{"device":0,"stream":7,"correlation":1}}
		]
	}`
	trB200, _ := parser.ParseReader(strings.NewReader(b200JSON))
	repB200 := Analyze(trB200, DefaultOptions())
	if !repB200.Roofline.HasRoofline || repB200.Roofline.GPU.ComputeCapNum != 100 || math.Abs(repB200.Roofline.Points[0].RoofTFLOPS-4500.0) > 1.0 {
		t.Fatalf("P0-2: B200 sm_100 FP8 roof = %.1f (ccNum=%d), want 4500.0", repB200.Roofline.Points[0].RoofTFLOPS, repB200.Roofline.GPU.ComputeCapNum)
	}

	// P1-2: Hopper nvjet_bsh (BF16) and ampere_s1688gemm_tf32 (TF32) precision classification.
	prec, eb := inferKernelPrecision("nvjet_bsh_128x128_64x4_2x1_v_bz_TNT", "aten::mm")
	if prec != "bf16" || eb != 2.0 {
		t.Fatalf("P1-2: nvjet_bsh -> (%s, %v), want (bf16, 2)", prec, eb)
	}
	prec2, eb2 := inferKernelPrecision("ampere_s1688gemm_tf32_128x128_ldg8_tn", "aten::mm")
	if prec2 != "tf32" || eb2 != 4.0 {
		t.Fatalf("P1-2: ampere_s1688gemm_tf32 -> (%s, %v), want (tf32, 4)", prec2, eb2)
	}
	prec3, eb3 := inferKernelPrecision("dgemm_nn", "aten::mm")
	if prec3 != "fp64" || eb3 != 8.0 {
		t.Fatalf("P1-2: dgemm -> (%s, %v), want (fp64, 8)", prec3, eb3)
	}

	// P1-3: Huge dimensions must compute bytes in float64 without int64 wraparound!
	flHuge, byHuge, okHuge := estimateOpFLOPsAndBytes("aten::mm", "[[4294967296, 4294967296], [4294967296, 1]]", 2.0)
	if !okHuge || byHuge < 1e18 || flHuge/byHuge > 10.0 {
		t.Fatalf("P1-3: int64 wrap in bytes! flops=%.3e bytes=%.3e ai=%.3e", flHuge, byHuge, flHuge/byHuge)
	}

	// P1-4: Attention backward with Sq=16, Sk=1024, Hq=8, Hkv=2 (GQA) must read Q,K from 2nd & 3rd 4D tensors!
	flBwd, byBwd, okBwd := estimateOpFLOPsAndBytes(
		"aten::_efficient_attention_backward",
		"[[2,16,8,64],[2,16,8,64],[2,1024,2,64],[2,1024,2,64]]",
		2.0,
	)
	wantFlBwd := 10.0 * 2 * 8 * 16 * 1024 * 64
	wantByBwd := 2.0 * 2 * 64 * (4.0*8*16 + 4.0*2*1024)
	if !okBwd || math.Abs(flBwd-wantFlBwd)/wantFlBwd > 1e-6 || math.Abs(byBwd-wantByBwd)/wantByBwd > 1e-6 {
		t.Fatalf("P1-4: bwd attention got (flops=%.3e, bytes=%.3e), want (%.3e, %.3e)", flBwd, byBwd, wantFlBwd, wantByBwd)
	}

	// P2-4: A100-SXM4-40GB must match 1555 GB/s (40GB) rather than 2039 GB/s (80GB SXM);
	// 4D+ broadcasted matmul [2,1,16,32] x [1,4,32,64] must use broadcast batch 8!
	sp40, ok40 := ResolveGPUSpec(&trace.DeviceProperty{Name: "NVIDIA A100-SXM4-40GB", ComputeMajor: 8, ComputeMinor: 0})
	if !ok40 || sp40.PeakHBMBandwidthGBs != 1555.0 {
		t.Fatalf("P2-4: A100-SXM4-40GB BW = %.1f, want 1555.0", sp40.PeakHBMBandwidthGBs)
	}
	flMM, _, okMM := estimateOpFLOPsAndBytes("aten::matmul", "[[2,1,16,32],[1,4,32,64]]", 2.0)
	if !okMM || math.Abs(flMM-2.0*8*16*64*32) > 1.0 {
		t.Fatalf("P2-4: 4D broadcast matmul flops = %.1f, want %.1f", flMM, 2.0*8*16*64*32)
	}

	// P1-10: Warmup kernel launched in Step 1 executing during Step 2 must NOT inflate Step 2 KernelCount!
	stepLeakJSON := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":100,"dur":500},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":550,"dur":10,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"warmup_spill","pid":0,"tid":7,"ts":1050,"dur":200,"args":{"device":0,"stream":7,"correlation":1}},
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#2","pid":1,"tid":1,"ts":1000,"dur":1000},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1100,"dur":10,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"step2_kernel","pid":0,"tid":7,"ts":1300,"dur":300,"args":{"device":0,"stream":7,"correlation":2}}
	]}`
	trStep, _ := parser.ParseReader(strings.NewReader(stepLeakJSON))
	optsClip := DefaultOptions()
	optsClip.ClipToSteps = true
	optsClip.SkipWarmupSteps = 1
	repStep := Analyze(trStep, optsClip)
	if len(repStep.Kernels) != 1 || repStep.Steps.Steps[0].KernelCount != 1 {
		t.Fatalf("P1-10: clipped Step 2 KernelCount = %d (Kernels=%d), want 1", repStep.Steps.Steps[0].KernelCount, len(repStep.Kernels))
	}
}

func TestWave6BSDPABackwardLayoutAndDeterminism(t *testing.T) {
	// P1-1a: GQA aten::_scaled_dot_product_flash_attention_backward uses [B, H, S, D] (NOT [B, S, H, D])!
	// dO=[2,32,512,128], Q=[2,32,512,128], K=[2,8,1024,128], V=[2,8,1024,128]
	flGQA, byGQA, okGQA := estimateOpFLOPsAndBytes(
		"aten::_scaled_dot_product_flash_attention_backward",
		"[[2,32,512,128],[2,32,512,128],[2,8,1024,128],[2,8,1024,128]]",
		2.0,
	)
	wantFlGQA := 10.0 * 2 * 32 * 512 * 1024 * 128
	wantByGQA := 2.0 * 2 * 128 * (4.0*32*512 + 4.0*8*1024)
	if !okGQA || math.Abs(flGQA-wantFlGQA)/wantFlGQA > 1e-6 || math.Abs(byGQA-wantByGQA)/wantByGQA > 1e-6 {
		t.Fatalf("P1-1a GQA SDPA flash bwd got (flops=%.3e, bytes=%.3e), want (%.3e, %.3e)", flGQA, byGQA, wantFlGQA, wantByGQA)
	}

	// P1-1b: MHA aten::_scaled_dot_product_efficient_attention_backward uses [B, H, S, D]!
	flMHA, _, okMHA := estimateOpFLOPsAndBytes(
		"aten::_scaled_dot_product_efficient_attention_backward",
		"[[2,16,1024,64],[2,16,1024,64],[2,16,1024,64],[2,16,1024,64]]",
		2.0,
	)
	wantFlMHA := 10.0 * 2 * 16 * 1024 * 1024 * 64
	if !okMHA || math.Abs(flMHA-wantFlMHA)/wantFlMHA > 1e-6 {
		t.Fatalf("P1-1b MHA SDPA eff bwd got flops=%.3e, want %.3e", flMHA, wantFlMHA)
	}

	// P1-2: 20-iteration Timeline.Spans determinism on simultaneous multi-stream kernels with MaxTimelineSpans < len(gpuIndices).
	var sb strings.Builder
	sb.WriteString(`{"traceEvents":[`)
	for i := 0; i < 60; i++ {
		if i > 0 {
			sb.WriteByte(',')
		}
		ts := (i / 5) * 100
		stream := 7 + (i % 5)
		dur := 10 + (i % 7)
		sb.WriteString(`{"ph":"X","cat":"kernel","name":"k_`)
		sb.WriteString(strconvItoa(i))
		sb.WriteString(`","pid":0,"tid":`)
		sb.WriteString(strconvItoa(stream))
		sb.WriteString(`,"ts":`)
		sb.WriteString(strconvItoa(ts))
		sb.WriteString(`,"dur":`)
		sb.WriteString(strconvItoa(dur))
		sb.WriteString(`,"args":{"device":0,"stream":`)
		sb.WriteString(strconvItoa(stream))
		sb.WriteString(`}}`)
	}
	sb.WriteString(`]}`)
	trTL, err := parser.ParseReader(strings.NewReader(sb.String()))
	if err != nil {
		t.Fatal(err)
	}
	tlOpts := DefaultOptions()
	tlOpts.MaxTimelineSpans = 20
	firstTL := Analyze(trTL, tlOpts).Timeline.Spans
	for iter := 1; iter < 20; iter++ {
		cur := Analyze(trTL, tlOpts).Timeline.Spans
		if len(cur) != len(firstTL) {
			t.Fatalf("P1-2 iter %d: len=%d want %d", iter, len(cur), len(firstTL))
		}
		for j := range firstTL {
			if cur[j] != firstTL[j] {
				t.Fatalf("P1-2 iter %d: non-deterministic Timeline.Spans[%d]: %+v != %+v", iter, j, cur[j], firstTL[j])
			}
		}
	}

	// P2-1: 20-iteration Roofline.Points determinism on heterogeneous 2-GPU trace (H100 + T4, equal duration).
	hetJSON := `{
		"deviceProperties":[
			{"id":0,"name":"NVIDIA H100 SXM","computeMajor":9,"computeMinor":0,"numSms":132,"maxThreadsPerMultiprocessor":2048,"regsPerMultiprocessor":65536,"sharedMemPerMultiprocessor":233472,"warpSize":32},
			{"id":1,"name":"Tesla T4","computeMajor":7,"computeMinor":5,"numSms":40,"maxThreadsPerMultiprocessor":1024,"regsPerMultiprocessor":65536,"sharedMemPerMultiprocessor":65536,"warpSize":32}
		],
		"traceEvents":[
			{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":10,"dur":100,"args":{"Input Dims":[[1024,1024],[1024,1024]],"Input type":["c10::Half","c10::Half"]}},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":15,"dur":5,"args":{"correlation":1}},
			{"ph":"X","cat":"kernel","name":"gemm_fp16","pid":0,"tid":7,"ts":20,"dur":500,"args":{"device":0,"stream":7,"correlation":1}},
			{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":200,"dur":100,"args":{"Input Dims":[[1024,1024],[1024,1024]],"Input type":["c10::Half","c10::Half"]}},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":205,"dur":5,"args":{"correlation":2}},
			{"ph":"X","cat":"kernel","name":"gemm_fp16","pid":1,"tid":7,"ts":210,"dur":500,"args":{"device":1,"stream":7,"correlation":2}}
		]
	}`
	trHet, err := parser.ParseReader(strings.NewReader(hetJSON))
	if err != nil {
		t.Fatal(err)
	}
	firstRL := Analyze(trHet, DefaultOptions()).Roofline.Points
	if len(firstRL) != 2 {
		t.Fatalf("P2-1: expected 2 heterogeneous roofline points, got %d", len(firstRL))
	}
	for iter := 1; iter < 20; iter++ {
		cur := Analyze(trHet, DefaultOptions()).Roofline.Points
		for j := range firstRL {
			if cur[j] != firstRL[j] {
				t.Fatalf("P2-1 iter %d: non-deterministic Roofline.Points[%d]: %+v != %+v", iter, j, cur[j], firstRL[j])
			}
		}
	}
}

func TestAnalyzeByteForByteDeterministic(t *testing.T) {
	// 1. Multi-kernel synthetic trace exercising Roofline (multiple kernels/ops/precisions with
	// non-power-of-two float durations that expose 1-ULP map-iteration accumulation drift),
	// Memory events, Idle gaps, tied SyncCalls (same API, different OwnerOp, equal TotalUs),
	// and tied LaunchBoundOps (same SmallCount >= 10, equal HostLaunchUs).
	var sb strings.Builder
	sb.WriteString(`{
		"deviceProperties":[{
			"id":0,"name":"Tesla T4","computeMajor":7,"computeMinor":5,"numSms":40,
			"maxThreadsPerMultiprocessor":1024,"regsPerMultiprocessor":65536,
			"sharedMemPerMultiprocessor":65536,"warpSize":32
		}],
		"traceEvents":[
			{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":0,"dur":50000},`)

	corr := 1
	ts := 100.0
	roofOps := []struct {
		op   string
		kern string
		dims string
		dt   string
		dur  float64
	}{
		{"aten::mm", "turing_fp16_s1688gemm_128x256_nt", "[[512,512],[512,1024]]", `"c10::Half","c10::Half"`, 137.3},
		{"aten::addmm", "turing_fp16_s1688gemm_128x128_tn", "[[1024],[512,512],[512,1024]]", `"c10::Half","c10::Half","c10::Half"`, 211.7},
		{"aten::bmm", "turing_fp16_s1688gemm_bmm_nn", "[[8,256,64],[8,64,256]]", `"c10::Half","c10::Half"`, 89.1},
		{"aten::native_layer_norm", "vectorized_layer_norm_kernel_fp16", "[[512,512]]", `"c10::Half"`, 43.9},
		{"aten::gelu", "vectorized_elementwise_gelu_fp32", "[[512,1024]]", `"float"`, 61.3},
		{"aten::add", "vectorized_elementwise_add_fp32", "[[512,1024],[512,1024]]", `"float","float"`, 52.7},
		{"aten::_softmax", "softmax_warp_forward_fp16", "[[8,256,256]]", `"c10::Half"`, 33.1},
		{"aten::mul", "vectorized_elementwise_mul_fp16", "[[512,1024],[512,1024]]", `"c10::Half","c10::Half"`, 27.9},
		{"aten::mm", "ampere_sgemm_fp32_nn", "[[256,512],[512,256]]", `"float","float"`, 193.3},
	}
	for repIdx := 0; repIdx < 3; repIdx++ {
		for _, ro := range roofOps {
			sb.WriteString(`{"ph":"X","cat":"cpu_op","name":"` + ro.op + `","pid":1,"tid":1,"ts":`)
			sb.WriteString(strconvFloat(ts))
			sb.WriteString(`,"dur":20,"args":{"Input Dims":` + ro.dims + `,"Input type":[` + ro.dt + `]}},`)
			sb.WriteString(`{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":`)
			sb.WriteString(strconvFloat(ts + 5))
			sb.WriteString(`,"dur":5,"args":{"correlation":` + strconvItoa(corr) + `}},`)
			sb.WriteString(`{"ph":"X","cat":"kernel","name":"` + ro.kern + `","pid":0,"tid":7,"ts":`)
			sb.WriteString(strconvFloat(ts + 15))
			sb.WriteString(`,"dur":`)
			sb.WriteString(strconvFloat(ro.dur))
			sb.WriteString(`,"args":{"device":0,"stream":7,"correlation":` + strconvItoa(corr) + `}},`)
			corr++
			ts += ro.dur + 25.0
		}
	}

	// Tied SyncCalls: same API ("cudaStreamSynchronize"), different OwnerOps, identical TotalUs = 300.
	for _, ownerOp := range []string{"aten::item", "aten::nonzero", "aten::cpu"} {
		sb.WriteString(`{"ph":"X","cat":"cpu_op","name":"` + ownerOp + `","pid":1,"tid":1,"ts":`)
		sb.WriteString(strconvFloat(ts))
		sb.WriteString(`,"dur":320},`)
		sb.WriteString(`{"ph":"X","cat":"cuda_runtime","name":"cudaStreamSynchronize","pid":1,"tid":1,"ts":`)
		sb.WriteString(strconvFloat(ts + 10))
		sb.WriteString(`,"dur":300,"args":{"correlation":` + strconvItoa(corr) + `}},`)
		corr++
		ts += 400.0
	}

	// Tied LaunchBoundOps: 3 ops each launching 10 tiny (<20us) kernels with identical HostLaunchUs.
	for _, opName := range []string{"aten::tiny_a", "aten::tiny_b", "aten::tiny_c"} {
		for k := 0; k < 10; k++ {
			sb.WriteString(`{"ph":"X","cat":"cpu_op","name":"` + opName + `","pid":1,"tid":1,"ts":`)
			sb.WriteString(strconvFloat(ts))
			sb.WriteString(`,"dur":10},`)
			sb.WriteString(`{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":`)
			sb.WriteString(strconvFloat(ts + 1))
			sb.WriteString(`,"dur":5,"args":{"correlation":` + strconvItoa(corr) + `}},`)
			sb.WriteString(`{"ph":"X","cat":"kernel","name":"tiny_k_` + opName + `","pid":0,"tid":7,"ts":`)
			sb.WriteString(strconvFloat(ts + 10))
			sb.WriteString(`,"dur":5,"args":{"device":0,"stream":7,"correlation":` + strconvItoa(corr) + `}},`)
			corr++
			ts += 30.0
		}
	}

	// Memory event to exercise MemorySummary alongside Roofline & Idle.
	sb.WriteString(`{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":1,"tid":1,"ts":200,"args":{"Device Id":0,"Device Type":1,"Bytes":67108864,"Total Allocated":268435456,"Total Reserved":536870912}}`)
	sb.WriteString(`]}`)

	synthTr, err := parser.ParseReader(strings.NewReader(sb.String()))
	if err != nil {
		t.Fatalf("ParseReader synthetic: %v", err)
	}

	assertDeterministic := func(name string, tr *trace.Trace, opts Options, iters int) {
		t.Helper()
		var first []byte
		for iter := 0; iter < iters; iter++ {
			rep := Analyze(tr, opts)
			raw, err := json.Marshal(rep)
			if err != nil {
				t.Fatalf("%s iter %d: json.Marshal: %v", name, iter, err)
			}
			if iter == 0 {
				first = raw
				continue
			}
			if !bytes.Equal(raw, first) {
				// Find first differing offset for clear diagnostics.
				diffPos := 0
				for diffPos < len(first) && diffPos < len(raw) && first[diffPos] == raw[diffPos] {
					diffPos++
				}
				lo := max(0, diffPos-80)
				hi1 := min(len(first), diffPos+80)
				hi2 := min(len(raw), diffPos+80)
				t.Fatalf("%s iter %d: JSON output differs at byte %d (len %d vs %d):\nfirst: %s\ncurr:  %s",
					name, iter, diffPos, len(first), len(raw), string(first[lo:hi1]), string(raw[lo:hi2]))
			}
		}
	}

	assertDeterministic("synthetic_default", synthTr, DefaultOptions(), 25)
	htaOpts := DefaultOptions()
	htaOpts.HTACompatIdle = true
	assertDeterministic("synthetic_hta_compat", synthTr, htaOpts, 25)

	// 2. Real Tesla T4 fixtures (with Roofline + Memory + Idle) if present.
	// Use 5 iterations on full real traces to keep -race CI fast while retaining >99.9% detection.
	for _, fixture := range []string{"real_baseline.pt.trace.json.gz", "real_host_starve.pt.trace.json.gz"} {
		path := filepath.Join("..", "..", "testdata", "real", fixture)
		if _, err := os.Stat(path); err != nil {
			continue
		}
		tr, err := parser.ParseFile(path)
		if err != nil {
			t.Fatalf("ParseFile(%s): %v", fixture, err)
		}
		assertDeterministic(fixture+"_default", tr, DefaultOptions(), 5)
		assertDeterministic(fixture+"_hta_compat", tr, htaOpts, 5)
	}
}

func strconvFloat(v float64) string {
	// Format simple positive floats cleanly with 1 decimal place for JSON test fixtures.
	tenths := int(math.Round(v * 10.0))
	whole := tenths / 10
	frac := tenths % 10
	return strconvItoa(whole) + "." + strconvItoa(frac)
}

func TestHTACompatIdleAndLateLaunchShortGap(t *testing.T) {
	// Helper to parse and run both default and HTACompatIdle modes.
	runBoth := func(raw string) (*Report, *Report) {
		t.Helper()
		tr, err := parser.ParseReader(strings.NewReader(raw))
		if err != nil {
			t.Fatalf("ParseReader: %v", err)
		}
		defRep := Analyze(tr, DefaultOptions())
		htaOpts := DefaultOptions()
		htaOpts.HTACompatIdle = true
		htaRep := Analyze(tr, htaOpts)
		return defRep, htaRep
	}

	// Case 1: Late-launch short gap (gap=[1100, 1115], gapDur=15us <= 30us, nextLaunchTS=1105 = gap.Start+5us).
	// Default: KernelWait=15us, HostWait=0, LateLaunchShortGapUs=15us, HTACompatIdle=false (omitted in JSON).
	// HTA-compat: HostWait=15us, KernelWait=0, LateLaunchShortGapUs=15us, HTACompatIdle=true.
	lateShortJSON := `{"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":990,"dur":5,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":1000,"dur":100,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1105,"dur":5,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"k2","pid":0,"tid":7,"ts":1115,"dur":100,"args":{"correlation":2,"device":0,"stream":7}}
	]}`
	def1, hta1 := runBoth(lateShortJSON)
	if math.Abs(def1.Idle.KernelWaitUs-15.0) > 1e-6 || def1.Idle.HostWaitUs != 0 || def1.Idle.SyncStallUs != 0 {
		t.Fatalf("Case 1 default: got KernelWait=%v HostWait=%v Sync=%v, want 15/0/0",
			def1.Idle.KernelWaitUs, def1.Idle.HostWaitUs, def1.Idle.SyncStallUs)
	}
	if math.Abs(def1.Idle.LateLaunchShortGapUs-15.0) > 1e-6 || def1.Idle.HTACompatIdle {
		t.Fatalf("Case 1 default: got LateLaunchShortGapUs=%v HTACompatIdle=%v, want 15/false",
			def1.Idle.LateLaunchShortGapUs, def1.Idle.HTACompatIdle)
	}
	if len(def1.Idle.TopBubbles) != 1 || def1.Idle.TopBubbles[0].Kind != BubbleKernelWait {
		t.Fatalf("Case 1 default TopBubbles: got %+v, want 1 kernel_wait bubble", def1.Idle.TopBubbles)
	}
	if math.Abs(hta1.Idle.HostWaitUs-15.0) > 1e-6 || hta1.Idle.KernelWaitUs != 0 || hta1.Idle.SyncStallUs != 0 {
		t.Fatalf("Case 1 hta-compat: got HostWait=%v KernelWait=%v Sync=%v, want 15/0/0",
			hta1.Idle.HostWaitUs, hta1.Idle.KernelWaitUs, hta1.Idle.SyncStallUs)
	}
	if math.Abs(hta1.Idle.LateLaunchShortGapUs-15.0) > 1e-6 || !hta1.Idle.HTACompatIdle {
		t.Fatalf("Case 1 hta-compat: got LateLaunchShortGapUs=%v HTACompatIdle=%v, want 15/true",
			hta1.Idle.LateLaunchShortGapUs, hta1.Idle.HTACompatIdle)
	}
	if len(hta1.Idle.TopBubbles) != 1 || hta1.Idle.TopBubbles[0].Kind != BubbleHostWait {
		t.Fatalf("Case 1 hta-compat TopBubbles: got %+v, want 1 host_wait bubble", hta1.Idle.TopBubbles)
	}
	// Verify JSON omitempty behavior for hta_compat_idle in default mode.
	defBytes, _ := json.Marshal(def1.Idle)
	if strings.Contains(string(defBytes), `"hta_compat_idle"`) {
		t.Fatalf("Case 1 default JSON should omit hta_compat_idle when false: %s", string(defBytes))
	}
	if !strings.Contains(string(defBytes), `"late_launch_short_gap_us":15`) {
		t.Fatalf("Case 1 default JSON should include late_launch_short_gap_us=15: %s", string(defBytes))
	}
	htaBytes, _ := json.Marshal(hta1.Idle)
	if !strings.Contains(string(htaBytes), `"hta_compat_idle":true`) {
		t.Fatalf("Case 1 hta-compat JSON should include hta_compat_idle=true: %s", string(htaBytes))
	}

	// Case 2: Queued short gap (gap=[1100, 1115], gapDur=15us, nextLaunchTS=1050 = gap.Start-50us).
	// BOTH modes classify as KernelWait=15us and LateLaunchShortGapUs=0.
	queuedShortJSON := `{"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":990,"dur":5,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":1000,"dur":100,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1050,"dur":5,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"k2","pid":0,"tid":7,"ts":1115,"dur":100,"args":{"correlation":2,"device":0,"stream":7}}
	]}`
	def2, hta2 := runBoth(queuedShortJSON)
	for label, rep := range map[string]*Report{"default": def2, "hta-compat": hta2} {
		if math.Abs(rep.Idle.KernelWaitUs-15.0) > 1e-6 || rep.Idle.HostWaitUs != 0 || rep.Idle.LateLaunchShortGapUs != 0 {
			t.Fatalf("Case 2 (%s): got KernelWait=%v HostWait=%v LateShort=%v, want 15/0/0",
				label, rep.Idle.KernelWaitUs, rep.Idle.HostWaitUs, rep.Idle.LateLaunchShortGapUs)
		}
	}
	def2Bytes, _ := json.Marshal(def2.Idle)
	if strings.Contains(string(def2Bytes), `"late_launch_short_gap_us"`) {
		t.Fatalf("Case 2 JSON should omit late_launch_short_gap_us when 0: %s", string(def2Bytes))
	}

	// Case 3: Long late-launch gap (gap=[1100, 1200], gapDur=100us > 30us, nextLaunchTS=1150 = gap.Start+50us).
	// BOTH modes classify as HostWait=100us and LateLaunchShortGapUs=0.
	longLateJSON := `{"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":990,"dur":5,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":1000,"dur":100,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1150,"dur":5,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"k2","pid":0,"tid":7,"ts":1200,"dur":100,"args":{"correlation":2,"device":0,"stream":7}}
	]}`
	def3, hta3 := runBoth(longLateJSON)
	for label, rep := range map[string]*Report{"default": def3, "hta-compat": hta3} {
		if math.Abs(rep.Idle.HostWaitUs-100.0) > 1e-6 || rep.Idle.KernelWaitUs != 0 || rep.Idle.LateLaunchShortGapUs != 0 {
			t.Fatalf("Case 3 (%s): got HostWait=%v KernelWait=%v LateShort=%v, want 100/0/0",
				label, rep.Idle.HostWaitUs, rep.Idle.KernelWaitUs, rep.Idle.LateLaunchShortGapUs)
		}
	}

	// Case 4: Sync-attributed gap (long 350us sync gap + short 20us sync-draining gap).
	// BOTH modes classify cleanly as SyncStall and do NOT attribute sync gaps to LateLaunchShortGapUs.
	syncJSON := `{"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":990,"dur":5,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":1000,"dur":100,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cpu_op","name":"aten::item","pid":1,"tid":1,"ts":1080,"dur":350},
		{"ph":"X","cat":"cuda_runtime","name":"cudaStreamSynchronize","pid":1,"tid":1,"ts":1090,"dur":330,"args":{"correlation":2}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1430,"dur":5,"args":{"correlation":3}},
		{"ph":"X","cat":"kernel","name":"k2","pid":0,"tid":7,"ts":1450,"dur":100,"args":{"correlation":3,"device":0,"stream":7}},
		{"ph":"X","cat":"cpu_op","name":"aten::item","pid":1,"tid":1,"ts":1530,"dur":30},
		{"ph":"X","cat":"cuda_runtime","name":"cudaStreamSynchronize","pid":1,"tid":1,"ts":1535,"dur":20,"args":{"correlation":4}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1560,"dur":5,"args":{"correlation":5}},
		{"ph":"X","cat":"kernel","name":"k3","pid":0,"tid":7,"ts":1570,"dur":100,"args":{"correlation":5,"device":0,"stream":7}}
	]}`
	def4, hta4 := runBoth(syncJSON)
	for label, rep := range map[string]*Report{"default": def4, "hta-compat": hta4} {
		if math.Abs(rep.Idle.SyncStallUs-370.0) > 1e-6 || rep.Idle.HostWaitUs != 0 || rep.Idle.KernelWaitUs != 0 || rep.Idle.LateLaunchShortGapUs != 0 {
			t.Fatalf("Case 4 (%s): got Sync=%v Host=%v Kern=%v LateShort=%v, want 370/0/0/0",
				label, rep.Idle.SyncStallUs, rep.Idle.HostWaitUs, rep.Idle.KernelWaitUs, rep.Idle.LateLaunchShortGapUs)
		}
	}

	// Case 5: Negative clock skew on a 10us gap (rt.ts=1060 > kernel.ts=1010) stays KernelWait in BOTH modes.
	negSkewJSON := `{"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1050,"dur":5,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":900,"dur":100,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1060,"dur":5,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"k2","pid":0,"tid":7,"ts":1010,"dur":100,"args":{"correlation":2,"device":0,"stream":7}}
	]}`
	def5, hta5 := runBoth(negSkewJSON)
	for label, rep := range map[string]*Report{"default": def5, "hta-compat": hta5} {
		if math.Abs(rep.Idle.KernelWaitUs-10.0) > 1e-6 || rep.Idle.HostWaitUs != 0 || rep.Idle.LateLaunchShortGapUs != 0 {
			t.Fatalf("Case 5 (%s): got KernelWait=%v HostWait=%v LateShort=%v, want 10/0/0",
				label, rep.Idle.KernelWaitUs, rep.Idle.HostWaitUs, rep.Idle.LateLaunchShortGapUs)
		}
	}

	// Case 6: Multi-GPU averaging of LateLaunchShortGapUs & HTACompatIdle propagation.
	multiGPUJSON := `{"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":990,"dur":5,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"k0a","pid":0,"tid":7,"ts":1000,"dur":100,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1105,"dur":5,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"k0b","pid":0,"tid":7,"ts":1115,"dur":100,"args":{"correlation":2,"device":0,"stream":7}},

		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":2,"tid":1,"ts":990,"dur":5,"args":{"correlation":3}},
		{"ph":"X","cat":"kernel","name":"k1a","pid":1,"tid":7,"ts":1000,"dur":100,"args":{"correlation":3,"device":1,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":2,"tid":1,"ts":1105,"dur":5,"args":{"correlation":4}},
		{"ph":"X","cat":"kernel","name":"k1b","pid":1,"tid":7,"ts":1125,"dur":100,"args":{"correlation":4,"device":1,"stream":7}}
	]}`
	def6, hta6 := runBoth(multiGPUJSON)
	// Device 0 late-launch short gap = 15us, Device 1 = 25us -> global mean = 20us.
	if math.Abs(def6.Idle.LateLaunchShortGapUs-20.0) > 1e-6 || math.Abs(hta6.Idle.LateLaunchShortGapUs-20.0) > 1e-6 {
		t.Fatalf("Case 6 multi-GPU LateLaunchShortGapUs: def=%v hta=%v, want 20.0",
			def6.Idle.LateLaunchShortGapUs, hta6.Idle.LateLaunchShortGapUs)
	}
	if def6.Idle.HTACompatIdle || !hta6.Idle.HTACompatIdle {
		t.Fatalf("Case 6 multi-GPU HTACompatIdle: def=%v hta=%v, want false/true",
			def6.Idle.HTACompatIdle, hta6.Idle.HTACompatIdle)
	}
	if math.Abs(hta6.Idle.HostWaitUs-20.0) > 1e-6 || hta6.Idle.KernelWaitUs != 0 {
		t.Fatalf("Case 6 multi-GPU hta-compat: HostWait=%v KernelWait=%v, want 20/0",
			hta6.Idle.HostWaitUs, hta6.Idle.KernelWaitUs)
	}

	// Case 7: Exact conservation & shift identity on real host-starved fixture if present.
	starvePath := filepath.Join("..", "..", "testdata", "real", "real_host_starve.pt.trace.json.gz")
	if _, err := os.Stat(starvePath); err == nil {
		trStarve, err := parser.ParseFile(starvePath)
		if err != nil {
			t.Fatalf("ParseFile(real_host_starve): %v", err)
		}
		defS := Analyze(trStarve, DefaultOptions())
		htaSOpts := DefaultOptions()
		htaSOpts.HTACompatIdle = true
		htaS := Analyze(trStarve, htaSOpts)

		if math.Abs(defS.Idle.LateLaunchShortGapUs-htaS.Idle.LateLaunchShortGapUs) > 1e-6 {
			t.Fatalf("real_host_starve: LateLaunchShortGapUs mismatch def=%v vs hta=%v",
				defS.Idle.LateLaunchShortGapUs, htaS.Idle.LateLaunchShortGapUs)
		}
		if math.Abs((htaS.Idle.HostWaitUs-defS.Idle.HostWaitUs)-defS.Idle.LateLaunchShortGapUs) > 1e-6 {
			t.Fatalf("real_host_starve: HostWait shift=%v != LateLaunchShortGapUs=%v",
				htaS.Idle.HostWaitUs-defS.Idle.HostWaitUs, defS.Idle.LateLaunchShortGapUs)
		}
		if math.Abs((defS.Idle.KernelWaitUs-htaS.Idle.KernelWaitUs)-defS.Idle.LateLaunchShortGapUs) > 1e-6 {
			t.Fatalf("real_host_starve: KernelWait shift=%v != LateLaunchShortGapUs=%v",
				defS.Idle.KernelWaitUs-htaS.Idle.KernelWaitUs, defS.Idle.LateLaunchShortGapUs)
		}
		if math.Abs(defS.Idle.SyncStallUs-htaS.Idle.SyncStallUs) > 1e-6 {
			t.Fatalf("real_host_starve: SyncStallUs changed def=%v vs hta=%v",
				defS.Idle.SyncStallUs, htaS.Idle.SyncStallUs)
		}
		for label, r := range map[string]*Report{"default": defS, "hta-compat": htaS} {
			tot := r.Idle.HostWaitUs + r.Idle.KernelWaitUs + r.Idle.SyncStallUs
			if math.Abs(tot-r.Idle.TotalIdleUs) > 1e-3 {
				t.Fatalf("real_host_starve (%s): idle bucket sum %v != TotalIdleUs %v", label, tot, r.Idle.TotalIdleUs)
			}
		}
		t.Logf("real_host_starve idle shift: LateLaunchShortGapUs=%.2f us | HostWaitShare %.2f%% -> %.2f%% | KernelWaitShare %.2f%% -> %.2f%%",
			defS.Idle.LateLaunchShortGapUs, defS.Idle.HostWaitShare, htaS.Idle.HostWaitShare,
			defS.Idle.KernelWaitShare, htaS.Idle.KernelWaitShare)
	}
}

func TestBugs2_3_4StepForwardPassClipWarmupTailAndRooflineScalarDouble(t *testing.T) {
	// Combined synthetic test exercising:
	// - Bug #2: PyTorch 2.11 truncated gpu_user_annotation (starts at backward, skipping forward pass)
	//   while correlated cudaLaunchKernel timestamps inside host ProfilerStep#1 capture the full forward+backward span.
	// - Bug #3: Uncorrelated warmup-tail kernels [0, 500] finishing right before Step 1's first kernel [500, 1500]
	//   must NOT be deleted into a phantom SyncStall / idle hole when --clip-to-steps is enabled!
	// - Bug #4: FP32 aten::mul with Python double scalar ["float","double","float"] resolves to fp32 (4 B/elem),
	//   while genuine FP64 aten::mul with ["double","double"] and [[512,512],[512,512]] resolves to fp64 (8 B/elem)!
	raw := `{
		"deviceProperties":[{
			"id":0,"name":"Tesla T4","computeMajor":7,"computeMinor":5,"numSms":40,
			"maxThreadsPerMultiprocessor":1024,"regsPerMultiprocessor":65536,
			"sharedMemPerMultiprocessor":65536,"warpSize":32
		}],
		"traceEvents":[
			{"ph":"X","cat":"kernel","name":"warmup_adamw_uncorr","pid":0,"tid":7,"ts":0,"dur":500,"args":{"device":0,"stream":7}},

			{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":100,"dur":2900},
			{"ph":"X","cat":"gpu_user_annotation","name":"ProfilerStep#1","pid":0,"tid":7,"ts":1500,"dur":1500},
			{"ph":"X","cat":"cuda_runtime","name":"cudaStreamSynchronize","pid":1,"tid":1,"ts":120,"dur":400,"args":{"correlation":99}},

			{"ph":"X","cat":"cpu_op","name":"aten::mul","pid":1,"tid":1,"ts":450,"dur":100,"args":{"Input Dims":[[512,512],[],[512,512]],"Input type":["float","double","float"]}},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":460,"dur":10,"args":{"correlation":1}},
			{"ph":"X","cat":"kernel","name":"vectorized_elementwise_kernel<4, MulFunctor<float>>","pid":0,"tid":7,"ts":500,"dur":1000,"args":{"device":0,"stream":7,"correlation":1}},

			{"ph":"X","cat":"cpu_op","name":"aten::mul","pid":1,"tid":1,"ts":1450,"dur":100,"args":{"Input Dims":[[512,512],[512,512]],"Input type":["double","double"]}},
			{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1460,"dur":10,"args":{"correlation":2}},
			{"ph":"X","cat":"kernel","name":"vectorized_elementwise_kernel<4, MulFunctor<double>>","pid":0,"tid":7,"ts":1500,"dur":1500,"args":{"device":0,"stream":7,"correlation":2}}
		]
	}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader: %v", err)
	}

	defRep := Analyze(tr, DefaultOptions())
	clipOpts := DefaultOptions()
	clipOpts.ClipToSteps = true
	clipRep := Analyze(tr, clipOpts)

	// Bug #2: Step 1 must span [500, 3000] = 2500 us (including forward pass [500, 1500]), NOT truncated 1500 us!
	if !defRep.Steps.HasSteps || len(defRep.Steps.Steps) != 1 {
		t.Fatalf("Bug #2: expected 1 step, got %+v", defRep.Steps)
	}
	st := defRep.Steps.Steps[0]
	if math.Abs(st.EffectiveUs-2500.0) > 1e-6 || math.Abs(st.ComputeUs-2500.0) > 1e-6 {
		t.Fatalf("Bug #2: Step 1 EffectiveUs=%.1f ComputeUs=%.1f, want 2500.0/2500.0 (forward pass captured)",
			st.EffectiveUs, st.ComputeUs)
	}

	// Bug #3: --clip-to-steps must NOT create a 400us phantom SyncStall / idle gap over [100, 500]!
	if clipRep.Temporal.IdleUs > 1e-6 || clipRep.Idle.SyncStallUs > 1e-6 {
		t.Fatalf("Bug #3: --clip-to-steps fabricated phantom idle=%.2f us sync=%.2f us (want 0/0)",
			clipRep.Temporal.IdleUs, clipRep.Idle.SyncStallUs)
	}
	if math.Abs(clipRep.Temporal.WindowUs-2500.0) > 1e-6 || math.Abs(clipRep.Temporal.ComputePct-100.0) > 1e-6 {
		t.Fatalf("Bug #3: clipped WindowUs=%.1f ComputePct=%.2f%%, want 2500.0 / 100.0%%",
			clipRep.Temporal.WindowUs, clipRep.Temporal.ComputePct)
	}

	// Bug #4: Two aten::mul roofline points — float+scalar double -> fp32, genuine double+double -> fp64!
	var gotFP32, gotFP64 bool
	for _, pt := range defRep.Roofline.Points {
		if pt.OwnerOp != "aten::mul" {
			continue
		}
		if strings.Contains(pt.KernelName, "MulFunctor<float>") {
			gotFP32 = true
			// 512*512 = 262144 elems, 2 tensors * 4 bytes = 2,097,152 bytes over 1000 us = 2.097 GB/s
			if pt.Precision != "fp32" {
				t.Fatalf("Bug #4: MulFunctor<float> precision = %q, want fp32", pt.Precision)
			}
			wantBytes := 4.0 * 2.0 * 512.0 * 512.0
			if math.Abs(pt.TotalBytes-wantBytes) > 1.0 {
				t.Fatalf("Bug #4: MulFunctor<float> TotalBytes = %.0f, want %.0f", pt.TotalBytes, wantBytes)
			}
		} else if strings.Contains(pt.KernelName, "MulFunctor<double>") {
			gotFP64 = true
			if pt.Precision != "fp64" {
				t.Fatalf("Bug #4: MulFunctor<double> precision = %q, want fp64", pt.Precision)
			}
			wantBytes := 8.0 * 3.0 * 512.0 * 512.0
			if math.Abs(pt.TotalBytes-wantBytes) > 1.0 {
				t.Fatalf("Bug #4: MulFunctor<double> TotalBytes = %.0f, want %.0f", pt.TotalBytes, wantBytes)
			}
		}
	}
	if !gotFP32 || !gotFP64 {
		t.Fatalf("Bug #4: expected both fp32 and fp64 aten::mul roofline points, got fp32=%v fp64=%v points=%+v",
			gotFP32, gotFP64, defRep.Roofline.Points)
	}

	// Fallback check: trace with gpu_user_annotation and NO RuntimeOfGPU still uses gpu_user_annotation cleanly.
	fallbackJSON := `{"traceEvents":[
		{"ph":"X","cat":"gpu_user_annotation","name":"ProfilerStep#1","pid":0,"tid":7,"ts":100,"dur":800},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":100,"dur":800,"args":{"device":0,"stream":7}}
	]}`
	trFB, err := parser.ParseReader(strings.NewReader(fallbackJSON))
	if err != nil {
		t.Fatal(err)
	}
	repFB := Analyze(trFB, DefaultOptions())
	if !repFB.Steps.HasSteps || math.Abs(repFB.Steps.Steps[0].EffectiveUs-800.0) > 1e-6 {
		t.Fatalf("gpu_user_annotation fallback failed: %+v", repFB.Steps)
	}
}
