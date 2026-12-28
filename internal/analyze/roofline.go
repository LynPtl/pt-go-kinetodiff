package analyze

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/correlate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

// GPUSpec describes hardware roofline ceilings for a GPU architecture.
type GPUSpec struct {
	Name                string  `json:"name"`
	ComputeCap          string  `json:"compute_cap,omitempty"`
	PeakFP16TFLOPS      float64 `json:"peak_fp16_tflops"`
	PeakFP32TFLOPS      float64 `json:"peak_fp32_tflops"`
	PeakHBMBandwidthGBs float64 `json:"peak_hbm_bandwidth_gbs"`
	RidgePointFP16      float64 `json:"ridge_point_fp16"`
	RidgePointFP32      float64 `json:"ridge_point_fp32"`
	Source              string  `json:"source"` // "spec_registry" | "device_props_estimate"
}

// RooflinePoint captures achieved throughput, arithmetic intensity, and hardware bound
// classification for an aggregated GPU kernel / operator pair.
type RooflinePoint struct {
	KernelName           string  `json:"kernel_name"`
	OwnerOp              string  `json:"owner_op"`
	Precision            string  `json:"precision"` // "fp16", "bf16", "fp32", "fp8"
	Calls                int     `json:"calls"`
	TotalUs              float64 `json:"total_us"`
	TotalFLOPs           float64 `json:"total_flops"`
	TotalBytes           float64 `json:"total_bytes"`
	ArithmeticIntensity  float64 `json:"arithmetic_intensity"` // FLOPs / Byte
	AchievedTFLOPS       float64 `json:"achieved_tflops"`
	AchievedBandwidthGBs float64 `json:"achieved_bandwidth_gbs"`
	HardwareMFUPct       float64 `json:"hardware_mfu_pct"`
	BandwidthUtilPct     float64 `json:"bandwidth_util_pct"`
	RoofTFLOPS           float64 `json:"roof_tflops"`
	Bound                string  `json:"bound"` // "compute_bound" | "memory_bound"
	InputDimsSample      string  `json:"input_dims_sample,omitempty"`
}

// RooflineSummary summarizes GPU roofline performance across all FLOP-attributed kernels.
type RooflineSummary struct {
	HasRoofline       bool            `json:"has_roofline"`
	GPU               GPUSpec         `json:"gpu"`
	AnalyzedKernels   int             `json:"analyzed_kernels"`
	ComputeBoundCount int             `json:"compute_bound_count"`
	MemoryBoundCount  int             `json:"memory_bound_count"`
	TotalFLOPs        float64         `json:"total_flops"`
	TotalKernelUs     float64         `json:"total_kernel_us"`
	WeightedTFLOPS    float64         `json:"weighted_tflops"`
	WeightedMFUPct    float64         `json:"weighted_mfu_pct"`
	MeanIntensity     float64         `json:"mean_intensity"`
	Points            []RooflinePoint `json:"points,omitempty"`
}

type gpuSpecEntry struct {
	matchAll []string
	spec     GPUSpec
}

// Ordered from most specific to most general model substrings (dense FP16/BF16 Tensor Core TFLOPS).
var gpuSpecRegistry = []gpuSpecEntry{
	{
		matchAll: []string{"b200"},
		spec:     GPUSpec{Name: "NVIDIA B200", ComputeCap: "sm_100", PeakFP16TFLOPS: 2250.0, PeakFP32TFLOPS: 80.0, PeakHBMBandwidthGBs: 8000.0},
	},
	{
		matchAll: []string{"h200"},
		spec:     GPUSpec{Name: "NVIDIA H200", ComputeCap: "sm_90", PeakFP16TFLOPS: 989.0, PeakFP32TFLOPS: 67.0, PeakHBMBandwidthGBs: 4800.0},
	},
	{
		matchAll: []string{"h100", "sxm"},
		spec:     GPUSpec{Name: "NVIDIA H100 SXM", ComputeCap: "sm_90", PeakFP16TFLOPS: 989.0, PeakFP32TFLOPS: 67.0, PeakHBMBandwidthGBs: 3350.0},
	},
	{
		matchAll: []string{"h100", "hbm3"},
		spec:     GPUSpec{Name: "NVIDIA H100 SXM", ComputeCap: "sm_90", PeakFP16TFLOPS: 989.0, PeakFP32TFLOPS: 67.0, PeakHBMBandwidthGBs: 3350.0},
	},
	{
		matchAll: []string{"h100"},
		spec:     GPUSpec{Name: "NVIDIA H100 PCIe", ComputeCap: "sm_90", PeakFP16TFLOPS: 756.0, PeakFP32TFLOPS: 51.0, PeakHBMBandwidthGBs: 2000.0},
	},
	{
		matchAll: []string{"a100", "sxm"},
		spec:     GPUSpec{Name: "NVIDIA A100 SXM", ComputeCap: "sm_80", PeakFP16TFLOPS: 312.0, PeakFP32TFLOPS: 19.5, PeakHBMBandwidthGBs: 2039.0},
	},
	{
		matchAll: []string{"a100", "40gb"},
		spec:     GPUSpec{Name: "NVIDIA A100 40GB", ComputeCap: "sm_80", PeakFP16TFLOPS: 312.0, PeakFP32TFLOPS: 19.5, PeakHBMBandwidthGBs: 1555.0},
	},
	{
		matchAll: []string{"a100"},
		spec:     GPUSpec{Name: "NVIDIA A100 80GB", ComputeCap: "sm_80", PeakFP16TFLOPS: 312.0, PeakFP32TFLOPS: 19.5, PeakHBMBandwidthGBs: 1935.0},
	},
	{
		matchAll: []string{"l40s"},
		spec:     GPUSpec{Name: "NVIDIA L40S", ComputeCap: "sm_89", PeakFP16TFLOPS: 362.0, PeakFP32TFLOPS: 91.6, PeakHBMBandwidthGBs: 864.0},
	},
	{
		matchAll: []string{"l40"},
		spec:     GPUSpec{Name: "NVIDIA L40", ComputeCap: "sm_89", PeakFP16TFLOPS: 181.0, PeakFP32TFLOPS: 90.5, PeakHBMBandwidthGBs: 864.0},
	},
	{
		matchAll: []string{"l4"},
		spec:     GPUSpec{Name: "NVIDIA L4", ComputeCap: "sm_89", PeakFP16TFLOPS: 121.0, PeakFP32TFLOPS: 30.3, PeakHBMBandwidthGBs: 300.0},
	},
	{
		matchAll: []string{"t4"},
		spec:     GPUSpec{Name: "NVIDIA Tesla T4", ComputeCap: "sm_75", PeakFP16TFLOPS: 65.0, PeakFP32TFLOPS: 8.1, PeakHBMBandwidthGBs: 300.0},
	},
	{
		matchAll: []string{"a10g"},
		spec:     GPUSpec{Name: "NVIDIA A10G", ComputeCap: "sm_86", PeakFP16TFLOPS: 125.0, PeakFP32TFLOPS: 31.2, PeakHBMBandwidthGBs: 600.0},
	},
	{
		matchAll: []string{"v100"},
		spec:     GPUSpec{Name: "NVIDIA V100", ComputeCap: "sm_70", PeakFP16TFLOPS: 125.0, PeakFP32TFLOPS: 15.7, PeakHBMBandwidthGBs: 900.0},
	},
	{
		matchAll: []string{"5090"},
		spec:     GPUSpec{Name: "NVIDIA GeForce RTX 5090", ComputeCap: "sm_120", PeakFP16TFLOPS: 419.0, PeakFP32TFLOPS: 104.8, PeakHBMBandwidthGBs: 1792.0},
	},
	{
		matchAll: []string{"4090"},
		spec:     GPUSpec{Name: "NVIDIA GeForce RTX 4090", ComputeCap: "sm_89", PeakFP16TFLOPS: 330.0, PeakFP32TFLOPS: 82.6, PeakHBMBandwidthGBs: 1008.0},
	},
	{
		matchAll: []string{"3090"},
		spec:     GPUSpec{Name: "NVIDIA GeForce RTX 3090", ComputeCap: "sm_86", PeakFP16TFLOPS: 142.0, PeakFP32TFLOPS: 35.6, PeakHBMBandwidthGBs: 936.0},
	},
}

// ResolveGPUSpec matches a trace DeviceProperty against known NVIDIA datacenter/workstation GPUs,
// falling back to a conservative hardware estimate from SM count, compute capability, and memory bus.
func ResolveGPUSpec(dp *trace.DeviceProperty) (GPUSpec, bool) {
	if dp == nil {
		return GPUSpec{}, false
	}
	lower := strings.ToLower(strings.TrimSpace(dp.Name))
	for _, entry := range gpuSpecRegistry {
		ok := true
		for _, tok := range entry.matchAll {
			if !strings.Contains(lower, tok) {
				ok = false
				break
			}
		}
		if ok {
			sp := entry.spec
			if dp.Name != "" {
				sp.Name = dp.Name
			}
			if dp.ComputeMajor > 0 {
				sp.ComputeCap = fmt.Sprintf("sm_%d%d", dp.ComputeMajor, dp.ComputeMinor)
			}
			sp.RidgePointFP16 = sanitizeFloat(sp.PeakFP16TFLOPS * 1000.0 / sp.PeakHBMBandwidthGBs)
			sp.RidgePointFP32 = sanitizeFloat(sp.PeakFP32TFLOPS * 1000.0 / sp.PeakHBMBandwidthGBs)
			sp.Source = "spec_registry"
			return sp, true
		}
	}

	// Fallback estimation from DeviceProperty fields.
	if dp.NumSMs <= 0 && dp.MemoryClockRate <= 0 {
		return GPUSpec{}, false
	}
	smCount := float64(dp.NumSMs)
	if smCount <= 0 {
		smCount = 40
	}
	clockGHz := 1.5
	if dp.ClockRate > 0 {
		clockGHz = float64(dp.ClockRate) / 1e6
	}
	// FP32 CUDA cores per SM and FP16 Tensor Core ops/cycle/SM by architecture.
	fp32CoresPerSM := 64.0
	fp16OpsPerCyclePerSM := 512.0
	switch {
	case dp.ComputeMajor >= 10:
		fp32CoresPerSM = 128.0
		fp16OpsPerCyclePerSM = 4096.0
	case dp.ComputeMajor == 9:
		fp32CoresPerSM = 128.0
		fp16OpsPerCyclePerSM = 2048.0
	case dp.ComputeMajor == 8 && dp.ComputeMinor == 0:
		fp32CoresPerSM = 64.0
		fp16OpsPerCyclePerSM = 1024.0
	case dp.ComputeMajor == 8:
		fp32CoresPerSM = 128.0
		fp16OpsPerCyclePerSM = 512.0
	case dp.ComputeMajor == 7:
		fp32CoresPerSM = 64.0
		fp16OpsPerCyclePerSM = 512.0
	}
	peakFP32 := smCount * fp32CoresPerSM * 2.0 * clockGHz / 1000.0
	peakFP16 := smCount * fp16OpsPerCyclePerSM * 2.0 * clockGHz / 1000.0

	bwGBs := 300.0
	if dp.MemoryClockRate > 0 && dp.MemoryBusWidth > 0 {
		// DDR/GDDR/HBM effective GB/s = memClock(kHz) * 1e3 * 2 * (busWidth/8) / 1e9
		bwGBs = float64(dp.MemoryClockRate) * 2.0 * float64(dp.MemoryBusWidth) / 8.0 / 1e6
	} else if dp.ComputeMajor >= 9 {
		bwGBs = 2000.0
	} else if dp.ComputeMajor == 8 && dp.ComputeMinor == 0 {
		bwGBs = 1555.0
	} else if dp.ComputeMajor == 8 {
		bwGBs = 600.0
	}

	name := dp.Name
	if name == "" {
		name = fmt.Sprintf("GPU (%d SMs)", dp.NumSMs)
	}
	cc := ""
	if dp.ComputeMajor > 0 {
		cc = fmt.Sprintf("sm_%d%d", dp.ComputeMajor, dp.ComputeMinor)
	}
	sp := GPUSpec{
		Name:                name,
		ComputeCap:          cc,
		PeakFP16TFLOPS:      sanitizeFloat(peakFP16),
		PeakFP32TFLOPS:      sanitizeFloat(peakFP32),
		PeakHBMBandwidthGBs: sanitizeFloat(bwGBs),
		RidgePointFP16:      sanitizeFloat(peakFP16 * 1000.0 / bwGBs),
		RidgePointFP32:      sanitizeFloat(peakFP32 * 1000.0 / bwGBs),
		Source:              "device_props_estimate",
	}
	return sp, true
}

// buildRooflineSummary estimates FLOPs, bytes, arithmetic intensity, and hardware MFU/bandwidth
// utilization for GPU compute kernels attributed to shape-annotated PyTorch CPU operators.
func buildRooflineSummary(tr *trace.Trace, idx *correlate.Index, gpuIncluded []bool, clipWindows []Interval) RooflineSummary {
	if len(tr.DeviceProps) == 0 {
		return RooflineSummary{}
	}
	spec, ok := ResolveGPUSpec(&tr.DeviceProps[0])
	if !ok {
		return RooflineSummary{}
	}

	events := tr.Events
	// Group included GPU compute kernels by their owning CPU op so multi-kernel ops
	// (e.g., split-K GEMM or flash-attention + helper) never double-count FLOPs.
	type opGPUExec struct {
		totalDurUs     float64
		primaryKernIdx int32
		primaryKernDur float64
	}
	byOp := make(map[int32]*opGPUExec, 256)

	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete || ev.Kind != trace.KindKernel || ev.KernelClass != trace.ClassCompute || ev.Dur <= 0 {
			continue
		}
		if len(clipWindows) > 0 && !gpuIncluded[i] {
			continue
		}
		dur := ev.Dur
		if len(clipWindows) > 0 {
			dur = intersectSingleWindow(clipWindows, ev.TS, ev.End())
			if dur <= 0 {
				continue
			}
		}
		owner := idx.OwnerCPUOp[i]
		if owner < 0 {
			continue
		}
		// Walk up at most 1 CPU op hop if the direct owner has no Input Dims (e.g. wrapper);
		// skip ops with no Input Dims altogether to avoid unnecessary map allocations on large traces.
		if events[owner].InputDimsID == 0 {
			if p := idx.ParentIdx[owner]; p >= 0 && events[p].Kind == trace.KindCPUOp && events[p].InputDimsID != 0 {
				owner = p
			} else {
				continue
			}
		}
		exec, exists := byOp[owner]
		if !exists {
			exec = &opGPUExec{primaryKernIdx: int32(i), primaryKernDur: dur}
			byOp[owner] = exec
		}
		exec.totalDurUs += dur
		if dur > exec.primaryKernDur {
			exec.primaryKernDur = dur
			exec.primaryKernIdx = int32(i)
		}
	}

	type pointKey struct {
		kernelName string
		ownerOp    string
		precision  string
	}
	type pointAcc struct {
		key       pointKey
		calls     int
		totalUs   float64
		flops     float64
		bytes     float64
		dimsSamp  string
		maxCallUs float64
	}
	accMap := make(map[pointKey]*pointAcc, 64)

	for opIdx, exec := range byOp {
		opEv := &events[opIdx]
		if opEv.InputDimsID == 0 || exec.totalDurUs <= 0 {
			continue
		}
		opName := tr.EventName(*opEv)
		dimsStr := tr.Strings.Get(opEv.InputDimsID)
		if dimsStr == "" {
			continue
		}
		kernName := tr.EventName(events[exec.primaryKernIdx])
		prec, elemBytes := inferKernelPrecision(kernName, opName)
		flops, memBytes, ok := estimateOpFLOPsAndBytes(opName, dimsStr, elemBytes)
		if !ok || flops <= 0 || memBytes <= 0 {
			continue
		}

		pk := pointKey{kernelName: kernName, ownerOp: opName, precision: prec}
		a, exists := accMap[pk]
		if !exists {
			a = &pointAcc{key: pk}
			accMap[pk] = a
		}
		a.calls++
		a.totalUs += exec.totalDurUs
		a.flops += flops
		a.bytes += memBytes
		if exec.totalDurUs > a.maxCallUs || a.dimsSamp == "" {
			a.maxCallUs = exec.totalDurUs
			a.dimsSamp = dimsStr
		}
	}

	if len(accMap) == 0 {
		return RooflineSummary{
			HasRoofline: false,
			GPU:         spec,
		}
	}

	points := make([]RooflinePoint, 0, len(accMap))
	var totalFLOPs, totalUs, totalBytes, mfuWeightSum float64
	var compBound, memBound int

	for _, a := range accMap {
		ai := a.flops / a.bytes
		// TFLOPS = FLOPs / (us * 1e6)
		achTFLOPS := a.flops / (a.totalUs * 1e6)
		// GB/s = Bytes / (us * 1000)
		achBW := a.bytes / (a.totalUs * 1000.0)

		peakTFLOPS := spec.PeakFP32TFLOPS
		ridge := spec.RidgePointFP32
		if a.key.precision == "fp16" || a.key.precision == "bf16" || a.key.precision == "fp8" {
			peakTFLOPS = spec.PeakFP16TFLOPS
			ridge = spec.RidgePointFP16
			if a.key.precision == "fp8" && spec.ComputeCap >= "sm_89" {
				peakTFLOPS = spec.PeakFP16TFLOPS * 2.0
				ridge = peakTFLOPS * 1000.0 / spec.PeakHBMBandwidthGBs
			}
		}

		roofTFLOPS := math.Min(peakTFLOPS, ai*spec.PeakHBMBandwidthGBs/1000.0)
		mfuPct := 0.0
		if peakTFLOPS > 0 {
			mfuPct = achTFLOPS / peakTFLOPS * 100.0
		}
		bwPct := 0.0
		if spec.PeakHBMBandwidthGBs > 0 {
			bwPct = achBW / spec.PeakHBMBandwidthGBs * 100.0
		}

		bound := "memory_bound"
		if ai >= ridge {
			bound = "compute_bound"
			compBound++
		} else {
			memBound++
		}

		totalFLOPs += a.flops
		totalUs += a.totalUs
		totalBytes += a.bytes
		mfuWeightSum += mfuPct * a.totalUs

		points = append(points, RooflinePoint{
			KernelName:           a.key.kernelName,
			OwnerOp:              a.key.ownerOp,
			Precision:            a.key.precision,
			Calls:                a.calls,
			TotalUs:              sanitizeFloat(a.totalUs),
			TotalFLOPs:           sanitizeFloat(a.flops),
			TotalBytes:           sanitizeFloat(a.bytes),
			ArithmeticIntensity:  sanitizeFloat(ai),
			AchievedTFLOPS:       sanitizeFloat(achTFLOPS),
			AchievedBandwidthGBs: sanitizeFloat(achBW),
			HardwareMFUPct:       sanitizeFloat(mfuPct),
			BandwidthUtilPct:     sanitizeFloat(bwPct),
			RoofTFLOPS:           sanitizeFloat(roofTFLOPS),
			Bound:                bound,
			InputDimsSample:      a.dimsSamp,
		})
	}

	sort.Slice(points, func(i, j int) bool {
		if points[i].TotalUs != points[j].TotalUs {
			return points[i].TotalUs > points[j].TotalUs
		}
		return points[i].KernelName < points[j].KernelName
	})

	weightedTFLOPS := 0.0
	weightedMFU := 0.0
	if totalUs > 0 {
		weightedTFLOPS = totalFLOPs / (totalUs * 1e6)
		weightedMFU = mfuWeightSum / totalUs
	}
	meanAI := 0.0
	if totalBytes > 0 {
		meanAI = totalFLOPs / totalBytes
	}

	return RooflineSummary{
		HasRoofline:       true,
		GPU:               spec,
		AnalyzedKernels:   len(points),
		ComputeBoundCount: compBound,
		MemoryBoundCount:  memBound,
		TotalFLOPs:        sanitizeFloat(totalFLOPs),
		TotalKernelUs:     sanitizeFloat(totalUs),
		WeightedTFLOPS:    sanitizeFloat(weightedTFLOPS),
		WeightedMFUPct:    sanitizeFloat(weightedMFU),
		MeanIntensity:     sanitizeFloat(meanAI),
		Points:            points,
	}
}

func inferKernelPrecision(kernelName, opName string) (string, float64) {
	lk := strings.ToLower(kernelName)
	switch {
	case strings.Contains(lk, "fp8") || strings.Contains(lk, "e4m3") || strings.Contains(lk, "e5m2"):
		return "fp8", 1.0
	case strings.Contains(lk, "bf16") || strings.Contains(lk, "bfloat16"):
		return "bf16", 2.0
	case strings.Contains(lk, "fp16") || strings.Contains(lk, "f16") || strings.Contains(lk, "half") ||
		strings.Contains(lk, "h884") || strings.Contains(lk, "h168") || strings.Contains(lk, "s168") ||
		strings.Contains(lk, "nvjet_hsh") || strings.Contains(lk, "nvjet_hss") || strings.Contains(lk, "hgemm"):
		return "fp16", 2.0
	case strings.Contains(lk, "fp32") || strings.Contains(lk, "f32") || strings.Contains(lk, "sgemm") || strings.Contains(lk, "float"):
		return "fp32", 4.0
	case strings.Contains(lk, "fp64") || strings.Contains(lk, "f64") || strings.Contains(lk, "dgemm"):
		return "fp32", 8.0
	default:
		// Triton or generic GEMM/attention kernels without explicit dtype tag default to FP16 if attention, else FP32.
		if strings.Contains(strings.ToLower(opName), "attention") {
			return "fp16", 2.0
		}
		return "fp32", 4.0
	}
}

// estimateOpFLOPsAndBytes parses Kineto's "Input Dims" JSON array string (e.g. "[[3072, 512], [512, 2048]]")
// and returns (FLOPs, memoryBytes, ok) for core DL/LLM operators.
func estimateOpFLOPsAndBytes(opName, dimsStr string, elemBytes float64) (float64, float64, bool) {
	dims := parseInputDims(dimsStr)
	if len(dims) == 0 {
		return 0, 0, false
	}

	switch opName {
	case "aten::mm":
		if len(dims) >= 2 && len(dims[0]) == 2 && len(dims[1]) == 2 {
			m, k := dims[0][0], dims[0][1]
			k2, n := dims[1][0], dims[1][1]
			if m > 0 && k > 0 && n > 0 && k == k2 {
				flops := 2.0 * float64(m) * float64(n) * float64(k)
				bytes := elemBytes * float64(m*k+k*n+m*n)
				return flops, bytes, true
			}
		}

	case "aten::addmm":
		// dims = [[bias], [M, K], [K, N], ...]
		if len(dims) >= 3 && len(dims[1]) == 2 && len(dims[2]) == 2 {
			m, k := dims[1][0], dims[1][1]
			k2, n := dims[2][0], dims[2][1]
			if m > 0 && k > 0 && n > 0 && k == k2 {
				flops := 2.0 * float64(m) * float64(n) * float64(k)
				biasElems := prodDims(dims[0])
				if biasElems <= 0 {
					biasElems = n
				}
				bytes := elemBytes * float64(m*k+k*n+m*n+biasElems)
				return flops, bytes, true
			}
		}

	case "aten::bmm":
		// dims = [[B, M, K], [B, K, N]]
		if len(dims) >= 2 && len(dims[0]) == 3 && len(dims[1]) == 3 {
			b, m, k := dims[0][0], dims[0][1], dims[0][2]
			b2, k2, n := dims[1][0], dims[1][1], dims[1][2]
			if b > 0 && m > 0 && k > 0 && n > 0 && b == b2 && k == k2 {
				flops := 2.0 * float64(b) * float64(m) * float64(n) * float64(k)
				bytes := elemBytes * float64(b) * float64(m*k+k*n+m*n)
				return flops, bytes, true
			}
		}

	case "aten::linear":
		// dims = [[..., K], [N, K], [optional bias]]
		if len(dims) >= 2 && len(dims[0]) >= 2 && len(dims[1]) == 2 {
			k := dims[0][len(dims[0])-1]
			m := prodDims(dims[0][:len(dims[0])-1])
			n, k2 := dims[1][0], dims[1][1]
			if m > 0 && k > 0 && n > 0 && k == k2 {
				flops := 2.0 * float64(m) * float64(n) * float64(k)
				bytes := elemBytes * float64(m*k+n*k+m*n)
				return flops, bytes, true
			}
		}

	case "aten::matmul":
		if len(dims) >= 2 && len(dims[0]) >= 2 && len(dims[1]) >= 2 {
			a, b := dims[0], dims[1]
			k := a[len(a)-1]
			m := a[len(a)-2]
			k2 := b[len(b)-2]
			n := b[len(b)-1]
			if m > 0 && k > 0 && n > 0 && k == k2 {
				batchA := prodDims(a[:len(a)-2])
				if batchA <= 0 {
					batchA = 1
				}
				batchB := prodDims(b[:len(b)-2])
				if batchB <= 0 {
					batchB = 1
				}
				batch := batchA
				if batchB > batch {
					batch = batchB
				}
				flops := 2.0 * float64(batch) * float64(m) * float64(n) * float64(k)
				bytes := elemBytes * (float64(batchA*m*k) + float64(batchB*k*n) + float64(batch*m*n))
				return flops, bytes, true
			}
		}

	case "aten::_scaled_dot_product_flash_attention",
		"aten::_scaled_dot_product_efficient_attention",
		"aten::_scaled_dot_product_cudnn_attention",
		"aten::scaled_dot_product_attention",
		"aten::_efficient_attention_forward",
		"aten::_flash_attention_forward",
		"aten::_scaled_dot_product_flash_attention_backward",
		"aten::_scaled_dot_product_efficient_attention_backward",
		"aten::_efficient_attention_backward",
		"aten::_flash_attention_backward":
		// Locate Q and K 4D shapes.
		var q, k []int64
		for _, d := range dims {
			if len(d) == 4 && d[0] > 0 && d[1] > 0 && d[2] > 0 && d[3] > 0 {
				if q == nil {
					q = d
				} else if k == nil {
					k = d
					break
				}
			}
		}
		if q != nil {
			if k == nil {
				k = q
			}
			var b, h, sq, sk, d int64
			// aten::_efficient_attention_* uses [B, S, H, D]; aten::_scaled_dot_product_* uses [B, H, S, D].
			if strings.Contains(opName, "_efficient_attention_") || strings.Contains(opName, "_flash_attention_") {
				b, sq, h, d = q[0], q[1], q[2], q[3]
				sk = k[1]
			} else {
				b, h, sq, d = q[0], q[1], q[2], q[3]
				sk = k[2]
			}
			if b > 0 && h > 0 && sq > 0 && sk > 0 && d > 0 {
				isBwd := strings.HasSuffix(opName, "_backward")
				// Forward: 4*B*H*Sq*Sk*D FLOPs, IO-aware Flash/MemEff reads Q,K,V and writes O.
				// Backward: ~10*B*H*Sq*Sk*D FLOPs (2.5x fwd), reads Q,K,V,O,dO and writes dQ,dK,dV.
				if isBwd {
					flops := 10.0 * float64(b) * float64(h) * float64(sq) * float64(sk) * float64(d)
					bytes := elemBytes * float64(b*h*d) * float64(4*sq+4*sk)
					return flops, bytes, true
				}
				flops := 4.0 * float64(b) * float64(h) * float64(sq) * float64(sk) * float64(d)
				bytes := elemBytes * float64(b*h*d) * float64(2*sq+2*sk)
				return flops, bytes, true
			}
		}

	case "aten::native_layer_norm", "aten::layer_norm", "aten::rms_norm":
		if n := prodDims(dims[0]); n > 0 {
			flops := 7.0 * float64(n)
			bytes := elemBytes * 2.0 * float64(n)
			return flops, bytes, true
		}

	case "aten::add", "aten::add_", "aten::mul", "aten::mul_", "aten::sub", "aten::div":
		if n := prodDims(dims[0]); n > 0 {
			tensorCount := 2.0
			if len(dims) >= 2 && prodDims(dims[1]) == n {
				tensorCount = 3.0
			}
			return float64(n), elemBytes * tensorCount * float64(n), true
		}

	case "aten::gelu", "aten::silu", "aten::relu", "aten::relu_", "aten::native_dropout", "aten::_softmax":
		if n := prodDims(dims[0]); n > 0 {
			flopsPerElem := 1.0
			if opName == "aten::gelu" || opName == "aten::silu" || opName == "aten::_softmax" {
				flopsPerElem = 4.0
			}
			return flopsPerElem * float64(n), elemBytes * 2.0 * float64(n), true
		}
	}

	return 0, 0, false
}

// parseInputDims parses nested integer lists like "[[3072, 512], [512, 2048], []]".
func parseInputDims(s string) [][]int64 {
	var out [][]int64
	var cur []int64
	inSub := false
	numStart := -1
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c == '[':
			if inSub {
				// deeper nesting not expected; ignore
			} else if i > 0 {
				inSub = true
				cur = cur[:0]
			}
		case c == ']':
			if numStart >= 0 && inSub {
				if v, err := strconv.ParseInt(s[numStart:i], 10, 64); err == nil {
					cur = append(cur, v)
				}
				numStart = -1
			}
			if inSub {
				cp := make([]int64, len(cur))
				copy(cp, cur)
				out = append(out, cp)
				inSub = false
			}
		case (c >= '0' && c <= '9') || c == '-':
			if inSub && numStart < 0 {
				numStart = i
			}
		default:
			if numStart >= 0 && inSub {
				if v, err := strconv.ParseInt(s[numStart:i], 10, 64); err == nil {
					cur = append(cur, v)
				}
				numStart = -1
			}
		}
	}
	return out
}

func prodDims(d []int64) int64 {
	if len(d) == 0 {
		return 0
	}
	var p int64 = 1
	for _, v := range d {
		if v <= 0 {
			return 0
		}
		if p > math.MaxInt64/v {
			return 0
		}
		p *= v
	}
	return p
}
