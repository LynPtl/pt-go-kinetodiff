package analyze

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/correlate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

// GPUSpec describes hardware roofline ceilings for a GPU architecture.
type GPUSpec struct {
	Name                string  `json:"name"`
	ComputeCap          string  `json:"compute_cap,omitempty"`
	ComputeCapNum       int     `json:"compute_cap_num,omitempty"` // major*10 + minor (e.g. 75, 80, 89, 90, 100, 120)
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
	Precision            string  `json:"precision"` // "fp16", "bf16", "tf32", "fp32", "fp64", "fp8"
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
// Note: A100 40GB MUST precede A100 SXM so A100-SXM4-40GB gets 1555 GB/s rather than 80GB SXM's 2039 GB/s (P2-4).
var gpuSpecRegistry = []gpuSpecEntry{
	{
		matchAll: []string{"b200"},
		spec:     GPUSpec{Name: "NVIDIA B200", ComputeCap: "sm_100", ComputeCapNum: 100, PeakFP16TFLOPS: 2250.0, PeakFP32TFLOPS: 80.0, PeakHBMBandwidthGBs: 8000.0},
	},
	{
		matchAll: []string{"h200"},
		spec:     GPUSpec{Name: "NVIDIA H200", ComputeCap: "sm_90", ComputeCapNum: 90, PeakFP16TFLOPS: 989.0, PeakFP32TFLOPS: 67.0, PeakHBMBandwidthGBs: 4800.0},
	},
	{
		matchAll: []string{"h100", "sxm"},
		spec:     GPUSpec{Name: "NVIDIA H100 SXM", ComputeCap: "sm_90", ComputeCapNum: 90, PeakFP16TFLOPS: 989.0, PeakFP32TFLOPS: 67.0, PeakHBMBandwidthGBs: 3350.0},
	},
	{
		matchAll: []string{"h100", "hbm3"},
		spec:     GPUSpec{Name: "NVIDIA H100 SXM", ComputeCap: "sm_90", ComputeCapNum: 90, PeakFP16TFLOPS: 989.0, PeakFP32TFLOPS: 67.0, PeakHBMBandwidthGBs: 3350.0},
	},
	{
		matchAll: []string{"h100"},
		spec:     GPUSpec{Name: "NVIDIA H100 PCIe", ComputeCap: "sm_90", ComputeCapNum: 90, PeakFP16TFLOPS: 756.0, PeakFP32TFLOPS: 51.0, PeakHBMBandwidthGBs: 2000.0},
	},
	{
		matchAll: []string{"a100", "40gb"},
		spec:     GPUSpec{Name: "NVIDIA A100 40GB", ComputeCap: "sm_80", ComputeCapNum: 80, PeakFP16TFLOPS: 312.0, PeakFP32TFLOPS: 19.5, PeakHBMBandwidthGBs: 1555.0},
	},
	{
		matchAll: []string{"a100", "sxm"},
		spec:     GPUSpec{Name: "NVIDIA A100 SXM", ComputeCap: "sm_80", ComputeCapNum: 80, PeakFP16TFLOPS: 312.0, PeakFP32TFLOPS: 19.5, PeakHBMBandwidthGBs: 2039.0},
	},
	{
		matchAll: []string{"a100"},
		spec:     GPUSpec{Name: "NVIDIA A100 80GB", ComputeCap: "sm_80", ComputeCapNum: 80, PeakFP16TFLOPS: 312.0, PeakFP32TFLOPS: 19.5, PeakHBMBandwidthGBs: 1935.0},
	},
	{
		matchAll: []string{"l40s"},
		spec:     GPUSpec{Name: "NVIDIA L40S", ComputeCap: "sm_89", ComputeCapNum: 89, PeakFP16TFLOPS: 362.0, PeakFP32TFLOPS: 91.6, PeakHBMBandwidthGBs: 864.0},
	},
	{
		matchAll: []string{"l40"},
		spec:     GPUSpec{Name: "NVIDIA L40", ComputeCap: "sm_89", ComputeCapNum: 89, PeakFP16TFLOPS: 181.0, PeakFP32TFLOPS: 90.5, PeakHBMBandwidthGBs: 864.0},
	},
	{
		matchAll: []string{"l4"},
		spec:     GPUSpec{Name: "NVIDIA L4", ComputeCap: "sm_89", ComputeCapNum: 89, PeakFP16TFLOPS: 121.0, PeakFP32TFLOPS: 30.3, PeakHBMBandwidthGBs: 300.0},
	},
	{
		matchAll: []string{"t4"},
		spec:     GPUSpec{Name: "NVIDIA Tesla T4", ComputeCap: "sm_75", ComputeCapNum: 75, PeakFP16TFLOPS: 65.0, PeakFP32TFLOPS: 8.1, PeakHBMBandwidthGBs: 300.0},
	},
	{
		matchAll: []string{"a10g"},
		spec:     GPUSpec{Name: "NVIDIA A10G", ComputeCap: "sm_86", ComputeCapNum: 86, PeakFP16TFLOPS: 125.0, PeakFP32TFLOPS: 31.2, PeakHBMBandwidthGBs: 600.0},
	},
	{
		matchAll: []string{"v100"},
		spec:     GPUSpec{Name: "NVIDIA V100", ComputeCap: "sm_70", ComputeCapNum: 70, PeakFP16TFLOPS: 125.0, PeakFP32TFLOPS: 15.7, PeakHBMBandwidthGBs: 900.0},
	},
	{
		matchAll: []string{"5090"},
		spec:     GPUSpec{Name: "NVIDIA GeForce RTX 5090", ComputeCap: "sm_120", ComputeCapNum: 120, PeakFP16TFLOPS: 419.0, PeakFP32TFLOPS: 104.8, PeakHBMBandwidthGBs: 1792.0},
	},
	{
		matchAll: []string{"4090"},
		spec:     GPUSpec{Name: "NVIDIA GeForce RTX 4090", ComputeCap: "sm_89", ComputeCapNum: 89, PeakFP16TFLOPS: 330.0, PeakFP32TFLOPS: 82.6, PeakHBMBandwidthGBs: 1008.0},
	},
	{
		matchAll: []string{"3090"},
		spec:     GPUSpec{Name: "NVIDIA GeForce RTX 3090", ComputeCap: "sm_86", ComputeCapNum: 86, PeakFP16TFLOPS: 142.0, PeakFP32TFLOPS: 35.6, PeakHBMBandwidthGBs: 936.0},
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
				sp.ComputeCapNum = dp.ComputeMajor*10 + dp.ComputeMinor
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
	// Separate consumer Blackwell sm_120 (ComputeMajor==12) from datacenter Blackwell B200 sm_100 (P2-4).
	fp32CoresPerSM := 64.0
	fp16OpsPerCyclePerSM := 512.0
	switch {
	case dp.ComputeMajor == 12:
		fp32CoresPerSM = 128.0
		fp16OpsPerCyclePerSM = 1024.0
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
	} else if dp.ComputeMajor == 12 {
		bwGBs = 1000.0
	} else if dp.ComputeMajor >= 10 {
		bwGBs = 4000.0
	} else if dp.ComputeMajor == 9 {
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
	ccNum := 0
	if dp.ComputeMajor > 0 {
		cc = fmt.Sprintf("sm_%d%d", dp.ComputeMajor, dp.ComputeMinor)
		ccNum = dp.ComputeMajor*10 + dp.ComputeMinor
	}
	sp := GPUSpec{
		Name:                name,
		ComputeCap:          cc,
		ComputeCapNum:       ccNum,
		PeakFP16TFLOPS:      sanitizeFloat(peakFP16),
		PeakFP32TFLOPS:      sanitizeFloat(peakFP32),
		PeakHBMBandwidthGBs: sanitizeFloat(bwGBs),
		RidgePointFP16:      sanitizeFloat(peakFP16 * 1000.0 / bwGBs),
		RidgePointFP32:      sanitizeFloat(peakFP32 * 1000.0 / bwGBs),
		Source:              "device_props_estimate",
	}
	return sp, true
}

func isLayoutOrCopyOp(opName string) bool {
	switch opName {
	case "aten::t", "aten::contiguous", "aten::view", "aten::reshape",
		"aten::transpose", "aten::permute", "aten::copy_", "aten::clone",
		"aten::expand", "aten::as_strided", "aten::to", "aten::_to_copy",
		"aten::slice", "aten::select", "aten::unsqueeze", "aten::squeeze":
		return true
	}
	return false
}

// buildRooflineSummary estimates FLOPs, bytes, arithmetic intensity, and hardware MFU/bandwidth
// utilization for GPU compute kernels attributed to shape-annotated PyTorch CPU operators.
func buildRooflineSummary(tr *trace.Trace, idx *correlate.Index, devPropsByID map[int32]*trace.DeviceProperty, gpuIncluded []bool, clipWindows []Interval) RooflineSummary {
	if len(tr.DeviceProps) == 0 {
		return RooflineSummary{}
	}
	primarySpec, ok := ResolveGPUSpec(&tr.DeviceProps[0])
	if !ok {
		return RooflineSummary{}
	}
	// Resolve per-device GPUSpec map for heterogeneous multi-GPU traces (P2-4).
	devSpecs := make(map[int32]GPUSpec, len(devPropsByID))
	for id, dp := range devPropsByID {
		if sp, spOK := ResolveGPUSpec(dp); spOK {
			devSpecs[id] = sp
		}
	}

	events := tr.Events

	// Pass 1 (P0-1 & P1-1): Only allocate parentHasSizedChild if at least one compute kernel
	// has a direct owner with InputDimsID == 0 (fallback candidate). Saves huge map allocs otherwise!
	hasFallbackCandidate := false
	sizedOpCount := 0
	for i := range events {
		ev := &events[i]
		if ev.Phase != trace.PhaseComplete || ev.Kind != trace.KindKernel || ev.KernelClass != trace.ClassCompute || ev.Dur <= 0 {
			continue
		}
		if len(clipWindows) > 0 && !gpuIncluded[i] {
			continue
		}
		owner := idx.OwnerCPUOp[i]
		if owner < 0 {
			continue
		}
		if events[owner].InputDimsID == 0 {
			hasFallbackCandidate = true
		} else {
			sizedOpCount++
		}
	}
	if sizedOpCount == 0 && !hasFallbackCandidate {
		return RooflineSummary{
			HasRoofline: false,
			GPU:         primarySpec,
		}
	}

	var parentHasSizedChild []bool
	if hasFallbackCandidate {
		parentHasSizedChild = make([]bool, len(events))
		for i := range events {
			ev := &events[i]
			if ev.Phase != trace.PhaseComplete || ev.Kind != trace.KindKernel || ev.KernelClass != trace.ClassCompute || ev.Dur <= 0 {
				continue
			}
			if len(clipWindows) > 0 && !gpuIncluded[i] {
				continue
			}
			owner := idx.OwnerCPUOp[i]
			if owner >= 0 && events[owner].InputDimsID != 0 {
				if p := idx.ParentIdx[owner]; p >= 0 && events[p].Kind == trace.KindCPUOp {
					parentHasSizedChild[p] = true
				}
			}
		}
	}

	// Pass 2 (P1-1): Group included GPU compute kernels by their owning CPU op using a zero-initialized
	// flat []int32 slot table (1-based: 0 = unset) + flat []opGPUExec slice — ZERO hash maps, ZERO per-op allocs!
	type opGPUExec struct {
		opIdx          int32
		totalDurUs     float64
		primaryKernIdx int32
		primaryKernDur float64
		devID          int32
	}
	execs := make([]opGPUExec, 0, min(sizedOpCount+16, len(events)/4+16))
	opSlot := make([]int32, len(events)) // 1-based index into execs; 0 = unset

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
		// Walk up at most 1 CPU op hop ONLY if direct owner has no Input Dims, is NOT a layout/copy op,
		// and its parent does NOT already own a sized child launching compute kernels (P0-1).
		if events[owner].InputDimsID == 0 {
			if !hasFallbackCandidate {
				continue
			}
			p := idx.ParentIdx[owner]
			if p < 0 || events[p].Kind != trace.KindCPUOp || events[p].InputDimsID == 0 {
				continue
			}
			if parentHasSizedChild[p] {
				continue
			}
			if isLayoutOrCopyOp(tr.EventName(events[owner])) {
				continue
			}
			owner = p
		}
		dev := ev.Device
		if !ev.HasDevice() {
			dev = 0
		}
		if slot1 := opSlot[owner]; slot1 > 0 {
			e := &execs[slot1-1]
			e.totalDurUs += dur
			if dur > e.primaryKernDur {
				e.primaryKernDur = dur
				e.primaryKernIdx = int32(i)
				e.devID = dev
			}
		} else {
			execs = append(execs, opGPUExec{
				opIdx:          owner,
				totalDurUs:     dur,
				primaryKernIdx: int32(i),
				primaryKernDur: dur,
				devID:          dev,
			})
			opSlot[owner] = int32(len(execs))
		}
	}

	if len(execs) == 0 {
		return RooflineSummary{
			HasRoofline: false,
			GPU:         primarySpec,
		}
	}

	// Pass 3 (P1-1): Memoize FLOP/byte estimation by interned (opNameID, inputDimsID, inputDtype, kernNameID)
	// so parseInputDims and precision inference run once per distinct shape tuple instead of per op instance!
	type estKey struct {
		opNameID    uint32
		inputDimsID uint32
		inputDtype  trace.InputDtype
		kernNameID  uint32
	}
	type estVal struct {
		prec  string
		flops float64
		bytes float64
		ok    bool
	}
	estCache := make(map[estKey]estVal, 64)

	type pointKey struct {
		kernNameID uint32
		opNameID   uint32
		precision  string
		devID      int32
	}
	type pointAcc struct {
		key       pointKey
		calls     int
		totalUs   float64
		flops     float64
		bytes     float64
		dimsID    uint32
		maxCallUs float64
	}
	accMap := make(map[pointKey]*pointAcc, 64)

	for i := range execs {
		exec := &execs[i]
		opEv := &events[exec.opIdx]
		if opEv.InputDimsID == 0 || exec.totalDurUs <= 0 {
			continue
		}
		kernEv := &events[exec.primaryKernIdx]
		ek := estKey{
			opNameID:    opEv.NameID,
			inputDimsID: opEv.InputDimsID,
			inputDtype:  opEv.InputDtype,
			kernNameID:  kernEv.NameID,
		}
		evEst, cached := estCache[ek]
		if !cached {
			opName := tr.Strings.Get(opEv.NameID)
			dimsStr := tr.Strings.Get(opEv.InputDimsID)
			kernName := tr.Strings.Get(kernEv.NameID)
			prec, elemBytes := resolveKernelPrecision(opEv.InputDtype, kernName, opName)
			flops, memBytes, estOK := estimateOpFLOPsAndBytes(opName, dimsStr, elemBytes)
			if !estOK || flops <= 0 || memBytes <= 0 || math.IsNaN(flops) || math.IsInf(flops, 0) || math.IsNaN(memBytes) || math.IsInf(memBytes, 0) {
				evEst = estVal{ok: false}
			} else {
				evEst = estVal{prec: prec, flops: flops, bytes: memBytes, ok: true}
			}
			estCache[ek] = evEst
		}
		if !evEst.ok {
			continue
		}

		pk := pointKey{kernNameID: kernEv.NameID, opNameID: opEv.NameID, precision: evEst.prec, devID: exec.devID}
		a, exists := accMap[pk]
		if !exists {
			a = &pointAcc{key: pk}
			accMap[pk] = a
		}
		a.calls++
		a.totalUs += exec.totalDurUs
		a.flops += evEst.flops
		a.bytes += evEst.bytes
		if exec.totalDurUs > a.maxCallUs || a.dimsID == 0 {
			a.maxCallUs = exec.totalDurUs
			a.dimsID = opEv.InputDimsID
		}
	}

	if len(accMap) == 0 {
		return RooflineSummary{
			HasRoofline: false,
			GPU:         primarySpec,
		}
	}

	accs := make([]*pointAcc, 0, len(accMap))
	for _, a := range accMap {
		accs = append(accs, a)
	}
	slices.SortFunc(accs, func(a, b *pointAcc) int {
		if c := cmp.Compare(tr.Strings.Get(a.key.kernNameID), tr.Strings.Get(b.key.kernNameID)); c != 0 {
			return c
		}
		if c := cmp.Compare(tr.Strings.Get(a.key.opNameID), tr.Strings.Get(b.key.opNameID)); c != 0 {
			return c
		}
		if c := cmp.Compare(a.key.precision, b.key.precision); c != 0 {
			return c
		}
		return cmp.Compare(a.key.devID, b.key.devID)
	})

	points := make([]RooflinePoint, 0, len(accs))
	var totalFLOPs, totalUs, totalBytes, mfuWeightSum float64
	var compBound, memBound int

	for _, a := range accs {
		spec := primarySpec
		if ds, hasDS := devSpecs[a.key.devID]; hasDS {
			spec = ds
		}
		ai := a.flops / a.bytes
		// TFLOPS = FLOPs / (us * 1e6)
		achTFLOPS := a.flops / (a.totalUs * 1e6)
		// GB/s = Bytes / (us * 1000)
		achBW := a.bytes / (a.totalUs * 1000.0)

		peakTFLOPS := spec.PeakFP32TFLOPS
		ridge := spec.RidgePointFP32
		switch a.key.precision {
		case "fp16", "bf16":
			peakTFLOPS = spec.PeakFP16TFLOPS
			ridge = spec.RidgePointFP16
		case "fp8":
			peakTFLOPS = spec.PeakFP16TFLOPS
			// P0-2: Integer ComputeCapNum comparison works accurately on sm_89, sm_90, sm_100 (B200), sm_120 (RTX 5090)!
			if spec.ComputeCapNum >= 89 {
				peakTFLOPS = spec.PeakFP16TFLOPS * 2.0
			}
			if spec.PeakHBMBandwidthGBs > 0 {
				ridge = peakTFLOPS * 1000.0 / spec.PeakHBMBandwidthGBs
			}
		case "tf32":
			// TF32 Tensor Core peak is half of FP16 Tensor Core peak on Ampere/Hopper/Blackwell.
			peakTFLOPS = spec.PeakFP16TFLOPS * 0.5
			if peakTFLOPS < spec.PeakFP32TFLOPS {
				peakTFLOPS = spec.PeakFP32TFLOPS
			}
			if spec.PeakHBMBandwidthGBs > 0 {
				ridge = peakTFLOPS * 1000.0 / spec.PeakHBMBandwidthGBs
			}
		case "fp64":
			peakTFLOPS = spec.PeakFP32TFLOPS * 0.5
			if spec.PeakHBMBandwidthGBs > 0 {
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
			KernelName:           tr.Strings.Get(a.key.kernNameID),
			OwnerOp:              tr.Strings.Get(a.key.opNameID),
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
			InputDimsSample:      tr.Strings.Get(a.dimsID),
		})
	}

	slices.SortStableFunc(points, func(a, b RooflinePoint) int {
		if c := cmp.Compare(b.TotalUs, a.TotalUs); c != 0 {
			return c
		}
		if c := cmp.Compare(a.KernelName, b.KernelName); c != 0 {
			return c
		}
		if c := cmp.Compare(a.OwnerOp, b.OwnerOp); c != 0 {
			return c
		}
		if c := cmp.Compare(a.Precision, b.Precision); c != 0 {
			return c
		}
		if c := cmp.Compare(b.RoofTFLOPS, a.RoofTFLOPS); c != 0 {
			return c
		}
		return cmp.Compare(b.ArithmeticIntensity, a.ArithmeticIntensity)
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
		GPU:               primarySpec,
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

// resolveKernelPrecision prefers exact PyTorch cpu_op "Input type" when available (P1-2),
// refining FP32 inputs executed on TF32 Tensor Core kernels, and falls back to symbol inspection.
func resolveKernelPrecision(inputDtype trace.InputDtype, kernelName, opName string) (string, float64) {
	if inputDtype != trace.DtypeUnknown {
		switch inputDtype {
		case trace.DtypeFP8:
			return "fp8", 1.0
		case trace.DtypeBF16:
			return "bf16", 2.0
		case trace.DtypeFP16:
			return "fp16", 2.0
		case trace.DtypeFP64:
			// Guard against scalar C++ "double" arguments promoting FP32/FP16/BF16 kernels to FP64:
			// if the CUDA kernel symbol explicitly names a lower precision (and not fp64/double/dgemm),
			// trust the kernel symbol precision.
			lk := strings.ToLower(kernelName)
			if !strings.Contains(lk, "double") && !strings.Contains(lk, "fp64") && !strings.Contains(lk, "f64") && !strings.Contains(lk, "dgemm") {
				switch {
				case strings.Contains(lk, "bf16") || strings.Contains(lk, "bfloat16"):
					return "bf16", 2.0
				case strings.Contains(lk, "fp16") || strings.Contains(lk, "f16") || strings.Contains(lk, "half") || strings.Contains(lk, "hgemm"):
					return "fp16", 2.0
				case strings.Contains(lk, "float") || strings.Contains(lk, "fp32") || strings.Contains(lk, "f32") || strings.Contains(lk, "sgemm"):
					return "fp32", 4.0
				}
			}
			return "fp64", 8.0
		case trace.DtypeFP32:
			lk := strings.ToLower(kernelName)
			if strings.Contains(lk, "tf32") || strings.Contains(lk, "s168") {
				return "tf32", 4.0
			}
			return "fp32", 4.0
		}
	}
	return inferKernelPrecision(kernelName, opName)
}

func inferKernelPrecision(kernelName, opName string) (string, float64) {
	lk := strings.ToLower(kernelName)
	switch {
	case strings.Contains(lk, "fp8") || strings.Contains(lk, "e4m3") || strings.Contains(lk, "e5m2"):
		return "fp8", 1.0
	case strings.Contains(lk, "bf16") || strings.Contains(lk, "bfloat16") ||
		strings.Contains(lk, "nvjet_bsh") || strings.Contains(lk, "nvjet_bss") || strings.Contains(lk, "nvjet_bsb"):
		return "bf16", 2.0
	case strings.Contains(lk, "fp16") || strings.Contains(lk, "f16") || strings.Contains(lk, "half") ||
		strings.Contains(lk, "h884") || strings.Contains(lk, "h168") ||
		strings.Contains(lk, "nvjet_hsh") || strings.Contains(lk, "nvjet_hss") || strings.Contains(lk, "nvjet_tst") || strings.Contains(lk, "hgemm"):
		return "fp16", 2.0
	case strings.Contains(lk, "tf32") || strings.Contains(lk, "s168"):
		return "tf32", 4.0
	case strings.Contains(lk, "fp64") || strings.Contains(lk, "f64") || strings.Contains(lk, "dgemm"):
		return "fp64", 8.0
	case strings.Contains(lk, "fp32") || strings.Contains(lk, "f32") || strings.Contains(lk, "sgemm") || strings.Contains(lk, "float"):
		return "fp32", 4.0
	default:
		if strings.Contains(strings.ToLower(opName), "attention") {
			return "fp16", 2.0
		}
		return "fp32", 4.0
	}
}

// estimateOpFLOPsAndBytes parses Kineto's "Input Dims" JSON array string (e.g. "[[3072, 512], [512, 2048]]")
// and returns (FLOPs, memoryBytes, ok) using overflow-safe float64 math (P1-3).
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
				fm, fk, fn := float64(m), float64(k), float64(n)
				flops := 2.0 * fm * fn * fk
				bytes := elemBytes * (fm*fk + fk*fn + fm*fn)
				return flops, bytes, true
			}
		}

	case "aten::addmm":
		// dims = [[bias], [M, K], [K, N], ...]
		if len(dims) >= 3 && len(dims[1]) == 2 && len(dims[2]) == 2 {
			m, k := dims[1][0], dims[1][1]
			k2, n := dims[2][0], dims[2][1]
			if m > 0 && k > 0 && n > 0 && k == k2 {
				fm, fk, fn := float64(m), float64(k), float64(n)
				flops := 2.0 * fm * fn * fk
				biasElems := prodDimsFloat(dims[0])
				if biasElems <= 0 {
					biasElems = fn
				}
				bytes := elemBytes * (fm*fk + fk*fn + fm*fn + biasElems)
				return flops, bytes, true
			}
		}

	case "aten::bmm":
		// dims = [[B, M, K], [B, K, N]]
		if len(dims) >= 2 && len(dims[0]) == 3 && len(dims[1]) == 3 {
			b, m, k := dims[0][0], dims[0][1], dims[0][2]
			b2, k2, n := dims[1][0], dims[1][1], dims[1][2]
			if b > 0 && m > 0 && k > 0 && n > 0 && b == b2 && k == k2 {
				fb, fm, fk, fn := float64(b), float64(m), float64(k), float64(n)
				flops := 2.0 * fb * fm * fn * fk
				bytes := elemBytes * fb * (fm*fk + fk*fn + fm*fn)
				return flops, bytes, true
			}
		}

	case "aten::linear":
		// dims = [[..., K], [N, K], [optional bias]]
		if len(dims) >= 2 && len(dims[0]) >= 2 && len(dims[1]) == 2 {
			k := dims[0][len(dims[0])-1]
			fm := prodDimsFloat(dims[0][:len(dims[0])-1])
			n, k2 := dims[1][0], dims[1][1]
			if fm > 0 && k > 0 && n > 0 && k == k2 {
				fk, fn := float64(k), float64(n)
				flops := 2.0 * fm * fn * fk
				bytes := elemBytes * (fm*fk + fn*fk + fm*fn)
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
				baDims := a[:len(a)-2]
				bbDims := b[:len(b)-2]
				batchA := prodDimsFloat(baDims)
				if len(baDims) == 0 {
					batchA = 1
				}
				batchB := prodDimsFloat(bbDims)
				if len(bbDims) == 0 {
					batchB = 1
				}
				// P2-4: Exact elementwise broadcasted batch product for 4D+ matmul (e.g. [2,1,M,K] x [1,4,K,N] -> 8).
				batchOut, bOK := broadcastBatchProduct(baDims, bbDims)
				if !bOK || batchA <= 0 || batchB <= 0 {
					return 0, 0, false
				}
				fm, fk, fn := float64(m), float64(k), float64(n)
				flops := 2.0 * batchOut * fm * fn * fk
				bytes := elemBytes * (batchA*fm*fk + batchB*fk*fn + batchOut*fm*fn)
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
		// Collect up to first 4 4D tensor shapes.
		var shapes4D [4][]int64
		n4D := 0
		for _, d := range dims {
			if len(d) == 4 && d[0] > 0 && d[1] > 0 && d[2] > 0 && d[3] > 0 {
				shapes4D[n4D] = d
				n4D++
				if n4D == 4 {
					break
				}
			}
		}
		if n4D > 0 {
			isBwd := strings.HasSuffix(opName, "_backward")
			var q, k []int64
			// P1-4: For *_backward attention ops, inputs are [dO, Q, K, V, ...] so skip dO (shapes4D[0])!
			if isBwd && n4D >= 3 {
				q = shapes4D[1]
				k = shapes4D[2]
			} else {
				q = shapes4D[0]
				if n4D >= 2 {
					k = shapes4D[1]
				} else {
					k = q
				}
			}
			var b, h, hkv, sq, sk, d int64
			// aten::_efficient_attention_* / aten::_flash_attention_* use [B, S, H, D];
			// aten::_scaled_dot_product_* (including _flash_attention_backward / _efficient_attention_backward) use [B, H, S, D].
			if strings.HasPrefix(opName, "aten::_efficient_attention_") || strings.HasPrefix(opName, "aten::_flash_attention_") {
				b, sq, h, d = q[0], q[1], q[2], q[3]
				sk, hkv = k[1], k[2]
			} else {
				b, h, sq, d = q[0], q[1], q[2], q[3]
				hkv, sk = k[1], k[2]
			}
			if hkv <= 0 {
				hkv = h
			}
			if b > 0 && h > 0 && sq > 0 && sk > 0 && d > 0 {
				fb, fh, fhkv, fsq, fsk, fd := float64(b), float64(h), float64(hkv), float64(sq), float64(sk), float64(d)
				if isBwd {
					flops := 10.0 * fb * fh * fsq * fsk * fd
					// Reads Q,O,dO and writes dQ (4*Hq*Sq); reads K,V and writes dK,dV (4*Hkv*Sk).
					bytes := elemBytes * fb * fd * (4.0*fh*fsq + 4.0*fhkv*fsk)
					return flops, bytes, true
				}
				flops := 4.0 * fb * fh * fsq * fsk * fd
				// Reads Q, writes O (2*Hq*Sq); reads K,V (2*Hkv*Sk).
				bytes := elemBytes * fb * fd * (2.0*fh*fsq + 2.0*fhkv*fsk)
				return flops, bytes, true
			}
		}

	case "aten::native_layer_norm", "aten::layer_norm", "aten::rms_norm":
		if fn := prodDimsFloat(dims[0]); fn > 0 {
			return 7.0 * fn, elemBytes * 2.0 * fn, true
		}

	case "aten::add", "aten::add_", "aten::mul", "aten::mul_", "aten::sub", "aten::div":
		if fn := prodDimsFloat(dims[0]); fn > 0 {
			tensorCount := 2.0
			if len(dims) >= 2 && prodDimsFloat(dims[1]) == fn {
				tensorCount = 3.0
			}
			return fn, elemBytes * tensorCount * fn, true
		}

	case "aten::gelu", "aten::silu", "aten::relu", "aten::relu_", "aten::native_dropout", "aten::_softmax":
		if fn := prodDimsFloat(dims[0]); fn > 0 {
			flopsPerElem := 1.0
			if opName == "aten::gelu" || opName == "aten::silu" || opName == "aten::_softmax" {
				flopsPerElem = 4.0
			}
			return flopsPerElem * fn, elemBytes * 2.0 * fn, true
		}
	}

	return 0, 0, false
}

// broadcastBatchProduct computes the NumPy/PyTorch broadcasted batch product of two batch prefixes.
func broadcastBatchProduct(a, b []int64) (float64, bool) {
	maxLen := len(a)
	if len(b) > maxLen {
		maxLen = len(b)
	}
	prod := 1.0
	for i := 0; i < maxLen; i++ {
		da := int64(1)
		if idxA := len(a) - 1 - i; idxA >= 0 {
			da = a[idxA]
		}
		db := int64(1)
		if idxB := len(b) - 1 - i; idxB >= 0 {
			db = b[idxB]
		}
		if da <= 0 || db <= 0 {
			return 0, false
		}
		if da != db && da != 1 && db != 1 {
			return 0, false
		}
		d := da
		if db > d {
			d = db
		}
		prod *= float64(d)
	}
	return prod, true
}

// parseInputDims parses nested integer lists like "[[3072, 512], [512, 2048], []]"
// using stack-backed backing storage for typical <=16-int shapes.
func parseInputDims(s string) [][]int64 {
	var flatBuf [32]int64
	flat := flatBuf[:0]
	var outBuf [8][]int64
	out := outBuf[:0]

	inSub := false
	subStart := 0
	numStart := -1
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c == '[':
			if !inSub && i > 0 {
				inSub = true
				subStart = len(flat)
			}
		case c == ']':
			if numStart >= 0 && inSub {
				if v, err := strconv.ParseInt(s[numStart:i], 10, 64); err == nil {
					flat = append(flat, v)
				}
				numStart = -1
			}
			if inSub {
				out = append(out, flat[subStart:len(flat):len(flat)])
				inSub = false
			}
		case (c >= '0' && c <= '9') || c == '-':
			if inSub && numStart < 0 {
				numStart = i
			}
		default:
			if numStart >= 0 && inSub {
				if v, err := strconv.ParseInt(s[numStart:i], 10, 64); err == nil {
					flat = append(flat, v)
				}
				numStart = -1
			}
		}
	}
	return out
}

func prodDimsFloat(d []int64) float64 {
	if len(d) == 0 {
		return 0
	}
	p := 1.0
	for _, v := range d {
		if v <= 0 {
			return 0
		}
		p *= float64(v)
	}
	return p
}
