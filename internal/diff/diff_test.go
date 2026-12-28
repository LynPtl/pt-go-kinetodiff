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
