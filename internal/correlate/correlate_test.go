package correlate

import (
	"strings"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
)

func TestBuildContainmentAndCorrelation(t *testing.T) {
	raw := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":10,"tid":1,"ts":100,"dur":1000},
		{"ph":"X","cat":"cpu_op","name":"aten::linear","pid":10,"tid":1,"ts":120,"dur":400,"args":{"External id":10}},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":10,"tid":1,"ts":130,"dur":200,"args":{"External id":11}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":1,"ts":140,"dur":15,"args":{"correlation":501,"External id":11}},
		{"ph":"X","cat":"kernel","name":"cutlass_gemm","pid":0,"tid":7,"ts":175,"dur":300,"args":{"correlation":501,"device":0,"stream":7}},
		{"ph":"X","cat":"kernel","name":"fallback_ext_kernel","pid":0,"tid":7,"ts":500,"dur":50,"args":{"External id":10,"device":0,"stream":7}},
		{"ph":"X","cat":"cpu_op","name":"aten::item","pid":10,"tid":1,"ts":550,"dur":300,"args":{"External id":12}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaStreamSynchronize","pid":10,"tid":1,"ts":560,"dur":280,"args":{"correlation":502}}
	]}`

	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader: %v", err)
	}
	idx := Build(tr)

	if idx.Stats.TotalGPUEvents != 2 || idx.Stats.CorrelatedGPUEvents != 1 || idx.Stats.AttributedGPUEvents != 2 {
		t.Fatalf("unexpected GPU stats: %+v", idx.Stats)
	}
	if idx.Stats.ExternalIDFallbacks != 1 {
		t.Fatalf("expected 1 external id fallback, got %d", idx.Stats.ExternalIDFallbacks)
	}
	if idx.Stats.TotalSyncEvents != 1 || idx.Stats.AttributedSyncEvents != 1 {
		t.Fatalf("unexpected sync stats: %+v", idx.Stats)
	}

	// Locate cutlass_gemm and verify owner = aten::mm, call path = [ProfilerStep#1, aten::linear, aten::mm], launch latency = 35us.
	for i, ev := range tr.Events {
		switch tr.EventName(ev) {
		case "cutlass_gemm":
			owner := idx.OwnerCPUOp[i]
			if owner < 0 || tr.EventName(tr.Events[owner]) != "aten::mm" {
				t.Fatalf("expected cutlass_gemm owner aten::mm, got idx=%d", owner)
			}
			if idx.LaunchLatencyUs[i] != 35.0 {
				t.Fatalf("expected launch latency 35us, got %v", idx.LaunchLatencyUs[i])
			}
			path := idx.CallPath(int32(i), true, 10)
			want := "ProfilerStep#1 > aten::linear > aten::mm"
			if strings.Join(path, " > ") != want {
				t.Fatalf("got call path %q, want %q", strings.Join(path, " > "), want)
			}
		case "fallback_ext_kernel":
			owner := idx.OwnerCPUOp[i]
			if owner < 0 || tr.EventName(tr.Events[owner]) != "aten::linear" {
				t.Fatalf("expected fallback_ext_kernel owner aten::linear, got idx=%d", owner)
			}
		case "cudaStreamSynchronize":
			owner := idx.OwnerCPUOp[i]
			if owner < 0 || tr.EventName(tr.Events[owner]) != "aten::item" {
				t.Fatalf("expected sync owner aten::item, got idx=%d", owner)
			}
		case "aten::linear":
			// dur=400, child aten::mm dur=200 => self=200.
			if idx.SelfTimeUs[i] != 200.0 {
				t.Fatalf("expected aten::linear self time 200, got %v", idx.SelfTimeUs[i])
			}
		}
	}

	// Verify ActiveCPUOpAt for peak memory attribution.
	active := idx.ActiveCPUOpAt(10, 1, 150.0)
	if active < 0 || tr.EventName(tr.Events[active]) != "aten::mm" {
		t.Fatalf("expected active cpu_op at ts=150 to be aten::mm, got %d", active)
	}
}

func TestAC2GFlowFallbackCorrelation(t *testing.T) {
	// GPU kernel has NO args.correlation and NO args["External id"], only linked via ac2g s/f flow!
	raw := `{"traceEvents":[
		{"ph":"X","cat":"cpu_op","name":"aten::matmul","pid":10,"tid":1,"ts":100,"dur":80},
		{"ph":"X","cat":"cuda_runtime","name":"cudaGraphLaunch","pid":10,"tid":1,"ts":110,"dur":20},
		{"ph":"s","cat":"ac2g","name":"ac2g","id":9001,"pid":10,"tid":1,"ts":120},
		{"ph":"f","cat":"ac2g","name":"ac2g","id":9001,"pid":0,"tid":7,"ts":150,"bp":"e"},
		{"ph":"X","cat":"kernel","name":"graph_fused_gemm","pid":0,"tid":7,"ts":150,"dur":400,"args":{"device":0,"stream":7}}
	]}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader: %v", err)
	}
	if len(tr.Flows) != 2 {
		t.Fatalf("expected 2 ac2g flow events, got %d", len(tr.Flows))
	}
	idx := Build(tr)
	if idx.Stats.FlowFallbacks != 1 || idx.Stats.CorrelatedGPUEvents != 1 || idx.Stats.AttributedGPUEvents != 1 {
		t.Fatalf("expected 1 flow fallback correlation & attribution, got %+v", idx.Stats)
	}
	for i, ev := range tr.Events {
		if tr.EventName(ev) == "graph_fused_gemm" {
			if owner := idx.OwnerCPUOp[i]; owner < 0 || tr.EventName(tr.Events[owner]) != "aten::matmul" {
				t.Fatalf("expected owner aten::matmul via ac2g flow, got %d", owner)
			}
			if idx.LaunchLatencyUs[i] != 40.0 {
				t.Fatalf("expected launch latency 40us, got %v", idx.LaunchLatencyUs[i])
			}
		}
	}
}
