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

func TestMultiRankCorrelationDisambiguation(t *testing.T) {
	// P0-9 Repro #14: Rank 0 (PID 100, GPU 0) and Rank 1 (PID 200, GPU 1) BOTH use correlation=1 & External id=1.
	// rank0_kernel must be attributed to rank0_op with positive latency (20us), NOT overwritten by rank1_op!
	raw := `{"traceEvents":[
		{"ph":"X","cat":"cpu_op","name":"rank0_op","pid":100,"tid":1,"ts":100,"dur":80,"args":{"External id":1}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":100,"tid":1,"ts":110,"dur":10,"args":{"correlation":1,"External id":1}},
		{"ph":"X","cat":"kernel","name":"rank0_kernel","pid":0,"tid":7,"ts":130,"dur":50,"args":{"correlation":1,"device":0,"stream":7}},

		{"ph":"X","cat":"cpu_op","name":"rank1_op","pid":200,"tid":1,"ts":500,"dur":80,"args":{"External id":1}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":200,"tid":1,"ts":510,"dur":10,"args":{"correlation":1,"External id":1}},
		{"ph":"X","cat":"kernel","name":"rank1_kernel","pid":1,"tid":7,"ts":530,"dur":50,"args":{"correlation":1,"device":1,"stream":7}}
	]}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader: %v", err)
	}
	idx := Build(tr)
	if idx.Stats.NegativeClockSkewCount != 0 {
		t.Fatalf("expected 0 negative clock skew on clean multi-rank trace, got %d", idx.Stats.NegativeClockSkewCount)
	}
	for i, ev := range tr.Events {
		switch tr.EventName(ev) {
		case "rank0_kernel":
			owner := idx.OwnerCPUOp[i]
			if owner < 0 || tr.EventName(tr.Events[owner]) != "rank0_op" {
				t.Fatalf("rank0_kernel attributed to %v, want rank0_op", owner)
			}
			if idx.LaunchLatencyUs[i] != 20.0 {
				t.Fatalf("rank0_kernel latency = %v, want 20", idx.LaunchLatencyUs[i])
			}
		case "rank1_kernel":
			owner := idx.OwnerCPUOp[i]
			if owner < 0 || tr.EventName(tr.Events[owner]) != "rank1_op" {
				t.Fatalf("rank1_kernel attributed to %v, want rank1_op", owner)
			}
			if idx.LaunchLatencyUs[i] != 20.0 {
				t.Fatalf("rank1_kernel latency = %v, want 20", idx.LaunchLatencyUs[i])
			}
		}
	}
}

func TestLookupGPUFlowPicksClosestTimestamp(t *testing.T) {
	// P0-9: Back-to-back sub-microsecond kernels must match the nearest ac2g flow endpoint, not the first within +/-1us.
	raw := `{"traceEvents":[
		{"ph":"X","cat":"cpu_op","name":"op_a","pid":10,"tid":1,"ts":10,"dur":20},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":1,"ts":12,"dur":5},
		{"ph":"s","cat":"ac2g","name":"ac2g","id":101,"pid":10,"tid":1,"ts":13},
		{"ph":"X","cat":"cpu_op","name":"op_b","pid":10,"tid":1,"ts":40,"dur":20},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":1,"ts":42,"dur":5},
		{"ph":"s","cat":"ac2g","name":"ac2g","id":102,"pid":10,"tid":1,"ts":43},
		{"ph":"f","cat":"ac2g","name":"ac2g","id":101,"pid":0,"tid":7,"ts":100.0},
		{"ph":"f","cat":"ac2g","name":"ac2g","id":102,"pid":0,"tid":7,"ts":100.5},
		{"ph":"X","cat":"kernel","name":"k_b","pid":0,"tid":7,"ts":100.5,"dur":10,"args":{"device":0,"stream":7}},
		{"ph":"X","cat":"kernel","name":"k_a","pid":0,"tid":7,"ts":100.0,"dur":0.4,"args":{"device":0,"stream":7}}
	]}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader: %v", err)
	}
	idx := Build(tr)
	for i, ev := range tr.Events {
		switch tr.EventName(ev) {
		case "k_a":
			if owner := idx.OwnerCPUOp[i]; owner < 0 || tr.EventName(tr.Events[owner]) != "op_a" {
				t.Fatalf("k_a owner = %d, want op_a", owner)
			}
		case "k_b":
			if owner := idx.OwnerCPUOp[i]; owner < 0 || tr.EventName(tr.Events[owner]) != "op_b" {
				t.Fatalf("k_b owner = %d, want op_b", owner)
			}
		}
	}
}

func TestActiveCPUOpAtDeepEnclosingSpanAndDeterminism(t *testing.T) {
	// P1-4: Enclosing cpu_op spanning >2500 tiny child spans must still be found (no 2048-span cliff),
	// and fallback across threads must be deterministic.
	var sb strings.Builder
	sb.WriteString(`{"traceEvents":[`)
	sb.WriteString(`{"ph":"X","cat":"cpu_op","name":"outer_long_op","pid":10,"tid":1,"ts":0,"dur":100000}`)
	for i := 0; i < 2600; i++ {
		ts := 10 + i*10
		sb.WriteString(`,{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":1,"ts":`)
		sb.WriteString(itoa(ts))
		sb.WriteString(`,"dur":2}`)
	}
	sb.WriteString(`]}`)

	tr, err := parser.ParseReader(strings.NewReader(sb.String()))
	if err != nil {
		t.Fatalf("ParseReader: %v", err)
	}
	idx := Build(tr)

	// Query at ts=90000 (past all 2600 tiny spans, still inside outer_long_op).
	op := idx.ActiveCPUOpAt(10, 1, 90000.0)
	if op < 0 || tr.EventName(tr.Events[op]) != "outer_long_op" {
		t.Fatalf("ActiveCPUOpAt past 2600 spans = %d, want outer_long_op", op)
	}
	// Fallback from unknown PID/TID must also deterministically return outer_long_op.
	op2 := idx.ActiveCPUOpAt(999, 999, 90000.0)
	if op2 != op {
		t.Fatalf("fallback ActiveCPUOpAt = %d, want %d", op2, op)
	}
}

func TestZeroDurationAndOverlappingSiblingSelfTime(t *testing.T) {
	// P1-9: Sequential zero-duration ops at identical TS must NOT nest into a chain,
	// and overlapping direct children must subtract their union (not double-count).
	raw := `{"traceEvents":[
		{"ph":"X","cat":"cpu_op","name":"parent","pid":1,"tid":1,"ts":100,"dur":100},
		{"ph":"X","cat":"cpu_op","name":"child_a","pid":1,"tid":1,"ts":110,"dur":50},
		{"ph":"X","cat":"cpu_op","name":"child_b","pid":1,"tid":1,"ts":140,"dur":50},
		{"ph":"X","cat":"cpu_op","name":"zero_1","pid":1,"tid":1,"ts":300,"dur":0},
		{"ph":"X","cat":"cpu_op","name":"zero_2","pid":1,"tid":1,"ts":300,"dur":0}
	]}`
	tr, err := parser.ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader: %v", err)
	}
	idx := Build(tr)
	for i, ev := range tr.Events {
		switch tr.EventName(ev) {
		case "parent":
			// child_a=[110,160], child_b=[140,190] -> union=[110,190] = 80us -> self = 100 - 80 = 20us!
			if idx.SelfTimeUs[i] != 20.0 {
				t.Fatalf("parent SelfTimeUs = %v, want 20.0 (union of overlapping siblings)", idx.SelfTimeUs[i])
			}
		case "zero_2":
			if idx.ParentIdx[i] != -1 {
				t.Fatalf("zero_2 ParentIdx = %d, want -1 (must not artificially nest inside zero_1)", idx.ParentIdx[i])
			}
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
