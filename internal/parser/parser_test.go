package parser

import (
	"bytes"
	"compress/gzip"
	"strings"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

const sampleKinetoJSON = `{
  "schemaVersion": 1,
  "displayTimeUnit": "ms",
  "baseTimeNanoseconds": 1700000000000000000,
  "deviceProperties": [
    {
      "id": 0,
      "name": "Tesla T4",
      "totalGlobalMem": 15835660288,
      "computeMajor": 7,
      "computeMinor": 5,
      "numSms": 40
    }
  ],
  "distributedInfo": {
    "backend": "nccl",
    "rank": 0,
    "world_size": 4
  },
  "traceEvents": [
    {"ph": "M", "pid": 100, "tid": 1, "name": "process_name", "args": {"name": "python3"}},
    {"ph": "M", "pid": 100, "tid": 1, "name": "thread_name", "args": {"name": "MainThread"}},
    {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 100, "tid": 1, "ts": 1.0e+06, "dur": 250.5, "args": {"External id": 42, "Input Dims": [[128, 256], [256, 512]], "Concrete Inputs": ["", ""]}},
    {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 100, "tid": 1, "ts": 1000010.0, "dur": 12.5, "args": {"correlation": 777, "External id": 42, "cbid": 211}},
    {"ph": "X", "cat": "kernel", "name": "ampere_sgemm_128x64_nn", "pid": 0, "tid": 7, "ts": 1000040.25, "dur": 310.75, "args": {"correlation": 777, "External id": 42, "device": 0, "stream": 7, "grid": [16, 8, 1], "block": [128, 1, 1], "registers per thread": 64, "shared memory": 16384}},
    {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_Sum_f16", "pid": 0, "tid": 8, "ts": 1000100.0, "dur": 200.0, "args": {"correlation": 778, "device": 0, "stream": 8}},
    {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": 100, "tid": 1, "ts": 1000400.0, "dur": 500.0, "args": {"correlation": 779, "cbid": 131}},
    {"ph": "i", "cat": "cpu_instant_event", "name": "[memory]", "pid": 100, "tid": 1, "ts": 1000050.0, "args": {"Device Id": 0, "Device Type": 1, "Bytes": 1048576, "Total Allocated": 2097152, "Total Reserved": 4194304}},
    {"ph": "B", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 100, "tid": 1, "ts": 999990.0},
    {"ph": "E", "cat": "user_annotation", "name": "ProfilerStep#1", "pid": 100, "tid": 1, "ts": 1000990.0}
  ]
}`

func TestParseWrapperObject(t *testing.T) {
	tr, err := ParseReader(strings.NewReader(sampleKinetoJSON))
	if err != nil {
		t.Fatalf("ParseReader failed: %v", err)
	}
	if tr.SchemaVersion != 1 {
		t.Fatalf("expected schemaVersion=1, got %d", tr.SchemaVersion)
	}
	if len(tr.DeviceProps) != 1 || tr.DeviceProps[0].Name != "Tesla T4" {
		t.Fatalf("unexpected deviceProperties: %+v", tr.DeviceProps)
	}
	if !tr.DistributedInfo.HasInfo || tr.DistributedInfo.WorldSize != 4 {
		t.Fatalf("unexpected distributedInfo: %+v", tr.DistributedInfo)
	}
	if tr.ProcessNames[100] != "python3" {
		t.Fatalf("expected process_name python3, got %q", tr.ProcessNames[100])
	}
	if tr.ThreadNames[trace.PIDTID{PID: 100, TID: 1}] != "MainThread" {
		t.Fatalf("expected thread_name MainThread, got %q", tr.ThreadNames[trace.PIDTID{PID: 100, TID: 1}])
	}
	if len(tr.MemoryEvents) != 1 {
		t.Fatalf("expected 1 memory event, got %d", len(tr.MemoryEvents))
	}
	mem := tr.MemoryEvents[0]
	if mem.TotalAllocated != 2097152 || mem.TotalReserved != 4194304 || mem.Device != 0 {
		t.Fatalf("unexpected memory event: %+v", mem)
	}
	// Expect 5 X events + 1 paired B/E event = 6 events.
	if len(tr.Events) != 6 {
		t.Fatalf("expected 6 events, got %d", len(tr.Events))
	}
	if tr.Stats.PairedBEEvents != 1 {
		t.Fatalf("expected 1 paired B/E event, got %d", tr.Stats.PairedBEEvents)
	}

	// Verify scientific notation TS, Input Dims, KernelDetail, NCCL classification, Sync detection.
	var foundMM, foundGemm, foundNCCL, foundSync, foundStep bool
	for _, ev := range tr.Events {
		name := tr.EventName(ev)
		switch name {
		case "aten::mm":
			foundMM = true
			if ev.TS != 1000000.0 || ev.Dur != 250.5 || ev.ExternalID != 42 {
				t.Errorf("bad aten::mm: %+v", ev)
			}
			if dims := tr.Strings.Get(ev.InputDimsID); dims != "[[128,256],[256,512]]" {
				t.Errorf("unexpected Input Dims: %q", dims)
			}
		case "ampere_sgemm_128x64_nn":
			foundGemm = true
			if ev.Kind != trace.KindKernel || ev.KernelClass != trace.ClassCompute {
				t.Errorf("wrong gemm kind/class: %v %v", ev.Kind, ev.KernelClass)
			}
			kd, ok := tr.KernelDetailFor(ev)
			if !ok || kd.Grid != [3]int32{16, 8, 1} || kd.Block != [3]int32{128, 1, 1} || kd.RegistersPerThread != 64 || kd.SharedMemory != 16384 {
				t.Errorf("unexpected kernel detail: ok=%v %+v", ok, kd)
			}
		case "ncclDevKernel_AllReduce_Sum_f16":
			foundNCCL = true
			if ev.KernelClass != trace.ClassComm {
				t.Errorf("expected ClassComm for NCCL kernel, got %v", ev.KernelClass)
			}
		case "cudaStreamSynchronize":
			foundSync = true
			if !ev.IsSync() {
				t.Errorf("expected IsSync=true for cudaStreamSynchronize")
			}
		case "ProfilerStep#1":
			foundStep = true
			if !ev.FromBE() || ev.Dur != 1000.0 {
				t.Errorf("expected paired B/E dur=1000, got %+v", ev)
			}
		}
	}
	if !(foundMM && foundGemm && foundNCCL && foundSync && foundStep) {
		t.Fatalf("missing expected events: mm=%v gemm=%v nccl=%v sync=%v step=%v",
			foundMM, foundGemm, foundNCCL, foundSync, foundStep)
	}
}

func TestParseRawArrayAndGzip(t *testing.T) {
	raw := `[
		{"ph":"X","cat":"cpu_op","name":"op\"escaped\\u0041","pid":"worker-1","tid":"main","ts":10,"dur":-5},
		{"ph":"X","cat":"gpu_memcpy","name":"Memcpy HtoD","pid":0,"tid":7,"ts":5,"dur":20,"args":{"Bytes":4096,"device":0,"stream":7}}
	]`

	var gzBuf bytes.Buffer
	zw := gzip.NewWriter(&gzBuf)
	if _, err := zw.Write([]byte(raw)); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}

	tr, err := ParseReader(&gzBuf)
	if err != nil {
		t.Fatalf("ParseReader gzip failed: %v", err)
	}
	if !tr.Stats.Gzipped {
		t.Fatalf("expected Gzipped=true")
	}
	if len(tr.Events) != 2 {
		t.Fatalf("expected 2 events, got %d", len(tr.Events))
	}
	if tr.Stats.NegativeDurs != 1 {
		t.Fatalf("expected 1 negative duration clamped, got %d", tr.Stats.NegativeDurs)
	}
	if tr.Stats.OutOfOrderTS != 1 {
		t.Fatalf("expected 1 out-of-order timestamp, got %d", tr.Stats.OutOfOrderTS)
	}
	if tr.Events[0].Dur != 0 {
		t.Fatalf("expected negative duration clamped to 0, got %v", tr.Events[0].Dur)
	}
	if tr.EventName(tr.Events[0]) != `op"escaped\u0041` && tr.EventName(tr.Events[0]) != "op\"escapedA" {
		// Note: \\u0041 is escaped backslash + u0041 -> \u0041
		t.Fatalf("unexpected unescaped string: %q", tr.EventName(tr.Events[0]))
	}
	if tr.Events[1].Bytes != 4096 || tr.Events[1].KernelClass != trace.ClassMemcpy {
		t.Fatalf("unexpected memcpy event: %+v", tr.Events[1])
	}
}

func TestParseTruncatedTailRecovery(t *testing.T) {
	truncated := `{"traceEvents":[
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":100,"dur":50,"args":{"device":0,"stream":7}},
		{"ph":"X","cat":"kernel","name":"k2","pid":0,"tid":7,"ts":200,"dur":`

	tr, err := ParseReader(strings.NewReader(truncated))
	if err != nil {
		t.Fatalf("expected graceful recovery on truncated tail, got err: %v", err)
	}
	if !tr.Stats.TruncatedTail {
		t.Fatalf("expected TruncatedTail=true")
	}
	if len(tr.Events) != 1 || tr.EventName(tr.Events[0]) != "k1" {
		t.Fatalf("expected 1 recovered event k1, got %d", len(tr.Events))
	}
	if len(tr.Stats.Warnings) == 0 {
		t.Fatalf("expected warning on truncated tail")
	}
}

func TestParseInvalidRootFails(t *testing.T) {
	if _, err := ParseReader(strings.NewReader("not json at all")); err == nil {
		t.Fatalf("expected error on invalid input")
	}
	// P1-11 Repro #9: JSON object lacking traceEvents must fail rather than exiting 0 with empty trace.
	if _, err := ParseReader(strings.NewReader(`{"hello":"world"}`)); err == nil {
		t.Fatalf("expected error on root JSON object missing traceEvents")
	}
	if _, err := ParseReader(strings.NewReader(`{}`)); err == nil {
		t.Fatalf("expected error on empty root JSON object")
	}
}

func TestUTF16SurrogatesAnd256KiBBoundary(t *testing.T) {
	// P0-4 Repro #4: lone high surrogate must NOT swallow following \u0041 or valid emoji pair.
	raw := `{"traceEvents":[
		{"ph":"X","cat":"cpu_op","name":"prefix\uD800\u0041suffix","pid":1,"tid":1,"ts":1,"dur":1},
		{"ph":"X","cat":"cpu_op","name":"lead\uD800\uD83D\uDE00tail","pid":1,"tid":1,"ts":2,"dur":1},
		{"ph":"X","cat":"cpu_op","name":"low\uDC00\u0042end","pid":1,"tid":1,"ts":3,"dur":1},
		{"ph":"X","cat":"cpu_op","name":"valid\uD83D\uDE00ok","pid":1,"tid":1,"ts":4,"dur":1}
	]}`
	tr, err := ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader surrogate test failed: %v", err)
	}
	if len(tr.Events) != 4 {
		t.Fatalf("expected 4 events, got %d", len(tr.Events))
	}
	want := []string{
		"prefix\uFFFDAsuffix",
		"lead\uFFFD\U0001F600tail",
		"low\uFFFDBend",
		"valid\U0001F600ok",
	}
	for i, w := range want {
		if got := tr.EventName(tr.Events[i]); got != w {
			t.Errorf("event %d name = %q, want %q", i, got, w)
		}
	}

	// P0-4: exact 256 KiB buffer boundary right between '\\' and '"' after a lone high surrogate!
	// Construct prefix so that '\\' of '\"' lands at exact byte index scannerBufSize-1 (262143).
	prefixHead := `{"traceEvents":[{"ph":"X","cat":"cpu_op","name":"`
	surrogate := `\uD800`
	// Target: len(prefixHead) + padLen + len(surrogate) == scannerBufSize - 1
	// so the '\\' of '\"' is at index scannerBufSize-1 and '"' is at index scannerBufSize (triggers refill).
	padLen := (scannerBufSize - 1) - len(prefixHead) - len(surrogate)
	var sb strings.Builder
	sb.Grow(scannerBufSize + 256)
	sb.WriteString(prefixHead)
	sb.WriteString(strings.Repeat("a", padLen))
	sb.WriteString(surrogate)
	sb.WriteString(`\"after","pid":1,"tid":1,"ts":10,"dur":5}]}`)

	tr2, err := ParseReader(strings.NewReader(sb.String()))
	if err != nil {
		t.Fatalf("256 KiB boundary surrogate escape failed: %v", err)
	}
	if len(tr2.Events) != 1 {
		t.Fatalf("expected 1 event across 256 KiB boundary, got %d", len(tr2.Events))
	}
	gotName := tr2.EventName(tr2.Events[0])
	wantSuffix := "\uFFFD\"after"
	if !strings.HasSuffix(gotName, wantSuffix) {
		t.Fatalf("256 KiB boundary name suffix = %q, want suffix %q", gotName[len(gotName)-16:], wantSuffix)
	}
}

func TestParse64BitIntegersNoFloatCollision(t *testing.T) {
	// P0-6 Repro #12: 9223372036854775807 vs 9223372036854775800 must NOT collide via float64 rounding.
	raw := `{"baseTimeNanoseconds":9223372036854775807,"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":10,"dur":5,"args":{"correlation":9223372036854775807,"External id":-9223372036854775808}},
		{"ph":"X","cat":"kernel","name":"k_diff","pid":0,"tid":7,"ts":20,"dur":10,"args":{"correlation":9223372036854775800,"device":0,"stream":7}}
	]}`
	tr, err := ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader 64-bit int test failed: %v", err)
	}
	if tr.BaseTimeNS != 9223372036854775807 {
		t.Fatalf("BaseTimeNS = %d, want MaxInt64", tr.BaseTimeNS)
	}
	if len(tr.Events) != 2 {
		t.Fatalf("expected 2 events, got %d", len(tr.Events))
	}
	if tr.Events[0].Correlation != 9223372036854775807 {
		t.Fatalf("ev0 correlation = %d, want 9223372036854775807", tr.Events[0].Correlation)
	}
	if tr.Events[0].ExternalID != -9223372036854775808 {
		t.Fatalf("ev0 external_id = %d, want MinInt64", tr.Events[0].ExternalID)
	}
	if tr.Events[1].Correlation != 9223372036854775800 {
		t.Fatalf("ev1 correlation = %d, want 9223372036854775800", tr.Events[1].Correlation)
	}
	if tr.Events[0].Correlation == tr.Events[1].Correlation {
		t.Fatalf("64-bit correlation IDs collided!")
	}
}

func TestUnexpectedFieldTypesDoNotTruncateTrace(t *testing.T) {
	// P0-7 Repro #7: non-numeric args.stream="default", args.device="cpu", cat:null must NOT drop subsequent events.
	raw := `{"traceEvents":[
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":10,"dur":5,"args":{"device":0,"stream":7}},
		{"ph":"X","cat":null,"name":"k2","pid":0,"tid":7,"ts":20,"dur":5,"args":{"device":"cpu","stream":"default","name":123}},
		{"ph":"X","cat":"kernel","name":"k3","pid":0,"tid":7,"ts":30,"dur":5,"args":{"device":0,"stream":7}}
	]}`
	tr, err := ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader unexpected field types failed: %v", err)
	}
	if tr.Stats.TruncatedTail {
		t.Fatalf("unexpected TruncatedTail=true on valid trace with non-numeric args")
	}
	if len(tr.Events) != 3 {
		t.Fatalf("expected all 3 events preserved, got %d", len(tr.Events))
	}
	if tr.EventName(tr.Events[2]) != "k3" {
		t.Fatalf("expected 3rd event k3, got %q", tr.EventName(tr.Events[2]))
	}

	// True syntax error mid-stream must return an error, not silently mark truncated!
	badSyntax := `{"traceEvents":[
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":10,"dur":5},
		NOT_VALID_JSON
	]}`
	if _, err := ParseReader(strings.NewReader(badSyntax)); err == nil {
		t.Fatalf("expected error on mid-stream syntax error instead of silent truncation")
	}
}

func TestNonFiniteTimestampOverflowGuarded(t *testing.T) {
	// P0-8 Repro #3: ts=1e308, dur=1e308 overflows ev.TS+ev.Dur to +Inf and must be rejected/guarded.
	raw := `{"traceEvents":[
		{"ph":"X","cat":"kernel","name":"k_inf","pid":0,"tid":7,"ts":1e308,"dur":1e308,"args":{"device":0,"stream":7}},
		{"ph":"X","cat":"kernel","name":"k_ok","pid":0,"tid":7,"ts":100,"dur":50,"args":{"device":0,"stream":7}}
	]}`
	tr, err := ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader non-finite guard failed: %v", err)
	}
	if len(tr.Events) != 1 || tr.EventName(tr.Events[0]) != "k_ok" {
		t.Fatalf("expected only finite event k_ok, got %d events", len(tr.Events))
	}
	if len(tr.Stats.Warnings) == 0 {
		t.Fatalf("expected warning for skipped non-finite event")
	}
}

func TestParseSafetyLimitsGzipBombAndTokenCaps(t *testing.T) {
	// P0-5: Gzip bomb / MaxDecompressedBytes protection.
	payload := `{"traceEvents":[{"ph":"X","cat":"cpu_op","name":"` + strings.Repeat("x", 4096) + `","pid":1,"tid":1,"ts":1,"dur":1}]}`
	var gzBuf bytes.Buffer
	zw := gzip.NewWriter(&gzBuf)
	_, _ = zw.Write([]byte(payload))
	_ = zw.Close()

	_, err := ParseReaderWithOptions(&gzBuf, 0, ParseOptions{MaxDecompressedBytes: 1024})
	if err == nil || !strings.Contains(err.Error(), "safety limit") {
		t.Fatalf("expected MaxDecompressedBytes limit error, got: %v", err)
	}

	// MaxStringBytes protection.
	_, err = ParseReaderWithOptions(strings.NewReader(payload), 0, ParseOptions{MaxStringBytes: 512})
	if err == nil || !strings.Contains(err.Error(), "safety limit") {
		t.Fatalf("expected MaxStringBytes limit error, got: %v", err)
	}

	// MaxNumberBytes protection.
	hugeNum := `{"traceEvents":[{"ph":"X","cat":"cpu_op","name":"a","pid":1,"tid":1,"ts":` + strings.Repeat("9", 2000) + `,"dur":1}]}`
	_, err = ParseReaderWithOptions(strings.NewReader(hugeNum), 0, ParseOptions{MaxNumberBytes: 64})
	if err == nil || !strings.Contains(err.Error(), "safety limit") {
		t.Fatalf("expected MaxNumberBytes limit error, got: %v", err)
	}

	// MaxEvents protection.
	twoEv := `{"traceEvents":[{"ph":"X","name":"a","ts":1,"dur":1},{"ph":"X","name":"b","ts":2,"dur":1}]}`
	_, err = ParseReaderWithOptions(strings.NewReader(twoEv), 0, ParseOptions{MaxEvents: 1})
	if err == nil || !strings.Contains(err.Error(), "safety limit") {
		t.Fatalf("expected MaxEvents limit error, got: %v", err)
	}
}

func TestMetadataArgsBeforePhaseAndBEHardening(t *testing.T) {
	// P1-6: sort_keys=True places "args" before "ph":"M".
	// P1-7: Out-of-order E before B, unmatched named E does NOT pop unrelated outer B, metadata merged from E.
	raw := `{"traceEvents":[
		{"args":{"name":"python_sorted"},"name":"process_name","ph":"M","pid":42,"tid":1},
		{"args":{"name":"worker_sorted"},"name":"thread_name","ph":"M","pid":42,"tid":1},
		{"ph":"B","cat":"user_annotation","name":"outer","pid":42,"tid":1,"ts":100},
		{"ph":"E","cat":"user_annotation","name":"bogus_unmatched","pid":42,"tid":1,"ts":150},
		{"ph":"E","cat":"kernel","name":"out_of_order_k","pid":0,"tid":7,"ts":250,"args":{"device":0,"stream":7,"Bytes":1024}},
		{"ph":"B","cat":"kernel","name":"out_of_order_k","pid":0,"tid":7,"ts":200},
		{"ph":"E","cat":"user_annotation","name":"outer","pid":42,"tid":1,"ts":300}
	]}`
	tr, err := ParseReader(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseReader metadata/BE test failed: %v", err)
	}
	if tr.ProcessNames[42] != "python_sorted" {
		t.Fatalf("ProcessNames[42] = %q, want python_sorted", tr.ProcessNames[42])
	}
	if tr.ThreadNames[trace.PIDTID{PID: 42, TID: 1}] != "worker_sorted" {
		t.Fatalf("ThreadNames[(42,1)] = %q, want worker_sorted", tr.ThreadNames[trace.PIDTID{PID: 42, TID: 1}])
	}
	if tr.Stats.UnmatchedEEvents != 1 {
		t.Fatalf("UnmatchedEEvents = %d, want 1", tr.Stats.UnmatchedEEvents)
	}
	if tr.Stats.UnclosedBEvents != 0 || tr.Stats.PairedBEEvents != 2 {
		t.Fatalf("expected 2 paired B/E and 0 unclosed, got paired=%d unclosed=%d", tr.Stats.PairedBEEvents, tr.Stats.UnclosedBEvents)
	}
	var gotOuter, gotK bool
	for _, ev := range tr.Events {
		switch tr.EventName(ev) {
		case "outer":
			gotOuter = true
			if ev.Dur != 200 {
				t.Fatalf("outer dur = %v, want 200 (must not be closed by bogus_unmatched)", ev.Dur)
			}
		case "out_of_order_k":
			gotK = true
			if ev.Dur != 50 || !ev.HasDevice() || ev.Device != 0 || !ev.HasStream() || ev.Stream != 7 || ev.Bytes != 1024 {
				t.Fatalf("out_of_order_k bad merge/pairing: %+v", ev)
			}
		}
	}
	if !gotOuter || !gotK {
		t.Fatalf("missing paired B/E events: outer=%v k=%v", gotOuter, gotK)
	}
}

func TestDistributedInfoNullAndOmittedRankAndUint64TIDAndMinInt64Overflow(t *testing.T) {
	// P1-2: "distributedInfo": null must NOT set HasInfo=true / Rank=0.
	trNull, err := ParseReader(strings.NewReader(`{"distributedInfo":null,"traceEvents":[]}`))
	if err != nil {
		t.Fatalf("null distributedInfo failed: %v", err)
	}
	if trNull.DistributedInfo.HasInfo || trNull.DistributedInfo.HasRank {
		t.Fatalf("expected HasInfo=false, HasRank=false for null distributedInfo, got %+v", trNull.DistributedInfo)
	}

	// P1-2: omitted rank inside distributedInfo must set HasRank=false, Rank=-1 (not 0!).
	trNoRank, err := ParseReader(strings.NewReader(`{"distributedInfo":{"backend":"nccl","world_size":8},"traceEvents":[]}`))
	if err != nil {
		t.Fatalf("omitted rank distributedInfo failed: %v", err)
	}
	if !trNoRank.DistributedInfo.HasInfo || trNoRank.DistributedInfo.HasRank || trNoRank.DistributedInfo.Rank != -1 {
		t.Fatalf("expected HasInfo=true, HasRank=false, Rank=-1, got %+v", trNoRank.DistributedInfo)
	}

	// P2-2: parseFastInt("-9223372036854775809") (MinInt64 - 1) must reject as syntax error (not silently clamp to MinInt64).
	if _, err := parseFastInt([]byte("-9223372036854775809")); err == nil {
		t.Fatalf("expected parseFastInt to reject MinInt64-1 overflow")
	}

	// P2-2: uint64 numeric pid/tid > MaxInt64 (e.g. 18446744073709551615) must parse cleanly.
	rawU64 := `{"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":18446744073709551615,"tid":18446744073709551614,"ts":10,"dur":5}]}`
	trU64, err := ParseReader(strings.NewReader(rawU64))
	if err != nil {
		t.Fatalf("uint64 pid/tid failed: %v", err)
	}
	if len(trU64.Events) != 1 {
		t.Fatalf("expected 1 event for uint64 pid/tid, got %d", len(trU64.Events))
	}

	// Wave 5B P1-2 + Wave 6B P2-3: "Input type" parses zero-alloc into InputDtype enum (including float64/fp64 before float).
	rawTypes := `{"traceEvents":[
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":1,"dur":5,"args":{"Input type":["c10::Half","c10::Half"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":10,"dur":5,"args":{"Input type":["c10::BFloat16","c10::BFloat16"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":20,"dur":5,"args":{"Input type":["float","float"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":30,"dur":5,"args":{"Input type":["double","double"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":35,"dur":5,"args":{"Input type":["float64","float64"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":38,"dur":5,"args":{"Input type":["fp64","fp64"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":40,"dur":5,"args":{"Input type":["c10::Float8_e4m3fn","c10::Float8_e4m3fn"]}}
	]}`
	trTypes, err := ParseReader(strings.NewReader(rawTypes))
	if err != nil {
		t.Fatalf("Input type parse failed: %v", err)
	}
	wantDtypes := []trace.InputDtype{trace.DtypeFP16, trace.DtypeBF16, trace.DtypeFP32, trace.DtypeFP64, trace.DtypeFP64, trace.DtypeFP64, trace.DtypeFP8}
	for i, w := range wantDtypes {
		if trTypes.Events[i].InputDtype != w {
			t.Fatalf("event[%d] InputDtype = %v, want %v", i, trTypes.Events[i].InputDtype, w)
		}
	}

	// Bug #4: Scalar C++ "double" (empty dim `[]` or mixed with tensor "float"/"Half") must NEVER
	// promote FP32/FP16 tensor ops to DtypeFP64, while true FP64 tensor ops still resolve to DtypeFP64!
	rawScalarDouble := `{"traceEvents":[
		{"ph":"X","cat":"cpu_op","name":"aten::mul","pid":1,"tid":1,"ts":1,"dur":5,"args":{"Input Dims":[[512,512],[],[512,512]],"Input type":["float","double","float"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mul","pid":1,"tid":1,"ts":10,"dur":5,"args":{"Input type":["float","double","float"],"Input Dims":[[512,512],[],[512,512]]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mul","pid":1,"tid":1,"ts":20,"dur":5,"args":{"Input type":["float","double","float"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mul","pid":1,"tid":1,"ts":30,"dur":5,"args":{"Input Dims":[[512,512],[]],"Input type":["c10::Half","double"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mul","pid":1,"tid":1,"ts":40,"dur":5,"args":{"Input Dims":[[512,512],[512,512]],"Input type":["double","double"]}},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":50,"dur":5,"args":{"Input Dims":[[64,64],[64,64]],"Input type":["float64","float64"]}}
	]}`
	trSD, err := ParseReader(strings.NewReader(rawScalarDouble))
	if err != nil {
		t.Fatalf("scalar double parse failed: %v", err)
	}
	wantSD := []trace.InputDtype{trace.DtypeFP32, trace.DtypeFP32, trace.DtypeFP32, trace.DtypeFP16, trace.DtypeFP64, trace.DtypeFP64}
	for i, w := range wantSD {
		if trSD.Events[i].InputDtype != w {
			t.Fatalf("scalarDouble[%d] InputDtype = %v, want %v", i, trSD.Events[i].InputDtype, w)
		}
	}
}

func FuzzParseTrace(f *testing.F) {
	f.Add([]byte(sampleKinetoJSON))
	f.Add([]byte(`[{"ph":"X","name":"a","ts":1e5,"dur":2.5,"pid":1,"tid":2}]`))
	f.Add([]byte(`{"traceEvents":[{"ph":"B","name":"x","ts":10},{"ph":"E","name":"x","ts":20}]}`))
	f.Add([]byte(`{"traceEvents":[{"ph":"X","name":"bad\uD83D\uDE00","ts":1,"dur":2`))
	f.Add([]byte(`[]`))
	f.Add([]byte(`{}`))

	f.Fuzz(func(t *testing.T, data []byte) {
		// Must never panic regardless of input bytes.
		tr, err := ParseReader(bytes.NewReader(data))
		if err == nil && tr == nil {
			t.Fatal("nil trace with nil error")
		}
	})
}
