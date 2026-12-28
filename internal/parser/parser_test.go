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
