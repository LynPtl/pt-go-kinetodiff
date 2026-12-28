package report

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/gate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
)

func TestAllReportFormats(t *testing.T) {
	rawBase := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":1000,"dur":1000},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":1010,"dur":200},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1020,"dur":10,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"gemm</script>_v1","pid":0,"tid":7,"ts":1040,"dur":800,"args":{"correlation":1,"device":0,"stream":7}}
	]}`
	rawCand := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":1000,"dur":1500},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":1010,"dur":200},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1020,"dur":10,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"gemm</script>_v1","pid":0,"tid":7,"ts":1040,"dur":1100,"args":{"correlation":1,"device":0,"stream":7}}
	]}`

	bTr, err := parser.ParseReader(strings.NewReader(rawBase))
	if err != nil {
		t.Fatal(err)
	}
	cTr, err := parser.ParseReader(strings.NewReader(rawCand))
	if err != nil {
		t.Fatal(err)
	}
	bRep := analyze.Analyze(bTr, analyze.DefaultOptions())
	cRep := analyze.Analyze(cTr, analyze.DefaultOptions())
	dr := diff.Compare(bRep, cRep, diff.DefaultOptions())
	gate.Evaluate(dr, gate.Policy{MaxWallRegressionPct: gate.Float64Ptr(5.0)})

	// Analyze formats
	var buf bytes.Buffer
	if err := WriteAnalyzeText(&buf, bRep, 10); err != nil || !strings.Contains(buf.String(), "KINETODIFF TRACE ANALYSIS") {
		t.Fatalf("WriteAnalyzeText failed: %v", err)
	}

	buf.Reset()
	if err := WriteAnalyzeJSON(&buf, bRep); err != nil {
		t.Fatalf("WriteAnalyzeJSON failed: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(buf.Bytes(), &parsed); err != nil {
		t.Fatalf("invalid analyze JSON: %v", err)
	}

	buf.Reset()
	if err := WriteAnalyzeMarkdown(&buf, bRep, 10); err != nil || !strings.Contains(buf.String(), "## kinetodiff Performance Analysis") {
		t.Fatalf("WriteAnalyzeMarkdown failed: %v", err)
	}

	buf.Reset()
	if err := WriteAnalyzeHTML(&buf, bRep); err != nil {
		t.Fatalf("WriteAnalyzeHTML failed: %v", err)
	}
	htmlStr := buf.String()
	if !strings.Contains(htmlStr, "kinetodiff-data") || strings.Contains(htmlStr, "gemm</script>_v1") {
		t.Fatalf("HTML report missing payload or unescaped </script> tag")
	}

	// Diff formats
	buf.Reset()
	if err := WriteDiffText(&buf, dr, 10); err != nil || !strings.Contains(buf.String(), "CI REGRESSION GATE: [FAIL]") {
		t.Fatalf("WriteDiffText failed: %v", err)
	}

	buf.Reset()
	if err := WriteDiffJSON(&buf, dr); err != nil {
		t.Fatalf("WriteDiffJSON failed: %v", err)
	}
	if err := json.Unmarshal(buf.Bytes(), &parsed); err != nil {
		t.Fatalf("invalid diff JSON: %v", err)
	}

	buf.Reset()
	if err := WriteDiffMarkdown(&buf, dr, 10); err != nil || !strings.Contains(buf.String(), "CI GATE FAILED") {
		t.Fatalf("WriteDiffMarkdown failed: %v", err)
	}

	buf.Reset()
	if err := WriteDiffHTML(&buf, dr); err != nil || !strings.Contains(buf.String(), `"mode":"diff"`) {
		t.Fatalf("WriteDiffHTML failed: %v", err)
	}
}
