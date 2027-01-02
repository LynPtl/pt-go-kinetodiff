package report

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/cluster"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/gate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trend"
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

func TestHTMLPlaceholderInjectionAndMarkdownSecurityAndUTF8Trunc(t *testing.T) {
	// P0-3 Repro #2: TraceName containing literal "__DATA_JSON__" must NOT corrupt HTML payload!
	rep := &analyze.Report{
		TraceName:   "bad__DATA_JSON__name.json",
		GPUWindowUs: 1000,
		WallTimeUs:  1000,
		Kernels: []analyze.KernelStat{
			{Name: "evil`kernel`<img src=x onerror=alert(1)>\r\n|pipe", Class: "compute", Calls: 1, TotalUs: 500},
		},
		Findings: []analyze.Finding{
			{
				ID:             "test",
				Severity:       analyze.SeverityWarn,
				Title:          "Bad <script>title</script>",
				Metric:         "100`ms`",
				Summary:        "Summary with </details> & `code`",
				Evidence:       []string{"<img src=x>"},
				Recommendation: "Fix it",
			},
		},
	}

	var htmlBuf bytes.Buffer
	if err := WriteAnalyzeHTML(&htmlBuf, rep); err != nil {
		t.Fatalf("WriteAnalyzeHTML failed: %v", err)
	}
	htmlStr := htmlBuf.String()
	// Verify script block does NOT still contain literal unreplaced __DATA_JSON__.
	if strings.Contains(htmlStr, `<script id="kinetodiff-data" type="application/json">__DATA_JSON__</script>`) {
		t.Fatalf("P0-3: HTML script data placeholder left unreplaced when TraceName contains __DATA_JSON__")
	}
	// Extract embedded JSON from <script id="kinetodiff-data"> and verify valid JSON!
	marker := `<script id="kinetodiff-data" type="application/json">`
	sIdx := strings.Index(htmlStr, marker)
	if sIdx < 0 {
		t.Fatal("missing kinetodiff-data script tag")
	}
	rest := htmlStr[sIdx+len(marker):]
	eIdx := strings.Index(rest, `</script>`)
	if eIdx < 0 {
		t.Fatal("missing closing script tag")
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(strings.ReplaceAll(rest[:eIdx], `\/`, `/`)), &payload); err != nil {
		t.Fatalf("embedded HTML JSON failed to parse: %v", err)
	}

	// P0-12: Markdown escaping must neutralize raw HTML, backticks, CR/LF, and pipes.
	var mdBuf bytes.Buffer
	if err := WriteAnalyzeMarkdown(&mdBuf, rep, 10); err != nil {
		t.Fatalf("WriteAnalyzeMarkdown failed: %v", err)
	}
	mdStr := mdBuf.String()
	if strings.Contains(mdStr, "<script>") || strings.Contains(mdStr, "</details>") || strings.Contains(mdStr, "\r") {
		t.Fatalf("P0-12: Markdown output contains unescaped HTML or CR:\n%s", mdStr)
	}
	if !strings.Contains(mdStr, "``evil`kernel`") {
		t.Fatalf("P0-12: expected dynamic double-backtick fence for kernel containing backtick:\n%s", mdStr)
	}

	// P1-12: UTF-8 rune-safe truncation must not split multi-byte runes.
	if got := trunc("αβγδεζηθ", 6); got != "αβγ..." {
		t.Fatalf("trunc UTF-8 = %q, want αβγ...", got)
	}
}

func TestDiffHTMLDeduplicatesAndCapsPayload(t *testing.T) {
	// P1-8: Diff HTML strips redundant baseline/candidate kernel lists and honors maxRows cap.
	base := &analyze.Report{TraceName: "base"}
	cand := &analyze.Report{TraceName: "cand"}
	for i := 0; i < 30; i++ {
		k := analyze.KernelStat{Name: "k_" + string(rune('a'+i%26)) + "_" + string(rune('0'+i/10)), Class: "compute", Calls: 1, TotalUs: float64(1000 + i)}
		base.Kernels = append(base.Kernels, k)
		cand.Kernels = append(cand.Kernels, k)
	}
	dr := diff.Compare(base, cand, diff.DefaultOptions())
	var buf bytes.Buffer
	if err := WriteDiffHTMLWithLimit(&buf, dr, 10); err != nil {
		t.Fatalf("WriteDiffHTMLWithLimit: %v", err)
	}
	htmlStr := buf.String()
	marker := `<script id="kinetodiff-data" type="application/json">`
	sIdx := strings.Index(htmlStr, marker)
	rest := htmlStr[sIdx+len(marker):]
	eIdx := strings.Index(rest, `</script>`)
	var payload struct {
		Diff struct {
			Kernels  []any `json:"kernels"`
			Baseline struct {
				Kernels []any `json:"kernels"`
			} `json:"baseline"`
			Candidate struct {
				Kernels []any `json:"kernels"`
			} `json:"candidate"`
		} `json:"diff"`
	}
	if err := json.Unmarshal([]byte(strings.ReplaceAll(rest[:eIdx], `\/`, `/`)), &payload); err != nil {
		t.Fatalf("unmarshal trimmed diff HTML payload: %v", err)
	}
	if len(payload.Diff.Kernels) != 10 {
		t.Fatalf("expected 10 capped kernels in Diff HTML, got %d", len(payload.Diff.Kernels))
	}
	if len(payload.Diff.Baseline.Kernels) != 0 || len(payload.Diff.Candidate.Kernels) != 0 {
		t.Fatalf("expected redundant baseline/candidate kernels stripped from Diff HTML")
	}
	// Ensure caller's dr was NOT mutated.
	if len(dr.Kernels) != 30 || len(dr.Baseline.Kernels) != 30 {
		t.Fatalf("WriteDiffHTMLWithLimit mutated caller DiffReport")
	}
}

func TestClusterReportAllFormatsAndSecurity(t *testing.T) {
	cr := &cluster.ClusterReport{
		SchemaVersion: cluster.SchemaVersion,
		ClusterName:   "cluster__DATA_JSON__<script>",
		WorldSize:     2,
		Backend:       "nccl",
		Ranks: []cluster.RankSummary{
			{Rank: 0, TraceName: "r0", ActiveGPUPct: 92, ComputeUs: 10000, CommUs: 4000, PeakVRAMBytes: 10 << 30},
			{Rank: 1, TraceName: "r1", ActiveGPUPct: 95, ComputeUs: 13000, CommUs: 1000, PeakVRAMBytes: 8 << 30, IsPrimaryStraggler: true},
		},
		Imbalance: cluster.ImbalanceMetrics{
			ClusterActiveGPUPct:      93.5,
			ComputeMinUs:             10000,
			ComputeMaxUs:             13000,
			ComputeSkewPct:           30.0,
			ComputeMinRank:           0,
			ComputeMaxRank:           1,
			HasComm:                  true,
			CommSkewPct:              300.0,
			TotalWastedBarrierWaitUs: 3000,
			HasMemory:                true,
			PeakVRAMMinBytes:         8 << 30,
			PeakVRAMMaxBytes:         10 << 30,
			PeakVRAMImbalancePct:     25.0,
			PeakVRAMMinRank:          1,
			PeakVRAMMaxRank:          0,
		},
		Straggler: cluster.StragglerAnalysis{
			Type:                 cluster.StragglerPersistent,
			PrimaryStragglerRank: 1,
			SlowestStepSharePct:  100,
			StepsAnalyzed:        3,
		},
		Collectives: []cluster.CollectiveSkewStat{
			{Name: "ncclAllReduce`evil`", Family: "AllReduce", RanksPresent: 2, TotalCalls: 10, MinTotalUs: 1000, MaxTotalUs: 4000, MinRank: 1, MaxRank: 0, SkewPct: 300, WastedWaitUs: 3000},
		},
	}
	cluster.EvaluateGate(cr, cluster.GatePolicy{MaxComputeSkewPct: cluster.Float64Ptr(15.0)})

	var buf bytes.Buffer
	if err := WriteClusterText(&buf, cr); err != nil || !strings.Contains(buf.String(), "KINETODIFF CLUSTER ANALYSIS") {
		t.Fatalf("WriteClusterText failed: %v", err)
	}

	buf.Reset()
	if err := WriteClusterJSON(&buf, cr); err != nil {
		t.Fatalf("WriteClusterJSON failed: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(buf.Bytes(), &parsed); err != nil {
		t.Fatalf("invalid cluster JSON: %v", err)
	}

	buf.Reset()
	if err := WriteClusterMarkdown(&buf, cr); err != nil {
		t.Fatalf("WriteClusterMarkdown failed: %v", err)
	}
	md := buf.String()
	if !strings.Contains(md, "CI GATE FAILED") || !strings.Contains(md, "`` ncclAllReduce`evil` ``") {
		t.Fatalf("unexpected cluster Markdown:\n%s", md)
	}

	buf.Reset()
	if err := WriteClusterHTML(&buf, cr); err != nil {
		t.Fatalf("WriteClusterHTML failed: %v", err)
	}
	htmlStr := buf.String()
	if strings.Contains(htmlStr, `<script id="kinetodiff-data" type="application/json">__DATA_JSON__</script>`) {
		t.Fatalf("cluster HTML placeholder left unreplaced when ClusterName contains __DATA_JSON__")
	}
	marker := `<script id="kinetodiff-data" type="application/json">`
	sIdx := strings.Index(htmlStr, marker)
	rest := htmlStr[sIdx+len(marker):]
	eIdx := strings.Index(rest, `</script>`)
	if err := json.Unmarshal([]byte(strings.ReplaceAll(rest[:eIdx], `\/`, `/`)), &parsed); err != nil {
		t.Fatalf("cluster HTML embedded JSON failed to parse: %v", err)
	}
}

func TestWave4BReportAndFlamegraphExports(t *testing.T) {
	// P2-3: mdCode("") -> `<unnamed>`, a\|b escapes backslash before pipe so GFM table cell never splits.
	if got := mdCode(""); got != "`<unnamed>`" {
		t.Fatalf("P2-3: mdCode(\"\") = %q, want `<unnamed>`", got)
	}
	if got := mdCode(`a\|b`); got != "`a\\\\\\|b`" {
		t.Fatalf("P2-3: mdCode(`a\\|b`) = %q, want `a\\\\\\|b`", got)
	}

	// P2-1: ClusterReport.Warnings surfaced in text, markdown, and HTML.
	crWarn := &cluster.ClusterReport{
		SchemaVersion: cluster.SchemaVersion,
		ClusterName:   "warn-cluster",
		WorldSize:     2,
		Warnings:      []string{"skipped non-trace JSON policy.json"},
		Ranks: []cluster.RankSummary{
			{Rank: 0, TraceName: "r0", ActiveGPUPct: 90, ComputeUs: 1000},
			{Rank: 1, TraceName: "r1", ActiveGPUPct: 90, ComputeUs: 1000},
		},
	}
	var tb, mb, hb bytes.Buffer
	_ = WriteClusterText(&tb, crWarn)
	_ = WriteClusterMarkdown(&mb, crWarn)
	_ = WriteClusterHTML(&hb, crWarn)
	if !strings.Contains(tb.String(), "skipped non-trace JSON policy.json") {
		t.Fatalf("P2-1: warning missing from cluster text")
	}
	if !strings.Contains(mb.String(), "### Warnings") || !strings.Contains(mb.String(), "skipped non-trace JSON policy.json") {
		t.Fatalf("P2-1: warning missing from cluster markdown")
	}
	if !strings.Contains(hb.String(), "warningsBanner") {
		t.Fatalf("P2-1: warningsBanner missing from cluster HTML")
	}

	// Bug #5: Uniform Peak VRAM display, Host-Side Straggler formatting, and ncclDevKernelArgsStorage stripping.
	crBug5 := &cluster.ClusterReport{
		SchemaVersion: cluster.SchemaVersion,
		ClusterName:   "fsdp-2xt4",
		WorldSize:     2,
		Backend:       "nccl",
		Ranks: []cluster.RankSummary{
			{Rank: 0, TraceName: "r0", ActiveGPUPct: 66.5, ComputeUs: 167110, CommUs: 95190, IdlePct: 33.5, HostWaitPct: 28.3, PeakVRAMBytes: 511285658, IsPrimaryStraggler: true},
			{Rank: 1, TraceName: "r1", ActiveGPUPct: 77.5, ComputeUs: 168680, CommUs: 158130, IdlePct: 22.5, HostWaitPct: 17.6, PeakVRAMBytes: 511285658},
		},
		Imbalance: cluster.ImbalanceMetrics{
			ClusterActiveGPUPct:      72.0,
			ComputeMinUs:             167110,
			ComputeMaxUs:             168680,
			ComputeSkewPct:           0.9,
			ComputeMinRank:           0,
			ComputeMaxRank:           1,
			HasComm:                  true,
			CommSkewPct:              66.1,
			CommMinRank:              0,
			CommMaxRank:              1,
			TotalWastedBarrierWaitUs: 62940,
			HasMemory:                true,
			PeakVRAMMinBytes:         511285658,
			PeakVRAMMaxBytes:         511285658,
			PeakVRAMSpreadBytes:      0,
			PeakVRAMImbalancePct:     0,
			PeakVRAMMaxMinRatio:      1.0,
			PeakVRAMMinRank:          0,
			PeakVRAMMaxRank:          0,
		},
		Straggler: cluster.StragglerAnalysis{
			Type:                 cluster.StragglerHost,
			PrimaryStragglerRank: 0,
			InverseCommConfirmed: true,
			PeerBarrierWaitUs:    62940,
			StepsAnalyzed:        5,
		},
		Collectives: []cluster.CollectiveSkewStat{
			{
				Name:         "ncclDevKernel_ReduceScatter_f16_RING(ncclDevKernelArgsStorage<4096ul>)",
				Family:       "ReduceScatter",
				RanksPresent: 2,
				TotalCalls:   90,
				MinTotalUs:   31110,
				MaxTotalUs:   63340,
				MinRank:      0,
				MaxRank:      1,
				SkewPct:      103.6,
				WastedWaitUs: 32230,
			},
		},
	}
	var b5Txt, b5Md, b5HTML bytes.Buffer
	if err := WriteClusterText(&b5Txt, crBug5); err != nil {
		t.Fatal(err)
	}
	if err := WriteClusterMarkdown(&b5Md, crBug5); err != nil {
		t.Fatal(err)
	}
	if err := WriteClusterHTML(&b5HTML, crBug5); err != nil {
		t.Fatal(err)
	}
	for _, outStr := range []string{b5Txt.String(), b5Md.String()} {
		if !strings.Contains(outStr, "Uniform 487.6 MiB across all 2 ranks") {
			t.Fatalf("Bug #5: expected uniform Peak VRAM string, got:\n%s", outStr)
		}
		if strings.Contains(outStr, "ncclDevKernelArgsStorage") {
			t.Fatalf("Bug #5: expected ncclDevKernelArgsStorage stripped from display:\n%s", outStr)
		}
		if !strings.Contains(outStr, "ncclDevKernel_ReduceScatter_f16_RING") {
			t.Fatalf("Bug #5: expected full untruncated ncclDevKernel_ReduceScatter_f16_RING:\n%s", outStr)
		}
		if !strings.Contains(outStr, "host-side lag") {
			t.Fatalf("Bug #5: expected host-side lag summary for StragglerHost:\n%s", outStr)
		}
	}
	if !strings.Contains(b5HTML.String(), "HOST STRAGGLER") {
		t.Fatalf("Bug #5: expected HOST STRAGGLER handling in cluster HTML")
	}

	// Single-rank uniform Peak VRAM must use singular "(1 rank)" instead of "all 1 ranks".
	crOneRank := &cluster.ClusterReport{
		SchemaVersion: cluster.SchemaVersion,
		ClusterName:   "single-rank",
		WorldSize:     1,
		Ranks: []cluster.RankSummary{
			{Rank: 0, TraceName: "r0", ActiveGPUPct: 90, ComputeUs: 10000, PeakVRAMBytes: 511285658},
		},
		Imbalance: cluster.ImbalanceMetrics{
			HasMemory:           true,
			PeakVRAMMinBytes:    511285658,
			PeakVRAMMaxBytes:    511285658,
			PeakVRAMSpreadBytes: 0,
		},
	}
	var oneTxt, oneMd bytes.Buffer
	_ = WriteClusterText(&oneTxt, crOneRank)
	_ = WriteClusterMarkdown(&oneMd, crOneRank)
	for _, outStr := range []string{oneTxt.String(), oneMd.String()} {
		if strings.Contains(outStr, "all 1 ranks") || !strings.Contains(outStr, "Uniform 487.6 MiB (1 rank)") {
			t.Fatalf("single-rank uniform VRAM grammar bug:\n%s", outStr)
		}
	}

	// P1-7: Verify TDZ fix (no startup setTheme(saved) before canvas declarations) and .canvas-scroll.
	if strings.Contains(clusterHTMLTemplate, "setTheme(saved)") || strings.Contains(htmlTemplate, "setTheme(saved)") {
		t.Fatalf("P1-7: found TDZ-triggering setTheme(saved) in HTML asset")
	}
	if !strings.Contains(clusterHTMLTemplate, "canvas-scroll") || !strings.Contains(htmlTemplate, "canvas-scroll") {
		t.Fatalf("P1-7: missing .canvas-scroll wrapper in HTML assets")
	}

	// B1 + B2: Roofline output in text/markdown + Folded & Speedscope flamegraph export.
	rep := &analyze.Report{
		TraceName: "demo.json",
		Roofline: analyze.RooflineSummary{
			HasRoofline:       true,
			GPU:               analyze.GPUSpec{Name: "Tesla T4", ComputeCap: "sm_75", PeakFP16TFLOPS: 65, PeakHBMBandwidthGBs: 300, RidgePointFP16: 216.7},
			AnalyzedKernels:   1,
			ComputeBoundCount: 1,
			WeightedTFLOPS:    25.4,
			WeightedMFUPct:    39.1,
			MeanIntensity:     320.0,
			Points: []analyze.RooflinePoint{
				{KernelName: "turing_fp16_gemm", OwnerOp: "aten::mm", Precision: "fp16", Calls: 4, TotalUs: 2000, ArithmeticIntensity: 320, AchievedTFLOPS: 25.4, AchievedBandwidthGBs: 79.4, HardwareMFUPct: 39.1, RoofTFLOPS: 65, Bound: "compute_bound"},
			},
		},
		CallTree: &analyze.CallTreeNode{
			Name: "root", Kind: "root", GPUUs: 1500, TotalCPUUs: 2000, SyncUs: 200,
			Children: []*analyze.CallTreeNode{
				{
					Name: "ProfilerStep#1", Kind: "user_annotation", GPUUs: 1500, TotalCPUUs: 2000, SelfCPUUs: 300, SyncUs: 200,
					Children: []*analyze.CallTreeNode{
						{Name: "aten::mm;semi", Kind: "cpu_op", GPUUs: 1200, TotalCPUUs: 1000, SelfCPUUs: 1000, SyncUs: 0},
						{Name: "aten::item", Kind: "cpu_op", GPUUs: 300, TotalCPUUs: 700, SelfCPUUs: 700, SyncUs: 200},
					},
				},
			},
		},
	}

	var rTxt, rMd bytes.Buffer
	_ = WriteAnalyzeText(&rTxt, rep, 10)
	_ = WriteAnalyzeMarkdown(&rMd, rep, 10)
	if !strings.Contains(rTxt.String(), "GPU HARDWARE ROOFLINE") || !strings.Contains(rMd.String(), "GPU Hardware Roofline") {
		t.Fatalf("B1: Roofline summary missing from text/markdown output")
	}

	// Folded export (gpu) must sanitize semicolons inside frame names and output valid "<stack> <us>" lines.
	var foldedBuf bytes.Buffer
	if err := WriteFoldedStacks(&foldedBuf, rep, "gpu"); err != nil {
		t.Fatalf("WriteFoldedStacks: %v", err)
	}
	folded := foldedBuf.String()
	if !strings.Contains(folded, "ProfilerStep#1;aten::mm_semi 1200\n") || !strings.Contains(folded, "ProfilerStep#1;aten::item 300\n") {
		t.Fatalf("unexpected folded GPU output:\n%s", folded)
	}

	// Speedscope v0.0.1 export (cpu) must validate schema structure.
	var ssBuf bytes.Buffer
	if err := WriteSpeedscopeJSON(&ssBuf, rep, "cpu"); err != nil {
		t.Fatalf("WriteSpeedscopeJSON: %v", err)
	}
	var ssDoc struct {
		Schema   string `json:"$schema"`
		Version  string `json:"version"`
		Exporter string `json:"exporter"`
		Shared   struct {
			Frames []struct{ Name string } `json:"frames"`
		} `json:"shared"`
		Profiles []struct {
			Type    string    `json:"type"`
			Unit    string    `json:"unit"`
			Samples [][]int   `json:"samples"`
			Weights []float64 `json:"weights"`
		} `json:"profiles"`
	}
	if err := json.Unmarshal(ssBuf.Bytes(), &ssDoc); err != nil {
		t.Fatalf("invalid Speedscope JSON: %v", err)
	}
	if ssDoc.Version != "0.0.1" || len(ssDoc.Profiles) != 1 || ssDoc.Profiles[0].Type != "sampled" || ssDoc.Profiles[0].Unit != "microseconds" {
		t.Fatalf("unexpected Speedscope header: %+v", ssDoc)
	}
	if len(ssDoc.Profiles[0].Samples) != len(ssDoc.Profiles[0].Weights) || len(ssDoc.Profiles[0].Samples) < 2 {
		t.Fatalf("unexpected Speedscope samples/weights: %+v", ssDoc.Profiles[0])
	}
}

func TestWave5BReportAndExportRegressions(t *testing.T) {
	// P0-4 + P1-9: WriteClusterText MUST NOT emit raw Markdown "### Warnings",
	// and MUST format UNBOUNDED (min=0) consistently in text & markdown when ComputeMinZero/CommMinZero is true!
	crDead := &cluster.ClusterReport{
		SchemaVersion: cluster.SchemaVersion,
		ClusterName:   "dead-rank",
		WorldSize:     2,
		Warnings:      []string{"skipped policy.json"},
		Imbalance: cluster.ImbalanceMetrics{
			ComputeMinZero: true,
			ComputeMaxUs:   5000,
			ComputeMinRank: 0,
			ComputeMaxRank: 1,
			HasComm:        true,
			CommMinZero:    true,
			CommMaxUs:      2000,
		},
		Ranks: []cluster.RankSummary{
			{Rank: 0, TraceName: "r0"},
			{Rank: 1, TraceName: "r1", ComputeUs: 5000, CommUs: 2000},
		},
	}
	var txtBuf, mdBuf bytes.Buffer
	_ = WriteClusterText(&txtBuf, crDead)
	_ = WriteClusterMarkdown(&mdBuf, crDead)
	if strings.Contains(txtBuf.String(), "### Warnings") {
		t.Fatalf("P0-4: WriteClusterText emitted raw Markdown ### Warnings:\n%s", txtBuf.String())
	}
	if !strings.Contains(txtBuf.String(), "UNBOUNDED (min=0)") || !strings.Contains(mdBuf.String(), "UNBOUNDED (min=0)") {
		t.Fatalf("P1-9: missing UNBOUNDED (min=0) in text/markdown:\ntxt=%s\nmd=%s", txtBuf.String(), mdBuf.String())
	}

	// P1-5: Export --metric cpu must preserve residual CPU time from truncated CallTree children
	// AND must not drop sub-0.5us samples!
	repTrunc := &analyze.Report{
		TraceName: "trunc.json",
		CallTree: &analyze.CallTreeNode{
			Name: "root", Kind: "root", TotalCPUUs: 1000,
			Children: []*analyze.CallTreeNode{
				{
					// Suppose 400us of children were truncated out of CallTree (TotalCPUUs=1000, SelfCPUUs=100, shown child=500 -> residual=500!).
					Name: "parent", Kind: "cpu_op", TotalCPUUs: 1000, SelfCPUUs: 100,
					Children: []*analyze.CallTreeNode{
						{Name: "child", Kind: "cpu_op", TotalCPUUs: 500, SelfCPUUs: 500},
					},
				},
			},
		},
	}
	var foldTrunc bytes.Buffer
	if err := WriteFoldedStacks(&foldTrunc, repTrunc, "cpu"); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(foldTrunc.String(), "parent 500\n") || !strings.Contains(foldTrunc.String(), "parent;child 500\n") {
		t.Fatalf("P1-5: truncated CPU time dropped in folded export:\n%s", foldTrunc.String())
	}

	// P1-5b + P2-3: Sub-0.5us kernel exports cleanly AND Speedscope endValue == sum(weights) identically!
	repTiny := &analyze.Report{
		TraceName: "tiny.json",
		Kernels: []analyze.KernelStat{
			{Name: "k1", Class: "compute", TotalUs: 0.334},
			{Name: "k2", Class: "compute", TotalUs: 0.334},
			{Name: "k3", Class: "compute", TotalUs: 0.334},
		},
	}
	var foldTiny, ssTiny bytes.Buffer
	_ = WriteFoldedStacks(&foldTiny, repTiny, "gpu")
	if strings.TrimSpace(foldTiny.String()) == "" {
		t.Fatalf("P1-5b: sub-0.5us trace produced empty folded export")
	}
	_ = WriteSpeedscopeJSON(&ssTiny, repTiny, "gpu")
	var ssParsed struct {
		Profiles []struct {
			StartValue float64   `json:"startValue"`
			EndValue   float64   `json:"endValue"`
			Weights    []float64 `json:"weights"`
		} `json:"profiles"`
	}
	if err := json.Unmarshal(ssTiny.Bytes(), &ssParsed); err != nil {
		t.Fatalf("Speedscope JSON parse: %v", err)
	}
	p := ssParsed.Profiles[0]
	if len(p.Weights) != 3 {
		t.Fatalf("P1-5b: expected 3 Speedscope weights for sub-0.5us kernels, got %d", len(p.Weights))
	}
	var wSum float64
	for _, w := range p.Weights {
		wSum += w
	}
	if math.Abs((p.EndValue-p.StartValue)-wSum) > 1e-9 {
		t.Fatalf("P2-3: Speedscope endValue=%v != sum(weights)=%v", p.EndValue, wSum)
	}
}

func TestTrendReportAllFormatsAndSecurity(t *testing.T) {
	tr := &trend.TrendReport{
		SchemaVersion:     trend.SchemaVersion,
		SeriesName:        "trend__DATA_JSON__<script>",
		RunCount:          3,
		PrimaryMetricID:   "mean_step",
		PrimaryMetricName: "Mean Step Latency",
		PrimaryMetricUnit: "ms",
		Runs: []trend.RunPoint{
			{Index: 0, Label: "c1", SourceType: "report_json", PrimaryLatencyUs: 10000, ActiveGPUPct: 95, IdlePct: 5, PeakVRAMBytes: 1 << 30},
			{Index: 1, Label: "c2", SourceType: "report_json", PrimaryLatencyUs: 10500, ActiveGPUPct: 93, IdlePct: 7, PeakVRAMBytes: 1 << 30},
			{Index: 2, Label: "c3", SourceType: "kineto_trace", PrimaryLatencyUs: 14000, ActiveGPUPct: 82, IdlePct: 18, SyncStallUs: 3000, PeakVRAMBytes: 2 << 30},
		},
		Metrics: map[string]trend.MetricTrend{
			"primary_latency": {ID: "primary_latency", Name: "Mean Step Latency", Unit: "ms", First: 10, Latest: 14, CumulativeDelta: 4, CumulativePct: 40, SlopePerRun: 2, SlopePctPerRun: 20, R2: 0.85, Direction: "regressing", Values: []float64{10, 10.5, 14}},
			"idle_pct":        {ID: "idle_pct", Name: "GPU Idle / Bubble", Unit: "%", First: 5, Latest: 18, CumulativeDelta: 13, SlopePerRun: 6.5, R2: 0.82, Values: []float64{5, 7, 18}},
			"peak_vram_mib":   {ID: "peak_vram_mib", Name: "Peak Allocated VRAM", Unit: "MiB", First: 1024, Latest: 2048, CumulativeDelta: 1024, CumulativePct: 100, R2: 0.75, Values: []float64{1024, 1024, 2048}},
		},
		PrimaryChangePoint: &trend.ChangePoint{
			Detected: true, RunIndex: 2, RunLabel: "c3", MetricID: "primary_latency",
			BeforeMean: 10.25, AfterMean: 14, Delta: 3.75, DeltaPct: 36.6, VarianceReductionPct: 98.0,
		},
		Kernels: []trend.KernelTrend{
			{Name: "gemm`evil`|pipe", Class: "compute", FirstUs: 5000, LatestUs: 8000, DeltaUs: 3000, DeltaPct: 60, R2: 0.85, Status: "creeping", ValuesUs: []float64{5000, 5200, 8000}},
		},
		Warnings: []string{"skipped version.json"},
	}
	trend.EvaluateGate(tr, trend.GatePolicy{MaxCumulativeRegressionPct: trend.Float64Ptr(15.0)})

	var buf bytes.Buffer
	if err := WriteTrendText(&buf, tr, 10); err != nil {
		t.Fatalf("WriteTrendText: %v", err)
	}
	if !strings.Contains(buf.String(), "KINETODIFF LONGITUDINAL TREND") || strings.Contains(buf.String(), "### Warnings") {
		t.Fatalf("unexpected trend text:\n%s", buf.String())
	}

	buf.Reset()
	if err := WriteTrendJSON(&buf, tr); err != nil {
		t.Fatalf("WriteTrendJSON: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(buf.Bytes(), &parsed); err != nil {
		t.Fatalf("invalid trend JSON: %v", err)
	}

	buf.Reset()
	if err := WriteTrendMarkdown(&buf, tr, 10); err != nil {
		t.Fatalf("WriteTrendMarkdown: %v", err)
	}
	md := buf.String()
	if !strings.Contains(md, "CI GATE FAILED") || !strings.Contains(md, "``gemm`evil`\\|pipe``") {
		t.Fatalf("unexpected trend markdown:\n%s", md)
	}

	buf.Reset()
	if err := WriteTrendHTML(&buf, tr); err != nil {
		t.Fatalf("WriteTrendHTML: %v", err)
	}
	htmlStr := buf.String()
	if strings.Contains(htmlStr, `<script id="kinetodiff-data" type="application/json">__DATA_JSON__</script>`) {
		t.Fatalf("trend HTML placeholder left unreplaced")
	}
	if strings.Contains(trendHTMLTemplate, "setTheme(saved)") {
		t.Fatalf("trend.html must not contain TDZ setTheme(saved)")
	}
	marker := `<script id="kinetodiff-data" type="application/json">`
	sIdx := strings.Index(htmlStr, marker)
	rest := htmlStr[sIdx+len(marker):]
	eIdx := strings.Index(rest, `</script>`)
	if err := json.Unmarshal([]byte(strings.ReplaceAll(rest[:eIdx], `\/`, `/`)), &parsed); err != nil {
		t.Fatalf("trend HTML embedded JSON failed to parse: %v", err)
	}
}

func TestWave7BTrendReportAndHTMLRegressions(t *testing.T) {
	kernels := make([]trend.KernelTrend, 25)
	for i := range kernels {
		kernels[i] = trend.KernelTrend{
			Name: "k_" + strings.Repeat("x", i+1), Class: "compute",
			FirstUs: 1000, LatestUs: 2000, DeltaUs: 1000, DeltaPct: 100, R2: 0.9, Status: "creeping",
		}
	}
	tr := &trend.TrendReport{
		SchemaVersion:     trend.SchemaVersion,
		SeriesName:        "wave7b-check",
		RunCount:          3,
		PrimaryMetricID:   "mean_step",
		PrimaryMetricName: "Mean Step Latency",
		PrimaryMetricUnit: "ms",
		Runs: []trend.RunPoint{
			{Index: 0, Label: "r1", PrimaryLatencyUs: 10_000},
			{Index: 1, Label: "r2", PrimaryLatencyUs: 11_000},
			{Index: 2, Label: "r3", PrimaryLatencyUs: 12_000},
		},
		Metrics: map[string]trend.MetricTrend{
			"primary_latency": {ID: "primary_latency", Name: "Mean Step Latency", Unit: "ms", First: 10, Latest: 12, CumulativeDelta: 2, CumulativePct: 20, R2: 1.0},
			"idle_pct":        {ID: "idle_pct", Name: "GPU Idle / Bubble", Unit: "%", First: 1, Latest: 2},
		},
		Kernels: kernels,
	}

	// P2-4: WriteTrendText prints full Primary Metric name without 10-char "Mean St..." truncation.
	var txtBuf bytes.Buffer
	if err := WriteTrendText(&txtBuf, tr, 5); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(txtBuf.String(), "Mean Step Latency") || strings.Contains(txtBuf.String(), "Mean St...") {
		t.Fatalf("P2-4: WriteTrendText truncated primary metric name:\n%s", txtBuf.String())
	}

	// P1-6: WriteTrendHTMLWithLimit caps embedded kernels without mutating tr and records total_kernels.
	var htmlBuf bytes.Buffer
	if err := WriteTrendHTMLWithLimit(&htmlBuf, tr, 5); err != nil {
		t.Fatal(err)
	}
	if len(tr.Kernels) != 25 {
		t.Fatalf("P1-6: WriteTrendHTMLWithLimit mutated caller tr.Kernels (len=%d)", len(tr.Kernels))
	}
	marker := `<script id="kinetodiff-data" type="application/json">`
	htmlStr := htmlBuf.String()
	sIdx := strings.Index(htmlStr, marker)
	rest := htmlStr[sIdx+len(marker):]
	eIdx := strings.Index(rest, `</script>`)
	var payload struct {
		TotalKernels int `json:"total_kernels"`
		Trend        struct {
			Kernels []trend.KernelTrend `json:"kernels"`
		} `json:"trend"`
	}
	if err := json.Unmarshal([]byte(strings.ReplaceAll(rest[:eIdx], `\/`, `/`)), &payload); err != nil {
		t.Fatal(err)
	}
	if payload.TotalKernels != 25 || len(payload.Trend.Kernels) != 5 {
		t.Fatalf("P1-6: expected total_kernels=25 and 5 embedded kernels, got total=%d embedded=%d", payload.TotalKernels, len(payload.Trend.Kernels))
	}

	// P1-1, P1-5, P1-6, P1-7, P2-1, P2-7 template invariants.
	for _, want := range []string{"csvFmt", "maxBuckets = 40", "cpIsImprovement", "ctx.clip()", "truncEllipsis", "VRAM.cumulative_pct_na"} {
		if !strings.Contains(trendHTMLTemplate, want) {
			t.Fatalf("trend.html missing expected Wave 7C fix %q", want)
		}
	}
}
