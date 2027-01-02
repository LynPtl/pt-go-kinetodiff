package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCLIEndToEndGenDemoAnalyzeDiffAndGate(t *testing.T) {
	dir := t.TempDir()

	// 1. gen-demo
	var out, errBuf bytes.Buffer
	code := run([]string{"gen-demo", "--out-dir", dir, "--scenario", "all", "--scale", "small"}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("gen-demo failed (code=%d): %s", code, errBuf.String())
	}

	basePath := filepath.Join(dir, "baseline_small.json")
	syncPath := filepath.Join(dir, "sync-leak_small.json")
	htmlAnalyze := filepath.Join(dir, "analyze.html")
	htmlDiff := filepath.Join(dir, "diff.html")

	// 2. analyze (flags after positional arg!)
	out.Reset()
	errBuf.Reset()
	code = run([]string{"analyze", basePath, "--format", "html", "--out", htmlAnalyze}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("analyze html failed (code=%d): %s", code, errBuf.String())
	}

	// 3. diff with strict CI gate against sync-leak -> MUST return exitGateFail (1)
	out.Reset()
	errBuf.Reset()
	code = run([]string{
		"diff", basePath, syncPath,
		"--format", "html", "--out", htmlDiff,
		"--max-wall-regression-pct", "5.0",
		"--max-sync-increase-ms", "2.0",
	}, &out, &errBuf)
	if code != exitGateFail {
		t.Fatalf("expected exitGateFail (1) for sync-leak regression, got %d (stderr=%s)", code, errBuf.String())
	}

	// 4. diff baseline vs baseline with strict CI gate -> MUST return exitOK (0)
	out.Reset()
	errBuf.Reset()
	code = run([]string{
		"diff", basePath, basePath,
		"--format", "markdown",
		"--max-wall-regression-pct", "1.0",
		"--max-bubble-increase-pct", "1.0",
	}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("expected exitOK (0) for identical baseline, got %d (stderr=%s)", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "CI GATE PASSED") {
		t.Fatalf("expected markdown CI GATE PASSED, got:\n%s", out.String())
	}

	// 5. invalid usage -> exitErr (2)
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"analyze"}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr (2) for missing arg, got %d", code)
	}

	// 6. version -> exitOK (0)
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"version"}, &out, &errBuf); code != exitOK || !strings.Contains(out.String(), "kinetodiff") {
		t.Fatalf("version failed: code=%d out=%q", code, out.String())
	}
}

func TestCLIValidationHelpStdinMultiOutputAndGateRepros(t *testing.T) {
	dir := t.TempDir()

	// P1-11 Repro #1: `kinetodiff diff --help` must NOT print "(default NaN)".
	var out, errBuf bytes.Buffer
	code := run([]string{"diff", "--help"}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("diff --help returned %d", code)
	}
	if strings.Contains(errBuf.String(), "NaN") {
		t.Fatalf("diff --help still prints NaN sentinel:\n%s", errBuf.String())
	}

	// P0-1: NaN / +Inf CLI gate flags must be rejected with exitErr (2).
	errBuf.Reset()
	if code := run([]string{"diff", "a.json", "b.json", "--max-wall-regression-pct", "NaN"}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr for NaN gate flag, got %d", code)
	}
	errBuf.Reset()
	if code := run([]string{"diff", "a.json", "b.json", "--max-wall-regression-pct", "+Inf"}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr for +Inf gate flag, got %d", code)
	}

	// P1-11: Invalid --format must fail BEFORE creating/truncating --out!
	badOut := filepath.Join(dir, "should_not_exist.txt")
	errBuf.Reset()
	if code := run([]string{"analyze", "nonexistent.json", "--format", "invalid", "--out", badOut}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr for invalid format, got %d", code)
	}
	if _, err := os.Stat(badOut); !os.IsNotExist(err) {
		t.Fatalf("invalid --format should not create --out file %q", badOut)
	}

	// P1-11: Negative --kernel-wait-us and --top must return exitErr (2).
	if code := run([]string{"analyze", "a.json", "--kernel-wait-us", "-10"}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr for negative --kernel-wait-us, got %d", code)
	}
	if code := run([]string{"analyze", "a.json", "--top", "-5"}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr for negative --top, got %d", code)
	}

	// P1-11 Repro #9: Non-trace JSON object (missing traceEvents) must fail with exitErr (2).
	notTrace := filepath.Join(dir, "policy.json")
	_ = os.WriteFile(notTrace, []byte(`{"hello":"world"}`), 0o644)
	if code := run([]string{"analyze", notTrace}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr for JSON without traceEvents, got %d", code)
	}

	// P1-11: Stdin ('-') support + P2-4 single-pass multi-output (--out-html, --out-md, --out-json).
	sample := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":100,"dur":500},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":120,"dur":300,"args":{"device":0,"stream":7}}
	]}`
	aHTML := filepath.Join(dir, "a.html")
	aMD := filepath.Join(dir, "a.md")
	aJSON := filepath.Join(dir, "a.json")
	out.Reset()
	errBuf.Reset()
	code = runWithStdin(
		[]string{"analyze", "-", "--clip-to-steps", "--out-html", aHTML, "--out-md", aMD, "--out-json", aJSON},
		strings.NewReader(sample), &out, &errBuf,
	)
	if code != exitOK {
		t.Fatalf("stdin multi-output analyze failed (code=%d): %s", code, errBuf.String())
	}
	for _, p := range []string{aHTML, aMD, aJSON} {
		data, err := os.ReadFile(p)
		if err != nil || len(data) == 0 {
			t.Fatalf("expected non-empty multi-output file %s: err=%v", p, err)
		}
	}
	var parsed map[string]any
	jBytes, _ := os.ReadFile(aJSON)
	if err := json.Unmarshal(jBytes, &parsed); err != nil {
		t.Fatalf("invalid JSON from --out-json: %v", err)
	}

	// P0-1 Repro #6: Typo policy file must return exitErr (2), NEVER silently exit 0!
	baseFile := filepath.Join(dir, "base.json")
	candFile := filepath.Join(dir, "cand.json")
	_ = os.WriteFile(baseFile, []byte(sample), 0o644)
	candAdded := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":100,"dur":250000},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":120,"dur":300,"args":{"device":0,"stream":7}},
		{"ph":"X","cat":"kernel","name":"slow_new_200ms","pid":0,"tid":7,"ts":500,"dur":200000,"args":{"device":0,"stream":7}}
	]}`
	_ = os.WriteFile(candFile, []byte(candAdded), 0o644)

	typoPol := filepath.Join(dir, "typo_policy.json")
	_ = os.WriteFile(typoPol, []byte(`{"max_wall_regression_pcnt": 0.1}`), 0o644)
	errBuf.Reset()
	if code := run([]string{"diff", baseFile, candFile, "--policy", typoPol}, &out, &errBuf); code != exitErr {
		t.Fatalf("P0-1 Repro #6: typo policy returned %d, want exitErr (2)", code)
	}

	// P0-2 Repro #11 + P2-4 multi-output diff: Brand-new 200ms kernel MUST fail gate (exit 1) AND still emit all multi-output files!
	dHTML := filepath.Join(dir, "d.html")
	dMD := filepath.Join(dir, "d.md")
	dJSON := filepath.Join(dir, "d.json")
	out.Reset()
	errBuf.Reset()
	code = run([]string{
		"diff", baseFile, candFile,
		"--max-kernel-regression-pct", "5.0",
		"--out-html", dHTML, "--out-md", dMD, "--out-json", dJSON,
	}, &out, &errBuf)
	if code != exitGateFail {
		t.Fatalf("P0-2 Repro #11: brand-new 200ms kernel returned %d, want exitGateFail (1); stderr=%s", code, errBuf.String())
	}
	for _, p := range []string{dHTML, dMD, dJSON} {
		data, err := os.ReadFile(p)
		if err != nil || len(data) == 0 {
			t.Fatalf("expected multi-output diff file %s even when gate fails: err=%v", p, err)
		}
	}
}

func TestCLIClusterStragglerEndToEndAndGate(t *testing.T) {
	dir := t.TempDir()
	clusterDir := filepath.Join(dir, "ranks")

	// 1. Generate 4-rank cluster-straggler demo traces.
	var out, errBuf bytes.Buffer
	code := run([]string{"gen-demo", "--out-dir", clusterDir, "--scenario", "cluster-straggler", "--ranks", "4"}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("gen-demo cluster-straggler failed (code=%d): %s", code, errBuf.String())
	}

	// 2. Verify cluster --help contains no NaN defaults.
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"cluster", "--help"}, &out, &errBuf); code != exitOK || strings.Contains(errBuf.String(), "NaN") {
		t.Fatalf("cluster --help unexpected: code=%d stderr=%s", code, errBuf.String())
	}

	// 3. Run cluster with strict skew gate -> must return exitGateFail (1) AND emit all 4 outputs in one pass!
	cHTML := filepath.Join(dir, "cluster.html")
	cMD := filepath.Join(dir, "cluster.md")
	cJSON := filepath.Join(dir, "cluster.json")
	cTxt := filepath.Join(dir, "cluster.txt")
	out.Reset()
	errBuf.Reset()
	code = run([]string{
		"cluster", clusterDir,
		"--max-compute-skew-pct", "15.0",
		"--max-mem-imbalance-pct", "20.0",
		"--out-html", cHTML,
		"--out-md", cMD,
		"--out-json", cJSON,
		"--out-text", cTxt,
	}, &out, &errBuf)
	if code != exitGateFail {
		t.Fatalf("expected exitGateFail (1) on cluster-straggler, got %d (stderr=%s)", code, errBuf.String())
	}
	for _, p := range []string{cHTML, cMD, cJSON, cTxt} {
		data, err := os.ReadFile(p)
		if err != nil || len(data) == 0 {
			t.Fatalf("expected non-empty cluster report %s: err=%v", p, err)
		}
	}
	txtData, _ := os.ReadFile(cTxt)
	if !strings.Contains(string(txtData), "PERSISTENT_STRAGGLER") || !strings.Contains(string(txtData), "Rank 3") {
		t.Fatalf("expected persistent straggler on Rank 3 in cluster text:\n%s", string(txtData))
	}

	// 4. Relaxed gate passes cleanly with exitOK (0).
	out.Reset()
	errBuf.Reset()
	code = run([]string{
		"cluster", clusterDir,
		"--max-compute-skew-pct", "50.0",
		"--max-mem-imbalance-pct", "60.0",
		"--min-cluster-active-pct", "50.0",
	}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("expected exitOK (0) under relaxed cluster gate, got %d (stderr=%s)", code, errBuf.String())
	}

	// 5. Invalid NaN gate flag -> exitErr (2).
	errBuf.Reset()
	if code := run([]string{"cluster", clusterDir, "--max-compute-skew-pct", "NaN"}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr (2) for NaN cluster gate flag, got %d", code)
	}
}

func TestCLIOutputCollisionValidationAndExportCommand(t *testing.T) {
	dir := t.TempDir()
	traceFile := filepath.Join(dir, "trace.json")
	raw := `{"traceEvents":[
		{"ph":"X","cat":"user_annotation","name":"ProfilerStep#1","pid":1,"tid":1,"ts":100,"dur":900},
		{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":120,"dur":300},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":130,"dur":10,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"gemm_fp16","pid":0,"tid":7,"ts":150,"dur":500,"args":{"device":0,"stream":7,"correlation":1}}
	]}`
	if err := os.WriteFile(traceFile, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}

	// P1-9: Colliding output paths (--out and --out-html resolving to same file) must fail with exitErr (2).
	dupOut := filepath.Join(dir, "out.html")
	dupAlias := filepath.Join(dir, ".", "out.html")
	var out, errBuf bytes.Buffer
	if code := run([]string{"analyze", traceFile, "--out", dupOut, "--out-html", dupAlias}, &out, &errBuf); code != exitErr {
		t.Fatalf("P1-9 analyze collision returned %d, want exitErr (2); stderr=%s", code, errBuf.String())
	}
	errBuf.Reset()
	if code := run([]string{"diff", traceFile, traceFile, "--out-md", dupOut, "--out-json", dupAlias}, &out, &errBuf); code != exitErr {
		t.Fatalf("P1-9 diff collision returned %d, want exitErr (2); stderr=%s", code, errBuf.String())
	}
	errBuf.Reset()
	if code := run([]string{"cluster", traceFile, "--out-html", dupOut, "--out-text", dupAlias}, &out, &errBuf); code != exitErr {
		t.Fatalf("P1-9 cluster collision returned %d, want exitErr (2); stderr=%s", code, errBuf.String())
	}

	// B2: kinetodiff export --format folded and --format speedscope.
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"export", traceFile, "--format", "folded", "--metric", "gpu"}, &out, &errBuf); code != exitOK {
		t.Fatalf("export folded failed: code=%d stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "ProfilerStep#1;aten::mm 500") {
		t.Fatalf("unexpected folded export stdout:\n%s", out.String())
	}

	ssPath := filepath.Join(dir, "profile.speedscope.json")
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"export", traceFile, "--format", "speedscope", "--metric", "cpu", "--out", ssPath}, &out, &errBuf); code != exitOK {
		t.Fatalf("export speedscope failed: code=%d stderr=%s", code, errBuf.String())
	}
	ssBytes, err := os.ReadFile(ssPath)
	if err != nil || !strings.Contains(string(ssBytes), "speedscope.app/file-format-schema.json") {
		t.Fatalf("invalid speedscope output file: err=%v content=%s", err, string(ssBytes))
	}
}

func TestCLITrendCreepEndToEndGateAndCollisions(t *testing.T) {
	dir := t.TempDir()
	trendDir := filepath.Join(dir, "runs")

	// 1. Generate 8-run trend-creep demo traces.
	var out, errBuf bytes.Buffer
	code := run([]string{"gen-demo", "--out-dir", trendDir, "--scenario", "trend-creep", "--runs", "8"}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("gen-demo trend-creep failed (code=%d): %s", code, errBuf.String())
	}

	// 2. Verify trend --help contains no NaN defaults.
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"trend", "--help"}, &out, &errBuf); code != exitOK || strings.Contains(errBuf.String(), "NaN") {
		t.Fatalf("trend --help unexpected: code=%d stderr=%s", code, errBuf.String())
	}

	// 3. Run trend with strict gate -> must return exitGateFail (1) AND emit all 4 outputs in one pass!
	tHTML := filepath.Join(dir, "trend.html")
	tMD := filepath.Join(dir, "trend.md")
	tJSON := filepath.Join(dir, "trend.json")
	tTxt := filepath.Join(dir, "trend.txt")
	out.Reset()
	errBuf.Reset()
	code = run([]string{
		"trend", trendDir,
		"--max-cumulative-regression-pct", "15.0",
		"--max-slope-pct-per-run", "2.0",
		"--max-bubble-drift-pct", "3.0",
		"--max-vram-drift-pct", "10.0",
		"--out-html", tHTML,
		"--out-md", tMD,
		"--out-json", tJSON,
		"--out-text", tTxt,
	}, &out, &errBuf)
	if code != exitGateFail {
		t.Fatalf("expected exitGateFail (1) on trend-creep, got %d (stderr=%s)", code, errBuf.String())
	}
	for _, p := range []string{tHTML, tMD, tJSON, tTxt} {
		data, err := os.ReadFile(p)
		if err != nil || len(data) == 0 {
			t.Fatalf("expected non-empty trend report %s: err=%v", p, err)
		}
	}
	txtData, _ := os.ReadFile(tTxt)
	if !strings.Contains(string(txtData), "run_06_c6f2b5") || !strings.Contains(string(txtData), "TREND CI GATE: [FAIL]") {
		t.Fatalf("expected change-point run_06_c6f2b5 and gate FAIL in trend text:\n%s", string(txtData))
	}

	// 4. Relaxed gate passes cleanly with exitOK (0).
	out.Reset()
	errBuf.Reset()
	code = run([]string{
		"trend", trendDir,
		"--max-cumulative-regression-pct", "200.0",
		"--max-slope-pct-per-run", "50.0",
		"--max-bubble-drift-pct", "80.0",
		"--max-vram-drift-pct", "100.0",
	}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("expected exitOK (0) under relaxed trend gate, got %d (stderr=%s)", code, errBuf.String())
	}

	// 5. Invalid NaN gate flag & colliding output paths -> exitErr (2); --top caps HTML kernels.
	errBuf.Reset()
	topHTML := filepath.Join(dir, "trend_top1.html")
	if code := run([]string{"trend", trendDir, "--top", "1", "--out-html", topHTML}, &out, &errBuf); code != exitOK {
		t.Fatalf("trend --top 1 --out-html failed with code %d: %s", code, errBuf.String())
	}
	topData, _ := os.ReadFile(topHTML)
	if !strings.Contains(string(topData), `"total_kernels":3`) {
		t.Fatalf("expected --top 1 HTML to preserve total_kernels metadata")
	}

	errBuf.Reset()
	if code := run([]string{"trend", trendDir, "--max-cumulative-regression-pct", "NaN"}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr (2) for NaN trend gate flag, got %d", code)
	}
	errBuf.Reset()
	dup := filepath.Join(dir, "dup.html")
	if code := run([]string{"trend", trendDir, "--out", dup, "--out-html", filepath.Join(dir, ".", "dup.html")}, &out, &errBuf); code != exitErr {
		t.Fatalf("expected exitErr (2) for colliding trend output paths, got %d", code)
	}
}

func TestCLIServeFlagValidation(t *testing.T) {
	var out, errBuf bytes.Buffer
	if code := run([]string{"serve", "--help"}, &out, &errBuf); code != exitOK {
		t.Fatalf("serve --help expected exit 0, got %d", code)
	}
	errBuf.Reset()
	if code := run([]string{"serve", "--addr", ""}, &out, &errBuf); code != exitErr {
		t.Fatalf("serve empty --addr expected exit 2, got %d", code)
	}
	errBuf.Reset()
	if code := run([]string{"serve", "--max-upload-mb", "0"}, &out, &errBuf); code != exitErr {
		t.Fatalf("serve --max-upload-mb 0 expected exit 2, got %d", code)
	}
	errBuf.Reset()
	if code := run([]string{"serve", "--max-upload-mb", "99999999999999"}, &out, &errBuf); code != exitErr {
		t.Fatalf("serve overflow --max-upload-mb expected exit 2, got %d", code)
	}
	errBuf.Reset()
	if code := run([]string{"serve", "--workspace", filepath.Join(t.TempDir(), "does-not-exist")}, &out, &errBuf); code != exitErr {
		t.Fatalf("serve nonexistent workspace expected exit 2, got %d", code)
	}
}

func TestCLIGenDemoCustomStepsLayersValidationAndNaming(t *testing.T) {
	var out, errBuf bytes.Buffer

	// Reject --steps / --layers on cluster-straggler and trend-creep.
	for _, tc := range []struct {
		name string
		args []string
	}{
		{"cluster-steps", []string{"gen-demo", "--out-dir", filepath.Join(t.TempDir(), "c1"), "--scenario", "cluster-straggler", "--steps", "10"}},
		{"cluster-layers", []string{"gen-demo", "--out-dir", filepath.Join(t.TempDir(), "c2"), "--scenario", "cluster-straggler", "--layers", "4"}},
		{"trend-steps", []string{"gen-demo", "--out-dir", filepath.Join(t.TempDir(), "t1"), "--scenario", "trend-creep", "--steps", "10"}},
		{"trend-layers", []string{"gen-demo", "--out-dir", filepath.Join(t.TempDir(), "t2"), "--scenario", "trend-creep", "--layers", "4"}},
	} {
		out.Reset()
		errBuf.Reset()
		if code := run(tc.args, &out, &errBuf); code != exitErr {
			t.Fatalf("%s: expected exitErr (2), got %d (stderr=%s)", tc.name, code, errBuf.String())
		}
		if !strings.Contains(errBuf.String(), "not supported") {
			t.Fatalf("%s: expected clear error message, got stderr=%q", tc.name, errBuf.String())
		}
	}

	// Custom --steps/--layers on baseline produces clean custom filename without "small".
	dir := t.TempDir()
	out.Reset()
	errBuf.Reset()
	code := run([]string{"gen-demo", "--out-dir", dir, "--scenario", "baseline", "--steps", "2", "--layers", "3"}, &out, &errBuf)
	if code != exitOK {
		t.Fatalf("gen-demo custom failed (code=%d): %s", code, errBuf.String())
	}
	wantPath := filepath.Join(dir, "baseline_custom_steps2_layers3.json")
	if _, err := os.Stat(wantPath); err != nil {
		t.Fatalf("expected custom output file %s: %v (stdout=%s)", wantPath, err, out.String())
	}
}

func TestCLIHTACompatIdleFlagParsing(t *testing.T) {
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "late_short_gap.json")
	// 15us gap [1100, 1115] with nextLaunchTS=1105 (gap.Start + 5us).
	raw := `{"traceEvents":[
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":990,"dur":5,"args":{"correlation":1}},
		{"ph":"X","cat":"kernel","name":"k1","pid":0,"tid":7,"ts":1000,"dur":100,"args":{"correlation":1,"device":0,"stream":7}},
		{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":1,"tid":1,"ts":1105,"dur":5,"args":{"correlation":2}},
		{"ph":"X","cat":"kernel","name":"k2","pid":0,"tid":7,"ts":1115,"dur":100,"args":{"correlation":2,"device":0,"stream":7}}
	]}`
	if err := os.WriteFile(tracePath, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}

	type idleJSON struct {
		Idle struct {
			HostWaitUs           float64 `json:"host_wait_us"`
			KernelWaitUs         float64 `json:"kernel_wait_us"`
			LateLaunchShortGapUs float64 `json:"late_launch_short_gap_us"`
			HTACompatIdle        bool    `json:"hta_compat_idle"`
		} `json:"idle"`
	}

	// 1. Default mode: KernelWait=15, HostWait=0, LateLaunchShortGapUs=15, HTACompatIdle=false.
	var out, errBuf bytes.Buffer
	if code := run([]string{"analyze", tracePath, "--format", "json"}, &out, &errBuf); code != exitOK {
		t.Fatalf("analyze default failed (code=%d): %s", code, errBuf.String())
	}
	var defDoc idleJSON
	if err := json.Unmarshal(out.Bytes(), &defDoc); err != nil {
		t.Fatalf("unmarshal default JSON: %v", err)
	}
	if defDoc.Idle.KernelWaitUs != 15 || defDoc.Idle.HostWaitUs != 0 || defDoc.Idle.LateLaunchShortGapUs != 15 || defDoc.Idle.HTACompatIdle {
		t.Fatalf("default CLI idle = %+v, want KernelWait=15 HostWait=0 LateShort=15 HTACompat=false", defDoc.Idle)
	}

	// 2. --hta-compat-idle placed AFTER positional trace path AND BEFORE positional trace path.
	for _, argv := range [][]string{
		{"analyze", tracePath, "--hta-compat-idle", "--format", "json"},
		{"analyze", "--hta-compat-idle", "--format", "json", tracePath},
	} {
		out.Reset()
		errBuf.Reset()
		if code := run(argv, &out, &errBuf); code != exitOK {
			t.Fatalf("analyze %v failed (code=%d): %s", argv, code, errBuf.String())
		}
		var htaDoc idleJSON
		if err := json.Unmarshal(out.Bytes(), &htaDoc); err != nil {
			t.Fatalf("unmarshal hta-compat JSON: %v", err)
		}
		if htaDoc.Idle.HostWaitUs != 15 || htaDoc.Idle.KernelWaitUs != 0 || htaDoc.Idle.LateLaunchShortGapUs != 15 || !htaDoc.Idle.HTACompatIdle {
			t.Fatalf("hta-compat CLI (%v) idle = %+v, want HostWait=15 KernelWait=0 LateShort=15 HTACompat=true", argv, htaDoc.Idle)
		}
	}

	// 3. Verify --hta-compat-idle is accepted cleanly on diff, cluster, and trend (after positional args).
	trace2Path := filepath.Join(dir, "late_short_gap_2.json")
	if err := os.WriteFile(trace2Path, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, argv := range [][]string{
		{"diff", tracePath, trace2Path, "--hta-compat-idle", "--format", "json"},
		{"cluster", tracePath, trace2Path, "--hta-compat-idle", "--format", "json"},
		{"trend", tracePath, trace2Path, "--hta-compat-idle", "--format", "json"},
	} {
		out.Reset()
		errBuf.Reset()
		if code := run(argv, &out, &errBuf); code != exitOK {
			t.Fatalf("%v failed (code=%d): %s", argv, code, errBuf.String())
		}
	}
}
