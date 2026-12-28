package main

import (
	"bytes"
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
