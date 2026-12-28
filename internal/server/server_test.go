package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/LynPtl/pt-go-kinetodiff/internal/synth"
)

func setupTestWorkspace(t *testing.T) (wsDir, siblingDir, baseRel, syncRel string) {
	t.Helper()
	parent := t.TempDir()
	wsDir = filepath.Join(parent, "ws")
	siblingDir = filepath.Join(parent, "ws2") // prefix-sibling trap!
	if err := os.MkdirAll(wsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(siblingDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Secret non-JSON file inside workspace and secret JSON inside sibling dir.
	if err := os.WriteFile(filepath.Join(wsDir, ".env"), []byte("SECRET_KEY=topsecret\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wsDir, "notes.txt"), []byte("not a trace"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(siblingDir, "outside.json"), []byte(`{"traceEvents":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}

	// Generate realistic synthetic traces across all modes inside workspace.
	bp, err := synth.GenerateDir(filepath.Join(wsDir, "single"), synth.Config{
		Scenario: synth.ScenarioBaseline, Scale: synth.ScaleSmall, Seed: 7, Gzip: true,
	})
	if err != nil || len(bp) == 0 {
		t.Fatal(err)
	}
	sp, err := synth.GenerateDir(filepath.Join(wsDir, "single"), synth.Config{
		Scenario: synth.ScenarioSyncLeak, Scale: synth.ScaleSmall, Seed: 7, Gzip: true,
	})
	if err != nil || len(sp) == 0 {
		t.Fatal(err)
	}
	relB, _ := filepath.Rel(wsDir, bp[0])
	relS, _ := filepath.Rel(wsDir, sp[0])
	baseRel = filepath.ToSlash(relB)
	syncRel = filepath.ToSlash(relS)

	if _, err := synth.GenerateClusterDir(filepath.Join(wsDir, "cluster4"), synth.Config{
		Scenario: synth.ScenarioClusterStraggler, Scale: synth.ScaleSmall, Seed: 7, Gzip: true, Ranks: 4,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := synth.GenerateTrendDir(filepath.Join(wsDir, "trend4"), synth.Config{
		Scenario: synth.ScenarioTrendCreep, Scale: synth.ScaleSmall, Seed: 7, Gzip: true, Runs: 4,
	}); err != nil {
		t.Fatal(err)
	}
	return wsDir, siblingDir, baseRel, syncRel
}

func postJSON(t *testing.T, url string, body any, origin string) (*http.Response, map[string]any) {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	if origin != "" {
		req.Header.Set("Origin", origin)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	_ = json.Unmarshal(raw, &out)
	return resp, out
}

func TestStudioAllModesWorkspaceAndDemo(t *testing.T) {
	wsDir, _, baseRel, syncRel := setupTestWorkspace(t)
	srv, err := New(Config{
		Addr:           "127.0.0.1:0",
		WorkspaceDir:   wsDir,
		MaxUploadBytes: 32 << 20,
		LogOut:         io.Discard,
	})
	if err != nil {
		t.Fatalf("New server: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. GET / returns studio HTML with security headers.
	resp, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "KinetoDiff Local Performance Studio") {
		t.Fatalf("unexpected studio index response: status=%d", resp.StatusCode)
	}
	if resp.Header.Get("X-Content-Type-Options") != "nosniff" || resp.Header.Get("Referrer-Policy") != "no-referrer" {
		t.Fatalf("missing security headers: %v", resp.Header)
	}

	// 2. GET /api/workspace lists only relative .json/.json.gz files, never .env/.txt or absolute host paths.
	wResp, err := http.Get(ts.URL + "/api/workspace")
	if err != nil {
		t.Fatal(err)
	}
	wRaw, _ := io.ReadAll(wResp.Body)
	wResp.Body.Close()
	if wResp.StatusCode != http.StatusOK {
		t.Fatalf("workspace status=%d body=%s", wResp.StatusCode, wRaw)
	}
	if strings.Contains(string(wRaw), ".env") || strings.Contains(string(wRaw), "notes.txt") || strings.Contains(string(wRaw), wsDir) {
		t.Fatalf("workspace leaked forbidden file or absolute host path: %s", wRaw)
	}
	var wsPayload struct {
		OK        bool             `json:"ok"`
		Workspace WorkspaceListing `json:"workspace"`
	}
	if err := json.Unmarshal(wRaw, &wsPayload); err != nil || !wsPayload.OK || len(wsPayload.Workspace.Files) < 10 {
		t.Fatalf("unexpected workspace payload: err=%v count=%d", err, len(wsPayload.Workspace.Files))
	}

	// 3. POST /api/analyze (workspace path + multipart upload).
	rA, outA := postJSON(t, ts.URL+"/api/analyze", map[string]any{
		"path":          baseRel,
		"clip_to_steps": true,
	}, "")
	if rA.StatusCode != http.StatusOK || outA["ok"] != true {
		t.Fatalf("analyze failed: status=%d out=%v", rA.StatusCode, outA)
	}
	for _, key := range []string{"html", "markdown", "json_report", "folded", "speedscope"} {
		if s, _ := outA[key].(string); len(s) == 0 {
			t.Fatalf("analyze missing %q in payload", key)
		}
	}

	// Multipart upload check on /api/analyze.
	traceBytes, err := os.ReadFile(filepath.Join(wsDir, filepath.FromSlash(baseRel)))
	if err != nil {
		t.Fatal(err)
	}
	var mpBuf bytes.Buffer
	mw := multipart.NewWriter(&mpBuf)
	part, err := mw.CreateFormFile("file", "uploaded_base.pt.trace.json.gz")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = part.Write(traceBytes)
	_ = mw.WriteField("clip_to_steps", "true")
	_ = mw.Close()
	mpReq, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/analyze", &mpBuf)
	mpReq.Header.Set("Content-Type", mw.FormDataContentType())
	mpResp, err := http.DefaultClient.Do(mpReq)
	if err != nil {
		t.Fatal(err)
	}
	mpRaw, _ := io.ReadAll(mpResp.Body)
	mpResp.Body.Close()
	if mpResp.StatusCode != http.StatusOK || !strings.Contains(string(mpRaw), `"ok":true`) {
		t.Fatalf("multipart analyze failed: status=%d body=%s", mpResp.StatusCode, mpRaw)
	}

	// 4. POST /api/diff with live CI gate failure.
	rD, outD := postJSON(t, ts.URL+"/api/diff", map[string]any{
		"baseline_path":           baseRel,
		"candidate_path":          syncRel,
		"max_bubble_increase_pct": 1.0,
		"max_sync_increase_ms":    0.5,
	}, "")
	if rD.StatusCode != http.StatusOK || outD["ok"] != true {
		t.Fatalf("diff failed: status=%d out=%v", rD.StatusCode, outD)
	}
	gateMap, _ := outD["gate"].(map[string]any)
	if gateMap == nil || gateMap["evaluated"] != true || gateMap["passed"] != false {
		t.Fatalf("expected sync-leak CI gate failure, got %v", gateMap)
	}
	if polJSON, _ := outD["policy_json"].(string); !strings.Contains(polJSON, "max_sync_increase_ms") {
		t.Fatalf("expected exported policy_json, got %q", polJSON)
	}

	// 5. POST /api/cluster (dir) with gate & no absolute path leaks.
	rC, outC := postJSON(t, ts.URL+"/api/cluster", map[string]any{
		"dir":                   "cluster4",
		"max_compute_skew_pct":  15.0,
		"max_mem_imbalance_pct": 20.0,
	}, "")
	if rC.StatusCode != http.StatusOK || outC["ok"] != true {
		t.Fatalf("cluster failed: status=%d out=%v", rC.StatusCode, outC)
	}
	if htmlStr, _ := outC["html"].(string); !strings.Contains(htmlStr, "cluster4") || strings.Contains(htmlStr, wsDir) {
		t.Fatalf("cluster HTML leaked absolute workspace path or missing name")
	}

	// 6. POST /api/trend (dir) with gate & no absolute path leaks.
	rT, outT := postJSON(t, ts.URL+"/api/trend", map[string]any{
		"dir":                           "trend4",
		"max_cumulative_regression_pct": 1.0,
	}, "")
	if rT.StatusCode != http.StatusOK || outT["ok"] != true {
		t.Fatalf("trend failed: status=%d out=%v", rT.StatusCode, outT)
	}
	if htmlStr, _ := outT["html"].(string); !strings.Contains(htmlStr, "trend4") || strings.Contains(htmlStr, wsDir) {
		t.Fatalf("trend HTML leaked absolute workspace path or missing name")
	}

	// 7. POST /api/demo across all 4 scenarios.
	for _, sc := range []string{"analyze", "sync-leak", "cluster-straggler", "trend-creep"} {
		rDemo, outDemo := postJSON(t, ts.URL+"/api/demo", map[string]any{"scenario": sc}, "")
		if rDemo.StatusCode != http.StatusOK || outDemo["ok"] != true {
			t.Fatalf("demo %q failed: status=%d out=%v", sc, rDemo.StatusCode, outDemo)
		}
		if htmlStr, _ := outDemo["html"].(string); len(htmlStr) < 1000 {
			t.Fatalf("demo %q returned unexpectedly short HTML (%d bytes)", sc, len(htmlStr))
		}
	}
}

func TestStudioSecurityTraversalOriginOversizeAndConcurrency(t *testing.T) {
	wsDir, siblingDir, baseRel, _ := setupTestWorkspace(t)
	srv, err := New(Config{
		Addr:           "127.0.0.1:0",
		WorkspaceDir:   wsDir,
		MaxUploadBytes: 4096, // small limit to test HTTP 413
		MaxConcurrent:  2,
		LogOut:         io.Discard,
	})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. Adversarial path traversal, absolute paths, sibling prefix escape, and non-JSON files.
	attacks := []string{
		"../../etc/passwd",
		`..\Windows\win.ini`,
		"../ws2/outside.json",
		filepath.Join(siblingDir, "outside.json"),
		".env",
		"notes.txt",
		"single/../../ws2/outside.json",
		"single/baseline.pt.trace.json.gz\x00.json",
	}
	for _, atk := range attacks {
		resp, _ := postJSON(t, ts.URL+"/api/analyze", map[string]any{"path": atk}, "")
		if resp.StatusCode != http.StatusForbidden && resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("attack path %q unexpectedly returned HTTP %d", atk, resp.StatusCode)
		}
	}
	// Verify isWithinRoot rejects prefix-sibling directory directly.
	if isWithinRoot(wsDir, filepath.Join(siblingDir, "outside.json")) {
		t.Fatalf("isWithinRoot falsely accepted prefix-sibling dir %q inside %q", siblingDir, wsDir)
	}

	// 2. Cross-origin POST protection (HTTP 403).
	for _, badOrigin := range []string{"https://evil.example", "http://attacker.local:8787", "null"} {
		resp, _ := postJSON(t, ts.URL+"/api/demo", map[string]any{"scenario": "analyze"}, badOrigin)
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("bad Origin %q expected HTTP 403, got %d", badOrigin, resp.StatusCode)
		}
	}
	// Matching same-origin should succeed.
	okResp, _ := postJSON(t, ts.URL+"/api/demo", map[string]any{"scenario": "analyze"}, ts.URL)
	if okResp.StatusCode != http.StatusOK {
		t.Fatalf("matching Origin %q expected HTTP 200, got %d", ts.URL, okResp.StatusCode)
	}

	// 3. Oversize request body rejected with HTTP 413.
	bigPayload := bytes.Repeat([]byte("a"), 8192)
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/analyze", bytes.NewReader(bigPayload))
	req.Header.Set("Content-Type", "application/json")
	bigResp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	bigResp.Body.Close()
	if bigResp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversize POST expected HTTP 413, got %d", bigResp.StatusCode)
	}

	// 4. Concurrent requests through semaphore must all succeed cleanly without races.
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			r, out := postJSON(t, ts.URL+"/api/analyze", map[string]any{
				"path": baseRel,
			}, "")
			if r.StatusCode != http.StatusOK || out["ok"] != true {
				errs <- fmt.Errorf("goroutine %d failed: status=%d out=%v", idx, r.StatusCode, out)
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

func TestServerGracefulShutdownOnCancel(t *testing.T) {
	wsDir, _, _, _ := setupTestWorkspace(t)
	var logBuf bytes.Buffer
	srv, err := New(Config{
		Addr:           "127.0.0.1:0",
		WorkspaceDir:   wsDir,
		MaxUploadBytes: 8 << 20,
		LogOut:         &logBuf,
	})
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		done <- srv.ServeListener(ctx, ln)
	}()

	// Verify /api/health responds while running.
	resp, err := http.Get("http://" + ln.Addr().String() + "/api/health")
	if err != nil {
		cancel()
		t.Fatalf("health check failed: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		cancel()
		t.Fatalf("health status=%d", resp.StatusCode)
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("ServeListener returned error on graceful shutdown: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatalf("ServeListener did not shut down cleanly")
	}
	if !strings.Contains(logBuf.String(), "listening on http://127.0.0.1:") {
		t.Fatalf("expected listening URL log, got %q", logBuf.String())
	}
}
