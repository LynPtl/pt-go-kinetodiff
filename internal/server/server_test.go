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
	"os/exec"
	"path/filepath"
	"runtime"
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

	// Secret non-JSON & sensitive/config JSON files inside workspace and secret JSON inside sibling dir.
	_ = os.WriteFile(filepath.Join(wsDir, ".env"), []byte("SECRET_KEY=topsecret\n"), 0o644)
	_ = os.WriteFile(filepath.Join(wsDir, ".secret_token.json"), []byte(`{"token":"abc"}`), 0o644)
	_ = os.WriteFile(filepath.Join(wsDir, "credentials.json"), []byte(`{"key":"xyz"}`), 0o644)
	_ = os.WriteFile(filepath.Join(wsDir, "package.json"), []byte(`{"name":"demo"}`), 0o644)
	_ = os.WriteFile(filepath.Join(wsDir, "policy.json"), []byte(`{"max_wall_regression_pct":5}`), 0o644)
	_ = os.WriteFile(filepath.Join(wsDir, "notes.txt"), []byte("not a trace"), 0o644)
	_ = os.WriteFile(filepath.Join(wsDir, "broken.json"), []byte(`{"not_a_trace":true}`), 0o644)
	_ = os.WriteFile(filepath.Join(siblingDir, "outside.json"), []byte(`{"traceEvents":[{"ph":"X","cat":"kernel","name":"CONFIDENTIAL_OUTSIDE_KERNEL","pid":0,"tid":1,"ts":100,"dur":500,"args":{"device":0,"stream":1}}]}`), 0o644)
	_ = os.WriteFile(filepath.Join(siblingDir, "outside_2.json"), []byte(`{"traceEvents":[{"ph":"X","cat":"kernel","name":"CONFIDENTIAL_OUTSIDE_KERNEL_2","pid":0,"tid":1,"ts":100,"dur":600,"args":{"device":0,"stream":1}}]}`), 0o644)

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

	// CPU-only trace for P2-1 export check.
	cpuOnly := `{"traceEvents":[{"ph":"X","cat":"cpu_op","name":"aten::mm","pid":1,"tid":1,"ts":100,"dur":5000}]}`
	_ = os.WriteFile(filepath.Join(wsDir, "single", "cpu_only.json"), []byte(cpuOnly), 0o644)

	if _, err := synth.GenerateClusterDir(filepath.Join(wsDir, "cluster4"), synth.Config{
		Scenario: synth.ScenarioClusterStraggler, Scale: synth.ScaleSmall, Seed: 7, Gzip: true, Ranks: 4,
	}); err != nil {
		t.Fatal(err)
	}
	// Glob-metacharacter directory name "runs[1]" for P1-8 check.
	if _, err := synth.GenerateClusterDir(filepath.Join(wsDir, "runs[1]"), synth.Config{
		Scenario: synth.ScenarioClusterStraggler, Scale: synth.ScaleSmall, Seed: 7, Gzip: true, Ranks: 2,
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
	req.Header.Set(studioCSRFHeader, "1")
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
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. GET / returns studio HTML with strict CSP + sandboxed iframe + security headers.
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
	if csp := resp.Header.Get("Content-Security-Policy"); !strings.Contains(csp, "default-src 'none'") {
		t.Fatalf("P1-2: missing strict CSP on /: %q", csp)
	}
	if !strings.Contains(string(body), `sandbox="allow-scripts allow-downloads"`) {
		t.Fatalf("P1-2: studio.html iframe must be sandboxed without allow-same-origin")
	}

	// 2. GET /api/workspace hides .env, .secret_token.json, credentials.json, package.json, policy.json, notes.txt, and wsDir!
	wResp, err := http.Get(ts.URL + "/api/workspace")
	if err != nil {
		t.Fatal(err)
	}
	wRaw, _ := io.ReadAll(wResp.Body)
	wResp.Body.Close()
	if wResp.StatusCode != http.StatusOK {
		t.Fatalf("workspace status=%d body=%s", wResp.StatusCode, wRaw)
	}
	if csp := wResp.Header.Get("Content-Security-Policy"); !strings.Contains(csp, "frame-ancestors 'none'") {
		t.Fatalf("P1-2: missing API CSP header: %q", csp)
	}
	for _, forbidden := range []string{".env", ".secret_token.json", "credentials.json", "package.json", "policy.json", "notes.txt", wsDir} {
		if strings.Contains(string(wRaw), forbidden) {
			t.Fatalf("P1-5: workspace leaked forbidden entry %q: %s", forbidden, wRaw)
		}
	}
	var wsPayload struct {
		OK        bool             `json:"ok"`
		Workspace WorkspaceListing `json:"workspace"`
	}
	if err := json.Unmarshal(wRaw, &wsPayload); err != nil || !wsPayload.OK || len(wsPayload.Workspace.Files) < 10 {
		t.Fatalf("unexpected workspace payload: err=%v count=%d", err, len(wsPayload.Workspace.Files))
	}

	// 3. POST /api/analyze (GPU trace + CPU-only trace auto-switching export to "cpu" + multipart upload).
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

	// P2-1: CPU-only trace must produce non-empty folded & speedscope using cpu metric.
	rCPU, outCPU := postJSON(t, ts.URL+"/api/analyze", map[string]any{"path": "single/cpu_only.json"}, "")
	if rCPU.StatusCode != http.StatusOK || outCPU["export_metric"] != "cpu" {
		t.Fatalf("P2-1: expected export_metric=cpu on CPU-only trace, got status=%d metric=%v", rCPU.StatusCode, outCPU["export_metric"])
	}
	if folded, _ := outCPU["folded"].(string); !strings.Contains(folded, "aten::mm") {
		t.Fatalf("P2-1: expected non-empty CPU folded stacks, got %q", folded)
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
	mpReq.Header.Set(studioCSRFHeader, "1")
	mpResp, err := http.DefaultClient.Do(mpReq)
	if err != nil {
		t.Fatal(err)
	}
	mpRaw, _ := io.ReadAll(mpResp.Body)
	mpResp.Body.Close()
	if mpResp.StatusCode != http.StatusOK || !strings.Contains(string(mpRaw), `"ok":true`) {
		t.Fatalf("multipart analyze failed: status=%d body=%s", mpResp.StatusCode, mpRaw)
	}

	// 4. POST /api/diff with live CI gate failure & without gate (P1-7 omits policy_json).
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
	rDNoGate, outDNoGate := postJSON(t, ts.URL+"/api/diff", map[string]any{
		"baseline_path":  baseRel,
		"candidate_path": syncRel,
	}, "")
	if rDNoGate.StatusCode != http.StatusOK {
		t.Fatalf("diff without gate failed: status=%d", rDNoGate.StatusCode)
	}
	if _, exists := outDNoGate["policy_json"]; exists {
		t.Fatalf("P1-7: expected policy_json omitted when no gate rules are active, got %v", outDNoGate["policy_json"])
	}

	// 5. POST /api/cluster (regular dir + P1-8 glob-metacharacter dir "runs[1]").
	for _, dirName := range []string{"cluster4", "runs[1]"} {
		rC, outC := postJSON(t, ts.URL+"/api/cluster", map[string]any{
			"dir":                   dirName,
			"max_compute_skew_pct":  15.0,
			"max_mem_imbalance_pct": 20.0,
		}, "")
		if rC.StatusCode != http.StatusOK || outC["ok"] != true {
			t.Fatalf("cluster %q failed: status=%d out=%v", dirName, rC.StatusCode, outC)
		}
		if htmlStr, _ := outC["html"].(string); !strings.Contains(htmlStr, dirName) || strings.Contains(htmlStr, wsDir) {
			t.Fatalf("cluster %q HTML leaked absolute workspace path or missing name", dirName)
		}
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

func TestWave8BSecurityDNSRebindingJunctionCSRFCapAndDoS(t *testing.T) {
	wsDir, siblingDir, baseRel, syncRel := setupTestWorkspace(t)
	srv, err := New(Config{
		Addr:           "127.0.0.1:0",
		WorkspaceDir:   wsDir,
		MaxUploadBytes: 4096, // small limit for HTTP 413 test
		MaxConcurrent:  2,
		SlotTimeout:    DefaultSlotTimeout, // generous enough for 6 queued -race analyses behind MaxConcurrent=2
		LogOut:         io.Discard,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// P0-1: DNS Rebinding Defense — non-loopback Host rejected with 403 on BOTH GET and POST (even when Origin matches Host!).
	getRebind, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/workspace", nil)
	getRebind.Host = "evil.attacker.com:8787"
	gr, err := http.DefaultClient.Do(getRebind)
	if err != nil {
		t.Fatal(err)
	}
	gr.Body.Close()
	if gr.StatusCode != http.StatusForbidden {
		t.Fatalf("P0-1: DNS-rebinding GET with evil Host expected 403, got %d", gr.StatusCode)
	}

	postRebind, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/demo", strings.NewReader(`{"scenario":"analyze"}`))
	postRebind.Host = "evil.attacker.com:8787"
	postRebind.Header.Set("Origin", "http://evil.attacker.com:8787")
	postRebind.Header.Set("Content-Type", "application/json")
	postRebind.Header.Set(studioCSRFHeader, "1")
	pr, err := http.DefaultClient.Do(postRebind)
	if err != nil {
		t.Fatal(err)
	}
	pr.Body.Close()
	if pr.StatusCode != http.StatusForbidden {
		t.Fatalf("P0-1: DNS-rebinding POST with evil Host+Origin expected 403, got %d", pr.StatusCode)
	}

	// P0-2: Windows NTFS Junction / Unix Symlink escape blocked atomically by *os.Root!
	escapeLink := filepath.Join(wsDir, "escape_dir")
	var linkErr error
	if runtime.GOOS == "windows" {
		linkErr = exec.Command("cmd", "/c", "mklink", "/J", escapeLink, siblingDir).Run()
	} else {
		linkErr = os.Symlink(siblingDir, escapeLink)
	}
	if linkErr == nil {
		rC, outC := postJSON(t, ts.URL+"/api/cluster", map[string]any{"dir": "escape_dir"}, "")
		if rC.StatusCode == http.StatusOK {
			t.Fatalf("P0-2: junction/symlink dir escaped workspace in /api/cluster! out=%v", outC)
		}
		rT, outT := postJSON(t, ts.URL+"/api/trend", map[string]any{"dir": "escape_dir"}, "")
		if rT.StatusCode == http.StatusOK {
			t.Fatalf("P0-2: junction/symlink dir escaped workspace in /api/trend! out=%v", outT)
		}
		rA, outA := postJSON(t, ts.URL+"/api/analyze", map[string]any{"path": "escape_dir/outside.json"}, "")
		if rA.StatusCode == http.StatusOK {
			t.Fatalf("P0-2: junction/symlink file escaped workspace in /api/analyze! out=%v", outA)
		}
	}

	// Standard traversal, prefix sibling, ADS, null byte, and non-JSON files.
	attacks := []string{
		"../../etc/passwd",
		`..\Windows\win.ini`,
		"../ws2/outside.json",
		filepath.Join(siblingDir, "outside.json"),
		".env",
		"notes.txt",
		"notes.txt:ads.json",
		"single/../../ws2/outside.json",
		"single/baseline.pt.trace.json.gz\x00.json",
	}
	for _, atk := range attacks {
		resp, _ := postJSON(t, ts.URL+"/api/analyze", map[string]any{"path": atk}, "")
		if resp.StatusCode != http.StatusForbidden && resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("attack path %q unexpectedly returned HTTP %d", atk, resp.StatusCode)
		}
	}

	// P1-1: CSRF Triad — missing X-Kinetodiff-Studio (403), Sec-Fetch-Site: cross-site (403), text/plain (415), cross-origin Origin (403).
	reqNoHdr, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/demo", strings.NewReader(`{"scenario":"analyze"}`))
	reqNoHdr.Header.Set("Content-Type", "application/json")
	if r, err := http.DefaultClient.Do(reqNoHdr); err != nil || r.StatusCode != http.StatusForbidden {
		t.Fatalf("P1-1: POST without X-Kinetodiff-Studio expected 403, got %v %v", r, err)
	} else {
		r.Body.Close()
	}

	reqCrossSite, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/demo", strings.NewReader(`{"scenario":"analyze"}`))
	reqCrossSite.Header.Set("Content-Type", "application/json")
	reqCrossSite.Header.Set(studioCSRFHeader, "1")
	reqCrossSite.Header.Set("Sec-Fetch-Site", "cross-site")
	if r, err := http.DefaultClient.Do(reqCrossSite); err != nil || r.StatusCode != http.StatusForbidden {
		t.Fatalf("P1-1: POST with Sec-Fetch-Site: cross-site expected 403, got %v %v", r, err)
	} else {
		r.Body.Close()
	}

	reqTextPlain, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/demo", strings.NewReader(`{"scenario":"analyze"}`))
	reqTextPlain.Header.Set("Content-Type", "text/plain")
	reqTextPlain.Header.Set(studioCSRFHeader, "1")
	if r, err := http.DefaultClient.Do(reqTextPlain); err != nil || r.StatusCode != http.StatusUnsupportedMediaType {
		t.Fatalf("P1-1: POST with Content-Type: text/plain expected 415, got %v %v", r, err)
	} else {
		r.Body.Close()
	}

	for _, badOrigin := range []string{"https://evil.example", "http://attacker.local:8787", "null"} {
		resp, _ := postJSON(t, ts.URL+"/api/demo", map[string]any{"scenario": "analyze"}, badOrigin)
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("bad Origin %q expected HTTP 403, got %d", badOrigin, resp.StatusCode)
		}
	}
	// Matching loopback same-origin succeeds.
	if okResp, _ := postJSON(t, ts.URL+"/api/demo", map[string]any{"scenario": "analyze"}, ts.URL); okResp.StatusCode != http.StatusOK {
		t.Fatalf("matching Origin %q expected HTTP 200, got %d", ts.URL, okResp.StatusCode)
	}

	// P1-3: Error messages MUST NOT leak wsDir or TempDir!
	rBad, outBad := postJSON(t, ts.URL+"/api/analyze", map[string]any{"path": "broken.json"}, "")
	if rBad.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 on broken.json, got %d", rBad.StatusCode)
	}
	if errMsg, _ := outBad["error"].(string); strings.Contains(errMsg, wsDir) || strings.Contains(errMsg, os.TempDir()) {
		t.Fatalf("P1-3: error response leaked host filesystem path: %q", errMsg)
	}

	// P1-6: Unknown JSON field typo MUST return 400 (never silently disable gate!).
	rTypo, _ := postJSON(t, ts.URL+"/api/diff", map[string]any{
		"baseline_path":          baseRel,
		"candidate_path":         syncRel,
		"max_buble_increase_pct": 0.01,
	}, "")
	if rTypo.StatusCode != http.StatusBadRequest {
		t.Fatalf("P1-6: unknown JSON field expected HTTP 400, got %d", rTypo.StatusCode)
	}

	// P2-3: Explicit kernel_wait_us: 0 MUST return 400!
	rZeroKW, _ := postJSON(t, ts.URL+"/api/analyze", map[string]any{
		"path":           baseRel,
		"kernel_wait_us": 0,
	}, "")
	if rZeroKW.StatusCode != http.StatusBadRequest {
		t.Fatalf("P2-3: explicit kernel_wait_us=0 expected HTTP 400, got %d", rZeroKW.StatusCode)
	}

	// Oversize POST rejected with HTTP 413.
	bigPayload := bytes.Repeat([]byte("a"), 8192)
	reqBig, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/analyze", bytes.NewReader(bigPayload))
	reqBig.Header.Set("Content-Type", "application/json")
	reqBig.Header.Set(studioCSRFHeader, "1")
	bigResp, err := http.DefaultClient.Do(reqBig)
	if err != nil {
		t.Fatal(err)
	}
	bigResp.Body.Close()
	if bigResp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversize POST expected HTTP 413, got %d", bigResp.StatusCode)
	}

	// P0-4: Slow-POST DoS immunity — opening MaxConcurrent (2) slow TCP sockets sending incomplete bodies
	// must NOT block /api/demo because compute semaphore is acquired AFTER reading the body!
	addr := strings.TrimPrefix(ts.URL, "http://")
	var slowConns []net.Conn
	defer func() {
		for _, c := range slowConns {
			_ = c.Close()
		}
	}()
	for i := 0; i < 3; i++ {
		c, err := net.DialTimeout("tcp", addr, 2*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		slowConns = append(slowConns, c)
		_, _ = fmt.Fprintf(c, "POST /api/analyze HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n%s: 1\r\nContent-Length: 500\r\n\r\n{", addr, studioCSRFHeader)
	}
	start := time.Now()
	rFast, outFast := postJSON(t, ts.URL+"/api/demo", map[string]any{"scenario": "analyze"}, "")
	if rFast.StatusCode != http.StatusOK || outFast["ok"] != true {
		t.Fatalf("P0-4: slow-POST sockets blocked /api/demo! status=%d elapsed=%v out=%v", rFast.StatusCode, time.Since(start), outFast)
	}
	for _, c := range slowConns {
		_ = c.Close()
	}
	slowConns = nil

	// Concurrent requests through semaphore must all succeed cleanly.
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			r, out := postJSON(t, ts.URL+"/api/analyze", map[string]any{"path": baseRel}, "")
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

	// Deterministic 429 saturation check: when all semaphore slots are held past SlotTimeout,
	// server rejects with HTTP 429 Too Many Requests and Retry-After header.
	srvCap, err := New(Config{
		Addr:           "127.0.0.1:0",
		WorkspaceDir:   wsDir,
		MaxUploadBytes: 4096,
		MaxConcurrent:  1,
		SlotTimeout:    50 * time.Millisecond,
		LogOut:         io.Discard,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srvCap.Close()
	tsCap := httptest.NewServer(srvCap.Handler())
	defer tsCap.Close()

	srvCap.sem <- struct{}{}
	defer func() { <-srvCap.sem }()
	rBusy, outBusy := postJSON(t, tsCap.URL+"/api/analyze", map[string]any{"path": baseRel}, "")
	if rBusy.StatusCode != http.StatusTooManyRequests || rBusy.Header.Get("Retry-After") != "1" {
		t.Fatalf("saturated semaphore expected 429 with Retry-After=1, got status=%d retry=%q out=%v",
			rBusy.StatusCode, rBusy.Header.Get("Retry-After"), outBusy)
	}
}

func TestP03MultipartTempFileZeroLeak(t *testing.T) {
	wsDir, _, baseRel, _ := setupTestWorkspace(t)
	srv, err := New(Config{
		Addr:           "127.0.0.1:0",
		WorkspaceDir:   wsDir,
		MaxUploadBytes: 64 << 20,
		LogOut:         io.Discard,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// Isolate temp directory and verify zero multipart-* files leak after a >32 MiB upload (or after error!).
	isoTmp := t.TempDir()
	t.Setenv("TMP", isoTmp)
	t.Setenv("TEMP", isoTmp)
	t.Setenv("TMPDIR", isoTmp)

	traceBytes, err := os.ReadFile(filepath.Join(wsDir, filepath.FromSlash(baseRel)))
	if err != nil {
		t.Fatal(err)
	}
	var mpBuf bytes.Buffer
	mw := multipart.NewWriter(&mpBuf)
	part, _ := mw.CreateFormFile("file", "base.pt.trace.json.gz")
	_, _ = part.Write(traceBytes)
	// Add a 33 MiB dummy form field to force ParseMultipartForm(32 MiB) to spill to disk in isoTmp!
	padPart, _ := mw.CreateFormFile("unused_pad", "pad.bin")
	_, _ = padPart.Write(bytes.Repeat([]byte("0"), 33<<20))
	_ = mw.Close()

	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/analyze", &mpBuf)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	req.Header.Set(studioCSRFHeader, "1")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on multipart upload, got %d", resp.StatusCode)
	}

	entries, _ := os.ReadDir(isoTmp)
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "multipart-") {
			t.Fatalf("P0-3: multipart temp file leaked in %s: %s", isoTmp, e.Name())
		}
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

func TestWave9AGoNoGoPathSanitizationAndSensitiveDirectOpen(t *testing.T) {
	wsDir, _, _, _ := setupTestWorkspace(t)
	badDir := filepath.Join(wsDir, "bad_parse_dir")
	if err := os.MkdirAll(badDir, 0o755); err != nil {
		t.Fatal(err)
	}
	malformed := []byte(`{not_valid_json`)
	_ = os.WriteFile(filepath.Join(badDir, "corrupt_1.json"), malformed, 0o644)
	_ = os.WriteFile(filepath.Join(badDir, "corrupt_2.json"), malformed, 0o644)

	srv, err := New(Config{
		Addr:           "127.0.0.1:0",
		WorkspaceDir:   wsDir,
		MaxUploadBytes: 8 << 20,
		LogOut:         io.Discard,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	assertNoHostLeak := func(label string, body string) {
		t.Helper()
		tmpDir := os.TempDir()
		needles := []string{
			wsDir,
			strings.ReplaceAll(wsDir, `\`, `\\`),
			filepath.ToSlash(wsDir),
			tmpDir,
			strings.ReplaceAll(tmpDir, `\`, `\\`),
			filepath.ToSlash(tmpDir),
		}
		lowBody := strings.ToLower(body)
		for _, n := range needles {
			if n == "" || n == "/" || n == `\` {
				continue
			}
			if strings.Contains(lowBody, strings.ToLower(n)) {
				t.Fatalf("P1-1 (%s): leaked host/temp path %q in error body: %s", label, n, body)
			}
		}
	}

	// 1. P1-1: Workspace dir malformed JSON parse errors on /api/cluster and /api/trend must not leak wsDir (including \\-escaped).
	for _, ep := range []string{"/api/cluster", "/api/trend"} {
		resp, out := postJSON(t, ts.URL+ep, map[string]any{"dir": "bad_parse_dir"}, "")
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("%s expected 400 on malformed dir, got %d", ep, resp.StatusCode)
		}
		errMsg, _ := out["error"].(string)
		assertNoHostLeak(ep+" dir", errMsg)
	}

	// 2. P1-1: Multipart upload malformed JSON parse errors on /api/cluster and /api/trend must not leak os.TempDir() (including \\-escaped).
	for _, ep := range []string{"/api/cluster", "/api/trend"} {
		var mpBuf bytes.Buffer
		mw := multipart.NewWriter(&mpBuf)
		p1, _ := mw.CreateFormFile("files", "a.json")
		_, _ = p1.Write(malformed)
		p2, _ := mw.CreateFormFile("files", "b.json")
		_, _ = p2.Write(malformed)
		_ = mw.Close()

		req, _ := http.NewRequest(http.MethodPost, ts.URL+ep, &mpBuf)
		req.Header.Set("Content-Type", mw.FormDataContentType())
		req.Header.Set(studioCSRFHeader, "1")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("%s multipart expected 400 on malformed upload, got %d", ep, resp.StatusCode)
		}
		assertNoHostLeak(ep+" multipart", string(raw))
	}

	// 3. P2-1: Direct openWorkspaceFile rejects dotfiles and sensitive/config JSONs with 403 Forbidden.
	for _, sensitive := range []string{".secret_token.json", "credentials.json", "package.json", "policy.json"} {
		resp, _ := postJSON(t, ts.URL+"/api/analyze", map[string]any{"path": sensitive}, "")
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("P2-1: direct analyze of %q expected 403 Forbidden, got %d", sensitive, resp.StatusCode)
		}
	}
}
