package server

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/cluster"
	"github.com/LynPtl/pt-go-kinetodiff/internal/diff"
	"github.com/LynPtl/pt-go-kinetodiff/internal/gate"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
	"github.com/LynPtl/pt-go-kinetodiff/internal/report"
	"github.com/LynPtl/pt-go-kinetodiff/internal/synth"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trend"
	"github.com/LynPtl/pt-go-kinetodiff/internal/version"
)

//go:embed assets/studio.html
var studioHTML string

const (
	DefaultAddr           = "127.0.0.1:8787"
	DefaultMaxUploadBytes = int64(256 << 20) // 256 MiB
	DefaultMaxConcurrent  = 4
	DefaultSlotTimeout    = 5 * time.Second
	workspaceCacheTTL     = 2 * time.Second
)

// Config configures the local KinetoDiff Studio HTTP server.
type Config struct {
	Addr           string
	WorkspaceDir   string
	MaxUploadBytes int64
	MaxTraceBytes  int64
	MaxConcurrent  int
	SlotTimeout    time.Duration
	LogOut         io.Writer // where listening URL is printed (defaults to os.Stdout)
}

// Server implements the zero-dependency interactive KinetoDiff Studio HTTP service.
type Server struct {
	cfg           Config
	workspaceRoot string
	root          *os.Root
	bindHost      string
	loopbackOnly  bool
	isWildcard    bool
	sem           chan struct{}
	mux           *http.ServeMux

	wsMu      sync.Mutex
	wsCached  WorkspaceListing
	wsExpires time.Time
}

// New validates Config, opens an OS-confined *os.Root handle on WorkspaceDir,
// and constructs a ready-to-serve Studio Server.
func New(cfg Config) (*Server, error) {
	if strings.TrimSpace(cfg.Addr) == "" {
		return nil, fmt.Errorf("serve --addr must not be empty")
	}
	if cfg.MaxUploadBytes <= 0 {
		return nil, fmt.Errorf("serve --max-upload-mb must be > 0")
	}
	if cfg.MaxTraceBytes <= 0 {
		cfg.MaxTraceBytes = parser.DefaultMaxDecompressedBytes
	}
	if cfg.MaxConcurrent <= 0 {
		cfg.MaxConcurrent = DefaultMaxConcurrent
	}
	if cfg.SlotTimeout <= 0 {
		cfg.SlotTimeout = DefaultSlotTimeout
	}
	if cfg.LogOut == nil {
		cfg.LogOut = os.Stdout
	}
	absRoot, err := canonicalizeRoot(cfg.WorkspaceDir)
	if err != nil {
		return nil, err
	}
	osRoot, err := os.OpenRoot(absRoot)
	if err != nil {
		return nil, fmt.Errorf("open workspace root: %w", err)
	}
	bindHost, loopbackOnly, isWildcard := parseBindPolicy(cfg.Addr)

	s := &Server{
		cfg:           cfg,
		workspaceRoot: absRoot,
		root:          osRoot,
		bindHost:      bindHost,
		loopbackOnly:  loopbackOnly,
		isWildcard:    isWildcard,
		sem:           make(chan struct{}, cfg.MaxConcurrent),
		mux:           http.NewServeMux(),
	}
	s.registerRoutes()
	return s, nil
}

// Close releases the underlying *os.Root workspace descriptor.
func (s *Server) Close() error {
	if s.root != nil {
		return s.root.Close()
	}
	return nil
}

// Handler returns the HTTP handler wrapped with CSP/security headers, DNS-rebinding Host validation,
// and CSRF/Origin/Content-Type guards.
func (s *Server) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		isAPI := strings.HasPrefix(r.URL.Path, "/api/")
		setSecurityHeaders(w, isAPI)
		if !validateHost(r, s.bindHost, s.loopbackOnly, s.isWildcard) {
			writeJSONError(w, http.StatusForbidden, "forbidden Host header (DNS rebinding protection)")
			return
		}
		if status, msg := validatePOSTSecurity(r, s.bindHost, s.loopbackOnly, s.isWildcard); status != 0 {
			writeJSONError(w, status, msg)
			return
		}
		s.mux.ServeHTTP(w, r)
	})
}

// ListenAndServe binds the configured TCP address, prints the listening URL cleanly
// (NEVER auto-opening the system browser), and serves until ctx is canceled.
func (s *Server) ListenAndServe(ctx context.Context) error {
	ln, err := net.Listen("tcp", s.cfg.Addr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", s.cfg.Addr, err)
	}
	return s.ServeListener(ctx, ln)
}

// ServeListener serves HTTP on an existing net.Listener with hardened timeouts and graceful shutdown.
func (s *Server) ServeListener(ctx context.Context, ln net.Listener) error {
	defer s.Close()

	srv := &http.Server{
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		WriteTimeout:      120 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}

	fmt.Fprintf(s.cfg.LogOut, "KinetoDiff Studio (%s) listening on http://%s\n", version.Version, ln.Addr().String())
	if !s.loopbackOnly {
		fmt.Fprintf(s.cfg.LogOut, "[WARNING] Bound to non-loopback address (%s) without authentication — expose only on trusted networks!\n", ln.Addr().String())
	}
	fmt.Fprintf(s.cfg.LogOut, "Workspace: %s (read-only .json/.json.gz)\n", filepath.Base(s.workspaceRoot))
	fmt.Fprintf(s.cfg.LogOut, "Press Ctrl+C to stop.\n")

	errCh := make(chan error, 1)
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
			return
		}
		errCh <- nil
	}()

	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
		return <-errCh
	}
}

func (s *Server) registerRoutes() {
	s.mux.HandleFunc("/", s.handleIndex)
	s.mux.HandleFunc("/api/health", s.handleHealth)
	s.mux.HandleFunc("/api/workspace", s.handleWorkspace)
	s.mux.HandleFunc("/api/analyze", s.handleAnalyze)
	s.mux.HandleFunc("/api/diff", s.handleDiff)
	s.mux.HandleFunc("/api/cluster", s.handleCluster)
	s.mux.HandleFunc("/api/trend", s.handleTrend)
	s.mux.HandleFunc("/api/demo", s.handleDemo)
}

// acquireSlot acquires a compute semaphore slot AFTER request body decoding with a bounded timeout,
// preventing slow-POST TCP sockets from starving the server.
func (s *Server) acquireSlot(ctx context.Context) (ok bool, saturated bool) {
	select {
	case s.sem <- struct{}{}:
		return true, false
	default:
	}
	timer := time.NewTimer(s.cfg.SlotTimeout)
	defer timer.Stop()
	select {
	case s.sem <- struct{}{}:
		return true, false
	case <-timer.C:
		return false, true
	case <-ctx.Done():
		return false, false
	}
}

func (s *Server) releaseSlot() {
	<-s.sem
}

func (s *Server) innerWorkers() int {
	w := runtime.NumCPU() / s.cfg.MaxConcurrent
	if w < 1 {
		w = 1
	}
	if w > 4 {
		w = 4
	}
	return w
}

func (s *Server) parseOpts() parser.ParseOptions {
	opts := parser.DefaultParseOptions()
	opts.MaxDecompressedBytes = s.cfg.MaxTraceBytes
	return opts
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{
		"ok":    false,
		"error": msg,
	})
}

func (s *Server) writeSanitizedError(w http.ResponseWriter, status int, err error, tmpDir string) {
	msg := sanitizeErrorMessage(err.Error(), s.workspaceRoot, tmpDir)
	writeJSONError(w, status, msg)
}

func writeSlotBusy(w http.ResponseWriter, saturated bool) {
	if saturated {
		w.Header().Set("Retry-After", "1")
		writeJSONError(w, http.StatusTooManyRequests, "server busy: too many concurrent analyses, please retry")
		return
	}
	writeJSONError(w, http.StatusServiceUnavailable, "request canceled")
}

func mapPathErr(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, errPathEscape), errors.Is(err, errUnsupported):
		writeJSONError(w, http.StatusForbidden, err.Error())
	case errors.Is(err, errNotFound):
		writeJSONError(w, http.StatusNotFound, err.Error())
	case errors.Is(err, errTooMany):
		writeJSONError(w, http.StatusBadRequest, err.Error())
	default:
		writeJSONError(w, http.StatusBadRequest, err.Error())
	}
}

func isMaxBytesErr(err error) bool {
	var mbe *http.MaxBytesError
	return errors.As(err, &mbe)
}

// ctxReader aborts trace streaming promptly when an HTTP client disconnects.
type ctxReader struct {
	ctx context.Context
	r   io.Reader
}

func (cr *ctxReader) Read(p []byte) (int, error) {
	if err := cr.ctx.Err(); err != nil {
		return 0, err
	}
	return cr.r.Read(p)
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = io.WriteString(w, studioHTML)
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"version": version.Version,
	})
}

func (s *Server) handleWorkspace(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	forceRefresh := r.URL.Query().Get("refresh") == "1"
	now := time.Now()
	s.wsMu.Lock()
	if !forceRefresh && now.Before(s.wsExpires) {
		cached := s.wsCached
		s.wsMu.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":        true,
			"workspace": cached,
		})
		return
	}
	s.wsMu.Unlock()

	listing, err := discoverWorkspace(r.Context(), s.root, s.workspaceRoot, defaultMaxWorkspaceEntries, defaultMaxVisitedEntries)
	if err != nil {
		s.writeSanitizedError(w, http.StatusInternalServerError, fmt.Errorf("scan workspace: %w", err), "")
		return
	}

	s.wsMu.Lock()
	s.wsCached = listing
	s.wsExpires = time.Now().Add(workspaceCacheTTL)
	s.wsMu.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"ok":        true,
		"workspace": listing,
	})
}

// --- Multipart & JSON Request Helpers ---

func isMultipart(r *http.Request) bool {
	ct := strings.ToLower(r.Header.Get("Content-Type"))
	return strings.HasPrefix(ct, "multipart/form-data")
}

// decodeJSONBody strictly decodes a JSON request body (<= maxBytes), rejecting unknown fields
// and trailing tokens so typo gate keys never silently disable CI thresholds.
func decodeJSONBody(w http.ResponseWriter, r *http.Request, maxBytes int64, dst any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return fmt.Errorf("unexpected trailing data after JSON object")
	}
	return nil
}

func parseMultipartSafe(w http.ResponseWriter, r *http.Request, maxBytes int64) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
	memLimit := int64(32 << 20)
	if maxBytes < memLimit {
		memLimit = maxBytes
	}
	return r.ParseMultipartForm(memLimit)
}

func cleanupMultipart(r *http.Request) {
	if r != nil && r.MultipartForm != nil {
		_ = r.MultipartForm.RemoveAll()
	}
}

func sanitizeUploadFilename(name, fallback string) string {
	base := filepath.Base(strings.ReplaceAll(strings.TrimSpace(name), `\`, "/"))
	base = strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '.' || r == '_' || r == '-' {
			return r
		}
		return '_'
	}, base)
	if base == "" || base == "." || base == ".." {
		base = fallback
	}
	if !isTraceFileExt(base) {
		base += ".json"
	}
	return base
}

// saveUploadToTempDir writes an uploaded file with a deterministic 0-padded index prefix
// so duplicate basenames never collide or reorder (avoiding time.Now().UnixNano()).
func saveUploadToTempDir(dir string, idx int, fh *multipart.FileHeader, fallback string) (string, string, error) {
	src, err := fh.Open()
	if err != nil {
		return "", "", fmt.Errorf("open upload %q: %w", fh.Filename, err)
	}
	defer src.Close()

	cleanName := sanitizeUploadFilename(fh.Filename, fallback)
	dstPath := filepath.Join(dir, fmt.Sprintf("%04d_%s", idx, cleanName))
	dst, err := os.Create(dstPath)
	if err != nil {
		return "", "", fmt.Errorf("create temp upload: %w", err)
	}
	if _, err := io.Copy(dst, src); err != nil {
		dst.Close()
		return "", "", fmt.Errorf("save temp upload: %w", err)
	}
	if err := dst.Close(); err != nil {
		return "", "", fmt.Errorf("close temp upload: %w", err)
	}
	return dstPath, cleanName, nil
}

func formBool(r *http.Request, key string, def bool) bool {
	raw := strings.TrimSpace(strings.ToLower(r.FormValue(key)))
	if raw == "" {
		return def
	}
	return raw == "1" || raw == "true" || raw == "yes" || raw == "on"
}

func formInt(r *http.Request, key string, def int) (int, error) {
	raw := strings.TrimSpace(r.FormValue(key))
	if raw == "" {
		return def, nil
	}
	return strconv.Atoi(raw)
}

func formOptFloat(r *http.Request, key string) (*float64, error) {
	raw := strings.TrimSpace(r.FormValue(key))
	if raw == "" {
		return nil, nil
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return nil, fmt.Errorf("invalid finite number for %s", key)
	}
	return &v, nil
}

func (s *Server) cleanDisplayPath(p string) string {
	if p == "" {
		return ""
	}
	if isWithinRoot(s.workspaceRoot, p) {
		if rel, err := filepath.Rel(s.workspaceRoot, p); err == nil {
			return filepath.ToSlash(rel)
		}
	}
	return filepath.Base(p)
}

func (s *Server) sanitizeClusterReport(cr *cluster.ClusterReport) {
	if cr == nil {
		return
	}
	for i := range cr.Ranks {
		cr.Ranks[i].FilePath = s.cleanDisplayPath(cr.Ranks[i].FilePath)
		cr.Ranks[i].TraceName = s.cleanDisplayPath(cr.Ranks[i].TraceName)
	}
}

func (s *Server) sanitizeTrendReport(tr *trend.TrendReport) {
	if tr == nil {
		return
	}
	for i := range tr.Runs {
		tr.Runs[i].FilePath = s.cleanDisplayPath(tr.Runs[i].FilePath)
		tr.Runs[i].TraceName = s.cleanDisplayPath(tr.Runs[i].TraceName)
	}
}

func buildAnalyzeOpts(kernelWaitUs *float64, clipToSteps bool, skipWarmup int, htaCompatIdle bool) (analyze.Options, error) {
	opts := analyze.DefaultOptions()
	if kernelWaitUs != nil {
		v := *kernelWaitUs
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return opts, fmt.Errorf("kernel_wait_us must be a finite number > 0")
		}
		opts.KernelWaitThresholdUs = v
	}
	if skipWarmup < 0 {
		return opts, fmt.Errorf("skip_warmup_steps must be >= 0")
	}
	opts.ClipToSteps = clipToSteps
	opts.SkipWarmupSteps = skipWarmup
	opts.HTACompatIdle = htaCompatIdle
	return opts, nil
}

// --- /api/analyze ---

type analyzeRequest struct {
	Path            string   `json:"path"`
	ClipToSteps     bool     `json:"clip_to_steps"`
	SkipWarmupSteps int      `json:"skip_warmup_steps"`
	KernelWaitUs    *float64 `json:"kernel_wait_us"`
	HTACompatIdle   bool     `json:"hta_compat_idle"`
}

func (s *Server) handleAnalyze(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	var (
		label      string
		aOpts      analyze.Options
		uploadFH   *multipart.FileHeader
		wsRelPath  string
		isUploadOp bool
	)

	if isMultipart(r) {
		defer cleanupMultipart(r)
		if err := parseMultipartSafe(w, r, s.cfg.MaxUploadBytes); err != nil {
			if isMaxBytesErr(err) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "upload exceeds --max-upload-mb limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid multipart form: %v", err))
			return
		}
		kw, err := formOptFloat(r, "kernel_wait_us")
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		skip, err := formInt(r, "skip_warmup_steps", 0)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid skip_warmup_steps")
			return
		}
		aOpts, err = buildAnalyzeOpts(kw, formBool(r, "clip_to_steps", false), skip, formBool(r, "hta_compat_idle", false))
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if fhs := r.MultipartForm.File["file"]; len(fhs) > 0 {
			uploadFH = fhs[0]
			label = sanitizeUploadFilename(uploadFH.Filename, "uploaded_trace.json")
			isUploadOp = true
		} else {
			wsRelPath = r.FormValue("path")
		}
	} else {
		var req analyzeRequest
		if err := decodeJSONBody(w, r, min(s.cfg.MaxUploadBytes, maxJSONConfigBytes), &req); err != nil {
			if isMaxBytesErr(err) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
			return
		}
		var err error
		aOpts, err = buildAnalyzeOpts(req.KernelWaitUs, req.ClipToSteps, req.SkipWarmupSteps, req.HTACompatIdle)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		wsRelPath = req.Path
	}

	// Open stream via *os.Root or multipart directly (zero double disk copy) BEFORE compute slot if workspace check fails fast.
	var (
		reader io.ReadCloser
		err    error
	)
	if isUploadOp {
		reader, err = uploadFH.Open()
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "failed to open uploaded file")
			return
		}
	} else {
		var f *os.File
		f, label, err = openWorkspaceFile(s.root, s.workspaceRoot, wsRelPath)
		if err != nil {
			mapPathErr(w, err)
			return
		}
		reader = f
	}
	defer reader.Close()

	// Acquire compute slot ONLY after body read and input validation succeed!
	if ok, sat := s.acquireSlot(r.Context()); !ok {
		writeSlotBusy(w, sat)
		return
	}
	defer s.releaseSlot()

	tr, err := parser.ParseReaderWithOptions(&ctxReader{ctx: r.Context(), r: reader}, 0, s.parseOpts())
	_ = reader.Close()
	cleanupMultipart(r)
	if err != nil {
		s.writeSanitizedError(w, http.StatusBadRequest, fmt.Errorf("parse trace %q: %w", label, err), "")
		return
	}
	rep := analyze.Analyze(tr, aOpts)
	rep.TraceName = label
	payload, err := renderAnalyzePayload(rep, label)
	if err != nil {
		s.writeSanitizedError(w, http.StatusInternalServerError, err, "")
		return
	}
	writeJSON(w, http.StatusOK, payload)
}

func renderAnalyzePayload(rep *analyze.Report, label string) (map[string]any, error) {
	var htmlBuf, mdBuf, jsonBuf, foldedBuf, ssBuf bytes.Buffer
	if err := report.WriteAnalyzeHTML(&htmlBuf, rep); err != nil {
		return nil, fmt.Errorf("render html: %w", err)
	}
	if err := report.WriteAnalyzeMarkdown(&mdBuf, rep, 15); err != nil {
		return nil, fmt.Errorf("render markdown: %w", err)
	}
	if err := report.WriteAnalyzeJSON(&jsonBuf, rep); err != nil {
		return nil, fmt.Errorf("render json: %w", err)
	}
	exportMetric := "gpu"
	if rep.GPUWindowUs <= 0 {
		exportMetric = "cpu"
	}
	_ = report.WriteFoldedStacks(&foldedBuf, rep, exportMetric)
	_ = report.WriteSpeedscopeJSON(&ssBuf, rep, exportMetric)

	return map[string]any{
		"ok":            true,
		"mode":          "analyze",
		"label":         label,
		"export_metric": exportMetric,
		"findings":      rep.Findings,
		"html":          htmlBuf.String(),
		"markdown":      mdBuf.String(),
		"json_report":   jsonBuf.String(),
		"folded":        foldedBuf.String(),
		"speedscope":    ssBuf.String(),
	}, nil
}

// --- /api/diff ---

type diffRequest struct {
	BaselinePath           string   `json:"baseline_path"`
	CandidatePath          string   `json:"candidate_path"`
	ClipToSteps            bool     `json:"clip_to_steps"`
	SkipWarmupSteps        int      `json:"skip_warmup_steps"`
	KernelWaitUs           *float64 `json:"kernel_wait_us"`
	HTACompatIdle          bool     `json:"hta_compat_idle"`
	NormalizeKernels       *bool    `json:"normalize_kernels"`
	MaxWallRegressionPct   *float64 `json:"max_wall_regression_pct"`
	MaxBubbleIncreasePct   *float64 `json:"max_bubble_increase_pct"`
	MaxSyncIncreaseMs      *float64 `json:"max_sync_increase_ms"`
	MaxMemoryIncreasePct   *float64 `json:"max_memory_increase_pct"`
	MaxKernelRegressionPct *float64 `json:"max_kernel_regression_pct"`
	KernelMinImpactMs      *float64 `json:"kernel_min_impact_ms"`
	KernelMinBaseMs        *float64 `json:"kernel_min_base_ms"`
	MaxAddedKernelMs       *float64 `json:"max_added_kernel_ms"`
	MinOverlapPct          *float64 `json:"min_overlap_pct"`
}

func (s *Server) handleDiff(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	var (
		baseReader, candReader io.ReadCloser
		baseLabel, candLabel   string
		aOpts                  analyze.Options
		normKernels            = true
		pol                    gate.Policy
	)
	defer cleanupMultipart(r)
	defer func() {
		if baseReader != nil {
			_ = baseReader.Close()
		}
		if candReader != nil {
			_ = candReader.Close()
		}
	}()

	if isMultipart(r) {
		if err := parseMultipartSafe(w, r, s.cfg.MaxUploadBytes); err != nil {
			if isMaxBytesErr(err) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "upload exceeds --max-upload-mb limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid multipart form: %v", err))
			return
		}
		kw, err := formOptFloat(r, "kernel_wait_us")
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		skip, err := formInt(r, "skip_warmup_steps", 0)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid skip_warmup_steps")
			return
		}
		aOpts, err = buildAnalyzeOpts(kw, formBool(r, "clip_to_steps", false), skip, formBool(r, "hta_compat_idle", false))
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		normKernels = formBool(r, "normalize_kernels", true)

		var optErr error
		if pol.MaxWallRegressionPct, optErr = formOptFloat(r, "max_wall_regression_pct"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}
		if pol.MaxBubbleIncreasePct, optErr = formOptFloat(r, "max_bubble_increase_pct"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}
		if pol.MaxSyncIncreaseMs, optErr = formOptFloat(r, "max_sync_increase_ms"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}
		if pol.MaxMemoryIncreasePct, optErr = formOptFloat(r, "max_memory_increase_pct"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}
		if pol.MaxKernelRegressionPct, optErr = formOptFloat(r, "max_kernel_regression_pct"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}
		if pol.KernelMinImpactMs, optErr = formOptFloat(r, "kernel_min_impact_ms"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}
		if pol.KernelMinBaseMs, optErr = formOptFloat(r, "kernel_min_base_ms"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}
		if pol.MaxAddedKernelMs, optErr = formOptFloat(r, "max_added_kernel_ms"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}
		if pol.MinOverlapPct, optErr = formOptFloat(r, "min_overlap_pct"); optErr != nil {
			writeJSONError(w, http.StatusBadRequest, optErr.Error())
			return
		}

		if fhs := r.MultipartForm.File["baseline_file"]; len(fhs) > 0 {
			baseReader, err = fhs[0].Open()
			if err != nil {
				writeJSONError(w, http.StatusBadRequest, "failed to open baseline upload")
				return
			}
			baseLabel = sanitizeUploadFilename(fhs[0].Filename, "baseline.json")
		} else {
			baseReader, baseLabel, err = openWorkspaceFile(s.root, s.workspaceRoot, r.FormValue("baseline_path"))
			if err != nil {
				mapPathErr(w, err)
				return
			}
		}
		if fhs := r.MultipartForm.File["candidate_file"]; len(fhs) > 0 {
			candReader, err = fhs[0].Open()
			if err != nil {
				writeJSONError(w, http.StatusBadRequest, "failed to open candidate upload")
				return
			}
			candLabel = sanitizeUploadFilename(fhs[0].Filename, "candidate.json")
		} else {
			candReader, candLabel, err = openWorkspaceFile(s.root, s.workspaceRoot, r.FormValue("candidate_path"))
			if err != nil {
				mapPathErr(w, err)
				return
			}
		}
	} else {
		var req diffRequest
		if err := decodeJSONBody(w, r, min(s.cfg.MaxUploadBytes, maxJSONConfigBytes), &req); err != nil {
			if isMaxBytesErr(err) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
			return
		}
		var err error
		aOpts, err = buildAnalyzeOpts(req.KernelWaitUs, req.ClipToSteps, req.SkipWarmupSteps, req.HTACompatIdle)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if req.NormalizeKernels != nil {
			normKernels = *req.NormalizeKernels
		}
		pol = gate.Policy{
			MaxWallRegressionPct:   req.MaxWallRegressionPct,
			MaxBubbleIncreasePct:   req.MaxBubbleIncreasePct,
			MaxSyncIncreaseMs:      req.MaxSyncIncreaseMs,
			MaxMemoryIncreasePct:   req.MaxMemoryIncreasePct,
			MaxKernelRegressionPct: req.MaxKernelRegressionPct,
			KernelMinImpactMs:      req.KernelMinImpactMs,
			KernelMinBaseMs:        req.KernelMinBaseMs,
			MaxAddedKernelMs:       req.MaxAddedKernelMs,
			MinOverlapPct:          req.MinOverlapPct,
		}
		baseReader, baseLabel, err = openWorkspaceFile(s.root, s.workspaceRoot, req.BaselinePath)
		if err != nil {
			mapPathErr(w, err)
			return
		}
		candReader, candLabel, err = openWorkspaceFile(s.root, s.workspaceRoot, req.CandidatePath)
		if err != nil {
			mapPathErr(w, err)
			return
		}
	}

	if err := pol.Validate(); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	if ok, sat := s.acquireSlot(r.Context()); !ok {
		writeSlotBusy(w, sat)
		return
	}
	defer s.releaseSlot()

	dr, err := s.runDiffReaders(r.Context(), baseReader, baseLabel, candReader, candLabel, aOpts, normKernels, pol)
	if baseReader != nil {
		_ = baseReader.Close()
		baseReader = nil
	}
	if candReader != nil {
		_ = candReader.Close()
		candReader = nil
	}
	cleanupMultipart(r)
	if err != nil {
		s.writeSanitizedError(w, http.StatusBadRequest, err, "")
		return
	}
	payload, err := renderDiffPayload(dr, pol)
	if err != nil {
		s.writeSanitizedError(w, http.StatusInternalServerError, err, "")
		return
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) runDiffReaders(ctx context.Context, baseR io.Reader, baseLabel string, candR io.Reader, candLabel string, aOpts analyze.Options, normKernels bool, pol gate.Policy) (*diff.DiffReport, error) {
	pOpts := s.parseOpts()
	var (
		baseRep, candRep *analyze.Report
		baseErr, candErr error
		wg               sync.WaitGroup
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		var tr *trace.Trace
		tr, baseErr = parser.ParseReaderWithOptions(&ctxReader{ctx: ctx, r: baseR}, 0, pOpts)
		if baseErr == nil {
			baseRep = analyze.Analyze(tr, aOpts)
			baseRep.TraceName = baseLabel
		}
	}()
	go func() {
		defer wg.Done()
		var tr *trace.Trace
		tr, candErr = parser.ParseReaderWithOptions(&ctxReader{ctx: ctx, r: candR}, 0, pOpts)
		if candErr == nil {
			candRep = analyze.Analyze(tr, aOpts)
			candRep.TraceName = candLabel
		}
	}()
	wg.Wait()
	if baseErr != nil {
		return nil, fmt.Errorf("parse baseline %q: %w", baseLabel, baseErr)
	}
	if candErr != nil {
		return nil, fmt.Errorf("parse candidate %q: %w", candLabel, candErr)
	}
	dOpts := diff.DefaultOptions()
	dOpts.NormalizeKernels = normKernels
	dr := diff.Compare(baseRep, candRep, dOpts)
	if pol.HasRules() {
		gate.Evaluate(dr, pol)
	}
	return dr, nil
}

func renderDiffPayload(dr *diff.DiffReport, pol gate.Policy) (map[string]any, error) {
	var htmlBuf, mdBuf, jsonBuf bytes.Buffer
	if err := report.WriteDiffHTML(&htmlBuf, dr); err != nil {
		return nil, fmt.Errorf("render diff html: %w", err)
	}
	if err := report.WriteDiffMarkdown(&mdBuf, dr, 15); err != nil {
		return nil, fmt.Errorf("render diff markdown: %w", err)
	}
	if err := report.WriteDiffJSON(&jsonBuf, dr); err != nil {
		return nil, fmt.Errorf("render diff json: %w", err)
	}
	resp := map[string]any{
		"ok":          true,
		"mode":        "diff",
		"gate":        dr.Gate,
		"html":        htmlBuf.String(),
		"markdown":    mdBuf.String(),
		"json_report": jsonBuf.String(),
	}
	// Only export policy_json when at least one gate rule is active (so downloaded policy is valid for CLI --policy).
	if pol.HasRules() {
		polBytes, _ := json.MarshalIndent(pol, "", "  ")
		resp["policy_json"] = string(polBytes)
	}
	return resp, nil
}

// --- /api/cluster ---

type clusterRequest struct {
	Dir                 string   `json:"dir"`
	Paths               []string `json:"paths"`
	ClipToSteps         bool     `json:"clip_to_steps"`
	SkipWarmupSteps     int      `json:"skip_warmup_steps"`
	KernelWaitUs        *float64 `json:"kernel_wait_us"`
	HTACompatIdle       bool     `json:"hta_compat_idle"`
	MaxComputeSkewPct   *float64 `json:"max_compute_skew_pct"`
	MaxCommSkewPct      *float64 `json:"max_comm_skew_pct"`
	MaxMemImbalancePct  *float64 `json:"max_mem_imbalance_pct"`
	MinClusterActivePct *float64 `json:"min_cluster_active_pct"`
}

func (s *Server) handleCluster(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	var (
		inputs      []string
		displayName string
		aOpts       analyze.Options
		pol         cluster.GatePolicy
		tmpDir      string
	)
	defer func() {
		if tmpDir != "" {
			_ = os.RemoveAll(tmpDir)
		}
	}()

	if isMultipart(r) {
		defer cleanupMultipart(r)
		if err := parseMultipartSafe(w, r, s.cfg.MaxUploadBytes); err != nil {
			if isMaxBytesErr(err) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "upload exceeds --max-upload-mb limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid multipart form: %v", err))
			return
		}
		kw, err := formOptFloat(r, "kernel_wait_us")
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		skip, err := formInt(r, "skip_warmup_steps", 0)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid skip_warmup_steps")
			return
		}
		aOpts, err = buildAnalyzeOpts(kw, formBool(r, "clip_to_steps", false), skip, formBool(r, "hta_compat_idle", false))
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if pol.MaxComputeSkewPct, err = formOptFloat(r, "max_compute_skew_pct"); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if pol.MaxCommSkewPct, err = formOptFloat(r, "max_comm_skew_pct"); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if pol.MaxMemImbalancePct, err = formOptFloat(r, "max_mem_imbalance_pct"); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if pol.MinClusterActivePct, err = formOptFloat(r, "min_cluster_active_pct"); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}

		fhs := r.MultipartForm.File["files"]
		if len(fhs) > defaultMaxRequestFiles {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("too many uploaded files (%d, max %d)", len(fhs), defaultMaxRequestFiles))
			return
		}
		if len(fhs) > 0 {
			tmpDir, err = os.MkdirTemp("", "kinetodiff-serve-cluster-*")
			if err != nil {
				writeJSONError(w, http.StatusInternalServerError, "create temp dir failed")
				return
			}
			for i, fh := range fhs {
				p, _, err := saveUploadToTempDir(tmpDir, i, fh, fmt.Sprintf("rank_%d.json", i))
				if err != nil {
					s.writeSanitizedError(w, http.StatusBadRequest, err, tmpDir)
					return
				}
				inputs = append(inputs, p)
			}
			displayName = fmt.Sprintf("uploaded-cluster (%d files)", len(inputs))
			cleanupMultipart(r)
		} else if dir := strings.TrimSpace(r.FormValue("dir")); dir != "" {
			var err error
			inputs, displayName, err = enumerateWorkspaceDirFiles(s.root, s.workspaceRoot, dir, defaultMaxRequestFiles)
			if err != nil {
				mapPathErr(w, err)
				return
			}
		} else {
			writeJSONError(w, http.StatusBadRequest, "provide uploaded files or a workspace dir")
			return
		}
	} else {
		var req clusterRequest
		if err := decodeJSONBody(w, r, min(s.cfg.MaxUploadBytes, maxJSONConfigBytes), &req); err != nil {
			if isMaxBytesErr(err) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
			return
		}
		var err error
		aOpts, err = buildAnalyzeOpts(req.KernelWaitUs, req.ClipToSteps, req.SkipWarmupSteps, req.HTACompatIdle)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		pol = cluster.GatePolicy{
			MaxComputeSkewPct:   req.MaxComputeSkewPct,
			MaxCommSkewPct:      req.MaxCommSkewPct,
			MaxMemImbalancePct:  req.MaxMemImbalancePct,
			MinClusterActivePct: req.MinClusterActivePct,
		}
		if len(req.Paths) > defaultMaxRequestFiles {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("too many paths (%d, max %d)", len(req.Paths), defaultMaxRequestFiles))
			return
		}
		if len(req.Paths) > 0 {
			for _, rel := range req.Paths {
				absP, _, err := resolveWorkspaceRegularFile(s.root, s.workspaceRoot, rel)
				if err != nil {
					mapPathErr(w, err)
					return
				}
				inputs = append(inputs, absP)
			}
			displayName = fmt.Sprintf("cluster (%d ranks)", len(inputs))
		} else if strings.TrimSpace(req.Dir) != "" {
			inputs, displayName, err = enumerateWorkspaceDirFiles(s.root, s.workspaceRoot, req.Dir, defaultMaxRequestFiles)
			if err != nil {
				mapPathErr(w, err)
				return
			}
		} else {
			writeJSONError(w, http.StatusBadRequest, "provide workspace dir or paths")
			return
		}
	}

	if err := pol.Validate(); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	if ok, sat := s.acquireSlot(r.Context()); !ok {
		writeSlotBusy(w, sat)
		return
	}
	defer s.releaseSlot()

	cOpts := cluster.DefaultOptions()
	cOpts.ParseOptions = s.parseOpts()
	cOpts.AnalyzeOptions = aOpts
	cOpts.MaxWorkers = s.innerWorkers()
	cr, err := cluster.LoadAndAnalyze(inputs, cOpts)
	if err != nil {
		s.writeSanitizedError(w, http.StatusBadRequest, fmt.Errorf("analyze cluster: %w", err), tmpDir)
		return
	}
	cr.ClusterName = displayName
	s.sanitizeClusterReport(cr)
	if pol.HasRules() {
		cluster.EvaluateGate(cr, pol)
	}
	payload, err := renderClusterPayload(cr)
	if err != nil {
		s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
		return
	}
	writeJSON(w, http.StatusOK, payload)
}

func renderClusterPayload(cr *cluster.ClusterReport) (map[string]any, error) {
	var htmlBuf, mdBuf, jsonBuf bytes.Buffer
	if err := report.WriteClusterHTML(&htmlBuf, cr); err != nil {
		return nil, fmt.Errorf("render cluster html: %w", err)
	}
	if err := report.WriteClusterMarkdown(&mdBuf, cr); err != nil {
		return nil, fmt.Errorf("render cluster markdown: %w", err)
	}
	if err := report.WriteClusterJSON(&jsonBuf, cr); err != nil {
		return nil, fmt.Errorf("render cluster json: %w", err)
	}
	return map[string]any{
		"ok":          true,
		"mode":        "cluster",
		"gate":        cr.Gate,
		"warnings":    cr.Warnings,
		"html":        htmlBuf.String(),
		"markdown":    mdBuf.String(),
		"json_report": jsonBuf.String(),
	}, nil
}

// --- /api/trend ---

type trendRequest struct {
	Dir                        string   `json:"dir"`
	Paths                      []string `json:"paths"`
	Labels                     []string `json:"labels"`
	ClipToSteps                bool     `json:"clip_to_steps"`
	SkipWarmupSteps            int      `json:"skip_warmup_steps"`
	KernelWaitUs               *float64 `json:"kernel_wait_us"`
	HTACompatIdle              bool     `json:"hta_compat_idle"`
	NormalizeKernels           *bool    `json:"normalize_kernels"`
	MaxCumulativeRegressionPct *float64 `json:"max_cumulative_regression_pct"`
	MaxSlopePctPerRun          *float64 `json:"max_slope_pct_per_run"`
	MaxBubbleDriftPct          *float64 `json:"max_bubble_drift_pct"`
	MaxVRAMDriftPct            *float64 `json:"max_vram_drift_pct"`
}

func (s *Server) handleTrend(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	var (
		inputs      []string
		labels      []string
		displayName string
		aOpts       analyze.Options
		normKernels = true
		pol         trend.GatePolicy
		tmpDir      string
	)
	defer func() {
		if tmpDir != "" {
			_ = os.RemoveAll(tmpDir)
		}
	}()

	if isMultipart(r) {
		defer cleanupMultipart(r)
		if err := parseMultipartSafe(w, r, s.cfg.MaxUploadBytes); err != nil {
			if isMaxBytesErr(err) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "upload exceeds --max-upload-mb limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid multipart form: %v", err))
			return
		}
		kw, err := formOptFloat(r, "kernel_wait_us")
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		skip, err := formInt(r, "skip_warmup_steps", 0)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid skip_warmup_steps")
			return
		}
		aOpts, err = buildAnalyzeOpts(kw, formBool(r, "clip_to_steps", false), skip, formBool(r, "hta_compat_idle", false))
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		normKernels = formBool(r, "normalize_kernels", true)
		if rawLabels := strings.TrimSpace(r.FormValue("labels")); rawLabels != "" {
			for _, part := range strings.Split(rawLabels, ",") {
				labels = append(labels, strings.TrimSpace(part))
			}
		}
		if pol.MaxCumulativeRegressionPct, err = formOptFloat(r, "max_cumulative_regression_pct"); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if pol.MaxSlopePctPerRun, err = formOptFloat(r, "max_slope_pct_per_run"); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if pol.MaxBubbleDriftPct, err = formOptFloat(r, "max_bubble_drift_pct"); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if pol.MaxVRAMDriftPct, err = formOptFloat(r, "max_vram_drift_pct"); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}

		fhs := r.MultipartForm.File["files"]
		if len(fhs) > defaultMaxRequestFiles {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("too many uploaded files (%d, max %d)", len(fhs), defaultMaxRequestFiles))
			return
		}
		if len(fhs) > 0 {
			tmpDir, err = os.MkdirTemp("", "kinetodiff-serve-trend-*")
			if err != nil {
				writeJSONError(w, http.StatusInternalServerError, "create temp dir failed")
				return
			}
			for i, fh := range fhs {
				p, _, err := saveUploadToTempDir(tmpDir, i, fh, fmt.Sprintf("run_%02d.json", i+1))
				if err != nil {
					s.writeSanitizedError(w, http.StatusBadRequest, err, tmpDir)
					return
				}
				inputs = append(inputs, p)
			}
			displayName = fmt.Sprintf("uploaded-series (%d runs)", len(inputs))
			cleanupMultipart(r)
		} else if dir := strings.TrimSpace(r.FormValue("dir")); dir != "" {
			inputs, displayName, err = enumerateWorkspaceDirFiles(s.root, s.workspaceRoot, dir, defaultMaxRequestFiles)
			if err != nil {
				mapPathErr(w, err)
				return
			}
		} else {
			writeJSONError(w, http.StatusBadRequest, "provide >= 2 uploaded files or a workspace dir")
			return
		}
	} else {
		var req trendRequest
		if err := decodeJSONBody(w, r, min(s.cfg.MaxUploadBytes, maxJSONConfigBytes), &req); err != nil {
			if isMaxBytesErr(err) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
			return
		}
		var err error
		aOpts, err = buildAnalyzeOpts(req.KernelWaitUs, req.ClipToSteps, req.SkipWarmupSteps, req.HTACompatIdle)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if req.NormalizeKernels != nil {
			normKernels = *req.NormalizeKernels
		}
		labels = req.Labels
		pol = trend.GatePolicy{
			MaxCumulativeRegressionPct: req.MaxCumulativeRegressionPct,
			MaxSlopePctPerRun:          req.MaxSlopePctPerRun,
			MaxBubbleDriftPct:          req.MaxBubbleDriftPct,
			MaxVRAMDriftPct:            req.MaxVRAMDriftPct,
		}
		if len(req.Paths) > defaultMaxRequestFiles {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("too many paths (%d, max %d)", len(req.Paths), defaultMaxRequestFiles))
			return
		}
		if len(req.Paths) > 0 {
			for _, rel := range req.Paths {
				absP, _, err := resolveWorkspaceRegularFile(s.root, s.workspaceRoot, rel)
				if err != nil {
					mapPathErr(w, err)
					return
				}
				inputs = append(inputs, absP)
			}
			displayName = fmt.Sprintf("trend (%d runs)", len(inputs))
		} else if strings.TrimSpace(req.Dir) != "" {
			inputs, displayName, err = enumerateWorkspaceDirFiles(s.root, s.workspaceRoot, req.Dir, defaultMaxRequestFiles)
			if err != nil {
				mapPathErr(w, err)
				return
			}
		} else {
			writeJSONError(w, http.StatusBadRequest, "provide workspace dir or >= 2 paths")
			return
		}
	}

	if err := pol.Validate(); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	if ok, sat := s.acquireSlot(r.Context()); !ok {
		writeSlotBusy(w, sat)
		return
	}
	defer s.releaseSlot()

	tOpts := trend.DefaultOptions()
	tOpts.ParseOptions = s.parseOpts()
	tOpts.AnalyzeOptions = aOpts
	tOpts.NormalizeKernels = normKernels
	tOpts.Labels = labels
	tOpts.MaxWorkers = s.innerWorkers()
	tr, err := trend.LoadSeries(inputs, tOpts)
	if err != nil {
		s.writeSanitizedError(w, http.StatusBadRequest, fmt.Errorf("analyze trend: %w", err), tmpDir)
		return
	}
	tr.SeriesName = displayName
	s.sanitizeTrendReport(tr)
	if pol.HasRules() {
		trend.EvaluateGate(tr, pol)
	}
	payload, err := renderTrendPayload(tr)
	if err != nil {
		s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
		return
	}
	writeJSON(w, http.StatusOK, payload)
}

func renderTrendPayload(tr *trend.TrendReport) (map[string]any, error) {
	var htmlBuf, mdBuf, jsonBuf bytes.Buffer
	if err := report.WriteTrendHTML(&htmlBuf, tr); err != nil {
		return nil, fmt.Errorf("render trend html: %w", err)
	}
	if err := report.WriteTrendMarkdown(&mdBuf, tr, 15); err != nil {
		return nil, fmt.Errorf("render trend markdown: %w", err)
	}
	if err := report.WriteTrendJSON(&jsonBuf, tr); err != nil {
		return nil, fmt.Errorf("render trend json: %w", err)
	}
	return map[string]any{
		"ok":          true,
		"mode":        "trend",
		"gate":        tr.Gate,
		"warnings":    tr.Warnings,
		"html":        htmlBuf.String(),
		"markdown":    mdBuf.String(),
		"json_report": jsonBuf.String(),
	}, nil
}

// --- /api/demo ---

type demoRequest struct {
	Scenario string `json:"scenario"` // "analyze", "sync-leak", "cluster-straggler", "trend-creep"
}

func (s *Server) handleDemo(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	var req demoRequest
	if err := decodeJSONBody(w, r, min(s.cfg.MaxUploadBytes, maxJSONConfigBytes), &req); err != nil {
		if isMaxBytesErr(err) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "request body too large")
			return
		}
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON body: %v", err))
		return
	}

	if ok, sat := s.acquireSlot(r.Context()); !ok {
		writeSlotBusy(w, sat)
		return
	}
	defer s.releaseSlot()

	tmpDir, err := os.MkdirTemp("", "kinetodiff-serve-demo-*")
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "create temp demo dir failed")
		return
	}
	defer os.RemoveAll(tmpDir)

	sc := strings.ToLower(strings.TrimSpace(req.Scenario))
	if sc == "" {
		sc = "sync-leak"
	}

	switch sc {
	case "analyze", "baseline":
		paths, err := synth.GenerateDir(tmpDir, synth.Config{
			Scenario: synth.ScenarioBaseline,
			Scale:    synth.ScaleSmall,
			Seed:     42,
			Gzip:     true,
		})
		if err != nil || len(paths) == 0 {
			s.writeSanitizedError(w, http.StatusInternalServerError, fmt.Errorf("generate demo: %w", err), tmpDir)
			return
		}
		tr, err := parser.ParseFileWithOptions(paths[0], s.parseOpts())
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		rep := analyze.Analyze(tr, analyze.DefaultOptions())
		rep.TraceName = "demo/baseline.pt.trace.json.gz"
		payload, err := renderAnalyzePayload(rep, "demo/baseline.pt.trace.json.gz")
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		writeJSON(w, http.StatusOK, payload)

	case "sync-leak", "diff":
		baseDir := filepath.Join(tmpDir, "base")
		candDir := filepath.Join(tmpDir, "cand")
		basePaths, err := synth.GenerateDir(baseDir, synth.Config{
			Scenario: synth.ScenarioBaseline,
			Scale:    synth.ScaleSmall,
			Seed:     42,
			Gzip:     true,
		})
		if err != nil || len(basePaths) == 0 {
			s.writeSanitizedError(w, http.StatusInternalServerError, fmt.Errorf("generate baseline demo: %w", err), tmpDir)
			return
		}
		candPaths, err := synth.GenerateDir(candDir, synth.Config{
			Scenario: synth.ScenarioSyncLeak,
			Scale:    synth.ScaleSmall,
			Seed:     42,
			Gzip:     true,
		})
		if err != nil || len(candPaths) == 0 {
			s.writeSanitizedError(w, http.StatusInternalServerError, fmt.Errorf("generate sync-leak demo: %w", err), tmpDir)
			return
		}
		bf, err := os.Open(basePaths[0])
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		defer bf.Close()
		cf, err := os.Open(candPaths[0])
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		defer cf.Close()

		pol := gate.Policy{
			MaxBubbleIncreasePct: trend.Float64Ptr(2.0),
			MaxSyncIncreaseMs:    trend.Float64Ptr(0.5),
		}
		dr, err := s.runDiffReaders(r.Context(), bf, "demo/baseline.pt.trace.json.gz", cf, "demo/sync_leak.pt.trace.json.gz", analyze.DefaultOptions(), true, pol)
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		payload, err := renderDiffPayload(dr, pol)
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		writeJSON(w, http.StatusOK, payload)

	case "cluster-straggler", "cluster":
		if _, err := synth.GenerateClusterDir(tmpDir, synth.Config{
			Scenario: synth.ScenarioClusterStraggler,
			Scale:    synth.ScaleSmall,
			Seed:     42,
			Gzip:     true,
			Ranks:    4,
		}); err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, fmt.Errorf("generate cluster demo: %w", err), tmpDir)
			return
		}
		cOpts := cluster.DefaultOptions()
		cOpts.ParseOptions = s.parseOpts()
		cOpts.MaxWorkers = s.innerWorkers()
		cr, err := cluster.LoadAndAnalyze([]string{tmpDir}, cOpts)
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		cr.ClusterName = "demo/cluster-4rank"
		s.sanitizeClusterReport(cr)
		pol := cluster.GatePolicy{
			MaxComputeSkewPct:  trend.Float64Ptr(15.0),
			MaxMemImbalancePct: trend.Float64Ptr(20.0),
		}
		cluster.EvaluateGate(cr, pol)
		payload, err := renderClusterPayload(cr)
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		writeJSON(w, http.StatusOK, payload)

	case "trend-creep", "trend":
		if _, err := synth.GenerateTrendDir(tmpDir, synth.Config{
			Scenario: synth.ScenarioTrendCreep,
			Scale:    synth.ScaleSmall,
			Seed:     42,
			Gzip:     true,
			Runs:     8,
		}); err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, fmt.Errorf("generate trend demo: %w", err), tmpDir)
			return
		}
		tOpts := trend.DefaultOptions()
		tOpts.ParseOptions = s.parseOpts()
		tOpts.MaxWorkers = s.innerWorkers()
		tr, err := trend.LoadSeries([]string{tmpDir}, tOpts)
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		tr.SeriesName = "demo/trend-8runs"
		s.sanitizeTrendReport(tr)
		pol := trend.GatePolicy{
			MaxCumulativeRegressionPct: trend.Float64Ptr(15.0),
			MaxSlopePctPerRun:          trend.Float64Ptr(2.0),
			MaxBubbleDriftPct:          trend.Float64Ptr(3.0),
			MaxVRAMDriftPct:            trend.Float64Ptr(10.0),
		}
		trend.EvaluateGate(tr, pol)
		payload, err := renderTrendPayload(tr)
		if err != nil {
			s.writeSanitizedError(w, http.StatusInternalServerError, err, tmpDir)
			return
		}
		writeJSON(w, http.StatusOK, payload)

	default:
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("unknown demo scenario %q (valid: analyze, sync-leak, cluster-straggler, trend-creep)", req.Scenario))
	}
}
