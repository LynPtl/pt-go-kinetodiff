package server

import (
	"errors"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
)

var (
	errInvalidPath = errors.New("invalid workspace path")
	errPathEscape  = errors.New("path escapes workspace root")
	errUnsupported = errors.New("only .json and .json.gz trace files are allowed")
	errNotFound    = errors.New("workspace path not found")
)

const defaultMaxWorkspaceEntries = 500

// WorkspaceFile describes one discoverable trace file inside the workspace using only relative paths.
type WorkspaceFile struct {
	Path      string `json:"path"`
	Dir       string `json:"dir"`
	SizeBytes int64  `json:"size_bytes"`
}

// WorkspaceDir describes a relative directory containing trace files (useful for cluster/trend).
type WorkspaceDir struct {
	Path  string `json:"path"`
	Count int    `json:"count"`
}

// WorkspaceListing is returned by GET /api/workspace without leaking absolute host filesystem paths.
type WorkspaceListing struct {
	WorkspaceName string          `json:"workspace_name"`
	Files         []WorkspaceFile `json:"files"`
	Dirs          []WorkspaceDir  `json:"dirs"`
	Truncated     bool            `json:"truncated,omitempty"`
}

func canonicalizeRoot(dir string) (string, error) {
	if strings.TrimSpace(dir) == "" {
		dir = "."
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", fmt.Errorf("resolve workspace path: %w", err)
	}
	real, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", fmt.Errorf("canonicalize workspace path: %w", err)
	}
	info, err := os.Stat(real)
	if err != nil {
		return "", fmt.Errorf("stat workspace path: %w", err)
	}
	if !info.IsDir() {
		return "", fmt.Errorf("workspace path must be a directory")
	}
	return filepath.Clean(real), nil
}

func normPathForCompare(p string) string {
	clean := filepath.Clean(p)
	if runtime.GOOS == "windows" || runtime.GOOS == "darwin" {
		return strings.ToLower(clean)
	}
	return clean
}

// isWithinRoot verifies candidate lies strictly inside (or equals) canonical root
// with exact directory-separator boundary semantics (so E:\ws2 never matches E:\ws).
func isWithinRoot(root, candidate string) bool {
	nr := normPathForCompare(root)
	nc := normPathForCompare(candidate)
	if nc == nr {
		return true
	}
	sep := string(filepath.Separator)
	if !strings.HasSuffix(nr, sep) {
		nr += sep
	}
	return strings.HasPrefix(nc, nr)
}

func isTraceFileExt(path string) bool {
	low := strings.ToLower(path)
	return strings.HasSuffix(low, ".json") || strings.HasSuffix(low, ".json.gz")
}

func validateRelInput(rel string) error {
	if strings.ContainsRune(rel, 0) {
		return errInvalidPath
	}
	trimmed := strings.TrimSpace(rel)
	if trimmed == "" {
		return errInvalidPath
	}
	// Reject explicit absolute paths, Windows drive letters, UNC paths, and root slashes.
	if filepath.IsAbs(trimmed) || strings.HasPrefix(trimmed, "/") || strings.HasPrefix(trimmed, `\`) {
		return errPathEscape
	}
	if len(trimmed) >= 2 && trimmed[1] == ':' && ((trimmed[0] >= 'a' && trimmed[0] <= 'z') || (trimmed[0] >= 'A' && trimmed[0] <= 'Z')) {
		return errPathEscape
	}
	// Reject explicit parent traversal segments before touching disk.
	slash := strings.ReplaceAll(trimmed, `\`, "/")
	for _, seg := range strings.Split(slash, "/") {
		if seg == ".." {
			return errPathEscape
		}
	}
	return nil
}

// resolveWorkspaceFile resolves a workspace-relative trace file, enforcing strict symlink
// confinement and .json/.json.gz extension filtering.
func resolveWorkspaceFile(root, rel string) (string, string, error) {
	if err := validateRelInput(rel); err != nil {
		return "", "", err
	}
	slash := strings.ReplaceAll(strings.TrimSpace(rel), `\`, "/")
	joined := filepath.Join(root, filepath.FromSlash(slash))
	if !isWithinRoot(root, joined) {
		return "", "", errPathEscape
	}
	resolved, err := filepath.EvalSymlinks(joined)
	if err != nil {
		if os.IsNotExist(err) {
			return "", "", errNotFound
		}
		return "", "", errInvalidPath
	}
	absResolved, err := filepath.Abs(resolved)
	if err != nil {
		return "", "", errInvalidPath
	}
	if !isWithinRoot(root, absResolved) {
		return "", "", errPathEscape
	}
	info, err := os.Stat(absResolved)
	if err != nil {
		if os.IsNotExist(err) {
			return "", "", errNotFound
		}
		return "", "", errInvalidPath
	}
	if info.IsDir() {
		return "", "", fmt.Errorf("%w: path is a directory", errInvalidPath)
	}
	if !isTraceFileExt(absResolved) {
		return "", "", errUnsupported
	}
	cleanRel, err := filepath.Rel(root, absResolved)
	if err != nil {
		return "", "", errPathEscape
	}
	return absResolved, filepath.ToSlash(cleanRel), nil
}

// resolveWorkspaceDir resolves a workspace-relative directory, enforcing strict symlink confinement.
func resolveWorkspaceDir(root, rel string) (string, string, error) {
	trimmed := strings.TrimSpace(rel)
	if trimmed == "" || trimmed == "." || trimmed == "./" {
		return root, ".", nil
	}
	if err := validateRelInput(trimmed); err != nil {
		return "", "", err
	}
	slash := strings.ReplaceAll(trimmed, `\`, "/")
	joined := filepath.Join(root, filepath.FromSlash(slash))
	if !isWithinRoot(root, joined) {
		return "", "", errPathEscape
	}
	resolved, err := filepath.EvalSymlinks(joined)
	if err != nil {
		if os.IsNotExist(err) {
			return "", "", errNotFound
		}
		return "", "", errInvalidPath
	}
	absResolved, err := filepath.Abs(resolved)
	if err != nil {
		return "", "", errInvalidPath
	}
	if !isWithinRoot(root, absResolved) {
		return "", "", errPathEscape
	}
	info, err := os.Stat(absResolved)
	if err != nil {
		if os.IsNotExist(err) {
			return "", "", errNotFound
		}
		return "", "", errInvalidPath
	}
	if !info.IsDir() {
		return "", "", fmt.Errorf("%w: path is not a directory", errInvalidPath)
	}
	cleanRel, err := filepath.Rel(root, absResolved)
	if err != nil {
		return "", "", errPathEscape
	}
	cleanRel = filepath.ToSlash(cleanRel)
	if cleanRel == "" {
		cleanRel = "."
	}
	return absResolved, cleanRel, nil
}

func shouldSkipWorkspaceDir(name string) bool {
	switch strings.ToLower(name) {
	case ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".idea", ".vscode", ".gocache":
		return true
	}
	return strings.HasPrefix(name, ".") && name != "."
}

func discoverWorkspace(root string, maxEntries int) (WorkspaceListing, error) {
	if maxEntries <= 0 {
		maxEntries = defaultMaxWorkspaceEntries
	}
	out := WorkspaceListing{
		WorkspaceName: filepath.Base(root),
		Files:         make([]WorkspaceFile, 0, 32),
		Dirs:          make([]WorkspaceDir, 0, 16),
	}
	dirCounts := make(map[string]int)

	errStop := errors.New("stop walk")
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil // skip unreadable entries safely
		}
		if d.IsDir() {
			if path != root && shouldSkipWorkspaceDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !isTraceFileExt(d.Name()) {
			return nil
		}
		// Resolve symlinks and guarantee file stays confined inside workspace root.
		resolved, err := filepath.EvalSymlinks(path)
		if err != nil {
			return nil
		}
		absResolved, err := filepath.Abs(resolved)
		if err != nil || !isWithinRoot(root, absResolved) {
			return nil
		}
		info, err := os.Stat(absResolved)
		if err != nil || info.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return nil
		}
		relSlash := filepath.ToSlash(rel)
		if strings.HasPrefix(relSlash, "..") {
			return nil
		}
		dirSlash := filepath.ToSlash(filepath.Dir(rel))
		if dirSlash == "" {
			dirSlash = "."
		}
		out.Files = append(out.Files, WorkspaceFile{
			Path:      relSlash,
			Dir:       dirSlash,
			SizeBytes: info.Size(),
		})
		dirCounts[dirSlash]++
		if len(out.Files) >= maxEntries {
			out.Truncated = true
			return errStop
		}
		return nil
	})
	if err != nil && !errors.Is(err, errStop) {
		return out, err
	}

	slices.SortFunc(out.Files, func(a, b WorkspaceFile) int {
		return strings.Compare(a.Path, b.Path)
	})
	for d, cnt := range dirCounts {
		out.Dirs = append(out.Dirs, WorkspaceDir{Path: d, Count: cnt})
	}
	slices.SortFunc(out.Dirs, func(a, b WorkspaceDir) int {
		return strings.Compare(a.Path, b.Path)
	})
	return out, nil
}

func isLoopbackHostname(h string) bool {
	low := strings.ToLower(strings.Trim(h, "[]"))
	if low == "localhost" || low == "127.0.0.1" || low == "::1" {
		return true
	}
	if ip := net.ParseIP(low); ip != nil && ip.IsLoopback() {
		return true
	}
	return false
}

// validateOrigin defends POST endpoints against cross-origin browser CSRF and DNS-rebinding attacks.
func validateOrigin(r *http.Request) bool {
	if r.Method == http.MethodGet || r.Method == http.MethodHead || r.Method == http.MethodOptions {
		return true
	}
	origin := strings.TrimSpace(r.Header.Get("Origin"))
	if origin == "" {
		return true
	}
	u, err := url.Parse(origin)
	if err != nil || u.Host == "" {
		return false
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return false
	}
	if strings.EqualFold(u.Host, r.Host) {
		return true
	}
	// Allow equivalent loopback alias (localhost <-> 127.0.0.1 <-> [::1]) on the same port over HTTP.
	if u.Scheme == "http" && isLoopbackHostname(u.Hostname()) {
		reqHost, reqPort, err := net.SplitHostPort(r.Host)
		if err != nil {
			reqHost = r.Host
			reqPort = ""
		}
		if isLoopbackHostname(reqHost) && u.Port() == reqPort {
			return true
		}
	}
	return false
}

func setSecurityHeaders(w http.ResponseWriter) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	w.Header().Set("X-Frame-Options", "SAMEORIGIN")
}
