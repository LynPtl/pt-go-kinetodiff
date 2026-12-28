package server

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"mime"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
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
	errTooMany     = errors.New("too many files in request")
)

const (
	defaultMaxWorkspaceEntries = 500
	defaultMaxVisitedEntries   = 20000
	defaultMaxRequestFiles     = 128
	maxJSONConfigBytes         = int64(1 << 20) // 1 MiB for JSON config payloads
	studioCSRFHeader           = "X-Kinetodiff-Studio"
)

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

func isTraceFileExt(p string) bool {
	low := strings.ToLower(p)
	return strings.HasSuffix(low, ".json") || strings.HasSuffix(low, ".json.gz")
}

func isSensitiveOrConfigJSON(base string) bool {
	if strings.HasPrefix(base, ".") {
		return true
	}
	low := strings.ToLower(base)
	switch low {
	case "package.json", "package-lock.json", "tsconfig.json", "jsconfig.json",
		"composer.json", "policy.json", "launch.json", "settings.json", "tasks.json":
		return true
	}
	for _, kw := range []string{"secret", "credential", "token", "password", "apikey", "api_key"} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func normalizeRelSlash(rel string) (string, error) {
	if strings.ContainsRune(rel, 0) {
		return "", errInvalidPath
	}
	trimmed := strings.TrimSpace(rel)
	if trimmed == "" {
		return "", errInvalidPath
	}
	if filepath.IsAbs(trimmed) || strings.HasPrefix(trimmed, "/") || strings.HasPrefix(trimmed, `\`) {
		return "", errPathEscape
	}
	if len(trimmed) >= 2 && trimmed[1] == ':' && ((trimmed[0] >= 'a' && trimmed[0] <= 'z') || (trimmed[0] >= 'A' && trimmed[0] <= 'Z')) {
		return "", errPathEscape
	}
	// Reject Windows alternate data streams or colon-prefixed paths.
	if strings.Contains(trimmed, ":") {
		return "", errInvalidPath
	}
	slash := strings.ReplaceAll(trimmed, `\`, "/")
	for _, seg := range strings.Split(slash, "/") {
		if seg == ".." {
			return "", errPathEscape
		}
	}
	clean := path.Clean(slash)
	if clean == ".." || strings.HasPrefix(clean, "../") {
		return "", errPathEscape
	}
	return clean, nil
}

// openWorkspaceFile atomically opens a workspace-relative .json/.json.gz trace file via Go 1.24+
// *os.Root, eliminating Windows NTFS junction escapes, Unix symlink escapes, and TOCTOU races.
func openWorkspaceFile(root *os.Root, absRoot, rel string) (*os.File, string, error) {
	cleanRel, err := normalizeRelSlash(rel)
	if err != nil {
		return nil, "", err
	}
	if cleanRel == "." {
		return nil, "", fmt.Errorf("%w: path is a directory", errInvalidPath)
	}
	if !isTraceFileExt(cleanRel) {
		return nil, "", errUnsupported
	}
	base := path.Base(cleanRel)
	if strings.HasPrefix(base, ".") || isSensitiveOrConfigJSON(base) {
		return nil, "", errUnsupported
	}
	f, err := root.Open(cleanRel)
	if err != nil {
		return nil, "", classifyRootOpenErr(err)
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, "", errInvalidPath
	}
	if fi.IsDir() {
		f.Close()
		return nil, "", fmt.Errorf("%w: path is a directory", errInvalidPath)
	}
	if !fi.Mode().IsRegular() {
		f.Close()
		return nil, "", errPathEscape
	}
	// Secondary defense-in-depth check on canonical host path.
	joined := filepath.Join(absRoot, filepath.FromSlash(cleanRel))
	if !isWithinRoot(absRoot, joined) {
		f.Close()
		return nil, "", errPathEscape
	}
	return f, cleanRel, nil
}

// resolveWorkspaceRegularFile validates a workspace-relative file via *os.Root and returns its
// canonical host path + clean slash relative label (used when passing explicit files to cluster/trend).
func resolveWorkspaceRegularFile(root *os.Root, absRoot, rel string) (string, string, error) {
	f, cleanRel, err := openWorkspaceFile(root, absRoot, rel)
	if err != nil {
		return "", "", err
	}
	_ = f.Close()
	absPath := filepath.Join(absRoot, filepath.FromSlash(cleanRel))
	// Confirm EvalSymlinks also stays inside workspace root.
	if resolved, err := filepath.EvalSymlinks(absPath); err != nil || !isWithinRoot(absRoot, resolved) {
		return "", "", errPathEscape
	}
	return absPath, cleanRel, nil
}

// enumerateWorkspaceDirFiles atomically opens relDir via *os.Root (blocking NTFS junctions and symlinks)
// and enumerates regular .json/.json.gz files directly inside it, returning explicit validated host paths.
func enumerateWorkspaceDirFiles(root *os.Root, absRoot, relDir string, maxFiles int) ([]string, string, error) {
	if maxFiles <= 0 {
		maxFiles = defaultMaxRequestFiles
	}
	trimmed := strings.TrimSpace(relDir)
	cleanDir := "."
	if trimmed != "" && trimmed != "." && trimmed != "./" {
		var err error
		cleanDir, err = normalizeRelSlash(trimmed)
		if err != nil {
			return nil, "", err
		}
	}

	dirF, err := root.Open(cleanDir)
	if err != nil {
		return nil, "", classifyRootOpenErr(err)
	}
	defer dirF.Close()

	dfi, err := dirF.Stat()
	if err != nil {
		return nil, "", errInvalidPath
	}
	if !dfi.IsDir() {
		return nil, "", fmt.Errorf("%w: path is not a directory", errInvalidPath)
	}
	entries, err := dirF.ReadDir(-1)
	if err != nil {
		return nil, "", fmt.Errorf("read workspace directory: %w", err)
	}

	var relFiles []string
	for _, e := range entries {
		name := e.Name()
		if strings.HasPrefix(name, ".") || !isTraceFileExt(name) || isSensitiveOrConfigJSON(name) {
			continue
		}
		childRel := name
		if cleanDir != "." {
			childRel = cleanDir + "/" + name
		}
		// Atomically open each child through *os.Root to block any symlink/junction child escape!
		cf, cerr := root.Open(childRel)
		if cerr != nil {
			continue
		}
		cfi, serr := cf.Stat()
		_ = cf.Close()
		if serr != nil || cfi.IsDir() || !cfi.Mode().IsRegular() {
			continue
		}
		absChild := filepath.Join(absRoot, filepath.FromSlash(childRel))
		if resolved, rerr := filepath.EvalSymlinks(absChild); rerr != nil || !isWithinRoot(absRoot, resolved) {
			continue
		}
		relFiles = append(relFiles, childRel)
	}

	slices.SortFunc(relFiles, naturalComparePath)
	if len(relFiles) > maxFiles {
		return nil, "", fmt.Errorf("%w: directory contains %d files (max %d)", errTooMany, len(relFiles), maxFiles)
	}
	if len(relFiles) == 0 {
		return nil, "", fmt.Errorf("no .json or .json.gz trace files found in %q", cleanDir)
	}

	absOut := make([]string, len(relFiles))
	for i, r := range relFiles {
		absOut[i] = filepath.Join(absRoot, filepath.FromSlash(r))
	}
	return absOut, cleanDir, nil
}

func classifyRootOpenErr(err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, fs.ErrNotExist) || os.IsNotExist(err) {
		return errNotFound
	}
	msg := strings.ToLower(err.Error())
	if strings.Contains(msg, "escapes") || strings.Contains(msg, "outside") || strings.Contains(msg, "permission") {
		return errPathEscape
	}
	return errInvalidPath
}

func shouldSkipWorkspaceDir(name string) bool {
	switch strings.ToLower(name) {
	case ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".idea", ".vscode", ".gocache":
		return true
	}
	return strings.HasPrefix(name, ".") && name != "."
}

func discoverWorkspace(ctx context.Context, root *os.Root, absRoot string, maxEntries, maxVisited int) (WorkspaceListing, error) {
	if maxEntries <= 0 {
		maxEntries = defaultMaxWorkspaceEntries
	}
	if maxVisited <= 0 {
		maxVisited = defaultMaxVisitedEntries
	}
	out := WorkspaceListing{
		WorkspaceName: filepath.Base(absRoot),
		Files:         make([]WorkspaceFile, 0, 32),
		Dirs:          make([]WorkspaceDir, 0, 16),
	}
	dirCounts := make(map[string]int)
	visited := 0

	errStop := errors.New("stop walk")
	err := fs.WalkDir(root.FS(), ".", func(rel string, d fs.DirEntry, walkErr error) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if walkErr != nil {
			return nil // safely skip junctions/unreadable entries blocked by *os.Root
		}
		visited++
		if visited > maxVisited {
			out.Truncated = true
			return errStop
		}
		if d.IsDir() {
			if rel != "." && shouldSkipWorkspaceDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !isTraceFileExt(d.Name()) || isSensitiveOrConfigJSON(d.Name()) {
			return nil
		}
		// Open/stat via *os.Root to guarantee confinement and regular file mode (blocks junctions & symlinks).
		info, err := root.Stat(rel)
		if err != nil || info.IsDir() || !info.Mode().IsRegular() {
			return nil
		}
		relSlash := path.Clean(rel)
		if strings.HasPrefix(relSlash, "..") {
			return nil
		}
		dirSlash := path.Dir(relSlash)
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
		return naturalComparePath(a.Path, b.Path)
	})
	for d, cnt := range dirCounts {
		out.Dirs = append(out.Dirs, WorkspaceDir{Path: d, Count: cnt})
	}
	slices.SortFunc(out.Dirs, func(a, b WorkspaceDir) int {
		return strings.Compare(a.Path, b.Path)
	})
	return out, nil
}

// naturalComparePath provides natural numeric-aware sorting (run_2 before run_10).
func naturalComparePath(a, b string) int {
	ia, ib := 0, 0
	na, nb := len(a), len(b)
	for ia < na && ib < nb {
		ca, cb := a[ia], b[ib]
		aDig := ca >= '0' && ca <= '9'
		bDig := cb >= '0' && cb <= '9'
		if aDig && bDig {
			ja := ia
			for ja < na && a[ja] >= '0' && a[ja] <= '9' {
				ja++
			}
			jb := ib
			for jb < nb && b[jb] >= '0' && b[jb] <= '9' {
				jb++
			}
			sa, sb := ia, ib
			for sa < ja-1 && a[sa] == '0' {
				sa++
			}
			for sb < jb-1 && b[sb] == '0' {
				sb++
			}
			if (ja - sa) != (jb - sb) {
				if (ja - sa) < (jb - sb) {
					return -1
				}
				return 1
			}
			if c := strings.Compare(a[sa:ja], b[sb:jb]); c != 0 {
				return c
			}
			if (ja - ia) != (jb - ib) {
				if (ja - ia) < (jb - ib) {
					return -1
				}
				return 1
			}
			ia, ib = ja, jb
			continue
		}
		if ca != cb {
			if ca < cb {
				return -1
			}
			return 1
		}
		ia++
		ib++
	}
	if (na - ia) < (nb - ib) {
		return -1
	}
	if (na - ia) > (nb - ib) {
		return 1
	}
	return 0
}

func isLoopbackHostname(h string) bool {
	low := strings.ToLower(strings.Trim(strings.TrimSpace(h), "[]"))
	if low == "localhost" || low == "127.0.0.1" || low == "::1" {
		return true
	}
	if ip := net.ParseIP(low); ip != nil && ip.IsLoopback() {
		return true
	}
	return false
}

func parseBindPolicy(addr string) (bindHost string, loopbackOnly bool, isWildcard bool) {
	host, _, err := net.SplitHostPort(strings.TrimSpace(addr))
	if err != nil {
		host = strings.TrimSpace(addr)
	}
	host = strings.Trim(host, "[]")
	if host == "" || host == "0.0.0.0" || host == "::" {
		return host, false, true
	}
	return host, isLoopbackHostname(host), false
}

func splitHostOnly(hostHeader string) string {
	h := strings.TrimSpace(hostHeader)
	if h == "" {
		return ""
	}
	host, _, err := net.SplitHostPort(h)
	if err != nil {
		host = h
	}
	return strings.Trim(host, "[]")
}

// validateHost blocks DNS-rebinding attacks on EVERY HTTP method (GET/HEAD/POST).
func validateHost(r *http.Request, bindHost string, loopbackOnly, isWildcard bool) bool {
	host := splitHostOnly(r.Host)
	if host == "" {
		return false
	}
	if loopbackOnly {
		return isLoopbackHostname(host)
	}
	if !isWildcard {
		return isLoopbackHostname(host) || strings.EqualFold(host, bindHost)
	}
	// Wildcard bind (0.0.0.0 / ::): accept explicit IP literals or loopback/local hostnames without whitespace/control chars.
	return !strings.ContainsAny(host, " \t\r\n/")
}

// validatePOSTSecurity enforces CSRF, Origin, Sec-Fetch-Site, custom studio header, and Content-Type rules.
func validatePOSTSecurity(r *http.Request, bindHost string, loopbackOnly, isWildcard bool) (int, string) {
	if r.Method == http.MethodGet || r.Method == http.MethodHead || r.Method == http.MethodOptions {
		return 0, ""
	}
	// 1. Reject cross-site Fetch Metadata headers immediately.
	if sfs := strings.ToLower(strings.TrimSpace(r.Header.Get("Sec-Fetch-Site"))); sfs != "" {
		if sfs != "same-origin" && sfs != "same-site" && sfs != "none" {
			return http.StatusForbidden, "cross-site POST requests are forbidden"
		}
	}
	// 2. Validate Origin header when present against both r.Host and bind policy (blocks DNS rebinding + cross-origin).
	if origin := strings.TrimSpace(r.Header.Get("Origin")); origin != "" {
		u, err := url.Parse(origin)
		if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
			return http.StatusForbidden, "invalid or forbidden Origin header"
		}
		originHost := strings.Trim(u.Hostname(), "[]")
		if loopbackOnly && !isLoopbackHostname(originHost) {
			return http.StatusForbidden, "non-loopback Origin is forbidden"
		}
		if !loopbackOnly && !isWildcard && !isLoopbackHostname(originHost) && !strings.EqualFold(originHost, bindHost) {
			return http.StatusForbidden, "Origin does not match server bind host"
		}
		if !strings.EqualFold(u.Host, r.Host) {
			// Allow equivalent loopback alias (localhost <-> 127.0.0.1 <-> [::1]) on identical port over HTTP.
			reqHost, reqPort, err := net.SplitHostPort(r.Host)
			if err != nil {
				reqHost = r.Host
				reqPort = ""
			}
			if !(u.Scheme == "http" && isLoopbackHostname(originHost) && isLoopbackHostname(reqHost) && u.Port() == reqPort) {
				return http.StatusForbidden, "cross-origin POST requests are forbidden"
			}
		}
	}
	// 3. Require custom X-Kinetodiff-Studio: 1 header so cross-site HTML <form> posts without Origin are impossible.
	if strings.TrimSpace(r.Header.Get(studioCSRFHeader)) != "1" {
		return http.StatusForbidden, "missing required X-Kinetodiff-Studio: 1 header"
	}
	// 4. Strictly validate Content-Type (only application/json or multipart/form-data; reject text/plain & form-urlencoded).
	ctRaw := strings.TrimSpace(r.Header.Get("Content-Type"))
	if ctRaw == "" {
		return http.StatusUnsupportedMediaType, "Content-Type must be application/json or multipart/form-data"
	}
	mediaType, _, err := mime.ParseMediaType(ctRaw)
	if err != nil {
		return http.StatusUnsupportedMediaType, "invalid Content-Type header"
	}
	switch strings.ToLower(mediaType) {
	case "application/json", "multipart/form-data":
		return 0, ""
	default:
		return http.StatusUnsupportedMediaType, fmt.Sprintf("unsupported Content-Type %q (expected application/json or multipart/form-data)", mediaType)
	}
}

func setSecurityHeaders(w http.ResponseWriter, isAPI bool) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	w.Header().Set("X-Frame-Options", "SAMEORIGIN")
	if isAPI {
		w.Header().Set("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
	} else {
		w.Header().Set("Content-Security-Policy",
			"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-src 'self' blob:; frame-ancestors 'self'; base-uri 'none'; form-action 'self'")
	}
}

// sanitizeErrorMessage strips host workspace and temp directory paths from API error messages.
func sanitizeErrorMessage(msg, workspaceRoot, extraTmpDir string) string {
	if msg == "" {
		return ""
	}
	replacements := make([]string, 0, 8)
	addPath := func(p, label string) {
		p = filepath.Clean(p)
		if p == "" || p == "." || p == "/" || p == `\` {
			return
		}
		// Match Go %q-escaped double-backslash paths FIRST (longer pattern before single-backslash).
		if escaped := strings.ReplaceAll(p, `\`, `\\`); escaped != p {
			replacements = append(replacements, escaped, label)
		}
		replacements = append(replacements, p, label)
		slash := filepath.ToSlash(p)
		if slash != p {
			replacements = append(replacements, slash, label)
		}
	}
	if extraTmpDir != "" {
		addPath(extraTmpDir, "<upload>")
	}
	addPath(workspaceRoot, "<workspace>")
	if tmp := os.TempDir(); tmp != "" {
		addPath(tmp, "<temp>")
		if realTmp, err := filepath.EvalSymlinks(tmp); err == nil && realTmp != tmp {
			addPath(realTmp, "<temp>")
		}
	}
	out := msg
	for i := 0; i < len(replacements); i += 2 {
		needle, repl := replacements[i], replacements[i+1]
		if runtime.GOOS == "windows" || runtime.GOOS == "darwin" {
			out = replaceCaseInsensitive(out, needle, repl)
		} else {
			out = strings.ReplaceAll(out, needle, repl)
		}
	}
	return out
}

func replaceCaseInsensitive(s, old, repl string) string {
	if old == "" {
		return s
	}
	lowS := strings.ToLower(s)
	lowOld := strings.ToLower(old)
	var b strings.Builder
	start := 0
	for {
		idx := strings.Index(lowS[start:], lowOld)
		if idx < 0 {
			b.WriteString(s[start:])
			break
		}
		b.WriteString(s[start : start+idx])
		b.WriteString(repl)
		start += idx + len(old)
	}
	return b.String()
}
