package diff

import (
	"regexp"
	"strings"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
)

var (
	reHexPtr            = regexp.MustCompile(`0x[0-9a-fA-F]{4,}`)
	reTritonSuffix      = regexp.MustCompile(`^(triton_(?:poi|red|per|tem|xwf|unk)_fused_[A-Za-z0-9_]+?)(?:_[0-9]+)+(?:_[0-9a-fA-F]{6,})?$`)
	reTrailingHexHash   = regexp.MustCompile(`_[0-9a-f]{8,}$`)
	reAnonLambdaNum     = regexp.MustCompile(`lambda\(\)#\d+`)
	reUnnamedTypeNum    = regexp.MustCompile(`unnamed_type_\d+`)
	reInductorKernelNum = regexp.MustCompile(`^(inductor_[A-Za-z0-9_]+?)(?:_[0-9]+)+$`)
)

// NormalizeKernelName strips unstable JIT/Inductor/Triton hash suffixes, pointer hex
// addresses, and compiler anonymous numbering so semantically identical GPU kernels
// match cleanly across Baseline and Candidate traces instead of false added/removed churn.
func NormalizeKernelName(name string) string {
	if name == "" {
		return ""
	}
	s := reHexPtr.ReplaceAllString(name, "0xADDR")
	s = reAnonLambdaNum.ReplaceAllString(s, "lambda()#N")
	s = reUnnamedTypeNum.ReplaceAllString(s, "unnamed_type_N")

	if strings.HasPrefix(s, "triton_") {
		if m := reTritonSuffix.FindStringSubmatch(s); len(m) == 2 {
			s = m[1]
		}
	} else if strings.HasPrefix(s, "inductor_") {
		if m := reInductorKernelNum.FindStringSubmatch(s); len(m) == 2 {
			s = m[1]
		}
	}

	// Strip trailing 8+ char lowercase hex hash suffixes (e.g. JIT cache keys) while preserving
	// short dimension/version tokens like _v1, _128x64, _nn, _fp16.
	if idx := reTrailingHexHash.FindStringIndex(s); idx != nil {
		// Ensure suffix contains at least one hex letter a-f so pure decimal tokens aren't stripped blindly
		// unless length >= 10.
		suf := s[idx[0]+1 : idx[1]]
		hasHexLetter := false
		for i := 0; i < len(suf); i++ {
			if suf[i] >= 'a' && suf[i] <= 'f' {
				hasHexLetter = true
				break
			}
		}
		if hasHexLetter || len(suf) >= 10 {
			s = s[:idx[0]]
		}
	}
	return s
}

// aggregateNormalizedKernels merges KernelStats whose normalized names collide.
func aggregateNormalizedKernels(in []analyze.KernelStat) []analyze.KernelStat {
	if len(in) == 0 {
		return nil
	}
	type acc struct {
		stat       analyze.KernelStat
		p50Weight  float64
		p95Weight  float64
		p99Weight  float64
		latWeight  float64
		ownerSeen  map[string]struct{}
		mergedCnt  int
	}
	order := make([]string, 0, len(in))
	m := make(map[string]*acc, len(in))

	for _, k := range in {
		norm := NormalizeKernelName(k.Name)
		a, ok := m[norm]
		if !ok {
			cp := k
			cp.Name = norm
			cp.TopOwnerOps = append([]string(nil), k.TopOwnerOps...)
			seen := make(map[string]struct{}, len(k.TopOwnerOps))
			for _, o := range k.TopOwnerOps {
				seen[o] = struct{}{}
			}
			w := float64(k.Calls)
			m[norm] = &acc{
				stat:      cp,
				p50Weight: k.P50Us * w,
				p95Weight: k.P95Us * w,
				p99Weight: k.P99Us * w,
				latWeight: k.AvgLaunchLatencyUs * w,
				ownerSeen: seen,
				mergedCnt: 1,
			}
			order = append(order, norm)
			continue
		}
		a.mergedCnt++
		w := float64(k.Calls)
		a.stat.Calls += k.Calls
		a.stat.TotalUs += k.TotalUs
		a.stat.ShareOfActivePct += k.ShareOfActivePct
		a.stat.TotalBytes += k.TotalBytes
		if k.MinUs < a.stat.MinUs {
			a.stat.MinUs = k.MinUs
		}
		if k.MaxUs > a.stat.MaxUs {
			a.stat.MaxUs = k.MaxUs
		}
		a.p50Weight += k.P50Us * w
		a.p95Weight += k.P95Us * w
		a.p99Weight += k.P99Us * w
		a.latWeight += k.AvgLaunchLatencyUs * w
		for _, o := range k.TopOwnerOps {
			if _, exists := a.ownerSeen[o]; !exists && len(a.stat.TopOwnerOps) < 3 {
				a.ownerSeen[o] = struct{}{}
				a.stat.TopOwnerOps = append(a.stat.TopOwnerOps, o)
			}
		}
	}

	out := make([]analyze.KernelStat, 0, len(order))
	for _, name := range order {
		a := m[name]
		if a.mergedCnt > 1 && a.stat.Calls > 0 {
			totCalls := float64(a.stat.Calls)
			a.stat.MeanUs = sanitizeFloat(a.stat.TotalUs / totCalls)
			a.stat.P50Us = sanitizeFloat(a.p50Weight / totCalls)
			a.stat.P95Us = sanitizeFloat(a.p95Weight / totCalls)
			a.stat.P99Us = sanitizeFloat(a.p99Weight / totCalls)
			a.stat.AvgLaunchLatencyUs = sanitizeFloat(a.latWeight / totCalls)
		}
		out = append(out, a.stat)
	}
	return out
}
