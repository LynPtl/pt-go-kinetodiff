package analyze

import (
	"cmp"
	"slices"
)

// Interval represents a half-open time interval [Start, End) in microseconds.
type Interval struct {
	Start float64
	End   float64
}

// MergeIntervals computes the exact sweep-line union of intervals, returning
// sorted, strictly disjoint, positive-duration intervals.
// It may sort in-place if reuse is desired; callers should pass a slice they own.
func MergeIntervals(in []Interval) []Interval {
	if len(in) == 0 {
		return nil
	}
	// Filter non-positive intervals into a fresh slice to avoid mutating caller unexpectedly.
	work := make([]Interval, 0, len(in))
	for _, iv := range in {
		if iv.End > iv.Start {
			work = append(work, iv)
		}
	}
	if len(work) == 0 {
		return nil
	}

	cmpIV := func(a, b Interval) int {
		if c := cmp.Compare(a.Start, b.Start); c != 0 {
			return c
		}
		return cmp.Compare(a.End, b.End)
	}
	if !slices.IsSortedFunc(work, cmpIV) {
		slices.SortFunc(work, cmpIV)
	}

	out := work[:1]
	for i := 1; i < len(work); i++ {
		iv := work[i]
		last := &out[len(out)-1]
		if iv.Start <= last.End {
			if iv.End > last.End {
				last.End = iv.End
			}
		} else {
			out = append(out, iv)
		}
	}
	return out
}

// TotalDuration returns the exact sum of durations of disjoint intervals.
func TotalDuration(merged []Interval) float64 {
	var total float64
	for _, iv := range merged {
		if iv.End > iv.Start {
			total += iv.End - iv.Start
		}
	}
	return total
}

// IntersectDuration computes the exact duration of (a ∩ b) in O(|a| + |b|)
// for two sorted, disjoint interval slices.
func IntersectDuration(a, b []Interval) float64 {
	var total float64
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		lo := a[i].Start
		if b[j].Start > lo {
			lo = b[j].Start
		}
		hi := a[i].End
		if b[j].End < hi {
			hi = b[j].End
		}
		if hi > lo {
			total += hi - lo
		}
		if a[i].End < b[j].End {
			i++
		} else {
			j++
		}
	}
	return total
}

// SubtractIntervals computes the exact set difference (base \ sub) in O(|base| + |sub|)
// for two sorted, disjoint interval slices.
func SubtractIntervals(base, sub []Interval) []Interval {
	if len(base) == 0 {
		return nil
	}
	if len(sub) == 0 {
		cp := make([]Interval, len(base))
		copy(cp, base)
		return cp
	}

	out := make([]Interval, 0, len(base))
	j := 0
	for _, b := range base {
		curStart := b.Start
		bEnd := b.End
		if bEnd <= curStart {
			continue
		}
		// Advance sub past intervals that end at or before curStart.
		for j < len(sub) && sub[j].End <= curStart {
			j++
		}
		k := j
		for k < len(sub) && sub[k].Start < bEnd {
			s := sub[k]
			if s.Start > curStart {
				out = append(out, Interval{Start: curStart, End: s.Start})
			}
			if s.End > curStart {
				curStart = s.End
			}
			if curStart >= bEnd {
				break
			}
			k++
		}
		if curStart < bEnd {
			out = append(out, Interval{Start: curStart, End: bEnd})
		}
	}
	return out
}

// UnionTwo computes the exact union of two already-merged (sorted, disjoint) interval slices
// in O(|a| + |b|) time without re-sorting.
func UnionTwo(a, b []Interval) []Interval {
	if len(a) == 0 {
		return b
	}
	if len(b) == 0 {
		return a
	}
	out := make([]Interval, 0, len(a)+len(b))
	i, j := 0, 0
	push := func(iv Interval) {
		if iv.End <= iv.Start {
			return
		}
		if len(out) == 0 {
			out = append(out, iv)
			return
		}
		last := &out[len(out)-1]
		if iv.Start <= last.End {
			if iv.End > last.End {
				last.End = iv.End
			}
		} else {
			out = append(out, iv)
		}
	}
	for i < len(a) && j < len(b) {
		if a[i].Start < b[j].Start || (a[i].Start == b[j].Start && a[i].End <= b[j].End) {
			push(a[i])
			i++
		} else {
			push(b[j])
			j++
		}
	}
	for ; i < len(a); i++ {
		push(a[i])
	}
	for ; j < len(b); j++ {
		push(b[j])
	}
	return out
}

// IntersectIntervals computes the exact interval intersection (a ∩ b) in O(|a| + |b|)
// for two sorted, disjoint interval slices.
func IntersectIntervals(a, b []Interval) []Interval {
	if len(a) == 0 || len(b) == 0 {
		return nil
	}
	out := make([]Interval, 0, min(len(a), len(b)))
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		lo := a[i].Start
		if b[j].Start > lo {
			lo = b[j].Start
		}
		hi := a[i].End
		if b[j].End < hi {
			hi = b[j].End
		}
		if hi > lo {
			out = append(out, Interval{Start: lo, End: hi})
		}
		if a[i].End < b[j].End {
			i++
		} else {
			j++
		}
	}
	return out
}
