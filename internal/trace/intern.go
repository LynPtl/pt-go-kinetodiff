package trace

// StringTable interns repeated trace strings (event names, categories, shapes)
// into compact uint32 IDs so Events contain zero heap pointers.
// ID 0 always represents the empty string "".
type StringTable struct {
	strings []string
	index   map[string]uint32
}

// NewStringTable creates a StringTable pre-seeded with "" at ID 0.
func NewStringTable() *StringTable {
	return &StringTable{
		strings: []string{""},
		index:   make(map[string]uint32, 1024),
	}
}

// Intern returns the compact ID for s, allocating a new ID if unseen.
func (st *StringTable) Intern(s string) uint32 {
	if s == "" {
		return 0
	}
	if id, ok := st.index[s]; ok {
		return id
	}
	id := uint32(len(st.strings))
	st.strings = append(st.strings, s)
	st.index[s] = id
	return id
}

// InternBytes interns a byte slice with zero allocation on cache hit
// (leveraging the Go compiler's map[string] lookup optimization for string(b)).
func (st *StringTable) InternBytes(b []byte) uint32 {
	if len(b) == 0 {
		return 0
	}
	if id, ok := st.index[string(b)]; ok {
		return id
	}
	s := string(b)
	id := uint32(len(st.strings))
	st.strings = append(st.strings, s)
	st.index[s] = id
	return id
}

// Get resolves an interned ID back to its string value.
func (st *StringTable) Get(id uint32) string {
	if int(id) >= len(st.strings) {
		return ""
	}
	return st.strings[id]
}

// Len returns the number of interned strings (including the empty string at 0).
func (st *StringTable) Len() int {
	return len(st.strings)
}
