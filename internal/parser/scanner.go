package parser

import (
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"unicode/utf16"
	"unicode/utf8"
)

const (
	scannerBufSize = 256 * 1024
	maxNestDepth   = 256
)

var (
	errSyntax        = errors.New("json syntax error")
	errMaxDepth      = errors.New("json nesting depth exceeded")
	errLimitExceeded = errors.New("trace safety limit exceeded")
)

// scanner is a zero-allocation streaming JSON byte scanner with a direct 256KB ring buffer.
// On the common unescaped fast path, strings and numbers are returned as zero-copy sub-slices
// of the internal buffer (valid until the next read call).
type scanner struct {
	r              io.Reader
	buf            []byte
	pos            int
	end            int
	eof            bool
	bytesRd        int64
	numBuf         []byte
	keyBuf         []byte
	strBuf         []byte
	shapeBuf       []byte
	depth          int
	maxStringBytes int
	maxNumberBytes int
}

func newScanner(r io.Reader, maxStringBytes, maxNumberBytes int) *scanner {
	if maxStringBytes <= 0 {
		maxStringBytes = DefaultMaxStringBytes
	}
	if maxNumberBytes <= 0 {
		maxNumberBytes = DefaultMaxNumberBytes
	}
	return &scanner{
		r:              r,
		buf:            make([]byte, scannerBufSize),
		numBuf:         make([]byte, 0, 64),
		keyBuf:         make([]byte, 0, 64),
		strBuf:         make([]byte, 0, 256),
		shapeBuf:       make([]byte, 0, 256),
		maxStringBytes: maxStringBytes,
		maxNumberBytes: maxNumberBytes,
	}
}

func (s *scanner) refill() error {
	if s.eof {
		return io.EOF
	}
	s.pos = 0
	s.end = 0
	for {
		n, err := s.r.Read(s.buf)
		if n > 0 {
			s.end = n
			s.bytesRd += int64(n)
			if err == io.EOF {
				s.eof = true
			}
			return nil
		}
		if err != nil {
			if err == io.EOF {
				s.eof = true
			}
			return err
		}
	}
}

func (s *scanner) readByte() (byte, error) {
	if s.pos >= s.end {
		if err := s.refill(); err != nil {
			return 0, err
		}
	}
	b := s.buf[s.pos]
	s.pos++
	return b, nil
}

func (s *scanner) unreadByte() {
	if s.pos > 0 {
		s.pos--
	}
}

func (s *scanner) skipBOM() {
	if s.pos >= s.end {
		if err := s.refill(); err != nil {
			return
		}
	}
	if s.end-s.pos >= 3 && s.buf[s.pos] == 0xEF && s.buf[s.pos+1] == 0xBB && s.buf[s.pos+2] == 0xBF {
		s.pos += 3
	}
}

// nextNonWS skips JSON whitespace directly in the L1-resident slice and returns the next byte.
// Split into a tiny inlineable fast path for non-whitespace bytes (the 98% case in compact Kineto JSON).
func (s *scanner) nextNonWS() (byte, error) {
	if s.pos < s.end {
		b := s.buf[s.pos]
		if b > ' ' {
			s.pos++
			return b, nil
		}
	}
	return s.nextNonWSSlow()
}

func (s *scanner) nextNonWSSlow() (byte, error) {
	for {
		buf := s.buf
		pos := s.pos
		end := s.end
		for pos < end {
			b := buf[pos]
			pos++
			if b > ' ' || (b != ' ' && b != '\t' && b != '\n' && b != '\r') {
				s.pos = pos
				return b, nil
			}
		}
		s.pos = pos
		if err := s.refill(); err != nil {
			return 0, err
		}
	}
}

// peekNonWS skips whitespace and returns the next byte without consuming it.
func (s *scanner) peekNonWS() (byte, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return 0, err
	}
	s.pos--
	return b, nil
}

func (s *scanner) expectByte(want byte) error {
	b, err := s.nextNonWS()
	if err != nil {
		return err
	}
	if b != want {
		return fmt.Errorf("%w: expected %q, got %q", errSyntax, want, b)
	}
	return nil
}

// readString expects a leading '"' and returns the unescaped UTF-8 bytes.
// For unescaped strings residing inside the current buffer chunk, this returns a zero-copy
// sub-slice of s.buf (do not retain across subsequent scanner reads without interning/copying).
func (s *scanner) readString(dst []byte) ([]byte, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return dst[:0], err
	}
	if b != '"' {
		return dst[:0], fmt.Errorf("%w: expected string '\"', got %q", errSyntax, b)
	}
	return s.readStringBody(dst[:0])
}

// readOptionalString reads a JSON string if present, or gracefully skips non-string JSON values
// (such as null, numbers, bools, arrays, or objects) returning ok=false without failing.
func (s *scanner) readOptionalString(dst []byte) ([]byte, bool, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return dst[:0], false, err
	}
	if b == '"' {
		val, err := s.readStringBody(dst[:0])
		if err != nil {
			return dst[:0], false, err
		}
		return val, true, nil
	}
	if err := s.skipValueStartingWith(b); err != nil {
		return dst[:0], false, err
	}
	return dst[:0], false, nil
}

func (s *scanner) readStringBody(dst []byte) ([]byte, error) {
	// Zero-copy fast path: scan directly in s.buf until '"', '\\', or control char.
	buf := s.buf
	start := s.pos
	pos := start
	end := s.end
	for pos < end {
		c := buf[pos]
		if c == '"' {
			if pos-start > s.maxStringBytes {
				return dst[:0], fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, s.maxStringBytes)
			}
			s.pos = pos + 1
			return buf[start:pos], nil
		}
		if c == '\\' || c < 0x20 {
			if pos-start > s.maxStringBytes {
				return dst[:0], fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, s.maxStringBytes)
			}
			// Copy prefix so far into dst and fall through to slow escape loop.
			dst = append(dst, buf[start:pos]...)
			s.pos = pos
			return s.readStringBodySlow(dst)
		}
		pos++
	}
	// String crosses buffer boundary: copy prefix into dst and continue in slow loop.
	if end-start > s.maxStringBytes {
		return dst[:0], fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, s.maxStringBytes)
	}
	dst = append(dst, buf[start:end]...)
	s.pos = end
	return s.readStringBodySlow(dst)
}

func appendSimpleEscape(dst []byte, esc byte) ([]byte, error) {
	switch esc {
	case '"', '\\', '/':
		return append(dst, esc), nil
	case 'b':
		return append(dst, '\b'), nil
	case 'f':
		return append(dst, '\f'), nil
	case 'n':
		return append(dst, '\n'), nil
	case 'r':
		return append(dst, '\r'), nil
	case 't':
		return append(dst, '\t'), nil
	default:
		return dst, fmt.Errorf("%w: invalid escape \\%c", errSyntax, esc)
	}
}

func (s *scanner) readStringBodySlow(dst []byte) ([]byte, error) {
	maxLen := s.maxStringBytes
	for {
		if s.pos >= s.end {
			if err := s.refill(); err != nil {
				return dst, err
			}
		}
		// Copy contiguous plain chunk in current buffer.
		buf := s.buf
		start := s.pos
		pos := start
		end := s.end
		for pos < end {
			c := buf[pos]
			if c == '"' {
				if len(dst)+(pos-start) > maxLen {
					return dst, fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, maxLen)
				}
				dst = append(dst, buf[start:pos]...)
				s.pos = pos + 1
				return dst, nil
			}
			if c == '\\' || c < 0x20 {
				break
			}
			pos++
		}
		if pos > start {
			if len(dst)+(pos-start) > maxLen {
				return dst, fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, maxLen)
			}
			dst = append(dst, buf[start:pos]...)
			s.pos = pos
		}
		if pos >= end {
			continue
		}
		b := buf[pos]
		s.pos = pos + 1
		if b == '\\' {
			esc, err := s.readByte()
			if err != nil {
				return dst, err
			}
			if esc != 'u' {
				dst, err = appendSimpleEscape(dst, esc)
				if err != nil {
					return dst, err
				}
				if len(dst) > maxLen {
					return dst, fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, maxLen)
				}
				continue
			}

			r1, err := s.readHex4()
			if err != nil {
				return dst, err
			}
			// Handle UTF-16 surrogates cleanly without double unreadByte across buffer boundaries
			// and without swallowing non-surrogate runes or valid pairs following a lone high surrogate.
			for {
				if r1 >= 0xD800 && r1 <= 0xDBFF {
					b1, err1 := s.readByte()
					if err1 != nil {
						dst = utf8.AppendRune(dst, utf8.RuneError)
						return dst, err1
					}
					if b1 != '\\' {
						dst = utf8.AppendRune(dst, utf8.RuneError)
						// Single unreadByte is always safe because readByte just succeeded (s.pos >= 1).
						s.unreadByte()
						break
					}
					b2, err2 := s.readByte()
					if err2 != nil {
						dst = utf8.AppendRune(dst, utf8.RuneError)
						return dst, err2
					}
					if b2 == 'u' {
						r2, err := s.readHex4()
						if err != nil {
							return dst, err
						}
						if r2 >= 0xDC00 && r2 <= 0xDFFF {
							dst = utf8.AppendRune(dst, utf16.DecodeRune(r1, r2))
							break
						}
						// r1 was a lone high surrogate; emit RuneError and re-evaluate r2.
						dst = utf8.AppendRune(dst, utf8.RuneError)
						r1 = r2
						if len(dst) > maxLen {
							return dst, fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, maxLen)
						}
						continue
					}
					// b1 was '\\' and b2 != 'u': emit RuneError for lone high surrogate and
					// handle b2 escape directly in place (never double-unreading across a refill).
					dst = utf8.AppendRune(dst, utf8.RuneError)
					dst, err = appendSimpleEscape(dst, b2)
					if err != nil {
						return dst, err
					}
					break
				}
				if r1 >= 0xDC00 && r1 <= 0xDFFF {
					// Lone low surrogate.
					dst = utf8.AppendRune(dst, utf8.RuneError)
				} else {
					dst = utf8.AppendRune(dst, r1)
				}
				break
			}
			if len(dst) > maxLen {
				return dst, fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, maxLen)
			}
			continue
		}
		return dst, fmt.Errorf("%w: control char 0x%02x in string", errSyntax, b)
	}
}

func (s *scanner) readHex4() (rune, error) {
	var r rune
	for i := 0; i < 4; i++ {
		b, err := s.readByte()
		if err != nil {
			return 0, err
		}
		var v rune
		switch {
		case b >= '0' && b <= '9':
			v = rune(b - '0')
		case b >= 'a' && b <= 'f':
			v = rune(b-'a') + 10
		case b >= 'A' && b <= 'F':
			v = rune(b-'A') + 10
		default:
			return 0, fmt.Errorf("%w: invalid hex digit %q", errSyntax, b)
		}
		r = (r << 4) | v
	}
	return r, nil
}

// readNumberToken reads a JSON number starting with firstByte (already consumed).
func (s *scanner) readNumberToken(firstByte byte) ([]byte, error) {
	maxNum := s.maxNumberBytes
	// Zero-copy fast path when the token lies completely within s.buf.
	if s.pos > 0 && s.pos < s.end {
		start := s.pos - 1
		pos := s.pos
		end := s.end
		buf := s.buf
		for pos < end {
			b := buf[pos]
			if (b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E' || b == '+' || b == '-' {
				pos++
				if pos-start > maxNum {
					return nil, fmt.Errorf("%w: number token exceeds max length of %d bytes", errLimitExceeded, maxNum)
				}
				continue
			}
			s.pos = pos
			return buf[start:pos], nil
		}
		// Hit end of buffer chunk: copy prefix into s.numBuf and refill.
		if end-start > maxNum {
			return nil, fmt.Errorf("%w: number token exceeds max length of %d bytes", errLimitExceeded, maxNum)
		}
		s.numBuf = append(s.numBuf[:0], buf[start:end]...)
		s.pos = end
	} else {
		s.numBuf = append(s.numBuf[:0], firstByte)
	}

	for {
		b, err := s.readByte()
		if err != nil {
			if err == io.EOF {
				return s.numBuf, nil
			}
			return s.numBuf, err
		}
		if (b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E' || b == '+' || b == '-' {
			if len(s.numBuf) >= maxNum {
				return nil, fmt.Errorf("%w: number token exceeds max length of %d bytes", errLimitExceeded, maxNum)
			}
			s.numBuf = append(s.numBuf, b)
			continue
		}
		s.unreadByte()
		return s.numBuf, nil
	}
}

func (s *scanner) readFloat64() (float64, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return 0, err
	}
	if b == '"' {
		buf, err := s.readStringBody(s.numBuf[:0])
		if err != nil {
			return 0, err
		}
		return parseFastFloat(buf)
	}
	if b == 'n' {
		return 0, s.expectLiteral("ull")
	}
	if b != '-' && (b < '0' || b > '9') {
		return 0, fmt.Errorf("%w: expected number, got %q", errSyntax, b)
	}
	buf, err := s.readNumberToken(b)
	if err != nil {
		return 0, err
	}
	return parseFastFloat(buf)
}

// readOptionalFloat64 reads a numeric float64 value or gracefully skips non-numeric JSON values.
func (s *scanner) readOptionalFloat64() (float64, bool, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return 0, false, err
	}
	if b == '-' || (b >= '0' && b <= '9') {
		buf, err := s.readNumberToken(b)
		if err != nil {
			return 0, false, err
		}
		v, perr := parseFastFloat(buf)
		if perr != nil {
			return 0, false, nil
		}
		return v, true, nil
	}
	if b == '"' {
		buf, err := s.readStringBody(s.numBuf[:0])
		if err != nil {
			return 0, false, err
		}
		v, perr := parseFastFloat(buf)
		if perr != nil {
			return 0, false, nil
		}
		return v, true, nil
	}
	if err := s.skipValueStartingWith(b); err != nil {
		return 0, false, err
	}
	return 0, false, nil
}

func (s *scanner) readInt64() (int64, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return 0, err
	}
	if b == '"' {
		buf, err := s.readStringBody(s.numBuf[:0])
		if err != nil {
			return 0, err
		}
		return parseFastInt(buf)
	}
	if b == 'n' {
		return 0, s.expectLiteral("ull")
	}
	if b != '-' && (b < '0' || b > '9') {
		return 0, fmt.Errorf("%w: expected integer, got %q", errSyntax, b)
	}
	buf, err := s.readNumberToken(b)
	if err != nil {
		return 0, err
	}
	return parseFastInt(buf)
}

// readOptionalInt64 reads an int64 value (numeric or numeric string) or gracefully skips
// unexpected JSON types (e.g., "stream":"default", "device":"cpu", null, bool, array, object)
// without aborting the trace. Returns (val, ok, err) where ok=false indicates a skipped mismatch.
func (s *scanner) readOptionalInt64() (int64, bool, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return 0, false, err
	}
	if b == '-' || (b >= '0' && b <= '9') {
		buf, err := s.readNumberToken(b)
		if err != nil {
			return 0, false, err
		}
		v, perr := parseFastInt(buf)
		if perr != nil {
			return 0, false, nil
		}
		return v, true, nil
	}
	if b == '"' {
		buf, err := s.readStringBody(s.numBuf[:0])
		if err != nil {
			return 0, false, err
		}
		v, perr := parseFastInt(buf)
		if perr != nil {
			return 0, false, nil
		}
		return v, true, nil
	}
	if err := s.skipValueStartingWith(b); err != nil {
		return 0, false, err
	}
	return 0, false, nil
}

func (s *scanner) readIDValue(strIDs map[string]int64, nextSynth *int64) (int64, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return 0, err
	}
	if b == '"' {
		buf, err := s.readStringBody(s.strBuf[:0])
		if err != nil {
			return 0, err
		}
		if v, err := parseFastInt(buf); err == nil {
			return v, nil
		}
		if id, ok := strIDs[string(buf)]; ok {
			return id, nil
		}
		*nextSynth--
		id := *nextSynth
		strIDs[string(buf)] = id
		return id, nil
	}
	if b == 'n' {
		return 0, s.expectLiteral("ull")
	}
	if b != '-' && (b < '0' || b > '9') {
		// Gracefully skip unexpected non-scalar ID types.
		if err := s.skipValueStartingWith(b); err != nil {
			return 0, err
		}
		return 0, nil
	}
	buf, err := s.readNumberToken(b)
	if err != nil {
		return 0, err
	}
	if v, perr := parseFastInt(buf); perr == nil {
		return v, nil
	}
	// Support unsigned 64-bit numeric pthread/Windows thread IDs > math.MaxInt64.
	if u, uerr := strconv.ParseUint(string(buf), 10, 64); uerr == nil {
		return int64(u), nil
	}
	if id, ok := strIDs[string(buf)]; ok {
		return id, nil
	}
	*nextSynth--
	id := *nextSynth
	strIDs[string(buf)] = id
	return id, nil
}

func (s *scanner) readInt32Triple() ([3]int32, bool, error) {
	var out [3]int32
	b, err := s.nextNonWS()
	if err != nil {
		return out, false, err
	}
	if b != '[' {
		if err := s.skipValueStartingWith(b); err != nil {
			return out, false, err
		}
		return out, false, nil
	}
	next, err := s.peekNonWS()
	if err != nil {
		return out, false, err
	}
	if next == ']' {
		s.pos++
		return out, true, nil
	}
	idx := 0
	allOK := true
	for {
		if idx < 3 {
			v, ok, err := s.readOptionalInt64()
			if err != nil {
				return out, false, err
			}
			if ok {
				out[idx] = int32(v)
			} else {
				allOK = false
			}
		} else {
			if err := s.skipValue(); err != nil {
				return out, false, err
			}
		}
		idx++
		sep, err := s.nextNonWS()
		if err != nil {
			return out, false, err
		}
		if sep == ']' {
			return out, allOK && idx > 0, nil
		}
		if sep != ',' {
			return out, false, fmt.Errorf("%w: expected ',' or ']' in int triple, got %q", errSyntax, sep)
		}
	}
}

func (s *scanner) readCompactJSON(dst []byte, maxLen int) ([]byte, error) {
	b, err := s.nextNonWS()
	if err != nil {
		return dst[:0], err
	}
	return s.captureValue(dst[:0], b, maxLen, 0)
}

func (s *scanner) captureValue(dst []byte, first byte, maxLen int, depth int) ([]byte, error) {
	if depth > maxNestDepth {
		return dst, errMaxDepth
	}
	appendLimited := func(p []byte, c byte) []byte {
		if len(p) < maxLen {
			return append(p, c)
		}
		return p
	}
	switch first {
	case '"':
		dst = appendLimited(dst, '"')
		nBytes := 0
		for {
			b, err := s.readByte()
			if err != nil {
				return dst, err
			}
			nBytes++
			if nBytes > s.maxStringBytes {
				return dst, fmt.Errorf("%w: string exceeds max length of %d bytes", errLimitExceeded, s.maxStringBytes)
			}
			if b == '\\' {
				esc, err := s.readByte()
				if err != nil {
					return dst, err
				}
				nBytes++
				dst = appendLimited(dst, '\\')
				dst = appendLimited(dst, esc)
				continue
			}
			dst = appendLimited(dst, b)
			if b == '"' {
				return dst, nil
			}
		}
	case '[':
		dst = appendLimited(dst, '[')
		next, err := s.peekNonWS()
		if err != nil {
			return dst, err
		}
		if next == ']' {
			s.pos++
			dst = appendLimited(dst, ']')
			return dst, nil
		}
		for {
			elem, err := s.nextNonWS()
			if err != nil {
				return dst, err
			}
			dst, err = s.captureValue(dst, elem, maxLen, depth+1)
			if err != nil {
				return dst, err
			}
			sep, err := s.nextNonWS()
			if err != nil {
				return dst, err
			}
			if sep == ']' {
				dst = appendLimited(dst, ']')
				return dst, nil
			}
			if sep != ',' {
				return dst, fmt.Errorf("%w: expected ',' or ']', got %q", errSyntax, sep)
			}
			dst = appendLimited(dst, ',')
		}
	case '{':
		dst = appendLimited(dst, '{')
		next, err := s.peekNonWS()
		if err != nil {
			return dst, err
		}
		if next == '}' {
			s.pos++
			dst = appendLimited(dst, '}')
			return dst, nil
		}
		for {
			k, err := s.nextNonWS()
			if err != nil {
				return dst, err
			}
			if k != '"' {
				return dst, fmt.Errorf("%w: expected object key, got %q", errSyntax, k)
			}
			dst, err = s.captureValue(dst, '"', maxLen, depth+1)
			if err != nil {
				return dst, err
			}
			if err := s.expectByte(':'); err != nil {
				return dst, err
			}
			dst = appendLimited(dst, ':')
			v, err := s.nextNonWS()
			if err != nil {
				return dst, err
			}
			dst, err = s.captureValue(dst, v, maxLen, depth+1)
			if err != nil {
				return dst, err
			}
			sep, err := s.nextNonWS()
			if err != nil {
				return dst, err
			}
			if sep == '}' {
				dst = appendLimited(dst, '}')
				return dst, nil
			}
			if sep != ',' {
				return dst, fmt.Errorf("%w: expected ',' or '}', got %q", errSyntax, sep)
			}
			dst = appendLimited(dst, ',')
		}
	case 't':
		if err := s.expectLiteral("rue"); err != nil {
			return dst, err
		}
		for _, c := range []byte("true") {
			dst = appendLimited(dst, c)
		}
		return dst, nil
	case 'f':
		if err := s.expectLiteral("alse"); err != nil {
			return dst, err
		}
		for _, c := range []byte("false") {
			dst = appendLimited(dst, c)
		}
		return dst, nil
	case 'n':
		if err := s.expectLiteral("ull"); err != nil {
			return dst, err
		}
		for _, c := range []byte("null") {
			dst = appendLimited(dst, c)
		}
		return dst, nil
	default:
		if first == '-' || (first >= '0' && first <= '9') {
			buf, err := s.readNumberToken(first)
			if err != nil {
				return dst, err
			}
			for _, c := range buf {
				dst = appendLimited(dst, c)
			}
			return dst, nil
		}
		return dst, fmt.Errorf("%w: unexpected value byte %q", errSyntax, first)
	}
}

func (s *scanner) skipValue() error {
	b, err := s.nextNonWS()
	if err != nil {
		return err
	}
	return s.skipValueStartingWith(b)
}

func (s *scanner) skipValueStartingWith(first byte) error {
	s.depth++
	if s.depth > maxNestDepth {
		s.depth--
		return errMaxDepth
	}
	defer func() { s.depth-- }()

	switch first {
	case '"':
		return s.skipStringBody()
	case '{':
		next, err := s.peekNonWS()
		if err != nil {
			return err
		}
		if next == '}' {
			s.pos++
			return nil
		}
		for {
			k, err := s.nextNonWS()
			if err != nil {
				return err
			}
			if k != '"' {
				return fmt.Errorf("%w: expected key '\"', got %q", errSyntax, k)
			}
			if err := s.skipStringBody(); err != nil {
				return err
			}
			if err := s.expectByte(':'); err != nil {
				return err
			}
			if err := s.skipValue(); err != nil {
				return err
			}
			sep, err := s.nextNonWS()
			if err != nil {
				return err
			}
			if sep == '}' {
				return nil
			}
			if sep != ',' {
				return fmt.Errorf("%w: expected ',' or '}', got %q", errSyntax, sep)
			}
		}
	case '[':
		next, err := s.peekNonWS()
		if err != nil {
			return err
		}
		if next == ']' {
			s.pos++
			return nil
		}
		for {
			if err := s.skipValue(); err != nil {
				return err
			}
			sep, err := s.nextNonWS()
			if err != nil {
				return err
			}
			if sep == ']' {
				return nil
			}
			if sep != ',' {
				return fmt.Errorf("%w: expected ',' or ']', got %q", errSyntax, sep)
			}
		}
	case 't':
		return s.expectLiteral("rue")
	case 'f':
		return s.expectLiteral("alse")
	case 'n':
		return s.expectLiteral("ull")
	default:
		if first == '-' || (first >= '0' && first <= '9') {
			_, err := s.readNumberToken(first)
			return err
		}
		return fmt.Errorf("%w: unexpected byte %q", errSyntax, first)
	}
}

func (s *scanner) skipStringBody() error {
	skipped := 0
	maxLen := s.maxStringBytes
	for {
		buf := s.buf
		pos := s.pos
		end := s.end
		start := pos
		for pos < end {
			b := buf[pos]
			pos++
			if b == '"' {
				if skipped+(pos-start-1) > maxLen {
					return fmt.Errorf("%w: skipped string exceeds max length of %d bytes", errLimitExceeded, maxLen)
				}
				s.pos = pos
				return nil
			}
			if b == '\\' {
				skipped += pos - start
				s.pos = pos
				if _, err := s.readByte(); err != nil {
					return err
				}
				skipped++
				if skipped > maxLen {
					return fmt.Errorf("%w: skipped string exceeds max length of %d bytes", errLimitExceeded, maxLen)
				}
				pos = s.pos
				start = pos
				end = s.end
			}
		}
		skipped += pos - start
		if skipped > maxLen {
			return fmt.Errorf("%w: skipped string exceeds max length of %d bytes", errLimitExceeded, maxLen)
		}
		s.pos = pos
		if err := s.refill(); err != nil {
			return err
		}
	}
}

func (s *scanner) expectLiteral(rest string) error {
	for i := 0; i < len(rest); i++ {
		b, err := s.readByte()
		if err != nil {
			return err
		}
		if b != rest[i] {
			return fmt.Errorf("%w: expected %q, got %q", errSyntax, rest[i], b)
		}
	}
	return nil
}

func parseFastInt(b []byte) (int64, error) {
	if len(b) == 0 {
		return 0, errSyntax
	}
	neg := false
	i := 0
	if b[0] == '-' {
		neg = true
		i = 1
		if len(b) == 1 {
			return 0, errSyntax
		}
	}
	var n uint64
	fast := true
	hasFloatChar := false
	for ; i < len(b); i++ {
		c := b[i]
		if c < '0' || c > '9' {
			fast = false
			if c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-' {
				hasFloatChar = true
			}
			break
		}
		if n > (math.MaxInt64-9)/10 {
			fast = false
			break
		}
		n = n*10 + uint64(c-'0')
	}
	if fast {
		if neg {
			return -int64(n), nil
		}
		return int64(n), nil
	}
	// Try exact 64-bit signed integer parsing FIRST so values near math.MaxInt64 / math.MinInt64
	// never lose precision or collide via float64 rounding.
	// When no float characters (., e, E, +) are present, reject out-of-range integers immediately
	// instead of falling through to float64 (which would silently clamp MinInt64-1 to MinInt64).
	if !hasFloatChar {
		v, err := strconv.ParseInt(string(b), 10, 64)
		if err != nil {
			return 0, errSyntax
		}
		return v, nil
	}
	f, err := strconv.ParseFloat(string(b), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, errSyntax
	}
	// Reject floats outside the exact signed 64-bit integer range (note: float64(math.MaxInt64)
	// rounds up to 2^63 == 9223372036854775808.0, which is strictly out of int64 range).
	if f < -9223372036854775808.0 || f >= 9223372036854775808.0 {
		return 0, errSyntax
	}
	return int64(f), nil
}

func parseFastFloat(b []byte) (float64, error) {
	if len(b) == 0 {
		return 0, errSyntax
	}
	neg := false
	i := 0
	if b[0] == '-' {
		neg = true
		i = 1
		if i >= len(b) {
			return 0, errSyntax
		}
	}
	var mant uint64
	digits := 0
	fracDigits := 0
	seenDot := false
	fast := true
	for ; i < len(b); i++ {
		c := b[i]
		if c >= '0' && c <= '9' {
			digits++
			if digits > 15 {
				fast = false
				break
			}
			mant = mant*10 + uint64(c-'0')
			if seenDot {
				fracDigits++
			}
		} else if c == '.' && !seenDot {
			seenDot = true
		} else {
			fast = false
			break
		}
	}
	if fast && digits > 0 && fracDigits <= 12 {
		v := float64(mant) / pow10Table[fracDigits]
		if neg {
			v = -v
		}
		return v, nil
	}
	f, err := strconv.ParseFloat(string(b), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, errSyntax
	}
	return f, nil
}

var pow10Table = [13]float64{
	1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12,
}
