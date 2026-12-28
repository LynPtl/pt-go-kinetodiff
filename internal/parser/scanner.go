package parser

import (
	"bufio"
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
	errSyntax     = errors.New("json syntax error")
	errMaxDepth   = errors.New("json nesting depth exceeded")
	errUnexpected = errors.New("unexpected token")
)

type countingReader struct {
	r io.Reader
	n int64
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}

// scanner is a zero-allocation streaming JSON token reader over bufio.Reader.
type scanner struct {
	br       *bufio.Reader
	numBuf   []byte
	keyBuf   []byte
	strBuf   []byte
	shapeBuf []byte
	depth    int
}

func newScanner(br *bufio.Reader) *scanner {
	return &scanner{
		br:       br,
		numBuf:   make([]byte, 0, 64),
		keyBuf:   make([]byte, 0, 64),
		strBuf:   make([]byte, 0, 256),
		shapeBuf: make([]byte, 0, 256),
	}
}

// skipBOM consumes a UTF-8 BOM if present at the start of the stream.
func (s *scanner) skipBOM() {
	b, err := s.br.Peek(3)
	if err == nil && len(b) == 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF {
		_, _ = s.br.Discard(3)
	}
}

// nextNonWS consumes whitespace and returns the next byte (already consumed).
func (s *scanner) nextNonWS() (byte, error) {
	for {
		b, err := s.br.ReadByte()
		if err != nil {
			return 0, err
		}
		if b != ' ' && b != '\t' && b != '\n' && b != '\r' {
			return b, nil
		}
	}
}

// peekNonWS consumes whitespace and peeks the next non-whitespace byte without consuming it.
func (s *scanner) peekNonWS() (byte, error) {
	for {
		b, err := s.br.ReadByte()
		if err != nil {
			return 0, err
		}
		if b != ' ' && b != '\t' && b != '\n' && b != '\r' {
			_ = s.br.UnreadByte()
			return b, nil
		}
	}
}

// expectByte skips whitespace and verifies the next byte equals want.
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

// readString expects a leading '"' and reads the unescaped UTF-8 bytes into dst[:0].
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

// readStringBody reads the body of a JSON string after the opening '"' has been consumed.
func (s *scanner) readStringBody(dst []byte) ([]byte, error) {
	for {
		b, err := s.br.ReadByte()
		if err != nil {
			return dst, err
		}
		if b == '"' {
			return dst, nil
		}
		if b == '\\' {
			esc, err := s.br.ReadByte()
			if err != nil {
				return dst, err
			}
			switch esc {
			case '"', '\\', '/':
				dst = append(dst, esc)
			case 'b':
				dst = append(dst, '\b')
			case 'f':
				dst = append(dst, '\f')
			case 'n':
				dst = append(dst, '\n')
			case 'r':
				dst = append(dst, '\r')
			case 't':
				dst = append(dst, '\t')
			case 'u':
				r1, err := s.readHex4()
				if err != nil {
					return dst, err
				}
				if utf16.IsSurrogate(r1) {
					// Check for a trailing \uXXXX low surrogate.
					peek, perr := s.br.Peek(2)
					if perr == nil && len(peek) == 2 && peek[0] == '\\' && peek[1] == 'u' {
						_, _ = s.br.Discard(2)
						r2, err := s.readHex4()
						if err != nil {
							return dst, err
						}
						r1 = utf16.DecodeRune(r1, r2)
					} else {
						r1 = utf8.RuneError
					}
				}
				dst = utf8.AppendRune(dst, r1)
			default:
				return dst, fmt.Errorf("%w: invalid escape \\%c", errSyntax, esc)
			}
			continue
		}
		if b < 0x20 {
			return dst, fmt.Errorf("%w: control char 0x%02x in string", errSyntax, b)
		}
		dst = append(dst, b)
	}
}

func (s *scanner) readHex4() (rune, error) {
	var r rune
	for i := 0; i < 4; i++ {
		b, err := s.br.ReadByte()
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

// readNumberToken reads a JSON number starting with firstByte (already consumed) into s.numBuf.
func (s *scanner) readNumberToken(firstByte byte) ([]byte, error) {
	buf := append(s.numBuf[:0], firstByte)
	for {
		b, err := s.br.ReadByte()
		if err != nil {
			if err == io.EOF {
				s.numBuf = buf
				return buf, nil
			}
			return buf, err
		}
		if (b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E' || b == '+' || b == '-' {
			buf = append(buf, b)
			continue
		}
		_ = s.br.UnreadByte()
		s.numBuf = buf
		return buf, nil
	}
}

// readFloat64 reads a JSON number (or numeric string) as float64.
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
		s.numBuf = buf
		return parseFastFloat(buf)
	}
	if b == 'n' { // null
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

// readInt64 reads a JSON number (including integer floats like 100.0 or 1e3) as int64.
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
		s.numBuf = buf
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

// readIDValue parses pid or tid, which in Chrome traces may be int64 or string.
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
		s.strBuf = buf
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
		return 0, fmt.Errorf("%w: expected pid/tid, got %q", errSyntax, b)
	}
	buf, err := s.readNumberToken(b)
	if err != nil {
		return 0, err
	}
	return parseFastInt(buf)
}

// readInt32Triple parses a JSON array of up to 3 integers (e.g. grid/block) without allocating.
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
		_, _ = s.br.ReadByte()
		return out, true, nil
	}
	idx := 0
	for {
		if idx < 3 {
			v, err := s.readInt64()
			if err != nil {
				return out, false, err
			}
			out[idx] = int32(v)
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
			return out, true, nil
		}
		if sep != ',' {
			return out, false, fmt.Errorf("%w: expected ',' or ']' in int triple, got %q", errSyntax, sep)
		}
	}
}

// readCompactJSON reads any JSON value as a compact normalized byte sequence into dst[:0],
// truncating captured bytes beyond maxLen while still consuming the complete JSON value.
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
		for {
			b, err := s.br.ReadByte()
			if err != nil {
				return dst, err
			}
			if b == '\\' {
				esc, err := s.br.ReadByte()
				if err != nil {
					return dst, err
				}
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
			_, _ = s.br.ReadByte()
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
			_, _ = s.br.ReadByte()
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

// skipValue skips a complete JSON value with zero heap allocations.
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
			_, _ = s.br.ReadByte()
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
			_, _ = s.br.ReadByte()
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
	for {
		b, err := s.br.ReadByte()
		if err != nil {
			return err
		}
		if b == '"' {
			return nil
		}
		if b == '\\' {
			if _, err := s.br.ReadByte(); err != nil {
				return err
			}
		}
	}
}

func (s *scanner) expectLiteral(rest string) error {
	for i := 0; i < len(rest); i++ {
		b, err := s.br.ReadByte()
		if err != nil {
			return err
		}
		if b != rest[i] {
			return fmt.Errorf("%w: expected %q, got %q", errSyntax, rest[i], b)
		}
	}
	return nil
}

// parseFastInt parses an integer byte slice rapidly, falling back to float parsing for
// scientific notation or integer floats (e.g., "1.0e+03", "42.0").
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
	for ; i < len(b); i++ {
		c := b[i]
		if c < '0' || c > '9' {
			fast = false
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
	f, err := strconv.ParseFloat(string(b), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, errSyntax
	}
	return int64(f), nil
}

// parseFastFloat parses a float64 with a fast path for common Kineto decimal timestamps.
func parseFastFloat(b []byte) (float64, error) {
	if len(b) == 0 {
		return 0, errSyntax
	}
	// Fast path for simple non-scientific numbers with <= 15 total significant digits.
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
