package parser

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"

	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

const (
	// DefaultMaxDecompressedBytes caps decompressed trace stream size (4 GiB) to prevent gzip-bomb OOMs.
	DefaultMaxDecompressedBytes int64 = 4 << 30
	// DefaultMaxStringBytes caps any single JSON string token (16 MiB).
	DefaultMaxStringBytes int = 16 << 20
	// DefaultMaxNumberBytes caps any single JSON number token (1024 bytes).
	DefaultMaxNumberBytes int = 1024
	// maxFiniteTimestampUs bounds timestamps/durations so arithmetic (ts + dur, end - start) never overflows to +Inf.
	maxFiniteTimestampUs = 1e100
)

// ParseOptions configures safety limits for streaming trace parsing.
type ParseOptions struct {
	MaxDecompressedBytes int64 // <= 0 uses DefaultMaxDecompressedBytes (4 GiB)
	MaxStringBytes       int   // <= 0 uses DefaultMaxStringBytes (16 MiB)
	MaxNumberBytes       int   // <= 0 uses DefaultMaxNumberBytes (1024)
	MaxEvents            int64 // <= 0 means unlimited (bounded by MaxDecompressedBytes)
}

// DefaultParseOptions returns safe production defaults against gzip bombs and oversized tokens.
func DefaultParseOptions() ParseOptions {
	return ParseOptions{
		MaxDecompressedBytes: DefaultMaxDecompressedBytes,
		MaxStringBytes:       DefaultMaxStringBytes,
		MaxNumberBytes:       DefaultMaxNumberBytes,
	}
}

func normalizeParseOptions(opts ParseOptions) ParseOptions {
	if opts.MaxDecompressedBytes <= 0 {
		opts.MaxDecompressedBytes = DefaultMaxDecompressedBytes
	}
	if opts.MaxStringBytes <= 0 {
		opts.MaxStringBytes = DefaultMaxStringBytes
	}
	if opts.MaxNumberBytes <= 0 {
		opts.MaxNumberBytes = DefaultMaxNumberBytes
	}
	return opts
}

// boundedReader stops reading with errLimitExceeded if the underlying stream exceeds limit bytes.
type boundedReader struct {
	r     io.Reader
	limit int64
	read  int64
}

func (b *boundedReader) Read(p []byte) (int, error) {
	if b.read >= b.limit {
		// Probe 1 byte to distinguish exact-limit EOF from overflow.
		var probe [1]byte
		n, err := b.r.Read(probe[:])
		if n > 0 {
			return 0, fmt.Errorf("%w: trace stream exceeded max size of %d bytes", errLimitExceeded, b.limit)
		}
		if err != nil {
			return 0, err
		}
		return 0, nil
	}
	rem := b.limit - b.read
	if int64(len(p)) > rem {
		p = p[:rem]
	}
	n, err := b.r.Read(p)
	b.read += int64(n)
	return n, err
}

type classCacheEntry struct {
	kind   trace.EventKind
	kclass trace.KernelClass
	isSync bool
}

type streamParser struct {
	sc             *scanner
	tr             *trace.Trace
	opts           ParseOptions
	beRaw          map[trace.PIDTID][]trace.Event
	strIDs         map[string]int64
	nextSynthID    int64
	classCache     map[uint64]classCacheEntry
	lastTS         float64
	hasLastTS      bool
	typeMismatches int64
	nonFiniteEvs   int64
}

// ParseFile opens a Kineto trace (.json or .json.gz) and streams it into a compact Trace,
// using the file size to pre-size internal slices and avoid repeated reallocations.
func ParseFile(path string) (*trace.Trace, error) {
	return ParseFileWithOptions(path, DefaultParseOptions())
}

// ParseFileWithOptions opens a Kineto trace (.json or .json.gz) with explicit ParseOptions.
func ParseFileWithOptions(path string, opts ParseOptions) (*trace.Trace, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open trace %q: %w", path, err)
	}
	defer f.Close()
	var sizeHint int64
	if fi, serr := f.Stat(); serr == nil {
		sizeHint = fi.Size()
	}
	tr, err := ParseReaderWithOptions(f, sizeHint, opts)
	if err != nil {
		return nil, fmt.Errorf("parse trace %q: %w", path, err)
	}
	if tr.TraceName == "" {
		tr.TraceName = path
	}
	return tr, nil
}

// ParseReader streams a Kineto trace from r, auto-detecting gzip compression via magic bytes.
func ParseReader(r io.Reader) (*trace.Trace, error) {
	return ParseReaderWithOptions(r, 0, DefaultParseOptions())
}

// ParseReaderWithSizeHint streams a Kineto trace from r using sizeHint (in bytes, 0 if unknown)
// to pre-allocate compact Event slices.
func ParseReaderWithSizeHint(r io.Reader, sizeHint int64) (*trace.Trace, error) {
	return ParseReaderWithOptions(r, sizeHint, DefaultParseOptions())
}

// ParseReaderWithOptions streams a Kineto trace from r with explicit safety limits and sizeHint.
func ParseReaderWithOptions(r io.Reader, sizeHint int64, opts ParseOptions) (*trace.Trace, error) {
	opts = normalizeParseOptions(opts)
	br := bufio.NewReaderSize(r, 4096)

	isGzip := false
	if magic, err := br.Peek(2); err == nil && len(magic) == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
		isGzip = true
	}

	evCap, detailCap := estimateCapacities(sizeHint, isGzip, opts.MaxDecompressedBytes)
	tr := trace.NewTraceWithCapacity(evCap, detailCap)

	if isGzip {
		gz, err := gzip.NewReader(br)
		if err != nil {
			return nil, fmt.Errorf("open gzip stream: %w", err)
		}
		defer gz.Close()
		tr.Stats.Gzipped = true
		lr := &boundedReader{r: gz, limit: opts.MaxDecompressedBytes}
		return parseStream(lr, tr, opts)
	}

	lr := &boundedReader{r: br, limit: opts.MaxDecompressedBytes}
	return parseStream(lr, tr, opts)
}

func estimateCapacities(sizeHint int64, isGzip bool, maxDecompressedBytes int64) (int, int) {
	if sizeHint <= 0 {
		return 4096, 1024
	}
	estBytes := sizeHint
	if isGzip {
		// Real Kineto JSON compresses ~12-16x under gzip.
		estBytes = sizeHint * 14
	}
	if maxDecompressedBytes > 0 && estBytes > maxDecompressedBytes {
		estBytes = maxDecompressedBytes
	}
	// Typical Kineto complete event averages ~200-260 bytes in compact JSON;
	// sizing by /205 avoids a final slice doubling on large traces.
	evCap := int(estBytes / 205)
	if evCap < 4096 {
		evCap = 4096
	}
	if evCap > 2_000_000 {
		evCap = 2_000_000
	}
	detailCap := evCap / 3
	if detailCap < 1024 {
		detailCap = 1024
	}
	return evCap, detailCap
}

func parseStream(r io.Reader, tr *trace.Trace, opts ParseOptions) (*trace.Trace, error) {
	p := &streamParser{
		sc:         newScanner(r, opts.MaxStringBytes, opts.MaxNumberBytes),
		tr:         tr,
		opts:       opts,
		beRaw:      make(map[trace.PIDTID][]trace.Event, 16),
		strIDs:     make(map[string]int64, 16),
		classCache: make(map[uint64]classCacheEntry, 1024),
	}

	p.sc.skipBOM()
	first, err := p.sc.nextNonWS()
	if err != nil {
		return nil, fmt.Errorf("empty or unreadable trace: %w", err)
	}

	switch first {
	case '[':
		if err := p.parseEventArray(); err != nil && !tr.Stats.TruncatedTail {
			return nil, err
		}
	case '{':
		if err := p.parseRootObject(); err != nil && !tr.Stats.TruncatedTail {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("%w: trace must start with '{' or '[', got %q", errSyntax, first)
	}

	p.finalizeOpenBE()
	if p.typeMismatches > 0 {
		tr.Stats.Warnings = append(tr.Stats.Warnings,
			fmt.Sprintf("skipped %d event/args fields with unexpected JSON types", p.typeMismatches))
	}
	if p.nonFiniteEvs > 0 {
		tr.Stats.Warnings = append(tr.Stats.Warnings,
			fmt.Sprintf("skipped %d events with non-finite or overflowing timestamps/durations", p.nonFiniteEvs))
	}
	tr.Stats.BytesRead = p.sc.bytesRd
	return tr, nil
}

func isTruncationErr(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, errSyntax) || errors.Is(err, errMaxDepth) || errors.Is(err, errLimitExceeded) {
		return false
	}
	return errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF)
}

func (p *streamParser) parseRootObject() error {
	next, err := p.sc.peekNonWS()
	if err != nil {
		return p.handleTopLevelErr(err)
	}
	if next == '}' {
		p.sc.pos++
		return fmt.Errorf("%w: root JSON object is missing required \"traceEvents\" array", errSyntax)
	}

	hasTraceEvents := false

	for {
		keyBytes, err := p.sc.readString(p.sc.keyBuf)
		if err != nil {
			return p.handleTopLevelErr(err)
		}
		// Copy key before expectByte/value reads since readString may zero-copy into s.buf.
		key := string(keyBytes)
		if err := p.sc.expectByte(':'); err != nil {
			return p.handleTopLevelErr(err)
		}

		switch key {
		case "traceEvents":
			hasTraceEvents = true
			b, err := p.sc.nextNonWS()
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			if b != '[' {
				return fmt.Errorf("%w: traceEvents must be an array, got %q", errSyntax, b)
			}
			if err := p.parseEventArray(); err != nil {
				return err
			}
			if p.tr.Stats.TruncatedTail {
				return nil
			}
		case "deviceProperties":
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 1024*1024)
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			p.sc.shapeBuf = raw
			var props []trace.DeviceProperty
			if jerr := json.Unmarshal(raw, &props); jerr == nil {
				p.tr.DeviceProps = props
			}
		case "distributedInfo":
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 64*1024)
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			p.sc.shapeBuf = raw
			// Skip JSON null so "distributedInfo": null never masquerades as Rank 0.
			if string(raw) != "null" {
				var wire struct {
					Backend   string `json:"backend"`
					Rank      *int   `json:"rank"`
					WorldSize int    `json:"world_size"`
				}
				if jerr := json.Unmarshal(raw, &wire); jerr == nil {
					di := trace.DistributedInfo{
						Backend:   wire.Backend,
						Rank:      -1,
						WorldSize: wire.WorldSize,
						HasInfo:   true,
					}
					if wire.Rank != nil {
						di.Rank = *wire.Rank
						di.HasRank = true
					}
					p.tr.DistributedInfo = di
				}
			}
		case "schemaVersion":
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			if ok {
				p.tr.SchemaVersion = int(v)
			}
		case "baseTimeNanoseconds":
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			if ok {
				p.tr.BaseTimeNS = v
			}
		case "displayTimeUnit":
			val, ok, err := p.sc.readOptionalString(p.sc.strBuf)
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			if ok {
				p.tr.DisplayTimeUnit = string(val)
			}
		case "traceName":
			val, ok, err := p.sc.readOptionalString(p.sc.strBuf)
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			if ok {
				p.tr.TraceName = string(val)
			}
		default:
			if err := p.sc.skipValue(); err != nil {
				return p.handleTopLevelErr(err)
			}
		}

		sep, err := p.sc.nextNonWS()
		if err != nil {
			return p.handleTopLevelErr(err)
		}
		if sep == '}' {
			if !hasTraceEvents {
				return fmt.Errorf("%w: root JSON object is missing required \"traceEvents\" array", errSyntax)
			}
			return nil
		}
		if sep != ',' {
			return p.handleTopLevelErr(fmt.Errorf("%w: expected ',' or '}' in root object, got %q", errSyntax, sep))
		}
	}
}

func (p *streamParser) handleTopLevelErr(err error) error {
	if p.tr.Stats.RawEventsRead > 0 && isTruncationErr(err) {
		p.markTruncated(err)
		return nil
	}
	return err
}

func (p *streamParser) markTruncated(err error) {
	if p.tr.Stats.TruncatedTail {
		return
	}
	p.tr.Stats.TruncatedTail = true
	p.tr.Stats.Warnings = append(p.tr.Stats.Warnings,
		fmt.Sprintf("truncated trace tail recovered after %d raw events (%v)", p.tr.Stats.RawEventsRead, err))
}

func (p *streamParser) parseEventArray() error {
	next, err := p.sc.peekNonWS()
	if err != nil {
		return p.handleTopLevelErr(err)
	}
	if next == ']' {
		p.sc.pos++
		return nil
	}

	for {
		b, err := p.sc.nextNonWS()
		if err != nil {
			return p.handleTopLevelErr(err)
		}
		if b == ']' {
			// Tolerate trailing comma before closing bracket.
			return nil
		}
		if b != '{' {
			return fmt.Errorf("%w: expected event object '{', got %q", errSyntax, b)
		}

		if p.opts.MaxEvents > 0 && p.tr.Stats.RawEventsRead >= p.opts.MaxEvents {
			return fmt.Errorf("%w: trace exceeded max events limit of %d", errLimitExceeded, p.opts.MaxEvents)
		}

		if err := p.parseEventObject(); err != nil {
			if p.tr.Stats.RawEventsRead > 0 && isTruncationErr(err) {
				p.markTruncated(err)
				return nil
			}
			return err
		}

		sep, err := p.sc.nextNonWS()
		if err != nil {
			return p.handleTopLevelErr(err)
		}
		if sep == ']' {
			return nil
		}
		if sep != ',' {
			return fmt.Errorf("%w: expected ',' or ']', got %q", errSyntax, sep)
		}
	}
}

func (p *streamParser) parseEventObject() error {
	var (
		ev               trace.Event
		kd               trace.KernelDetail
		hasKernelDetail  bool
		hasMemAlloc      bool
		totalAllocated   int64
		totalReserved    int64
		deviceType       int32 = -1
		metaArgNameBytes []byte
		hasMetaArgName   bool
		flowID           int64
		hasFlowID        bool
	)

	next, err := p.sc.peekNonWS()
	if err != nil {
		return err
	}
	if next == '}' {
		p.sc.pos++
		return nil
	}

	for {
		keyBytes, err := p.sc.readString(p.sc.keyBuf)
		if err != nil {
			return err
		}
		// Dispatch on keyBytes before next read overwrites s.buf.
		kLen := len(keyBytes)
		var k0, k1 byte
		if kLen > 0 {
			k0 = keyBytes[0]
		}
		if kLen > 1 {
			k1 = keyBytes[1]
		}
		var fieldTag uint8
		switch kLen {
		case 2:
			if k0 == 't' && k1 == 's' {
				fieldTag = 4
			} else if k0 == 'p' && k1 == 'h' {
				fieldTag = 3
			} else if k0 == 'i' && k1 == 'd' {
				fieldTag = 9
			}
		case 3:
			if k0 == 'c' && string(keyBytes) == "cat" {
				fieldTag = 2
			} else if k0 == 'd' && string(keyBytes) == "dur" {
				fieldTag = 5
			} else if k0 == 'p' && string(keyBytes) == "pid" {
				fieldTag = 6
			} else if k0 == 't' && string(keyBytes) == "tid" {
				fieldTag = 7
			}
		case 4:
			if k0 == 'n' && string(keyBytes) == "name" {
				fieldTag = 1
			} else if k0 == 'a' && string(keyBytes) == "args" {
				fieldTag = 8
			}
		}
		if err := p.sc.expectByte(':'); err != nil {
			return err
		}

		switch fieldTag {
		case 1: // name
			val, ok, err := p.sc.readOptionalString(p.sc.strBuf)
			if err != nil {
				return err
			}
			if ok {
				ev.NameID = p.tr.Strings.InternBytes(val)
			} else {
				p.typeMismatches++
			}
		case 2: // cat
			val, ok, err := p.sc.readOptionalString(p.sc.strBuf)
			if err != nil {
				return err
			}
			if ok {
				ev.CatID = p.tr.Strings.InternBytes(val)
			} else {
				p.typeMismatches++
			}
		case 3: // ph
			val, ok, err := p.sc.readOptionalString(p.sc.strBuf)
			if err != nil {
				return err
			}
			if ok && len(val) > 0 {
				ev.Phase = trace.ParsePhase(val[0])
			} else if !ok {
				p.typeMismatches++
			}
		case 4: // ts
			v, ok, err := p.sc.readOptionalFloat64()
			if err != nil {
				return err
			}
			if ok {
				ev.TS = v
			} else {
				p.typeMismatches++
			}
		case 5: // dur
			v, ok, err := p.sc.readOptionalFloat64()
			if err != nil {
				return err
			}
			if ok {
				ev.Dur = v
			} else {
				p.typeMismatches++
			}
		case 6: // pid
			v, err := p.sc.readIDValue(p.strIDs, &p.nextSynthID)
			if err != nil {
				return err
			}
			ev.PID = v
		case 7: // tid
			v, err := p.sc.readIDValue(p.strIDs, &p.nextSynthID)
			if err != nil {
				return err
			}
			ev.TID = v
		case 8: // args
			err := p.parseArgsObject(&ev, &kd, &hasKernelDetail, &hasMemAlloc, &totalAllocated, &totalReserved, &deviceType, &metaArgNameBytes, &hasMetaArgName)
			if err != nil {
				return err
			}
		case 9: // id (used by ac2g flow events)
			v, err := p.sc.readIDValue(p.strIDs, &p.nextSynthID)
			if err != nil {
				return err
			}
			flowID = v
			hasFlowID = true
		default:
			if err := p.sc.skipValue(); err != nil {
				return err
			}
		}

		sep, err := p.sc.nextNonWS()
		if err != nil {
			return err
		}
		if sep == '}' {
			break
		}
		if sep != ',' {
			return fmt.Errorf("%w: expected ',' or '}' in event, got %q", errSyntax, sep)
		}
	}

	p.tr.Stats.RawEventsRead++

	// Handle metadata events (process_name, thread_name) regardless of key order ("args" before "ph").
	if ev.Phase == trace.PhaseMetadata {
		if hasMetaArgName {
			evName := p.tr.Strings.Get(ev.NameID)
			switch evName {
			case "process_name":
				p.tr.ProcessNames[ev.PID] = string(metaArgNameBytes)
			case "thread_name":
				p.tr.ThreadNames[trace.PIDTID{PID: ev.PID, TID: ev.TID}] = string(metaArgNameBytes)
			}
		}
		return nil
	}

	// Guard against non-finite or overflowing timestamps/durations (e.g. ts=1e308, dur=1e308 => +Inf).
	// A bounded range check simultaneously rejects NaN, +/-Inf, and values whose sum could overflow float64.
	if !(ev.TS >= -maxFiniteTimestampUs && ev.TS <= maxFiniteTimestampUs &&
		ev.Dur >= -maxFiniteTimestampUs && ev.Dur <= maxFiniteTimestampUs) {
		p.nonFiniteEvs++
		return nil
	}

	// Track out-of-order timestamps on timed events.
	if ev.TS > 0 {
		if p.hasLastTS && ev.TS < p.lastTS {
			p.tr.Stats.OutOfOrderTS++
		}
		p.lastTS = ev.TS
		p.hasLastTS = true
	}

	// Classify event using (CatID, NameID) cache to avoid repeated lowercase/substring scans.
	var isSync bool
	ev.Kind, ev.KernelClass, isSync = p.classifyCached(ev.Phase, ev.CatID, ev.NameID)
	if isSync {
		ev.Flags |= trace.FlagIsSync
	}

	// Handle PyTorch "[memory]" instant events into compact MemoryEvents slice.
	if ev.Kind == trace.KindMemory || hasMemAlloc {
		dev := ev.Device
		if !ev.HasDevice() {
			dev = -1
		}
		p.tr.MemoryEvents = append(p.tr.MemoryEvents, trace.MemoryEvent{
			TS:             ev.TS,
			PID:            ev.PID,
			TID:            ev.TID,
			Bytes:          ev.Bytes,
			TotalAllocated: totalAllocated,
			TotalReserved:  totalReserved,
			Device:         dev,
			DeviceType:     deviceType,
		})
		p.tr.Stats.MemoryEvents++
		return nil
	}

	// Attach KernelDetail if present.
	if hasKernelDetail {
		ev.DetailIdx = uint32(len(p.tr.KernelDetails))
		p.tr.KernelDetails = append(p.tr.KernelDetails, kd)
	}

	// Buffer B/E events per (PID, TID) so out-of-order B/E streams pair cleanly in timestamp order.
	switch ev.Phase {
	case trace.PhaseComplete:
		if ev.Dur < 0 {
			ev.Dur = 0
			p.tr.Stats.NegativeDurs++
		}
		p.tr.Events = append(p.tr.Events, ev)
		p.tr.Stats.CompleteEvents++
	case trace.PhaseBegin, trace.PhaseEnd:
		key := trace.PIDTID{PID: ev.PID, TID: ev.TID}
		p.beRaw[key] = append(p.beRaw[key], ev)
	case trace.PhaseInstant:
		p.tr.Events = append(p.tr.Events, ev)
	case trace.PhaseCounter:
		// Counters without memory fields are skipped to keep Events compact.
	case trace.PhaseFlowStart, trace.PhaseFlowEnd:
		if hasFlowID && (p.tr.Strings.Get(ev.CatID) == "ac2g" || p.tr.Strings.Get(ev.NameID) == "ac2g") {
			p.tr.Flows = append(p.tr.Flows, trace.FlowEvent{
				ID:    flowID,
				TS:    ev.TS,
				PID:   ev.PID,
				TID:   ev.TID,
				Phase: ev.Phase,
			})
		}
	default:
		// Flow step ('t') and unknown phases are skipped.
	}

	return nil
}

func (p *streamParser) parseArgsObject(
	ev *trace.Event,
	kd *trace.KernelDetail,
	hasKD *bool,
	hasMemAlloc *bool,
	totalAllocated *int64,
	totalReserved *int64,
	deviceType *int32,
	metaArgName *[]byte,
	hasMetaArgName *bool,
) error {
	b, err := p.sc.nextNonWS()
	if err != nil {
		return err
	}
	if b != '{' {
		return p.sc.skipValueStartingWith(b)
	}
	next, err := p.sc.peekNonWS()
	if err != nil {
		return err
	}
	if next == '}' {
		p.sc.pos++
		return nil
	}

	var inputDimsBuf [256]byte
	var inputDimsRaw []byte
	var inputTypeBuf [256]byte
	var inputTypeRaw []byte
	hasInputType := false

	for {
		keyBytes, err := p.sc.readString(p.sc.keyBuf)
		if err != nil {
			return err
		}
		// Classify arg key before reading ':' / value so zero-copy slice stays valid.
		var argTag uint8
		switch string(keyBytes) {
		case "correlation":
			argTag = 1
		case "External id":
			argTag = 2
		case "stream":
			argTag = 3
		case "device", "Device Id":
			argTag = 4
		case "Device Type":
			argTag = 5
		case "Bytes":
			argTag = 6
		case "Total Allocated":
			argTag = 7
		case "Total Reserved":
			argTag = 8
		case "grid":
			argTag = 9
		case "block":
			argTag = 10
		case "registers per thread":
			argTag = 11
		case "shared memory":
			argTag = 12
		case "Input Dims":
			argTag = 13
		case "Concrete Inputs":
			argTag = 14
		case "cbid":
			argTag = 15
		case "name":
			argTag = 16
		case "Input type":
			argTag = 17
		}
		if err := p.sc.expectByte(':'); err != nil {
			return err
		}

		switch argTag {
		case 1:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				ev.Correlation = v
				ev.Flags |= trace.FlagHasCorrelation
			} else {
				p.typeMismatches++
			}
		case 2:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				ev.ExternalID = v
				ev.Flags |= trace.FlagHasExternalID
			} else {
				p.typeMismatches++
			}
		case 3:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				ev.Stream = int32(v)
				ev.Flags |= trace.FlagHasStream
			} else {
				p.typeMismatches++
			}
		case 4:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				ev.Device = int32(v)
				ev.Flags |= trace.FlagHasDevice
			} else {
				p.typeMismatches++
			}
		case 5:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				*deviceType = int32(v)
			} else {
				p.typeMismatches++
			}
		case 6:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				ev.Bytes = v
				ev.Flags |= trace.FlagHasBytes
			} else {
				p.typeMismatches++
			}
		case 7:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				*totalAllocated = v
				*hasMemAlloc = true
			} else {
				p.typeMismatches++
			}
		case 8:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				*totalReserved = v
				*hasMemAlloc = true
			} else {
				p.typeMismatches++
			}
		case 9:
			triple, ok, err := p.sc.readInt32Triple()
			if err != nil {
				return err
			}
			if ok {
				kd.Grid = triple
				*hasKD = true
			}
		case 10:
			triple, ok, err := p.sc.readInt32Triple()
			if err != nil {
				return err
			}
			if ok {
				kd.Block = triple
				*hasKD = true
			}
		case 11:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				kd.RegistersPerThread = int32(v)
				*hasKD = true
			} else {
				p.typeMismatches++
			}
		case 12:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				kd.SharedMemory = int32(v)
				*hasKD = true
			} else {
				p.typeMismatches++
			}
		case 13:
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 256)
			if err != nil {
				return err
			}
			p.sc.shapeBuf = raw
			ev.InputDimsID = p.tr.Strings.InternBytes(raw)
			if len(raw) <= len(inputDimsBuf) {
				inputDimsRaw = append(inputDimsBuf[:0], raw...)
			} else {
				inputDimsRaw = append([]byte(nil), raw...)
			}
		case 14:
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 256)
			if err != nil {
				return err
			}
			p.sc.shapeBuf = raw
			ev.ConcreteInputsID = p.tr.Strings.InternBytes(raw)
		case 15:
			v, ok, err := p.sc.readOptionalInt64()
			if err != nil {
				return err
			}
			if ok {
				ev.CBID = int32(v)
				ev.Flags |= trace.FlagHasCBID
			} else {
				p.typeMismatches++
			}
		case 16:
			// Capture string args.name unconditionally (even when "args" precedes "ph":"M"
			// in sort_keys=True JSON). Non-string values are gracefully skipped.
			val, ok, err := p.sc.readOptionalString(p.sc.strBuf)
			if err != nil {
				return err
			}
			if ok && len(val) <= 256 {
				*metaArgName = append((*metaArgName)[:0], val...)
				*hasMetaArgName = true
			}
		case 17:
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 256)
			if err != nil {
				return err
			}
			p.sc.shapeBuf = raw
			if len(raw) <= len(inputTypeBuf) {
				inputTypeRaw = append(inputTypeBuf[:0], raw...)
			} else {
				inputTypeRaw = append([]byte(nil), raw...)
			}
			hasInputType = true
		default:
			if err := p.sc.skipValue(); err != nil {
				return err
			}
		}

		sep, err := p.sc.nextNonWS()
		if err != nil {
			return err
		}
		if sep == '}' {
			if hasInputType {
				ev.InputDtype = classifyInputTypeWithDims(inputTypeRaw, inputDimsRaw)
			}
			return nil
		}
		if sep != ',' {
			return fmt.Errorf("%w: expected ',' or '}' in args, got %q", errSyntax, sep)
		}
	}
}

func (p *streamParser) finalizeOpenBE() {
	if len(p.beRaw) == 0 {
		return
	}
	// Deterministic key ordering for reproducible output.
	keys := make([]trace.PIDTID, 0, len(p.beRaw))
	for k := range p.beRaw {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].PID != keys[j].PID {
			return keys[i].PID < keys[j].PID
		}
		return keys[i].TID < keys[j].TID
	})

	var unclosed int64
	for _, k := range keys {
		list := p.beRaw[k]
		// Sort stably by timestamp ascending; at identical timestamps place B before E.
		sort.SliceStable(list, func(i, j int) bool {
			if list[i].TS != list[j].TS {
				return list[i].TS < list[j].TS
			}
			if list[i].Phase != list[j].Phase {
				return list[i].Phase == trace.PhaseBegin
			}
			return false
		})

		stack := make([]trace.Event, 0, 16)
		for _, ev := range list {
			if ev.Phase == trace.PhaseBegin {
				stack = append(stack, ev)
				continue
			}
			// PhaseEnd
			if len(stack) == 0 {
				p.tr.Stats.UnmatchedEEvents++
				continue
			}
			matchIdx := -1
			if ev.NameID == 0 {
				matchIdx = len(stack) - 1
			} else {
				for i := len(stack) - 1; i >= 0; i-- {
					if stack[i].NameID == ev.NameID {
						matchIdx = i
						break
					}
				}
			}
			if matchIdx < 0 {
				// Never pop an unrelated outer frame on an unmatched named E event.
				p.tr.Stats.UnmatchedEEvents++
				continue
			}

			beginEv := stack[matchIdx]
			stack = append(stack[:matchIdx], stack[matchIdx+1:]...)

			dur := ev.TS - beginEv.TS
			if dur < 0 {
				dur = 0
				p.tr.Stats.NegativeDurs++
			}
			beginEv.Dur = dur
			beginEv.Phase = trace.PhaseComplete
			beginEv.Flags |= trace.FlagFromBE

			// Merge metadata from E event if absent on B.
			if !beginEv.HasCorrelation() && ev.HasCorrelation() {
				beginEv.Correlation = ev.Correlation
				beginEv.Flags |= trace.FlagHasCorrelation
			}
			if !beginEv.HasExternalID() && ev.HasExternalID() {
				beginEv.ExternalID = ev.ExternalID
				beginEv.Flags |= trace.FlagHasExternalID
			}
			if !beginEv.HasDevice() && ev.HasDevice() {
				beginEv.Device = ev.Device
				beginEv.Flags |= trace.FlagHasDevice
			}
			if !beginEv.HasStream() && ev.HasStream() {
				beginEv.Stream = ev.Stream
				beginEv.Flags |= trace.FlagHasStream
			}
			if !beginEv.HasBytes() && ev.HasBytes() {
				beginEv.Bytes = ev.Bytes
				beginEv.Flags |= trace.FlagHasBytes
			}
			if beginEv.DetailIdx == 0 && ev.DetailIdx != 0 {
				beginEv.DetailIdx = ev.DetailIdx
			}

			p.tr.Events = append(p.tr.Events, beginEv)
			p.tr.Stats.PairedBEEvents++
			p.tr.Stats.CompleteEvents++
		}
		unclosed += int64(len(stack))
	}

	if unclosed > 0 {
		p.tr.Stats.UnclosedBEvents = unclosed
		p.tr.Stats.Warnings = append(p.tr.Stats.Warnings,
			fmt.Sprintf("%d unclosed 'B' phase events without matching 'E'", unclosed))
	}
}

func (p *streamParser) lookupCached(ph trace.Phase, catID, nameID uint32) classCacheEntry {
	cacheKey := (uint64(catID) << 32) | uint64(nameID)
	if entry, ok := p.classCache[cacheKey]; ok {
		return entry
	}
	kind, kclass, isSync := trace.ClassifyEvent(ph, p.tr.Strings.Get(catID), p.tr.Strings.Get(nameID))
	entry := classCacheEntry{kind: kind, kclass: kclass, isSync: isSync}
	p.classCache[cacheKey] = entry
	return entry
}

func (p *streamParser) classifyCached(ph trace.Phase, catID, nameID uint32) (trace.EventKind, trace.KernelClass, bool) {
	e := p.lookupCached(ph, catID, nameID)
	return e.kind, e.kclass, e.isSync
}

// classifyInputTypeWithDims extracts the primary floating-point tensor precision from Kineto
// cpu_op args["Input type"] (e.g. `["float","double","float"]`) aligned with args["Input Dims"]
// (e.g. `[[512,512],[],[512,512]]`) with zero heap allocations. Scalar arguments (empty `[]` dim)
// such as Python float scalars represented as C++ "double" never promote FP32/FP16 tensor ops to FP64.
func classifyInputTypeWithDims(typeRaw, dimsRaw []byte) trace.InputDtype {
	if len(typeRaw) == 0 {
		return trace.DtypeUnknown
	}
	if len(dimsRaw) > 0 {
		if dt := classifyTensorTypesByDims(typeRaw, dimsRaw); dt != trace.DtypeUnknown {
			return dt
		}
	}
	return classifyInputTypeBytes(typeRaw)
}

// classifyTensorTypesByDims matches each JSON string token in typeRaw against its corresponding
// sub-array in dimsRaw and considers only non-empty tensor dims (skipping `[]` scalar entries).
func classifyTensorTypesByDims(typeRaw, dimsRaw []byte) trace.InputDtype {
	var hasFP8, hasBF16, hasFP16, hasFP32, hasFP64 bool
	ti, di := 0, 0
	// Advance past outer '[' of both arrays.
	for ti < len(typeRaw) && typeRaw[ti] != '[' {
		ti++
	}
	if ti >= len(typeRaw) {
		return trace.DtypeUnknown
	}
	ti++
	for di < len(dimsRaw) && dimsRaw[di] != '[' {
		di++
	}
	if di >= len(dimsRaw) {
		return trace.DtypeUnknown
	}
	di++

	for ti < len(typeRaw) && di < len(dimsRaw) {
		// Read next string token in typeRaw.
		for ti < len(typeRaw) && (typeRaw[ti] == ' ' || typeRaw[ti] == ',' || typeRaw[ti] == '\t') {
			ti++
		}
		if ti >= len(typeRaw) || typeRaw[ti] == ']' {
			break
		}
		if typeRaw[ti] != '"' {
			return trace.DtypeUnknown
		}
		ti++
		tStart := ti
		for ti < len(typeRaw) && typeRaw[ti] != '"' {
			if typeRaw[ti] == '\\' && ti+1 < len(typeRaw) {
				ti += 2
				continue
			}
			ti++
		}
		if ti >= len(typeRaw) {
			break
		}
		tok := typeRaw[tStart:ti]
		ti++ // skip closing '"'

		// Read corresponding sub-array [...] in dimsRaw.
		for di < len(dimsRaw) && (dimsRaw[di] == ' ' || dimsRaw[di] == ',' || dimsRaw[di] == '\t') {
			di++
		}
		if di >= len(dimsRaw) || dimsRaw[di] == ']' {
			break
		}
		if dimsRaw[di] != '[' {
			return trace.DtypeUnknown
		}
		di++
		dStart := di
		depth := 1
		for di < len(dimsRaw) && depth > 0 {
			switch dimsRaw[di] {
			case '[':
				depth++
			case ']':
				depth--
			}
			di++
		}
		if depth != 0 {
			break
		}
		dimInner := bytes.TrimSpace(dimsRaw[dStart : di-1])
		if len(dimInner) == 0 {
			// Scalar / empty tensor dim `[]` — skip so Python `double` scalars never override tensor dtype.
			continue
		}

		switch classifySingleTypeToken(tok) {
		case trace.DtypeFP8:
			hasFP8 = true
		case trace.DtypeBF16:
			hasBF16 = true
		case trace.DtypeFP16:
			hasFP16 = true
		case trace.DtypeFP32:
			hasFP32 = true
		case trace.DtypeFP64:
			hasFP64 = true
		}
	}

	switch {
	case hasFP8:
		return trace.DtypeFP8
	case hasBF16:
		return trace.DtypeBF16
	case hasFP16:
		return trace.DtypeFP16
	case hasFP32:
		return trace.DtypeFP32
	case hasFP64:
		return trace.DtypeFP64
	default:
		return trace.DtypeUnknown
	}
}

func classifySingleTypeToken(tok []byte) trace.InputDtype {
	if len(tok) == 0 {
		return trace.DtypeUnknown
	}
	if bytes.Contains(tok, []byte("Float8")) || bytes.Contains(tok, []byte("float8")) ||
		bytes.Contains(tok, []byte("e4m3")) || bytes.Contains(tok, []byte("e5m2")) {
		return trace.DtypeFP8
	}
	if bytes.Contains(tok, []byte("BFloat16")) || bytes.Contains(tok, []byte("bfloat16")) {
		return trace.DtypeBF16
	}
	if bytes.Contains(tok, []byte("Half")) || bytes.Contains(tok, []byte("float16")) || bytes.Contains(tok, []byte("fp16")) {
		return trace.DtypeFP16
	}
	if bytes.Contains(tok, []byte("double")) || bytes.Contains(tok, []byte("Double")) ||
		bytes.Contains(tok, []byte("float64")) || bytes.Contains(tok, []byte("Float64")) || bytes.Contains(tok, []byte("fp64")) {
		return trace.DtypeFP64
	}
	if bytes.Contains(tok, []byte("float")) || bytes.Contains(tok, []byte("Float")) {
		return trace.DtypeFP32
	}
	return trace.DtypeUnknown
}

// classifyInputTypeBytes extracts the primary floating-point tensor precision from Kineto
// cpu_op args["Input type"] (e.g. `["c10::Half","c10::Half"]`, `["c10::BFloat16"]`, `["float"]`)
// with zero heap allocations. Checks per-element tokens and prefers FP32 over scalar "double"
// when both appear together (e.g. `["float","double","float"]`).
func classifyInputTypeBytes(raw []byte) trace.InputDtype {
	if len(raw) == 0 {
		return trace.DtypeUnknown
	}
	var hasFP8, hasBF16, hasFP16, hasFP32, hasFP64 bool
	i := 0
	foundQuoted := false
	for i < len(raw) {
		if raw[i] != '"' {
			i++
			continue
		}
		foundQuoted = true
		i++
		start := i
		for i < len(raw) && raw[i] != '"' {
			if raw[i] == '\\' && i+1 < len(raw) {
				i += 2
				continue
			}
			i++
		}
		tok := raw[start:i]
		if i < len(raw) {
			i++
		}
		switch classifySingleTypeToken(tok) {
		case trace.DtypeFP8:
			hasFP8 = true
		case trace.DtypeBF16:
			hasBF16 = true
		case trace.DtypeFP16:
			hasFP16 = true
		case trace.DtypeFP32:
			hasFP32 = true
		case trace.DtypeFP64:
			hasFP64 = true
		}
	}
	if !foundQuoted {
		return classifySingleTypeToken(raw)
	}
	switch {
	case hasFP8:
		return trace.DtypeFP8
	case hasBF16:
		return trace.DtypeBF16
	case hasFP16:
		return trace.DtypeFP16
	case hasFP32:
		return trace.DtypeFP32
	case hasFP64:
		return trace.DtypeFP64
	default:
		return trace.DtypeUnknown
	}
}
