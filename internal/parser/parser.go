package parser

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

type classCacheEntry struct {
	kind   trace.EventKind
	kclass trace.KernelClass
	isSync bool
}

type streamParser struct {
	sc          *scanner
	tr          *trace.Trace
	beStacks    map[trace.PIDTID][]trace.Event
	strIDs      map[string]int64
	nextSynthID int64
	classCache  map[uint64]classCacheEntry
	lastTS      float64
	hasLastTS   bool
}

// ParseFile opens a Kineto trace (.json or .json.gz) and streams it into a compact Trace,
// using the file size to pre-size internal slices and avoid repeated reallocations.
func ParseFile(path string) (*trace.Trace, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open trace %q: %w", path, err)
	}
	defer f.Close()
	var sizeHint int64
	if fi, serr := f.Stat(); serr == nil {
		sizeHint = fi.Size()
	}
	tr, err := ParseReaderWithSizeHint(f, sizeHint)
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
	return ParseReaderWithSizeHint(r, 0)
}

// ParseReaderWithSizeHint streams a Kineto trace from r using sizeHint (in bytes, 0 if unknown)
// to pre-allocate compact Event slices.
func ParseReaderWithSizeHint(r io.Reader, sizeHint int64) (*trace.Trace, error) {
	br := bufio.NewReaderSize(r, 4096)

	isGzip := false
	if magic, err := br.Peek(2); err == nil && len(magic) == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
		isGzip = true
	}

	evCap, detailCap := estimateCapacities(sizeHint, isGzip)
	tr := trace.NewTraceWithCapacity(evCap, detailCap)

	if isGzip {
		gz, err := gzip.NewReader(br)
		if err != nil {
			return nil, fmt.Errorf("open gzip stream: %w", err)
		}
		defer gz.Close()
		tr.Stats.Gzipped = true
		return parseStream(gz, tr)
	}

	return parseStream(br, tr)
}

func estimateCapacities(sizeHint int64, isGzip bool) (int, int) {
	if sizeHint <= 0 {
		return 4096, 1024
	}
	estBytes := sizeHint
	if isGzip {
		// Real Kineto JSON compresses ~12-16x under gzip.
		estBytes = sizeHint * 14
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

func parseStream(r io.Reader, tr *trace.Trace) (*trace.Trace, error) {
	p := &streamParser{
		sc:         newScanner(r),
		tr:         tr,
		beStacks:   make(map[trace.PIDTID][]trace.Event, 32),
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
	tr.Stats.BytesRead = p.sc.bytesRd
	return tr, nil
}

func (p *streamParser) parseRootObject() error {
	next, err := p.sc.peekNonWS()
	if err != nil {
		return p.handleTopLevelErr(err)
	}
	if next == '}' {
		p.sc.pos++
		return nil
	}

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
			var di trace.DistributedInfo
			if jerr := json.Unmarshal(raw, &di); jerr == nil {
				di.HasInfo = true
				p.tr.DistributedInfo = di
			}
		case "schemaVersion":
			v, err := p.sc.readInt64()
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			p.tr.SchemaVersion = int(v)
		case "baseTimeNanoseconds":
			v, err := p.sc.readInt64()
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			p.tr.BaseTimeNS = v
		case "displayTimeUnit":
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			p.tr.DisplayTimeUnit = string(val)
		case "traceName":
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			p.tr.TraceName = string(val)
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
			return nil
		}
		if sep != ',' {
			return p.handleTopLevelErr(fmt.Errorf("%w: expected ',' or '}' in root object, got %q", errSyntax, sep))
		}
	}
}

func (p *streamParser) handleTopLevelErr(err error) error {
	if p.tr.Stats.RawEventsRead > 0 {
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
		fmt.Sprintf("truncated or corrupted trace tail recovered after %d raw events (%v)", p.tr.Stats.RawEventsRead, err))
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
			if p.tr.Stats.RawEventsRead > 0 {
				p.markTruncated(fmt.Errorf("expected event '{', got %q", b))
				return nil
			}
			return fmt.Errorf("%w: expected event object '{', got %q", errSyntax, b)
		}

		if err := p.parseEventObject(); err != nil {
			if p.tr.Stats.RawEventsRead > 0 || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				if p.tr.Stats.RawEventsRead > 0 {
					p.markTruncated(err)
					return nil
				}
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
			if p.tr.Stats.RawEventsRead > 0 {
				p.markTruncated(fmt.Errorf("expected ',' or ']' after event, got %q", sep))
				return nil
			}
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
		// Dispatch on keyBytes before next read overwrites s.buf; copy into keyBuf only if needed.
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
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return err
			}
			ev.NameID = p.tr.Strings.InternBytes(val)
		case 2: // cat
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return err
			}
			ev.CatID = p.tr.Strings.InternBytes(val)
		case 3: // ph
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return err
			}
			if len(val) > 0 {
				ev.Phase = trace.ParsePhase(val[0])
			}
		case 4: // ts
			v, err := p.sc.readFloat64()
			if err != nil {
				return err
			}
			ev.TS = v
		case 5: // dur
			v, err := p.sc.readFloat64()
			if err != nil {
				return err
			}
			ev.Dur = v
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

	// Handle metadata events (process_name, thread_name).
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

	// Pair B/E events per (PID, TID).
	switch ev.Phase {
	case trace.PhaseComplete:
		if ev.Dur < 0 {
			ev.Dur = 0
			p.tr.Stats.NegativeDurs++
		}
		p.tr.Events = append(p.tr.Events, ev)
		p.tr.Stats.CompleteEvents++
	case trace.PhaseBegin:
		key := trace.PIDTID{PID: ev.PID, TID: ev.TID}
		p.beStacks[key] = append(p.beStacks[key], ev)
	case trace.PhaseEnd:
		p.handleEndEvent(ev)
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
		}
		if err := p.sc.expectByte(':'); err != nil {
			return err
		}

		switch argTag {
		case 1:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.Correlation = v
			ev.Flags |= trace.FlagHasCorrelation
		case 2:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.ExternalID = v
			ev.Flags |= trace.FlagHasExternalID
		case 3:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.Stream = int32(v)
			ev.Flags |= trace.FlagHasStream
		case 4:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.Device = int32(v)
			ev.Flags |= trace.FlagHasDevice
		case 5:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			*deviceType = int32(v)
		case 6:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.Bytes = v
			ev.Flags |= trace.FlagHasBytes
		case 7:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			*totalAllocated = v
			*hasMemAlloc = true
		case 8:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			*totalReserved = v
			*hasMemAlloc = true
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
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			kd.RegistersPerThread = int32(v)
			*hasKD = true
		case 12:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			kd.SharedMemory = int32(v)
			*hasKD = true
		case 13:
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 256)
			if err != nil {
				return err
			}
			p.sc.shapeBuf = raw
			ev.InputDimsID = p.tr.Strings.InternBytes(raw)
		case 14:
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 256)
			if err != nil {
				return err
			}
			p.sc.shapeBuf = raw
			ev.ConcreteInputsID = p.tr.Strings.InternBytes(raw)
		case 15:
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.CBID = int32(v)
			ev.Flags |= trace.FlagHasCBID
		case 16:
			if ev.Phase == trace.PhaseMetadata {
				val, err := p.sc.readString(p.sc.strBuf)
				if err != nil {
					return err
				}
				*metaArgName = append((*metaArgName)[:0], val...)
				*hasMetaArgName = true
			} else {
				if err := p.sc.skipValue(); err != nil {
					return err
				}
			}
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
			return nil
		}
		if sep != ',' {
			return fmt.Errorf("%w: expected ',' or '}' in args, got %q", errSyntax, sep)
		}
	}
}

func (p *streamParser) handleEndEvent(endEv trace.Event) {
	key := trace.PIDTID{PID: endEv.PID, TID: endEv.TID}
	stack := p.beStacks[key]
	if len(stack) == 0 {
		p.tr.Stats.UnmatchedEEvents++
		return
	}

	// Match top of stack, or search down if end event carries a specific name.
	matchIdx := len(stack) - 1
	if endEv.NameID != 0 && stack[matchIdx].NameID != endEv.NameID {
		for i := len(stack) - 2; i >= 0; i-- {
			if stack[i].NameID == endEv.NameID {
				matchIdx = i
				break
			}
		}
	}

	beginEv := stack[matchIdx]
	// Remove matched entry while preserving order of remaining stack.
	stack = append(stack[:matchIdx], stack[matchIdx+1:]...)
	p.beStacks[key] = stack

	dur := endEv.TS - beginEv.TS
	if dur < 0 {
		dur = 0
		p.tr.Stats.NegativeDurs++
	}
	beginEv.Dur = dur
	beginEv.Phase = trace.PhaseComplete
	beginEv.Flags |= trace.FlagFromBE
	// Inherit correlation/external id from E event if absent on B.
	if !beginEv.HasCorrelation() && endEv.HasCorrelation() {
		beginEv.Correlation = endEv.Correlation
		beginEv.Flags |= trace.FlagHasCorrelation
	}
	if !beginEv.HasExternalID() && endEv.HasExternalID() {
		beginEv.ExternalID = endEv.ExternalID
		beginEv.Flags |= trace.FlagHasExternalID
	}

	p.tr.Events = append(p.tr.Events, beginEv)
	p.tr.Stats.PairedBEEvents++
	p.tr.Stats.CompleteEvents++
}

func (p *streamParser) finalizeOpenBE() {
	var unclosed int64
	for _, stack := range p.beStacks {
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
