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

// ParseFile opens a Kineto trace (.json or .json.gz) and streams it into a compact Trace.
func ParseFile(path string) (*trace.Trace, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open trace %q: %w", path, err)
	}
	defer f.Close()
	tr, err := ParseReader(f)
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
	br := bufio.NewReaderSize(r, scannerBufSize)
	tr := trace.NewTrace()

	// Auto-detect gzip magic header 0x1f 0x8b.
	if magic, err := br.Peek(2); err == nil && len(magic) == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
		gz, err := gzip.NewReader(br)
		if err != nil {
			return nil, fmt.Errorf("open gzip stream: %w", err)
		}
		defer gz.Close()
		tr.Stats.Gzipped = true
		cr := &countingReader{r: gz}
		return parseStream(bufio.NewReaderSize(cr, scannerBufSize), cr, tr)
	}

	cr := &countingReader{r: br}
	return parseStream(bufio.NewReaderSize(cr, scannerBufSize), cr, tr)
}

func parseStream(br *bufio.Reader, cr *countingReader, tr *trace.Trace) (*trace.Trace, error) {
	p := &streamParser{
		sc:         newScanner(br),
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
	tr.Stats.BytesRead = cr.n
	return tr, nil
}

func (p *streamParser) parseRootObject() error {
	next, err := p.sc.peekNonWS()
	if err != nil {
		return p.handleTopLevelErr(err)
	}
	if next == '}' {
		_, _ = p.sc.br.ReadByte()
		return nil
	}

	for {
		keyBytes, err := p.sc.readString(p.sc.keyBuf)
		if err != nil {
			return p.handleTopLevelErr(err)
		}
		p.sc.keyBuf = keyBytes
		if err := p.sc.expectByte(':'); err != nil {
			return p.handleTopLevelErr(err)
		}

		switch string(keyBytes) {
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
			p.sc.strBuf = val
			p.tr.DisplayTimeUnit = string(val)
		case "traceName":
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return p.handleTopLevelErr(err)
			}
			p.sc.strBuf = val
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
		_, _ = p.sc.br.ReadByte()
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
	)

	next, err := p.sc.peekNonWS()
	if err != nil {
		return err
	}
	if next == '}' {
		_, _ = p.sc.br.ReadByte()
		return nil
	}

	for {
		keyBytes, err := p.sc.readString(p.sc.keyBuf)
		if err != nil {
			return err
		}
		p.sc.keyBuf = keyBytes
		if err := p.sc.expectByte(':'); err != nil {
			return err
		}

		switch string(keyBytes) {
		case "name":
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return err
			}
			p.sc.strBuf = val
			ev.NameID = p.tr.Strings.InternBytes(val)
		case "cat":
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return err
			}
			p.sc.strBuf = val
			ev.CatID = p.tr.Strings.InternBytes(val)
		case "ph":
			val, err := p.sc.readString(p.sc.strBuf)
			if err != nil {
				return err
			}
			p.sc.strBuf = val
			if len(val) > 0 {
				ev.Phase = trace.ParsePhase(val[0])
			}
		case "ts":
			v, err := p.sc.readFloat64()
			if err != nil {
				return err
			}
			ev.TS = v
		case "dur":
			v, err := p.sc.readFloat64()
			if err != nil {
				return err
			}
			ev.Dur = v
		case "pid":
			v, err := p.sc.readIDValue(p.strIDs, &p.nextSynthID)
			if err != nil {
				return err
			}
			ev.PID = v
		case "tid":
			v, err := p.sc.readIDValue(p.strIDs, &p.nextSynthID)
			if err != nil {
				return err
			}
			ev.TID = v
		case "args":
			err := p.parseArgsObject(&ev, &kd, &hasKernelDetail, &hasMemAlloc, &totalAllocated, &totalReserved, &deviceType, &metaArgNameBytes, &hasMetaArgName)
			if err != nil {
				return err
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
	default:
		// Flow arrows ('s','t','f') and unknown phases are skipped.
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
		_, _ = p.sc.br.ReadByte()
		return nil
	}

	for {
		keyBytes, err := p.sc.readString(p.sc.keyBuf)
		if err != nil {
			return err
		}
		p.sc.keyBuf = keyBytes
		if err := p.sc.expectByte(':'); err != nil {
			return err
		}

		switch string(keyBytes) {
		case "correlation":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.Correlation = v
			ev.Flags |= trace.FlagHasCorrelation
		case "External id":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.ExternalID = v
			ev.Flags |= trace.FlagHasExternalID
		case "stream":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.Stream = int32(v)
			ev.Flags |= trace.FlagHasStream
		case "device", "Device Id":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.Device = int32(v)
			ev.Flags |= trace.FlagHasDevice
		case "Device Type":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			*deviceType = int32(v)
		case "Bytes":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.Bytes = v
			ev.Flags |= trace.FlagHasBytes
		case "Total Allocated":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			*totalAllocated = v
			*hasMemAlloc = true
		case "Total Reserved":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			*totalReserved = v
			*hasMemAlloc = true
		case "grid":
			triple, ok, err := p.sc.readInt32Triple()
			if err != nil {
				return err
			}
			if ok {
				kd.Grid = triple
				*hasKD = true
			}
		case "block":
			triple, ok, err := p.sc.readInt32Triple()
			if err != nil {
				return err
			}
			if ok {
				kd.Block = triple
				*hasKD = true
			}
		case "registers per thread":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			kd.RegistersPerThread = int32(v)
			*hasKD = true
		case "shared memory":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			kd.SharedMemory = int32(v)
			*hasKD = true
		case "Input Dims":
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 256)
			if err != nil {
				return err
			}
			p.sc.shapeBuf = raw
			ev.InputDimsID = p.tr.Strings.InternBytes(raw)
		case "Concrete Inputs":
			raw, err := p.sc.readCompactJSON(p.sc.shapeBuf, 256)
			if err != nil {
				return err
			}
			p.sc.shapeBuf = raw
			ev.ConcreteInputsID = p.tr.Strings.InternBytes(raw)
		case "cbid":
			v, err := p.sc.readInt64()
			if err != nil {
				return err
			}
			ev.CBID = int32(v)
			ev.Flags |= trace.FlagHasCBID
		case "name":
			if ev.Phase == trace.PhaseMetadata {
				val, err := p.sc.readString(p.sc.strBuf)
				if err != nil {
					return err
				}
				p.sc.strBuf = val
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
