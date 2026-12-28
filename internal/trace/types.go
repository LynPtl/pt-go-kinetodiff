package trace

import "strings"

// Phase represents a Chrome Trace Event phase ("ph").
type Phase uint8

const (
	PhaseUnknown   Phase = iota
	PhaseComplete        // 'X'
	PhaseBegin           // 'B'
	PhaseEnd             // 'E'
	PhaseInstant         // 'i' / 'I'
	PhaseMetadata        // 'M'
	PhaseCounter         // 'C'
	PhaseFlowStart       // 's'
	PhaseFlowStep        // 't'
	PhaseFlowEnd         // 'f'
)

// ParsePhase converts a single-byte Chrome trace phase to Phase.
func ParsePhase(b byte) Phase {
	switch b {
	case 'X':
		return PhaseComplete
	case 'B':
		return PhaseBegin
	case 'E':
		return PhaseEnd
	case 'i', 'I':
		return PhaseInstant
	case 'M':
		return PhaseMetadata
	case 'C':
		return PhaseCounter
	case 's':
		return PhaseFlowStart
	case 't':
		return PhaseFlowStep
	case 'f':
		return PhaseFlowEnd
	default:
		return PhaseUnknown
	}
}

// String returns the Chrome trace single-character representation.
func (p Phase) String() string {
	switch p {
	case PhaseComplete:
		return "X"
	case PhaseBegin:
		return "B"
	case PhaseEnd:
		return "E"
	case PhaseInstant:
		return "i"
	case PhaseMetadata:
		return "M"
	case PhaseCounter:
		return "C"
	case PhaseFlowStart:
		return "s"
	case PhaseFlowStep:
		return "t"
	case PhaseFlowEnd:
		return "f"
	default:
		return "?"
	}
}

// EventKind classifies an event into PyTorch Kineto semantic categories.
type EventKind uint8

const (
	KindUnknown EventKind = iota
	KindCPUOp
	KindPythonFunc
	KindUserAnnotation
	KindGPUUserAnnotation
	KindCUDARuntime
	KindCUDADriver
	KindKernel
	KindGPUMemcpy
	KindGPUMemset
	KindMemory
	KindMetadata
	KindOther
)

// String returns a human-readable category name.
func (k EventKind) String() string {
	switch k {
	case KindCPUOp:
		return "cpu_op"
	case KindPythonFunc:
		return "python_function"
	case KindUserAnnotation:
		return "user_annotation"
	case KindGPUUserAnnotation:
		return "gpu_user_annotation"
	case KindCUDARuntime:
		return "cuda_runtime"
	case KindCUDADriver:
		return "cuda_driver"
	case KindKernel:
		return "kernel"
	case KindGPUMemcpy:
		return "gpu_memcpy"
	case KindGPUMemset:
		return "gpu_memset"
	case KindMemory:
		return "memory"
	case KindMetadata:
		return "metadata"
	case KindOther:
		return "other"
	default:
		return "unknown"
	}
}

// IsGPU reports whether the event executes on a GPU device stream.
func (k EventKind) IsGPU() bool {
	return k == KindKernel || k == KindGPUMemcpy || k == KindGPUMemset
}

// IsHostSpan reports whether the event is a host-side span relevant to CPU call trees.
func (k EventKind) IsHostSpan() bool {
	return k == KindCPUOp || k == KindPythonFunc || k == KindUserAnnotation ||
		k == KindCUDARuntime || k == KindCUDADriver
}

// KernelClass classifies GPU execution events into HTA-aligned temporal buckets.
type KernelClass uint8

const (
	ClassNone KernelClass = iota
	ClassCompute
	ClassComm
	ClassMemcpy
	ClassMemset
	ClassOtherGPU
)

// String returns a human-readable kernel class name.
func (c KernelClass) String() string {
	switch c {
	case ClassCompute:
		return "compute"
	case ClassComm:
		return "communication"
	case ClassMemcpy:
		return "memcpy"
	case ClassMemset:
		return "memset"
	case ClassOtherGPU:
		return "other_gpu"
	default:
		return "none"
	}
}

// InputDtype encodes the primary tensor element type from Kineto cpu_op "Input type".
type InputDtype uint8

const (
	DtypeUnknown InputDtype = iota
	DtypeFP16
	DtypeBF16
	DtypeFP32
	DtypeFP64
	DtypeFP8
)

// String returns the canonical roofline precision tag.
func (d InputDtype) String() string {
	switch d {
	case DtypeFP16:
		return "fp16"
	case DtypeBF16:
		return "bf16"
	case DtypeFP32:
		return "fp32"
	case DtypeFP64:
		return "fp64"
	case DtypeFP8:
		return "fp8"
	default:
		return ""
	}
}

// Event flags bitmask.
const (
	FlagHasCorrelation uint8 = 1 << iota
	FlagHasExternalID
	FlagHasStream
	FlagHasDevice
	FlagHasBytes
	FlagIsSync
	FlagFromBE
	FlagHasCBID
)

// Event is a compact, pointer-free representation of a single trace event.
// Because it contains no Go pointers, []Event is marked noscan by the GC.
type Event struct {
	TS               float64 // microseconds
	Dur              float64 // microseconds
	PID              int64
	TID              int64
	Correlation      int64
	ExternalID       int64
	Bytes            int64
	NameID           uint32
	CatID            uint32
	InputDimsID      uint32
	ConcreteInputsID uint32
	DetailIdx        uint32 // 1-based index into Trace.KernelDetails; 0 = none
	Stream           int32
	Device           int32
	CBID             int32
	Phase            Phase
	Kind             EventKind
	KernelClass      KernelClass
	Flags            uint8
	InputDtype       InputDtype
}

// End returns the end timestamp (TS + Dur) of the event in microseconds.
func (e Event) End() float64 {
	return e.TS + e.Dur
}

// HasCorrelation reports whether args.correlation was present.
func (e Event) HasCorrelation() bool { return e.Flags&FlagHasCorrelation != 0 }

// HasExternalID reports whether args["External id"] was present.
func (e Event) HasExternalID() bool { return e.Flags&FlagHasExternalID != 0 }

// HasStream reports whether args.stream was present.
func (e Event) HasStream() bool { return e.Flags&FlagHasStream != 0 }

// HasDevice reports whether args.device / args["Device Id"] was present.
func (e Event) HasDevice() bool { return e.Flags&FlagHasDevice != 0 }

// HasBytes reports whether args.Bytes was present.
func (e Event) HasBytes() bool { return e.Flags&FlagHasBytes != 0 }

// IsSync reports whether this event is an explicit host-device synchronization call.
func (e Event) IsSync() bool { return e.Flags&FlagIsSync != 0 }

// FromBE reports whether this span was paired from B/E phase events.
func (e Event) FromBE() bool { return e.Flags&FlagFromBE != 0 }

// KernelDetail stores GPU launch configuration for kernel events.
type KernelDetail struct {
	Grid               [3]int32
	Block              [3]int32
	RegistersPerThread int32
	SharedMemory       int32
}

// FlowEvent captures an async CPU-to-GPU ("ac2g") flow arrow endpoint ("s" or "f").
type FlowEvent struct {
	ID    int64
	TS    float64
	PID   int64
	TID   int64
	Phase Phase
}

// MemoryEvent captures a PyTorch "[memory]" instant event sample.
type MemoryEvent struct {
	TS             float64
	PID            int64
	TID            int64
	Bytes          int64
	TotalAllocated int64
	TotalReserved  int64
	Device         int32
	DeviceType     int32 // 0=CPU, 1=CUDA/HIP, -1=unknown
}

// DeviceProperty holds metadata from Kineto's top-level "deviceProperties".
type DeviceProperty struct {
	ID                 int    `json:"id"`
	Name               string `json:"name"`
	TotalGlobalMem     int64  `json:"totalGlobalMem"`
	ComputeMajor       int    `json:"computeMajor"`
	ComputeMinor       int    `json:"computeMinor"`
	MaxThreadsPerBlock int    `json:"maxThreadsPerBlock"`
	MaxThreadsPerMP    int    `json:"maxThreadsPerMultiprocessor"`
	RegsPerBlock       int    `json:"regsPerBlock"`
	RegsPerMP          int    `json:"regsPerMultiprocessor"`
	WarpSize           int    `json:"warpSize"`
	SharedMemPerBlock  int    `json:"sharedMemPerBlock"`
	SharedMemPerMP     int    `json:"sharedMemPerMultiprocessor"`
	NumSMs             int    `json:"numSms"`
	MemoryClockRate    int64  `json:"memoryClockRate,omitempty"`
	MemoryBusWidth     int    `json:"memoryBusWidth,omitempty"`
	ClockRate          int64  `json:"clockRate,omitempty"`
	DeviceType         string `json:"deviceType,omitempty"`
}

// DistributedInfo holds metadata from Kineto's top-level "distributedInfo".
type DistributedInfo struct {
	Backend   string `json:"backend,omitempty"`
	Rank      int    `json:"rank"`
	HasRank   bool   `json:"has_rank,omitempty"`
	WorldSize int    `json:"world_size"`
	HasInfo   bool   `json:"has_info,omitempty"`
}

// PIDTID uniquely identifies a host thread or GPU stream track.
type PIDTID struct {
	PID int64
	TID int64
}

// ParseStats tracks streaming parser diagnostics and counters.
type ParseStats struct {
	BytesRead        int64    `json:"bytes_read"`
	RawEventsRead    int64    `json:"raw_events_read"`
	CompleteEvents   int64    `json:"complete_events"`
	PairedBEEvents   int64    `json:"paired_be_events"`
	UnclosedBEvents  int64    `json:"unclosed_b_events"`
	UnmatchedEEvents int64    `json:"unmatched_e_events"`
	MemoryEvents     int64    `json:"memory_events"`
	NegativeDurs     int64    `json:"negative_durations"`
	OutOfOrderTS     int64    `json:"out_of_order_timestamps"`
	TruncatedTail    bool     `json:"truncated_tail"`
	Gzipped          bool     `json:"gzipped"`
	Warnings         []string `json:"warnings,omitempty"`
}

// Trace is the fully parsed, memory-compact Kineto trace representation.
type Trace struct {
	Strings         *StringTable
	Events          []Event
	KernelDetails   []KernelDetail // index 0 is unused sentinel
	MemoryEvents    []MemoryEvent
	Flows           []FlowEvent
	DeviceProps     []DeviceProperty
	DistributedInfo DistributedInfo
	ProcessNames    map[int64]string
	ThreadNames     map[PIDTID]string
	SchemaVersion   int
	DisplayTimeUnit string
	BaseTimeNS      int64
	TraceName       string
	Stats           ParseStats
}

// NewTrace constructs an initialized Trace with reasonable starting capacities.
func NewTrace() *Trace {
	return NewTraceWithCapacity(4096, 1024)
}

// NewTraceWithCapacity constructs a Trace with pre-sized Events and KernelDetails slices
// to minimize slice reallocations and memmove overhead on large traces.
func NewTraceWithCapacity(eventCap, detailCap int) *Trace {
	if eventCap < 4096 {
		eventCap = 4096
	}
	if detailCap < 1024 {
		detailCap = 1024
	}
	return &Trace{
		Strings:       NewStringTable(),
		Events:        make([]Event, 0, eventCap),
		KernelDetails: make([]KernelDetail, 1, detailCap), // 0 = no detail sentinel
		MemoryEvents:  make([]MemoryEvent, 0, 256),
		Flows:         make([]FlowEvent, 0, 256),
		ProcessNames:  make(map[int64]string, 16),
		ThreadNames:   make(map[PIDTID]string, 64),
	}
}

// EventName returns the interned name of an event.
func (t *Trace) EventName(e Event) string {
	return t.Strings.Get(e.NameID)
}

// EventCat returns the interned category of an event.
func (t *Trace) EventCat(e Event) string {
	return t.Strings.Get(e.CatID)
}

// KernelDetailFor returns the KernelDetail for an event, if present.
func (t *Trace) KernelDetailFor(e Event) (KernelDetail, bool) {
	if e.DetailIdx == 0 || int(e.DetailIdx) >= len(t.KernelDetails) {
		return KernelDetail{}, false
	}
	return t.KernelDetails[e.DetailIdx], true
}

// ClassifyEvent maps a trace event's phase, category, and name to its EventKind,
// KernelClass, and explicit host-device sync indicator.
func ClassifyEvent(ph Phase, cat, name string) (EventKind, KernelClass, bool) {
	if ph == PhaseMetadata {
		return KindMetadata, ClassNone, false
	}
	if name == "[memory]" {
		return KindMemory, ClassNone, false
	}

	switch cat {
	case "cpu_op", "operator":
		return KindCPUOp, ClassNone, false
	case "python_function":
		return KindPythonFunc, ClassNone, false
	case "user_annotation":
		return KindUserAnnotation, ClassNone, false
	case "gpu_user_annotation":
		return KindGPUUserAnnotation, ClassNone, false
	case "cuda_runtime", "hip_runtime":
		return KindCUDARuntime, ClassNone, IsSyncRuntimeCall(name)
	case "cuda_driver", "hip_driver":
		return KindCUDADriver, ClassNone, IsSyncRuntimeCall(name)
	case "kernel":
		return KindKernel, ClassifyKernelName(name), false
	case "gpu_memcpy", "cuda_memcpy":
		return KindGPUMemcpy, ClassMemcpy, false
	case "gpu_memset", "cuda_memset":
		return KindGPUMemset, ClassMemset, false
	}

	// Case-insensitive fallback for non-standard exporters.
	lcat := strings.ToLower(cat)
	switch {
	case lcat == "cpu_op":
		return KindCPUOp, ClassNone, false
	case lcat == "python_function":
		return KindPythonFunc, ClassNone, false
	case lcat == "gpu_user_annotation":
		return KindGPUUserAnnotation, ClassNone, false
	case strings.Contains(lcat, "user_annotation"):
		return KindUserAnnotation, ClassNone, false
	case lcat == "cuda_runtime" || lcat == "hip_runtime":
		return KindCUDARuntime, ClassNone, IsSyncRuntimeCall(name)
	case lcat == "cuda_driver" || lcat == "hip_driver":
		return KindCUDADriver, ClassNone, IsSyncRuntimeCall(name)
	case lcat == "kernel" || lcat == "gpu_kernel":
		return KindKernel, ClassifyKernelName(name), false
	case strings.Contains(lcat, "memcpy"):
		return KindGPUMemcpy, ClassMemcpy, false
	case strings.Contains(lcat, "memset"):
		return KindGPUMemset, ClassMemset, false
	default:
		return KindOther, ClassNone, false
	}
}

// ClassifyKernelName distinguishes NCCL/RCCL communication kernels from compute kernels.
func ClassifyKernelName(name string) KernelClass {
	if name == "" {
		return ClassOtherGPU
	}
	// Fast prefix/substring checks for common NCCL/RCCL naming before allocating lowercase.
	if strings.HasPrefix(name, "nccl") || strings.HasPrefix(name, "rccl") {
		return ClassComm
	}
	ln := strings.ToLower(name)
	if strings.Contains(ln, "nccl") ||
		strings.Contains(ln, "rccl") ||
		strings.Contains(ln, "allreduce") ||
		strings.Contains(ln, "all_reduce") ||
		strings.Contains(ln, "allgather") ||
		strings.Contains(ln, "all_gather") ||
		strings.Contains(ln, "reducescatter") ||
		strings.Contains(ln, "reduce_scatter") ||
		strings.Contains(ln, "alltoall") ||
		strings.Contains(ln, "all_to_all") ||
		strings.Contains(ln, "nvshmem") ||
		(strings.Contains(ln, "c10d") && (strings.Contains(ln, "broadcast") || strings.Contains(ln, "send") || strings.Contains(ln, "recv"))) {
		return ClassComm
	}
	if strings.Contains(ln, "memcpy") {
		return ClassMemcpy
	}
	if strings.Contains(ln, "memset") {
		return ClassMemset
	}
	return ClassCompute
}

// IsSyncRuntimeCall reports whether a CUDA/HIP runtime or driver API call
// synchronously blocks the host waiting on the GPU.
func IsSyncRuntimeCall(name string) bool {
	switch name {
	case "cudaStreamSynchronize",
		"cudaDeviceSynchronize",
		"cudaEventSynchronize",
		"cudaContextSynchronize",
		"cuCtxSynchronize",
		"cuStreamSynchronize",
		"cuEventSynchronize",
		"hipStreamSynchronize",
		"hipDeviceSynchronize",
		"hipEventSynchronize",
		"cudaMemcpy",
		"cudaMemcpy2D",
		"cudaMemcpy3D",
		"cudaMemcpyToSymbol",
		"cudaMemcpyFromSymbol",
		"hipMemcpy",
		"hipMemcpy2D":
		return true
	}
	// Catch minor variants while excluding Async calls.
	if strings.Contains(name, "Synchronize") {
		return true
	}
	if (strings.HasPrefix(name, "cudaMemcpy") || strings.HasPrefix(name, "hipMemcpy")) &&
		!strings.Contains(name, "Async") {
		return true
	}
	return false
}
