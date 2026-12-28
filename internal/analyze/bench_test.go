package analyze_test

import (
	"bytes"
	"compress/gzip"
	"sync"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
	"github.com/LynPtl/pt-go-kinetodiff/internal/synth"
)

var (
	largeOnce      sync.Once
	largeJSONBytes []byte
	largeGzipBytes []byte
)

func ensureLargeTrace(tb testing.TB) {
	tb.Helper()
	largeOnce.Do(func() {
		var buf bytes.Buffer
		if err := synth.GenerateWriter(&buf, synth.Config{
			Scenario: synth.ScenarioBaseline,
			Scale:    synth.ScaleLarge,
			Seed:     42,
		}); err != nil {
			panic(err)
		}
		largeJSONBytes = buf.Bytes()

		var gz bytes.Buffer
		zw := gzip.NewWriter(&gz)
		if _, err := zw.Write(largeJSONBytes); err != nil {
			panic(err)
		}
		if err := zw.Close(); err != nil {
			panic(err)
		}
		largeGzipBytes = gz.Bytes()
	})
}

func BenchmarkParseLargeTrace(b *testing.B) {
	ensureLargeTrace(b)
	b.Logf("large trace size: %.2f MiB uncompressed, %.2f MiB gzipped",
		float64(len(largeJSONBytes))/(1024*1024), float64(len(largeGzipBytes))/(1024*1024))
	b.SetBytes(int64(len(largeJSONBytes)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tr, err := parser.ParseReaderWithSizeHint(bytes.NewReader(largeJSONBytes), int64(len(largeJSONBytes)))
		if err != nil {
			b.Fatal(err)
		}
		if len(tr.Events) == 0 {
			b.Fatal("empty trace")
		}
	}
}

func BenchmarkParseGzipLargeTrace(b *testing.B) {
	ensureLargeTrace(b)
	b.SetBytes(int64(len(largeJSONBytes)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tr, err := parser.ParseReaderWithSizeHint(bytes.NewReader(largeGzipBytes), int64(len(largeGzipBytes)))
		if err != nil {
			b.Fatal(err)
		}
		if len(tr.Events) == 0 {
			b.Fatal("empty trace")
		}
	}
}

func BenchmarkEndToEndLargeTrace(b *testing.B) {
	ensureLargeTrace(b)
	b.SetBytes(int64(len(largeJSONBytes)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tr, err := parser.ParseReaderWithSizeHint(bytes.NewReader(largeJSONBytes), int64(len(largeJSONBytes)))
		if err != nil {
			b.Fatal(err)
		}
		rep := analyze.Analyze(tr, analyze.DefaultOptions())
		if rep.GPUWindowUs <= 0 {
			b.Fatal("invalid GPU window")
		}
	}
}
