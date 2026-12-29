package synth

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
	"github.com/LynPtl/pt-go-kinetodiff/internal/trace"
)

func TestAllSyntheticScenariosTriggerExpectedPathologies(t *testing.T) {
	run := func(sc Scenario) *analyze.Report {
		t.Helper()
		var buf bytes.Buffer
		if err := GenerateWriter(&buf, Config{Scenario: sc, Scale: ScaleSmall, Seed: 7}); err != nil {
			t.Fatalf("GenerateWriter(%s): %v", sc, err)
		}
		tr, err := parser.ParseReader(&buf)
		if err != nil {
			t.Fatalf("ParseReader(%s): %v", sc, err)
		}
		if tr.Stats.TruncatedTail {
			t.Fatalf("scenario %s produced truncated trace: warnings=%v", sc, tr.Stats.Warnings)
		}
		return analyze.Analyze(tr, analyze.DefaultOptions())
	}

	base := run(ScenarioBaseline)
	syncLeak := run(ScenarioSyncLeak)
	tiny := run(ScenarioTinyKernels)
	dl := run(ScenarioDataloaderStarve)
	comm := run(ScenarioCommOverlap)

	if base.Temporal.ActiveGPUPct < 80.0 {
		t.Errorf("baseline ActiveGPUPct = %.1f%%, expected >= 80%%", base.Temporal.ActiveGPUPct)
	}
	if base.Temporal.CommComputeOverlapPct < 60.0 {
		t.Errorf("baseline CommComputeOverlapPct = %.1f%%, expected >= 60%%", base.Temporal.CommComputeOverlapPct)
	}
	if syncLeak.Idle.SyncStallPct <= base.Idle.SyncStallPct+10.0 {
		t.Errorf("sync-leak SyncStallPct = %.1f%% vs base %.1f%%, expected clear spike", syncLeak.Idle.SyncStallPct, base.Idle.SyncStallPct)
	}
	if tiny.SmallKernels.Under20UsPct < 50.0 {
		t.Errorf("tiny-kernels Under20UsPct = %.1f%%, expected >= 50%%", tiny.SmallKernels.Under20UsPct)
	}
	if dl.Idle.HostWaitPct <= base.Idle.HostWaitPct+15.0 {
		t.Errorf("dataloader-starve HostWaitPct = %.1f%% vs base %.1f%%, expected clear spike", dl.Idle.HostWaitPct, base.Idle.HostWaitPct)
	}
	if comm.Temporal.CommComputeOverlapPct >= 15.0 {
		t.Errorf("comm-overlap CommComputeOverlapPct = %.1f%%, expected < 15%%", comm.Temporal.CommComputeOverlapPct)
	}
}

func TestGenerateWriterCustomStepsAndLayers(t *testing.T) {
	var buf bytes.Buffer
	if err := GenerateWriter(&buf, Config{
		Scenario: ScenarioBaseline,
		Scale:    ScaleSmall,
		Seed:     42,
		Steps:    2,
		Layers:   3,
	}); err != nil {
		t.Fatalf("GenerateWriter(custom size): %v", err)
	}
	tr, err := parser.ParseReader(&buf)
	if err != nil {
		t.Fatalf("parse custom-size trace: %v", err)
	}
	steps, kernels := 0, 0
	for _, ev := range tr.Events {
		name := tr.EventName(ev)
		if strings.HasPrefix(name, "ProfilerStep#") {
			steps++
		}
		if ev.Kind == trace.KindKernel {
			kernels++
		}
	}
	if steps != 2 {
		t.Fatalf("ProfilerStep count = %d, want 2", steps)
	}
	// Per step with 3 layers: 4 fwd kernels/layer + 3 bwd mm kernels + 1 AllReduce (l=1) + AdamW.
	if want := 2 * (4*3 + 3 + 1 + 1); kernels != want {
		t.Fatalf("kernel count = %d, want %d", kernels, want)
	}
	if wantName := "synth-baseline-custom-steps2-layers3"; tr.TraceName != wantName {
		t.Fatalf("TraceName = %q, want %q", tr.TraceName, wantName)
	}
	if strings.Contains(tr.TraceName, "small") {
		t.Fatalf("custom TraceName should not contain misleading scale token 'small': %q", tr.TraceName)
	}

	// Verify GenerateDir also uses clean custom naming without misleading "small" token.
	dir := t.TempDir()
	paths, err := GenerateDir(dir, Config{
		Scenario: ScenarioBaseline,
		Scale:    ScaleSmall,
		Seed:     42,
		Steps:    2,
		Layers:   3,
	})
	if err != nil {
		t.Fatalf("GenerateDir(custom size): %v", err)
	}
	if len(paths) != 1 {
		t.Fatalf("expected 1 path, got %d", len(paths))
	}
	if base := filepath.Base(paths[0]); base != "baseline_custom_steps2_layers3.json" {
		t.Fatalf("custom filename = %q, want %q", base, "baseline_custom_steps2_layers3.json")
	}

	// Verify cluster-straggler and trend-creep reject Steps/Layers overrides.
	for _, sc := range []Scenario{ScenarioClusterStraggler, ScenarioTrendCreep} {
		if _, err := GenerateDir(t.TempDir(), Config{Scenario: sc, Steps: 10}); err == nil {
			t.Fatalf("expected error for %s with Steps override, got nil", sc)
		}
		if _, err := GenerateDir(t.TempDir(), Config{Scenario: sc, Layers: 4}); err == nil {
			t.Fatalf("expected error for %s with Layers override, got nil", sc)
		}
	}
}

func TestGenerateClusterStragglerDir(t *testing.T) {
	dir := t.TempDir()
	paths, err := GenerateDir(dir, Config{
		Scenario: ScenarioClusterStraggler,
		Scale:    ScaleSmall,
		Seed:     42,
		Ranks:    4,
	})
	if err != nil {
		t.Fatalf("GenerateDir(cluster-straggler): %v", err)
	}
	if len(paths) != 4 {
		t.Fatalf("expected 4 rank traces, got %d", len(paths))
	}
	for r, p := range paths {
		tr, err := parser.ParseFile(p)
		if err != nil {
			t.Fatalf("ParseFile(%s): %v", p, err)
		}
		if !tr.Stats.Gzipped || tr.Stats.TruncatedTail {
			t.Fatalf("rank %d unexpected stats: %+v", r, tr.Stats)
		}
		if !tr.DistributedInfo.HasInfo || tr.DistributedInfo.Rank != r || tr.DistributedInfo.WorldSize != 4 {
			t.Fatalf("rank %d bad distributedInfo: %+v", r, tr.DistributedInfo)
		}
	}
}

func TestGenerateTrendCreepDir(t *testing.T) {
	dir := t.TempDir()
	paths, err := GenerateDir(dir, Config{
		Scenario: ScenarioTrendCreep,
		Scale:    ScaleSmall,
		Seed:     42,
		Runs:     8,
	})
	if err != nil {
		t.Fatalf("GenerateDir(trend-creep): %v", err)
	}
	if len(paths) != 8 {
		t.Fatalf("expected 8 trend traces, got %d", len(paths))
	}
	for i, p := range paths {
		tr, err := parser.ParseFile(p)
		if err != nil {
			t.Fatalf("ParseFile(%s): %v", p, err)
		}
		if !tr.Stats.Gzipped || tr.Stats.TruncatedTail {
			t.Fatalf("run %d unexpected stats: %+v", i, tr.Stats)
		}
	}
}
