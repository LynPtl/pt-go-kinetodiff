package synth

import (
	"bytes"
	"testing"

	"github.com/LynPtl/pt-go-kinetodiff/internal/analyze"
	"github.com/LynPtl/pt-go-kinetodiff/internal/parser"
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
