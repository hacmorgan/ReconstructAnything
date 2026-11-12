from datetime import UTC, datetime

from reconstruct_anything.watch.snapshot import (
    BudgetBar,
    ExperimentLine,
    GpuReading,
    RunView,
    Snapshot,
)
from reconstruct_anything.watch.view import _run_rows, render_text

NOW = datetime(2026, 11, 12, tzinfo=UTC)


def run(
    *,
    nodes_done=3,
    nodes_total=9,
    elapsed=600.0,
    expected=1800.0,
    upper=3600.0,
    engine_exited=False,
    elsewhere=None,
):
    return RunView(
        experiment=2,
        stage="sfm",
        nodes_done=nodes_done,
        nodes_total=nodes_total,
        current_node="FeatureMatching_1",
        elapsed_seconds=elapsed,
        expected_seconds=expected,
        upper_seconds=upper,
        log_tail=("matching pair 4", "matching pair 5"),
        free_bytes=50 * 2**30,
        engine_exited=engine_exited,
        elsewhere=elsewhere,
    )


def snap(*, run=None, waiting_on=None, limit=10.0, experiments=(), ended=False):
    live = 0 if run is None else 1
    return Snapshot(
        job_id="job-abc",
        data_path="/photos/site",
        bars=(
            BudgetBar(name="iterations", recorded=2, live=live, limit=limit),
            BudgetBar(
                name="wall hours", recorded=1.5, live=0.2, limit=None if limit is None else 8
            ),
            BudgetBar(name="GPU-hours", recorded=1.0, live=0.2, limit=None),
        ),
        run=run,
        waiting_on=waiting_on,
        experiments=experiments,
        gpu=GpuReading(utilisation_pct=87, vram_used_bytes=4 * 2**30, vram_total_bytes=8 * 2**30),
        ended_at=NOW if ended else None,
        taken_at=NOW,
    )


def lines_of(count):
    return tuple(
        ExperimentLine(id=i, stage=f"stage{i:02d}", state="evaluated", wall_seconds=60, note="")
        for i in range(1, count + 1)
    )


def test_live_run_shows_node_progress_and_eta():
    text = render_text(snap(run=run()), 80, 30)
    assert "3/9" in text and "ETA ~20 min" in text and "FeatureMatching_1" in text
    assert "matching pair 5" in text and "87%" in text


def test_eta_rounds_to_nearest_minute_minimum_one():
    assert "ETA ~1 min" in render_text(snap(run=run(elapsed=1790)), 80, 30)
    assert "ETA ~3 min" in render_text(snap(run=run(elapsed=1630)), 80, 30)


def test_over_estimate_and_past_upper_bound():
    assert "over estimate" in render_text(snap(run=run(elapsed=2000)), 80, 30)
    assert "past upper bound" in render_text(snap(run=run(elapsed=4000)), 80, 30)


def test_past_upper_bound_is_marked_beyond_colour():
    over = render_text(snap(run=run(elapsed=2000)), 80, 30)
    past = render_text(snap(run=run(elapsed=4000)), 80, 30)
    assert "! past upper bound" in past and "!" not in over


def test_past_upper_bound_is_bold_red_and_over_estimate_yellow():
    def style_of(elapsed, phrase):
        text = _run_rows(run(elapsed=elapsed), None)[2]
        (span,) = [s for s in text.spans if text.plain[s.start : s.end].endswith(phrase)]
        return str(span.style)

    assert style_of(4000, "past upper bound") == "bold red"
    assert style_of(2000, "over estimate") == "yellow"


def test_title_is_the_bare_job_id():
    rows = render_text(snap(), 80, 30).splitlines()
    assert rows[0].strip() == "job-abc"
    assert render_text(snap(ended=True), 80, 30).splitlines()[0].strip() == "job-abc  job ended"


def test_engine_exited_is_said_plainly():
    text = render_text(snap(run=run(engine_exited=True)), 80, 30)
    assert "engine exited; waiting for the server to record it" in text
    assert "ETA" not in text


def test_run_elsewhere_says_only_the_host():
    text = render_text(snap(run=run(elsewhere="enzo")), 80, 30)
    assert "runs on enzo" in text
    assert "FeatureMatching_1" not in text and "ETA" not in text


def test_waiting_on_shown_without_a_run():
    text = render_text(snap(waiting_on="your answer: start experiment 4 (0.5 h expected)"), 80, 30)
    assert "your answer: start experiment 4" in text


def test_unlimited_bar_says_unlimited():
    assert "unlimited" in render_text(snap(limit=None), 80, 30)


def test_live_segment_differs_by_glyph_not_colour():
    text = render_text(snap(run=run()), 80, 30)
    iterations = next(line for line in text.splitlines() if "iterations" in line)
    assert "█" in iterations and "▒" in iterations and "3/10" in iterations


def test_experiments_drop_oldest_to_fit():
    text = render_text(snap(experiments=lines_of(30)), 80, 20)
    assert "stage30" in text and "stage01" not in text
    assert len(text.splitlines()) <= 20


def test_fits_60x20():
    text = render_text(snap(run=run(), experiments=lines_of(30), waiting_on="x" * 100), 60, 20)
    rows = text.splitlines()
    assert len(rows) <= 20 and all(len(row) <= 60 for row in rows)


def test_tiny_terminal_gives_one_line():
    text = render_text(snap(run=run()), 40, 10)
    rows = [row for row in text.splitlines() if row.strip()]
    assert len(rows) == 1 and "job-abc" in rows[0] and "3/10" in rows[0]


def test_tiny_terminal_waiting_and_unlimited():
    text = render_text(snap(waiting_on="agent: idle", limit=None), 59, 30)
    assert "agent: idle" in text and "unlimited" in text


def test_ended_job_says_ended():
    assert "job ended" in render_text(snap(ended=True), 80, 30)


def test_tiny_terminal_says_what_the_run_is_doing():
    assert "engine exited" in render_text(snap(run=run(engine_exited=True)), 50, 10)
    assert "runs on enzo" in render_text(snap(run=run(elsewhere="enzo")), 50, 10)
    assert "job ended" in render_text(snap(ended=True), 50, 10)


def test_tiny_terminal_shortens_a_long_state_so_the_budget_survives():
    text = render_text(snap(waiting_on="x" * 100), 40, 10)
    assert "…" in text and "2/10" in text
