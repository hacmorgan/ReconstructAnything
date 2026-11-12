"""Draw a `Snapshot` as the pane's content: a pure function of the snapshot and terminal size.

Below `MIN_WIDTH` x `MIN_HEIGHT` the pane degrades to a single summary line. State is never
carried by colour alone: the live share of a bar uses a different glyph from the recorded share.
"""

from __future__ import annotations

import io

from rich.console import Console, Group, RenderableType
from rich.text import Text

from .snapshot import BudgetBar, ExperimentLine, GpuReading, RunView, Snapshot

MIN_WIDTH = 60
MIN_HEIGHT = 20
BAR_CELLS = 12
RECORDED_GLYPH = "█"
LIVE_GLYPH = "▒"
EMPTY_GLYPH = "░"
GIB = 2**30


def render(snapshot: Snapshot, width: int, height: int) -> RenderableType:
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        rows = [_summary(snapshot, width)]
    else:
        rows = _rows(snapshot, height)
    return Group(*(_fit(row) for row in rows))


def render_text(snapshot: Snapshot, width: int, height: int) -> str:
    out = io.StringIO()
    Console(width=width, height=height, file=out, color_system=None).print(
        render(snapshot, width, height)
    )
    return out.getvalue()


def _fit(row: Text) -> Text:
    row.no_wrap = True
    row.overflow = "crop"
    return row


def _summary(snapshot: Snapshot, width: int) -> Text:
    run = snapshot.run
    if run is None:
        state = snapshot.waiting_on or "idle"
    elif run.elsewhere:
        state = f"runs on {run.elsewhere}"
    elif run.engine_exited:
        state = "engine exited"
    else:
        state = f"running experiment {run.experiment} {run.stage}"
    iterations = next((bar for bar in snapshot.bars if bar.name == "iterations"), None)
    tail = "" if iterations is None else f" · {_used_over_limit(iterations)}"
    if snapshot.ended_at:
        tail += " · job ended"
    # The state is the long part; shorten it so the budget figure is never the part cropped.
    room = max(0, width - len(snapshot.job_id) - len(tail) - len(" · "))
    if len(state) > room:
        state = state[: max(0, room - 1)] + "…"
    return Text(f"{snapshot.job_id} · {state}{tail}")


def _rows(snapshot: Snapshot, height: int) -> list[Text]:
    head = [_title(snapshot), Text(snapshot.data_path, style="dim"), *map(_bar, snapshot.bars)]
    body = _run_rows(snapshot.run, snapshot.gpu) if snapshot.run else _waiting_rows(snapshot)
    fixed = [*head, Text(""), *body, Text("")][:height]
    room = height - len(fixed)
    shown = snapshot.experiments[-room:] if room > 0 else ()
    return [*fixed, *(_experiment_row(line) for line in shown)]


def _title(snapshot: Snapshot) -> Text:
    title = Text(snapshot.job_id, style="bold")
    if snapshot.ended_at is not None:
        title.append("  job ended", style="bold red")
    return title


def _used_over_limit(bar: BudgetBar) -> str:
    used = bar.recorded + bar.live
    fmt = "g" if bar.name == "iterations" else ".1f"
    limit = "unlimited" if bar.limit is None else format(bar.limit, fmt)
    return f"{format(used, fmt)}/{limit}"


def _bar(bar: BudgetBar) -> Text:
    row = Text(f"{bar.name:<11}")
    if bar.limit is None or bar.limit <= 0:
        row.append(" " * (BAR_CELLS + 2))
    else:
        recorded = min(BAR_CELLS, round(bar.recorded / bar.limit * BAR_CELLS))
        live = min(BAR_CELLS - recorded, round(bar.live / bar.limit * BAR_CELLS))
        if bar.live > 0 and live == 0 and recorded < BAR_CELLS:
            live = 1
        row.append("[")
        row.append(RECORDED_GLYPH * recorded, style="green")
        row.append(LIVE_GLYPH * live, style="yellow")
        row.append(EMPTY_GLYPH * (BAR_CELLS - recorded - live), style="dim")
        row.append("]")
    row.append(f" {_used_over_limit(bar)}")
    return row


def _run_rows(run: RunView, gpu: GpuReading | None) -> list[Text]:
    if run.elsewhere:
        return [Text(f"runs on {run.elsewhere}")]
    title = Text(f"experiment {run.experiment} · {run.stage}", style="bold")
    if run.engine_exited:
        return [title, Text("engine exited; waiting for the server to record it", style="red")]
    rows = [
        title,
        Text(f"node {run.nodes_done}/{run.nodes_total} {run.current_node or ''}".rstrip()),
        _timing(run),
        *(Text(line, style="dim") for line in run.log_tail),
    ]
    stats = []
    if gpu is not None:
        stats.append(f"GPU {gpu.utilisation_pct}%")
        stats.append(f"VRAM {gpu.vram_used_bytes / GIB:.1f}/{gpu.vram_total_bytes / GIB:.1f} GiB")
    if run.free_bytes is not None:
        stats.append(f"disk free {run.free_bytes / GIB:.0f} GiB")
    if stats:
        rows.append(Text(" · ".join(stats)))
    return rows


def _timing(run: RunView) -> Text:
    row = Text(f"elapsed {_duration(run.elapsed_seconds)}")
    eta, style = _eta(run)
    if eta:
        row.append(" · ")
        row.append(eta, style=style)
    return row


def _eta(run: RunView) -> tuple[str, str]:
    """The ETA text and its style. "past upper bound" leads with "!" so it stands out without
    colour."""
    if run.expected_seconds is None:
        return "", ""
    if run.upper_seconds is not None and run.elapsed_seconds >= run.upper_seconds:
        return "! past upper bound", "bold red"
    if run.elapsed_seconds >= run.expected_seconds:
        return "over estimate", "yellow"
    minutes = max(1, round((run.expected_seconds - run.elapsed_seconds) / 60))
    return f"ETA ~{minutes} min", ""


def _waiting_rows(snapshot: Snapshot) -> list[Text]:
    return [Text(f"waiting on: {snapshot.waiting_on or 'nothing recorded'}")]


def _experiment_row(line: ExperimentLine) -> Text:
    wall = "-" if line.wall_seconds is None else _duration(line.wall_seconds)
    return Text(f"#{line.id} {line.stage} {line.state} {wall} {line.note}".rstrip())


def _duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes >= 60:
        return f"{minutes // 60}h{minutes % 60:02d}m"
    return f"{minutes}m{int(seconds % 60):02d}s"
