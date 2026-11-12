# Live Progress Pane Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use devtools:subagent-driven-development (recommended) or devtools:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `reconstruct-anything watch` view of one job's progress, which the MCP server opens in a
tmux pane beside the agent when it runs inside tmux and which closes when the job ends.

**Architecture:** A read-only `watch` package: `snapshot` gathers one job's state from its files
(never through the runner's `status()`, which records run ends), `view` draws a snapshot with
`rich`, `app` loops and decides when to exit. A `pane` module is the server's only contact
with tmux: it splits one marked pane beside the server's own pane and runs `watch` in it.
The MCP server calls it after `create_job` and `start_experiment`, and closes it on shutdown.

**Tech Stack:** Python 3.12, uv, pydantic v2, `rich` (declared as a dependency, `rich>=13.9`),
tmux ≥ 3.4 via `subprocess`, pytest.

**Spec:** `docs/devtools/specs/2026-11-12-progress-pane-design.md`

## Global Constraints

- The viewer never writes under the jobs root and never takes `.run.lock`, `.create.lock` or the GPU
  lock (so no `run_is_live`, `try_run_lock`, `Runner.status`, `Runner.wait`, `check_disk_floor`).
- Jobs are opened with `Job.open(..., read_only=True)` / `Job.open_dir(..., read_only=True)` only.
- Refresh about once a second; GPU figures at most every 2 s; `nvidia-smi` absent → GPU omitted.
- Legible at 60×20; below that a one-line summary.
- Final view shown about 10 s after `job.ended`, then exit.
- One pane per server; tmux failures are logged and mean "no pane", never a tool error.
- Every tmux call has a timeout (2 s) inside an overall deadline per operation (5 s).
- Tests never reach the user's tmux server: every tmux test uses
  `env -u TMUX -u TMUX_PANE tmux -L ra-test-<uuid>` and is skipped when `tmux` is absent.
- Config: `[progress_pane]` table, `enabled = true` by default, in the same config file as
  `[storage]` (`~/.config/reconstruct-anything/config.toml`).
- Conventions: ruff (line length 100), pydantic v2 frozen + `extra="forbid"`, tuples, sparse
  why-only comments, TDD.

## Review Focus

1. **A job written mid-tick** (job.json replaced, ledger line half-written while the viewer reads):
   the tick is skipped and the last good frame stays; the viewer never exits on it. Test in Task 2.
2. **A running experiment whose run is on another host** (`run.host` ≠ this host): the run section
   says "runs on <host>" instead of raising. Test in Task 1.
3. **The user closes the pane, then the agent starts the next experiment:** a fresh pane opens; a
   pane id reused by tmux for an unrelated pane is never treated as ours (mark check). Test in
   Task 5.
4. **Parallel tool calls** (`create_job` and `start_experiment` in quick succession on two
   threads): one pane. Test in Task 5.
5. **The terminal resized very small mid-run:** one-line summary, no exception. Test in Task 3.

---

### Task 1: Read run progress without touching the run

**Goal:** A pure, read-only reading of a running experiment's progress, shared by the runner and
the viewer, plus whether its engine is still alive.

**Files:**
- Modify: `src/reconstruct_anything/experiments/meshroom_runner.py`
- Create: `src/reconstruct_anything/experiments/progress.py`
- Test: `tests/experiments/test_progress.py`

**Interfaces:**
- Produces, in `experiments/progress.py`:
  - `read_progress(experiment: Experiment, run_dir: Path, plan: RunPlan, state: ExperimentState, *, failure: Failure | None = None, result: RunResult | None = None) -> RunProgress`
    (the body of today's `MeshroomRunner._progress`, moved; the runner's `_progress` calls it).
  - `class LiveRun(BaseModel)` (frozen): `progress: RunProgress | None`, `engine_alive: bool | None`
    (None when not knowable), `elsewhere: str | None` (the host, when the run is on another).
  - `peek_run(experiment: Experiment, hostname: str = socket.gethostname()) -> LiveRun` — for a
    RUNNING experiment: reads `plan.json` and `engine.json` from `experiment.run.run_dir`, judges
    liveness with `_procs.process_alive(engine.pid, engine.start_ticks, engine.boot_id)`; never
    calls `run_is_live`, `check_disk_floor` or anything that writes.

- [ ] **Step 1: Write the failing tests** in `tests/experiments/test_progress.py`, reusing the
  fake-engine fixtures of `tests/experiments/test_meshroom_runner.py` (`fake_engine.py`,
  `fake_meshroom.py`) to get a job with a RUNNING experiment:

```python
def test_peek_reports_nodes_and_current_node(running_job):
    live = peek_run(get_experiment(running_job.job, running_job.experiment))
    assert live.engine_alive is True
    assert live.progress.nodes_total > 0 and live.progress.current_node is not None

def test_peek_leaves_the_job_byte_identical_and_takes_no_lock(running_job, tmp_path):
    before = tree_digest(running_job.job.paths.root)          # path -> sha256 of every file
    for _ in range(3):
        peek_run(get_experiment(running_job.job, running_job.experiment))
    assert tree_digest(running_job.job.paths.root) == before
    assert lock_is_free(running_job.job.paths.run_lock_file) is running_job.lock_was_free

def test_peek_sees_an_engine_that_exited_unrecorded(running_job):
    running_job.kill_engine()                                   # no status() call afterwards
    live = peek_run(get_experiment(running_job.job, running_job.experiment))
    assert live.engine_alive is False
    assert get_experiment(running_job.job, running_job.experiment).state == ExperimentState.RUNNING

def test_peek_names_the_host_of_a_run_elsewhere(running_job):
    live = peek_run(get_experiment(running_job.job, running_job.experiment), hostname="other")
    assert live.elsewhere is not None and live.progress is None
```

  `tree_digest` and `lock_is_free` (checks with `fcntl.flock(LOCK_EX | LOCK_NB)` on a fresh fd in a
  child process, so the test itself does not count as the viewer holding it) go in
  `tests/experiments/experiment_helpers.py`.

- [ ] **Step 2: Run** `uv run pytest tests/experiments/test_progress.py -v` — FAIL (import error).
- [ ] **Step 3: Move `_progress`'s body to `read_progress`; implement `LiveRun`, `peek_run`.**
- [ ] **Step 4: Run** `uv run pytest tests/experiments -q` — all pass (runner tests unchanged).
- [ ] **Step 5: Commit** `Read a run's progress without recording or locking anything`.

---

### Task 2: Snapshot of a job

**Goal:** Everything the view draws, gathered read-only in one pass, as plain data.

**Files:**
- Create: `src/reconstruct_anything/watch/__init__.py`, `src/reconstruct_anything/watch/snapshot.py`
- Test: `tests/watch/test_snapshot.py` (plus `tests/watch/__init__.py` if the suite needs it)

**Interfaces:**
- Consumes: `peek_run`, `LiveRun` (Task 1); `list_experiments`, `ExperimentState`,
  `APPROVAL_REQUESTED` (`experiments/experiment.py`); `APPROVAL_RECORDED`, `Job`
  (`job/`); `RELAYED_QUESTION` (`mcp/approvals.py` — move the constant to `job/` if importing
  `mcp` from `watch` would be circular); `JOB_ENDED` (`storage/retention.py`).
- Produces, in `watch/snapshot.py` (all frozen pydantic models):
  - `BudgetBar`: `name: Literal["iterations", "wall hours", "GPU-hours"]`, `recorded: float`,
    `live: float`, `limit: float | None` (None = unlimited).
  - `RunView`: `experiment: int`, `stage: str`, `nodes_done: int`, `nodes_total: int`,
    `current_node: str | None`, `elapsed_seconds: float`, `expected_seconds: float | None`,
    `upper_seconds: float | None`, `log_tail: tuple[str, ...]` (≤ 2 lines),
    `free_bytes: int | None`, `engine_exited: bool`, `elsewhere: str | None`.
  - `ExperimentLine`: `id: int`, `stage: str`, `state: str`, `wall_seconds: float | None`,
    `note: str` (failure category, or headline metric when evaluated, else "").
  - `GpuReading`: `utilisation_pct: int`, `vram_used_bytes: int`, `vram_total_bytes: int`.
  - `Snapshot`: `job_id: str`, `data_path: str`, `bars: tuple[BudgetBar, ...]`,
    `run: RunView | None`, `waiting_on: str | None`, `experiments: tuple[ExperimentLine, ...]`,
    `gpu: GpuReading | None`, `ended_at: datetime | None`, `taken_at: datetime`.
  - `take_snapshot(job_dir: Path, *, now: datetime, gpu: GpuReading | None) -> Snapshot`
    — raises `SnapshotUnavailable` (new exception) when the job cannot be read this tick.
  - `read_gpu() -> GpuReading | None` — one `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total`
    call with a 2 s timeout; None on any failure.

Rules the tests pin (from the spec):
- Bars: `recorded` from `job.record.budget.usage`; with a live run, `live` is 1 iteration, its
  elapsed hours for wall hours, and its elapsed hours for GPU-hours; otherwise 0.
- ETA inputs: `expected_seconds`/`upper_seconds` from the experiment's `record.estimate.time_seconds`
  (`Bound.expected`, `Bound.upper`), None without an estimate.
- `waiting_on` (only when no run is live), in this order:
  1. the latest `APPROVAL_REQUESTED` or `RELAYED_QUESTION` ledger entry is newer than the latest
     `APPROVAL_RECORDED` entry for the same subject (same experiment, or same question): for a
     request, `"your answer: start experiment N (<expected> h expected)"`; for a relayed
     question, `"answer the agent in chat"`;
  2. the latest `APPROVAL_RECORDED` for an experiment is `approved` and that experiment is still
     `awaiting-approval`: `"approved; agent to start experiment N"`;
  3. otherwise `"agent: last action <action>, <n> min ago"` from the last ledger entry.
- `ended_at`: timestamp of the `JOB_ENDED` entry, else None.

- [ ] **Step 1: Write failing tests**, building jobs with the helpers in
  `tests/experiments/experiment_helpers.py` / `tests/mcp/conftest.py` (`make_services`, `FakeRunner`):

```python
def test_fresh_job_has_bars_and_no_run(fresh_job):
    snap = take_snapshot(fresh_job.paths.root, now=NOW, gpu=None)
    assert [b.name for b in snap.bars] == ["iterations", "wall hours", "GPU-hours"]
    assert snap.bars[0].limit == 20 and snap.run is None and snap.ended_at is None

def test_unlimited_limit_is_none(job_with_unlimited_gpu): ...  # bars[2].limit is None
def test_live_run_adds_its_share_to_the_bars(running_job): ...  # bars[0].live == 1, bars[1].live > 0
def test_live_run_view_carries_estimate_bounds(running_job): ...  # expected/upper from record.estimate
def test_engine_exited_unrecorded_is_flagged(running_job_engine_dead): ...  # run.engine_exited
def test_pending_request_is_waiting_on_the_user(awaiting_job): ...  # waiting_on startswith "your answer"
def test_relayed_question_is_waiting_on_the_user(relayed_job): ...  # "answer the agent in chat"
def test_approved_unstarted_is_the_agents_move(approved_job): ...  # "approved; agent to start experiment 1"
def test_declined_request_is_not_waiting(declined_job): ...        # startswith "agent: last action"
def test_ended_job_has_ended_at(ended_job): ...
def test_job_file_mid_replace_is_unavailable(fresh_job): ...       # truncate job.json -> SnapshotUnavailable
def test_snapshot_writes_nothing(running_job): ...                 # tree_digest unchanged
def test_read_gpu_without_nvidia_smi_is_none(monkeypatch): ...     # PATH emptied -> None
```

- [ ] **Step 2: Run** `uv run pytest tests/watch/test_snapshot.py -v` — FAIL.
- [ ] **Step 3: Implement** `watch/snapshot.py` per the interfaces and rules above.
- [ ] **Step 4: Run** `uv run pytest tests/watch -q` — PASS.
- [ ] **Step 5: Commit** `Snapshot a job's progress for the watch view`.

---

### Task 3: Draw a snapshot

**Goal:** A pure function from a snapshot and a terminal size to what the pane shows.

**Files:**
- Create: `src/reconstruct_anything/watch/view.py`
- Modify: `pyproject.toml` (add `"rich>=13.9"` to `dependencies`; `uv lock`)
- Test: `tests/watch/test_view.py`

**Interfaces:**
- Consumes: `Snapshot` and its parts (Task 2).
- Produces: `render(snapshot: Snapshot, width: int, height: int) -> rich.console.RenderableType`
  and `render_text(snapshot: Snapshot, width: int, height: int) -> str` (renders through a
  `rich.console.Console(width=width, height=height, file=io.StringIO(), color_system=None)`;
  used by tests and by nothing else).

Layout per spec "What the view shows": header with job id, photo folder and one bar per
`BudgetBar` (recorded and live segments distinct; `used/limit`, "unlimited" when `limit is None`);
run section or `waiting_on` line; experiments newest last, dropping the oldest to fit `height`.
ETA text: `"ETA ~<m> min"` while `elapsed < expected`; `"over estimate"` past expected;
`"past upper bound"` past upper. Below 60×20: one line,
`"<job_id> · <state of run or waiting_on> · <iterations used>/<limit>"`.

- [ ] **Step 1: Write failing tests** with hand-built `Snapshot`s (no job on disk):

```python
def test_live_run_shows_node_progress_and_eta():
    text = render_text(snap(run=run(nodes_done=3, nodes_total=9, elapsed=600, expected=1800)), 80, 30)
    assert "3/9" in text and "ETA ~20 min" in text and "FeatureMatching_1" in text

def test_over_estimate_and_past_upper_bound():
    assert "over estimate" in render_text(snap(run=run(elapsed=2000, expected=1800, upper=3600)), 80, 30)
    assert "past upper bound" in render_text(snap(run=run(elapsed=4000, expected=1800, upper=3600)), 80, 30)

def test_engine_exited_is_said_plainly():
    assert "engine exited; waiting for the server to record it" in render_text(snap(run=run(engine_exited=True)), 80, 30)

def test_waiting_on_shown_without_a_run():
    assert "your answer: start experiment 4" in render_text(snap(waiting_on="your answer: start experiment 4 (0.5 h expected)"), 80, 30)

def test_unlimited_bar_says_unlimited(): ...
def test_experiments_drop_oldest_to_fit(): ...      # 30 lines at 80x20: last id present, first absent
def test_fits_60x20(): ...                          # every rendered line <= 60 chars, <= 20 lines
def test_tiny_terminal_gives_one_line(): ...        # 40x10 -> exactly one non-empty line
def test_ended_job_says_ended(): ...
```

- [ ] **Step 2: Run** `uv run pytest tests/watch/test_view.py -v` — FAIL.
- [ ] **Step 3: Implement** `watch/view.py`; add the dependency.
- [ ] **Step 4: Run** `uv run pytest tests/watch -q` — PASS.
- [ ] **Step 5: Commit** `Draw the watch view`.

---

### Task 4: The `watch` command

**Goal:** `reconstruct-anything watch [--job JOB] [--server-pid PID]` refreshes the view and exits
at the right moments.

**Files:**
- Create: `src/reconstruct_anything/watch/app.py`
- Modify: `src/reconstruct_anything/cli.py` (new subcommand; module docstring usage line)
- Test: `tests/watch/test_app.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `take_snapshot`, `read_gpu`, `SnapshotUnavailable` (Task 2); `render` (Task 3);
  `cli._job_dir`-style resolution of `--job` (job directory or id under the configured jobs root;
  reuse the existing helper the storage commands use); `job_records` (`experiments/service.py`).
- Produces:
  - `run_watch(job_dir: Path, *, server_pid: int | None, refresh_seconds: float = 1.0, linger_seconds: float = 10.0, clock=time.monotonic, sleep=time.sleep, console: Console | None = None) -> int`
    — returns 0 on job end or server gone, 130 on Ctrl-C.
  - `default_job(jobs_root: Path) -> Path | None` — the open (no `job.ended`) job with the newest
    ledger entry; None if there is none.
  - `server_alive(pid: int) -> bool` — `/proc/<pid>` exists and is not a zombie.

Behaviour: unknown job or no open job → print `"no job to watch"` (or which job is unknown) to
stderr, return 1 at once. `SnapshotUnavailable` → keep the last frame. GPU read at most every 2 s.
Job ended → show the final frame for `linger_seconds`, return 0. `server_pid` given and gone →
return 0 at once.

- [ ] **Step 1: Write failing tests** (inject `clock`/`sleep`, a recording `console`):

```python
def test_exits_after_linger_when_job_ends(ended_job): ...        # returns 0; slept >= linger
def test_exits_when_server_pid_is_gone(fresh_job): ...           # dead pid -> 0, no linger
def test_unknown_job_exits_at_once(tmp_path, capsys): ...        # returns 1, "no job" on stderr
def test_unreadable_tick_keeps_last_frame(fresh_job): ...        # corrupt job.json for one tick, still running
def test_default_job_picks_newest_open_job(jobs_root_with_three): ...
def test_cli_watch_parses_job_and_server_pid(monkeypatch): ...   # tests/test_cli.py, run_watch stubbed
```

- [ ] **Step 2: Run** `uv run pytest tests/watch/test_app.py tests/test_cli.py -v` — FAIL.
- [ ] **Step 3: Implement** `watch/app.py` with `rich.live.Live(screen=True)`; wire the CLI.
- [ ] **Step 4: Run** `uv run pytest tests/watch tests/test_cli.py -q` — PASS. Then by hand:
  `uv run reconstruct-anything watch --job <a test job dir>` renders and Ctrl-C exits.
- [ ] **Step 5: Commit** `Add the watch command`.

---

### Task 5: The tmux pane host

**Goal:** Open, reuse, replace and close one marked pane beside the server's own pane, safely.

**Files:**
- Create: `src/reconstruct_anything/watch/tmux.py`, `src/reconstruct_anything/watch/pane.py`
- Test: `tests/watch/test_pane.py`, `tests/watch/tmux_server.py` (private-server fixture)

**Interfaces:**
- Produces, `watch/tmux.py`:
  - `class Tmux` (frozen dataclass): `socket: str | None` (the first comma field of `$TMUX`,
    passed as `-S`; None = default),
    `server_args: tuple[str, ...] = ()` (tests pass `("-L", name)`), `timeout: float = 2.0`.
  - `Tmux.run(*args: str, deadline: float) -> TmuxResult` where `TmuxResult` has
    `ok: bool`, `stdout: str`, `gone: bool` ("can't find pane", "no server running", failed
    connect), `timed_out: bool`. Never raises for tmux failures.
- Produces, `watch/pane.py`:
  - `PANE_MARK = "@reconstruct-anything-pane"` (value: the server's pid).
  - `class PaneHost`: `__init__(self, tmux: Tmux, caller_pane: str, command: Callable[[str], list[str]], lock_dir: Path)`;
    `show(self, job_id: str) -> None`; `close(self) -> None`.
  - `PaneHost.from_environment(command: Callable[[str], list[str]], *, environ=os.environ, pid=os.getpid()) -> PaneHost | None`
    — None unless `$TMUX` and `$TMUX_PANE` are set and `pid` descends from
    `#{pane_pid}` of `$TMUX_PANE` (walk `/proc/<pid>/stat` parents).
  - `watch_command(jobs_root: Path, config: Path | None) -> Callable[[str], list[str]]` — builds
    `[str(Path(sys.executable).parent / "reconstruct-anything"), "watch", "--job", <job dir>, "--server-pid", <pid>]`
    (the console script of the server's own environment; plus `--config` when given); run
    directly, no shell, so the pane closes when it exits.

`show` (under an flock at `lock_dir / f"pane-{sha256(socket)[:12]}-{window_id}.lock"`, `lock_dir`
= `$XDG_RUNTIME_DIR`, else `tempfile.gettempdir()`):
1. Query the caller pane with `display-message -p -t %caller '#{pane_id} #{window_id} #{window_zoomed_flag}'`;
   if the returned `pane_id` ≠ caller → no pane (caller gone). Zoomed → log, no pane.
2. Find our pane: `list-panes -t <window> -F '#{pane_id} #{pane_dead} #{@reconstruct-anything-pane}'`
   — a live pane whose mark equals our pid.
3. Found and showing the same job → nothing. Found, other job → `respawn-pane -k -t %ours <cmd>`.
4. None → `split-window -h -d -l 34% -P -F '#{pane_id}' -t %caller -c <caller cwd from /proc> <cmd>`
   (cwd `#` doubled), then `set-option -p -t %new @reconstruct-anything-pane <pid>`.
5. Any timeout → give up this call without opening (unknown ≠ gone).

`close`: find our pane by mark as in step 2 and `kill-pane` it; nothing if the mark is not ours.

- [ ] **Step 1: Write failing tests** against a private server started by the fixture
  (`tmux -L ra-test-<uuid> -f /dev/null new-session -d -x 200 -y 50`, killed in teardown with
  `kill-server` on that `-L` only), with `command` = `["sleep", "600"]`-style stubs:

```python
def test_show_opens_one_pane_beside_the_caller_without_focus(tmux_server): ...
    # panes: 2; active pane still the caller; new pane carries the mark
def test_show_twice_same_job_keeps_one_pane(tmux_server): ...
def test_show_other_job_respawns_same_pane(tmux_server): ...      # same pane id, new command
def test_user_closed_pane_is_reopened(tmux_server): ...           # kill-pane ours, show -> new pane
def test_unmarked_pane_is_never_killed(tmux_server): ...          # clear mark, close() -> pane survives
def test_zoomed_window_gets_no_pane(tmux_server): ...
def test_parallel_shows_open_one_pane(tmux_server): ...           # 8 threads call show()
def test_hung_tmux_gives_no_pane_and_no_error(tmp_path): ...      # tmux = a script that sleeps 10
def test_from_environment_without_tmux_is_none(): ...
def test_from_environment_with_foreign_tmux_pane_is_none(tmux_server): ...  # pid not a descendant
```

- [ ] **Step 2: Run** `uv run pytest tests/watch/test_pane.py -v` — FAIL.
- [ ] **Step 3: Implement** `watch/tmux.py` and `watch/pane.py`.
- [ ] **Step 4: Run** `uv run pytest tests/watch -q` — PASS; confirm with `tmux ls` that the
  user's server shows no new panes or sessions.
- [ ] **Step 5: Commit** `Open the watch view in a marked tmux pane beside the server`.

---

### Task 6: Wire the pane into the server

**Goal:** The server shows the job's pane after `create_job` and `start_experiment` when in tmux,
honours the config switch, and closes the pane on shutdown.

**Files:**
- Modify: `src/reconstruct_anything/mcp/services.py` (field + method),
  `src/reconstruct_anything/mcp/server.py` (`serve`), `src/reconstruct_anything/mcp/job_creation.py`,
  `src/reconstruct_anything/mcp/tools_experiments.py`, `src/reconstruct_anything/storage/policy.py`
  (or a new `config.py` beside it: `load_pane_enabled(path: Path | None) -> bool` reading
  `[progress_pane] enabled`), `docs/development.md` (live-check steps), `README.md` (one line).
- Test: `tests/mcp/test_progress_pane.py`

**Interfaces:**
- Consumes: `PaneHost`, `watch_command` (Task 5).
- Produces: `Services.progress_pane: PaneHost | None = None` and
  `Services.show_progress(job_id: str) -> None` (no-op when None; catches and logs every
  exception, so a tool result never changes because of the pane).

`serve`: if `load_pane_enabled(config)`, `PaneHost.from_environment(watch_command(...))` into
`Services`; `try: build_server(services).run("stdio") finally: pane.close()`. Call
`services.show_progress(job_id)` after a successful `create_job` (the created job's id) and a
successful `start_experiment`.

- [ ] **Step 1: Write failing tests** through `tests/mcp/mcp_client.py` with a recording fake
  `PaneHost` (`shown: list[str]`, `closed: bool`):

```python
def test_create_job_shows_the_new_job(services_with_pane): ...       # shown == [job_id]
def test_start_experiment_shows_the_job(services_with_pane): ...
def test_no_pane_outside_tmux_changes_nothing(services): ...         # same tool results, no error
def test_pane_failure_never_reaches_the_tool_result(services_with_failing_pane): ...
def test_config_switch_disables_the_pane(tmp_path): ...              # enabled = false -> False
def test_config_default_is_enabled(tmp_path): ...
```

- [ ] **Step 2: Run** `uv run pytest tests/mcp/test_progress_pane.py -v` — FAIL.
- [ ] **Step 3: Implement**; add live-check steps to `docs/development.md` (pane opens beside
  Claude in tmux on enzo, updates during a run, survives a window switch, closes at job end;
  `watch` by hand over ssh), and one README line under the pitch's feature list.
- [ ] **Step 4: Run** `uv run pytest -q` and `uv run ruff check . && uv run ruff format --check .` — all pass.
- [ ] **Step 5: Commit** `Show the job's progress pane from the MCP server`.

---

### Task 7: Coverage

**Goal:** The new and changed modules are covered where it matters.

- [ ] **Step 1:** `uv run pytest --cov=reconstruct_anything.watch --cov=reconstruct_anything.experiments.progress --cov-report=term-missing tests/watch tests/experiments/test_progress.py tests/mcp/test_progress_pane.py`
- [ ] **Step 2:** Add tests for uncovered branches that a user would hit (exit paths, tmux
  failure classifications, waiting-on rules); skip defensive one-liners.
- [ ] **Step 3:** Full suite and ruff pass; commit `Cover the progress pane's remaining paths`.
