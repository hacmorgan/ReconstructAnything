# Live progress pane

Status: for the user's approval, 2026-11-12.

## Intent

When an agent drives a reconstruction, the user only learns how it is going by asking the agent,
or by waiting for `wait_for_experiment` to return. When Claude Code runs in tmux, the user wants a
pane beside the agent that keeps itself up to date (btop style): is the current run healthy and
how long has it got, where is the whole job up to, and is anything waiting on them. It should appear
on its own, without the agent having to remember anything, and go away when the job ends.

The same view must be available by hand (`reconstruct-anything watch`), for when Claude is not in
tmux on the engine host, for example over ssh from a laptop.

## Goals

- A live, read-only view of one job: budget, current run, experiments, anything awaiting the user.
- Opened automatically by the MCP server when it runs inside tmux; never otherwise.
- Closes when the job ends, or when the server that opened it goes away.
- One program for both the automatic pane and the manual command.

## Non-goals

- Controlling anything from the pane (cancel, approve): it only shows.
- Showing several jobs at once, or a jobs-root overview.
- A view on a machine other than the one holding the job (the manual command over ssh covers it).
- Replacing the MCP tools' own progress reporting to the agent.

## Anti-goals (a failure even if it works)

- The viewer writes to, locks, or slows a job: it must never be able to change an outcome, and the
  server and runs must behave identically with or without it.
- Touching the user's tmux beyond the one pane it made: no focus change, no unzooming, no killing a
  pane it cannot prove it owns, nothing on another tmux server.
- Stale panes: a status pane left behind after a crash, or a viewer running with nothing to watch
  (but see the accepted resurrect gap under Requirements).
- A wedged tmux server hanging an MCP tool call.

## Constraints

- tmux 3.4 or later (enzo has 3.8). `rich` is already installed (a dependency of the MCP SDK); it
  becomes a declared dependency if used.
- The server is launched by Claude Code over stdio and inherits `$TMUX` / `$TMUX_PANE` only when
  Claude runs inside tmux on the same machine. tmux on the user's laptop does not reach enzo
  over ssh.
- Claude Code runs tool calls in parallel, so two calls may try to open the pane at once.
- Tests must never reach the user's tmux server (see Test scenarios).
- The user runs tmux-resurrect on the laptop (not on enzo); it restores panes but re-runs only the
  commands on its list.

## Approaches considered

1. **The server opens the pane, and the viewer reads the job's files.** Chosen. The pane runs the
   same `watch` command a user runs by hand; it polls the job's records and the live run
   progress about once a second, read-only. One program, tested once; costs a cheap re-read
   of one job's records each second.
2. **The server pushes state to a passive viewer** over a pipe or socket. Instant updates and a
   single reader of the job files, but the viewer cannot run on its own (the manual view
   needs a second path), and a busy server stalls the display.
3. **A tool the agent calls to show progress.** Simplest, but depends on the agent remembering, and
   the user asked for it to just appear.

The tmux status line and popups were ruled out: too small for the run, budget and experiments.

The user picked approach 1 (2026-11-12).

## Domain components

```
  Claude Code (in tmux pane %A)
        │ stdio
        ▼
  MCP server ──── PaneHost ──tmux──► pane %B (marked as ours)
        │                               │ runs
        │ writes                         ▼
        ▼                          Watch (viewer) ──reads──► Job records, run progress
   Job directory ◄────────────────────────────────────────── (read-only)
                                    exits when: job ended │ server pid gone
```

- **Watch (the viewer).** `reconstruct-anything watch [--job JOB] [--server-pid PID]`. Reads one
  job's state on a fixed cadence and redraws a full-screen view. `--job` takes a job id or
  directory, like the storage commands; without it, the most recently updated open job under
  the jobs root. Exits when the job has ended (after showing the final state for about ten
  seconds), when `--server-pid` is given and that process is gone, or on Ctrl-C. Without
  `--server-pid` it runs until the job ends. If there is no such job, it says so and exits at
  once (this also closes a restored pane whose viewer is re-run).
- **Snapshot.** What the view draws, gathered read-only in one pass: the job header, the budget,
  the current run's progress, the experiment list, the waiting-on line, GPU and disk. Pure data,
  so the drawing can be tested from a snapshot alone.
- **PaneHost.** The server's only contact with tmux. It finds the pane the server was launched
  from, opens the companion pane beside it, recognises it again, and closes it. Every tmux
  command has a timeout inside an overall deadline; tmux failing or not answering is logged
  and treated as "no pane", never as an error to the agent.
- **Trigger.** The server asks PaneHost to show a job when a job is created (`create_job`) and
  when an experiment starts (`start_experiment`), so a resumed job gets a pane too. Showing a
  job that already has the pane is a no-op; showing a different job replaces the viewer in
  the same pane.

## What the view shows

From the top:

1. **Header**: job id, photo folder, and each hard limit as used/limit with a bar (iterations,
   wall hours, GPU-hours); "unlimited" where there is none. The job record only adds a run's
   usage when the run ends, so during a live run each bar shows the recorded usage plus the
   live run's share (elapsed time, and one iteration) as a visibly distinct segment.
2. **Current run** (when one is live): experiment number and stage, node *k* of *n*, current
   node name, elapsed, ETA (the estimate's expected value minus elapsed; "over estimate" once
   past it, and flagged more strongly once past the estimate's upper bound, which the budget
   rules use), the last one or two lines of the engine log, GPU utilisation, VRAM used and free
   disk. If the ledger says running but the engine's processes are gone and the server has not
   yet recorded the end, the section says so ("engine exited; waiting for the server to record
   it") instead of showing a live run.
3. **Waiting on** (when no run is live): what the job is waiting for, from the approvals and the
   ledger, not the experiment state alone (an approved experiment stays awaiting approval until
   it is started):
   - the latest approval request has no recorded decision: "your answer: <what is asked>"; for a
     relayed question (`approval.question-relayed`), "answer the agent in chat";
   - the latest request was approved and the experiment not yet started: "approved; agent to
     start experiment N";
   - otherwise "agent: last action <ledger event>, <time ago>".
4. **Experiments**: one line each, in order: number, stage, state, wall time, and a short note
   (failure category, or a headline metric when evaluated). Newest last; the oldest are dropped
   first when the pane is short.

It must stay legible at 60 columns and 20 rows; below that it shows a one-line summary.

## Requirements and invariants

- **Read-only.** The viewer never writes to the job directory, the jobs root or any lock file,
  and never takes a lock the server or runs take (job creation lock, GPU lock). If reading
  the live progress in the existing code path can record a run's end, the viewer needs a path
  that only reads. A job mid-write (a record replaced while being read) is skipped for that
  tick, not an error. The existing `status()` path finalises runs and can stop one at the disk
  floor, and the usual liveness probe briefly takes the run lock, so the viewer uses neither:
  it judges liveness from the recorded engine processes (pids, read from `/proc`) only.
- **Cheap.** About one refresh per second; GPU figures at most every two seconds, through
  `nvidia-smi`, and omitted where it is absent. The viewer must not measurably slow a run.
- **One pane per server.** Never two, even under parallel tool calls: opening is serialised per
  tmux window with a lock in the user's runtime directory.
- **Ownership.** The pane is marked with a tmux user option naming the app (and the server's pid)
  when created; the server finds it again by that mark and kills only a pane that still
  carries it.
- **Opening rules.** Open only when `$TMUX` and `$TMUX_PANE` are set and the server process is a
  descendant of that pane's process (an inherited `$TMUX_PANE` in another process tree is
  ignored). Target the pane by id, never "the current window". Split beside it without taking
  focus. If the window is zoomed, don't open (and say so in the log): splitting would unzoom
  it. Use the launching pane's working directory read from the process, not a tmux format
  (formats expand for the active pane, which may be a different one).
- **Gone means gone.** Before reusing the pane, query it: a missing pane, a dead pane (`remain-on-exit`)
  or a missing server means open a fresh one; a tmux that does not answer means skip this time,
  not open a second.
- **Closing.** The viewer exits when the job ends or the server pid disappears, which closes the
  pane (the viewer is the pane's command, run directly, with no shell left behind). On a clean
  shutdown the server also kills its marked pane. Nothing relies on the server's exit hooks
  alone, since a killed server skips them.
- **Resurrect.** Known gap, accepted by the user (2026-11-12): tmux-resurrect only re-runs
  commands on its `@resurrect-processes` list, which does not include the viewer, and it does
  not keep pane options, so a restored status pane comes back as a plain shell the server
  cannot prove it owns and will not close. Where the viewer is re-run (it is on the list), it
  finds its server gone and exits, closing the pane. The user does not use resurrect on enzo.
- **Switch off.** A config setting turns the automatic pane off (default on). The manual command
  is unaffected.

## Test scenarios

All tmux tests run on a private server (`env -u TMUX -u TMUX_PANE tmux -L <unique>`), and are
skipped when tmux is absent. No test may reach the user's tmux server.

- Drawing: snapshots for a fresh job, a live run, a run over its estimate, a job awaiting approval,
  an ended job, unlimited limits, a 60x20 and a 40x10 terminal.
- Viewer lifecycle: exits when the job ends (after the final view), when `--server-pid` dies, and
  at once for an unknown or ended job; tolerates a record replaced mid-read.
- Read-only: a viewer polling a job during a fake run leaves the job directory byte-identical
  and holds no lock files.
- Pane host, against a private tmux server: opens one pane beside the caller without changing the
  active pane; parallel opens yield one pane; reuse after a show; a different job replaces the
  viewer in the same pane; the user closes the pane and the next show opens a fresh one; a pane
  that lost its mark is never killed; a zoomed window gets no pane; an inherited `$TMUX_PANE`
  from another process tree gets no pane; a tmux that hangs past the deadline gives no pane and
  no error.
- Server: `create_job` and `start_experiment` show the job when in tmux and do nothing outside it;
  the config setting suppresses it; tool results are unchanged either way.
- Live check on enzo, with the user: Claude Code in tmux on enzo, a job run end to end, the pane
  opening, updating, surviving a window switch, and closing at job end.

## Decided by the user

- Show both the run's health and the whole job's progress (2026-11-12).
- The pane closes when the job ends; revisit after use (2026-11-12).
- The tmux-resurrect gap (a restored pane comes back as a plain shell) is accepted for now (2026-11-12).
- Approach 1: server-opened pane running the standalone viewer, which reads the job's files.

## My calls (for the user to check)

- Triggers are `create_job` and `start_experiment`; nothing on read-only tools.
- The final view stays about ten seconds after the job ends, then the pane closes.
- ETA is the experiment's estimate minus elapsed, not a per-node extrapolation.
- Manual `watch` without `--job` follows the most recently updated open job.
- Budget bars include the live run's share as a distinct segment.
- ETA uses the estimate's expected value; passing the upper bound is flagged separately.
- An engine that exited before the server recorded it is shown as such, not as a live run.
- "Waiting on you" means the latest approval request has no recorded decision, or a relayed
  question awaits an answer; an approved but unstarted experiment is the agent's move.
- A config switch to turn the automatic pane off, default on.

## Left to the builder

Pane size and side (beside, roughly a third of the width is the intent), the drawing library's
details, colours, how the server pid and job reach the viewer, how a different job replaces the
viewer, the exact refresh cadence within the bounds above, and where the pieces live in the
package.

## Prior art

abyss-trinity's companion pane (`~/devtools/lib/abyss_trinity/tmux_host.py`, read-only) solves the
same tmux problems: finding the caller's pane, splitting without focus, marking and re-finding
its pane, the per-window lock, timeouts, and inherited `$TMUX_PANE`. Its lessons are folded into
the requirements above; its rendering does not apply (it drives an editor, not a drawn view).
