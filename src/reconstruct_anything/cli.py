"""`reconstruct-anything`: the MCP server, and the storage commands a user can run without the
agent (spec 3.6).

    reconstruct-anything serve   [--config FILE] [--jobs-root DIR]
    reconstruct-anything usage   --job JOB
    reconstruct-anything prune   --job JOB [--experiment N ...] [--dry-run | --apply]
    reconstruct-anything pin     --job JOB N --reason TEXT
    reconstruct-anything unpin   --job JOB N --reason TEXT
    reconstruct-anything archive --job JOB [--dry-run]
    reconstruct-anything restore --job JOB
    reconstruct-anything watch   [--config FILE] [--job JOB] [--server-pid PID]

`serve` runs the MCP server over stdio for an MCP client (Claude Code) to launch. JOB is a job
directory, or a job id under the configured hot root. `prune` is a dry run unless
`--apply` is given: deletion happens only on request. Every change is ledgered as the user's.
`watch` is a read-only live view of a job (the newest open one without `--job`); it exits when the
job ends, or when `--server-pid` is gone.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .job import Job
from .storage import format_bytes, job_usage, load_policy
from .storage.archive import ArchiveError, archive_job, kept_folders, restore_job
from .storage.prune import PruneRefusedError, plan_prune, prune
from .storage.retention import pin_experiment, retention, unpin_experiment

DEFAULT_REASON = "requested from the command line"


def _resolve_job(spec: str, config: Path | None) -> tuple[Path | None, str]:
    """The job directory for `spec`, or None with what to tell the user."""
    path = Path(spec).expanduser()
    if (path / "job.json").is_file():
        return path, ""
    jobs_root = load_policy(config).jobs_root
    if (jobs_root / spec / "job.json").is_file():
        return jobs_root / spec, ""
    return None, f"no job at {path} and no job {spec!r} under {jobs_root}"


def open_job(spec: str, config: Path | None, *, read_only: bool = False) -> Job:
    """`read_only` for commands that change nothing: job.json is not rewritten even when the
    ledger is ahead of it."""
    path, problem = _resolve_job(spec, config)
    if path is None:
        raise SystemExit(problem)
    return Job.open_dir(path, read_only=read_only)


def _watch(args: argparse.Namespace) -> int:
    from .watch.app import default_job, run_watch

    if args.job is None:
        path, unreadable = default_job(load_policy(args.config).jobs_root)
        problem = "no job to watch" + (f" ({unreadable} unreadable)" if unreadable else "")
    else:
        path, problem = _resolve_job(args.job, args.config)
    if path is None:
        print(problem, file=sys.stderr)
        return 1
    return run_watch(path, server_pid=args.server_pid)


def _usage(job: Job, _: argparse.Namespace) -> int:
    usage = job_usage(job.paths)
    state = retention(job)
    print(f"job {job.id}: {format_bytes(usage.total)} ({format_bytes(usage.cache)} engine cache)")
    for experiment in usage.experiments:
        print(f"  experiment {experiment.id}: {format_bytes(experiment.bytes)} of run files")
    if state.pinned:
        print(f"pinned: {', '.join(map(str, state.pinned))}")
    if state.pruned:
        print(f"pruned to evidence-only: {', '.join(map(str, state.pruned))}")
    if state.ended:
        print(f"ended ({state.ended.outcome}); best: {state.best}")
    return 0


def _prune(job: Job, args: argparse.Namespace) -> int:
    experiments = args.experiment or None
    if not args.apply:
        print(plan_prune(job, experiments=experiments).describe())
        print("dry run: nothing deleted (run with --apply to prune)")
        return 0
    result = prune(job, experiments=experiments, actor="user", reason=args.reason)
    print(result.plan.describe())
    print(f"freed {format_bytes(result.freed_bytes)}")
    for problem in result.problems:
        print(f"problem: {problem}", file=sys.stderr)
    return 1 if result.problems else 0


def _pin(job: Job, args: argparse.Namespace) -> int:
    pin_experiment(job, args.experiment_id, actor="user", reason=args.reason)
    print(f"pinned experiment {args.experiment_id}")
    return 0


def _unpin(job: Job, args: argparse.Namespace) -> int:
    unpin_experiment(job, args.experiment_id, actor="user", reason=args.reason)
    print(f"unpinned experiment {args.experiment_id}")
    return 0


def _archive(job: Job, args: argparse.Namespace) -> int:
    if args.dry_run:
        experiments, folders = kept_folders(job)
        listed = ", ".join(map(str, experiments)) or "none"
        print(f"kept experiments: {listed}; {len(folders)} cache folders to archive")
        for folder in folders:
            print(f"  {folder}")
        return 0
    report = archive_job(job, load_policy(args.config), actor="user", reason=args.reason)
    print(f"{report.state}: {report.reason}")
    if report.archive:
        print(f"{report.archive}: {len(report.folders)} folders, {format_bytes(report.bytes)}")
    for problem in report.problems:
        print(f"problem: {problem}", file=sys.stderr)
    return 1 if report.problems else 0


def _restore(job: Job, args: argparse.Namespace) -> int:
    for report in restore_job(job, load_policy(args.config), actor="user", reason=args.reason):
        print(f"restored {len(report.restored)} folders from {report.archive}")
        for folder in report.already_present:
            print(f"  already present, left as it is: {folder}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reconstruct-anything", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--config", type=Path, help="config file (default: the user's)")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run the MCP server over stdio")
    serve.add_argument("--jobs-root", type=Path, help="default: the storage policy's")
    # Also accepted after `serve`, where an MCP client's command line tends to put it.
    serve.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="config file")

    watch = commands.add_parser("watch", help="live view of a job's progress (read-only)")
    watch.add_argument("--job", help="job directory, or job id (default: the newest open job)")
    watch.add_argument("--server-pid", type=int, help="exit when this process is gone")
    watch.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="config file")

    def command(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--job", required=True, help="job directory, or job id")
        sub.set_defaults(handler=handler)
        return sub

    command("usage", _usage, "disk used by a job")
    sub = command("prune", _prune, "prune experiments to evidence-only (dry run by default)")
    sub.add_argument(
        "--experiment", type=int, action="append", help="prune this experiment (repeatable)"
    )
    mode = sub.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list what would go (the default)")
    mode.add_argument("--apply", action="store_true", help="delete")
    sub.add_argument("--reason", default=DEFAULT_REASON)
    for name, handler in (("pin", _pin), ("unpin", _unpin)):
        sub = command(name, handler, f"{name} an experiment")
        sub.add_argument("experiment_id", type=int)
        sub.add_argument("--reason", required=True)
    sub = command("archive", _archive, "move an ended job's kept outputs to the archive root")
    sub.add_argument("--dry-run", action="store_true")
    sub.add_argument("--reason", default=DEFAULT_REASON)
    sub = command("restore", _restore, "bring a job's archived outputs back")
    sub.add_argument("--reason", default=DEFAULT_REASON)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        from .mcp import serve

        return serve(args.config, args.jobs_root)
    if args.command == "watch":
        return _watch(args)
    changes = args.command in ("pin", "unpin", "restore") or (
        getattr(args, "apply", False) or (args.command == "archive" and not args.dry_run)
    )
    job = open_job(args.job, args.config, read_only=not changes)
    try:
        return args.handler(job, args)
    except (PruneRefusedError, ArchiveError, ValueError, KeyError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
