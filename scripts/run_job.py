"""Run one experiment on a capture through the experiment service, and follow it.

    uv run python scripts/run_job.py --images ~/photos/trunk --stage S1
    uv run python scripts/run_job.py --images ~/photos/trunk --stage S2 --parent 1
    uv run python scripts/run_job.py --images ~/photos/trunk --stage S2 --parent 2 \\
        --override DepthMapFilter.minNumOfConsistentCams=2 --hypothesis "keep thin parts"
    uv run python scripts/run_job.py --images ~/photos/trunk --status 3   # follow a run
    uv run python scripts/run_job.py --images ~/photos/trunk --lineage

The job is the newest one under --jobs-root for --images (or --job), created when there is
none (only when proposing; --status, --cancel, --start, --lineage and --stop-orphan need an
existing job). Opening it reattaches to a run still in flight. Ctrl-C stops following, never
the run: use --cancel N for that. Override values are JSON where they parse (4, true,
["sift"]), text otherwise. Problems you can act on exit 2 with a one-line message.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from reconstruct_anything.capture import SourceChangedError
from reconstruct_anything.engine.meshroom_api import MeshroomError
from reconstruct_anything.engine.pipeline_config import Override
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.experiments import (
    ExperimentState,
    Hypothesis,
    InvalidTransitionError,
    LineageNode,
    StartRefusedError,
)
from reconstruct_anything.experiments.cost_model import RunEstimate
from reconstruct_anything.experiments.runner import RunnerError, RunProgress
from reconstruct_anything.experiments.service import CaptureState, ExperimentService, find_jobs
from reconstruct_anything.job import Job, JobStateError
from reconstruct_anything.storage import load_policy

MIB = 2**20


def parse_override(text: str, reason: str) -> Override:
    path, sep, raw = text.partition("=")
    if not sep or not path.strip():
        raise argparse.ArgumentTypeError(f"--override takes PATH=VALUE, got {text!r}")
    value: Any
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return Override(path=path.strip(), value=value, reason=reason)


def show_estimate(estimated: RunEstimate) -> None:
    e = estimated.estimate
    print(
        f"  estimate: {e.time_seconds.expected:.0f} s (up to {e.time_seconds.upper:.0f} s), "
        f"VRAM {e.peak_vram_bytes.expected / MIB:.0f} MiB (up to "
        f"{e.peak_vram_bytes.upper / MIB:.0f}), disk {e.disk_bytes.expected / 1e6:.0f} MB "
        f"(up to {e.disk_bytes.upper / 1e6:.0f})"
    )
    for n in estimated.nodes:
        print(
            f"    {n.node:<22} {n.seconds.expected:7.1f} s (up to {n.seconds.upper:7.1f}) "
            f"from {n.observations} run(s)" + (" [GPU]" if n.gpu else "")
        )
    if not estimated.nodes:
        print("    nothing to run: every node is cached")
    print(f"  {e.basis}")


def show_progress(progress: RunProgress) -> None:
    line = (
        f"[{progress.elapsed_seconds:7.1f} s] {progress.state} "
        f"{progress.nodes_done}/{progress.nodes_total}"
    )
    if progress.current_node:
        line += f" {progress.current_node}"
    print(line, flush=True)


def show_end(progress: RunProgress) -> None:
    print(f"experiment {progress.experiment}: {progress.state}")
    if progress.failure:
        f = progress.failure
        print(f"  failure: {f.failure_class} at {f.node}: {f.message}")
        for remedy in f.remedies:
            print(f"    suggested: {remedy}")
        if progress.log_excerpt:
            print("  log:\n    " + progress.log_excerpt.replace("\n", "\n    "))
    r = progress.result
    if r is None:
        return
    print(
        f"  reached {r.stage_reached}; {r.wall_clock.total_seconds():.1f} s; "
        f"peak VRAM {(r.peak_vram_bytes or 0) / MIB:.0f} MiB; "
        f"disk {(r.disk_bytes or 0) / 1e6:.0f} MB"
    )
    print(f"  reused: {', '.join(r.reused_nodes) or 'nothing'}")
    for node, seconds in r.node_seconds:
        print(f"    {node:<22} {seconds:7.1f} s")
    for warning in r.warnings:
        print(f"  warning: {warning}")


def follow(service: ExperimentService, job: Job, experiment_id: int, every: float) -> int:
    try:
        while True:
            progress = service.wait(job, experiment_id, timeout=every)
            if progress.finished:
                show_end(progress)
                return 0 if progress.state == ExperimentState.SUCCEEDED else 1
            show_progress(progress)
    except KeyboardInterrupt:
        print(
            f"\nstopped following; experiment {experiment_id} keeps running. Follow it again "
            f"with --job {job.id} --status {experiment_id}, or stop it with --cancel "
            f"{experiment_id}"
        )
        return 130


def show_lineage(nodes: tuple[LineageNode, ...], depth: int = 0) -> None:
    for n in nodes:
        held = f", held: {n.hypothesis_held}" if n.hypothesis_held else ""
        failed = f", {n.failure_class}" if n.failure_class else ""
        print(f"{'  ' * depth}{n.id} {n.stage} {n.state}{failed}{held}: {n.hypothesis.change}")
        show_lineage(n.children, depth + 1)


def find_job(service: ExperimentService, args: argparse.Namespace) -> str | None:
    if args.job is not None:
        return args.job
    found = find_jobs(service.jobs_root, args.images)
    return found[-1] if found else None


def open_existing(service: ExperimentService, job_id: str) -> Job:
    job, reattachment = service.open_job(job_id)
    print(f"opened job {job.id}")
    for run in reattachment.runs:
        print(f"  experiment {run.experiment} is {run.state}")
    if reattachment.orphan:
        print(f"  {reattachment.orphan.message} (run_job.py --stop-orphan)")
    return job


def show_capture(capture: CaptureState) -> None:
    findings = capture.inspection.report.findings
    print(
        f"capture: {len(capture.image_set.images)} images, {len(findings)} finding(s)"
        + "".join(f"\n  {f.severity}: {f.id}: {f.summary}" for f in findings)
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", type=Path, required=True, help="the capture folder")
    parser.add_argument("--jobs-root", type=Path, help="default: the storage policy's")
    parser.add_argument("--config", type=Path, help="storage policy TOML (default: user config)")
    parser.add_argument("--job", help="a job id, instead of the newest job for --images")
    parser.add_argument("--prompt", default="Reconstruct the object in these photos")
    parser.add_argument("--stage", choices=[s.value for s in Stage])
    parser.add_argument("--recipe", action="append", default=[], help="repeatable, in order")
    parser.add_argument("--parent", type=int)
    parser.add_argument("--override", action="append", default=[], metavar="PATH=VALUE")
    parser.add_argument("--override-why", default="set on the command line")
    parser.add_argument("--hypothesis", help="what this experiment changes")
    parser.add_argument("--expect", help="what it should show")
    parser.add_argument("--propose-only", action="store_true", help="record and estimate only")
    parser.add_argument("--full-run-reason", help="start S3/S4 without an evaluated S2 preview")
    parser.add_argument("--rerun-reason", help="re-run a configuration that already ran")
    parser.add_argument("--admission-override-reason", help="start despite the VRAM check")
    parser.add_argument("--start", type=int, metavar="N", help="start proposed experiment N")
    parser.add_argument("--status", type=int, metavar="N", help="follow experiment N")
    parser.add_argument("--cancel", type=int, metavar="N", help="cancel experiment N")
    parser.add_argument(
        "--stop-orphan", action="store_true", help="stop a launch no experiment records"
    )
    parser.add_argument("--lineage", action="store_true")
    parser.add_argument("--no-wait", action="store_true", help="return once the run starts")
    parser.add_argument("--every", type=float, default=10.0, help="seconds between progress lines")
    return parser


def main(argv: list[str] | None = None, service: ExperimentService | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.images = args.images.expanduser().resolve()
    if service is None:
        service = ExperimentService.local(load_policy(args.config), jobs_root=args.jobs_root)
    job_id = find_job(service, args)
    proposing = args.start is None and not (
        args.lineage or args.cancel is not None or args.status is not None or args.stop_orphan
    )

    if not proposing:
        if job_id is None:
            print(f"error: no job for {args.images} under {service.jobs_root}", file=sys.stderr)
            return 2
        job = open_existing(service, job_id)
        if args.lineage:
            show_lineage(service.lineage(job))
            return 0
        if args.stop_orphan:
            print("stopped the orphaned launch" if service.stop_orphan(job) else "no orphan")
            return 0
        if args.cancel is not None:
            show_end(service.cancel(job, args.cancel, reason="cancelled from run_job.py"))
            return 0
        if args.status is not None:
            return follow(service, job, args.status, args.every)
        return start(service, job, args.start, args)

    if args.stage is None:
        parser.error("give --stage to propose an experiment (or --start/--status/--lineage)")
    if job_id is None:
        job, capture = service.create_job_with_capture(
            args.images, prompt=args.prompt, name=args.images.name
        )
        print(f"created job {job.id} in {service.jobs_root}")
    else:
        job = open_existing(service, job_id)
        capture = service.prepare_capture(job)
    show_capture(capture)
    overrides = [parse_override(o, args.override_why) for o in args.override]
    change = args.hypothesis or (
        f"{args.stage} with recipes {args.recipe or 'none'} and overrides {args.override or 'none'}"
    )
    hypothesis = Hypothesis(change=change, expectation=args.expect or f"it runs to {args.stage}")
    proposal = service.propose(
        job,
        args.stage,
        hypothesis=hypothesis,
        recipes=args.recipe,
        overrides=overrides,
        parent=args.parent,
        reason="proposed from run_job.py",
    )
    experiment_id = proposal.record.id
    stages = ", ".join(proposal.invalidated_stages) or "none"
    print(f"proposed experiment {experiment_id} ({args.stage}); stages to re-run: {stages}")
    show_estimate(proposal.estimate)
    if args.propose_only:
        return 0
    return start(service, job, experiment_id, args)


def start(service: ExperimentService, job: Job, experiment_id: int, args) -> int:
    began = time.monotonic()
    try:
        started = service.start(
            job,
            experiment_id,
            reason="started from run_job.py",
            override_reason=args.full_run_reason,
            rerun_reason=args.rerun_reason,
            admission_override_reason=args.admission_override_reason,
        )
    except StartRefusedError as err:
        print(f"refused to start experiment {experiment_id}:")
        for refusal in err.check.refusals:
            print(f"  [{refusal.rule}] {refusal.message}")
        return 2
    print(f"started experiment {experiment_id} in {time.monotonic() - began:.1f} s")
    show_estimate(started.estimate)
    for warning in started.experiment.start.admission_overridden:
        print(f"  admission overridden: {warning}")
    if args.no_wait:
        return 0
    return follow(service, job, experiment_id, args.every)


# Problems the user can act on, reported in one line rather than a traceback.
EXPECTED = (
    ValueError,  # PipelineConfigError, RecipeError, GraphWriterError, IncompatibleGraphError ...
    KeyError,  # an unknown experiment or a missing image
    JobStateError,
    SourceChangedError,
    InvalidTransitionError,
    MeshroomError,
    RunnerError,
)


def run(argv: list[str] | None = None, service: ExperimentService | None = None) -> int:
    try:
        return main(argv, service)
    except EXPECTED as err:
        message = err.args[0] if isinstance(err, KeyError) and err.args else err
        print(f"error: {message}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(
            "\ninterrupted. A run that had already started keeps running: follow it with "
            "--status N, or stop it with --cancel N. If one was interrupted while launching, "
            "the next start reports it as an orphan: stop it with --stop-orphan.",
            file=sys.stderr,
        )
        return 130


if __name__ == "__main__":
    sys.exit(run())
