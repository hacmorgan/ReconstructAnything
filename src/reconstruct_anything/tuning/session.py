"""The tuning session: a loopback web server for one package, which takes one commit or cancel.

**Safe on the network.** The server binds 127.0.0.1 only; the user reaches it over `ssh -L`.
Every route needs the session's token, as the `token` query parameter or the `X-Tuning-Token`
header. It serves the viewer page, two allow-listed scripts, the package's manifest and its
arrays file, and nothing else on disk. Every response carries a Content-Security-Policy that
allows scripts only from the session, the pinned three.js on jsdelivr (whose files the page's
import map pins by hash) and the page's own two inline scripts, by hash.

**One outcome.** A commit (`record_commit`, the only job write) or a cancel ends the session,
and one lock serialises them, so a race records at most one. The lock is not held while the
commit writes the ledger, which waits on the job's lock: a commit in flight is marked, and a
second commit is refused. A cancel waits (up to `_COMMIT_WAIT_SECONDS`) for a commit in flight,
which wins if it lands. `stop` never waits: a commit in flight still finishes, and the session
then ends as committed if it landed, or ended if it failed. Once the session is not open,
`GET /` serves a "session ended" page, `POST /commit` answers 409 and every other route 410.

**Lifetime.** The server keeps running after a commit or cancel, so a stale URL gets the
"session ended" page. It stops on `stop` (the MCP server is stopping, or a new session replaces
this one), when no authenticated request has come for `idle_seconds` while it was open, or
`_ENDED_IDLE_SECONDS` (at most `idle_seconds`) after it stopped being open. An idle timeout of
an open session ends it; requests to an ended session do not keep it alive. The viewer pings
(`POST /ping`) while the user works, so a long look without a commit does not time out. If the
web server stops on its own, the session ends as ended.

**Host.** `TuningHost` holds the MCP server's one session: it refuses a second open while one
is open, stops a finished one once the next has opened, and stops it when the server exits.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import logging
import re
import secrets
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from importlib.resources import files
from pathlib import Path
from typing import Literal

import uvicorn
from pydantic import BaseModel, ConfigDict
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from starlette.responses import Response as StarletteResponse
from starlette.routing import Route

from ..config import load_tuning_ssh_host
from ..job import Job
from .commit import Commit, CommitError, record_commit
from .knobs import StoppingPoint
from .package import open_package, package_paths

_log = logging.getLogger(__name__)

SessionState = Literal["open", "committed", "cancelled", "ended"]

HOST = "127.0.0.1"
TOKEN_HEADER = "X-Tuning-Token"
STATIC_DIR = files(__package__) / "static"
_STATIC = ("viewer.js", "filter.js")
_STARTUP_SECONDS = 10.0
_JOIN_SECONDS = 5.0
_COMMIT_WAIT_SECONDS = 10.0
# How long a finished session keeps serving the "session ended" page with no request.
_ENDED_IDLE_SECONDS = 600.0
_SERVER_STOPPED = "the tuning web server stopped"
# Bounds how long an open browser connection can hold up `stop`.
_GRACEFUL_SECONDS = 2
_ENDED_PAGE = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Tuning session ended</title></head>
<body><p>This tuning session has ended. Ask the agent to open a new one to tune again.</p></body>
</html>
"""
_ENDED_TEXT = "This tuning session has ended"


def _content_security_policy() -> str:
    page = STATIC_DIR.joinpath("viewer.html").read_text(encoding="utf-8")
    # The page's import map and its module loader; any other inline script is refused.
    hashes = " ".join(
        "'sha256-" + base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() + "'"
        for body in re.findall(r"<script\b[^>]*>(.*?)</script>", page, re.S)
    )
    return (
        "default-src 'none'; "
        f"script-src 'self' https://cdn.jsdelivr.net {hashes}; "
        "connect-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "base-uri 'none'; form-action 'none'"
    )


CONTENT_SECURITY_POLICY = _content_security_policy()
_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
}

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")


class SessionInfo(BaseModel):
    model_config = _MODEL_CONFIG

    job: str
    experiment: int
    stopping_point: StoppingPoint
    port: int
    token: str
    url: str
    ssh_command: str
    state: SessionState
    commit: Commit | None
    # Why the session ended; None while open.
    reason: str | None
    # The last commit that failed for a reason other than a refused value, if any.
    last_error: str | None = None


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        # The MCP server owns the process's signals; `stop` shuts this server down.
        yield


Handler = Callable[[Request], Awaitable[StarletteResponse]]


class TuningSession:
    """Built unserved (its `app` alone, as tests use it); `start` builds and serves one."""

    def __init__(
        self, job_dir: Path, manifest_path: Path, *, ssh_host: str, idle_seconds: float = 7200
    ) -> None:
        self._job_dir = job_dir
        # Read now to refuse a bad directory early; the commit opens the job afresh.
        self._job_id = Job.open_dir(job_dir, read_only=True).id
        self._manifest_file, self._arrays_file = package_paths(manifest_path)
        self._manifest = open_package(manifest_path)
        self._ssh_host = ssh_host
        self._idle_seconds = idle_seconds
        self._token = secrets.token_urlsafe(24)
        self._port = 0
        self._changed = threading.Condition(threading.Lock())
        self._state: SessionState = "open"
        self._commit: Commit | None = None
        self._reason: str | None = None
        self._last_error: str | None = None
        self._committing = False
        self._stopping = False
        self._stop_reason: str | None = None
        self._last_seen = time.monotonic()
        self.server: uvicorn.Server | None = None
        self._server_error: BaseException | None = None
        self._threads: tuple[threading.Thread, ...] = ()
        self.app = Starlette(
            routes=[
                Route("/", self._guarded(self._page, when_ended="page")),
                Route("/static/{name}", self._guarded(self._static)),
                Route("/manifest", self._guarded(self._manifest_route)),
                Route("/arrays", self._guarded(self._arrays)),
                Route(
                    "/commit", self._guarded(self._commit_route, when_ended=409), methods=["POST"]
                ),
                Route("/cancel", self._guarded(self._cancel_route), methods=["POST"]),
                Route("/ping", self._guarded(self._ping), methods=["POST"]),
            ]
        )

    @classmethod
    def start(
        cls,
        job_dir: Path,
        manifest_path: Path,
        *,
        ssh_host: str,
        idle_seconds: float = 7200,
    ) -> TuningSession:
        session = cls(job_dir, manifest_path, ssh_host=ssh_host, idle_seconds=idle_seconds)
        session._serve()
        return session

    # --- the agent's side ---------------------------------------------------------------

    def info(self) -> SessionInfo:
        with self._changed:
            return self._info()

    def wait(self, timeout: float) -> SessionInfo:
        """The session once it is no longer open, or as it is after `timeout` seconds."""
        with self._changed:
            self._changed.wait_for(lambda: self._state != "open", timeout)
            return self._info()

    def cancel(self, reason: str) -> SessionInfo:
        """Cancel an open session. A commit in flight wins: the cancel waits for it, and does
        nothing if it lands or is still running after `_COMMIT_WAIT_SECONDS`."""
        with self._changed:
            self._changed.wait_for(lambda: not self._committing, _COMMIT_WAIT_SECONDS)
            if self._state == "open" and not self._committing:
                self._end("cancelled", reason)
            return self._info()

    def stop(self, reason: str) -> None:
        """End the session if open and shut its server down; safe to call again, from any
        thread. It does not wait for a commit in flight (see the module docstring)."""
        with self._changed:
            if self._state == "open" and not self._committing:
                self._end("ended", reason)
            if self._stop_reason is None:
                self._stop_reason = reason
            self._stopping = True
            self._changed.notify_all()
        if self.server is not None:
            self.server.should_exit = True
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(_JOIN_SECONDS)

    # --- serving ------------------------------------------------------------------------

    def _serve(self) -> None:
        config = uvicorn.Config(
            self.app,
            host=HOST,
            port=0,
            lifespan="off",
            access_log=False,
            # Leaves logging to the MCP server, whose stdout is the protocol channel.
            log_config=None,
            log_level="warning",
            timeout_graceful_shutdown=_GRACEFUL_SECONDS,
        )
        server = _Server(config)
        thread = threading.Thread(
            target=self._run_server, args=(server,), name="tuning-session", daemon=True
        )
        thread.start()
        deadline = time.monotonic() + _STARTUP_SECONDS
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                server.should_exit = True
                thread.join(_JOIN_SECONDS)
                cause = self._server_error
                detail = "" if cause is None else f": {type(cause).__name__}: {cause}"
                raise RuntimeError(f"the tuning session's web server did not start{detail}") from (
                    cause
                )
            time.sleep(0.01)
        self._port = server.servers[0].sockets[0].getsockname()[1]
        self.server = server
        self._last_seen = time.monotonic()
        idle = threading.Thread(target=self._watch_idle, name="tuning-session-idle", daemon=True)
        idle.start()
        self._threads = (thread, idle)

    def _run_server(self, server: uvicorn.Server) -> None:
        try:
            server.run()
        except BaseException as err:  # uvicorn exits with SystemExit when it cannot bind
            self._server_error = err
        finally:
            with self._changed:
                if self._stop_reason is None:
                    self._stop_reason = _SERVER_STOPPED
                if self._state == "open" and not self._committing:
                    self._end("ended", _SERVER_STOPPED)
                self._changed.notify_all()

    def _watch_idle(self) -> None:
        with self._changed:
            while not self._stopping:
                remaining = self._last_seen + self._idle_limit() - time.monotonic()
                if remaining <= 0:
                    break
                self._changed.wait(remaining)
            if self._stopping:
                return
            limit = self._idle_limit()
        self.stop(f"idle for {limit:g} seconds with no request from the viewer")

    def _idle_limit(self) -> float:
        if self._state == "open":
            return self._idle_seconds
        return min(self._idle_seconds, _ENDED_IDLE_SECONDS)

    def _info(self) -> SessionInfo:
        # The server thread's own exit ends the session; this catches one that died unseen.
        if (
            self._state == "open"
            and not self._committing
            and self._threads
            and not self._threads[0].is_alive()
        ):
            self._end("ended", _SERVER_STOPPED)
        port = self._port
        return SessionInfo(
            job=self._job_id,
            experiment=self._manifest.experiment,
            stopping_point=self._manifest.stopping_point,
            port=port,
            token=self._token,
            url=f"http://{HOST}:{port}/?token={self._token}",
            ssh_command=f"ssh -N -L {port}:{HOST}:{port} {self._ssh_host}",
            state=self._state,
            commit=self._commit,
            reason=self._reason,
            last_error=self._last_error,
        )

    def _end(self, state: SessionState, reason: str) -> None:
        self._state = state
        self._reason = reason
        # The ended linger counts from here: requests to an ended session do not extend it.
        self._last_seen = time.monotonic()
        self._changed.notify_all()

    def _authorised(self, request: Request) -> bool:
        given = request.query_params.get("token") or request.headers.get(TOKEN_HEADER) or ""
        return secrets.compare_digest(given.encode(), self._token.encode())

    def _guarded(self, handler: Handler, *, when_ended: Literal["page", 409, 410] = 410) -> Handler:
        async def guarded(request: Request) -> StarletteResponse:
            if not self._authorised(request):
                response: StarletteResponse = PlainTextResponse(
                    "this tuning session needs its token", 403
                )
            else:
                state = self._state
                if state == "open":
                    self._last_seen = time.monotonic()
                    response = await handler(request)
                elif when_ended == "page":
                    response = HTMLResponse(_ENDED_PAGE)
                elif when_ended == 409:
                    response = PlainTextResponse(f"this tuning session is {state}", 409)
                else:
                    response = PlainTextResponse(_ENDED_TEXT, 410)
            response.headers.update(_HEADERS)
            return response

        return guarded

    # --- routes -------------------------------------------------------------------------

    async def _page(self, request: Request) -> StarletteResponse:
        return HTMLResponse(STATIC_DIR.joinpath("viewer.html").read_text(encoding="utf-8"))

    async def _static(self, request: Request) -> StarletteResponse:
        name = request.path_params["name"]
        if name not in _STATIC:
            return PlainTextResponse("not found", 404)
        try:
            body = STATIC_DIR.joinpath(name).read_bytes()
        except FileNotFoundError:
            return PlainTextResponse("not found", 404)
        return StarletteResponse(body, media_type="text/javascript")

    async def _manifest_route(self, request: Request) -> StarletteResponse:
        # The manifest commits are checked against, not the file, which a rebuild may replace.
        return StarletteResponse(self._manifest.model_dump_json(), media_type="application/json")

    async def _ping(self, request: Request) -> StarletteResponse:
        # `_guarded` has reset the idle timer, and only while the session is open.
        return StarletteResponse(status_code=204)

    async def _arrays(self, request: Request) -> StarletteResponse:
        return FileResponse(self._arrays_file, media_type="application/octet-stream")

    async def _cancel_route(self, request: Request) -> StarletteResponse:
        # In the threadpool: a cancel may wait for a commit in flight.
        info = await run_in_threadpool(self.cancel, "cancelled in the viewer")
        if info.state != "cancelled":
            what = "a commit is still being recorded" if info.state == "open" else info.state
            return PlainTextResponse(f"this tuning session is {what}", 409)
        return JSONResponse({"state": info.state})

    async def _commit_route(self, request: Request) -> StarletteResponse:
        try:
            body = await request.json()
        except ValueError:
            return PlainTextResponse("the commit must be JSON", 400)
        try:
            values, comment = _commit_body(body)
        except CommitError as err:
            return PlainTextResponse(str(err), 400)
        return await run_in_threadpool(self._record, values, comment)

    def _record(self, values: Mapping[str, float], comment: str | None) -> StarletteResponse:
        with self._changed:
            if self._state != "open":
                return PlainTextResponse(f"this tuning session is {self._state}", 409)
            if self._committing:
                return PlainTextResponse("another commit is being recorded", 409)
            self._committing = True
        commit: Commit | None = None
        failure: str | None = None
        try:
            commit = record_commit(Job.open_dir(self._job_dir), self._manifest, values, comment)
        except CommitError as err:
            return PlainTextResponse(str(err), 400)
        except Exception as err:
            _log.exception("the tuning commit could not be recorded")
            failure = f"the commit could not be recorded: {err}"
            return JSONResponse({"error": failure}, 500)
        finally:
            # Whatever happened, `_committing` must not stick: it blocks every later outcome.
            with self._changed:
                self._committing = False
                if commit is not None:
                    self._commit = commit
                    self._end("committed", "committed in the viewer")
                else:
                    if failure is not None:
                        self._last_error = failure
                    if self._stop_reason is not None and self._state == "open":
                        self._end("ended", self._stop_reason)
                    self._changed.notify_all()
        return JSONResponse(commit.model_dump(mode="json"))


def _commit_body(body: object) -> tuple[Mapping[str, float], str | None]:
    # Checked by hand: a pydantic float field would turn true or "3" into a number that
    # record_commit then accepts.
    if not isinstance(body, dict):
        raise CommitError('the commit must be an object {"values": {...}, "comment": ...}')
    extra = set(body) - {"values", "comment"}
    if extra:
        raise CommitError(f"the commit has extra fields: {', '.join(sorted(extra))}")
    values = body.get("values")
    if not isinstance(values, dict):
        raise CommitError("the commit's values must be an object of knob to value")
    comment = body.get("comment")
    if comment is not None and not isinstance(comment, str):
        raise CommitError("the commit's comment must be text or null")
    return values, comment


class TuningBusyError(ValueError):
    """A tuning session is still open; the message names it and how to end it."""


class TuningHost:
    """Holds the MCP server's tuning session, at most one at a time.

    A session that is no longer open is kept, so the agent can read its outcome again, and its
    server keeps serving the "session ended" page until the next open replaces it, the MCP
    server exits, or its ended idle timeout passes.
    """

    def __init__(self, config: Path | None = None, *, idle_seconds: float = 7200) -> None:
        # The config file the server was given, read for `[tuning] ssh_host` at each open.
        self._config = config
        self._idle_seconds = idle_seconds
        self._lock = threading.Lock()
        self._session: TuningSession | None = None

    def current(self) -> TuningSession | None:
        with self._lock:
            return self._session

    def check_can_open(self) -> None:
        """Refuse early what `open` would refuse: TuningBusyError while a session is open, and
        ValueError naming the setting for a bad `[tuning] ssh_host`."""
        load_tuning_ssh_host(self._config)
        with self._lock:
            self._refuse_if_open()

    def open(self, job_dir: Path, manifest_path: Path) -> SessionInfo:
        """Start a session for the package, then stop the finished one it replaces;
        TuningBusyError while one is open."""
        ssh_host = load_tuning_ssh_host(self._config)
        with self._lock:
            self._refuse_if_open()
            replaced = self._session
            self._session = TuningSession.start(
                job_dir, manifest_path, ssh_host=ssh_host, idle_seconds=self._idle_seconds
            )
            info = self._session.info()
        # Outside the lock: stopping joins the old server's threads, which can take seconds.
        if replaced is not None:
            replaced.stop("replaced by a new tuning session")
        return info

    def stop(self, reason: str, *, settle_seconds: float = 0.0) -> None:
        """Stop the session, if any. With `settle_seconds`, wait up to that long for a commit
        in flight to land, so a commit the user made is not lost when the process exits."""
        session = self.current()
        if session is None:
            return
        session.stop(reason)
        if settle_seconds > 0:
            session.wait(settle_seconds)

    def _refuse_if_open(self) -> None:
        if self._session is None:
            return
        info = self._session.info()
        if info.state == "open":
            raise TuningBusyError(
                f"a tuning session is already open for job {info.job}, experiment "
                f"{info.experiment} ({info.stopping_point}); the user may still be tuning. Wait "
                f"for it (wait_for_tuning), or end it with cancel_tuning(job_id={info.job!r}) "
                "before opening another"
            )
