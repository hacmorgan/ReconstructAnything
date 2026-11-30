import base64
import hashlib
import re
import threading
import time
from pathlib import Path

import httpx2 as httpx
import pytest
from pruning_job import make_job
from starlette.testclient import TestClient
from tuning_manifest import make_manifest

from reconstruct_anything.job import Job
from reconstruct_anything.tuning import session as session_module
from reconstruct_anything.tuning.commit import TUNING_COMMITTED
from reconstruct_anything.tuning.package import PackageArray, PackageError
from reconstruct_anything.tuning.session import STATIC_DIR, TuningSession

ARRAYS = b"\x01\x02\x03\x04\x05\x06\x07\x08"


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return make_job(tmp_path)


@pytest.fixture
def package(tmp_path: Path) -> Path:
    path = tmp_path / "package" / "dense-cloud-digest-1.json"
    path.parent.mkdir()
    path.write_text(make_manifest(("min-consistent-cams", "max-sim")).model_dump_json())
    path.with_suffix(".bin").write_bytes(ARRAYS)
    return path


@pytest.fixture
def session(job: Job, package: Path) -> TuningSession:
    # Not served: tests drive its app through TestClient.
    return TuningSession(job.paths.root, package, ssh_host="enzo", idle_seconds=60)


@pytest.fixture
def client(session: TuningSession) -> TestClient:
    return TestClient(session.app, headers={"X-Tuning-Token": session.info().token})


@pytest.fixture
def started(job: Job, package: Path):
    sessions: list[TuningSession] = []

    def start(**kwargs) -> TuningSession:
        s = TuningSession.start(job.paths.root, package, ssh_host="enzo", **kwargs)
        sessions.append(s)
        return s

    yield start
    for s in sessions:
        s.stop("test over")


def _committed(job: Job) -> list:
    reopened = Job.open_dir(job.paths.root, read_only=True)
    return [e for e in reopened.ledger.entries() if e.action == TUNING_COMMITTED]


def _refused_within(url: str, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            httpx.get(url)
        except httpx.ConnectError:
            return True
        time.sleep(0.05)
    return False


def test_binds_loopback_only(started, job):
    before = threading.active_count()
    s = started()
    info = s.info()

    assert httpx.URL(info.url).host == "127.0.0.1" and s.server.config.host == "127.0.0.1"
    assert info.port > 0 and info.url == f"http://127.0.0.1:{info.port}/?token={info.token}"
    assert info.ssh_command == f"ssh -N -L {info.port}:127.0.0.1:{info.port} enzo"
    assert info.job == job.id
    assert info.state == "open" and info.experiment == 1 and info.stopping_point == "dense-cloud"
    assert httpx.get(info.url).status_code == 200
    s.stop("test over")
    assert threading.active_count() == before
    with pytest.raises(httpx.ConnectError):
        httpx.get(info.url)


def test_requests_without_token_are_refused(session):
    bare = TestClient(session.app)

    assert bare.get("/manifest").status_code == 403
    assert bare.get("/manifest", params={"token": "wrong"}).status_code == 403
    assert bare.get("/").status_code == 403
    assert bare.post("/cancel").status_code == 403
    assert bare.get("/manifest", params={"token": session.info().token}).status_code == 200
    assert session.info().state == "open"


def test_serves_the_package(client, package):
    assert client.get("/manifest").content == package.read_bytes()
    assert client.get("/arrays").content == ARRAYS
    assert "html" in client.get("/").headers["content-type"]


def test_static_serves_only_known_files(client, tmp_path, monkeypatch):
    static = tmp_path / "static"
    static.mkdir()
    for name in ("viewer.js", "package.py", "viewer.html"):
        (static / name).write_text(f"// {name}")
    monkeypatch.setattr(session_module, "STATIC_DIR", static)

    reply = client.get("/static/viewer.js")

    assert reply.text == "// viewer.js" and "javascript" in reply.headers["content-type"]
    for name in ("../package.py", "package.py", "viewer.html", "%2e%2e%2fpackage.py"):
        assert client.get(f"/static/{name}").status_code == 404
    # Allow-listed but absent.
    assert client.get("/static/filter.js").status_code == 404


def test_commit_records_and_ends(client, session, job):
    body = {"values": {"min-consistent-cams": 3, "max-sim": 0.4}, "comment": "keep the bow"}

    reply = client.post("/commit", json=body)

    assert reply.status_code == 200 and reply.json()["comment"] == "keep the bow"
    info = session.info()
    assert info.state == "committed" and info.commit is not None
    assert info.commit.seq == reply.json()["seq"] and len(_committed(job)) == 1
    assert client.post("/commit", json=body).status_code == 409
    assert len(_committed(job)) == 1
    assert "ended" in client.get("/").text
    assert client.get("/manifest").status_code == 410


def test_commit_after_cancel_is_refused(client, session, job):
    assert client.post("/cancel").status_code == 200
    assert session.info().state == "cancelled"

    reply = client.post("/commit", json={"values": {"max-sim": 0.4}, "comment": None})

    assert reply.status_code == 409 and _committed(job) == []
    assert client.post("/cancel").status_code == 410


def test_agent_cancel_records_its_reason(session):
    info = session.cancel("the user asked in chat")

    assert info.state == "cancelled" and info.reason == "the user asked in chat"
    assert session.cancel("again").reason == "the user asked in chat"


def test_racing_commits_record_one(client, session, job):
    body = {"values": {"max-sim": 0.4}, "comment": None}
    replies: list[int] = []
    threads = [
        threading.Thread(
            target=lambda: replies.append(client.post("/commit", json=body).status_code)
        )
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(replies) == [200, 409, 409, 409] and len(_committed(job)) == 1


@pytest.mark.parametrize(
    "body, message",
    [
        ({"values": {"min-consistent-cams": 11}, "comment": None}, "between"),
        ({"values": {"max-sim": True}, "comment": None}, "number"),
        ({"values": {}, "comment": None}, "at least one"),
        ({"values": [1], "comment": None}, "values"),
        ({"values": {"max-sim": 0.4}, "comment": 3}, "comment"),
        ({"values": {"max-sim": 0.4}, "extra": 1}, "extra"),
        ("not an object", "object"),
    ],
)
def test_bad_commit_keeps_session_open(client, session, job, body, message):
    reply = client.post("/commit", json=body)

    assert reply.status_code == 400 and message in reply.text
    assert session.info().state == "open" and _committed(job) == []


def test_commit_that_is_not_json_is_refused(client, session):
    reply = client.post("/commit", content=b"{nope")

    assert reply.status_code == 400 and session.info().state == "open"


def test_idle_timeout_ends_session(started):
    s = started(idle_seconds=0.2)

    info = s.wait(timeout=5)

    assert info.state == "ended" and "idle" in (info.reason or "")
    assert _refused_within(info.url, seconds=5)


def test_authenticated_requests_keep_the_session_alive(started):
    s = started(idle_seconds=0.5)
    for _ in range(6):
        time.sleep(0.15)
        assert httpx.get(s.info().url).status_code == 200

    assert s.info().state == "open"


def test_wait_returns_open_on_timeout(session):
    started_at = time.monotonic()

    assert session.wait(timeout=0.1).state == "open"
    assert time.monotonic() - started_at >= 0.1


def test_stop_ends_session(started):
    s = started()
    client = TestClient(s.app, headers={"X-Tuning-Token": s.info().token})
    waited: list = []
    waiter = threading.Thread(target=lambda: waited.append(s.wait(timeout=5)))
    waiter.start()

    stopper = threading.Thread(target=s.stop, args=("server stopping",))
    stopper.start()
    stopper.join(timeout=5)
    s.stop("again")
    waiter.join(timeout=5)

    assert waited[0].state == "ended" and waited[0].reason == "server stopping"
    reply = client.get("/")
    assert reply.status_code == 200 and "This tuning session has ended" in reply.text


def test_stop_after_commit_keeps_the_commit(client, session):
    client.post("/commit", json={"values": {"max-sim": 0.4}, "comment": None})

    session.stop("server stopping")

    assert session.info().state == "committed" and session.info().commit is not None


BODY = {"values": {"max-sim": 0.4}, "comment": None}


def _in_thread(call) -> tuple[threading.Thread, list]:
    out: list = []

    def run() -> None:
        try:
            out.append(call())
        except Exception as err:
            out.append(err)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def _post(s: TuningSession, path: str, **kwargs):
    info = s.info()
    return lambda: httpx.post(f"http://127.0.0.1:{info.port}{path}?token={info.token}", **kwargs)


def _pending_commit(s: TuningSession) -> tuple[threading.Thread, list]:
    thread, out = _in_thread(_post(s, "/commit", json=BODY, timeout=30))
    time.sleep(0.3)
    assert thread.is_alive(), out
    return thread, out


def _within(seconds: float, call):
    began = time.monotonic()
    result = call()
    assert time.monotonic() - began < seconds
    return result


def test_a_commit_waiting_on_the_job_lock_blocks_nothing_else(started, job):
    s = started()
    with job.locked():
        commit, replies = _pending_commit(s)

        assert _within(1, s.info).state == "open"
        assert _within(1, lambda: s.wait(timeout=0.2)).state == "open"
        assert _within(1, lambda: httpx.get(s.info().url)).status_code == 200
    commit.join(timeout=10)

    assert replies[0].status_code == 200 and s.info().state == "committed"


def test_a_browser_cancel_during_a_commit_loses_to_it(started, job):
    s = started()
    with job.locked():
        commit, _ = _pending_commit(s)
        cancel, cancels = _in_thread(_post(s, "/cancel", timeout=30))
        time.sleep(0.2)

        assert _within(1, lambda: httpx.get(s.info().url)).status_code == 200
    commit.join(timeout=10)
    cancel.join(timeout=10)

    assert cancels[0].status_code == 409 and s.info().state == "committed"
    assert len(_committed(job)) == 1


def test_stop_does_not_wait_for_a_commit_that_then_lands(started, job):
    s = started()
    with job.locked():
        commit, _ = _pending_commit(s)

        _within(4, lambda: s.stop("server stopping"))
    commit.join(timeout=10)

    assert s.wait(timeout=5).state == "committed" and len(_committed(job)) == 1


def test_stop_during_a_commit_that_fails_ends_the_session(session, client, monkeypatch):
    release = threading.Event()

    def failing(*args):
        release.wait(10)
        raise OSError("disk full")

    monkeypatch.setattr(session_module, "record_commit", failing)
    commit, replies = _in_thread(lambda: client.post("/commit", json=BODY))
    time.sleep(0.2)

    session.stop("server stopping")
    release.set()
    commit.join(timeout=10)

    info = session.wait(timeout=5)
    assert info.state == "ended" and info.reason == "server stopping"


def test_an_unexpected_commit_error_is_a_500_with_its_text(session, client, monkeypatch):
    def failing(*args):
        raise OSError("disk full")

    monkeypatch.setattr(session_module, "record_commit", failing)

    reply = client.post("/commit", json=BODY)

    assert reply.status_code == 500 and "disk full" in reply.json()["error"]
    assert session.info().state == "open"


def test_requests_to_an_ended_session_do_not_keep_it_alive(started):
    s = started(idle_seconds=0.5)
    assert httpx.post(f"{s.info().url}".replace("/?", "/commit?"), json=BODY).status_code == 200

    # _refused_within polls GET / with the token, as an open viewer page would.
    assert _refused_within(s.info().url, seconds=3)


def test_a_package_without_its_arrays_file_is_refused(job, package):
    package.with_suffix(".bin").unlink()
    with pytest.raises(PackageError, match="arrays file"):
        TuningSession(job.paths.root, package, ssh_host="enzo", idle_seconds=60)


# --- the final review's lifecycle fixes ------------------------------------------------------


def test_a_finished_session_keeps_serving_the_ended_page_until_its_idle_timeout(
    started, monkeypatch
):
    monkeypatch.setattr(session_module, "_ENDED_IDLE_SECONDS", 0.4)
    s = started(idle_seconds=60)
    s.cancel("the agent moved on")

    reply = httpx.get(s.info().url)
    assert reply.status_code == 200 and "This tuning session has ended" in reply.text
    # Once not open, the idle timeout drops to _ENDED_IDLE_SECONDS.
    assert _refused_within(s.info().url, seconds=5)
    assert s.info().state == "cancelled"


def test_ping_needs_the_token_and_keeps_an_open_session_alive(started):
    s = started(idle_seconds=0.5)
    info = s.info()
    ping = f"http://127.0.0.1:{info.port}/ping"

    assert httpx.post(ping).status_code == 403
    for _ in range(6):
        time.sleep(0.15)
        assert httpx.post(ping, headers={"X-Tuning-Token": info.token}).status_code == 204

    assert s.info().state == "open"


def test_ping_does_not_keep_an_ended_session_alive(client, session):
    session.cancel("done")
    seen = session._last_seen

    assert client.post("/ping").status_code == 410
    assert session._last_seen == seen


def test_a_server_that_dies_ends_the_session(started):
    s = started()
    assert s.server is not None
    s.server.should_exit = True  # the server stops without `stop`

    info = s.wait(timeout=5)

    assert info.state == "ended" and info.reason == "the tuning web server stopped"


class _Interrupted(BaseException):
    pass


def test_committing_is_cleared_whatever_the_commit_raises(session, monkeypatch):
    def interrupted(*args):
        raise _Interrupted()

    monkeypatch.setattr(session_module, "record_commit", interrupted)

    with pytest.raises(_Interrupted):
        session._record({"max-sim": 0.4}, None)

    assert not session._committing
    assert session.cancel("the user gave up").state == "cancelled"


def test_a_truncated_arrays_file_is_a_package_error(job, package):
    manifest = make_manifest(("max-sim",)).model_copy(
        update={"arrays": (PackageArray(name="sim", dtype="float32", offset=0, count=10, width=1),)}
    )
    package.write_text(manifest.model_dump_json())
    with pytest.raises(PackageError, match="arrays file.*truncated.*8 bytes.*40 bytes"):
        TuningSession(job.paths.root, package, ssh_host="enzo", idle_seconds=60)


def test_a_server_that_fails_to_start_keeps_its_cause(job, package, monkeypatch):
    def broken(self, sockets=None):
        raise OSError("address in use")

    monkeypatch.setattr(session_module._Server, "run", broken)

    with pytest.raises(RuntimeError, match="did not start") as raised:
        TuningSession.start(job.paths.root, package, ssh_host="enzo")

    assert isinstance(raised.value.__cause__, OSError)
    assert "address in use" in str(raised.value)


def test_the_manifest_served_is_the_one_commits_check(client, package):
    served = client.get("/manifest").json()
    package.write_text(make_manifest(("min-views",), engine="openmvs").model_dump_json())

    assert client.get("/manifest").json() == served
    assert [k["knob"] for k in served["knobs"]] == ["min-consistent-cams", "max-sim"]


def test_a_failed_commit_is_remembered_for_the_agent(session, client, monkeypatch):
    def failing(*args):
        raise OSError("disk full")

    monkeypatch.setattr(session_module, "record_commit", failing)

    client.post("/commit", json=BODY)

    info = session.info()
    assert info.state == "open" and info.last_error is not None
    assert "disk full" in info.last_error


def test_a_refused_commit_is_not_a_last_error(session, client):
    client.post("/commit", json={"values": {"max-sim": 99}, "comment": None})
    assert session.info().last_error is None


def test_every_response_carries_the_content_security_policy(session, client):
    bare = TestClient(session.app)
    replies = [client.get("/"), client.get("/manifest"), bare.get("/manifest")]
    session.cancel("done")
    replies += [client.get("/"), client.get("/arrays")]

    for reply in replies:
        policy = reply.headers["content-security-policy"]
        assert "default-src 'none'" in policy and "connect-src 'self'" in policy
        assert "script-src 'self' https://cdn.jsdelivr.net 'sha256-" in policy
        assert "base-uri 'none'" in policy and "form-action 'none'" in policy


def test_the_policy_allows_exactly_the_pages_inline_scripts():
    page = STATIC_DIR.joinpath("viewer.html").read_text(encoding="utf-8")
    bodies = re.findall(r"<script\b[^>]*>(.*?)</script>", page, re.S)
    hashes = {
        "'sha256-" + base64.b64encode(hashlib.sha256(b.encode()).digest()).decode() + "'"
        for b in bodies
    }
    allowed = set(re.findall(r"'sha256-[^']+'", session_module.CONTENT_SECURITY_POLICY))
    assert len(bodies) == 2 and allowed == hashes


def test_the_host_stops_a_finished_session_outside_its_lock(job, package, tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[tuning]\nssh_host = "enzo"\n', encoding="utf-8")
    host = session_module.TuningHost(config)
    first = host.open(job.paths.root, package)
    old = host.current()
    assert old is not None
    old.cancel("done")
    real_stop = old.stop
    locked_during_stop: list[bool] = []

    def stop(reason: str) -> None:
        locked_during_stop.append(host._lock.locked())
        real_stop(reason)

    old.stop = stop  # type: ignore[method-assign]
    try:
        second = host.open(job.paths.root, package)
        assert locked_during_stop == [False]
        assert _refused_within(first.url, seconds=5)
        assert httpx.get(second.url).status_code == 200
    finally:
        host.stop("test over")
