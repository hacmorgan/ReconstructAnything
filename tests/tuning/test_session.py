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
from reconstruct_anything.tuning.session import TuningSession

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
    with pytest.raises(FileNotFoundError, match="arrays file"):
        TuningSession(job.paths.root, package, ssh_host="enzo", idle_seconds=60)
