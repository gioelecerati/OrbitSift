"""Offline fault/restart and competing-coordinator tests, using synthetic candidates."""
from concurrent.futures import ThreadPoolExecutor
import json
import pytest
from orbitsift.workflow import Artifact, CandidateRef, Job, Queue, Result, Conflict, StaleLease


def job(kind="measure", **kwargs):
    return Job(kind, CandidateRef("synthetic", "example", "revision-1"), "test/1", **kwargs)


def test_contract():
    a = job(inputs=(Artifact("private://image", "a" * 64, 50),), parameters={"backend": "example"})
    assert Job.from_dict(json.loads(json.dumps(a.to_dict()))).id == a.id
    with pytest.raises(ValueError):
        job(parameters={"bad": float("nan")})
    with pytest.raises(ValueError):
        Artifact("private://image", "bad", 50)
    with pytest.raises(ValueError):
        Job.from_dict({**a.to_dict(), "schema": "future/2"})
    with pytest.raises(ValueError):
        Result(review="confirmed").to_dict()


def test_concurrent_claim_and_idempotency(tmp_path):
    path = tmp_path / "queue.db"
    q = Queue(path)
    j = job(requires=("photometry",))
    assert q.enqueue(j) == q.enqueue(j)
    assert q.claim("wrong", ("orbit",)) is None
    q.close()

    def claim(i):
        q = Queue(path)
        try:
            return q.claim(f"worker-{i}", ("photometry",))
        finally:
            q.close()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(claim, range(8)))
    assert sum(r is not None for r in results) == 1


def test_completion_followups_atomic_and_restart(tmp_path):
    path = tmp_path / "queue.db"
    q = Queue(path)
    parent = job()
    q.enqueue(parent)
    lease = q.claim("worker")
    child = job("fit", dependencies=(parent.id,))
    invalid = job("bad", dependencies=("missing",))
    with pytest.raises(Conflict):
        q.complete(lease["token"], Result(), (child, invalid))
    assert q.get(parent.id)["state"] == "running"
    with pytest.raises(KeyError):
        q.get(child.id)
    q.complete(lease["token"], Result(), (child,))
    q.close()
    q = Queue(path)
    q.complete(lease["token"], Result(), (child,))  # lost response, retry
    with pytest.raises(StaleLease):
        q.complete(lease["token"], Result(summary={"different": True}), (child,))
    assert q.claim("worker")["id"] == child.id
    assert q.get(parent.id)["result"]["review"] == "required"
    assert len([e for e in q.events() if e["kind"] == "completed"]) == 1
    q.close()


def test_dependencies_and_stale_worker_fencing(tmp_path):
    q = Queue(tmp_path / "queue.db")
    a = job()
    q.enqueue(a)
    b = job("fit", dependencies=(a.id,))
    q.enqueue(b)
    lease = q.claim("worker")
    assert q.claim("other") is None
    q.heartbeat(lease["token"])
    q.db.execute("UPDATE attempts SET expires=0 WHERE token=?", (lease["token"],))
    with pytest.raises(StaleLease):
        q.complete(lease["token"], Result())
    assert q.quarantine_expired() == 1
    assert q.claim("other") is None  # network timeout cannot authorize duplicate work
    q.release(a.id, evidence="Synthetic worker termination verified")
    new = q.claim("replacement")
    assert new["token"] != lease["token"]
    with pytest.raises(StaleLease):
        q.heartbeat(lease["token"])
    q.block(new["token"], "disk_reserve")
    assert q.get(a.id)["state"] == "blocked"
    assert q.claim("other") is None
    q.close()
