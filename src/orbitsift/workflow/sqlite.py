"""Single coordinator/local-disk SQLite backend; workers use coordinator RPC later.

Expired leases are quarantined, not reassigned: a lost connection is not proof
that a worker stopped. Only an operator/coordinator may release a blocked job.
"""
from contextlib import contextmanager
import json
import math
import sqlite3
import time
import uuid

from .models import Job, Result, canonical, identifier


class Conflict(ValueError):
    pass


class StaleLease(Conflict):
    pass


class Queue:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            self.db.close()
            raise ValueError("unsupported database version")
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, spec TEXT NOT NULL,
            state TEXT NOT NULL CHECK(state IN ('queued','running','done','blocked')),
            created REAL NOT NULL, result TEXT);
        CREATE TABLE IF NOT EXISTS dependencies (
            job TEXT REFERENCES jobs(id), dependency TEXT REFERENCES jobs(id),
            PRIMARY KEY(job,dependency));
        CREATE TABLE IF NOT EXISTS attempts (
            token TEXT PRIMARY KEY, job TEXT NOT NULL REFERENCES jobs(id),
            worker TEXT NOT NULL, started REAL NOT NULL, expires REAL NOT NULL,
            ended REAL, outcome TEXT);
        CREATE UNIQUE INDEX IF NOT EXISTS one_active_attempt ON attempts(job) WHERE ended IS NULL;
        CREATE TABLE IF NOT EXISTS events (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT, job TEXT NOT NULL REFERENCES jobs(id),
            at REAL NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS job_state ON jobs(state,created);
        PRAGMA user_version=1;
        ''')

    def close(self):
        self.db.close()

    @contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _event(self, job, kind, detail):
        self.db.execute("INSERT INTO events(job,at,kind,detail) VALUES(?,?,?,?)",
                        (job, time.time(), kind, canonical(detail)))

    def _enqueue(self, job):
        # Snapshot mutable parameter dictionaries at the persistence boundary.
        spec = canonical(job.to_dict())
        job = Job.from_dict(json.loads(spec))
        if self.db.execute("SELECT 1 FROM jobs WHERE id=?", (job.id,)).fetchone():
            return job.id
        for dep in job.dependencies:
            if not self.db.execute("SELECT 1 FROM jobs WHERE id=?", (dep,)).fetchone():
                raise Conflict("dependencies must already exist (DAG insertion order)")
        self.db.execute("INSERT INTO jobs VALUES(?,?,'queued',?,NULL)", (job.id, spec, time.time()))
        self.db.executemany("INSERT INTO dependencies VALUES(?,?)",
                            [(job.id, dep) for dep in set(job.dependencies)])
        self._event(job.id, "enqueued", {})
        return job.id

    def enqueue(self, job):
        with self._transaction():
            return self._enqueue(job)

    @staticmethod
    def _duration(seconds):
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("lease duration must be finite and positive")

    def claim(self, worker, capabilities=(), lease_seconds=300):
        identifier(worker)
        self._duration(lease_seconds)
        with self._transaction():
            rows = self.db.execute('''SELECT * FROM jobs j WHERE state='queued' AND NOT EXISTS
                (SELECT 1 FROM dependencies d JOIN jobs p ON d.dependency=p.id
                 WHERE d.job=j.id AND p.state!='done') ORDER BY created,id''')
            for row in rows:
                job = Job.from_dict(json.loads(row["spec"]))
                if not set(job.requires).issubset(capabilities):
                    continue
                token = uuid.uuid4().hex
                now = time.time()
                self.db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,NULL,NULL)",
                                (token, job.id, worker, now, now + lease_seconds))
                self.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job.id,))
                self._event(job.id, "claimed", {"worker": worker, "token": token})
                return {"job": job.to_dict(), "id": job.id, "token": token,
                        "expires": now + lease_seconds}
        return None

    def _active(self, token):
        row = self.db.execute('''SELECT a.*,j.state FROM attempts a JOIN jobs j ON j.id=a.job
                                WHERE token=?''', (token,)).fetchone()
        if not row or row["ended"] is not None or row["state"] != "running" or row["expires"] <= time.time():
            raise StaleLease("attempt no longer owns a live lease")
        return row

    def heartbeat(self, token, lease_seconds=300):
        self._duration(lease_seconds)
        with self._transaction():
            self._active(token)
            self.db.execute("UPDATE attempts SET expires=? WHERE token=?",
                            (time.time() + lease_seconds, token))

    def complete(self, token, result: Result, followups=()):
        followups = tuple(followups)
        encoded = canonical(result.to_dict())
        with self._transaction():
            # Repeated delivery after a lost acknowledgement is safe, but differing
            # results or a different followup list must never be silently accepted.
            receipt = canonical({"result": json.loads(encoded), "followups": [j.id for j in followups]})
            old = self.db.execute("SELECT outcome FROM attempts WHERE token=?", (token,)).fetchone()
            if old and old["outcome"] == receipt:
                return
            row = self._active(token)
            self.db.execute("UPDATE jobs SET state='done',result=? WHERE id=?", (encoded, row["job"]))
            for job in followups:
                self._enqueue(job)
            self.db.execute("UPDATE attempts SET ended=?,outcome=? WHERE token=?",
                            (time.time(), receipt, token))
            self._event(row["job"], "completed", {"token": token, "followups": [j.id for j in followups]})

    def block(self, token, reason):
        identifier(reason)
        with self._transaction():
            row = self._active(token)
            self._block(row, reason)

    def _block(self, row, reason):
        self.db.execute("UPDATE jobs SET state='blocked' WHERE id=?", (row["job"],))
        self.db.execute("UPDATE attempts SET ended=?,outcome=? WHERE token=?",
                        (time.time(), canonical({"blocked": reason}), row["token"]))
        self._event(row["job"], "blocked", {"reason": reason, "token": row["token"]})

    def quarantine_expired(self):
        with self._transaction():
            rows = self.db.execute("SELECT * FROM attempts WHERE ended IS NULL AND expires<=?",
                                   (time.time(),)).fetchall()
            for row in rows:
                self._block(row, "lease_expired_execution_unknown")
            return len(rows)

    def release(self, job_id, *, evidence):
        """Only after verifying the old process stopped or reconciling its outputs."""
        identifier(evidence)
        with self._transaction():
            count = self.db.execute("UPDATE jobs SET state='queued' WHERE id=? AND state='blocked'",
                                    (job_id,)).rowcount
            if not count:
                raise Conflict("only blocked jobs can be released")
            self._event(job_id, "released", {"evidence": evidence})

    def get(self, job_id):
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise KeyError(job_id)
        return {**dict(row), "spec": json.loads(row["spec"]),
                "result": json.loads(row["result"]) if row["result"] else None}

    def events(self, after=0, limit=100):
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be 1..1000")
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in self.db.execute(
            "SELECT * FROM events WHERE sequence>? ORDER BY sequence LIMIT ?", (after, limit))]
