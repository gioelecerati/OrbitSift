# Workflow foundations (experimental)

`orbitsift.workflow` is an offline Python library for a coordinator, not a deployed
scheduler or HTTP server. It does not start workers, download data or change the
scientific pipeline. The JSON envelope is `orbitsift.workflow/1`, separate from the
existing CLI `orbitsift/1` envelope. No additional dependencies are required.

## Records and identities

- `CandidateRef(namespace, key, revision)` identifies an association at an immutable
  revision. It is not an MPC designation or an assertion that the association is real.
  Different sources retain their namespaces; cross-source deduplication needs evidence.
- `Artifact(uri, sha256, size_bytes, media_type)` references private observations,
  images, fits or manifests. Include observing station, time scale, exposure timing,
  coordinate frame and measurement uncertainties in observation artifacts. The queue
  validates the reference format, **not the bytes**; the adapter must hash and verify
  bytes before reporting success. It never deletes source artifacts.
- `Job` includes candidate revision, stage kind, implementation identity, parameters,
  input artifacts, required worker capabilities and dependency job IDs. Its ID is
  SHA256 of canonical JSON. Include code version and scientific configuration in
  `implementation`/`parameters`: a changed computation must produce a different ID.
  Input array order matters. Do not mutate parameters after constructing a job;
  persistence snapshots the envelope. Duplicate submissions of the same job are safe.
- `Result` records summary, artifacts and provenance (software versions, configuration,
  calibration, input hashes). Default review is `required`. Successful execution does
  not establish reality, novelty, orbital class or publication readiness. Scientific
  assessments belong in separately reviewed, versioned evidence artifacts.

No coordinates or credentials belong in routing keys, URLs or public logs. References
and summaries may still be sensitive: the database and API responses are private.

## Local coordinator example

```python
from orbitsift.workflow import CandidateRef, Job, Queue, Result

q = Queue("workflow.sqlite")
candidate = CandidateRef("synthetic", "example", "manifest-revision-1")
measure = Job("measure", candidate, "photometry-example/1", requires=("photometry",))
q.enqueue(measure)
lease = q.claim("worker-a", capabilities=("photometry",))
if lease:
    # Perform work outside the database transaction; heartbeat during long tasks.
    q.heartbeat(lease["token"], lease_seconds=300)
    fit = Job("fit", candidate, "orbit-example/1", dependencies=(lease["id"],))
    q.complete(lease["token"], Result(summary={"example_only": True}), followups=(fit,))
q.close()
```

The example contains no scientific execution. A real adapter must persist and verify
its output artifacts before completion, enforce disk reserves and respect shared
service limits. Dependent jobs can look up their parents' immutable results with
`get()`. Submitting the result and all immediate followups is one transaction:
no crash window between acknowledging a stage and creating its next jobs. Retries
of the same completion are accepted only with identical results and followup IDs.

## Assignment and recovery contract

States: `queued → running → done`, or `running → blocked → queued` after reconciliation.
Dependencies must exist before enqueue, so insertion order forms a DAG. Only `done`
unlocks dependents. Claims are exclusive across local coordinator connections and
carry a fresh opaque attempt token. Heartbeat and completion require that token and
an unexpired lease; older attempts cannot overwrite newer results. The coordinator
clock is authoritative. Workers should renew well before expiry.

Expiry does **not** prove process death. `quarantine_expired()` records blocked work;
`release(job_id, evidence=...)` is an administrative action only after verifying
termination or reconciling existing outputs. Workers must stop publishing when their
lease is lost. Immutable per-attempt output paths avoid file overwrites outside the
DB's protection. This is not an exactly-once execution guarantee.

`block(token, reason)` records resource/service/input failures without retry storms.
No automatic retry budget, process termination, disk admission, service rate limiter,
priority policy or authentication is implemented here. Those are coordinator/adapter
responsibilities. A service semaphore must span workers; per-process request limits
are insufficient. Do not interpret an empty claim as a consumed queue: dependencies,
capabilities or blocked jobs may prevent assignment.

`events(after=sequence, limit=100)` supplies a durable, paginated change stream for
future dashboards/API clients. Event readers must persist their cursor and handle
replay. Attempts retain worker, token, lease times and outcome for provenance.

## Scaling boundary

Keep SQLite WAL on the coordinator's **local disk**, never on SMB/NFS or a shared NAS.
Remote workers should access one coordinator via authenticated RPC, not open this
file. The present backend suits a small fleet; it serializes writes and scans ready
jobs. It is not claimed to support an arbitrarily large queue.

A future PostgreSQL adapter can preserve the records and method semantics while
using transactional row locking and indexed capability scheduling. An HTTP layer can
map enqueue/claim/heartbeat/complete/block/get/events to endpoints with worker identity,
capability authorization, token scoping, payload limits and TLS. Do not expose the
current library directly as an unauthenticated network API. For external message
brokers, add a transactional outbox and idempotent consumers; database completion
alone cannot atomically publish to a broker.

Schema/database version 1 rejects unsupported future versions. Future changes need
explicit migrations; never reset a queue to upgrade it. Existing live feeders are
not migrated by importing this module.
