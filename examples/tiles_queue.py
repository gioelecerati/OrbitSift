"""A minimal tile queue on the local SQLite coordinator (orbitsift.workflow): enqueue tiles, then run workers that
claim one tile at a time and call `orbitsift run` on it. Usage:
    python examples/tiles_queue.py enqueue queue.sqlite 18.5,-7.5 19.5,-7.5
    python examples/tiles_queue.py work queue.sqlite worker-a survey
"""
import sys

from orbitsift import cli
from orbitsift.workflow import CandidateRef, Job, Queue, Result


def enqueue(db, *tiles):
    q = Queue(db)
    for t in tiles:
        ra, dec = t.split(",")
        q.enqueue(Job("run", CandidateRef("tiles", f"{ra},{dec}", "1"), "orbitsift-run/1",
                      parameters={"ra": float(ra), "dec": float(dec)}, requires=("nsc",)))
    q.close()


def work(db, worker, outdir):
    q = Queue(db)
    while (lease := q.claim(worker, capabilities=("nsc",), lease_seconds=3600)):
        p = q.get(lease["id"])["spec"]["parameters"]
        code = cli.main(["run", "--tile", str(p["ra"]), str(p["dec"]), "--outdir", outdir])
        q.complete(lease["token"], Result(summary={"exit": code}))
    q.close()


if __name__ == "__main__":
    {"enqueue": enqueue, "work": work}[sys.argv[1]](*sys.argv[2:])
