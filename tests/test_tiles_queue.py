"""examples/tiles_queue.py: kill and restart gives the same outputs; STOP; STATUS; failures are retried. Offline: a stand-in for
`orbitsift run` (writes one deterministic file per tile), plus the cached quickstart tile through the real command."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parent.parent / "examples"
FIX = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures"
FAKE = f"""
import hashlib, sys, time
from pathlib import Path
sys.path.insert(0, {str(EX)!r})
import tiles_queue as q
def fake(argv):
    ra, dec, out = argv[2], argv[3], argv[5]
    time.sleep(0.15)
    if ra == "99": return 3                                    # a tile whose service is down
    Path(out, f"{{ra}}_{{dec}}_vet.json").write_text(hashlib.sha1(f"{{ra}},{{dec}}".encode()).hexdigest())
    return 1 if ra == "13" else 0                              # exit 1 = no result: still done
q.cli.main = fake
sys.exit(q.main(*sys.argv[1:]))
"""


def _setup(tmp_path, n=10, extra=()):
    (tmp_path / "fake.py").write_text(FAKE)
    (tmp_path / "tiles.txt").write_text("# test\n" + "".join(f"{10 + k},-7.5\n" for k in range(n)) + "".join(f"{x}\n" for x in extra))
    return [sys.executable, str(tmp_path / "fake.py"), str(tmp_path / "tiles.txt")]


def _outputs(d):
    return {p.name: p.read_text() for p in sorted(Path(d).glob("*_vet.json"))}


def test_kill_and_restart_same_outputs(tmp_path):
    cmd = _setup(tmp_path)
    subprocess.run([*cmd, str(tmp_path / "a")], check=True, capture_output=True)
    p = subprocess.Popen([*cmd, str(tmp_path / "b")], stdout=subprocess.DEVNULL)
    done = tmp_path / "b" / "done.txt"
    t0 = time.time()
    while not (done.exists() and len(done.read_text().split()) >= 3) and time.time() - t0 < 30:
        time.sleep(0.02)
    p.send_signal(signal.SIGKILL)
    p.wait()
    assert 3 <= len(done.read_text().split()) < 10                  # killed in the middle
    subprocess.run([*cmd, str(tmp_path / "b")], check=True, capture_output=True)
    assert _outputs(tmp_path / "a") == _outputs(tmp_path / "b") and len(_outputs(tmp_path / "a")) == 10
    assert sorted(done.read_text().split()) == sorted((tmp_path / "a" / "done.txt").read_text().split())
    st = (tmp_path / "b" / "STATUS.txt").read_text()
    assert "DONE" in st and "done 10 / 10" in st and "disk free" in st and "errors this launch 0" in st


def test_stop_file_and_failures(tmp_path):
    cmd = _setup(tmp_path, n=3, extra=("99,0",))
    out = tmp_path / "o"
    out.mkdir()
    (out / "STOP").write_text("")
    assert subprocess.run([*cmd, str(out)], capture_output=True).returncode == 1 and not (out / "done.txt").exists()
    os.remove(out / "STOP")
    subprocess.run([*cmd, str(out)], check=True, capture_output=True)
    assert len((out / "done.txt").read_text().split()) == 3
    err = [json.loads(x) for x in (out / "errors.jsonl").read_text().splitlines()]
    assert [e["tile"] for e in err] == ["99,0"] and err[0]["exit"] == 3
    st = (out / "STATUS.txt").read_text()
    assert "failed tiles" in st and "errors this launch 1" in st
    subprocess.run([*cmd, str(out)], check=True, capture_output=True)  # the failed tile is tried again, the others are not
    assert len((out / "errors.jsonl").read_text().splitlines()) == 2 and "this launch 0" in (out / "STATUS.txt").read_text()


@pytest.mark.skipif(not (FIX / "cache").exists(), reason="benchmark fixtures not present")
def test_real_tile_through_the_runner(tmp_path, monkeypatch):
    import shutil
    sys.path.insert(0, str(EX))
    import tiles_queue
    from orbitsift import cli
    shutil.copytree(FIX / "cache", tmp_path / "cache")
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path / "cache"))
    (tmp_path / "t.txt").write_text("18.5,-7.5\n")
    assert tiles_queue.main(str(tmp_path / "t.txt"), str(tmp_path / "q"), "--no-static") == 0
    assert cli.main(["run", "--tile", "18.5", "-7.5", "--outdir", str(tmp_path / "d"), "--no-static"]) == 0
    a, b = (json.loads((tmp_path / x / "018-08_vet.json").read_text()) for x in ("q", "d"))
    assert a["summary"] == b["summary"] and (tmp_path / "q" / "done.txt").read_text() == "18.5,-7.5\n"
