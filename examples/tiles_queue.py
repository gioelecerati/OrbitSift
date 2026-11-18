"""Run `orbitsift run` over a list of tiles on one machine, resumable, with a STOP file and a STATUS file.

    python examples/tiles_queue.py TILES.txt OUTDIR [run options, e.g. --no-static --ident]

TILES.txt: one tile centre "ra,dec" per line (# comments allowed). In OUTDIR:
  done.txt     tiles finished (exit 0 or 1 = no result); a restart skips them, so kill and relaunch at any time
  errors.jsonl tiles that failed (network, bad input, internal); they are tried again on the next launch
  STATUS.txt   done / total, this launch, rate, ETA, errors, disk free (rewritten after every tile)
  STOP         create it to stop cleanly after the current tile (remove it before relaunching)
The tile outputs are the usual <tile>_links.json / <tile>_vet.json in OUTDIR. The runner also stops when the disk holding
OUTDIR has less than MIN_FREE_GB free, or after MAX_ERRORS failures in a row (a service is down: wait, then relaunch).
One process per machine is the polite default: request limits are per process (docs/guide-machines.md).
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

from orbitsift import cli

MIN_FREE_GB, MAX_ERRORS = 5.0, 5


def tiles(path):
    return [ln.split("#")[0].strip() for ln in Path(path).read_text().splitlines() if ln.split("#")[0].strip()]


def status(out, total, done, n_launch, t0, errors, state):
    el = time.time() - t0
    rate = n_launch / el * 3600 if el > 0 and n_launch else 0.0
    left = total - len(done)
    txt = (f"updated {time.strftime('%Y-%m-%d %H:%M:%S')}  {state}\n"
           f"done {len(done)} / {total} (this launch {n_launch})\n"
           f"rate {rate:.1f} tiles/h" + (f", ETA {left / rate:.1f} h\n" if rate else "\n") +
           f"errors this launch {errors}\n"
           f"disk free {shutil.disk_usage(out).free / 1e9:.1f} GB\n")
    (out / "STATUS.tmp").write_text(txt)
    os.replace(out / "STATUS.tmp", out / "STATUS.txt")


def main(tile_file, outdir, *run_args):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    todo_all = tiles(tile_file)
    done = set(tiles(out / "done.txt")) if (out / "done.txt").exists() else set()
    if (out / "STOP").exists():
        print(f"{out / 'STOP'} exists: remove it to run")
        return 1
    t0, n, errors, streak, state = time.time(), 0, 0, 0, "running"
    status(out, len(todo_all), done, n, t0, errors, state)
    for t in [t for t in todo_all if t not in done]:
        if (out / "STOP").exists():
            state = "STOPPED: STOP file"
            break
        if shutil.disk_usage(out).free < MIN_FREE_GB * 1e9:
            state = f"STOPPED: less than {MIN_FREE_GB:g} GB free"
            break
        ra, dec = t.split(",")
        code = cli.main(["run", "--tile", ra.strip(), dec.strip(), "--outdir", str(out), *run_args])
        if code in (0, 1):
            with open(out / "done.txt", "a") as f:
                f.write(t + "\n")
            done.add(t)
            n, streak = n + 1, 0
        else:
            errors, streak = errors + 1, streak + 1
            with open(out / "errors.jsonl", "a") as f:
                f.write(json.dumps(dict(tile=t, exit=code, at=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
            if streak >= MAX_ERRORS:
                state = f"STOPPED: {streak} failures in a row (exit {code}); relaunch later"
                break
        status(out, len(todo_all), done, n, t0, errors, state)
    else:
        state = "DONE" if len(done) == len(set(todo_all)) else "DONE with failed tiles (relaunch to retry)"
    status(out, len(todo_all), done, n, t0, errors, state)
    print(state)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
