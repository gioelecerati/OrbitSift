# Guide: running on several machines

A survey of thousands of tiles is many independent `orbitsift run` jobs: each tile is linked and vetted on its own
(`--blocks 3` and `--near` read their neighbours' cached rows, nothing else). What limits it is not the CPU but the
shared public services, above all the Astro Data Lab TAP service that serves the catalogue and the static check.

The commands below are run from the root of a clone of the repository; see the note on the queue example.

## The simple way: split the tile list

Give each machine its own list of tiles, its own cache and its own output directory, and run the same command:

```bash
orbitsift run --tile 18.5 -7.5 --outdir survey
orbitsift run --tile 19.5 -7.5 --outdir survey
```

Outputs are `survey/<tile>_links.json` and `survey/<tile>_vet.json`; a re-run with the same inputs is skipped, so an
interrupted list is resumed by running it again. Merge the `*_vet.json` files at the end; a link belongs to the tile
whose cell holds its mean position, so neighbouring tiles do not report the same object (near mode is the exception:
merge its links on shared detection ids).

Rules that matter more than speed:

- **One OrbitSift process per service per site.** Request spacing and concurrency (`[net]` in
  [config.md](config.md)) are per process; ten machines with ten processes each are a hundred clients to Data Lab.
  Download the catalogue tiles once, on one machine, at the default rate, and copy the cache (`--cache-dir`) to the
  others; the CPU-bound linking then needs no network. The static check (one query per detection of the links that
  pass the local vetoes) and `--ident` still query: run them from one place, or with `--no-static` on the workers and
  `vet` later on the survivors only.
- **Keep the cache.** Tiles are 0.5-10 MB each; a full sky is tens of GB. Put it on a disk with room, outside the
  system disk of a laptop.
- **Same version and settings everywhere.** The inputs key of every output includes the version and the settings;
  outputs made with different settings are not comparable.

## One machine, resumable

`examples/tiles_queue.py` runs `orbitsift run` over a tile list on one machine and can be killed and relaunched at any
time: finished tiles go to `done.txt` and are skipped, failed ones to `errors.jsonl` and are tried again. Create `STOP`
in the output folder to end after the current tile; `STATUS.txt` shows done / total, rate, ETA, errors and free disk.
It also stops when the disk is nearly full or after 5 failures in a row (a service is down: relaunch later).

```bash
python examples/tiles_queue.py tiles.txt survey --no-static     # tiles.txt: one "ra,dec" per line
cat survey/STATUS.txt
touch survey/STOP                                               # clean stop; rm survey/STOP, then relaunch to resume
```

## With a queue

For a fleet that should take work as it frees up, `orbitsift.workflow` is a small coordinator (job records, leases,
dependencies; [workflow.md](workflow.md)) on a local SQLite file. The file must stay on the coordinator's local disk;
remote workers need an authenticated service in front of it (not included). A worker that dies leaves its lease to
expire; `quarantine_expired()` and `release()` handle that.

## Running a large search on a few ordinary computers

The survey this code comes from ran on what was at home: one desktop with a large data disk, three laptops and a
small handheld Linux PC, all on one home network, with paid cloud machines only for short bursts. About 24,000 tiles
(21,500 tile cores fully evaluated in the 30-150 AU mode), plus the cross-tile, near, far, multi-year and recovery passes.
What made it work:

- **Fetch once, share read-only.** One machine downloaded each catalogue tile once, one stream per service, with a
  contact header. The others read the tiles from it through a temporary read-only HTTP server on the home network
  (`python -m http.server --directory <the tile folder>`), started for the job and stopped after it.
- **Fixed work lists, not live scheduling.** Each machine got its own list of tiles or sky blocks and ran one runner like
  the example above: a done-list, a STOP file, a STATUS file, a free-disk check before each task. A reboot, a sleeping
  laptop or a crash costs the task in hand; relaunching the same command resumes. Results were copied back at the end.
- **Leave the machines usable.** Workers ran at low priority (`nice 19` / below-normal) with a thread cap, a RAM ceiling
  (about 70%) and a disk reserve; large outputs went to the disk with room, never to a system disk.
- **Same code, same numbers.** Every worker ran the same commit (checked by hash before a frozen run); the compiled
  kernels use a portable maths library, so Linux, macOS and Windows give the same bits.
- **Controls with every pass.** Each real pass was followed by the same pass on shifted catalogues (`--control
  shiftN`), on the same machine and list, so a false-alarm rate exists for every result.
- **Scale of a pass.** The seeded recovery over the whole NSC footprint (91 sky blocks, real + 3 controls): rebuilding
  the block catalogues took about 3.5 hours on the desktop with 3 fetchers; the passes about 1 hour on a second machine.
