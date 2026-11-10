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

## With a queue

For a fleet, a queue avoids handing out lists by hand. `orbitsift.workflow` is a small library for a coordinator
(job records, leases, dependencies; [workflow.md](workflow.md)) on a local SQLite file. `examples/tiles_queue.py`
puts tiles in it and runs a worker that claims one tile at a time:

```bash
python examples/tiles_queue.py enqueue queue.sqlite 18.5,-7.5 19.5,-7.5
python examples/tiles_queue.py work queue.sqlite worker-a survey
```

(Output pending: this command could not be run on 10 November 2026 because the services were down. Until it is, treat it as untested.)

The SQLite file must stay on the coordinator's local disk; remote workers need an authenticated service in front of
it (not included). A worker that dies leaves its lease to expire; `quarantine_expired()` and `release()` in
[workflow.md](workflow.md) handle that.

## What the survey did

The survey this code comes from ran per-tile jobs on several machines: about 24,000 tiles, of which about 21,500
tile cores were fully evaluated in the 30-150 AU mode, plus the cross-tile, near and far passes, with the catalogue
tiles fetched once and shared between the machines.
