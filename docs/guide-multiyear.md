# Guide: multi-year seeds

`link --mode dense` links one season of one tile. Objects that NSC DR2 sees only a few nights per year (the DES wide
survey cadence) need a different start: short *seeds* (three nights within 120 days) that a growth stage then extends
over all years. `orbitsift seeds` (module `orbitsift.multiyear`) makes those seeds; it is the seed stage of the survey's
2026 multi-year pilot, and on the public fixture it gives that pilot's seed tables exactly.

## Inputs (all local; nothing is sent anywhere)

- **Tile files**: one gzipped CSV per 1 x 1 degree tile, named `<tile>.csv.gz` (`026+00` = RA 26-27, Dec 0-1), with the
  columns of `catalog.orphans` (NSC DR2 objects with `deltamjd` < 0.6: id, ra, dec, mjd, deltamjd, ndet, the six band
  magnitudes, class_star, fwhm, flags, gaia, ls). A tile file holds the cell plus a 0.15 deg margin (RA margin
  0.15 / cos(dec0 + 0.5)): `multiyear.tile_box`. Extra columns are ignored.
- **Exposure table**: NSC DR2 `nsc_dr2.exposure` rows of the DECam exposures (exposure, mjd = start, filter, exptime,
  ra, dec, depth95) as CSV; it must hold every exposure of the tile rows.

## What it does

1. Each row gets its exposure (the one whose interval holds its time, else the nearest within 0.002 d, 0.02 d for
   merged rows; rows of no exposure are dropped) and a magnitude error from the exposure depth. Cuts: flags <= 1, no band
   magnitude brighter than 20, 0.7" <= fwhm <= 3.0", no Gaia or Legacy Survey counterpart.
2. Per tile, the exposure cap and the clump mask of `orbitsift.dense`.
3. Row keys (`multiyear.key64`): an NSC id `a_b` becomes (a << 32) | b; any other id (a catalogue whose ids are row numbers
   of one file) becomes a hash of exposure and position, so a detection keeps one key in every file that holds it.
4. Seeds on every tile, and on every 2 x 2 degree box of the region (lattice of stride 2 through `--origin`, offsets 0
   and 1: an object that crosses a tile edge within its three nights is still seeded). Windows `multiyear.WINDOWS`:
   25-80 AU, three nights within 120 days among the 64 nearest covering nights, kept from 3 nights. A tile with more
   than 100,000 rows keeps the production windows (40 days, 8 nights, 4 nights kept); a box that large is not seeded.
5. `--catalogue`: the region's rows once each (level 0 = rows that passed the cuts and masks, level 1 = every other row
   of the tiles that are not that dense), the input of the growth stage.

The observer is the survey's (`--observer ctio`: geocentre + CTIO by sidereal time). With the MPC site model
(`--observer site`) borderline links change: 17 of the 64 fixture tables differ.

## Output

`<outdir>/tiles/<tile>.npz`, `<outdir>/b20/<corner>.npz`, `<outdir>/b21/<corner>.npz`: `off` (seed i = rows
`key[off[i]:off[i + 1]]`), `key` (uint64 row keys), `g`, `gd` (1/distance [1/AU] and its rate [1/day] at the seed's
reference time), `nights`, `stat` (JSON: the core's counters, rows, deep). `seeds.json` summarises the run. A table that
exists is kept; `--force` remakes all.

## Check on the public fixture

The fixture (49 tiles in two regions, RA 3-10 x Dec -6..-4 and RA 17-22 x Dec -4..3, about 95 MB; a download bundle,
not in the repository) holds the tile files, the exposure table, and the survey's own seed tables. With it unpacked:

```
orbitsift seeds --rows FIX/rows --exposures FIX/exposures.csv.gz --region 3 10 -6 -4 --origin 0 -7 -o out
orbitsift seeds --rows FIX/rows --exposures FIX/exposures.csv.gz --region 17 22 -4 3 --origin 0 -7 -o out
ORBITSIFT_MULTIYEAR_FIXTURE=FIX pytest tests/test_multiyear.py
```

All 64 tables (49 tiles, 15 boxes; 37,829 seeds) have the survey's rows in the survey's order; gamma and its rate agree
to 1e-10 (relative).
