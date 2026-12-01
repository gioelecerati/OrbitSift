# Guide: multi-year seeds and growth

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
not in the repository: orbitsift-multiyear-fixture.tar.gz in the Zenodo archive, doi:10.5281/zenodo.24568670) holds the tile files, the exposure table, and the survey's own seed tables.
`python benchmarks/fixtures_bundle.py unpack orbitsift-multiyear-fixture.tar.gz` puts it in
`benchmarks/fixtures/multiyear` (= FIX below), where the tests find it without `ORBITSIFT_MULTIYEAR_FIXTURE`; without
it they are skipped. With it unpacked:

```
orbitsift seeds --rows FIX/rows --exposures FIX/exposures.csv.gz --region 3 10 -6 -4 --origin 0 -7 -o out
orbitsift seeds --rows FIX/rows --exposures FIX/exposures.csv.gz --region 17 22 -4 3 --origin 0 -7 -o out
ORBITSIFT_MULTIYEAR_FIXTURE=FIX pytest tests/test_multiyear.py
```

All 64 tables (49 tiles, 15 boxes; 37,829 seeds) have the survey's rows in the survey's order; gamma and its rate agree
to 1e-10 (relative).

With the native kernels and a JPL DE440s kernel (32 MB: https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp,
or `<cache>/de440s.bsp` once `libration` or `classify` has run), `orbitsift grow` adds the growth stage (next section), and
`python benchmarks/validate.py --multiyear FIX --kernel de440s.bsp` runs seeds, growth and the shift controls on the
fixture and compares them with the survey's own code (below).

## Growth (`orbitsift grow`, module `orbitsift.growth`)

```
orbitsift grow --seeds out1 out2 --catalogue out1/catalogue.npz out2/catalogue.npz --kernel de440s.bsp --preset a2 -o cand_real.json
```

Each seed is grown over all years of the catalogue: (1) a two-body fit of its rows (barycentric orbit, light time, CTIO);
(2) every catalogue row of every other night inside the seed's error ellipse (4 sigma plus 1", at most `rcap`), within
1 mag, fitted with the seed rows (rms <= 2 sigma); (3) rows of other seasons (>= 150 d from the seed) that give the
same distance and radial rate within 4 sigma are grouped, and a group with `minfar` nights is fitted with the seed;
(4) every other night is searched with the joint orbit (3.5 sigma, floor 0.5"), 3 passes, outliers beyond 3.5 sigma
removed; (5) the final rule: >= 7 distinct nights, ARCCUT (shortest arc after removing the first or last night) > 183 d,
chi2/nu, a bound orbit in the 25-80 AU box; then P_chance (the chance that the nights beyond the seed's and `minfar`
are all chance rows: Poisson with the expected number of chance attachments over the nights without a member) and the
duplicate rule (best first; a set sharing two rows with a kept one is dropped). The work is the compiled kernel
`native/src/grow.rs`; there is no Python version.

- `--preset a2`: the frozen rule of the 2026 survey (`src/orbitsift/presets/a2.json`: pilot amendment A2, used unchanged
  for the production run): `rcap=20000 minfar=3 maxmem=2 maxc=3000 rcapmin=1800`, final chi2/nu <= 2, P_chance <= 0.02,
  every row in the seed gate. The file records the sha256 of its rule and is refused if edited. Without a preset the
  pilot's start values (`growth.PAR`) apply; `--par K=V` overrides one.
- `--control shiftN` (with seeds made by `seeds --control shiftN`, in their own folder): every night of the catalogue is
  moved rigidly by 20-60" per axis (random per night, seeded by N), so no real object links; what is found is chance.
- The Earth comes from the DE440s kernel on a 0.125-day grid (`growth.earth_table`, the survey's table to the bit).
- Output: `cands` (rows as catalogue indices, `ids` = row keys, `det` = ra, dec, mjd, V per row, `q`, `nights`,
  `chi2nu`, `pch`, `fpr`, `rms`, `arccut`, `gamma`), `sets` (every set before the final cuts: nights, chi2/nu, P_chance),
  `stat` (counters). Results do not depend on `--threads`.
- Numbers: the kernel takes its sine, cosine, arctangent, arcsine, power and fmod from the pure-Rust `libm` crate (the
  survey's `portable` build): the same bits on Linux, macOS and Windows. They are not the bits of the survey's frozen
  2026 run, made with the C library of its Linux machine: digits move in the last places and, about 4 times per million
  seed + row fits, a row crosses a gate edge.

## Growth on the public fixture

The fixture also holds `survey/growth_fixture.json`: the survey's own growth code (its `growlib.py` and `grow`, portable
build) run on the fixture. `orbitsift grow` on the same seed tables gives the same candidates to the last bit (rows,
nights, chi2/nu, P_chance, q; `ORBITSIFT_MULTIYEAR_FIXTURE=FIX ORBITSIFT_DE440S=de440s.bsp pytest tests/test_growth.py`).
On the fixture: 7 candidates, 0 / 0 / 0 in the three shift controls. Of the 13 DES objects with at least 7 nights in the
fixture, 6 are found, the same 6 as the survey's code; the survey found all 13 on its whole strip (RA 0-45 x Dec -7..5),
where their other rows and seeds lie. The fixture is a region cut, not a recall measurement: 3 of the 7 have an ARCCUT
under 183 d inside it, 2 have no seed inside it, and for 2 no group of three far nights (`minfar`) passes the joint
fit on the rows inside it.
