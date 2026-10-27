# Command line

```
orbitsift [--config FILE] [--cache-dir DIR] [--site CODE] <command> [options]
```

Every command prints a short summary and writes one JSON file (name shown on screen; `-o` to choose).
`orbitsift <command> --help` lists all options.

## Catalogue search

| Command | Input | Output | Notes |
|---|---|---|---|
| `fetch --tile RA DEC` or `--box RA0 RA1 DEC0 DEC1` | | cache | Downloads single-night objects and exposures; prints counts and coverage. |
| `link --tile RA DEC` | cache (fetched if needed) | `<tile>_links.json` | `--dist MIN MAX` (AU), `--dtmax DAYS`, `--min-nights N`. With `--tile`, links outside the tile's own cell are dropped (they belong to the neighbour). |
| `vet LINKS.json` | `link` output | `<tile>_vet.json` | `--no-static` skips the TAP static check (faster, weaker), `--no-kepler`, `--ident` adds JPL sb_ident for survivors. |
| `run --tile RA DEC` | | both files in `--outdir` | `link` + `vet` in one go; accepts the options of both. |

Link entries: `nights`, `dist_au` (from the linking fit), `rms` ["], `V`, mean `ra`/`dec`, NSC object
`ids`, and `det` = [ra, dec, mjd, V] per night. After `vet`, each has a `vet` block with the test
values, `veto_*` flags and `survives`.

## Reporting

| Command | Notes |
|---|---|
| `export-ades VET.json -o out.psv` | All NSC DR2 measurements of the surviving links (or `--links 0,3`), trkSub = prefix + number (`--first N`). Needs `--submitter` and `--observers` (or config). |
| `export-ades FORCED.json -o out.psv` | The measurements with `"accepted": true` (edit the JSON to change the selection), trkSub of the input track, observers from the FITS headers. |
| `--validate --email ADDRESS` | Sends the file to the MPC validation endpoint and prints the answer. Nothing is submitted. |

## Follow-up of one object (input: ADES PSV)

| Command | Output | Notes |
|---|---|---|
| `fit OBS.psv [--trk ID] [--samples N]` | `<trk>_orbit.json` | Best bound barycentric orbit, covariance, elements, residuals; with `--samples` the uncertainty cloud and element percentiles. |
| `precover OBS.psv [--max-tiles N]` | `<trk>_precovery.json` | Candidates sorted by number of points, then rms; `per_year` gives searched exposures, expected detections and cloud size. |
| `forced OBS.psv [--start DATE --end DATE --max-ext ARCSEC --plot]` | `<trk>_forced.json`, `<trk>_forced.png` | Downloads CCDs to `<cache>/ccd` (or `--download-dir`). |
| `libration OBS.psv` or `--elements A E I NODE PERI M --epoch JD` | `<name>_libration.json` | `--kyr 100 --clones 20 --plot`. From observations, clones are orbit samples. |

`--trk` picks a track when the file holds several (trkSub, provID or permID). Observation sigma in fits
is the config value `[orbit] sigma` (0.15") for every point, because catalogue and forced errors are
both dominated by systematics at that level.
