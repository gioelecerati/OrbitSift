# Command line

```
orbitsift [--config FILE] [--cache-dir DIR] [--site CODE] <command> [options]
```

Every command prints a short summary and writes one JSON file (name shown on screen; `-o` to choose).
`orbitsift <command> --help` lists all options. Every command also takes `--json`, `--dry-run` and
`--force` ([machine interface](#machine-interface) below). Nothing is ever submitted to the MPC.

## Catalogue search

| Command | Input | Output | Notes |
|---|---|---|---|
| `fetch --tile RA DEC` or `--box RA0 RA1 DEC0 DEC1` | | cache | Downloads single-night objects and exposures; prints counts and coverage. |
| `link --tile RA DEC` | cache (fetched if needed) | `<tile>_links.json` | `--mode tno|mid|far|multiyear|dense` (presets: 30-150 AU; 15-30 AU, seeds within 20 d; 80-1500 AU, seeds within 120 d, survivors need >= 5 nights; 80-3000 AU in three passes with seeds within 120/250/600 d, extended over all years; dense: 25-80 AU with the anchor linker of `orbitsift.dense`, exposure cap and clump mask, one season, one tile, see method.md), `--dist MIN MAX` (AU), `--dtmax DAYS`, `--min-nights N`. With `--tile`, links outside the tile's own cell are dropped (they belong to the neighbour). `--blocks 3`: cross-tile linking on the 3x3 tiles around `--tile`; `--near`: near mode, 8-35 AU, data 2.5 deg around the tile or box (see method.md). |
| `vet LINKS.json` | `link` output | `<tile>_vet.json` | `--no-static` skips the TAP static check (faster, weaker), `--no-kepler`, `--ident` adds JPL sb_ident for survivors. |
| `run --tile RA DEC` | | both files in `--outdir` | `link` + `vet` in one go; accepts the options of both. |
| `seeds --rows DIR --exposures FILE --region RA0 RA1 DEC0 DEC1` | local tile files + NSC DR2 exposure table | `<outdir>/seeds.json`, seed tables `<outdir>/tiles`, `b20`, `b21` | Multi-year seeds: the anchor linker of `orbitsift.dense` with DES-style windows on every 1-deg tile and 2-deg box (both lattice offsets, `--origin`) of the region; `--catalogue` also writes the growth catalogue; `--control shiftN` seeds a shift control. No network ([guide-multiyear.md](guide-multiyear.md)). |
| `grow --seeds DIR.. --catalogue NPZ.. --kernel BSP` | seed tables + catalogues of `seeds` + JPL DE440s kernel | `cand_<real|shiftN>.json` | Multi-year growth (native kernels): each seed grown over all years, final rule, P_chance, duplicate rule; `--preset a2` the survey's frozen rule; `--control shiftN` the shifted-sky control. No network ([guide-multiyear.md](guide-multiyear.md)). |
| `recover DESIG --catalogue NPZ.. --kernel BSP` | published rows (MPC get-obs, or `--astrometry FILE`) + catalogues of `seeds --catalogue` + DE440s kernel | `recover_<desig>_<real|shiftN>.json` | Seeded recovery (native kernels): the published astrometry as the seed of the growth stage, searched along its corridor over all years; the survey's frozen rule (`presets/lostrec.json`): n >= 4 catalogue nights, dchi <= 3, P* <= 0.05; `--control shiftN`; `--plan MJD0 MJD1` lists the tiles to cover; `--self-test`. Sends only the designation ([guide-recover.md](guide-recover.md)). |
| `link --source NAME` | a source plugin | `<tile>_links.json` | Links detections from a source plugin instead of NSC DR2 (the core `vet` refuses them: its checks use NSC DR2). |
| `rubin --tile RA DEC --start DATE --end DATE` | public Rubin alerts (Fink broker) | `<outdir>/<tile>.csv.gz`, `<outdir>/exposures.csv`, `<outdir>/<tile>_rubin.json` | Rubin detections (DiaSources) of a tile as the standard rows and exposure table: positive, unflagged, not tied to a known object by Rubin, diaObject seen on one night only; one exposure row per (visit, detector), rebuilt from the detections. `--broker` (fink), `--known`, `--min-reliability X`, `-o DIR` (default `rubin`). `--adql [--release dp1|dp2]` only prints the two queries for the Rubin Science Platform (nothing is sent); `--diasource CSV [--detectors CSV]` converts their saved answers instead of asking a broker (not tested on real RSP data). [RUBIN.md](RUBIN.md). |
| `link --rows PATH [--exposures FILE]` | a local table of standard rows (a file, or a folder of `<tile>.csv.gz`) | `<tile>_links.json` | Links a local table instead of NSC DR2, with the site of `--site` (Rubin: X05); no shape cut (the table's maker cleaned it). `--mode dense` needs `--exposures`: rows are matched to their exposure by name, and the footprint radius is the table's `radius`. No `--blocks`, `--near`. The core `vet` refuses these links too. |

Link entries: `nights`, `dist_au` (from the linking fit), `rms` ["], `V`, mean `ra`/`dec`, NSC object
`ids`, and `det` = [ra, dec, mjd, V] per night. After `vet`, each has a `vet` block with the test
values, `veto_*` flags and `survives`.

## Reporting

| Command | Notes |
|---|---|
| `export-ades VET.json -o out.psv` | All NSC DR2 measurements of the surviving links (or `--links 0,3`), trkSub = prefix + number (`--first N`). Needs `--submitter` and `--observers` (or config), and `--allow-ids`: the query names the links' NSC object ids (designated objects only; docs/config.md, "What leaves the machine"). |
| `export-ades LINKS.json --links 0,3 -o out.psv` | Links of a local table (`link --rows`): the rows themselves (mid-exposure time, position and errors, magnitude, band; station = the links' site), `--astcat` (default Gaia3). Nothing is fetched. Not vetted, so no link is exported unless named. |
| `export-ades FORCED.json -o out.psv` | The measurements with `"accepted": true` (edit the JSON to change the selection), trkSub of the input track, observers from the FITS headers. |
| `export-ades TRK_extend.json -o out.psv` | The new points of `extend` (the starting arc is not repeated: add the file's rows to your arc PSV yourself). Skipped, with a warning: points whose second forced pass failed, points on a night that failed leave-one-night-out, and instruments with no MPC station in `ades.ARCHIVAL` (DECam W84, MegaCam 568 before 2022-10-04 and T14 from then, HSC/Suprime-Cam T09, OmegaCAM 309, GPC1 F51, SDSS 645, INT/WFC 950, ...). One block per instrument (its station and aperture); mid-exposure times, astCat Gaia3, band G (the cutouts are calibrated on Gaia G); warns about points whose static test did not run and about a verdict other than `consistent`. Needs `--observers`. |
| `--validate --email ADDRESS` | Sends the file to the MPC validation endpoint and prints the answer. Nothing is submitted. |
| `export INPUT -o FILE --format NAME` | Writes a vet or forced output with an exporter plugin (present only when one is installed). |

`export-ades` warns (and lists in `--json` `warnings`) about nights with a single observation of a track
(the MPC discourages them: drop it or measure a second exposure) and about astCat values that do not
match the catalogue the positions were tied to (Gaia2 for NSC DR2 measurements, Gaia3 for forced and extend ones).

## Follow-up of one object (input: ADES PSV)

| Command | Output | Notes |
|---|---|---|
| `fit OBS.psv [--trk ID] [--samples N] [--backend auto\|internal\|findorb] [--unbound] [--r-min AU]` | `<trk>_orbit.json` | Best bound barycentric orbit, covariance, elements, residuals; with `--samples` the uncertainty cloud and element percentiles. `--backend auto` (default): Find_Orb for arcs of >= `[orbit] findorb_min_seasons` seasons (default 2; a new season after a gap > 120 d) when installed, else the internal fit with the warning `long_arc_internal_fit` (in `warnings`); shorter arcs: internal. `--unbound`: parabolic and hyperbolic orbits too (comets; samples too); `--r-min`: smallest distance of the grid (default 15 AU, down to ~1). `--backend findorb`: the fit is made by Find_Orb (below). |
| `precover OBS.psv [--max-tiles N]` | `<trk>_precovery.json` | Candidates sorted by number of points, then rms; `per_year` gives searched exposures, expected detections and cloud size. |
| `forced OBS.psv [--start DATE --end DATE --max-ext ARCSEC --plot] [--measure photutils]` | `<trk>_forced.json`, `<trk>_forced.png` | Downloads CCDs to `<cache>/ccd` (or `--download-dir`). `--measure photutils`: the measurements are made by photutils (below). |
| `extend OBS.psv [--archives cadc,noirlab,eso,ps1,listing] [--start DATE --end DATE --max-ext ARCSEC] [--backend findorb]` | `<trk>_extend.json` | Grows a short arc with images from several archives: orbit clones, CADC SSOIS search (clone elements only), CCD cutouts (`<cache>/extend/cut`), shift-and-stack against 96 control tracks, PSF fits, static test, refit; repeated while new nights come in. `listing` archives (SMOKA, Gemini, ING) are only listed, with instructions. |
| `itf OBS.psv --itf itf.txt.gz` | `<trk>_itf.json` | `--exclude TRK,... --samples 2000`. The object's own unlinked tracklets in the MPC Isolated Tracklet File: inside the clone cloud, moving like the nearest clone, fitting jointly with the arc; controls on the ITF shifted by +-0.25 deg. Hits are nights to verify, never confirmations. A tracklet whose joint fit fails is listed in `unconverged` (verdict `undecided:unconverged`, exit 1 when there is no hit), not counted as a non-hit; `fits` is the number of joint fits run. |
| `unused OBS.psv` | `<trk>_unused.json` | `--V --clones 400 --start --end --max-exposures 40`. The unused-exposure test: forced S/N with the centroid fixed at the prediction on NSC-era DECam exposures that no input position comes from, against 32 control tracks; pass / fail / inconclusive (rules in `orbitsift.unused`). |
| `identify OBS.psv` | `<trk>_identify.json` | `--clones 50 --cloud both --date YYYY-MM-DD --refresh`. Known objects near the whole orbit cloud: every SBDB TNO and Centaur at its own epoch against the nominal orbit and clones (`known.screen`), and a forward check to a recent date (`known.forward`, sb_ident second pass over the clones' 99% extent + 70"). |
| `known-check OBS.psv [--mpcorb] [--refresh] [--backend findorb]` | `<trk>_knowncheck.json` | `--clones 40`. Designated objects that are this object, compared at THEIR observed dates: our orbit and clones against every MPC orbit (Distant.txt, `--mpcorb` adds MPCORB; Q >= 5 AU) at its first/middle/last arc date, then its published rows for every screened pair (MPC get-obs, designation only) in a joint fit. Catches one-opposition objects a cone at our dates misses; nothing about the object is sent ([guide-known-check.md](guide-known-check.md)). |
| `confirm OBS.psv [--trk ID \| --all] [--exposures T ...] [--archives decam,cfht,hsc] [--twins N] [--backend findorb]`, `confirm LINKS.json --links K,...` | `<trk>_confirm.json`, `<trk>_confirm.psv`; `confirm_batch.json` with `--all` | An independent image test on exposures the rows never used ([guide-confirm.md](guide-confirm.md)): orbit and 400 clones from the rows; local exposure tables decide the coverage; forced photometry and a stack (8 local, 24 null tracks, 4 twins); the rows on their own images; joint fit, leave-one-opposition-out, known-object check; verdict `full_bar`, `stack_confirmed`, `probable`, `not_confirmed`, `not_testable`, `incomplete`, `known:<designation>`, `possible:<designation>`, `undecided:<designations>`, `no_bound_orbit`. Frozen thresholds (`presets/confirm_v2.json`); the report prints the control and known-object rates. Strict outbound mode: only exposure and file ids are sent. `--dry-run` plans with no request. |
| `exposures status [TABLE ...]`, `exposures build --archive decam-nsc\|decam\|cfht\|hsc [--start --end]` | `<cache>/exposures/<archive>.csv.gz` | The local exposure tables of `confirm` (format in `orbitsift.expindex`); `build` queries by date range only. `confirm` also reads the survey formats: `extend --exposures` CSV, CFHT catalogue, SMOKA shot list, NSC DR2 exposure table, `expo.npz`. |
| `lov OBS.psv [--start DATE --end DATE --controls 1,2,3,4 --verify]` | `<trk>_lov.json` | NSC DR2 detections in other seasons along the line of variations (stage A within its width and 0.8 mag, stage B refits and growth); hit / strong by the pre-registered rules, the same for 4 rotated controls, leave-one-season-out on the best strong hit; `--verify` measures the best hit's points on their DECam CCDs (NOIRLab, ~32 MB each). Other catalogues: Python API ([guide-lov.md](guide-lov.md)). |
| `extract IMAGE MASK [--mask-dq7]` | `<image>_cat.json` + `<image>_cat.csv.gz` | Single-epoch catalogue of a DECam Community Pipeline exposure (`*_ooi_*` image, `*_ood_*` data-quality file, all CCDs or some): ra, dec, mag, magerr, fwhm, nbad, ccd, dq7; summary with mid-exposure MJD, filter, zero point, 5-sigma depth, median FWHM, `dq7_kept`. DQ code 7 (CP "diff detect", on movers in repeat sequences) is kept unless `--mask-dq7` ([guide](guide-catalogue.md)). |
| `blindcheck FIELD ... [--vmin --vmax --step-px --snr --inject N]`, then `blindcheck --compare EPHEM.csv --notes NOTES` | `blindcheck_notes.json` + `.sha256`; `<notes>_compare.json` | A blind search for moving sources on registered frames (a FITS cube with a time table, or a directory of frames on one grid), any rate and direction: shift-and-stack of difference frames, linking of single-frame detections, a straight-line fit to every static-looking source; injected movers give the completeness; a table of tracks (field, mean UTC, RA/Dec, uncertainty, rate, every frame). The notes are written with their sha256 BEFORE a prediction is opened; `--compare` verifies the seal and gives measured-minus-predicted offsets against an ephemeris (ra, dec, mjd or utc; e.g. `satfit --ephem`). Nothing is sent anywhere (`orbitsift.blind`). |
| `classify OBS.psv` | `<trk>_classes.json` | `--myr 10 --clones 50 --infl 1 --fit-backend findorb`. Dynamical class from a REBOUND MERCURIUS run (extra `rebound`); see method.md section 7. |
| `libration OBS.psv` or `--elements A E I NODE PERI M --epoch JD` | `<name>_libration.json` | `--kyr 100 --clones 20 --plot`. From observations, clones are orbit samples. `--backend rebound`: REBOUND WHFast integration; `--fit-backend findorb`: Find_Orb orbit, clones drawn from its covariance. |

`forced --backend findorb` makes the confirmation refit (arc + accepted measurements) with Find_Orb;
the predictions stay internal. `precover` always uses the internal fitter.

**External backends.** `findorb` runs Find_Orb's `fo` ($ORBITSIFT_FINDORB, else PATH) in a temporary
directory with the user's Find_Orb settings (`~/.find_orb/environ.dat`; nothing is passed on fo's
command line, because fo saves such settings into environ.dat). Weights: each row's rmsRA/rmsDec, else
`[orbit] sigma`. The orbit JSON gains `backend: "findorb"` and `findorb` = `version`, `ephemeris`,
`perturbers`, `n_used`, `n_rejected`, `rejected` (row numbers), `covariance` (`findorb`, or `internal` on short arcs where Find_Orb writes none), `rms_used_arcsec`, `weighted_rms`,
`elements_helio` (Find_Orb's own heliocentric elements and sigmas at the internal epoch, `epoch_jd_tt`).
`x0`/`v0`/`cov`/`t0_jd_tdb` are at Find_Orb's epoch (TT, within 2 ms of TDB); `rms_arcsec` and
`residuals_arcsec` cover every row, rejected ones included, like the internal fit. `rebound` (extra
`rebound`) integrates the same bodies, masses and initial states with WHFast and adds `backend` and
`rebound` (version) to the result. A backend that is not installed, or Find_Orb without a JPL DE
ephemeris, exits 2. Without `--backend` nothing changes (the inputs key too).

`forced --measure photutils` (extra `photutils`, `images.measure_photutils`) replaces every measurement
on the CCD with photutils and astropy: astropy.wcs for the TPV WCS; Background2D rms (64 px boxes) as
pixel errors; LocalBackground (MMM) in 8-15 px annuli for the Gaia DR3 field stars (G 17-20.3,
unsaturated) and 12-25 px for the target; PSFPhotometry with a circular Gaussian PRF, free FWHM for
the stars (median offset measured - Gaia, FWHM, aperture correction in 3 FWHM with
aperture_photometry) and the stars' FWHM for the target (forced flux at the prediction, then a free
position from the same matched-filter start as the internal fit). The measurements have the same
fields (`snr_fit` = flux / flux_err of the fit, `chi2` = photutils' reduced chi2) plus
`backend: "photutils"` and `photutils` (version); the acceptance cuts are unchanged. It is ~6x slower
(~0.7 s per CCD). Combine with `--backend findorb` for a refit made by published software only.

`--trk` picks a track when the file holds several (trkSub, provID or permID). Observation sigma in fits
is the config value `[orbit] sigma` (0.15") for every point, because catalogue and forced errors are
both dominated by systematics at that level.

## Plugins

| Command | Notes |
|---|---|
| `plugins` | Every plugin entry point found, with group, distribution, version, API version and status (`ok`, `incompatible`, `error`, `conflict`) and the reason. See [plugins.md](plugins.md). |
| `satfit OBS --planet NAME [--ephem TIMES]`, `satmoons OBS --planet NAME` | From the plugin `satellites` ([plugins/satellites](../plugins/satellites)): orbit of an object bound to Jupiter, Saturn, Uranus or Neptune (N-body, DE440s + REBOUND), its ephemeris, the known moons near its rows (JPL Horizons). |

## Machine interface

### `--json`

The command's human text goes to stderr and stdout holds exactly one JSON document:

```json
{"schema": "orbitsift/1", "command": "run", "orbitsift": "0.1.2", "ok": true, "exit_code": 0,
 "output": "q/018-08_vet.json", "skipped": false, "result": {"verdict": "candidates", ...}, "error": null}
```

| Field | Meaning |
|---|---|
| `schema` | `orbitsift/1`. Fields are only added within a schema version; a rename or removal changes it. |
| `ok`, `exit_code` | `ok` is `exit_code == 0` (codes below). |
| `output` | The main output file, or null. |
| `skipped` | True when the output was up to date and `result` is its stored summary. |
| `result` | Command-specific, below; always has a `verdict`. Null on errors. |
| `error` | Null, or `{"kind": "bad_input" | "network" | "internal" | "interrupted", "message": ...}`. |

Non-finite numbers are written as null. The `result` is also stored in the output file (`summary`;
`result` for `libration`), next to `inputs` = `{"key", "orbitsift"}`.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Done, with a result (a surviving link, a fitted orbit, a consistent precovery, a written file, ...). |
| 1 | No result: the verdict starts with `no_` or `not_` (no links, no survivors, no bound orbit, not consistent, nothing to export). |
| 2 | Bad input: arguments, missing or malformed files, settings. |
| 3 | Network or service error (after the retries of `[net]`); cached data are kept, re-run to resume. |
| 4 | Internal error (a bug: please report it with the traceback from stderr). |
| 130 | Interrupted. |

No command asks questions or waits for input.

### Re-runs, `--force`, `--dry-run`

An output file records a key of its inputs (orbitsift version, arguments, settings except cache and
network, the content of the input file, the versions of plugins that affect it). Running the same
command again with the same inputs prints `... is up to date` and returns the stored result without
recomputing; `--force` recomputes. Outputs whose network checks failed (a link `unchecked:...`) are
always recomputed. Downloads are cached separately and never fetched twice (`fetch` and the cache
need no key: delete the cache files to refetch).

`--dry-run` does nothing except say what would happen: each service query (`fetch` list, `cached` or
not), the number of queries, the download size and a time range (estimates from typical answers of the
public services), what is computed, and `would_skip` if the output is up to date. `precover` and
`forced` fit the orbit locally (seconds) to know which tiles and archive searches they need.

### Results

Links (in `link`, `vet`, `run`): `index`, `nights`, `n` (detections), `dist_au`, `rms_arcsec`, `V`,
`ra`, `dec`. With `--mode dense` the links of the output file also carry the anchor linker's evidence (`nrms`, `tn`,
`found`, `expn`, `intra_n`, `intra_c`, `vet_ok`; see `orbitsift.dense`) and the file a `dense` block (rows at each
reduction, exposures dropped, masked area, the core's counters). After vetting each link also has:

| Field | Meaning |
|---|---|
| `verdict` | `survives`; `known:<name>` (survives, and a known object is predicted within 120"); `vetoed:<reasons>` (comma-separated: `miss`, `crtrail`, `intra`, `static`, `kepler`, `plugin_<name>`); `unchecked:static_query_failed` (the static TAP check failed: re-run). |
| `vetoes` | The reasons as a list. |
| `known_checked`, `known` | Whether `--ident` ran for this link; `[{name, dist_arcsec, V}]` nearest first (up to 30'). |
| `kepler` | `{passed, rms, r, a, e, i}` of the two-body test, or null if not run. |
| `plugins` | `{name: result}` of plugin vetters. |

| Command | `verdict` | Other `result` fields |
|---|---|---|
| `seeds` | `seeded`, `no_tiles` | `outdir`, `region`, `boxes`, `units` (seed tables), `computed`, `seeds`, `missing_tiles`, `observer`, `control`, `par`, `catalogue_rows` |
| `grow` | `grown`, `no_candidates` | `cands` (`ids`, `det`, `q`, `nights`, `chi2nu`, `pch`, `fpr`, `rms`, `arccut`, `gamma`), `sets`, `stat`, `nseeds`, `missing`, `nraw`, `control`, `par`, `preset` (`name`, `rule_sha256`) |
| `recover` | `recovered`, `hint`, `ambiguous`, `not_recovered`, `not_searchable`, `planned`, `self_test_ok` | `decision` (per seed: `kind`, `ids`, `det`, `n`, `nrow`, `dchi`, `pstar`, `T`, `fpr`, `chi2nu`, `r_au`, `q`), `seed`, `sets`, `stat`, `orbit` (`before`, `after`: `a`, `sigma_a`, `rms`, `arc_days`), `preset` |
| `rubin` | `written`, `no_rows`, `adql` | `tile`, `source` (broker name or `rsp`), `sources` (DiaSources in the tile box), `detections`, `nights`, `exposures`, `rows`, `exposure_table`, `site`; with `--adql`: `release`, `queries` `{diasource, detectors}`, `sent` (always false) |
| `fetch` | `fetched` | `region`, `box`, `single_night_objects`, `detections`, `nights`, `exposures`, `nights_covering_centre`, `cache_dir` |
| `link` | `linked`, `no_links`, `not_searched` (a tile too dense to link: `--blocks`, `--near`, `--mode dense`) | `region`, `source`, `detections`, `nights`, `n_links`, `edge_links_dropped`, `links`; `not_searched` (`too_dense`) and `tiles_left_out` (dense neighbours of a block) when set |
| `vet`, `run` | `candidates` (a link survives, not known), `known_only`, `no_survivors` | `region`, `n_links`, `survivors`, `vetted`, `complete`, `links` |
| `fit` | `fitted`, `no_bound_orbit` (`no_orbit` with `--unbound`) | `trk`, `n_obs`, `arc_days`, `rms_arcsec`, `r_au`, `bound`, `short_arc`, `frame`, `center`, `t0_jd_tdb`, `elements_bary`, `elements_helio`, `sample_percentiles`; `backend`, `findorb` when Find_Orb made the fit; `warnings` (`long_arc_internal_fit`) |
| `precover` | `consistent`, `not_consistent`, `no_candidates` | `trk`, `searched_exposures`, `expected_detections`, `tiles`, `tiles_searched`, `n_candidates`, `n_consistent`, `candidates` (first 50), `confirm_rules` |
| `forced` | `consistent`, `not_consistent:<rules>`, `no_accepted_measurements` | `trk`, `ccds`, `measured`, `failed` (CCDs whose calibration query got no answer: re-run), `complete` (no failed CCD), `validation` `{n, rms_arcsec}`, `accepted`, `checks`, `confirm_rules`, `measurements` `[{file, date_obs, filt, snr, validation, accepted, reason}]` |
| `extend` | `consistent`, `not_consistent:<rules>`, `no_new_nights` | `trk`, `arc_days` `[start, end]`, `new_nights`, `n_points`, `checks` (as below, plus `second_pass_ok`, `loo_ok` and `static_tested_nights`: only nights whose static test ran count for `nights_ok`), `iterations` `[{exposures, clones, stack {snr, ctl_max, detected}, new_nights}]`, `frames_measured`, `listed`, `elements_helio` |
| `known-check` | `known:<designation>`, `undecided:<designations>` (a joint fit gave no orbit, or none ran; exit 1), `possible:<designation>` (links, fails the joint rule), `none_found` | `trk`, `catalogue` `[{file, downloaded}]`, `n_orbits`, `screened`, `fits_run`, `fits_converged`, `undecided`, `matches`, `possible`, `get_obs_sent`, `backend`, `pairs` `[{name, desig, src, A, B, C, chiA, sepA_deg, sigA_deg, sepB_deg, pole_deg, their, link, joint, match}]`, `rules` |
| `lov` | `strong` (controls clean), `strong_not_clean`, `hit`, `no_hit`, `no_bound_orbit` | `trk`, `lov` (nodes, s, r, a, q, i ranges), `H`, `stage_a` (exposures, detections, candidates, `seasons`), `n_hits`, `n_strong`, `controls` `{k: {n_hits, n_strong}}`, `clean`, `best` `{hit, strong, new_nights, nights, new_season_nights, rms, elements}`, `loso`, `rules`; with `--verify`: `verify` `{verified, failed, new_season_nights, confirmed, points}` (point `status` `measured`, `off_image` or `failed`: a download or calibration query failed, re-run) |
| `libration` | the most common class: `L4`, `L5`, `escaped`, `other` | `name`, `particles`, `kyr`, `fractions`, `centre_median_deg`, `amp_median_deg`, `nominal`; `backend`, `rebound` with `--backend rebound` |
| `export-ades` | `written`, `no_links_to_export`, `no_measurements_to_export`, `no_points_to_export` | `output`, `observations`, `blocks`, `tracks`, `astcat`, `warnings` `[{code, trk, message, ...}]`, `validation`, `submitted` (always false) |
| `plugins` | `listed` | `api_version`, `groups`, `plugins` |
| any, `--dry-run` | `dry_run` | `fetch` `[{service, what, cached, n, mb}]`, `queries`, `download_mb`, `est_seconds` `[lo, hi]`, `compute`, `would_skip` |

Precovery candidates: `index`, `exposure`, `mjd`, `band`, `mag`, `n` (points incl. companions),
`rms_arcsec`, `bound`, `a_au`, `e`, `i`, `verdict` and `checks`. The confirmation rules, for the new
detections (nights not in the input arc) fitted together with the arc:

| Check | Rule |
|---|---|
| `nights_ok` | `new_nights` >= 2 |
| `rms_ok` | bound orbit with `rms_arcsec` <= 0.12" |
| `mag_ok` | median of (measured - expected magnitude in that band) within 0.5 mag (`dmag`; false if no magnitudes) |
| `known_checked` | always false: the known-object check is separate (`vet --ident` and a wide search on the full arc) |

`verdict` is `consistent` when the three rules pass, else `not_consistent:<failed rules>`
(`nights`, `rms`, `mag`; for `extend` also `second_pass`, `loo`). `consistent` means the data agree with one orbit;
the rate at which a false link reaches it has not been measured, so it is not a confirmation. `forced` applies the same rules to its accepted measurements after a refit.
