# Changelog

## 0.1.3 (2026-12-30)

### Fixed

- `precover` gave an NSC DR2 object to every exposure within 0.003 d (259 s) of its time and stored that exposure's
  mid time. In sequences of short exposures one detection was counted several times, at times wrong by up to 4 minutes.
  Each object now belongs to one exposure (`catalog.row_exposure`) and keeps its own time. `lov.nsc` already took one
  exposure; it now also keeps the mean time of objects measured more than once, and prefers an exposure in a band the
  object has. Precoveries made with earlier versions: compare the times with the NSC object's mjd + exptime / 2.

### Documentation

- README: the numbers of the survey as of 30 December 2026. README and AGENTS.md: how to credit OrbitSift.

orbitsift-native is unchanged (0.1.1).

## 0.1.2 (2026-12-22)

### Fixed

- `--backend findorb` no longer loses short arcs. On arcs of days Find_Orb uses statistical ranging and writes no
  covar.json, and `external.findorb_fit` then returned "no orbit" for a good solution, without a word. It now reads the
  state from elements.txt and takes the linearised covariance of the internal fit at that orbit
  (`findorb.covariance`: "internal", otherwise "findorb"). This also affected `known-check` and `confirm` with Find_Orb.
  On 30 synthetic trans-Neptunian arcs of 4-15 days (10 observations, 0.08" noise) an orbit came back for 1 before and
  for 21 now; on the other 9 Find_Orb itself finds none. Longer arcs are unchanged. If you searched short arcs with
  this backend, run them again.
- When Find_Orb fails it still writes placeholder elements that use no observation. These are recognised and still give
  no orbit.
- `extend.Frame` calibrated every exposure on Gaia G (no colour term) whatever its filter, and the JSON points carried the
  exposure's filter next to that G magnitude: read as g/r/i/z they are off by about -0.8 (g), 0 (r) and +0.5 (i, z), up to
  1.7 in sparse fields. The frame now also has `zp_band` in its own band from the same stars (Gaia DR3 G/BP/RP -> PS1 ->
  DECam colour terms, `images.gaia_band`; `band_of` keeps 'VR' whole), `zp_G` and `band`; `point()` adds `mag_band`
  and `band` (`mag` stays Gaia G for the cross-band checks), and `export-ades` writes extend rows in the exposure's band
  (Gaia G only when the band has no transformation or fewer than 3 coloured stars). Gaia queries of the frame fetch BP and RP.

orbitsift-native is unchanged (0.1.1).

## 0.1.1 (2026-12-11)

Bug fixes, and the track-stack module.

### Fixed

- CFHT MegaCam observations dated 2022-10-04 or later are written with MPC station T14 instead of 568. The MPC rejects
  568 after that date, and one such row made it reject the whole ADES file. Earlier observations keep 568. `export-ades`
  writes one block per station, and the exposure tables and the CADC connector use the same date rule
  (`orbit.cfht_site`); T14 has its own parallax constants from the MPC list. Exposure tables written by 0.1.0 get
  the station from the date when read, so `confirm` no longer writes 568 from them. `ades.lint` reports any 568 row
  on or after 2022-10-04 (`station_retired`), and `confirm` now lints the PSV it writes.
- The static-source veto of `vet` no longer removes slow real objects. A slow TNO's own detections a few nights away
  are separate NSC objects within `static_radius`, and they counted as a static source (this vetoed 2016 QV89 and
  2015 FG345 in a survey). A match now counts only if its epochs may lie more than `static_min_dt` days from the
  detection, |mean MJD - t| + span / 2 > `static_min_dt` (new `[vet]` setting, default 10). Stars and galaxies seen
  over months or years are still vetoed. The cost in purity, measured on the real NSC DR2 objects of the benchmark
  cell 018-08: of the 16,022 single-night detections there, 581 were flagged before and 509 are now (80 flags lost,
  none gained; the lost ones are mostly single-night objects at the same place 1-10 days away, which may be a static
  source or the mover itself). At the link level, 9,963 of 10,000 synthetic 4-night links made of flagged
  detections are still vetoed (before: all). A static source seen only within 10 days of the detections (one
  observing run) is no longer counted.
- `orbit.kepler` gives correct positions for hyperbolic orbits at long time steps. From a small starting distance
  and |dt| of hundreds of days, the first guess was far off and the solver stopped with positions up to 1e44 AU
  (0.5% of random cases starting at perihelion with e 1.01-5, q 0.5-50 AU, |dt| <= 2000 d). Unbound states now start from the
  hyperbolic Kepler equation; 3000 random cases agree with a REBOUND integration within 1.2e-11 AU. This affects
  `fit --unbound`, `sample(..., bound=False)` and anything else that propagates unbound states. Bound orbits give
  the same bits as before. The Rust kernel (orbitsift-native 0.1.1) has the same fix. An installed orbitsift-native
  older than 0.1.1 is no longer used (a warning, then numpy): rebuild it with `pip install ./native` after upgrading.
- The `trackstack` functions raise an ImportError that names the missing kernel when orbitsift-native is not
  installed, instead of an AttributeError, and say how to build it.

### Added

- `orbitsift.trackstack`: joint track-stack in orbit space for pixel precovery of a one-opposition object. Given per-CCD
  matched-filter maps (Z, expected S/N s) with their WCS and the cloud's positions at every exposure, it computes
  T = sum(s Z) / sqrt(sum s^2) for every orbit, the best T per orbit family for the data and for any number of nulls
  (A: one random 30-180" move per exposure, B: one per season), injections and leave-one-season-out. Sampling and the
  search over orbits and nulls run in new Rust kernels (`stack_sample`, `stack_scan`); the results are bit-identical
  to the numpy/scipy code they replace (T of every orbit, 2,040 nulls, 2,100 injections and LOSO on a 353,953-orbit,
  28-CCD real case), 28x faster per null on 8 threads (17 ms against 480 ms). `radec_corrected`: two-body positions
  plus an N-body correction measured on a few reference states (867 instead of 102,017 N-body states, max 5e-7"
  from the full N-body grid). `night_lookup` and `nms`: propagation (RK4), tangent-plane projection and lookup on
  night shift-and-stack tiles with velocity classes, and the greedy distinct-peak selection of a hierarchical orbit
  search, same results as the numpy search they replace. Test: `tests/test_trackstack.py`. It needs orbitsift-native
  0.1.1, built from source (`pip install ./native`); there is no numpy fallback. A Z or s map with NaN is refused
  (it made every orbit crossing it invalid); `inject` wraps RA at 0/360; `night_lookup` reads a max-pooled map at
  the floor pixel and no longer takes unused pool statistics, and checks that `cls` is (n_cls, 2).

### Known limits

- orbitsift-native is not on PyPI: `pip install "orbitsift[native]"` does not resolve, and `trackstack` needs the
  kernels built from a clone or the sdist (`pip install ./native`). The `native wheels` workflow builds wheels on
  tags as artifacts only, and no CI job runs the tests with the kernels.
- Testing from the sdist: tests that read `benchmarks/fixtures/qx441_arc.json` fail, because the sdist leaves out
  `benchmarks/fixtures`.

## 0.1.0 (2026-12-01)

First public release. The entries below list the changes made after the first version (at the end of this
section), all part of 0.1.0.

### Added

- Unbound orbits: `orbit.fit(..., bound=False)` and `orbit.sample(..., bound=False)`, `orbitsift fit --unbound` (parabolic
  and hyperbolic orbits: radial velocities up to 2 sqrt(GM/r) on the grid, no bound filter on nodes, the polished fit or the
  samples), and `fit --r-min` (the grid's smallest distance, down to ~1 AU; distances the reference line of sight cannot
  reach are skipped). Defaults unchanged: the benchmark outputs are identical to `benchmarks/golden`, with and without
  the compiled kernels. Tests: a hyperbolic orbit (e ~ 2 at 4 AU, 40 days) and a parabolic one at 25 AU over two seasons
  are found again (rms 0.03", e within 0.001), where the bound fit has rms 7-47" or none. Still bound only, documented in
  docs/method.md: the linkers, `vet`'s Kepler test, `lov` and the multi-year growth kernel. Grid nodes whose
  propagation overflows (unbound grids at small r) are skipped instead of stopping the fit.
- `blindcheck` (`orbitsift.blind`): a blind search for moving sources on registered FITS frames (one or more fields;
  shift-and-stack of difference frames, linking of single-frame detections, a straight-line fit to every
  static-looking source), injected movers through the whole chain for the completeness, a table of tracks; the notes
  are written with their sha256 before a prediction is read, and `--compare EPHEM --notes NOTES` refuses notes changed
  after sealing and gives measured-minus-predicted offsets.
- The first official plugin, `plugins/satellites` (`orbitsift-satellites`): `satfit` fits an object bound to Jupiter,
  Saturn, Uranus or Neptune (Sun + planetary barycentres from DE440s, REBOUND IAS15, a distance / radial-velocity grid
  of bound states, seasons added one at a time; planetocentric elements, binding over the arc, ephemeris with
  1-sigma); `satmoons` lists the known moons near the rows (JPL Horizons, times and sites only).
- `orbitsift_satellites.ephemeris` takes one MPC site per time as well as a single site: the clones are propagated
  once for all the times instead of once per site (a site given as a string works as before): 8-9x faster on 20 times
  from 10 sites. Not bit-identical to one call per site (IAS15 stops at other times): positions and sigmas agree within
  5e-6" there, within 1e-5" in the test (two sites, four times).
- `extract.background_map`, the background and noise maps of `extract.detect` on their own.

### Changed

- `fit --backend auto`, the new default: an arc of `[orbit] findorb_min_seasons` seasons or more (default 2; a new season
  after a gap > 120 days) is fitted by Find_Orb (orbit, covariance, linear samples) when `fo` is installed; without it the
  internal fit is made and the result carries the warning `long_arc_internal_fit` (stderr and `warnings`). Shorter arcs
  are fitted as before (the internal fit, same call: library and golden outputs unchanged). Reason: on the 11 whole-arc fits of docs/VALIDATION.md section 7, Find_Orb's 99.7% intervals hold JPL's
  a, e, i in 100% of cases (68%: 82%), the internal fit's in 82% (68%: 64%). Other commands keep their
  own `--backend` (internal by default). Tests: a stubbed Find_Orb gets the 2-year arc of 2005 TN53; without Find_Orb it
  gets the warning and one season does not; with `findorb_min_seasons = 4` the 3-season arc stays internal.
- NSC DR2 rows carry their own MPC station (`catalog.sites`, `catalog.with_sites`): a single-night row inside a Mosaic3
  exposure in time and on the sky is 695 (Mayall), inside a 90Prime one V00 (Bok), otherwise W84, from the 71,164
  Mosaic3 / 90Prime exposures of `nsc_dr2.exposure` shipped in `data/nsc_dr2_k4m_ksb.csv.gz` (no query). `link`,
  `link --blocks` and `link --near` use them, `link.to_plane` takes one code per row, links carry `sites` and `vet`
  fits with them. Before, Kitt Peak rows were linked and fitted as DECam rows: north of Dec +30 a third or more of the
  rows, ~0.2" of parallax at 40 AU (2014 YX49: rms 0.127" -> 0.055"). Dense mode is unchanged (DECam rows only).
  `benchmarks/validate.py` now does the same (its `run_tile` linked every row as W84); docs/VALIDATION.md regenerated:
  recall unchanged (15/18 linked, 9/18 after the vetoes), the same known objects; rotated controls 2759 -> 2760 links,
  10 -> 12 survivors (0.25 -> 0.30 per deg², none with >= 5 nights; threshold 0.5), the change all on tile 353-01
  (6 -> 8 four-night survivors in its three controls). `benchmarks/run.py` still links every row as W84 (golden unchanged).
- docs/method.md: a link's distance is only the start of `vet`'s fit (r and radial velocity are refitted freely), with
  a test (`test_link_distance_refit_free`: a distance 20% off passes the Kepler test at 0.06", the node held at it misses
  by 42"). native/README.md: on Linux x86-64 the compiled kernels give fitted states within ~1e-8 relative of numpy's
  (3.2e-8 measured by the survey, same links and rows); bit-identical on macOS arm64 as before.
- `known-check` (and `confirm`'s identity step), after the survey's repair of 23 Nov 2026: a second screen B2
  (`known.screen_rows`) places every catalogue orbit at our own row dates (15 nearest multi-opposition orbits within
  0.5 deg, 15 nearest one-opposition orbits within 15 deg, 15 one-opposition orbits closest to our pole), joined with
  the screen at their dates; a third match rule, robust (every one of our rows kept and < 1.5", >= 95 % of theirs
  < 1.5", >= 80 % of all and of their rows kept); a joint fit that gives no orbit, or a check that ran no joint fit,
  is `undecided:<designations>` with exit 1, never `none_found`; the result counts pairs screened, fits run and fits
  converged.
- `itf`: a tracklet whose joint fit with the arc fails is listed in `unconverged` and the verdict is
  `undecided:unconverged` when nothing else fits; before, it was dropped as if it did not fit. `fits` counts the joint
  fits run.
- `net`: a truncated answer (fewer bytes than announced) or a reset connection halves the host's concurrent requests,
  as a 429, 5xx or timeout does (the survey found an archive cutting transfers under load, 23 Nov 2026).

- Licence changed from MIT to BSD 3-Clause (the licence of Astropy, numpy and scipy). `CITATION.cff` added.
- README: results section and citation brought up to date with the survey paper (arXiv:2611.14330).
- `CITATION.cff`: the Zenodo DOI of the release (10.5281/zenodo.24568670, reserved; it resolves once the release is
  published).

### Fixed

- `tests/test_photutils.py`: the synthetic-CCD comparison reached Pan-STARRS at MAST (the PS1 colour offset that
  `images.measure` added later) and failed offline when photutils is installed; the offset is stubbed there, as it is
  not part of the comparison. CI installs only `[test]`, so it skipped these tests and did not see it.

### Added

- `export-ades` reads `extend` outputs: the new points (not the starting arc), skipping those whose second forced pass
  or leave-one-night-out failed and instruments with no MPC station; one block per instrument with its station
  (`ades.ARCHIVAL`: DECam W84, MegaCam 568, HSC/Suprime-Cam T09, OmegaCAM 309, GPC1 F51, ...) and aperture,
  mid-exposure times, astCat Gaia3, band G; warnings for untested static checks and a verdict other than `consistent`.
  Before, an extension never produced an ADES file ("not a vet or forced output file").
- Rubin Observatory input, first part (docs/RUBIN.md: the plan for alerts, Science Platform tables, Butler images and
  scaling, with sources). `orbitsift rubin` and `orbitsift.rubin`: the public alerts of a tile from the Fink broker
  (tile-centred requests through `net.fetch`, on the strict-mode allowlist) as the standard single-night rows and an
  exposure table rebuilt from the detections, one row per (visit, detector); the same from saved Rubin Science Platform
  tables (`--adql` writes the queries, `--diasource` / `--detectors` read the answers: checked against the published
  DP1 and DP2 schemas, not tested on real RSP data). `link --rows PATH [--exposures FILE]` links a local table of
  standard rows (dense mode: rows matched to their exposure by name, footprint radius from the table); `export-ades`
  writes the rows of such links without any query. Site X05 is built in. Worked example on public alerts: the tile's
  only link is 2025 MQ350 (4 single detections, 26 Jun - 14 Jul 2026), named by `known-check` (joint fit 31/31 rows,
  0.19"). `benchmarks/rubin_scaling.py`: linker cost against detection density on a synthetic Rubin-like tile.
- `orbitsift survey-sim` and `orbitsift.survey`: the OrbitSift Archival Survey Simulator, the survey's selection function as a
  forward model (positions at every archival exposure, chip geometry, the calibrated two-level detection model, each pipeline's
  frozen rule per unit, measured link probabilities), reading a data directory of public exposure metadata and models
  (docs/guide-simulator.md).
- `orbitsift confirm` and `orbitsift.confirm`: an independent image test of a candidate (guide-confirm.md). Orbit and
  400 clones from the rows alone; the exposures that hold it decided from local exposure tables (`orbitsift.expindex`:
  one format for DECam, CFHT MegaCam and Subaru HSC, readers for the survey's five table formats, chip footprints,
  header mid-exposure times); forced photometry and a stack on the unused exposures with 8 local and 24 null tracks
  and 4 shifted twins; the rows checked on their own images with a static check on other epochs; joint fit,
  leave-one-opposition-out, the known-object check; tiers `full_bar`, `stack_confirmed`, `probable`, `not_confirmed`,
  `not_testable`. Frozen thresholds in `presets/confirm_v2.json` (`confirm_v1` without the three per-row tests: profile against the CCD's stars, same-night motion, brightness); the report prints the control and known-object rates.
  Strict outbound mode for the whole run: only exposure and file ids are sent, a contact is required. Reproduces the
  survey's hand runs (a replay script kept with the survey's private files): the round-2 verdicts of 381 ids, the rule design halves and the
  round-1 table identical; the CFHT detections of the other-archive test to the hand values.
- `orbitsift exposures status|build`: the local exposure tables of `confirm`.
- `images.retrieve`: an optional persistent CCD cache (`ORBITSIFT_CCDCACHE`, `[confirm] ccd_cache`) in the survey's
  format `<md5>_<hdu+1>.fits`; a hit sends nothing.
- CADC by id (`exp["by_id"]`): MegaCam headers and whole CCD extensions by file name, cut here; only a CCD that holds a
  position is fetched. Strict allowlist pattern for the whole-extension request.
- `net`: every HTTP 429, 5xx or timeout from a host halves its concurrent requests for the rest of the process
  (`net.EVENTS`); per-host request counts (`net.COUNTS`).
- `external.findorb_fit`: `seed` (Find_Orb's start from an earlier fit) and `ORBITSIFT_FINDORB_ENV` (a settings file, fo -D).
- Built-in site T09 (Subaru Telescope).

- Identifier-only NOIRLab image path (`noirlab.by_name`, `files_by_name`) for `extend --exposures T` and `unused`: the
  exposure's instcal files are found by its name, its HDU headers by md5, and the CCD holding the positions is chosen
  locally from the header WCS; no position search is sent (strict-mode allowlist holds). A 2013-14 NSC name that is not an
  archive name (old Community Pipeline `tu...`, or a c4d name the archive lacks) falls back to the archive names of its
  start hour, keeping the file whose start is within 3 s. `unused` now admits the `tu` exposures. Same as the survey's
  exposure-ID guard: on (2015 DW249), NSC exposure tu2199234 is found as c4d_140301_030651 (HDU index 27) and measured at
  S/N 12.906, the guard's value to 4e-8, position within 1e-9", controls 2/24 in both (with the pre-fix background map;
  12.906 again with the fixed one).
- `orbitsift seeds` and `orbitsift.multiyear`: the seed stage of the survey's multi-year (DES-style) linker on NSC DR2:
  the tile loader (exposure of each row, magnitude error, cuts), row keys that stay unique across tile files (F2), exposure
  cap and clump mask, 2-degree boxes on a lattice, DES-style windows, and the growth catalogue. On the public 49-tile
  fixture the 64 seed tables are the survey's own: same rows in the same order, gamma to 1e-10.
- `link.to_plane` (and so `dense.prep`) takes an observer function as `site`; `multiyear.ctio` is the survey's.
- `orbitsift grow` and `orbitsift.growth`: the growth stage of the multi-year linker (the survey's `grow`, now
  `native/src/grow.rs`, portable libm: the same bits on every machine, not the frozen run's last digits), the frozen
  rule `--preset a2` (`presets/a2.json`, sha256-checked), shift controls (`seeds --control shiftN`, `grow --control
  shiftN`) and `validate.py --multiyear` (recall, controls and identity on the public fixture). On the fixture its
  candidates are those of the survey's own growth code to the last bit; the controls give 0 / 0 / 0.

- `orbitsift recover` and `orbitsift.recover`: seeded recovery of a known object with a short or old arc (the survey's
  'lostrec'): its published astrometry is the seed of the growth stage, searched along the corridor over every year of
  the catalogue, with the frozen rule (`presets/lostrec.json`: n >= 4 catalogue nights, dchi <= 3, P* <= 0.05; shift
  controls). The survey's self-check and the worked case 2016 SS57 give the survey code's sets to the last bit.
- `examples/tiles_queue.py` is now a single-machine runner: a done-list (kill and relaunch at any time), a STOP file, a
  STATUS file (done / total, rate, ETA, errors, disk free), a disk-space and a failures-in-a-row stop. For a fleet,
  the SQLite queue of `orbitsift.workflow` (docs/workflow.md) replaces its old enqueue / work example.
- docs/guide-machines.md: running a large search on a few ordinary computers (how the survey did it).

### Changed

- CFHT MegaCam mid-exposure times come from the shutter keywords (`SHUTOPEN`/`SHUTCLOS`); `MJD-OBS + EXPTIME / 2` only
  without them. `MJD-OBS` is the start of the observation: `extend`'s CFHT rows move by about 2.2-2.7 s.
- Subaru rows (`smoka`) carry station T09 instead of 568.
- `link --mode dense`: the compiled core (`native/src/dense.rs`) is the survey's faster seed core: the same links in the
  same order, 4.3x less CPU on the survey's crowded d25 tiles. The old core sorted its whole link list after every
  anchor once it held 200,000 links; the list is now de-duplicated when it has grown by a quarter.
- Privacy of undesignated targets (`ORBITSIFT_OUTBOUND`, default `field`): no request names a position finer than the
  1 deg tile cell. Gaia/Legacy Survey stars, the SIA CCD search, the static-source test of `vet` and the known-object
  lookups go per tile cell and are cut locally; the PS1 zero point of `images` is asked at the CCD centre; the noirlab
  CCD fallback search is a box around the cell. SSOIS (orbital elements), sb_ident/SkyBoT (tile + epoch) and CADC/PS1
  cutouts (a box around the target) run only with the run's flag (`--allow-ssois`, `--ident` / the `identify` command,
  `--allow-cutouts`; `ORBITSIFT_ALLOW=ssois,ident,cutouts`), else `OutboundBlocked`. `extend --exposures` selects
  exposures from local tables instead of SSOIS. `ORBITSIFT_OUTBOUND=exact` restores the old requests (designated
  objects only).
- Every request goes to `<cache>/requests.log` (`[net] log`); `[net] strict` sends only requests on an allowlist; the
  User-Agent carries a contact (`[net] contact`, `ORBITSIFT_CONTACT`, `~/.orbitsift_contact`; one warning if none).
- `precover`: the exposure query is the track box rounded out to whole degrees (it named the padded track's edges to
  1e-3 deg). The search does not change (`precovery_search` golden identical: the extra exposures lie more than 2 deg
  from the track); the exposure list grows (2014 QX441: 3,208 -> 3,630; 2011 MV11: 2,206 -> 2,297), so the
  `predict_cloud` golden is regenerated, and the precovery fixtures hold the rounded boxes.
- `export-ades` of links asks Data Lab for the links' NSC object ids only with `--allow-ids` (MCP: `allow_ids`); the ids
  name the target's detections. A request refused by a run flag is now bad input (exit 2), not an internal error.
- `seeds` and `grow` send nothing (a test blocks every socket); the per-command table of what leaves the machine is in
  docs/config.md.
- The `archive_targets` golden is regenerated: since the field-level change the fake archive is asked at tile centres,
  so it answers different rows (1 target -> 2; 1.0 s instead of 2.3 s).
- The extend bundle is re-recorded (18 Nov 2026) after the background-map fix, and `validate.py --extend` passes
  `allow_ssois` / `allow_cutouts` itself (designated object) and also keeps the NOIRLab HDU searches (`archive/`) and the
  header-fallback searches (now cached, `extend/noirlab/find/`), without which the offline replay asked the network.
  **Extend benchmark changes:** 7 -> 6 new nights, 0 -> 0 false, arc 1217 -> 775 d, |Δa|/a 5.2e-5 -> 5.2e-5, rms
  0.046" -> 0.046". Iterations 1 and 2 again accept 2 + 3 points; iteration 3 stacks 2 exposures instead of 3 and
  accepts 1 point instead of 2 (the 2019 night is lost; whether from the fix or from the archives' answers since the
  31 Oct recording is not separated). Leave one night out: 5 of 6 pass, 1 masked (was 6 of 7). The multi-year fixture is its own bundle
  (`fixtures_bundle.py pack-multiyear`; unpacked into `benchmarks/fixtures/multiyear`, where the tests find it).

- The verdict `confirmed` of `precover`, `forced` and `extend` is now `consistent` (`not_consistent:<rules>`,
  `n_consistent`): no false-confirmation rate has been measured for it. `extend` runs leave-one-night-out by default
  (`--no-loo` skips it) and a failed night gives `not_consistent:loo`; a new night whose static test could not run (no
  frame of another night at that position, `static: untested`) does not count towards the two required; without
  magnitudes `mag_ok` is false.

- The large benchmark fixtures (52 MB: NSC DR2 validation and precovery tiles, extend cutouts) left the repository for a
  bundle (`benchmarks/fixtures_bundle.py pack|unpack|status`; on Zenodo with the release, rebuildable from public
  services with `validate.py --refresh` and `--extend`). The tree keeps the quickstart tile and the small truth files (2 MB in all);
  tests that need the bundle are skipped without it, `run.py` and `validate.py` stop with a message.

- `extend --archives` defaults to every connector (`archives.NAMES`: cadc, noirlab, eso, ps1, sdss, smoka, ing, listing).
- Docs: guides for one tile end to end, extending a short arc, vetting and controls, a single-epoch catalogue from
  images, and several machines (`docs/guide-*.md`, outputs from real runs); README sections on what OrbitSift needs
  and on certificate errors; AGENTS.md runtimes, data locations and the new commands; `examples/tiles_queue.py`.

- `vet`: the cosmic-ray veto is calibrated on known TNOs. The FWHM-ratio threshold depends on the depth margin
  (0.468 below 0 mag, 0.651 for 0-0.5, 0.8 above) and cr detections are dropped only when a link has at least 2
  (`cr_min_flagged`). Offline validation: recall after vetoes 8/18 -> 9/18, rotated-control survivors 0.20 -> 0.25
  per deg², none with 5 nights.

### Fixed

- `extend`: `point()` now passes its magnitude to the LS DR10 mask, so a Legacy Survey source masks a point only if it
  could hold the measured flux (brighter than mag + 1), as the 10 Nov change intended; before, every source within its
  mask radius vetoed the point. The extend bundle is re-recorded (18 Nov 2026, 04:06, 2015 BH518 only).
  **Extend benchmark changes:** 6 -> 10 new nights, 0 -> 0 false, arc 775 -> 1067 d, |Δa|/a 5.2e-5 -> 6.1e-5, rms
  0.046" -> 0.087" (largest offset from JPL 0.20" -> 0.33"). 2016-05-14 (iteration 2) and 2015-03-10 (iteration 3) are no
  longer masked; 2015-03-28/29 are reached in iteration 3. The 2019 night is still not reached (iteration cap 3, exposure
  cap 8). Leave one night out: 7 of 10 pass, 3 masked (was 5 of 6, 1 masked).

- `extend`: a control track above the best clone no longer lets the stack say "detected". The rule was
  max(95th percentile, 1.5 x 90th percentile) of the 96 control maxima only; on the 18 Nov 2026 bundle (2015 BH518,
  iteration 2) one control reached S/N 16.6 against the best clone's 15.6 and the stack still passed. Now the best clone
  must also beat every counted control; a control at or above it is first measured like a point (PSF fit at its
  strongest exposure: LS DR10 mask, point-like shape, forced flux on other nights) and dropped, with the reason in the
  log and in `stack.excluded`, if it fails. That control was an extended source (width 2.7 x PSF, 18 sigma on one
  z exposure, no LS DR10 or Gaia source within 9"); it is dropped and the benchmark is unchanged (6 nights, 0 false).
- Background maps sat off the image (survey audit, 15 Nov 2026). `extract` and `extend` expanded their mesh medians
  with `scipy.ndimage.zoom`, which puts the first block on pixel 0 and the last block on the last pixel instead of on
  the block centres, and `extract` skipped the partial last block row and column: on a 4094 x 2046 DECam CCD the
  `extract` background and noise maps read the sky from up to 189 px away (46 px for the 32-px map of `extend`),
  leaving bright-star halos unsubtracted beside an over-subtracted patch. Both now interpolate between the true block
  centres (`extract.mesh_up`; `extract` samples the partial blocks too) and the output of `extract` is identical to
  the survey's corrected extractor. **Catalogue output changes.** On a two-CCD DECam g exposure (c4d_180908_050826,
  S29 + S30): 1,926 -> 1,905 rows (85 lost, 64 gained, matched within 1 px); matched rows move by median 0.0008 px,
  95th percentile 0.007 px (0.002"), |Δmag| median 0.009, 95th percentile 0.064 (0.0016 / 0.013 at S/N > 20). The
  survey measured -7% detections on 28 real CCDs, the lost ones mostly spurious peaks near bright stars and along the
  high-x/high-y edges, with injected-star recovery unchanged (1,951 vs 1,947 of 3,150). In `extend` the background
  changes by median 0.014 sigma (95th percentile up to 0.30 sigma) on the 25 validation cutouts. `benchmarks/golden`
  is unchanged: its catalogue cases read NSC DR2, not `extract`. The extend bundle must be re-recorded
  (`validate.py --extend`, network): its SSOIS answers are keyed on clone elements to 7 decimals, and the first two
  points `extend` accepts now move by 0.0001", enough to ask SSOIS a query the bundle does not hold.
- Image chain (found in the survey on 15 Nov 2026, where it recorded real objects as unmeasurable): the CCD list of a
  DECam exposure (`archives.noirlab.ccds`) was cached under the exposure only, so the first object measured on an
  exposure fixed the CCDs of every later one (an empty answer hid the next object's CCD, a cloud reaching a second CCD
  got only the first, header-found lists were reused anywhere). Lists are now cached per exposure and position set,
  empty lists are not cached, and every position set has its own cut folder (old per-exposure lists and cuts in the
  cache are no longer read, except by `validate.py` replaying an extend bundle recorded that way: `noirlab.LEGACY`).
  Regression tests fail on the old code.
- Gaia DR3 for the calibration of `forced` comes from Data Lab (cached boxes of a fixed 0.1-deg grid) when the ESA
  archive does not answer or answers with an error page; `gaia_prefetch` is best effort. In `forced` a CCD whose
  calibration query still failed is `failed: network`, counted in `failed`, and `complete` is false (it was listed with
  the CCDs that cannot be measured).

- Links across RA 0/360 were dropped by every tile (their mean RA came out near 180) and vetted in the wrong place.
- A truncated HTTP answer was accepted and cached for good; it is now retried and then an error. Cache files are
  written atomically, and Gaia, CCD and MPC site answers are checked before caching.
- A tile too dense to link was written as `no_links`; it is now `not_searched` (`tiles_left_out` for a block).
- Far- and near-mode vetoes were reported as `unchecked:static_query_failed`.
- NSC objects measured more than once got no half-exposure time correction.
- `itf` loaded its cache with pickle; ADES header fields could carry line breaks; MCP argument values could become
  CLI options.
- The offline tests needed the MPC site list; they now run with no network (tests/conftest.py) and in CI.
- Network calls could hang for hours on a service that answers 5xx or sends bytes slowly: the socket timeout was
  per read and the retries had no overall limit. `net.fetch` now enforces a wall-clock limit per attempt
  (`[net] timeout_s`, 600 s) and per request (`deadline_s`, 1800 s, retries included), then raises `ServiceError`
  naming the host, attempts, time and last error (exit 3).

- `dynamics.planets` takes the Sun and giant planets from JPL DE440s (via jplephem, downloaded once into
  the astropy cache) instead of astropy's offline 'builtin' ephemeris, whose velocities are off by
  0.1-0.4%: enough to shift Neptune's osculating a by up to 0.03 AU and change Trojan libration
  amplitudes by up to a factor of two. Libration centres and amplitudes from earlier versions are superseded.
  New dependency: jplephem.

### Added

- `link --mode dense` (`orbitsift.dense`): the anchor linker of the survey's NSC DR2 production, 25-80 AU on one tile.
  Before any pairing each row gets its DECam exposure, exposures with > 100,000 rows are dropped and the clump mask
  drops over-dense cells of an exposure (30" then 120"); links grow only from rows confirmed on their night or that no
  other exposure covered, with per-row sigma, and carry evidence counters (`tn`, `found`/`expn`, `intra_n`/`intra_c`,
  `vet_ok`). Survey pilot (20 DECam tiles): the mask kept known recall at 33/38 and cut control links from 167,064 to
  12,032 for 1-2% of the exposure area; core time 2.6x lower. On the 13 validation tiles: 9 of 15 known objects with 10
  links and no control link in 0.25 s, against 12 of 15 with 914 links (1,754 in controls) in 70 s for the default
  linker (dense links stay in one season). A tile with > 1,000,000 rows after the reductions is `not_searched`. The
  compiled core (`orbitsift-native` `dense_link`, `native/src/dense.rs`) is the survey's `dlcore`; the Python fallback is
  the same algorithm; both give the survey binary's links bit for bit on the test tile (`tests/fixtures/dense`).
  `catalog.detections` also returns `ndet`, `fwhm`, `flags`, `bmag`.
- `extract --mask-dq7` (`extract(..., keep_dq7=False)`): masking DQ code 7 is now an explicit option; the default keeps
  it, as before, because it sits on movers in repeat sequences (survey, 2020-2026: 0 of 407 known-mover detections
  flagged at 0-3 same-night same-band repeats, 132 of 183 at 10 or more). The summary says which (`dq7_kept`).

- `lov`: the archive search along the line of variations of a short arc (`orbitsift.lov`, [guide](docs/guide-lov.md)).
  Stage A takes every catalogue detection within the LOV's width at its epoch and the magnitude window (one vectorised
  pass over all detections, the exact projection per exposure only where needed); stage B refits and grows groups.
  Pre-registered hit rule and the strong tier, four controls rotated by +-3 and +-6 deg about the ecliptic pole,
  leave-one-season-out with seasons split at gaps > 120 days (`lov.seasons`), and the image check of a hit
  (`lov.verify`: leave-one-out prediction, PSF fit and 24 control apertures, `extend.Frame`/`extend.point`).
  Detections come through a small source interface (`source(box, mjd0, mjd1)` -> arrays mjd, ra, dec, sig, mag, band,
  exposure); `lov.nsc` is the built-in NSC DR2 source. Loaded tiles are cached per source, so two catalogues on the
  same tile grid never share a tile (regression test). 4.9 s for the real arc and 4 controls on the 72,000-row test
  catalogue; stage A 0.23 s on 369,000 detections.
- `known-check`: the known-object check at the designated objects' own observed dates (`known.check`, [guide](docs/guide-known-check.md)):
  our orbit and clones against every MPC orbit of Distant.txt (`--mpcorb`: MPCORB objects with a > 5.5 AU) at their
  first/middle/last arc dates, a local two-body linkage, then their published rows (MPC get-obs, by designation only)
  in a joint fit (internal, or `--backend findorb`). Finds one-opposition objects that a cone at our epochs misses
  (test: 2018 GT15, 16-34' from our rows by its own MPC orbit). Nothing about the object is sent; screening the 9,371
  Distant.txt orbits takes 0.1 s. `net.fetch` takes `method` (get-obs wants a GET with a JSON body).
- `lov --verify`: the image check of the best hit from the command line (its DECam CCDs through `archives.noirlab`).
  In `lov.verify` a failed download or calibration query is a `failed` point with its error, never `off_image`; an
  output with failed points is not final (a re-run measures them again).
- MCP tools `known_check` and `lov_search`.

- `forced`: field-star calibration against Pan-STARRS1 DR2 (`images.ps1_offset`, legacypipe colour terms): every
  measurement gains `mag_ps1` and `ps1` (n, offset, MAD) where PS1 covers the field, for colours on one scale.

- `forced` tests the link itself: if two or more input detections measured on their own images (S/N >= 4, within 1")
  are not point sources, the verdict is `rejected:link_not_point_like` (`cli.link_point_sources`). The forced benchmark's
  4 known TNOs all pass (0 non-point detections).

- `link --mode multiyear`: 80-3000 AU in three distance passes with seed windows of 120, 250 and 600 days, extended over
  every year (the survey's multi-year linker). Synthetic test: 3 of 3 movers at 160-290 AU on six nights over 600 days
  linked on all nights; the far preset links none of them.

- `orbitsift itf` (`orbitsift.itf`): the MPC Isolated Tracklet File as one more archive (a file the user downloads):
  tracklets inside the orbit-clone cloud that move like the nearest clone and fit jointly with the arc, with shifted-ITF
  controls. Synthetic test: a tracklet made from the orbit of 2014 QX441 is found, a decoy is not, controls find nothing.

- `orbitsift unused` (`orbitsift.unused`): the unused-exposure test of the survey, fixed-centroid forced S/N on NSC-era
  DECam exposures that no input position comes from, against 32 control tracks; rules as fixed on 30 designated TNOs
  (pass: N >= 3, f_det >= 0.5, stack S/N >= 5). Offline tests only (rules and eligibility); not yet run against
  the live archive.

- `orbitsift identify` (`known.screen`, `known.forward`, `known.sbdb_outer`): every SBDB TNO and Centaur (9424 on 10 Nov
  2026, one-opposition orbits included) placed by its own elements at its own epoch and compared with the nominal orbit
  and clones; and a forward check to a recent date with sb_ident's second pass. From 2014 QX441's 12-day arc both
  name it first (0.25 deg inside a 2.6 deg cloud; 380" from the 2025 prediction).

- `orbitsift extract` (`orbitsift.extract`): single-epoch source catalogue of a DECam Community Pipeline exposure, for
  data the NSC DR2 does not cover; DQ code 7 (transients, i.e. movers) is tagged, not masked. On two CCDs of a public
  2018 exposure it gives the same 1926 rows, bit for bit, as the survey's extractor.

- `known.identify(..., two_pass=True)`: JPL sb_ident's second pass (numerical integration of every object beyond 5.5 AU),
  used by `vet --ident` (`vet.ident_two_pass`, default true). 2014 QX441 comes out 0.08" from its NSC DR2 detection.

- More archives for `extend`: SDSS frames (`sdss`), Subaru HSC through SMOKA (`smoka`: raw frames reduced here, overscan,
  bias, flat and a Gaia DR3 TAN-SIP solution per CCD; requests are written as mail bodies for the user to send, no
  password is ever handled), the ING archive (`ing`), and raw frames of older imagers (ESO VIMOS, WFI, EMMI; NOIRLab
  Mosaic-1.1, Mosaic-2, 90Prime) with their calibration. The Gaia tie of a cutout retries few-star fields with a coarser
  offset search; frames that calibrated before are unchanged (2015 BH518 benchmark: the same 7 points). SSOIS clones it
  cannot propagate are skipped (an outage of all clones still raises).

- `orbitsift classify` (`external.rebound_classes_run`, `dynamics.classify`; MCP tool `dynamical_class`): dynamical
  class from a 10-Myr REBOUND MERCURIUS run of the nominal orbit and covariance clones, with the Gladman/OSSOS rules and
  the DES variant. The integration is bit-identical to the survey's script on the same input; Pluto (system
  barycentre) comes out 3:2 resonant in 11 of 11 orbits under both rule sets.

- `extend --loo` (`extend.leave_one_out`): every new night re-measured at an orbit fitted without it (stacked flux at
  the blind prediction against the 96 controls; masked positions reported as undecided). 2015 BH518 benchmark: 6 of
  7 new nights pass, 1 is masked; blind predictions within 0.016-0.11" of the accepted points.

- `link --mode mid|far` presets (15-30 AU with seeds within 20 days; 80-1500 AU within 120 days, and `vet` keeps only
  links of >= 5 nights with a bound fit within 0.3"). 6 of 6 synthetic movers at 80-1500 AU are linked on all nights.

- Near mode: `link --near` / `run --near` (8-35 AU, any direction of motion) and the matching `vet` rules
  (`vet.near_rules`, `orbit.free_fit`, `catalog.detections(veto="lsnd")`); `link.link` gains `vfac`, `curvature`,
  `amask`, `ext_days` (defaults unchanged). The linker gives the same links as the survey's near linker on synthetic
  fields; 8 of 8 synthetic movers at 8-35 AU in random directions are linked on all their nights.

- Cross-tile linking: `link --blocks 3` / `run --blocks 3` links the merged single-night objects of the 3x3 tiles
  around `--tile` and keeps the links centred in it (`tiles.block`, `catalog.block_orphans`); `vet` reads the same
  rows. 2015 VU207 (L4 Neptune Trojan): 7 nights in its tile, 9 with the block, all within 0.11" of JPL.

- Point-source window by S/N (`images.SHAPE_WINDOWS`, `images.point_like`), used by `forced` and `extend`:
  PSF-width ratio 0.5-1.6 at S/N 4-6 and 0.7-1.5 above (was 0.6-1.6 everywhere), calibrated on 115 detections of
  real objects. The forced benchmark keeps the same 12 of 14 measurements; extend keeps the same 7 points.

- `orbit.sample(..., method="both")` and `extend --cloud both`: clones from the union of the ranging grid and the
  fit covariance. From the 27-day arc of 2015 BH518 the ranging cloud alone misses its 2019 positions by 13";
  the union holds a clone within 0.6" of all 10 checked positions of 2015-2019 (20,000 clones). Default unchanged.

- `extend`: 96 control tracks (60-180") instead of 32, and the best clone must exceed max(95th percentile, 1.5 x
  90th percentile) of their maxima instead of all of them, so a control on a star no longer vetoes the object
  (the rule of the survey's confirmation chain). The offline 2015 BH518 benchmark keeps the same 7 points.

- `orbitsift extend`: grows a short arc with images from several archives. Orbit clones are sent as
  orbital elements (never observations) to CADC SSOIS; small connectors in `orbitsift.archives` (one
  module per archive, one protocol: `INSTRUMENTS`, `exposures(rows, V)`, `fetch(exp, pos, outdir)`) cut
  the CCDs where the clones fall: CADC CFHT MegaCam (server cutouts), NOIRLab DECam, ESO raw VST,
  MAST Pan-STARRS1 warps (V <= 23.5); Subaru/SMOKA, Gemini and ING exposures are only listed with
  instructions. Shift-and-stack along the clones against 32 control tracks, PSF fit per exposure, static
  test, refit, repeated while new nights come in, then a second forced pass at the final orbit.
  Benchmark in `validate.py --extend` / docs/VALIDATION.md section 9 (the Centaur 2015 BH518 from a
  27-day arc: 7 new nights, 0 false, abs(Δa)/a 2.0% -> 0.005% against JPL).
  Existing commands, their outputs and inputs keys are unchanged (`orbit.SITES` gains 568, 309, F51).

- Validation suite on known objects: `benchmarks/validate.py` (offline on `benchmarks/fixtures/validation`,
  ~30 MB of public NSC DR2 tiles plus JPL Horizons truth; `--refresh`, `--select`, `--forced` use the
  network) writes `docs/VALIDATION.md`: blind linking recall with the reason for every miss, false links
  in rotated controls, archival-only orbits against JPL by arc length, NSC and forced astrometry against
  JPL, precovery, Trojan/plutino libration against the literature, calibration of the sample clouds, and a
  hook for distant objects. `tests/test_validation.py` runs a quick subset against regression floors
  (`THRESHOLDS`). The README's validation prose is replaced by the key numbers.
- `forced --measure photutils` (extra `photutils`, `images.measure_photutils`): the forced measurement made
  entirely with photutils (PSFPhotometry, circular Gaussian PRF, LocalBackground, Background2D errors,
  aperture correction) and astropy.wcs, including the Gaia DR3 field-star centroids of the astrometric
  tie; same fields plus `backend` and the photutils version. On 40 archival CCDs it agrees with the
  internal measurement to <= 0.015" and within 0.90-1.06 in flux. Default measurement, outputs and inputs
  key unchanged (`measure` now shares its peak search and Gaia tie with it; identical values on 40 CCDs).
- Optional published backends (`orbitsift.external`): `fit --backend findorb` and `forced --backend
  findorb` (confirmation refit) run Find_Orb's `fo` as a separate program (`$ORBITSIFT_FINDORB` or
  PATH; JPL DE ephemeris required) and return the usual orbit JSON with `backend: "findorb"` and the fo
  version, ephemeris, used/rejected observations and its own elements; `libration --backend rebound`
  (extra `rebound`) integrates with REBOUND WHFast, `--fit-backend findorb` draws the clones from Find_Orb's
  covariance; `dynamics.libration(..., backend=)`. Internal fitter and integrator stay the defaults;
  default outputs and inputs keys are unchanged. README "Using peer-reviewed backends" (citations).

- Machine interface on every command (human output unchanged): `--json` prints one JSON document
  (`schema: orbitsift/1`) on stdout with explicit verdicts and reasons as fields (links `survives` /
  `known:<name>` / `vetoed:<reasons>` / `unchecked:<why>`; precovery and forced `confirmed` /
  `not_confirmed:<rules>`, rules >= 2 new nights at rms <= 0.12" and consistent magnitudes); exit codes
  0 result, 1 no result / not confirmed, 2 bad input, 3 network or service error, 4 internal error;
  `--dry-run` lists the queries, cached files, MB and time a command would use; outputs store an inputs
  key and their summary, so a re-run with the same inputs is skipped (`--force` recomputes). Schemas in
  docs/cli.md. Exit status changes: bad input now exits 2 (was 1); `link` exits 1 when it finds no
  links, `vet`/`run` when no link survives.
- `export-ades` warns about nights with a single observation of a track and about astCat values that do
  not match the reference catalogue (`ades.lint`); `ades.read` returns astCat.
- Plugins through entry points (`orbitsift.sources`, `orbitsift.vetters`, `orbitsift.commands`,
  `orbitsift.exporters`, API version 1, `orbitsift.plugins`): `orbitsift plugins` lists them with their
  status, `link --source`, `export --format`, plugin subcommands, and plugin vetters in `vet`/`run`
  that can only add vetoes or flags (`vet.apply_vetters`). Example plugin in examples/plugin;
  docs/plugins.md.
- Optional MCP server `orbitsift-mcp` (extra `mcp`, mcp 1.x or 2.x): the main commands as tools, JSON in
  and out, through the CLI's `--json` mode.
- AGENTS.md and llms.txt: rules, workflow, service limits and pitfalls for agents.
- Planning helpers: `precovery.plan`, `images.target_queries`, `images.archive_path`, `images.ccd_path`,
  `catalog.cache_path` / `orphans_name` / `exposures_name`; `net.ServiceError` for error answers of a
  service (a RuntimeError, as before).
- Explicit frames: `orbit.EQUATORIAL`/`ECLIPTIC`, `BARYCENTRIC`/`HELIOCENTRIC`; `orbit.convert` between
  them; `Orbit.frame`, `Orbit.center`, `Orbit.state_in`; `frame`/`center` arguments of `elements` and
  `state_from_elements`; `frame`/`center` keys in `Orbit.to_dict`, in every elements dict and
  (`samples_frame`) in `fit` output. Defaults unchanged (barycentric equatorial states).
- `known.identify(..., backend="skybot")` (config `[vet] ident_backend`): IMCCE SkyBoT cone search,
  seconds per field, where JPL sb_ident can take minutes or time out.

### Fixed

- `orbit.sample` (ranging): the (r, vr) node grid was axis-aligned and started 0.6 AU / 0.3e-3 AU/d
  apart, while on arcs of weeks the chi2 valley is ~0.01 AU wide and diagonal: no node came within
  dchi2 16 of the fit and `sample` raised (empty node set), or, with the minimum taken over the nodes,
  the cloud sat off the valley floor and missed the object a year later. The grid now follows the axes
  of the linear (r, vr) error ellipse (+-8 sigma, the long axis capped at the old box) and its box
  always contains the best fit. Synthetic 8-night arcs of 30-250 days now bracket the truth 1-2 years
  later (48 of 48; before: 7, and 27 raised); 12-14 day arcs are unchanged. Benchmark goldens
  (orbit_sample and the cases that use the QX441 samples) updated, the exposure list and one tile of
  the new cloud cached: the QX441 precovery now links its two 2017 detections (rms 0.019").
- `net`: at most one concurrent request to JPL sb_ident (`net.host_concurrent`), which answers a
  second one from the same address with 503.
- `orbit.Arc`: the starting tangential velocity of the distance scan came from the first and last
  points in input order; on a time-unsorted arc (vet passes link detections in catalogue order) the
  time difference was negative, clipped to 1e-3 d, and the start velocity was ~100 AU/day. `fit` then
  raised "Residuals are not finite" with the default distance range, and the Kepler test started from
  a bad point. Now the earliest and latest points are used (same result for sorted arcs).
- `images.archive_hdus`: the archive SIA service returns at most `limit` (5000) HDUs and flags the cut
  with RESULTS.MORE, which was ignored, so dense fields lost CCDs (in one test 20 of 55 queries were cut,
  106,742 HDUs instead of 150,717). The query is now repeated with a higher limit until complete; the
  cache file name changed (`vohdu2_`), so possibly truncated cached answers are fetched again.

### Performance

- `benchmarks/run.py`: offline benchmark on cached NSC DR2 data (quickstart tile, 2014 QX441) that also
  checks every output bit for bit against golden files.
- `orbit`: Kepler solver skips the hyperbolic Stumpff branches when no state needs them and hoists loop
  invariants; least-squares fits evaluate the finite-difference Jacobian columns in one batched
  propagation (scipy >= 1.16 `workers`), as does `Arc.jac6`. `kepler`/`radec(rows=True)` and
  `Arc.residuals_many` propagate many states each exactly as alone. Same results bit for bit; `fit` 1.8x,
  `sample` 1.7x, `vet` 1.7x faster.
- Optional Rust extension `orbitsift-native` (`native/`, PyO3; `pip install ./native`): `orbit.kepler`,
  `orbit.radec`, `Arc.state`, the mid-night seed search of `link` and the orphan-tile CSV parser in
  Rust, bit-identical to the numpy code (same operations and libm calls; kd-tree boundary cases within
  1e-9 of the tolerance are handed back to scipy), threaded for large arrays. With it (vs this release
  without it): orbit fit 2.6 -> 0.25 s, 1000 ranging samples 6.3 -> 0.58 s, vet 0.95 -> 0.15 s,
  precovery search 2.6 -> 0.42 s, 57-night tile link 4.7 -> 2.1 s. Without it (default install) the
  numpy code runs.
- `link`: seed and extension fits of many detection sets are stacked (`fit_many`, one LAPACK call per set
  through numpy's lstsq gufunc), extension candidates are fitted speculatively in batches cut at the first
  acceptance, and seed triples are pre-filtered on an occupancy grid before the exact kd-tree test. Same
  links bit for bit; 57-night tile 12.9 -> 4.7 s, quickstart tile 3.2 -> 1.8 s.
- `catalog.orphan_arrays`: a cached orphan tile as column arrays, parsed once and kept as an `.npz` next
  to the CSV. `precovery.search` uses it instead of per-row dicts and finds each exposure's objects by
  one sort instead of a scan of all objects per exposure (same candidates).
- `images.ccd_targets`: archive queries run in parallel (up to the `net` per-host limit; `workers`).
- `images.gaia_prefetch` (used by `forced`): Gaia stars for all CCDs in a few bulk TAP queries (40
  circles each) instead of one ~1 min query per CCD; `gaia_stars` cuts each CCD's circle from them.

### First version

First version, distilled from research scripts used on NSC DR2 and archival DECam data.

- `catalog`: NSC DR2 single-night objects and exposures via Data Lab TAP, rate-limited, retried, cached.
- `link`: Bernstein & Khushalani linking with exact parallax, seeds within `dtmax` days and orbit extension.
- `vet`: missing-night, cosmic-ray, trail, intra-night, static-source and Kepler vetoes; JPL sb_ident lookup.
- `orbit`: barycentric two-body fit from any MPC site, covariance, ranging / linear samples, elements.
- `precovery`: NSC DR2 search inside the orbit cloud with refit and companion growth.
- `images`: archive CCD search and download, TPV WCS, Gaia-tied forced PSF photometry, static check, montage.
- `dynamics`: Sun + giants N-body clones and Neptune-Trojan libration classes.
- `ades`: ADES PSV reader/writer and the MPC validator (no submission).
- CLI: `fetch`, `link`, `vet`, `run`, `fit`, `precover`, `forced`, `libration`, `export-ades`.
