# Changelog

## Unreleased

### Added

- Explicit frames: `orbit.EQUATORIAL`/`ECLIPTIC`, `BARYCENTRIC`/`HELIOCENTRIC`; `orbit.convert` between
  them; `Orbit.frame`, `Orbit.center`, `Orbit.state_in`; `frame`/`center` arguments of `elements` and
  `state_from_elements`; `frame`/`center` keys in `Orbit.to_dict`, in every elements dict and
  (`samples_frame`) in `fit` output. Defaults unchanged (barycentric equatorial states).
- `known.identify(..., backend="skybot")` (config `[vet] ident_backend`): IMCCE SkyBoT cone search,
  seconds per field, where JPL sb_ident can take minutes or time out.

### Fixed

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

## 0.1.0 (unreleased)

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
