# Guide: other seasons along the line of variations

A short arc (days to weeks) fixes a distance and an inclination, not an orbit: a year away its possible positions form
a thin curved band (the "banana") degrees long and arcseconds wide. `lov` searches a detection catalogue along that
band for the object's other seasons, and grades what it finds against controls that see the same kind of sky. The
method was frozen before it was run on any target of the survey it comes from; its numbers are below.

## What it does

1. **The line of variations.** The fit's uncertainty in (distance, radial velocity) is a long narrow valley. The LOV
   follows its long axis: at each step s the other five parameters (two sky offsets, two tangential velocities, the
   short-axis coordinate) are refitted, from the best fit outwards until dchi2 > 16 x scale (scale = max(1, chi2/dof)),
   the orbit is unbound, or r < 2 AU. The nodes are densified by linear state interpolation so that neighbours are at
   most 20" apart on the sky at every searched epoch.
2. **Its width.** 24 Gaussian draws of the five free parameters at about 40 nodes, projected on the LOV at each night:
   the across tolerance is the 99th percentile + 0.5", between 1.5" and 60"; the window in s is the 99th percentile of
   the draws' s error + 0.3" / (d position / d s).
3. **Stage A.** Every detection within the tolerance of the LOV at its own epoch, and within 0.8 mag of the magnitude
   predicted at its s (absolute magnitude from the arc's magnitudes, TNO colours of `precovery.COLOUR`), on nights more
   than 0.45 d from any arc point. One vectorised pass over all detections keeps those within 4.5' of the LOV; the exact
   projection runs only on their exposures.
4. **Stage B.** Candidates whose s windows overlap form groups. In every group with at least two nights, each member
   seeds a 6-parameter refit started from the LOV state at its s; members within 4" of the refit prediction are added
   nearest first, one per exposure, with a refit after each (kept while bound, rms <= 0.2" over all points and every
   added point <= 0.6", catalogue sigma 0.15"). A hit is then grown once more over all candidates.

## The rule

Seasons are counted from the arc's mid-time and split half a year from it; season 0 is the arc's own (its extra nights
are reported, not counted).

| Grade | Rule |
|---|---|
| hit | >= 2 new nights in one season other than the arc's, or >= 3 such nights in all |
| strong | a hit with >= 3 new-season nights over >= 2 seasons, or >= 4; and magnitude offsets within 1.2 mag of each other |

The hit rule was pre-registered. The strong tier was added after the validation, where every false catalogue hit had
exactly two nights in one new season, or magnitude offsets 1.4 mag apart. The survey's validation numbers at the time of
writing (15 Nov 2026): recall 4 of 4 (objects started from one season only, all strong); false hits on 64
control and fake arcs 11 (17%), strong 0 (95% upper limit about 4.6%).

## Controls

The same search runs for the arc rotated about the ecliptic pole by +3, -3, +6 and -6 deg (`lov.CONTROLS`; the best
fit is rotated and the real residuals are added, so the controls have the arc's own geometry and noise, on sky the
object is not in). A strong control hit means that field makes chance alignments that pass: the target is reported
**not clean** (`clean: false`, verdict `strong_not_clean`). Controls share the loaded tiles with the real search.

## A hit is a locator

Catalogue rows are not measurements of the object until they are measured on their own images:

- `lov.verify(arc, hit["points"], cutouts, state=(hit["x"], hit["v"]))` predicts each point from the arc plus the other
  points (68% radius s68 from 300 covariance draws; `loo_ok` if the catalogue row is within max(1", 3 s68)), fits a PSF
  on its cutout within clip(3 s68, 2", 6") of that prediction (`extend.Frame`, `extend.point`: S/N >= 5, point-like by
  `images.point_like`, not on a Legacy Survey source, within 1" of the catalogue row) and runs the same fit at 24
  control offsets 60-120" away. `cutouts(point)` returns cutout paths in the `archives.write_cut` format (for DECam,
  the `archives.noirlab` connector or `forced`). `confirmed` needs verified points on >= 2 nights of one new season and
  a bound refit with rms <= 0.2". A point whose download or calibration query (Gaia DR3, Legacy Survey) fails is
  `failed`, with the error: unknown, never counted as `off_image`. From the command line, `lov --verify` does this for
  the best hit with the NOIRLab connector (one CCD of ~32 MB per point, the usual request spacing, retries, time limits
  and caches); an output with failed points is not final, and running the same command again measures them again.
- The point-source cut differs from the survey's own runs: `verify` uses the package's calibrated `images.point_like`
  (PSF-width ratio 0.5-1.6 at S/N 4-6, 0.7-1.5 above, calibrated on 115 detections of real objects), the survey a
  fixed 0.6-1.6 window at every S/N (so the package is stricter above S/N 6 and looser at 4-6). The survey's published
  results were obtained with the older window.
- `lov.leave_one_season_out(arc)`: every season (rows split at gaps > 120 days, so a November-January opposition stays
  one season) is left out once, and the orbit of the others must predict its first and last rows within max(1", 3 x
  s68). `run` does this for the best strong hit (`loso`).

Report the real hit and the control counts together; a hit whose controls also hit is a lead at most.

## The interface: any catalogue

A *source* is a function `source(box, mjd0, mjd1)` that returns the detections of a sky box (ra0, ra1, dec0, dec1) of
the 1 x 1 deg tile grid (`tiles.tile`, 0.15 deg margin) between two UTC MJDs, as a dict of equal-length arrays:

| Key | Meaning |
|---|---|
| `mjd` | UTC mid-exposure MJD (all detections of an exposure share it) |
| `ra`, `dec` | deg |
| `sig` | position error ["] (stage B uses 0.15" for every catalogue point) |
| `mag`, `band` | magnitude (nan if none) and band (`g r i z Y VR u`) |
| `exposure` | exposure id (one point per exposure in a hit) |
| `site` | MPC code (optional; default the `site` argument) |

`lov.nsc` is the built-in source: NSC DR2 single-night objects (`catalog.orphan_arrays`, cached, the precovery cuts),
each matched to its DECam exposure for the mid-exposure time and the magnitude in the exposure's band. Several sources
can be searched together (`{"nsc": lov.nsc, "mine": my_source}`); stage B links across them. Loaded tiles are cached
by (source name, tile, date range), so two catalogues on the same tile grid never share a tile (`tests/test_lov.py`
keeps a regression test: the survey's first version keyed its tile cache on the box name only and served one
catalogue's tile to the other on about 18% of its tile loads).

## Worked example

A synthetic object (a = 44 AU, i = 12 deg, r = 21-23) seen on 3 nights over 21 days around its March 2016
opposition, and a synthetic catalogue of 240 exposures over four other seasons (on the object's track and on its +-3
and +-6 deg rotations), 300 random detections each, with the object on 5 nights. This is the test fixture of
`tests/test_lov.py`; `source` is its catalogue function.

```python
from orbitsift import lov
R = lov.run(arc, {"syn": source}, start_mjd, end_mjd, mags)      # mags: the arc's (mag, band) rows
```

```
real arc
  LOV: 41 nodes, a 43-108 AU
  17 tiles x 1 source(s)
  stage A: 180 exposures, 35897 detections, 167 near the LOV on 47 exposures; dense LOV 73 states
  stage B: 20 candidates, 1 multi-night groups, 1 hits, 1 strong
control k1 (+3 deg)
  LOV: 46 nodes, a 42-141 AU
  14 tiles x 1 source(s)
  stage A: 153 exposures, 27224 detections, 162 near the LOV on 44 exposures; dense LOV 101 states
  stage B: 14 candidates, 1 multi-night groups, 0 hits, 0 strong
...  (k2-k4 alike: 12-23 candidates, 0 hits)
```

The best result: strong, 5 new nights `{"-1": 1, "1": 2, "2": 2}`, rms 0.092", a 43.68 AU (barycentric), e 0.073,
i 12.01; controls 0/0 each, `clean: true`; leave-one-season-out offsets 0.04-0.30" with s68 0.07-0.33", all passed.
4.9 s on one laptop core, controls included.

From the command line the source is NSC DR2 (2012-09 to 2019-12 by default; `--start`, `--end`):

```bash
orbitsift lov cand.psv --dry-run         # the tiles the LOV crosses, cached or not
orbitsift lov cand.psv --json            # verdict strong / strong_not_clean / hit / no_hit; <trk>_lov.json
orbitsift lov cand.psv --controls ""     # without controls (not for a verdict you report)
orbitsift lov cand.psv --verify          # and the best hit's points measured on their DECam CCDs (~32 MB each)
```

`<trk>_lov.json` holds the orbit, the real search (`real`: LOV summary, stage A counts per season, the results with
their points and state), each control, `loso`, `verify` (with `--verify`) and the summary.

## Limits

- Arcs shorter than about 15 days: years away the uncertainty is no longer one-dimensional (hundreds to thousands of
  arcsec across), and the 60" cap makes the search incomplete; the result says so in `stage_a.seasons` (`tol_max`
  at 60). Arcs of a few nights give 1-3 nodes: the method does not apply.
- The search is two-body (barycentric), like the internal fitter; a joint fit over many oppositions for a paper should
  be made with Find_Orb (`fit --backend findorb`).
- Completeness is that of the catalogue: NSC DR2 ends in 2019 and reaches V ~ 23-23.5.
- Single-night new seasons are weak evidence even when verified: they count for the rule, but say so.
