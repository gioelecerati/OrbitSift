# Method

This page describes each stage, its thresholds (all are named defaults you can change, see
[config.md](config.md)) and why they are what they are.

## 1. Catalogue input (`catalog`)

NSC DR2 (Nidever et al. 2021) merges the measurements of every public DECam, Mosaic3 and 90Prime
exposure up to late 2019 into objects. A Solar System object far beyond Neptune moves a few arcsec per
hour, so on one night its measurements merge into one object and on the next night it is elsewhere: it
shows up as *single-night* objects (`deltamjd < 0.6` d), one per night.

Per tile (a 1x1 degree cell queried with a 0.15 degree margin) orbitsift downloads:

- the single-night objects, with their Gaia DR3 and Legacy Survey DR10 crossmatch (1.5") from the
  Data Lab crossmatch tables;
- the DECam exposures within 1.6 degrees (time, centre, filter, exposure time, 95% completeness depth,
  seeing).

Cuts before linking: FWHM 0.7-3" and SExtractor flags < 4 (real TNO detections have FWHM 1.2-2.2",
flags 0-3); objects with a Gaia or Legacy Survey counterpart are static and dropped. Magnitudes are
converted to V for a solar-coloured object (Willmer 2018 solar colours) so that detections in different
filters can be compared (links require magnitudes within 1 mag).

## 2. Linking (`link`)

Model (Bernstein & Khushalani 2000): in the tangent plane of the field centre, a distant object at
inverse distance gamma = 1/d with a slow transverse velocity and a small radial velocity (gdot term,
prior N(0, gamma x escape speed / 2)) appears at

    theta = (alpha (1 - c) + adot t - gamma x_E) / (1 + gdot t - c - gamma z_E),   c = GM gamma^3 t^2 / 2

where x_E, z_E is the observer (geocentre + the observatory's offset) in that frame. For a fixed gamma
the quantity u = theta + gamma (E_xy - theta E_z) moves on a straight line. So:

1. For each gamma on a grid (step 2e-4 / AU across the search range) build a k-d tree of u per night.
2. Seeds: pairs of nights A, B at most `dtmax` = 40 days apart with at least one night in between; pairs
   of detections closer than the escape speed allows.
3. Every detection of an in-between night near the interpolated line: gamma for the triple is solved in
   closed form (u is linear in gamma), and the triple is kept if its residual is below 3.5 sigma.
4. Seed sets with >= 3 nights get a 6-parameter fit with a prior on gamma; if one point spoils the fit it
   is dropped and the set refit.
5. Extension: for each remaining night, nearest first in time, the 10 detections nearest to the
   predicted position (within 600") are tried; the first that keeps rms <= 2.5 sigma joins the link.
6. Links with >= `nmin` = 4 nights are kept, longest and tightest first, dropping any that shares two
   detections with a kept one. A link belongs to the tile whose cell holds its mean position.

**Near mode** (`link --near`, `run --near`; 8-35 AU: Centaurs, Uranus Trojans, retrograde and near-parabolic
orbits). Two passes: 8-14 AU with seed nights within 20 days and 14-35 AU within 40 days (the linking model is good
to < 0.05" there), gamma step 2e-3, speeds up to 1.1 x escape and no constraint on the direction of motion. The seed
tolerance uses the Earth's real deviation from a straight line over the seed window instead of a fixed 2 AU (~8"
instead of 42"), and the pair radius adds the u-plane offset of a gamma mismatch. Seeds start only from detections
in the core (the tile's cell or the `--box`); the data extend 2.5 degrees around it and supply the later nights;
extension reaches nights within 3 x the seed window. A Legacy Survey counterpart vetoes a detection only when the
object was measured once (on multi-exposure nights the LS coadd often holds the mover itself). `vet` then requires an
exact two-body fit (any eccentricity) within 0.3" at >= 8 AU, the usual local vetoes at 8-35 AU, >= 5 nights, a fit
rms <= 0.2" (V <= 22.5) or 0.25" (fainter), a physical orbit (heliocentric e <= 1.1, or a bound fit at that rms), and
no cluster: a link that shares >= 4 nights with >= 2 others within 3 degrees is dropped unless its orbit is TNO-like.

**Cross-tile linking** (`link --tile RA DEC --blocks 3`). An object near 30 AU moves about 1.5 degrees in 40 days and
leaves its tile before it collects four nights. With `--blocks 3` the single-night objects of the 3x3 tiles around
the tile are merged (each object once) and linked together, and only links centred in the middle tile are kept, so
neighbouring blocks do not report the same object. A neighbour with more than 30,000 detections per deg² (Galactic
plane) is left out, and the tile is skipped if it is that dense itself or the block exceeds 200,000 detections.
`rms_max` is 0.25" instead of 0.5": at this density the extension step otherwise adds chance detections to real
links. The price is about ten times more links (in tile 037-28: 535 against 59, 6 surviving the vetoes against 1),
so cross-tile survivors need the same image checks as any other link. Example: the L4 Neptune Trojan 2015 VU207
(2016-2017) is linked on 7 nights in its tile alone and on 9 with `--blocks 3`, all within 0.11" of JPL.

Defaults: 30-150 AU, astrometric sigma 0.2", magnitude agreement 1 mag. Presets (`--mode`): `mid` 15-30 AU with seed
nights within 20 days; `far` 80-1500 AU with seed nights within 120 days, where `vet` keeps only links of >= 5 nights
whose bound two-body fit is within 0.3" (over months the linking model fits chance alignments); `multiyear`
80-3000 AU in three passes, 80-150 / 150-300 / 300-3000 AU with seed nights within 120 / 250 / 600 days, each link
then extended over every night of every year, for slow movers that the archive caught only on scattered nights.
Multi-year links of four nights are common in controls (epochs scrambled, real movers destroyed); treat them as
leads that need images. For distant planets
alone, `--dist 300 1500` (the seeds' gamma tolerance then dominates and fewer chance links appear).

**Dense tiles** (`link --tile RA DEC --mode dense`, `orbitsift.dense`). The linker of the survey's NSC DR2 production
(23,561 tiles at 25-80 AU, 13-14 Nov 2026), for tiles with many exposures per night and many artefacts. What it does
that the default linker does not:

- *Row reductions before any pairing.* Each row gets its DECam exposure (the exposure whose time span holds the row's
  mjd; rows of other instruments are dropped). An exposure with more than 100,000 rows in the tile is dropped whole and
  covers nothing (the static veto failed there: up to 789,000 rows in one exposure against a median of 26-1,600). The
  *clump mask* drops the rows of a sky cell that holds more rows of its own exposure than max(6, 5 x the exposure's
  mean density), in 30" cells and then in 120" cells: ghosts, halos, stray light and trails, 13-74% of the rows of a
  heavy tile in about 1% of the exposure area, which drift coherently from night to night where no control reproduces
  them. A real object gives one row per exposure and loses only the rows inside a masked cell. As in the survey, rows
  with NSC flags > 1 or a band magnitude brighter than 20 are dropped first.
- *Anchors that use the exposures.* A row seeds links only if it is confirmed on its night (an NSC object of >= 2
  detections, or a row of another exposure at a bound-orbit offset) or if no other deep enough exposure of the night
  covered it; rows that could have been confirmed and were not (the single junk detections of multi-exposure nights)
  never seed. Seed nights are the 8 nearest ones within 40 days with an exposure covering the anchor deeply enough.
- *Per-row astrometric sigma* (0.07" floor + FWHM / (2.355 S/N), at most 0.3"), a chi^2 fit with one fixed distance
  prior, growth inside the fit's prediction ellipse, and *evidence counters* per link: nights with >= 2 detections
  (`tn`), nights with a deep exposure on the prediction against nights with the object (`expn`, `found`), same-night
  confirmations (`intra_n`, `intra_c`); `vet_ok` applies the survey's completeness and same-night rules to them.
- A link without any night of >= 2 detections needs 6 nights. Links stay in one season (the extension reaches 60
  days beyond the arc): multi-season and four-night single-detection objects are for the default linker.

Measured by the survey (pilot of 20 DECam tiles at 25-80 AU, pre-registered rule, 11-12 Nov 2026), unmasked against
masked: known objects linked 33 / 38 in both; links in 5 controls (3 rigid per-night shifts of 20-60", mirror, time
reversal) 167,064 against 12,032 (x 0.072; x 0.056 on light tiles, x 0.54 on medium, x 0.047 on heavy); injection
recall 0.939 against 0.941 (25-80 AU) and 0.965 against 0.968 (Trojan-like orbits). The cost is area: the mask removed
26-85% of the rows of those tiles while covering 1-2% of the exposures' area, and injected detections in a masked
cell are lost (inside the recall above). Time: core 9.6 s -> 3.7 s on a heavy reference tile (2.6x), the pilot 4.24
-> 0.62 core-hours. In the production run 479 of 618 known object-tile pairs with linkable nights were linked.
On the 13 NSC DR2 validation tiles of `benchmarks/validate.py` (25-80 AU, 15 Nov 2026): the default linker links 12
of 15 linkable known objects with 914 links, and 1,754 links in 2 rotated controls per tile (27 of >= 5 nights), in
70 s; `--mode dense` links 9 of 15 with 10 links and none in the controls, in 0.25 s (the three it misses span two
seasons or have no night of two detections); there the mask takes 1.2% of the rows and 0.05% of the area and changes
no link. A tile with more than 1,000,000 rows left after the reductions is `not_searched` (`too_dense`). The survey's 22
heaviest tiles (up to 1.2 x 10^8 catalogue rows, COSMOS) did not fit its 6 GB catalogue build at all; their catalogue
query alone is a problem here too.

The compiled core (`orbitsift-native`, `dense_link`) is the survey's `dlcore` with its input and output changed and six
exact speed-ups (the de-duplication of the link list no longer runs after every anchor; strip, pair-window, fit and
median bookkeeping done once): the same links in the same order, 4.3x less CPU on 16 crowded d25 tiles of the survey
(16 Nov 2026), checked equal there on 2.64 million seeds and here on a seed-rich synthetic tile (`tests/test_dense.py`).
`dense._link_py` is the same algorithm in Python (without the speed-ups). On the synthetic test tile both return the links and counters of the
survey's binary for four parameter sets, bit for bit on macOS arm64 (elsewhere fit parameters may differ in the last
bits: `dense.RTOL` = 1e-9 relative is what the tests allow). The Python code is 6x slower on a sparse catalogue tile
and several hundred times slower where many seeds grow.

## 3. Vetting (`vet`)

Four-night links in real catalogue data are mostly chance alignments of noise, cosmic rays, asteroid
pieces and variable stars. The vetoes, in order:

| Veto | Rule | Default |
|---|---|---|
| missing nights | refit the link; for every exposure in its time span (+-5 d) that reaches V + 0.3 mag and where the prediction is good to < 5" (1 sigma), a single-night object must be within 3 sigma + 2" on >= `min_found_frac` of those nights, or on all but one | 0.7 |
| cosmic ray | detection FWHM < r x the exposure's FWHM; r by depth margin (exposure depth95 minus the detection's magnitude in that band): 0.468 below 0, 0.651 for 0-0.5, else `cr_fwhm_ratio`; unknown margin 0.468. These are the 1st percentiles of the ratio for 11,877 known-TNO detections. Detections are dropped only if >= `cr_min_flagged` of a link are flagged | 0.8, 2 |
| trail | >= `trail_min` other single-night objects of the same exposure within 5' on a line through the detection (perpendicular distance < 1.5") | 5 |
| (cr + trail) | vetoed if fewer than 4 nights remain without such detections | |
| intra-night | a detection whose night has another deep exposure covering it must be confirmed there (NSC object with >= 2 measurements, or another single-night object at the predicted position within 2"); vetoed if none is confirmed and there are >= 2 such nights (or 1 and rms >= 0.15") | |
| static | per detection, another NSC object within `static_radius` arcsec whose epochs may lie more than `static_min_dt` days from the detection (\|mean MJD - t\| + span/2; TAP query; a slow object's own detections on nearby nights do not count); vetoed if >= 2 detections have one | 1.0", 10 d |
| Kepler | the best bound barycentric two-body orbit (see below), started from the link distance, must fit all detections within `kepler_rms_max` | 0.2" |

The linking model is simplified (uniform shrink for the Sun's pull, small radial velocity); the Kepler
test removes the chance links that only that model, or only a hyperbolic orbit, can fit.

`--ident` queries JPL `sb_ident` (0.5 degree box) for survivors and lists the known objects nearby.

## 4. Orbits (`orbit`)

- Two-body motion about the Solar System barycentre with GM = GM_sun x (1 + planet masses), universal
  variables (any eccentricity). A heliocentric two-body orbit would be off by tens of arcsec over years
  for a TNO because the Sun itself moves around the barycentre.
- Observer: geocentre from astropy's built-in ephemeris plus the observatory offset from the MPC
  parallax constants (any MPC code; W84 = DECam built in, others downloaded once). Light time included.
- Parameterisation: offsets on the sky from a reference observation, barycentric distance, velocity.
- Fit: grid over distance (2% steps, 15-200 AU by default) x radial velocity, keeping bound nodes; the
  best node is polished by a free 6-parameter Levenberg-Marquardt fit. Covariance from the Jacobian,
  scaled by chi2/dof if > 1. `fit(..., bound=False)` (`orbitsift fit --unbound`) admits parabolic and hyperbolic
  orbits: radial velocities up to twice sqrt(GM/r), no bound filter, and `r_min` down to ~1 AU (`--r-min`). Inside
  ~10 AU the barycentric two-body model ignores the planets and the Sun's reflex (fine over weeks; Find_Orb for longer
  arcs). Bound only, on purpose: the linkers (`link`, `dense`), `vet`'s Kepler test, `lov` (nodes and hits must stay
  bound, r >= 2 AU) and the multi-year growth kernel (`grow`, elliptic Kepler solver: a > 1e5 AU or e >= 1 is rejected).
- A link's distance is only the start of the fit: `vet` refits r and the radial velocity freely around it (+-30% grid,
  then the free 6-parameter fit), and no score in OrbitSift is read along an orbit held at the linker's distance.
- Samples: arcs over 300 days use Gaussian draws from the covariance. Shorter arcs use statistical
  ranging: a distance x radial-velocity grid around the best fit (shrunk three times to the
  dchi2 < 16 region), node weights exp(-dchi2/2/s), and a Gaussian draw of the other four parameters
  per node; unbound samples are dropped.
- Elements: osculating ecliptic J2000, barycentric and heliocentric (the latter compare with JPL/MPC).
- Frames: every state OrbitSift produces or takes (`Orbit.x0/v0/cov`, `sample`, `predict`,
  `state_from_elements`, `dynamics.integrate` input) is **barycentric equatorial**: ICRS axes, origin
  at the solar-system barycentre, AU and AU/day, epoch in JD TDB. Elements are always referred to the
  ecliptic J2000 (obliquity 23.4392911 deg). Outputs say so: `Orbit.frame` / `Orbit.center` (and the
  `frame`, `center` keys of `to_dict` and of every elements dict), `samples_frame` in `fit` output.
  `orbit.convert(states, t0, frame, center, from_frame, from_center)` changes axes ('equatorial' /
  'ecliptic') and origin ('barycentric' / 'heliocentric'); `Orbit.state_in(...)`,
  `state_from_elements(..., frame=, center=)` and `elements(..., frame=)` accept the same labels. Code
  that expects ecliptic states must convert: feeding ICRS vectors to it as ecliptic ones tilts the
  orbit by the obliquity (a track near the ecliptic lands ~23 deg away in declination).

## 5. Precovery (`precovery`)

1. Box around the best orbit's track over the NSC DR2 era; DECam exposures in it.
2. For each exposure: P_in = fraction of samples inside the 1 degree field; P_det = 0.9 / (1 +
   exp((m - depth95) / 0.2)) for the expected magnitude in that filter (observed medians, else typical
   TNO colours). Exposures with P_in x P_det > `min_p` (0.02), outside the arc's own nights, are searched.
3. Catalogue tiles touched by the cloud are downloaded (largest expected yield first, `--max-tiles`).
4. Candidates: single-night objects of a searched exposure within `radius` (5") of a sample, or twice
   the local sample spacing + 2", and within 1 mag of the expected magnitude.
5. Each candidate is refit with the arc (kept if bound and rms < `rms_max` = 0.2") and grown greedily:
   the refit orbit predicts the other searched exposures and the nearest object within `link_radius` (4")
   is added while the fit stays good. Candidates with companions on other nights are the strong ones.

## 6. Archival images (`images`)

- **Targets.** Days (default 2012-09-01 to today) when the cloud's 95% extent is < 2 x `max_ext` (13");
  the archive's HDU search (every >= 6 days along the track, 0.6 degree radius) gives the CCDs whose
  footprint contains the best prediction (+-0.152 x 0.077 degree from the CCD centre). Only CCDs past
  their proprietary period; the reprocessed (ls9) version is preferred.
- **Download.** One CCD per exposure (`/api/retrieve/<md5>/?hdus=0,<hdu_idx+1>`: the archive's
  `hdu_idx` does not count the primary HDU).
- **WCS.** The Community Pipeline TPV polynomial is evaluated directly.
- **CCD lists and cuts** are cached per exposure *and* position set (1e-5 deg): a list holds only the CCDs that hold
  those positions, empty lists are not cached, and each position set has its own cut folder. (Until 15 Nov 2026 the
  list was cached per exposure, and the first object measured on an exposure fixed the CCDs of every later one; in the
  survey ~1,900 frames of real objects were recorded as unmeasurable that way.)
- **Calibration.** Gaia DR3 stars (G 17-20.3, unsaturated) on the CCD, propagated with proper motion:
  median WCS offset (applied), PSF sigma, aperture correction. When the ESA archive does not answer, the same stars
  come from Data Lab's copy of Gaia DR3 in cached boxes of a fixed 0.1-degree grid. A CCD whose calibration query still
  gets no answer is `failed` (network), not unmeasurable: the result is not `complete` until a re-run.
- **Measurement.** Forced PSF flux at the prediction; then a free Gaussian fit started at the
  matched-filter peak inside the 3-sigma ellipse of (prediction covariance + PSF). Exposures that hold
  one of the input detections are measured at the reported position instead: they validate the
  astrometry (printed rms).
- **Acceptance** (a suggestion; look at the stamps): S/N >= 5, inside the 3-sigma ellipse, PSF width
  0.5-1.6 x the stars' at S/N 4-6 and 0.7-1.5 above (`images.SHAPE_WINDOWS`, calibrated on 115 detections of
  real objects), >= 3 calibration stars, and no source at the same sky position (S/N > 5) on >= 2
  other-night CCDs already downloaded.
- **Photometry for colours:** CP magnitudes inherit each exposure's MAGZERO. Where Pan-STARRS1 DR2 covers the field
  (Dec > -30 deg, bands g r i z), the calibration stars measured like the target are compared with PS1 mean PSF
  magnitudes transformed to DECam with the legacypipe colour terms (DECam = PS1 + polynomial in g-i), and `mag_ps1`
  = `mag` + their median offset (`ps1`: n, offset, MAD). Colours from same-night g and r exposures on this scale
  reproduce the Sun's g-r = 0.44; NSC DR2 magnitudes differ from it by constant offsets (survey fields: g -0.05,
  r +0.10, z +0.07), so NSC DR2 g-r is about 0.15 mag too blue.
- **The link itself:** the input detections are measured too (validation rows); if two or more of those measured at
  S/N >= 4 within 1" are not point sources (width ratio outside the window above), the verdict is
  `rejected:link_not_point_like`: links of cosmic rays and artefacts fit orbits too.
- **ADES export:** rms = max(0.10", sqrt(sigma_fit^2 + 0.05^2)); magnitudes from the CP zero point
  (rms includes 0.10 mag); observers from the FITS `OBSERVER` keyword, one obsBlock per observer group.

## 7. Dynamics (`dynamics`)

Sun (with the inner planets' mass) + Jupiter, Saturn, Uranus, Neptune from JPL DE440s at the epoch, test particles = orbit samples (or clones of given elements), DOP853 with rtol 1e-10,
output every 20 years. lambda_rel = mean longitude - Neptune's, from heliocentric osculating elements.

| Class | Rule |
|---|---|
| L4 | lambda_rel stays within 20-120 degrees for the whole run |
| L5 | lambda_rel stays within 240-340 degrees |
| escaped | |a - a_Neptune| > 1.5 AU at any output (left the 1:1 resonance) |
| other | anything else (horseshoe, circulating, large-amplitude tadpole) |

A Trojan claim needs most clones of a well-constrained (multi-opposition) orbit to librate; the libration
period is ~10 kyr, so integrate >= 100 kyr.

**Dynamical classes** (`classify`, extra `rebound`). The nominal orbit and 50 clones from the fit covariance
(`--fit-backend findorb` uses Find_Orb's) are integrated for 10 Myr with REBOUND's MERCURIUS (WHFast, IAS15 within 3
Hill radii): Sun with Mercury-Mars lumped, Jupiter-Neptune system barycentres, DE440 masses and states, step
P_Jupiter / 25 (/ 50 when q < 25 AU), barycentric elements every 250 yr, particles beyond 2000 AU or inside 4 AU
removed. Each orbit is classified, first match wins (Gladman et al. 2008, as applied by OSSOS):

| Class | Rule |
|---|---|
| resonant p:q | for every p:q with Neptune (q <= 5, p/q <= 12, and 1:1) within 2% of the mean a, the resonant angle is tested in 1-Myr windows (librates: range < 340 deg and >= 6 crossings of its mean); resonant if >= 50% of the windows librate, the orbit survives and the 100-kyr means of the angle never complete a full turn |
| Centaur | a0 < a_Neptune (q >= 7.35 AU) |
| scattering | a varies by > 1.5 AU in 10 Myr, or removed |
| detached / classical | e0 > 0.24; else inner (< 39.4 AU), main (to 48.4 AU; cold if i < 5 deg) or outer classical |

The object's class is the majority; secure when >= 80% agree (for arcs under 3 yr, also run `--infl 3` and require
the same). Arcs under 300 days or sigma_a/a > 5% are reported as not classified. `des` repeats the vote with the
criteria of Bernardinelli et al. (2022): >= 90% of windows librate, scattering if da/a0 > 0.0375.

## 8. Single-epoch catalogues (`extract`)

For DECam data the NSC DR2 does not cover (after 2019, or programmes it left out), `extract` builds a source catalogue
from a Community Pipeline image and its data-quality file. Per CCD: pixels with a DQ code other than 7 are masked;
background and noise are medians and MADs on a 128-px mesh (the partial last block row and column included),
interpolated linearly between the block centres; sources are peaks of the image
smoothed with a 1.6-px Gaussian that exceed 5 sigma, are maxima over 5x5 px and have no masked pixel within 2 px and
no image edge within 6 px; positions are first moments in 5x5 px through the CP WCS, fluxes 4-px aperture sums on the
CP zero point (MAGZERO), widths from second moments in 9x9 px. DQ code 7 ("diff detect") marks a transient the CP
found by differencing against the other exposures of the field, which is what a moving object is, so by default those
pixels are kept and their sources tagged `dq7` (`--mask-dq7` masks them). Measured by the survey on 3,830 exposures of
2020-2026: it sits on known movers in same-night same-band repeat sequences, 0 of 407 detections at 0-3 repeats, 132
of 183 at 10 or more, down to the detection limit; 21.7% of all known-mover detections need it kept (numbers in the
[catalogue guide](guide-catalogue.md)). Nothing is cut: drop artefacts with `fwhm` well
below the exposure's `fwhm_med` (cosmic rays) or `nbad` > 0. Limits: first moments lock to the pixel grid (~0.05" per
axis on bright stars); reprocessed (`ls9`) files can lack MAGZERO (magnitudes are then nan; the `v1` file of the same
exposure has it); linking these catalogues needs single-night objects built from many exposures (not in this version).
