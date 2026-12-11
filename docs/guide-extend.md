# Guide: extending a short arc

A link of a few nights within one season gives a distance and an inclination, not an orbit: the semimajor axis of the
quickstart's 2014 QX441 is anywhere between 37 and 275 AU after its 12-day arc ([one-tile guide](guide-tile.md)).
`extend` looks for the object in other archives along the whole clone cloud and grows the arc. Every command below
was run as written, in the directory of the one-tile guide (10 November 2026).

## 1. What would it search?

```bash
orbitsift extend qx441.psv --dry-run
```

```
  fetch   cadc_ssois       SSOIS orbel search, clone 0 (elements only)
  fetch   cadc_ssois       SSOIS orbel search, clone 1 (elements only)
  fetch   cadc_ssois       SSOIS orbel search, clone 2 (elements only)
  ...  (one SSOIS search per clone, 24 in all)
  fetch   cadc_ssois       SSOIS orbel search, clone 23 (elements only)
  fetch   archives         cutouts of up to 40 exposures per iteration (known after SSOIS) (count known after linking)
would make 24 queries, download ~0 MB, take ~490-2940 s; compute: 20000 clones, stack + PSF fits: ~2 s per CCD, up to 6 iterations
```


Only the clones' orbital elements are sent to CADC SSOIS, never the observations.

## 2. Search, and leave each new night out once

```bash
orbitsift extend qx441.psv
```

```
iteration 1: 2025 SSOIS rows, 503 exposures on new nights, 4 with cloud < 600"
  fewer than 2 exposures measured: stop
0 new points on 0 new nights; arc 12 -> 12 d, rms 0.018", a 39.92 AU e 0.147 i 25.80 deg
  listed only: 4 HSC exposures (2018-12-31 .. 2018-12-31, ids in the output) -> SMOKA (free account): orbitsift.archives.smoka.request(...) writes the mail body; once the frames are in the SMOKA folder, extend reduces them
  listed only: 15 INT/WFC exposures (2007-10-08 .. 2009-08-22, ids in the output) -> ING archive (CASU): orbitsift.archives.ing.request(...) prepares the request; submitting it needs an e-mail address, the data link comes by mail
verdict no_new_nights
wrote OS0001_extend.json
```

Three minutes, almost all of it SSOIS. For a 12-day arc the clone cloud is enormous: SSOIS lists 503 exposures on
other nights, but on only 4 of them is the cloud smaller than `--max-ext` (600"), too few to stack, so nothing is
measured and leave-one-night-out has no new night to test. HSC and ING exposures are listed with what to do (`smoka.request`
writes the mail to SMOKA; ING needs a request by e-mail). Such an arc needs more nights first: a second season in
the catalogue (`precover`), or the same night's other exposures (`forced`). With an arc of a few weeks the cloud is
small enough: the offline benchmark below starts from 27 days.


## 3. A report file

```bash
orbitsift export-ades OS0001_extend.json -o OS0001_extend.psv --submitter "J. Smith" --observers "A. Observer"
```

The file holds the new points only (add them to the arc's own PSV to report both): one block per instrument and station with its
MPC station (DECam W84, MegaCam 568 before 2022-10-04 and T14 from then, HSC T09, OmegaCAM 309, GPC1 F51, ...), mid-exposure times, astCat Gaia3 and band G
(the cutouts are calibrated on Gaia DR3 stars). A point is left out, with a warning, if its second forced pass failed,
if its night failed leave-one-night-out, or if its instrument has no station in `ades.ARCHIVAL`. Points whose static
test did not run and a verdict other than `consistent` are warned about, not dropped: look at them before submitting.

## How a night is accepted

Each iteration draws orbit clones (ranging for arcs under 300 days; `--cloud both` adds draws from the fit
covariance, which keeps the object inside the cloud when a few-night arc is extrapolated by years), asks SSOIS which
exposures may hold them, and cuts the CCDs where they fall. The cutouts are stacked along every clone; the same stack
along 96 control tracks, the whole cloud shifted by 60-180", gives the noise of that sky, and the best clone must beat
max(95th percentile, 1.5 x 90th percentile) of the controls and every single control. A control at or above the best
clone is first measured like a point (below) and dropped if it is a static source or not point-like (a star, a
satellite trail); the log names each dropped control. On that track each exposure gets a PSF fit: a point is
kept at S/N >= 5 if it is point-like (width ratio 0.5-1.6 at S/N 4-6, 0.7-1.5 above), its magnitude agrees with the
others within 1 mag and nothing is at that sky position on other nights. The refit shrinks the cloud and the next
iteration reaches farther dates. At the end a second forced pass at the final orbit must find every point again, and
every new night is measured once more at an orbit fitted without it (`--no-loo` skips this, and then the verdict
cannot be `consistent`). A night counts towards the two required only if its static test ran: with no frame of
another night at that position the point is kept but marked `static: untested`. `consistent` means the images agree
with the orbit; how often a false link reaches it has not been measured yet.

Short-arc uncertainties are optimistic far from the arc: years away the object can be 10-100 formal sigmas from the
nominal prediction. Forced photometry at the nominal position then finds nothing where a stack along the whole cloud
succeeds. That is why `extend` searches the cloud, and why its own controls matter: a cloud of a few arcminutes holds
many faint sources, and only the comparison with the shifted tracks says whether the best one is special.

The offline benchmark ([VALIDATION.md](VALIDATION.md), section 9) starts from a 27-day arc of the Centaur 2015 BH518
and adds 10 nights (none false), growing the arc to 1067 days; leave one night out passes 7 of them and finds the other
3 on masked positions.
