# Guide: extending a short arc

A link of a few nights within one season gives a distance and an inclination, not an orbit: the semimajor axis of the
quickstart's 2014 QX441 is anywhere between 37 and 275 AU after its 12-day arc ([one-tile guide](guide-tile.md)).
`extend` looks for the object in other archives along the whole clone cloud and grows the arc. The commands below
run in the directory of the one-tile guide; their outputs are pending (see below).

## 1. What would it search?

```bash
orbitsift extend qx441.psv --dry-run
```

(Output pending: this command could not be run on 10 November 2026 because the services were down. Until it is, treat it as untested.)

Only the clones' orbital elements are sent to CADC SSOIS, never the observations.

## 2. Search, and leave each new night out once

```bash
orbitsift extend qx441.psv --loo
```

(Output pending: this command could not be run on 10 November 2026 because the services were down. Until it is, treat it as untested.)

## How a night is accepted

Each iteration draws orbit clones (ranging for arcs under 300 days; `--cloud both` adds draws from the fit
covariance, which keeps the object inside the cloud when a few-night arc is extrapolated by years), asks SSOIS which
exposures may hold them, and cuts the CCDs where they fall. The cutouts are stacked along every clone; the same stack
along 96 control tracks, the whole cloud shifted by 60-180", gives the noise of that sky, and the best clone must beat
max(95th percentile, 1.5 x 90th percentile) of the controls. On that track each exposure gets a PSF fit: a point is
kept at S/N >= 5 if it is point-like (width ratio 0.5-1.6 at S/N 4-6, 0.7-1.5 above), its magnitude agrees with the
others within 1 mag and nothing is at that sky position on other nights. The refit shrinks the cloud and the next
iteration reaches farther dates. At the end a second forced pass at the final orbit must find every point again, and
with `--loo` every new night is measured once more at an orbit fitted without it.

Short-arc uncertainties are optimistic far from the arc: years away the object can be 10-100 formal sigmas from the
nominal prediction. Forced photometry at the nominal position then finds nothing where a stack along the whole cloud
succeeds. That is why `extend` searches the cloud, and why its own controls matter: a cloud of a few arcminutes holds
many faint sources, and only the comparison with the shifted tracks says whether the best one is special.

The offline benchmark ([VALIDATION.md](VALIDATION.md), section 9) starts from a 27-day arc of the Centaur 2015 BH518
and adds 7 nights (none false), growing the arc to 1217 days; `--loo` passes 6 of them and finds the seventh on a
masked position.
