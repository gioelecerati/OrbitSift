# orbitsift-satellites

OrbitSift plugin for objects bound to a giant planet (irregular satellites of Jupiter, Saturn, Uranus, Neptune).
Two commands; REBOUND and the JPL DE440s kernel are needed only here, not by the core.

```bash
pip install ./plugins/satellites        # next to orbitsift
orbitsift plugins                        # satfit, satmoons: ok
```

## `orbitsift satfit OBS --planet NAME`

Fits the rows of one object (ADES PSV or MPC 80-column) as a body bound to the planet:

- model: the Sun and the eight planetary system barycentres from DE440s as massive bodies, the object a test particle,
  REBOUND IAS15; light time and the observer's topocentre;
- search: a grid of distance and radial velocity at the season with most rows, kept only where the state is bound to
  the planet inside `--hill-max` Hill radii (default 1); least squares from the `--starts` best grid states (default 25)
  adding the other seasons one at a time, nearest first (the grid is remade from the busiest 20 days of the seed
  season, and the seasons shorter than 20 days are no longer fitted on their own, if no start reaches a fit). Seasons of two nights
  a few days apart can leave it without a fit (`no_fit`): in a synthetic test, three nights a season over two years
  converge, two do not;
- result (`satfit.json`): state and covariance at the seed epoch, rms (RA, Dec, max), chi2/dof with 0.2" errors,
  residuals, planetocentric osculating elements (ecliptic J2000; a, e, i, node, peri, M, period, peri/apocentre),
  how many starts reached the same orbit (`n_same` of `n_starts`), and the binding over the arc (planetocentric energy
  always negative, distance from the planet as a fraction of the Hill radius). Verdict `bound_fit`, `not_bound` or
  `no_fit`.
- `--ephem TIMES --ephem-site CODE`: RA/Dec at the UTC times of a file (ISO or MJD, one per line) with 1-sigma from 300
  covariance clones, written as `<output>.ephem.csv` (columns `utc, mjd, ra, dec, sigma_ra, sigma_dec, site`), the
  format `orbitsift blindcheck --compare` reads.

The kernel is `--kernel`, else `<cache>/de440s.bsp`, else astropy's cached copy, else it is downloaded once (32 MB).

## `orbitsift satmoons OBS --planet NAME`

The known moons of the planet near the rows: the moons are listed by JPL Horizons (numbered and provisional ids), and
each one's position is asked at the times and sites of the middle row of every season (`--per-season N` rows); the
separations are computed locally, so Horizons receives times and observatory codes, never the object's positions.
`within`: moons within `--radius` arcsec (default 600) of every checked row (an identification to look at);
`near_some`: within it at one row at least (a coincidence unless it repeats). One request per moon and site, spaced
by OrbitSift's network settings, with the contact of `[net] contact` in the User-Agent.

## Checked on

Two objects near Jupiter with multi-year MPC arcs: the fits agree with Find_Orb started from the same state (a within
0.01%, e and i to the third decimal, rms 0.26-0.31"), both bound, 0.2-0.6 Hill radii.
The test (`tests/test_satellites.py`) fits a synthetic retrograde moon of Saturn with planets on exact two-body orbits,
offline in about a second.
