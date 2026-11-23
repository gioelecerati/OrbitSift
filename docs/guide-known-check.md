# Guide: the known-object check at the designated objects' own dates

The usual known-object check asks "is a designated object near my positions?": a cone (sb_ident, SkyBoT) at the dates
of your own observations. It misses designated objects whose own arcs are days to weeks long. Their one-opposition
orbits, extrapolated to your years, are off by far more than any cone: in the survey this check comes from, such
objects were returned by sb_ident 200-4300" from the searched position (inside JPL's own stated error) and thrown away
by a 180" acceptance rule. `known-check` asks the question the other way round, where the designated object's orbit is
good: at the dates it was observed.

## What it does

1. **Our orbit** (the internal fit of the whole arc) and 40 clones from its uncertainty (`orbit.sample`).
2. **Every MPC orbit**, from the MPC's bulk files: `Distant.txt` (about 9,400 orbits of distant objects, downloaded once a
   day into the cache) and, with `--mpcorb`, `MPCORB.DAT.gz`; every orbit with aphelion Q >= 5 AU is kept, and for each
   object only those with q <= 2 r and Q >= r / 2 at our distance r (no cut by rate of motion). Each orbit is placed
   where its own elements put it, at the first, middle and last date of its own observed arc (from the file's arc and
   last-date columns), and propagated locally (two-body, barycentric).
3. **The screen** (`known.screen_epochs`, one vectorised pass over all orbits):
   - A, the decisive direction: our orbit at *their* three dates against their orbit there,
     chi = separation / (rms of our clones there + 0.01 deg) < 5 at all three;
   - B, the classic direction: their orbit within 0.3 deg of our first, middle and last row;
   - C, the plane: orbit poles within 1 deg and an A separation under 5 deg.
   - B2 (`known.screen_rows`), their orbit at *our* row dates for every orbit, not only those A or C found near: the 15
     nearest multi-opposition orbits within 0.5 deg, the 15 nearest one-opposition orbits within 15 deg, and the 15
     one-opposition orbits within 15 deg whose pole is closest to ours. Pairs of both screens are joined. Without B2 a
     short arc of ours, extrapolated degrees away at their dates, never reached B (survey, 23 Nov 2026: 2015 KJ176,
     (523643) 2010 TY53, 2014 WB626, 2025 MD399 and others were missed that way).
4. **Local linkage** (`known.link`, nothing downloaded): our rows plus 5 positions of their orbit inside their arc, one
   free two-body fit from our orbit, 20 clones and their orbit; linkable if rms < 2" and every row < 5".
5. **The decision** (`known.joint`), for every pair with screen A or B, whatever the linkage says (a two-body link
   fails on long arcs that a perturbed fit joins), for B2 pairs with `--backend findorb` (with the internal two-body fit,
   only if they link), and for C-only pairs that link: their published astrometry from MPC
   get-obs (by designation), the residuals of their rows from our orbit alone, and one joint fit of both sets.

## The rule

| Check | Rule |
|---|---|
| match, strict | the joint fit uses >= 90% of the rows, 0 < rms < 0.4", every row of both sets < 1.5" |
| match, loose | the same fit, every one of our rows < 1.5" and >= 80% of their rows < 1.5" (old discordant published rows) |
| match, robust | the fit keeps every one of our rows (< 1.5"), >= 80% of all rows and >= 80% of theirs, rms < 0.4", and >= 95% of their rows < 1.5" (Find_Orb sets old photographic rows aside: 1993 FW 147/183 used) |
| undecided | a joint fit gave no orbit (Find_Orb failed twice, or no fit), or no joint fit ran at all: verdict `undecided:<designations>` (or `undecided:no_joint_fit`), exit 1. Never read it as no match: rerun, or fit that pair another way |
| possible | internal backend only: a pair got the joint fit and fails both rules: look at it (verdict `possible:<designation>`); with `--backend findorb` such a pair is simply no match |

A fit with rms 0 is degenerate (too few rows used) and counts as a failure. The pair's `joint.rule` says which rule
matched. Every result says how many pairs were screened (`screened`), how many joint fits ran (`fits_run`) and how many
gave an orbit (`fits_converged`).

Positions only decide; magnitudes, sky motion or a similar plane are never enough. At the time of writing (15 Nov 2026),
the cone checks of the survey it comes from had missed 15 designated objects: 14 found by this check in an audit of
15 Nov 2026 and one caught the same day when a candidate was registered. The check also confirmed the 5 identifications
already known and found no others.

The catalogue cut, the forced joint fit and the loose rule follow the survey's audit of 21 Nov 2026; earlier versions
took MPCORB objects with a > 5.5 AU only and decided linkable pairs only, with the strict rule.

## Privacy

Nothing about your objects is sent anywhere. The only requests are the bulk catalogue downloads (`Distant.txt`,
`MPCORB.DAT.gz`, the MPC site list for unknown station codes) and MPC get-obs queries that carry the designation of an
already designated object, one per screened pair. The result lists what was sent (`get_obs_sent`).

## Find_Orb

The internal joint fit is two-body (barycentric): good to a few tenths of an arcsecond over a few years, worse over
decades (an object first observed 20 years before your arc can miss the 1.5" rule on two-body error alone). For a
result you report, decide with Find_Orb: `--backend findorb` makes the joint fit with Find_Orb's N-body fitter (your
`~/.find_orb/environ.dat`, a JPL DE file required; README). One pitfall: Find_Orb's default arc limit (`AUTO_ARC_LEN`
7300 days) silently leaves out rows more than 20 years from the rest of the arc; the survey raised it to 73000 in its
environ file. `external.findorb_fit` refuses an answer with rows missing, and rows Find_Orb rejects count against the
90% rule, so the pitfall shows up instead of passing silently; raise the limit in environ.dat yourself (OrbitSift never
writes Find_Orb's settings).

## Worked example

The test fixture of `tests/test_known_check.py`: 2018 GT15, a designated TNO with one opposition (10 rows over 32 days
in April-May 2018, MPC uncertainty 9), with today's MPC orbit line and its published rows; "our" object is a synthetic
arc of 12 rows on 6 nights in 2022-2024 from an orbit on the line of variations of GT15's own rows
(`tests/fixtures/known/build.py`). Today's MPC orbit of GT15, propagated to our rows, is 966-2065" from them: a cone at
our dates misses it.

```bash
orbitsift known-check syn.psv --dry-run
```

```
  fetch   mpc              Distant.txt (bulk orbits, once a day)
  fetch   mpc_get_obs      published astrometry by designation, one per screened pair (count known after linking)
would make 1 queries, download ~2 MB, take ~6-120 s; compute: orbit fit of OS0001, screen of every MPC orbit at its own dates, local linkage: seconds; nothing about the object is sent
```

```bash
orbitsift known-check syn.psv
```

```
  9371 MPC orbits; screen at their own dates: 1 pairs (A 1, B 0, C 1)
  2018 GT15: link rms 0.112", joint 22/22 rms 0.111" -> MATCH
OS0001: 9371 MPC orbits, 1 screened at their own dates, 1 linkable, matches: 2018 GT15
verdict known:2018 GT15
wrote OS0001_knowncheck.json
```

At GT15's own dates our orbit is 0.4-0.7" from its MPC orbit (our clones' spread there 1.4"; chi 0.02); its 10 rows are
0.52" (median) from our orbit alone, and the joint fit uses 22 of 22 rows at 0.111" rms (every row < 0.19"). 4.8 s in
all (download 2 MB, the screen of 9,371 orbits 0.1 s, our fit 2 s).

`<trk>_knowncheck.json`: `verdict` (`known:<designation>`, `undecided:<designations>`, `possible:<designation>`, `none_found`),
`catalogue` (files and download times), `n_orbits`, `screened`, `fits_run`, `fits_converged`, `undecided`, `matches`, `possible`, `get_obs_sent`, and per screened pair the screen values
(`A`, `B`, `C`, `chiA`, `sepA_deg`, `sigA_deg`, `sepB_deg`, `pole_deg`, `their` orbit summary), `link` and `joint`.

From Python:

```python
from orbitsift import known
C = known.mpc_orbits([known.mpc_file("Distant.txt")])
R = known.check(arc, C)            # arc: orbit.Arc of all your rows; R["matches"], R["pairs"]
```

## Limits

- It cannot see an orbit that is not published yet (an object designated after your last check): run it again after
  the MPC's Daily Orbit Updates and before any submission. Results are up to date for one day (`--force` recomputes).
- Two-body screening: fine for distant objects; objects with close planetary encounters during their arc may be
  screened out (`--backend findorb` changes the decision, not the screen).
- `Distant.txt` holds objects beyond Jupiter's orbit; Centaurs and others with a < 5.5 AU need `--mpcorb` (80 MB).
- Rows from roving or space-based stations are left out of the decisive fit.
- `identify` (SBDB at each object's own epoch, and a forward check to today) is a complementary, wider screen.
