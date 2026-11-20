# Rubin Observatory data in OrbitSift: plan and first part

Written on 20 Nov 2026. This page is a plan with one part built. **Built and tested:** public alerts through the Fink
broker as OrbitSift's standard tables, linking them, and the known-object check on the result (sections 2a, 3).
**Built against the documentation only, not tested on real data:** the adapter for Rubin Science Platform tables
(2b). **Not built:** images through the Butler (2c). **Measured on synthetic data:** how the linkers scale with Rubin's
detection density (4).

Every statement about Rubin below carries the page it comes from, read on 20 Nov 2026. "Not verified" means we found no
page that states it.

## 1. Where OrbitSift fits next to Rubin's own search

Rubin links moving objects itself, every day. Its documented configuration:

- tracklets "span 5 - 90 minutes and consist of a minimum of 2 detections"; "a valid linkage must include at least
  three tracklets, each from a different night", "all within a 14-day period", with "at least six distinct detections";
  the cycle "will repeat every 24 hours" and the results go to the MPC in ADES format
  [[ss_linking]](https://prompt-products.lsst.io/processing/moving/ss_linking.html) (Rubin's observatory code is X05);
- the linker (heliolinx: `make_tracklets`, `heliolinc`, `link_purify`) "tests each tracklet with 324 different hypotheses
  spanning heliocentric distances from 1.5 to 9.8 au", with a minimum on-sky motion of five arcseconds for a valid
  tracklet and an upper limit of 1.5 deg/day; "this range of distances encompasses all main belt asteroids and Jupiter
  Trojans" [[moving]](https://prompt-products.lsst.io/processing/moving/index.html) (page last modified 18 Jun 2026);
- each night "the closest `DIASource` within 1 arcsecond of a known solar system object's predicted position" is tied
  to that object (same page); stationary sources and sources matched to known objects or existing DiaObjects are
  removed before tracklets are built (ss_linking).

What follows from those numbers is our arithmetic, not a statement by Rubin. At opposition an object at 40 au moves
3.2"/h, so it needs more than 90 minutes for 5": no pair inside one tracklet reaches the minimum motion, and for a pair
30 minutes apart the limit is near 11 au. Rubin has reported trans-Neptunian objects to the MPC all the same (2025 MQ350,
used below, is one), so wider searches have been run; we found no public description of them (not verified).

OrbitSift does not compete with the nightly tracklet search. Its use on Rubin data is where that search does not reach:

| | Rubin's daily linking (as documented) | OrbitSift |
|---|---|---|
| distance | hypotheses at 1.5-9.8 au | 25-150 au by default, 8-35 au (`--near`), 80-3000 au (`--mode far`, `multiyear`) |
| one detection per night | no tracklet, not linked | linked: the model needs positions on >= 4 nights (>= 6 for the dense linker without a same-night pair), not pairs |
| time span | 14 days | a season (`link`), all years (`seeds` + `grow`), seeded recovery of a designated object (`recover`) |
| other archives | not its job | precovery and arc extension in NSC DR2, DECam, CFHT, VST, PS1, HSC (`precover`, `lov`, `forced`, `extend`) |
| known objects with poor orbits | tied only within 1" of the prediction | `known-check` compares at the known object's own dates and fits both sets of positions together |

The example of section 3 shows three rows of this table at once: a Rubin discovery of 2025, 9" from its predicted place
a year later, seen once a night on four nights, with no object attached in the alerts.

## 2. The four parts of the plan

All three data paths end in the same two tables, which the linkers already read:

- **rows**: one single-night detection per row, in the columns of `catalog.orphans` (id, ra, dec, mjd = exposure start
  UTC, deltamjd, ndet, one magnitude column per band, class_star, fwhm, flags, gaia, ls) plus `exposure`, `band`, `mid`
  (mid-exposure UTC), `raerr`, `decerr` ["], `magerr`, `snr`, `reliability`, `obj`; one gzipped CSV per 1-deg tile
  (cell plus 0.15 deg margin), named `<tile>.csv.gz`;
- **exposure table**: the columns of `catalog.exposures` (`exposure`, `mjd` = start UTC, `ra`, `dec`, `filter`,
  `exptime`, `depth95`, `fwhm`, `nmeas`) plus `radius` [deg]. For Rubin an "exposure" is one detector of one visit
  (name `<visit>_<detector>`, radius 0.111 deg = the circle inside a 13.6' x 13.3' sensor): chip gaps and missing
  templates are then simply places where no exposure is.

`orbitsift.rubin` writes them (`rubin.write`); `link --rows DIR [--exposures FILE]` and `seeds --rows DIR --exposures
FILE` read them. Site X05 (289.25058, 0.864981, -0.500958 in the [MPC list](https://minorplanetcenter.net/iau/lists/ObsCodes.html))
is built in: pass `--site X05`.

### 2a. Public alerts through a broker (built)

**What an alert is.** Rubin compares every visit with a template and sends one alert per source detected at 5 sigma on
the difference image (a DiaSource), "within 60 seconds of every new image"
[[data access]](https://rubinobservatory.org/for-scientists/data-products/data-access); alerts are "world public and
have no proprietary period" [[brokers]](https://rubinobservatory.org/for-scientists/data-products/alerts-and-brokers).
The first alerts went out on 24 Feb 2026, 800,000 that night
[[SLAC]](https://www6.slac.stanford.edu/news/2026-02-25-nsf-doe-vera-c-rubin-observatory-launches-real-time-discovery-machine-monitoring);
the design figures are about 10,000 alerts per visit and 7 to 10 million per night
[[key numbers]](https://rubinobservatory.org/for-scientists/rubin-101/key-numbers). An alert holds the triggering
`diaSource`, the previous sources and forced photometry of its `diaObject` (12 months), the `diaObject`, for known
objects `ssSource` and `mpc_orbits`, and three image cutouts; the current schema is 11.2
[[alert_packet]](https://github.com/lsst/alert_packet), [[alerts]](https://prompt-products.lsst.io/products/alerts/index.html).
**There is no visit or exposure table in the stream.**

**Fields used** (names of the alert schema, which brokers pass on; seen in lsst.v10_0, v11_0 and v11_1 alerts served by
Fink on 20 Nov 2026 and in the [APDB schema](https://sdm-schemas.lsst.io/apdb.html)):

| field | unit | use | state in today's alerts |
|---|---|---|---|
| `diaSourceId`, `diaObjectId` | | row id; grouping for the single-night rule | filled |
| `ssObjectId` | | set when Rubin tied the source to a known object: such rows are dropped | 0 on every row of Fink's cone search (known-object detections are served by designation, `/api/v1/sso`) |
| `visit`, `detector`, `band` | | the row's exposure; magnitude column | filled |
| `midpointMjdTai` | d, TAI | mid-exposure time; UTC = TAI - 37 s | filled |
| `exposureTime` | s | exposure start = mid - half of it | **empty**: the nominal 30 s is used (the start is then nominal, the mid-time exact) |
| `ra`, `dec`, `raErr`, `decErr` | deg | position and its errors (raErr is on the sky) | filled; median error 0.04" in the example tile |
| `x`, `y` | pixel | position on the detector: rebuilds the detector's footprint | filled |
| `psfFlux`, `psfFluxErr` | nJy | difference flux: mag = 31.4 - 2.5 log10(flux); negative rows dropped | filled; 32% of the example cone's rows are zero or negative |
| `snr`, `reliability` | | kept as columns; `--min-reliability` (default: no cut) | filled |
| `ixx`, `iyy` / `ixxPSF`, `iyyPSF` | arcsec^2 | FWHM of the source / of the PSF at the source | source moments empty on 28% of rows (the PSF's are used there) |
| `nDiaSources` (of the diaObject) | | objects with several sources on their single night get all of them | filled |
| `firstDiaSourceMjdTai` | d, TAI | first epoch of the diaObject (single-night rule) | **empty**; Fink's own `f:firstDiaSourceMjdTaiFink` is used |
| `isNegative`, `glint_trail`, `pixelFlags_bad`, `_edge`, `_saturatedCenter`, `_streakCenter`, `_crCenter`, `_nodataCenter` | | any set: row dropped | filled |

**What is kept.** Positive flux, bands g r i z y (u has no column in the standard rows), no flag from the list, no
known object attached, and a diaObject seen on one night only. The last rule is the static veto: Rubin joins detections
at one place into a diaObject, so a variable star or a bad subtraction returns under one id night after night and a
mover does not. Limits of that rule: a mover slower than the association radius per day is merged and lost (the radius
is about 1": not verified for diaObjects; at that value this concerns objects nearer than ~3000 au only within days
of a stationary point), and a fresh artefact is a single-night object too. No cut is made on `reliability`: the four
detections of 2025 MQ350 in the example have 0.80 to 0.97.

**What is missing, and what we put in its place.**

| missing | replacement | quality |
|---|---|---|
| visit / exposure table | one row per (visit, detector) that has any DiaSource in the tile (`rubin.exposures`) | below |
| detector footprint | each visit gets one linear map pixel -> sky, fitted to the offsets between sources of the same detector; every source then gives its detector's centre pixel | example tile: 15 of 16 visits have a map; its residual is 0.18" (median), 0.56" (95%); neighbouring centres come out 14.06' apart, the sensor pitch. A visit with too few sources keeps the mean position of each detector's sources (up to 0.16 deg off) |
| depth | 5 sigma from the median `psfFluxErr` of the detector (>= 10 rows) or of the visit | example tile: median 23.44, 5th to 95th percentile 23.15 to 23.87 (i, z, r) |
| seeing | median PSF FWHM from `ixxPSF`, `iyyPSF` | exact where measured; example tile median 0.82" |
| exposure time | nominal 30 s | to be read from `exposureTime` once it is filled |
| a detector with no alert in the tile | not in the table | where it looked, nothing can be said: no coverage is claimed, so no "missed night" either |
| limiting magnitude per position, templates | none | a hole in the templates looks like no coverage |

**Brokers.** All seven full-stream brokers (ALeRCE, AMPEL, ANTARES, Babamul, Fink, Lasair, Pitt-Google
[[brokers]](https://rubinobservatory.org/for-scientists/data-products/alerts-and-brokers)) carry the same packets.

| broker | what we use or would use | account | state here |
|---|---|---|---|
| Fink | `POST /api/v1/conesearch` (centre, radius <= 5 deg, first-detection dates, columns; one row per diaObject), `POST /api/v1/sources` (all sources of listed diaObjects) [[doc]](https://doc.lsst.fink-broker.org/services/api/conesearch/) | none ("without account"; "Do not abuse!" [[doc]](https://doc.lsst.fink-broker.org/services/api/diaobjectid/)); bulk: its Data Transfer service | **built** (`rubin.fink`) |
| ALeRCE | Python client with `survey="lsst"` [[doc]](https://alerce.readthedocs.io/en/latest/tutorials/multisurvey_api.html); the documented base URL is a staging one | none seen | not built; a production LSST cone search is not verified |
| ANTARES | `antares_client.search.cone_search`, `get_by_lsst_dia_object_id` [[doc]](https://nsf-noirlab.gitlab.io/csdc/antares/client/api.html); fields prefixed `lsst_diaSource_` | credentials for the stream; for searches not verified | not built |
| Rubin's own alert API | by alert id only, needs an RSP token [[doc]](https://rsp.lsst.io/guides/api/alerts.html) | RSP | not useful for a region |

Behaviour of Fink's service that the adapter depends on (measured 20 Nov 2026): a cone of 0.95 deg with 30 days of
first detections (2254 objects, the 32 columns asked for) is 0.74 MB and 4 s; a column it does not know is left out without an error, so the adapter checks that every needed column
came back; no rows is an empty line; filtering on dates needs `f:firstDiaSourceMjdTaiFink` among the columns; queries
time out after 120 s [[tips]](https://doc.lsst.fink-broker.org/services/api/tips/). We found no terms of use or
citation request for the API (not verified); the REST service is "not designed to massively download data".

**Adding a broker** is one function in `rubin.BROKERS`: `f(tile, start, stop)` returns DiaSource rows as dicts with the
Rubin field names (and `first`, the TAI MJD of the object's first source, if known). Its requests go through
`net.fetch` and name the tile cell's centre, never a target; the rest (`table`, `select`, `orphans`, `exposures`) is
shared.

**Cadence and depth so far.** The example tile has alerts on 5 nights in 30 days (16 visits in its box): 46 DiaSources
per deg2 per visit, a twentieth of the design 10,000 per 9.6-deg2 visit, and 92 single-night detections per deg2 per
night after the selection. Their i-band counts peak at 23.0-23.25. Four nights in a month is the linker's minimum:
with this cadence most tiles hold a mover on too few nights, whatever the software.

### 2b. Rubin Science Platform tables (schema level; not tested on real data)

**What exists.** DP1 (LSSTComCam, late 2024) and DP2 (LSSTCam, April 2025 to January 2026; early release 27 July 2026,
full release expected December 2026) are the releases with real data
[[releases]](https://rubinobservatory.org/for-scientists/data-products/recent-data-releases), [[DP2]](https://dp2.lsst.io/).
DP2 holds single-epoch catalogues over about 15,000 deg2. Its Solar System processing "focuses on associations between
Rubin difference image detections (`DiaSources`) and previously known small bodies" and "does not deliver a standalone
catalog of Rubin discoveries or Rubin-derived orbits" [[DP2 linking]](https://dp2.lsst.io/processing/moving/ss_linking.html).

**Data rights.** Catalogues and images of the releases are proprietary for two years: rights holders are scientists in
the US and Chile and named international contributors ([data policy](https://rubinobservatory.org/for-scientists/data-policy),
RDO-013). World-public: alert packets, what Rubin reports to the MPC, and the Prompt Products Database. OrbitSift's
author has no data rights, which is why this part stops at the schema.

**Access.** TAP at `https://data.lsst.cloud/api/tap`, from outside with a token of scope `read:tap`
[[TAP]](https://rsp.lsst.io/guides/api/tap.html). **OrbitSift does not hold or read a token and sends nothing to the
RSP.** As with SMOKA, it writes the request and reads the answer:

```bash
orbitsift rubin --tile 34.6 13.3 --start 2026-07-18 --end 2026-08-08 --adql --release dp2   # prints two ADQL queries
# run them in your RSP session (portal, notebook or pyvo), save the answers as CSV, then:
orbitsift rubin --tile 34.6 13.3 --diasource diasource.csv --detectors visitdetector.csv -o rsp
orbitsift --site X05 link --tile 34.6 13.3 --rows rsp
```

The queries select a tile box and a date range, never a target: the DiaSource columns of 2a joined with
`DiaObject.nDiaSources`, and the per-detector table.

| | DP1 (`dp1`) | DP2 (`dp2`) |
|---|---|---|
| detections | `DiaSource`, without `isNegative`, `glint_trail`, `exposureTime` | `DiaSource`, without `exposureTime` |
| object history | `DiaObject.nDiaSources` | `DiaObject.nDiaSources` |
| per-detector table | `CcdVisit` | `VisitDetector` |
| its columns used | `visitId`, `detector`, `band`, `ra`, `dec` (detector centre), `expMidptMJD`, `expTime`, `seeing`, `magLim` | the same |

Column names are checked against the schema files of [sdm_schemas](https://github.com/lsst/sdm_schemas)
(`python/lsst/sdm/schemas/dp1.yaml` version 1.3.1, `dp2.yaml` version 1.1.1; browser: [dp1](https://sdm-schemas.lsst.io/dp1.html),
[dp2](https://sdm-schemas.lsst.io/dp2.html)); a test fails if a query names a column the schema lacks. The per-detector
table replaces the guesses of 2a with measured values: centre, exposure time, seeing, 5-sigma limit. Its `expMidptMJD` is
TAI ("in MJD. TAI, accurate to 10ms" in the DP1 schema), as `midpointMjdTai` is.

Not sure, to be settled by the first run on real data:

- the TAP prefix `dp2.` (the schema's name is `dp2`; the documentation's example uses `dp1.`);
- that `DiaObject.nDiaSources` counts every source of the object in the release. The adapter drops an object with more
  sources than rows in the queried period (its history is hidden); without that column the single-night rule sees the
  queried period only;
- how the released DiaSource tables treat known objects (`ssObjectId`), and whether the difference-image sources of a
  data release are as complete for faint slow movers as the alerts;
- the size of a TAP answer for a tile-season (the synchronous endpoint times out in under a minute; an asynchronous job
  is the likely way).

The `Source` table (all sources of the visit images, not the difference) is not used: it holds every star and galaxy,
has no time column of its own, and would need a static-source veto against the coadd `Object` table. It is the route
to movers that difference imaging loses (objects inside the template's epoch range); it is not planned before the
DiaSource route is validated.

### 2c. Images in a Butler repository (not built)

What the documentation gives [[DP1 visit images]](https://dp1.lsst.io/products/images/visit_image.html),
[[DP2]](https://dp2.lsst.io/products/images/visit_image.html), [[tutorial]](https://dp1.lsst.io/tutorials/notebook/202/notebook-202-2.html):

- dataset types `visit_image` and `difference_image`, dimensions {band, instrument, day_obs, detector, physical_filter,
  visit}; `template_coadd` by {band, skymap, tract, patch}; the per-visit catalogues `source` and `dia_source` as
  Parquet; `visit_summary` (per detector: PSF, photometric calibration, full WCS), `visit_table`, `visit_detector_table`;
- pixels in nJy with a variance plane in nJy^2, so a magnitude needs no zero point: 31.4 - 2.5 log10(flux);
- accessors of a DP1 `ExposureF`: `getWcs()`, `getPsf()`, `getPhotoCalib()`, `getMask().getMaskPlaneDict()`,
  `getVariance()`, `getInfo().getVisitInfo()` (`getDate()`, `getExposureTime()`); mask planes include BAD, SAT, CR,
  EDGE, NO_DATA, INTRP, SUSPECT, STREAK, DETECTED [[mask planes]](https://dp1.lsst.io/products/images/visit_image_mask_planes.html);
- DP2 visit images come with the full release and in a new format (`lsst.images`, installable without the whole stack)
  [[format]](https://dp2.lsst.io/products/images/new_lsst_image_format.html). Dataset names older than these (`calexp`)
  are not in the current documentation.

The plan, in order of value:

1. **Catalogues from the Butler first.** `dia_source` and `visit_detector_table` are the tables of 2b as files: read
   them with the Butler and pass them to `rubin.table` / `rubin.ccdvisits`. No pixel work.
2. **Forced photometry on visit and difference images** for `forced`, `extend` and `lov --verify`: an archive connector
   (`orbitsift.archives`) that lists the (visit, detector) holding a predicted position from the per-detector table and
   returns a cutout with WCS, PSF width, variance and a bad-pixel mask. It runs on local files: nothing leaves the
   machine. This is where OrbitSift adds most to Rubin data (single 3-sigma points along a known orbit).
3. **`extract` on a visit image**, for images without a pipeline catalogue: `extract.detect` already takes a pixel array
   and a bad-pixel mask; a reader supplies them (mask = BAD, SAT, CR, EDGE, NO_DATA, STREAK, SUSPECT; keep DETECTED),
   the WCS and the mid-exposure time. Today `extract.extract` reads DECam Community Pipeline files only (TPV header,
   `MAGZERO`, DQ codes).

The Butler and `lsst.images` stay optional imports, as REBOUND and photutils are. Nothing of this is written.

### 2d. Scaling

Section 4.

## 3. What works today

```bash
orbitsift rubin --tile 329.5 -12.5 --start 2026-06-20 --end 2026-07-20 -o rubin    # alerts -> rubin/329-13.csv.gz, rubin/exposures.csv
orbitsift --site X05 link --tile 329.5 -12.5 --rows rubin -o links.json           # the default linker on those rows
orbitsift export-ades links.json --links 0 -o link0.psv --submitter "YOUR NAME" --observers "Rubin Observatory"   # no network
orbitsift fit link0.psv
orbitsift known-check link0.psv
```

```
329-13 (fink): 1245 DiaSources in the tile box, 778 single-night detections on 5 nights, 227 detector exposures -> rubin/329-13.csv.gz, rubin/exposures.csv (site X05)
329-13: 778 detections, 5 nights -> 1 links (>= 5 nights: 0) in 0.4 s
OS0001: 9375 MPC orbits, 5 screened at their own dates, 1 linkable, matches: 2025 MQ350
verdict known:2025 MQ350
```

Run from an empty cache on 20 Nov 2026: 10 s, four requests (Fink cone, Fink sources, MPC `Distant.txt`, MPC get-obs
for `2025 MQ350`). The tile's only link is 4 nights (26 Jun, 7, 11 and 14 Jul 2026; i = 22.7-22.9; rms 0.018"). The
known-object check screens 5 MPC orbits at their own dates, links one, and the joint fit of the 4 alert rows with the
27 rows Rubin published for 2025 MQ350 in 2025 uses 31 of 31 rows at 0.19" rms (ours within 0.08", theirs within
0.55"). The object: a 39.2 au, e 0.29, i 14.5 deg, 74-day arc, one opposition. The alerts have it 8.1" east and 3.6"
north of where its MPC orbit predicts, on all four nights, which is why Rubin's 1" association left the four detections
without an object.
`examples/rubin_known_tno.py` does the same from Python; `tests/test_rubin.py` does it offline on the recorded answers.

What each new piece does:

| piece | what it does |
|---|---|
| `orbitsift rubin` | (a) alerts of a tile from a broker, (b) `--adql`: the RSP queries as text, (b) `--diasource [--detectors]`: saved RSP tables; writes the rows and the exposure table. `--known` keeps rows Rubin tied to a known object, `--min-reliability` cuts on the real/bogus score |
| `link --rows PATH [--exposures FILE]` | the default linker (and `--mode mid`, `far`, `multiyear`) on a local table instead of NSC DR2; `--mode dense` with `--exposures`: rows are matched to their detector by name and the footprint radius comes from the table |
| `export-ades LINKS --links K` | for links of a local table: the rows themselves as ADES, no query (`--astcat`, default Gaia3) |
| `orbitsift.rubin` | `alerts`, `table`, `select`, `orphans`, `exposures`, `write`; `adql`, `ccdvisits`; `BROKERS` |

What does not work on these rows, and why:

- **`vet` refuses them.** Its tests are calibrated on NSC DR2 (missing nights with DECam's field radius, FWHM ratios of
  DECam cosmic rays, static check against NSC objects). The dense linker's own evidence counters (`found` / `expn`,
  `intra_n` / `intra_c`) do run on Rubin tables. No false-link rate has been measured on Rubin data in this
  repository: run controls (shifted or rotated nights) before believing a link, and read AGENTS.md.
- **`export-ades` exports no link by default** (nothing is vetted): name the links. One detection per night is what the
  MPC discourages; `export-ades` warns.
- **astCat.** `Gaia3` is our assumption for Rubin positions (the page of the visit images does not name the reference
  catalogue: not verified). Check the processing notes of your data and pass `--astcat`.
- **Multi-year linking** (`seeds`, `grow`) reads these files but is not tried on them: `seeds` applies NSC's shape cut
  (FWHM 0.7-3.0", which drops a quarter of the example tile's rows, taken in 0.6-0.7" seeing) and matches rows to
  exposures by time alone (all detectors of a visit share one time); `grow` builds its Earth table for 2012-2020 and
  has CTIO's topocentre in the kernel (10 km from Cerro Pachon: 0.5 mas at 30 au, harmless). Public alerts span nine
  months so far, so there is nothing multi-year to link yet.
- RA 0/360: a tile at the wrap is not handled by the RSP query text.

### What leaves the machine

| command | what is sent | class |
|---|---|---|
| `rubin --tile` (broker) | Fink: a cone of 0.95 deg at the centre of the tile's 1-deg cell with the dates; then the public diaObject ids of that cell's single-night objects with several sources (100 per request) | C |
| `rubin --adql`, `rubin --diasource` | nothing (the user runs the RSP queries in their own session) | D |
| `link --rows`, `export-ades` on its links | nothing | D |
| `known-check` | MPC bulk orbit file; get-obs by the designation of known objects that link | D |

The cone is the same for any target in the cell, and the id list is every such object of the cell, whether or not it
is part of a link. Both requests are on the strict-mode allowlist, carry the contact of `[net] contact` and are in the
request log. Follow-up of an undesignated link (`extend` with SSOIS, cutouts, `--ident`) keeps the per-run flags of
[config.md](config.md#what-leaves-the-machine).

## 4. Scaling to Rubin's density

**The size of the problem.** At the design rate a visit gives about 10,000 DiaSources over 9.6 deg2 (1,000 per deg2)
and a night about 700 visits, so 7 million detections; a field gets the fiducial 800 visits in ten years
[[key numbers]](https://rubinobservatory.org/for-scientists/rubin-101/key-numbers), about 80 a year, mostly in pairs:
about 40 nights a year. OrbitSift works tile by tile (a 1-deg cell with its margin, 1.69 deg2). One tile-season at the
design rate is 80 visits x 1,700 rows = 135,000 DiaSources, of which the selection of 2a keeps 62% in the example tile.
Rubin's 18,000 deg2 are 18,000 tiles that do not depend on each other, and a night is only ever read tile by tile: the
blocking exists. What had to be measured is the cost of one tile against density and number of nights.

**Measured** with `benchmarks/rubin_scaling.py` on synthetic tiles: uniform random detections at the given density
per visit, 20 injected movers at 30-80 au each seen in a visit with probability 0.9, one or two visits per night that
cover the tile. The junk has no structure (no trails, ghosts or star residuals) and the movers follow the linker's own
motion model, so the times are lower bounds for a real tile and the recall says only that nothing broke. Machine: one
thread of an Intel i7-11800H laptop that was busy with other work (20 Nov 2026; native kernels; link time only, no
reading). Each case had 600 s and 3 GB.

10 nights in 40 days (rows in brackets):

| detections per deg2 per visit | dense linker, 2 visits a night | dense linker, 1 visit a night | default linker, 2 visits | default linker, 1 visit |
|---|---|---|---|---|
| 30 | 2.1 s (1,364) | 0.09 s (678) | 122 s | 24 s |
| 100 | 2.0 s (3,726) | 0.12 s (1,836) | 162 s | 28 s |
| 300 | 2.3 s (10,393) | 0.62 s (5,206) | over 600 s | 176 s, 2 links of junk |
| 1,000 (design) | 2.1 s (33,966) | 12 s (16,997) | not run | over 600 s |
| 3,000 | 3.3 s (101,420), 6 links of junk | 271 s (50,731) | not run | not run |
| 10,000 | 66 s (337,753), 320 links of junk | over 600 s | not run | not run |

40 nights in 180 days (a season at Rubin's cadence):

| detections per deg2 per visit | dense linker, 2 visits a night | dense linker, 1 visit a night | default linker |
|---|---|---|---|
| 30 | 77 s (5,429) | 2.0 s (2,731) | over 600 s with 1 or 2 visits |
| 100 | 51 s (14,717) | 2.4 s (7,378) | not run |
| 300 | 57 s (41,546) | 4.2 s (20,799) | not run |
| 1,000 (design) | 54 s (135,639), 2 links of junk | 35 s (67,790) | not run |

All 20 movers were linked in every finished case but one (dense, 1 visit, 30 per deg2, 10 nights: 18; not looked
into). Peak memory stayed between 85 and 251 MB. For scale: on the Apple-silicon laptop this was written on, with all
its threads, the two lowest densities of the first table ran 5 times (default linker) to 30 times (dense linker) faster.

**What the numbers say.**

1. With a pair every night, the dense linker does not feel the density up to three times the design rate: 2 to 3 s
   per 40-day window. The time is the 20 real movers, not the junk, because a row without a same-night partner is
   never an anchor there. At ten times the design rate uniform junk alone makes 320 links: such tiles need what NSC's
   crowded tiles need (the exposure cap and clump mask of `dense`, a reliability cut), before linking.
2. With one detection a night, which is the case OrbitSift is for, every row is an anchor and the cost goes between
   the square and the cube of the density (0.6 s, 12 s, 271 s at 300, 1,000, 3,000). The design rate is still 12 s
   for a 40-day window and 35 s for a season.
3. Over a season with pairs the time is 2.5 to 4 s per real mover whatever the junk (51-77 s for 20 movers): each of a
   mover's ~70 detections is an anchor that grows the same link again.
4. The default linker is not the tool at this cadence: over 600 s for 40 nights at the lowest density. It stays what it
   is for: sparse tiles, few nights, the far and multi-year modes.
5. Memory is no limit per tile. The limit is the text: `rubin.table`, `orphans`, `exposures`, `catalog.detections` and
   `write` take 2.4 s and 380 MB for 99,040 DiaSource rows (measured on the Mac), 3.8 kB per row as dictionaries of
   strings.

**The whole sky**, with these numbers (one busy laptop thread; real tiles cost more): at the design rate, a 40-day
window of 18,000 tiles is 10 CPU-hours with pairs and 60 with single detections; a season is 270 and 175 CPU-hours.
At today's alert rate (46 per deg2 per visit) it is seconds per tile. Linking is not what stands between OrbitSift and
the full survey; the input is.

**What has to change**, in this order:

1. **Bulk input.** Two REST requests per tile and date range are fine for a region and wrong for the sky (36,000
   requests per pass, on a service that says "Do not abuse!"). The rows must come from a bulk transfer, a stream, an
   asynchronous TAP job or Butler files, and `rubin.table` already takes rows from anywhere. Missing: a tiler that
   appends each night's rows to the tile files (today `rubin.write` rewrites a tile's file whole and merges the exposure
   table by name).
2. **Columnar tables** in place of CSV text and dictionaries of strings (the growth catalogue's `.npz` is the model):
   at 3.8 kB per row a region of 100 tile-seasons at the design rate does not fit in memory, and `multiyear.run` loads
   every tile it needs at once.
3. **Anchors of an object already linked** should not grow it again (item 3 above): skip rows that are members of a
   kept link. Same links, a season's cost back near the 40-day cost.
4. **The single-detection case at high density** needs fewer anchors: a cut on `reliability` and magnitude before
   pairing, and the exposure cap and clump mask adapted from DECam exposures to single detectors. None of this is tuned
   on Rubin data yet.
5. **Multi-season linking** on these rows: `seeds` with the table's own shape cut and the row-to-detector match by
   name, `grow` with an Earth table that reaches the survey's years (section 3).
6. **Controls at Rubin's cadence**, then vetting rules: with 40 nights a season the chance-link rates of the NSC
   validation do not carry over, in either direction.

## 5. What remains

For the image path (2c): everything; in the order given there. It needs a machine with a Butler repository, which the
author does not have.

For validation on real RSP tables (2b), by someone with data rights:

1. Run the two queries of `rubin --adql` for one tile-season of DP2; report the prefix that works, the row counts, the
   time, and whether the synchronous endpoint is enough.
2. Convert with `rubin --diasource --detectors`; compare the per-detector table with `rubin.exposures` rebuilt from the
   same rows (centres, depth, seeing): that measures the reconstruction of 2a against the truth.
3. Link a tile holding designated TNOs observed in the DP2 period and run `known-check`: recall on known objects, with
   and without the rows Rubin tied to them (`--known`).
4. Run shifted-night controls on the same tiles: the false-link rate per deg2 by number of nights.
5. Compare alert rows and release rows of the same visits (completeness of each for faint detections).

For the alert path (2a): a vetting stage for these rows (controls first); `seeds` and `grow` on them (the shape cut, the
row-to-detector match by name, the Earth table's span); a second broker; bulk transfer for regions of thousands of
tiles (Fink's Data Transfer or a Kafka stream need a registration, which is the user's to make); known-object rows by
designation (Fink `/api/v1/sso`) for `recover`.
