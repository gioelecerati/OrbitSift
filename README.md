# OrbitSift

OrbitSift finds distant, slow-moving Solar System objects (trans-Neptunian objects, Neptune Trojans,
Centaurs) in public archival data: the NOIRLab Source Catalog DR2 (NSC DR2) and archival DECam images.
It links single-night detections across nights with an exact parallax model, removes the chance
alignments, fits barycentric orbits, searches the catalogue and the image archive for more detections,
tests Neptune-Trojan candidates with an N-body integration, and writes observation reports in the MPC's
ADES format.

**Why it matters.** More than a decade of public DECam data contains distant objects that no survey has
reported: they were caught on a few scattered nights by programmes looking for something else. Finding
them needs no telescope time and no account, only care: most multi-night "movers" in a catalogue are
chance alignments. OrbitSift runs on a laptop against free public services, and every stage has a
measurable, testable rule.

```
$ orbitsift run --tile 18.5 -7.5 --ident --outdir quick
018-08: 7324 detections, 41 nights -> 2 links (>= 5 nights: 1) in 1.8 s
 #  nights  dist   rms"   V     RA        Dec      result
 0      5     37  0.015  21.2    18.5131  -7.5864  SURVIVES  known nearby: 523735 (2014 QX441) (75"), ...
 1      4     37  0.514  20.5    18.4982  -7.9930  veto miss,crtrail
1 of 2 links survive
```

One public tile, 28,681 single-night catalogue objects, two candidate links: the chance alignment is
vetoed, and the real mover is the known TNO 2014 QX441, found blind on its 5 nights in 2018.

## What it has found

The author's own archival search with this method found previously undesignated candidates among
trans-Neptunian objects, L4 Neptune Trojans (librating in N-body integrations of their orbit
clones), Centaurs, and detached and resonant objects, including plutinos. Counts, evidence classes
and orbits are given in the survey paper (G. Cerati, in preparation), which is the reference for
the results.

These are candidates, pending MPC review. Positions will be public once the MPC has designated
them.

## Validation

Every number here comes from runs that can be repeated with this package and public data.

- **Known TNOs:** 48 of 49 *linkable* known TNOs (>= 4 catalogue nights in a tile) in the searched
  fields (a run over 7755 tiles) were recovered blind; in a 14-tile test, 7/7 known-TNO links passed the vetoes and 0 of 408
  unmatched links did.
- **Orbits from archival data alone:** 2011 MV11, found again in NSC DR2 by precovery:

  | | a (AU) | e | i (deg) |
  |---|---|---|---|
  | OrbitSift | 60.4 | 0.389 | 14.5 |
  | JPL | 60.5 | 0.391 | 14.5 |

- **A Centaur:** the known Centaur (721847) 2004 LR31 is recovered from a 4-night link plus catalogue
  precovery, with an orbit that matches its catalogued one.
- **Quickstart:** the tile above re-finds 2014 QX441 (5 nights, rms 0.015"); `precover` then finds its
  2017 detections 0.03" from the JPL position; `forced` re-measures its catalogue detections on the
  DECam images to 0.028" rms.
- **Kepler test:** all 29 six-night chance links of a distant-planet search (300-1500 AU) were rejected
  (only hyperbolic orbits fit them); synthetic injections at 300-1500 AU were recovered 592 of 593 to
  V = 23.5.
- **Neptune Trojans:** the known L4 Trojans 2005 TN53, 2001 QR322 and 2006 RJ103 librate in 21 of 21
  clones over 100 kyr, centres 59.1 / 67.0 / 60.4 deg, amplitudes 9.5 / 31.0 / 6.6 deg
  (`examples/trojan_libration.py --all`; planets from JPL DE440s).
- **Offline tests** (`pytest`): orbit round trips at 30-150 AU, injected TNOs found by the linker,
  chance links rejected, ADES format, the machine interface on cached real data.
  `pytest -m network` checks a 2011 MV11 fit against JPL.

**Speed.** `python benchmarks/run.py` times the pipeline offline on cached NSC DR2 data and checks
every output bit for bit against golden files. Against the original implementation, with the optional
native kernels: orbit fit 18.8x faster (0.25 s), 1000 orbit samples 18x (0.6 s), linking a tile
4.6-6.2x (0.9 s for the quickstart tile, 2.1 s for a 57-night tile). Outputs are identical with and
without the kernels.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/gioelecerati/orbitsift.git
cd orbitsift
python -m venv .venv && . .venv/bin/activate
pip install -e .                 # core: numpy, scipy, astropy
pip install -e ".[plots]"        # + matplotlib, for stamp montages and libration plots
pip install ./native             # optional compiled kernels (needs Rust), same results, faster;
                                 # or a prebuilt wheel from the 'native wheels' workflow: pip install orbitsift_native-*.whl
pip install -e ".[mcp]"          # optional MCP server for agents: orbitsift-mcp
```

Downloads are cached in the platform cache directory (`~/Library/Caches/orbitsift`,
`~/.cache/orbitsift`, `%LOCALAPPDATA%\orbitsift\Cache`), or in `--cache-dir` / `$ORBITSIFT_CACHE`.
`ORBITSIFT_NATIVE=0` turns the kernels off ([native/README.md](native/README.md)).

## Five-minute quickstart

The tile of RA 18-19, Dec -8..-7, where NSC DR2 has 41 nights and 2014 QX441 was observed on 5:

```bash
orbitsift run --tile 18.5 -7.5 --ident --outdir quick                # the output above
# the surviving link as ADES (your name; observers = who took the images)
orbitsift export-ades quick/018-08_vet.json -o qx441.psv --submitter "J. Smith" --observers "A. Observer"
orbitsift fit qx441.psv --samples 500                  # barycentric orbit + uncertainty samples
orbitsift precover qx441.psv --max-tiles 8             # other nights in NSC DR2 (finds the 2017 detections)
orbitsift forced qx441.psv --start 2018-08-20 --end 2018-10-01 --plot   # forced photometry on DECam CCDs
```

Most of the time goes into the catalogue download and the static-source check (Data Lab TAP).
`examples/quickstart.py` does the catalogue part from Python; `examples/trojan_libration.py` reproduces
the Neptune-Trojan test offline.

## How it works

```mermaid
flowchart LR
  A[NSC DR2 single-night objects<br/>and DECam exposures] --> B[link<br/>exact-parallax seeds,<br/>night-by-night extension]
  B --> C[vet<br/>missing nights, cosmic rays, trails,<br/>intra-night, static, Kepler]
  C --> D[fit<br/>barycentric orbit,<br/>uncertainty samples]
  D --> E[precover<br/>catalogue search<br/>inside the orbit cloud]
  D --> F[forced<br/>archival DECam CCDs,<br/>Gaia-tied PSF fits]
  D --> G[libration<br/>N-body Trojan test]
  E --> H[export-ades<br/>file for a human to submit]
  F --> H
```

| Stage | Command | What happens |
|---|---|---|
| Fetch | `fetch` | NSC DR2 objects seen on one night only, with Gaia DR3 / Legacy Survey DR10 crossmatch, and the DECam exposure list; rate-limited, retried, cached. |
| Clean | | Shape and flag cuts; objects with a Gaia or Legacy Survey counterpart are static and dropped. |
| Link | `link` | Bernstein & Khushalani (2000) motion with exact parallax: night pairs <= 40 days apart with a detection in between seed a closed-form distance; seeds are fitted and extended night by night. 30-150 AU, >= 4 nights by default. |
| Vet | `vet` | Missing nights (deep exposures where the orbit predicts it but nothing is there), cosmic rays, satellite trails, intra-night confirmation, static sources on other nights, and a bound two-body orbit within 0.2" rms. Optional known-object lookup. |
| Orbit | `fit` | Barycentric two-body fit from any MPC site, light time, covariance; samples by statistical ranging (short arcs) or linear draws. |
| Precovery | `precover` | Exposures the orbit cloud crosses, weighted by detection probability; catalogue objects inside the cloud are refit with the arc and grown with companions. |
| Images | `forced` | Public archive CCDs that contain the prediction, one CCD at a time; Gaia-tied forced PSF photometry; static check on other nights; stamp montage. |
| Dynamics | `libration` | Sun + 4 giants N-body of the orbit clones for 100 kyr: L4 / L5 librator, escaped, or other. |
| Report | `export-ades` | ADES PSV with mid-exposure times and the right station per instrument; warnings for single-observation nights and astCat. |

Details and thresholds: [docs/method.md](docs/method.md). Settings: [docs/config.md](docs/config.md).
All commands: [docs/cli.md](docs/cli.md).

## For agents

Every command has a machine interface: `--json` (one JSON document on stdout with explicit verdicts),
stable exit codes (0 result, 1 no result / not confirmed, 2 bad input, 3 network, 4 internal),
`--dry-run` (queries, MB and time before fetching anything) and idempotent re-runs (an output made from
the same inputs is not recomputed). No prompts, and nothing is ever submitted.

```bash
$ orbitsift run --tile 18.5 -7.5 --ident --outdir quick --json | jq -c '.result.links[] | [.index, .verdict]'
[0,"known:523735 (2014 QX441)"]
[1,"vetoed:miss,crtrail"]
```

[AGENTS.md](AGENTS.md) has the rules an agent must follow (confirmation criteria, never submitting,
service limits), the workflow from a tile to a report, and the common pitfalls. `orbitsift-mcp`
serves the same commands as MCP tools.

## Plugins

Detection sources, extra vetters, CLI commands and exporters can be added as ordinary Python packages
through entry points (`orbitsift.sources`, `orbitsift.vetters`, `orbitsift.commands`,
`orbitsift.exporters`), with no plugin framework. Vetters can only add vetoes or flags. `orbitsift
plugins` lists what is installed and why a plugin did not load. API and rules:
[docs/plugins.md](docs/plugins.md); a 40-line example (CSV exporter + vetter): [examples/plugin](examples/plugin).

## Responsible use

OrbitSift **never submits anything** to the Minor Planet Center. Reporting is a human decision:

1. **Check that the object is new**: `vet --ident`, then a wide search (JPL sb_ident or the MPC) on the
   full arc. Objects with poor orbits can be degrees from their predicted place.
2. **Confirm it**: at least two new nights fitted with the arc at rms <= 0.12", consistent magnitudes,
   and the images (`forced --plot`): the source on the predicted spot each night, absent there on other
   nights.
3. **Archival data need approval**: reports from archival W84 (DECam) data need SARC approval. Contact
   the archive's SARC member before you submit.
4. **Avoid singletons**: the MPC discourages single observations per night; `export-ades` warns about
   them. Keep each row's astCat (Gaia2 for NSC DR2 positions, Gaia3 for forced ones).
5. **Write and check the file**: `export-ades` (observers = who took the images, from the FITS
   `OBSERVER` keyword or the programme PI; you are the submitter and measurer). `--validate --email
   ADDRESS` uses the MPC's validation-only endpoint.
6. **Submit it yourself**, once, through the MPC's ADES submission page
   (https://minorplanetcenter.net/submit_psv).

Be polite to the public services: OrbitSift spaces requests (1 s per host, at most 2 at a time, 1 for
JPL sb_ident) and caches everything. Keep those limits, run one process per service, and expect a large
survey to take days of wall time. Only public data are used: `forced` skips CCDs still in their
proprietary period.

## Limitations

- **Depth.** NSC DR2 single exposures reach about V = 23-23.5; fainter movers are invisible to the
  catalogue stage.
- **Cadence.** A tile needs >= 4 nights with a mover in the catalogue, 3 of them within 40 days; much of
  the sky does not have that. Four-night links are mostly chance alignments that the vetoes must
  remove; five or more nights are much more reliable.
- **Time span.** NSC DR2 stops in late 2019. Later DECam images are in the archive and `forced` uses them.
- **Data Lab load.** The TAP service is shared and is the bottleneck (20-200 s per tile, occasional
  outages).
- **Orbits.** Two-body barycentric orbits are good to ~0.1" for TNOs over a few years, less so for
  Centaurs or objects near a giant planet (`fit --backend findorb` fits with full perturbations). Short
  arcs constrain distance and inclination, not a and e.
- **Known objects.** `--ident` uses JPL's fast two-body pass (~1' a decade from the orbit epoch).
- **Non-DECam data.** NSC DR2 also has Mosaic3 and 90Prime exposures; linking and vetting assume one
  site (W84 by default), ADES export uses the right station per measurement.

## Using peer-reviewed backends

The internal orbit fitter, integrator and forced measurement are the defaults (the search makes millions
of fits). For published results, three steps can be handed to established external codes, which
OrbitSift only calls:

```bash
export ORBITSIFT_FINDORB=/path/to/fo           # or put Find_Orb's fo on PATH
orbitsift fit cand.psv --backend findorb --json                  # orbit, covariance, rejected obs, fo version
orbitsift forced cand.psv --backend findorb --json               # the confirmation refit with Find_Orb
pip install "orbitsift[rebound]"
orbitsift libration cand.psv --backend rebound --fit-backend findorb --json   # WHFast, clones from fo's covariance
pip install "orbitsift[photutils]"
orbitsift forced cand.psv --measure photutils --backend findorb --json      # positions and fluxes by photutils
```

- **Find_Orb** (`--backend findorb`): build `fo` from https://github.com/Bill-Gray/find_orb and set
  `JPL_FILENAME` (and `LINUX_JPL_FILENAME`) in `~/.find_orb/environ.dat` to a JPL DE440 file; OrbitSift
  refuses a fit made without a DE ephemeris (exit 2). It writes the observations as ADES PSV (each
  row's rmsRA/rmsDec as weights, else `[orbit] sigma`), runs `fo` in a temporary directory with your
  Find_Orb settings (outlier rejection, perturbers) and returns the usual orbit JSON with
  `backend: "findorb"` and `findorb` (version, ephemeris, perturbers, used/rejected observations, its own
  elements and sigmas at the internal epoch). The state and covariance are at Find_Orb's epoch.
  `--samples` are linear draws from its covariance. `precover` keeps the internal fitter.
- **REBOUND** (`libration --backend rebound`): the same bodies, masses, initial states and analysis as
  the internal integrator, integrated with WHFast (step ~P_Jupiter/25), 30-100x faster here.
- **photutils** (`forced --measure photutils`): every forced measurement is made by photutils
  (PSFPhotometry with a circular Gaussian PRF, LocalBackground, Background2D errors, aperture correction)
  with the WCS from astropy.wcs: target centroid and flux, and the Gaia DR3 field-star centroids that tie
  the position to Gaia; same output fields plus `backend: "photutils"` and its version. On 40 archival
  CCDs (the 5 NSC DR2 detections of 2014 QX441 and 35 other forced measurements) it agrees with the
  internal measurement to <= 0.015" (median 0.0002") and 0.90-1.06 in flux (median 1.01); on QX441 to
  <= 0.005" and 0.2-0.7% (`tests/test_photutils.py`).
- Find_Orb and REBOUND are GPL. OrbitSift (MIT) contains no code of either: `fo` runs as a separate
  program, REBOUND is an optional import. photutils (BSD-3) is an optional import too.
- Agreement on the Neptune Trojan 2005 TN53 (23 MPC observations, 2005-2007): Find_Orb and the internal
  fit differ by 0.1-0.7 sigma in every element; REBOUND and the internal integrator give the same
  libration centre and amplitude to 0.01 deg over 100 kyr (`tests/test_external.py`), and clones from
  either fit give the same libration (centre 59.1 deg, amplitude 10.0 vs 9.9 deg).

Cite them when you use them: Find_Orb, Gray 2022, ascl:2202.016; REBOUND, Rein & Liu 2012, A&A 537,
A128; WHFast, Rein & Tamayo 2015, MNRAS 452, 376; JPL DE440, Park et al. 2021, AJ 161, 105; photutils,
Bradley et al., doi:10.5281/zenodo.596036 (cite the version you used); Astropy, Astropy Collaboration
2022, ApJ 935, 167.

## Citing

If you use OrbitSift, please cite:

- the methods paper: Cerati, in preparation (reference to follow);
- the research note: Cerati 2026, RNAAS, in review;
- this repository (a `CITATION.cff` will come with the first release).

Cite the data and services you used and include their acknowledgement texts, **copying the official
wording from each provider's website**:

- **NSC DR2:** Nidever et al. 2021, AJ 161, 192 (and DR1: Nidever et al. 2018, AJ 156, 131); NSC pages
  at https://datalab.noirlab.edu.
- **Astro Data Lab:** Fitzpatrick et al. 2014, SPIE 9149; Nikutta et al. 2020, Astronomy and Computing
  33, 100411.
- **DECam and the NOIRLab Astro Data Archive:** Flaugher et al. 2015, AJ 150, 150; the DECam / CTIO and
  archive acknowledgements at https://noirlab.edu and https://astroarchive.noirlab.edu, and the
  programme(s) whose images you used (PROPID in the FITS header).
- **Gaia DR3:** Gaia Collaboration, Vallenari et al. 2023, A&A 674, A1, and the DPAC acknowledgement
  from https://www.cosmos.esa.int/gaia.
- **Legacy Surveys DR10** (static-source veto): Dey et al. 2019, AJ 157, 168; https://www.legacysurvey.org.
- **JPL** SBDB / Horizons / sb_ident: https://ssd.jpl.nasa.gov.
- **Method:** Bernstein & Khushalani 2000, AJ 120, 3323 (linking model).
- **External backends**, if used: Find_Orb (Gray 2022, ascl:2202.016), REBOUND (Rein & Liu 2012, A&A
  537, A128) with WHFast (Rein & Tamayo 2015, MNRAS 452, 376), JPL DE440 (Park et al. 2021, AJ 161, 105),
  photutils (Bradley et al., doi:10.5281/zenodo.596036).

## Development

```bash
pip install -e ".[test,plots]"
pytest                     # offline tests
pytest -m network          # tests against the live services
python benchmarks/run.py   # offline timings; every output checked bit for bit against benchmarks/golden
```

## License

MIT, see [LICENSE](LICENSE). Changes: [CHANGELOG.md](CHANGELOG.md).
