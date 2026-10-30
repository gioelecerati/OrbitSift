# orbitsift

Find slow moving Solar System objects (trans-Neptunian objects, Neptune Trojans, distant planets) in
the public **NOIRLab Source Catalog DR2** (NSC DR2) and in **archival DECam images**, then check
them, fit their orbits and write observation reports in the MPC's ADES format.

NSC DR2 contains every public DECam exposure up to late 2019, merged into objects. A distant mover
leaves one *single-night* object per night. orbitsift links those across nights with an exact
parallax model, removes the chance alignments and artefacts, fits barycentric orbits, searches the
catalogue and the image archive for more detections, and tests Neptune-Trojan candidates with an
N-body integration.

Everything runs on a laptop against public web services (Astro Data Lab TAP, the NOIRLab Astro Data
Archive, Gaia, JPL). No account is needed.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/gioelecerati/orbitsift.git
cd orbitsift
python -m venv .venv && . .venv/bin/activate
pip install -e ".[plots]"          # 'plots' adds matplotlib for stamp montages; omit if not needed
orbitsift --help
```

Dependencies: numpy, scipy, astropy (and tomli on Python 3.10). Downloads are cached in the platform
cache directory (`~/Library/Caches/orbitsift`, `~/.cache/orbitsift`, `%LOCALAPPDATA%\orbitsift\Cache`),
or in `--cache-dir` / `$ORBITSIFT_CACHE`.

Optional, for speed: `pip install ./native` (needs a Rust toolchain) builds compiled kernels for orbit
propagation, fits, linking and catalogue parsing; results are the same as without them, 2-17x faster
(see [native/README.md](native/README.md)).

## Five-minute quickstart

One 1x1 degree tile (RA 18-19, Dec -8..-7) where NSC DR2 has 41 nights and the known TNO 2014 QX441
was observed on 5 of them:

```bash
orbitsift run --tile 18.5 -7.5 --ident --outdir quick
```

```
018-08: 7324 detections, 41 nights -> 2 links (>= 5 nights: 1) in 3.2 s
 #  nights  dist   rms"   V     RA        Dec      result
 0      5     37  0.015  21.2    18.5131  -7.5864  SURVIVES  known nearby: 523735 (2014 QX441) (75"), ...
 1      4     37  0.514  20.5    18.4982  -7.9930  veto miss,crtrail
1 of 2 links survive
```

Most of the time goes into the catalogue download and the per-detection static check (Data Lab TAP).
Then, with a surviving link:

```bash
# observations of the surviving link as ADES (your name; observers = who took the images)
orbitsift export-ades quick/018-08_vet.json -o qx441.psv --submitter "J. Smith" --observers "A. Observer"
orbitsift fit qx441.psv --samples 500                  # barycentric orbit + uncertainty samples
orbitsift precover qx441.psv --max-tiles 8             # other nights in NSC DR2 (finds the 2017 detections)
orbitsift forced qx441.psv --start 2018-08-20 --end 2018-10-01 --plot   # forced photometry on DECam CCDs
```

`examples/quickstart.py` does the catalogue part from Python; `examples/trojan_libration.py`
reproduces the Neptune-Trojan test offline.

## How it works

| Stage | Command | Module | What happens |
|---|---|---|---|
| Fetch | `fetch` | `catalog` | NSC DR2 objects of the tile seen on one night only, with Gaia DR3 / Legacy Survey DR10 crossmatch, and the DECam exposure list. TAP queries are rate-limited, retried with backoff, and cached. |
| Clean | | `catalog` | Shape and flag cuts (FWHM 0.7-3", flags < 4); objects with a Gaia or Legacy Survey counterpart are static and dropped. |
| Link | `link` | `link` | Bernstein & Khushalani (2000) motion with exact parallax: for a trial distance the objects move on straight lines in a transformed plane, so seeds are night pairs <= 40 days apart with a detection in between; the distance of each triple is solved in closed form; seeds are fitted (6 parameters incl. a radial-velocity term) and extended night by night. Default range 30-150 AU, >= 4 nights. |
| Vet | `vet` | `vet` | Missing nights (deep exposures where the orbit predicts it but nothing is there), cosmic rays (sharper than the seeing), satellite trails (aligned objects in the same exposure), intra-night confirmation, static sources within 1" on other nights, and the **Kepler test**: a bound barycentric two-body orbit must fit within 0.2" rms. Optional JPL `sb_ident` lookup. |
| Report | `export-ades` | `ades` | All NSC DR2 measurements of the surviving links as ADES PSV (mid-exposure times, station per instrument); optional check with the MPC validator. |
| Orbit | `fit` | `orbit` | Barycentric two-body fit (GM of Sun + planets), light time, any MPC site code (W84 default); covariance; uncertainty samples by statistical ranging (short arcs) or linear draws (arcs > 300 d). |
| Precovery | `precover` | `precovery` | Exposures whose field the orbit cloud crosses, weighted by detection probability; single-night objects inside the cloud are refit with the arc and grown with companions. |
| Images | `forced` | `images` | Archive CCDs that contain the prediction (public only), downloaded one CCD at a time; Gaia-tied forced PSF photometry and a free fit inside the 3-sigma ellipse; static check on other nights; optional stamp montage. |
| Dynamics | `libration` | `dynamics` | N-body (Sun + 4 giants, DOP853) of the orbit clones for 100 kyr; each clone classified L4 / L5 librator, escaped, or other. |

Details and thresholds: [docs/method.md](docs/method.md). Settings: [docs/config.md](docs/config.md).
All commands: [docs/cli.md](docs/cli.md).

## Validation

From the research runs that this package was distilled from (same algorithms and thresholds):

- **Known TNOs:** 48 of 49 *linkable* known TNOs (>= 4 catalogue nights in a tile) were recovered in a
  run over 7755 tiles; in a 14-tile test, 7/7 known-TNO links passed the vetoes and 0 of 408 unmatched
  links did.
- **Kepler test:** all 29 six-night chance links of a distant-planet search (300-1500 AU) were rejected
  (only hyperbolic orbits fit them).
- **Precovery:** 2011 MV11 found again in NSC DR2; orbit a/e/i = 60.36 AU / 0.389 / 14.48 deg vs JPL
  60.5 / 0.391 / 14.5.
- **Forced photometry:** positions of 59 NSC DR2 detections re-measured on the DECam CCDs agree with the
  catalogue to 0.068" rms.
- **Linker on a distant object:** 2014 UZ224 (91 AU) linked on 18 of 18 catalogue nights, fit 91.6 AU,
  rms 0.08"; synthetic injections at 300-1500 AU recovered 592 of 593 to V = 23.5.
- **Neptune Trojans:** the known L4 Trojans 2005 TN53, 2001 QR322 and 2006 RJ103 librate in 100% of 21
  clones over 100 kyr, centres 59.7 / 69.9 / 61.9 deg (this package: 59.7 / 70.1 / 61.9 deg,
  `examples/trojan_libration.py --all`).

With this package (tests and the quickstart):

- The quickstart tile re-finds 2014 QX441 (5 nights, rms 0.015"); `precover` then finds its 2017
  detections 0.03" from the JPL position; `forced` re-measures its 6 catalogue detections to 0.028" rms.
- Offline tests: orbit round trips at 30, 45 and 150 AU; injected synthetic TNOs found by the linker;
  chance links rejected by the Kepler test; ADES format; synthetic and real L4 Trojans librate.
- Network tests (`pytest -m network`): a 2011 MV11 fit from Horizons astrometry gives a/e/i within
  2 AU / 0.02 / 0.1 deg of JPL.

## Limitations

- **Depth.** NSC DR2 single exposures reach about V = 23.5 at best (typically 23); fainter movers are
  invisible to the catalogue stage.
- **Cadence.** Archival data are sparse and irregular: a tile needs >= 4 nights with a mover in the
  catalogue, with 3 of them within 40 days. Much of the sky does not have that. Four-night links are
  mostly chance alignments that the vetoes must remove; five or more nights are much more reliable.
- **Time span.** NSC DR2 stops in late 2019. Later DECam images are in the archive and `forced` uses them.
- **Data Lab load.** The TAP service is shared and is the bottleneck (20-200 s per tile, occasional
  outages). orbitsift spaces requests and runs at most 2 at a time per host; please keep it that way
  and cache. A large survey is days of wall time, not CPU time.
- **Orbits.** Two-body barycentric orbits are good to ~0.1" for TNOs over a few years, not for
  Centaurs or objects near a giant planet. Short arcs (days to weeks) constrain distance and inclination
  but not a and e: look at the sample spread.
- **Known objects.** `--ident` uses JPL's fast two-body pass (~1' a decade from the orbit epoch); objects
  with poor orbits can be degrees off. Always check survivors with a wide search before claiming
  anything new.
- **Non-DECam data.** NSC DR2 also has Mosaic3 and 90Prime (Kitt Peak) exposures in the north. Linking
  and vetting assume one observatory (W84 by default; about 0.3" parallax error at 30 AU for Kitt Peak
  data); ADES export uses the right station per measurement.

## Reporting to the MPC

orbitsift **never submits anything** to the Minor Planet Center. Before you report:

1. Check that the object is not known (wide `sb_ident` / MPC search) and that the orbit is bound and
   reasonable (`fit`).
2. Look at the images (`forced --plot`, or any cutout service): the source must be on the predicted
   spot on each night and absent there on other nights.
3. Write the file with `export-ades` (or `forced` + `export-ades` for new image measurements). In ADES,
   the *observers* are the people who took the images (FITS `OBSERVER` keyword or the programme PI), you
   are the *submitter* and *measurer*. DECam is station W84. Additional observations of a track you
   already reported keep the same trkSub.
4. Validate: `orbitsift export-ades ... --validate --email YOUR_EMAIL` (MPC test endpoint, nothing
   is stored as observations).
5. Submit it yourself, once, through the MPC's ADES PSV submission page
   (https://minorplanetcenter.net/submit_psv), or with curl as documented there:

   ```bash
   curl https://minorplanetcenter.net/submit_psv -F "ack=short note" -F "ac2=YOUR_EMAIL" -F "obj_type=TNO" -F "source=<obs.psv"
   ```

Only use public data: `forced` skips CCDs still in their proprietary period.

## Citing and acknowledging the data

If you publish results, cite the data and services and include their acknowledgement texts. **Copy the
official wording from each provider's website**; the list below says what to cite, not the text itself.

- **NSC DR2:** Nidever et al. 2021, AJ 161, 192 (and DR1: Nidever et al. 2018, AJ 156, 131). Official
  acknowledgement: NSC pages at https://datalab.noirlab.edu.
- **Astro Data Lab:** Fitzpatrick et al. 2014, SPIE 9149; Nikutta et al. 2020, Astronomy and Computing
  33, 100411. Official acknowledgement: https://datalab.noirlab.edu.
- **DECam and the NOIRLab Astro Data Archive:** Flaugher et al. 2015, AJ 150, 150; the DECam / CTIO and
  archive acknowledgements at https://noirlab.edu and https://astroarchive.noirlab.edu, and the
  programme(s) whose images you used (PROPID in the FITS header).
- **Gaia DR3:** Gaia Collaboration, Vallenari et al. 2023, A&A 674, A1, and the DPAC acknowledgement
  from https://www.cosmos.esa.int/gaia.
- **Legacy Surveys DR10** (static-source veto): Dey et al. 2019, AJ 157, 168, and the acknowledgement at
  https://www.legacysurvey.org.
- **JPL** SBDB / Horizons / sb_ident: https://ssd.jpl.nasa.gov.
- **Method:** Bernstein & Khushalani 2000, AJ 120, 3323 (linking model).

To cite orbitsift itself, cite this repository (a `CITATION.cff` will come with the first release).

## Development

```bash
pip install -e ".[test,plots]"
pytest               # offline tests (~20 s)
pytest -m network    # tests against the live services
python benchmarks/run.py   # offline timings; every output checked bit for bit against benchmarks/golden
```

MIT licence, see [LICENSE](LICENSE). Changes: [CHANGELOG.md](CHANGELOG.md).
