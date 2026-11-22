# OrbitSift Archival Survey Simulator

`orbitsift survey-sim` (module `orbitsift.survey`) answers: *which objects of my model population would the OrbitSift
Archival Survey have found?* It is the survey's selection function as a forward model, in the spirit of the OSSOS survey
simulator, measured by injecting synthetic objects into the survey's own catalogues and running the frozen pipelines unchanged.

```bash
orbitsift survey-sim model.csv --data oass_v1/ --output found.csv --json
```

```python
from orbitsift.survey import Survey
sv = Survey.load("oass_v1/")
out = sv.simulate(pop, seed=1)          # pop: dict of arrays a, e, inc, node, peri, M (deg), epoch (MJD TDB), H; frame "helio" | "bary"
out["p"]["nsc_my"]                      # per-object probability of being found by that pipeline; out["found"] = one draw
```

## What it does

1. Barycentric two-body positions at every archival DECam exposure of the survey (NSC DR2 era 2012-19, our d25 extraction
   2020-26), topocentric from CTIO with light time.
2. On a live chip of the DECam template (dead chips by epoch).
3. Magnitude: V = H + 5 log10(r delta) + HG phase term (G = 0.15), optional light curve, band magnitude with mean TNO colours
   (optional per-object colour slope).
4. Detection, per exposure, with the calibrated two-level model (row in the catalogue; row kept by the loader): logistic with a
   plateau in (magnitude - exposure depth), with band, same-night repeat and source-density terms, fitted on known objects.
5. For each pipeline its frozen geometric rule on the rows of each unit (multi-year: the production blocks and the DES rule;
   dense: 1x1 degree tiles and the dense rule; 25-80 au box), then the measured link probability for those rows (a logistic
   emulator fitted on the injections).
6. One random number per object and catalogue: an object is found by a pipeline if it is found in at least one unit.

## Data directory (`oass_v1/`)

`exposures_{nsc,d25}.npz` (public exposure metadata and observer positions), `decam_template.json`, `det_{nsc,d25}.json`
(detection model), `units.json` (pipeline blocks and tiles), `link_<pipeline>.json` (emulators), `manifest.json` (version,
md5 of every file, pre-registration). It holds no position of any undesignated object.

## Limits (version 1)

- **Version 1 did not pass its own closure test.** On the held-out half of the designated objects (read once) the
  simulator predicts more recoveries than the survey made: +10 % for the multi-year NSC pipeline (122.6 +- 5.7 predicted,
  111 found) and +19 % for the dense NSC pipeline (112.8 +- 5.6, 95). The main cause is too many nights with a detection
  per object (8.3 predicted, 6.3 observed): catalogue cuts, CCD edges, the clump mask and rejected exposures are not in
  the row model yet. Use the efficiencies with these offsets as a systematic error; do not use version 1 for population
  estimates that need better than about 20 %.
- Characterised pipelines only; objects found by other channels (version-1 tile linker, six-night rule, HSC/CFHT, arc
  extensions) are outside the selection function.
- Multi-year NSC units are the production blocks only (the second pass and the hole fills are not modelled); dense NSC is the
  normal grid only. Both make the simulator conservative.
- The image vetting step (candidate -> registered object) is not included.
- Two-body propagation; for resonant populations pass objects with librating orbits integrated elsewhere as elements at
  each object's own epoch.
