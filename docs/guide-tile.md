# Guide: an end-to-end search on one tile

From a public NSC DR2 tile to an orbit and archival images, on the tile of RA 18-19, Dec -8 to -7, where the TNO
2014 QX441 was observed on 5 nights in 2018. Nothing here needs an account. Every command was run as written, in an
empty directory (10 November 2026); the outputs are from that run.

## 1. Survey the tile

```bash
orbitsift run --tile 18.5 -7.5 --ident --outdir quick
```

```
018-08: 7324 detections, 41 nights -> 2 links (>= 5 nights: 1) in 1.7 s
wrote quick/018-08_links.json
 #  nights  dist   rms"   V     RA        Dec      result
 0      5     37  0.015  21.2    18.5131  -7.5864  SURVIVES  known nearby: 523735 (2014 QX441) (0"), (2014 SG378) (1695")
 1      4     37  0.514  20.5    18.4982  -7.9930  veto miss,crtrail
1 of 2 links survive
wrote quick/018-08_vet.json
```

`run` = `fetch` + `link` + `vet`. It downloads the tile's single-night objects (NSC DR2 objects seen on one night only,
with their Gaia DR3 and Legacy Surveys DR10 crossmatch) and the DECam exposures around it, links them across nights
at 30-150 AU, and vets the links. Of 28,681 single-night objects, 7324 pass the shape and static cuts. Two links come
out: a 4-night chance alignment, vetoed ([vetting guide](guide-vetting.md)), and a 5-night link that the known-object
check identifies as 2014 QX441. The whole run took about 5 minutes, nearly all of it waiting for the Data Lab service
(the download and one static-source query per detection of the surviving link); linking took 1.7 s.

## 2. Observations of the link as ADES

```bash
orbitsift export-ades quick/018-08_vet.json -o qx441.psv --submitter "J. Smith" --observers "A. Observer" --allow-ids
```

```
OS0001 = link 0
wrote qx441.psv: 6 observations in 1 block(s)
warning: OS0001: one observation in the night starting 2018-09-01; the MPC discourages single observations per night (drop it or add a second measurement)
warning: OS0001: one observation in the night starting 2018-09-02; the MPC discourages single observations per night (drop it or add a second measurement)
warning: OS0001: one observation in the night starting 2018-09-12; the MPC discourages single observations per night (drop it or add a second measurement)
warning: OS0001: one observation in the night starting 2018-09-13; the MPC discourages single observations per night (drop it or add a second measurement)
Review the file before submitting it yourself (see README, 'Reporting to the MPC').
```

This file is a working file for the next steps. Nothing is ever submitted; the warnings are what a human must look at
before reporting anything.

## 3. Orbit

```bash
orbitsift fit qx441.psv --samples 500
```

```
6 obs, arc 12 d, rms 0.018", r 37.04 AU (1 s)
  barycentric  a 39.95 AU  e 0.145  i 25.75 deg
  heliocentric a 39.92 AU  e 0.147  i 25.80 deg  node 44.19  peri 258.27  M 53.24
  short arc: a and e are poorly constrained, see the sample spread (--samples)
  500 samples, barycentric 5/50/95%: a [37.258, 48.199, 274.555]  e [0.079, 0.459, 0.919]  i [24.608, 26.006, 27.65]
wrote OS0001_orbit.json
```

A 12-day arc gives the distance (37 AU) and the inclination well, and a and e poorly: the samples' 5-95% range of a
runs from 37 to 275 AU. Do not read a dynamical class from such an arc.

## 4. Other nights in the catalogue

```bash
orbitsift precover qx441.psv --max-tiles 8
```

```
6 obs, arc 12 d, rms 0.018", r 37.04 AU (1 s)
  barycentric  a 39.95 AU  e 0.145  i 25.75 deg
  heliocentric a 39.92 AU  e 0.147  i 25.80 deg  node 44.19  peri 258.27  M 53.24
  short arc: a and e are poorly constrained, see the sample spread (--samples)
exposures near the track: 3215, cloud overlaps 20, searched (P > 0.02): 8, expected detections 5.0
single-night objects in the searched tiles: 80694, inside the cloud: 75
36 candidates; best:
  c4d_151227_031341_ooi_z_ls9  z  20.89  n=1  rms 0.018"  a 39.0
  c4d_151227_031341_ooi_z_ls9  z  20.45  n=1  rms 0.029"  a 115.2
  c4d_151227_031341_ooi_z_ls9  z  21.23  n=1  rms 0.029"  a 373.0
  c4d_151227_030026_ooi_z_ls9  z  21.08  n=1  rms 0.036"  a 39.4
  c4d_151227_025434_ooi_z_ls9  z  21.22  n=1  rms 0.039"  a 89.8
  c4d_151227_030026_ooi_z_ls9  z  21.23  n=1  rms 0.047"  a 45.2
  c4d_151227_025434_ooi_z_ls9  z  21.16  n=1  rms 0.057"  a 36.1
  c4d_151227_030026_ooi_z_ls9  z  21.11  n=1  rms 0.057"  a 50.2
  c4d_151227_025434_ooi_z_ls9  z  21.48  n=1  rms 0.060"  a 132.2
  c4d_151227_031341_ooi_z_ls9  z  21.16  n=1  rms 0.061"  a 80.6
wrote OS0001_precovery.json
```

The catalogue holds 75 single-night objects inside the orbit's uncertainty cloud on the 8 most promising
exposures, and 36 fit together with the arc; none has a companion on another night (`n=1`), and with an arc this short
the cloud is wide enough for chance objects to fit. Here precovery proposes nothing worth keeping: a candidate becomes
interesting only with points on two or more nights, and only images can confirm it. (23 minutes, almost all of it
Data Lab downloads of 8 tiles.)

## 5. Archival images

```bash
orbitsift forced qx441.psv --start 2018-08-20 --end 2018-10-01 --plot
```

```
6 obs, arc 12 d, rms 0.018", r 37.04 AU (1 s)
  barycentric  a 39.95 AU  e 0.145  i 25.75 deg
  heliocentric a 39.92 AU  e 0.147  i 25.80 deg  node 44.19  peri 258.27  M 53.24
  short arc: a and e are poorly constrained, see the sample spread (--samples)
  c4d_180902_092411_ooi_z_v1_34.fits       z  S/N  32.5  offset [ 0.03 -0.03]  VALIDATION
  c4d_180903_090519_ooi_z_v1_39.fits       z  S/N  24.5  offset [-0.01 -0.07]  VALIDATION
  c4d_180908_050719_ooi_r_v1_40.fits       r  S/N  69.6  offset [ 0.02 -0.02]  VALIDATION
  c4d_180908_050826_ooi_g_v1_40.fits       g  S/N  68.6  offset [-0.03 -0.  ]  VALIDATION
  c4d_180913_040116_ooi_g_v1_39.fits       g  S/N  11.1  offset [-0.03  0.14]  accepted
  c4d_180913_040505_ooi_r_v1_39.fits       r  S/N  59.5  offset [-0.02 -0.01]  VALIDATION
  c4d_180914_041444_ooi_g_v1_39.fits       g  S/N  65.4  offset [ 0.   -0.02]  VALIDATION
validation on 6 reported detections: rms offset 0.028" per coordinate
wrote OS0001_forced.json
```

`forced` lists the public DECam CCDs (one per exposure) where the orbit predicts the object, downloads them (about
32 MB each), ties each to Gaia DR3 and fits the PSF at the predicted position. Detections that are themselves in the
input (`VALIDATION`) measure the astrometry: 0.028" rms per coordinate here. The g exposure of 2018 September 13 was
not in the input: a second exposure of a night already in the link, measured at S/N 11, 0.14" from the prediction,
and `accepted` by the default cuts (a new point, but not a new night). The stamps
(`OS0001_forced.png`, with `--plot` and matplotlib) show each one; look at them. About 2 minutes.

## Next

- More nights from other archives, and the leave-one-night-out test: [extending a short arc](guide-extend.md).
- Objects near 30 AU leave a 1-degree tile within a season: `--blocks 3` links over the 3x3 tiles around a tile.
  On tile 037-28 the L4 Neptune Trojan 2015 VU207 is linked on 7 nights by the tile alone and on 9 by the block, all 9
  within 0.11" of JPL (`link --tile 37.44 -27.78 --blocks 3`, in `tests/test_network.py`).
- 8-35 AU in any direction (Centaurs, Uranus Trojans): `--near`; 80-1500 AU: `--mode far`.
- Several tiles on several machines: [guide](guide-machines.md).
