# Guide: vetting and controls

A link of four or five single-night detections that fits an orbit to 0.1" is not yet evidence of an object: in a
large catalogue, noise, cosmic rays, pieces of asteroid trails and variable stars line up often enough that some fit
bound orbits. This guide shows the checks OrbitSift makes, how to read them, and how to measure what they let through.
Rules and thresholds: [method.md](method.md).

Every command below was run as written, in the directory of the [one-tile guide](guide-tile.md) (10 November 2026).

## 1. The vetoes of a link

```bash
orbitsift vet quick/018-08_links.json -o quick/018-08_vet_local.json --no-static --json | jq -c '.result.links[] | {index, verdict, vetoes}'
```

```
{"index":0,"verdict":"survives","vetoes":[]}
{"index":1,"verdict":"vetoed:miss,crtrail","vetoes":["miss","crtrail"]}
```

(`--no-static` skips the static-source check, one Data Lab query per detection; leave it on in a real search.)
Why link 1 fails:

```bash
jq -c '.links[1].vet | {miss, cr, trail, veto_miss, veto_crtrail}' quick/018-08_vet_local.json
```

```
{"miss":{"rms_refit":0.7290806450798899,"exp_nights":8,"found_nights":4,"frac":0.5,"intra_nights":2,"intra_conf":1},"cr":[false,true,false,false],"trail":[true,true,false,false],"veto_miss":true,"veto_crtrail":true}
```

- `miss`: on 8 nights a deep enough exposure covers the predicted track, and only 4 have a detection there (50%,
  below 70%). A real object is missing mainly in CCD gaps, so it is found on about two thirds of such nights.
- `trail`: two detections lie on a line of five or more single-night objects of the same exposure (a satellite).
- `cr`: one detection is much sharper than the exposure's seeing. The threshold depends on how far the detection is
  above the exposure's depth (the 1st percentile of known TNOs at that depth), and cosmic-ray detections are dropped
  only when a link has two of them, so the veto costs about 2% of real links instead of 11%.

After dropping trail detections the link keeps fewer than four nights: vetoed.

## 2. Is it a known object?

`vet --ident` (and `run --ident`) asks JPL sb_ident about every survivor, with the second, numerically integrated
pass for objects beyond 5.5 AU; the quickstart's survivor is 2014 QX441 at 0". A blank answer is not the end: objects
with short-arc orbits can be degrees from their nominal place years later. Before calling anything new, search the
full arc (sb_ident or the MPC) and propagate your orbit to the present and look for recent designations near it.

## 3. Pixels, not residuals

The catalogue is not enough. Confirmation comes from images the link did not use:

- `forced` measures the archival DECam CCDs where the orbit predicts the object: a PSF fit with a free width (a
  point source has a width ratio of 0.5-1.6 at S/N 4-6 and 0.7-1.5 above), Gaia-tied astrometry, and a static test
  at the same sky position on other nights.
- `extend` stacks images of other archives along the orbit clones against 96 control tracks shifted by 60-180"; a
  night counts only above max(95th percentile, 1.5 x 90th percentile) of the controls, and a second forced pass at the
  final orbit must find every point again. Each new night is then re-measured at an orbit fitted without it (leave
  one night out, on by default): a night that passes was predicted, not just fitted ([extend guide](guide-extend.md)).
  The verdict is `consistent`, not "confirmed": its false-positive rate on control arcs has not been measured.

- `unused` measures the object where the orbit puts it on every NSC-era DECam exposure that contributed no position,
  with the centroid fixed at the prediction: it tests the orbit without the selection that "keep a point if the fit
  stays good" brings. Pass: at least 3 exposures, the source at S/N >= 3 on at least half, and a depth-weighted stack
  at S/N >= 5; the same on 32 control tracks gives the false-pass rate (0.7% in the survey).

A candidate needs at least two such new nights, fitted with the arc at rms <= 0.12" with consistent magnitudes,
before anyone should call it an object (see [AGENTS.md](../AGENTS.md)).

## 4. Controls: what do the rules let through?

Every rule above has a control run on the same data with the signal removed. For linking and vetting,
`benchmarks/validate.py` rotates each night's detections about the tile centre by its own angle (density, nights and
exposures stay, nothing real lines up) and runs the same pipeline; it also scores recall on known objects. From the
repository root:

```bash
python benchmarks/validate.py --quick
```

```
linkable                       4
recall_linked                  1
recall_survives                0.75
control_links_per_deg2         3.049
control_survivors_per_deg2     0
control_survivors5_per_deg2    0
orbit_long_da_rel              0.0005443
orbit_long_di_deg              0.0003063
astrometry_rms                 0.1288
precovery_found                0.5
calib_1sigma                   0.5
calib_3sigma                   0.75
thresholds: all met (33 s)
```

This subset runs offline in about 30 s; `python benchmarks/validate.py` (about 20 minutes) gives the full report,
[VALIDATION.md](VALIDATION.md): 15 of 18 linkable known TNOs linked, 9 of 18 surviving the vetoes, and 0.25 control
links per deg² surviving, none with five or more nights. The image checks have their own controls built in: the 96
shifted tracks of `extend` are measured exactly like the object, so a night wins only if it beats the sky around it.

Two lessons from the survey this code comes from. Four-night links are mostly chance in dense fields: in controls
they appear at a similar rate as in the data, so a four-night link alone carries little weight. And any route that
proposes nights (catalogue precovery, a stack along a wide cloud) needs its own false-confirmation test: shift the
starting link by 1-3 arcminutes, run the same route, and count how often it "confirms" something.
