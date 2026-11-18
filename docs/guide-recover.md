# Guide: seeded recovery of a known object (`orbitsift recover`)

A designated object with a short arc (days to months) or an old one (a few nights years ago) often sits, unnoticed, in
the NSC DR2 rows of 2012-2019. `recover` takes its published astrometry as the seed of the multi-year growth stage
([guide-multiyear.md](guide-multiyear.md)) and searches every year of a catalogue along the corridor the seed allows.
It is the survey's seeded recovery ('lostrec', frozen 16 Nov 2026) with its frozen rule; needs the native kernels.

## How it works

1. **Seed.** The published rows (MPC get-obs, by designation; or a local file) are kept when optical, from a fixed
   ground site, not deprecated; exact repeats once. Each row gets a sigma: 0.45" before 2005, 0.35" in 2005-2009, 0.20"
   from 2010, the ADES rms if larger. Positions are moved to the kernel's topocentre (site parallax at the object's
   distance, from the library's fit of the same rows); one V for the seed (median of the published magnitudes moved to V,
   else `--H`). A seed needs at least 4 rows on 2 nights.
2. **Search.** The seed rows are added to the catalogue as rows no other seed can take, and the growth kernel runs as
   always: fit of the seed, rows of other nights inside its 4-sigma ellipse (the corridor; with more than 50,000 rows in
   it the largest ellipse searched is halved, down to 1.25 deg), grouping of rows that agree on distance and its rate,
   joint fit, attachment night by night with refits. Distance box 20-100 au.
3. **Rule** (frozen, `presets/lostrec.json`, sha256-checked). Per set: n = the catalogue's own nights in it;
   dchi = (chi2 of the joint fit - chi2 of the seed alone) / (2 x catalogue rows - 2); P* = 1 - exp(-T x P(Poisson(fpr)
   >= n - 2)) with fpr the kernel's expected number of chance attachments and T the number of sets the seed produced (its
   trials). **Recovered: n >= 4, dchi <= 3, P* <= 0.05**; one per seed (most nights, then lowest dchi). A second passing
   set that shares no row makes it `ambiguous`. n = 3 with the same limits is a `hint`, not a recovery.
4. **Controls.** `--control shiftN` moves every night of the catalogue rigidly by 20-60" per axis (the seed stays).
   Anything a control returns is false. Run shift1, shift2, shift3 next to every real pass.

## Workflow

```bash
# 1. Which tiles does the catalogue need? (nominal track +- margin over the catalogue's years)
orbitsift recover "2016 SS57" --plan 56000 58850 --margin 0.5
# 2. Build the growth catalogue of that region from the tile files (guide-multiyear.md)
orbitsift seeds --rows tiles/ --exposures nsc_dr2_c4d_exposure.csv.gz --region 22 44 -4 4 --boxes 0 --catalogue -o region
# 3. Real pass and the three controls
orbitsift recover "2016 SS57" --catalogue region/catalogue.npz --kernel de440s.bsp
for n in 1 2 3; do orbitsift recover "2016 SS57" --catalogue region/catalogue.npz --kernel de440s.bsp --control shift$n; done
```

Output `recover_<designation>_<real|shiftN>.json`: `verdict` (`recovered`, `hint`, `ambiguous`, `not_recovered`),
`decision` (the rows: `ids`, `det` = ra, dec, mjd, V, sigma; `n`, `dchi`, `pstar`, `T`, `r_au`), the seed, the kernel's
counters (`stat`) and, for a real pass with a result, `orbit`: the library's own fit of the published rows alone and with
the linked rows (sigma(a), arc, rms). `recover --self-test --kernel de440s.bsp` runs the survey's self-check.

What leaves the machine: the designation (MPC get-obs) and, once, the MPC list of observatory codes. With `--astrometry
FILE` nothing. Recovered rows are a proposal: look at the images (`forced`) and run `known-check` before reporting.

## Validation (the survey's, 16 Nov 2026)

- Truncated-known test: designated objects whose later astrometry was withheld; the seed was the discovery opposition or
  its first 20-60 days. Held-out half, read once after the rule was frozen: **127 recoveries, 127 right, 0 wrong; 0 in
  777 control passes**. Completeness for seeds of >= 30 days with >= 4 far nights in the catalogue: 85%.
- Real lost or poorly observed objects (pilot, 217 targets in three regions): 5 recoveries, controls 0 in 624 passes.
  The worked case **2016 SS57**: seed = its 14 published rows of 2016 (107 days, 6 nights); found on 4 NSC nights of
  2013-2016 (3 of them precoveries), dchi 1.76, P* 1.5e-6 with 3 trials; Find_Orb's sigma(a) went from 0.139 to
  0.0036 au (arc 0.3 -> 3.1 years). This command on the same rows: the same 4 rows, dchi and 1/gamma to the last digits;
  the library's own fit gives sigma(a) 0.107 -> 0.0029 au.
- The port: on the survey's own self-check and on a catalogue of the NSC rows within 0.3 deg of 2016 SS57's track, every
  set equals the survey's code (portable build) to the last bit, controls included.

## Limits

- **The catalogue must cover the corridor.** The kernel searches only rows it is given; nights outside the catalogue are
  silently absent. `--plan` lists the tiles along the nominal track; for arcs of days the corridor can be degrees wide in
  other years (check `stat`: `capskip` counts nights skipped because the ellipse was too large, `shrunk` the halvings).
- **P* depends on the catalogue's extent.** fpr counts rows in grid cells (0.05 deg) around each prediction, and the
  grid starts at the catalogue's corner; night mean times come from all rows of the night. On 2016 SS57 moving only the
  grid origin changes fpr between 0.9e-3 and 2.1e-3 (P* 1.2e-6 to 6.5e-6). Far from the 0.05 cut here; near it, rerun on a
  larger catalogue before trusting a borderline result.
- Seeds shorter than a few days with the 2020-2026 DECam rows (d25) gave one false 4-night control recovery in the
  survey: the rule was tuned on NSC DR2 rows only.
- The search is two-body inside the kernel; 20-100 au only.
- The 2016 SS57 test catalogue is not in the repository (it runs along a sky region that holds unpublished survey
  objects); its tests skip unless `ORBITSIFT_RECOVER_FIXTURE` points to it.
