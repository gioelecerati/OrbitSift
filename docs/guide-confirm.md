# Confirming a candidate on images it was never found on

`orbitsift confirm` asks one question of a track (rows of a link, or an ADES file): do archival exposures that the
rows never used show the object where its orbit puts it, and do the rows themselves sit on point sources on their own
images? It answers with a tier, the failing items with their margins, and the rates of its control arms, so that a
negative answer can be weighed.

Nothing is submitted anywhere. Only exposure and file ids leave the machine: coverage is decided from local exposure
tables, and every download is by id (NOIRLab files by exposure name, CCDs by md5 + HDU; CADC MegaCam headers and whole
CCD extensions by file name). The whole run is in strict outbound mode (`net.STRICT_ALLOW`): any other request raises
`OutboundBlocked`. The ids still tell a service which CCD holds the target on each date.

## What it needs

- An exposure table for each archive (`orbitsift exposures status` lists them). The format is in
  `orbitsift/expindex.py` (`COLUMNS`); the tables the survey already has are read as they are: the `extend --exposures`
  CSV, the CFHT catalogue (`productID, mjd, ...`), the SMOKA shot list (`expid, ..., mjd_mid, ..., lim_mag`), the
  NSC DR2 exposure table (`exposure, mjd, filter, exptime, ra, dec, depth95`) and `expo.npz`. Where an archive gives no
  depth (MegaCam, most HSC), a depth from the exposure time is used and flagged `depth_src: model`.
- A contact in the User-Agent (`[net] contact` or `ORBITSIFT_CONTACT`): `confirm` refuses to start without one.
- Disk for the CCD cache (`[confirm] ccd_cache`): about 32 MB per DECam CCD and 9 MB per MegaCam CCD, kept for good.

## Running it

```bash
orbitsift confirm cand.psv --exposures decam.csv.gz --exposures cfht.csv --dry-run     # the plan; no request
orbitsift confirm cand.psv --exposures decam.csv.gz --exposures cfht.csv --json
orbitsift confirm survey/TILE_vet.json --links 3,7 --exposures decam.csv.gz            # rows straight from a link file
orbitsift confirm many.psv --all --exposures decam.csv.gz                              # -> confirm_batch.json
```

Rows at the start of the exposure (NSC DR2) are matched to the table and moved to mid-exposure (`time_check` in the
report). HSC exposures are planned but not fetched: SMOKA needs a request by the user.

## The steps

1. **Orbit and clones** from the rows alone (sigma 0.15", 5-300 au, 400 clones). H from the rows' magnitudes.
2. **Plan**, fixed before any download: unused exposures (more than 0.45 d from every row) where the prediction is on a
   live chip with a 15" margin, predicted S/N >= 3 and the 95 % clone extent <= 1"; the two best per night; at most 12,
   nights taken round-robin over the oppositions. Larger clouds (q99 up to 60") are counted for search mode; above that
   they are listed for `extend`.
3. **Forced photometry** at the prediction (the frame's own header mid-exposure time), at 8 local offsets (+-4", +-8"
   along and across the motion), at 24 null tracks 60-120" away and on 4 twins (the whole plan shifted by 20-50").
4. **Stack rule** (frozen): >= 2 measured nights, S/N_tot >= 5, jackknife >= 4, stacked centroid within 1.0" of the
   prediction, S/N_tot above every local track, at most 1 of the 32 null tracks meeting the flux part.
5. **Rows on their images**: each input row on its own exposure (a point source with S/N >= 5 within R of the row and
   1" of it), the new rows also against 24 control places (at most 2 hits), and no point source at the same sky
   position on 2 exposures of other epochs (static check). Then three per-row tests on the rows that pass (`row_tests`
   in the report; a failing row gets `ok: false` and the reason in `row_test`): a row sharper than the calibration
   stars of its CCD (width ratio < 0.8 and concentration above theirs by > 0.10, with >= 5 stars) is an artefact; on
   a night with >= 2 rows the displacement must be the one an orbit of the other nights predicts (chi <= 3; untested
   below a 3-sigma predicted motion; a failing night loses its rows); a row more than 1.0 mag from the other rows of
   its band (>= 2 of them), or 1.5 mag from all others after the colour terms, is removed.
6. **Joint fit** of the kept rows (one removal of rejected rows, never iterated; rms per coordinate, as Find_Orb's),
   **leave-one-opposition-out** (every opposition predicted within 2" by the others) and the **known-object check**.

## Tiers

| Tier | Holds when |
|---|---|
| `full_bar` | input rows on their images in >= 2 oppositions; >= 1 confirmed unused night; rms <= 0.12" and sigma_a < 0.1 a; LOSO with >= 3 oppositions (with 2: >= 2 unused nights); no static positive; known-object check `none_found` and the registry checked; nothing failed to download |
| `stack_confirmed` | the stack rule passes |
| `probable` | the bar holds except its unused-night items |
| `not_confirmed` | testable, none of the above; the failing items are listed with their values (e.g. `3_fit` with rms 0.129) |
| `not_testable` | fewer than 2 eligible nights and no row that can be checked |

The verdict is the tier unless an override applies: `known:<designation>` or `possible:<designation>` (the internal
two-body fit cannot close a pair with a long published arc; `--backend findorb` can), `undecided:<designations>` (a joint
fit of the known-object check gave no orbit, or none ran), `duplicate:<track>`,
`incomplete` (a download failed and the tier would be negative: re-run, it is not evidence against), `no_bound_orbit`.
Exit code 1 for verdicts starting with `not_` or `no_`.

What a tier may be called: `full_bar` meets the survey's registration bar (a candidate until the MPC designates it);
`stack_confirmed` is an independent flux detection on exposures the fit never used, on at least two nights, not a set of
clean per-night positions; `probable` means the images agree with the rows, with no independent night yet. A failed
test is evidence against only where the known-object rate is high: the report prints it beside the verdict, with the
rate of the twins (`rates`).

## Thresholds

All thresholds are named keys of `presets/confirm_v2.json` (the survey's pre-registrations, sha256-checked on load).
`confirm_v1` is the same rule without the three per-row tests (the rule of the held-out validation; the stack rule is
identical in both).
`[confirm] rule = {key = value}` overrides single keys; the report then says `modified: true` and the preset rates no
longer apply.
