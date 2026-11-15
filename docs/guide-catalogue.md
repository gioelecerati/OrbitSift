# Guide: a single-epoch catalogue from DECam images

NSC DR2 stops in 2019 and leaves out some programmes. For other DECam exposures, `orbitsift extract` builds the
source catalogue from the Community Pipeline (CP) products in the NOIRLab Astro Data Archive: the calibrated image
(`*_ooi_*`) and its data-quality mask (`*_ood_*`). Method and limits: [method.md](method.md), section 8.

Every command below was run as written; the outputs are from that run (10 November 2026).

## 1. Find the files of an exposure

The archive's search API takes a JSON query. Here, the exposure `c4d_180908_050826` of 2018 September 8 (a DECam
g-band exposure that also holds the TNO 2014 QX441):

```bash
curl -s -X POST "https://astroarchive.noirlab.edu/api/adv_search/find/?limit=10&format=json" -H "Content-Type: application/json" -d '{"outfields": ["md5sum", "archive_filename", "prod_type"], "search": [["instrument", "decam"], ["proc_type", "instcal"], ["caldat", "2018-09-07", "2018-09-07"], ["archive_filename", "c4d_180908_050826_oo", "contains"]]}'
```

It lists six files: image (`ooi`), weight (`oow`) and mask (`ood`), each in two reductions, `v1` and the reprocessed
`ls9`. Take the image and the mask of the same reduction. `v1` files carry the zero point (`MAGZERO`) in their
primary header; some `ls9` files do not, and their magnitudes are then nan.

| file | md5sum |
|---|---|
| `c4d_180908_050826_ooi_g_v1.fits.fz` (image) | `dbaa5f7ef83c42b0b04e9407542a3fab` |
| `c4d_180908_050826_ood_g_v1.fits.fz` (mask) | `13616cd30afd2b47095f38b24c32740a` |

## 2. Download some CCDs

A whole exposure is about 600 MB. The retrieve endpoint can return chosen HDUs: `hdus=0,1,2` is the primary header
and the first two CCDs (about 10 MB). Use the same HDUs for image and mask.

```bash
curl -s -o image.fits.fz "https://astroarchive.noirlab.edu/api/retrieve/dbaa5f7ef83c42b0b04e9407542a3fab/?hdus=0,1,2"
curl -s -o mask.fits.fz "https://astroarchive.noirlab.edu/api/retrieve/13616cd30afd2b47095f38b24c32740a/?hdus=0,1,2"
```

## 3. Extract

```bash
orbitsift extract image.fits.fz mask.fits.fz
```

```
image.fits.fz: 2026 sources, 5-sigma depth 24.02, FWHM 1.16" -> image_cat.csv.gz
wrote image_cat.json
```

About 1 s for two CCDs on a laptop core. `image_cat.json` holds the mid-exposure MJD, filter, exposure time, zero
point, 5-sigma depth (median magnitude at magnitude error 0.18-0.24) and median FWHM. The rows:

```
ra,dec,mag,magerr,fwhm,nbad,ccd,dq7
18.205880,-6.564492,24.474,0.311,1.45,0,1,0
18.206602,-6.446940,18.976,0.002,1.37,0,1,0
18.206285,-6.555007,24.013,0.204,1.34,0,1,0
```

`mag` is a 4-px aperture magnitude on the CP zero point (it misses the aperture correction, about 0.3 mag for
faint point sources); `fwhm` is in arcsec; `nbad` counts masked pixels in the aperture; `dq7` = 1 marks a source next
to a pixel flagged as a transient (CP DQ code 7, "diff detect"). Those are kept on purpose: a moving object is a
transient. Every other non-zero DQ code is masked.

Why the default keeps code 7 (survey measurement, 14 Nov 2026: 3,830 DECam exposures of 2020-2026 against 894 predicted
positions of known movers): 136 mover detections exist only with code 7 kept, against 492 without it, 21.7% of all, and
none in the controls. The CP sets the flag on movers in same-night same-band repeat sequences, down to the detection
limit:

| same-night same-band repeats within 1.1 deg | mover detections on code 7 |
|---|---|
| 0 | 0 of 306 |
| 1-3 | 0 of 101 |
| 4-9 | 4 (10.5%) |
| 10 or more | 132 of 183 (72%) |

So in 2020-2026 data it matters only in repeat sequences, where an extraction that masks every non-zero code loses most
movers; in 2016-17 CP versions the flag also appears without repeats (63-74% of the CCD masks of one field). Use
`--mask-dq7` only to compare with a catalogue built that way.

## 4. Clean

Nothing is cut at extraction. Cosmic rays are much sharper than the seeing, and sources on masked pixels have
`nbad` > 0:

```bash
python3 -c "
import gzip,csv
r=list(csv.DictReader(gzip.open('image_cat.csv.gz','rt')))
import statistics as s
good=[x for x in r if int(x['nbad'])==0 and float(x['fwhm'])>0.75*1.16]
print(len(r),'rows,',len(good),'with nbad 0 and fwhm > 0.75 x median')"
```

```
2026 rows, 1934 with nbad 0 and fwhm > 0.75 x median
```

## What this version does not do

Linking needs single-night objects: detections merged within a night, with static sources (seen on other nights,
or in Gaia and the Legacy Surveys) removed, over many exposures of a region. That step, and a linker tuned for these
catalogues, are not in this version; `link --source` accepts detections from a plugin ([plugins.md](plugins.md)).
Two known effects to correct before precise astrometry: the first-moment centroids lock to the pixel grid (scatter
about 0.05" per axis on bright stars), and the CP WCS of DECam exposures from 2023 January to 2024 June is not tied
to Gaia at the epoch of observation (offsets of about 0.2"); tie positions to Gaia DR3 field stars, as `forced` does.
