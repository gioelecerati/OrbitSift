# Configuration

Settings come from three places, later ones win:

1. built-in defaults (below);
2. a TOML file: `--config FILE`, or `orbitsift.toml` in the current directory if it exists;
3. command-line flags (`--cache-dir`, `--site`, and the per-command flags).

Unknown keys are an error, so typos do not pass silently. Keys in `[link]`, `[vet]`, `[orbit]`,
`[precovery]` and `[forced]` are the parameter names of the functions they configure.

## Full example with all defaults

```toml
cache_dir = ""          # empty: platform cache dir (or $ORBITSIFT_CACHE)
site = "W84"            # MPC code of the images: W84 = DECam on the CTIO Blanco 4 m

[net]
min_interval_s = 1.0    # minimum spacing of requests to one host
max_concurrent = 2      # parallel requests per host
retries = 5             # on network errors, HTTP 429 and 5xx; backoff 10, 20, 40 ... s (max 300 s)
timeout_s = 600         # wall clock per attempt [s]
deadline_s = 1800       # wall clock per request, retries and waits included: then exit 3 ("no answer")
contact = ""            # 'Name; email' in the User-Agent; empty: $ORBITSIFT_CONTACT, else ~/.orbitsift_contact (warns once if none)
log = ""                # request log; empty: <cache>/requests.log; "off": none
strict = false          # send only requests on net.STRICT_ALLOW (files by ID, tile-centred queries) + allow ($ORBITSIFT_STRICT=1)
allow = []              # extra regular expressions for strict mode, matched on "URL[ POST body]"

[catalog]
tap_url = "https://datalab.noirlab.edu/tap/sync"

[link]
dist_min = 30.0         # AU
dist_max = 150.0        # AU
dtmax = 40.0            # max days between seed nights
nmin = 4                # min distinct nights per link
sig = 0.2               # astrometric sigma per detection [arcsec]
dmag = 1.0              # max magnitude difference inside a link

[vet]
min_found_frac = 0.7    # missing-night test: fraction of deep predicted nights that must have a detection
cr_fwhm_ratio = 0.8     # cosmic ray: FWHM below r x exposure FWHM, r = min(this, the depth-margin ratio)
cr_min_flagged = 2      # cr detections are dropped only if at least this many (1 and vet.CR_MARGINS = () : old flat rule)
trail_min = 5           # trail: aligned objects in the same exposure
static_radius = 1.0     # arcsec
kepler_rms_max = 0.2    # arcsec
ident_backend = "jpl"   # known-object lookup with --ident: "jpl" (sb_ident) or "skybot" (IMCCE, seconds per field)
ident_two_pass = true   # jpl: sb_ident's second pass (numerical integration of objects beyond 5.5 AU; exact, slower)

[orbit]
sigma = 0.15            # arcsec per coordinate used for every observation in fits
r_min = 15.0            # AU, distance grid of the fit
r_max = 200.0

[precovery]
min_p = 0.02            # search exposures with P(in field) x P(detect) above this
radius = 5.0            # arcsec around the orbit cloud
link_radius = 4.0       # arcsec for companions predicted by a refit orbit
rms_max = 0.2           # arcsec

[forced]
max_ext = 13.0          # use dates when the 95% cloud extent is below 2 x this [arcsec]
start = "2012-09-01"
end = ""                # empty: today
min_snr = 5.0

[ades]
submitter = ""          # e.g. "J. Smith": required by export-ades
email = ""              # required only by the MPC validator (--validate)
measurers = []          # default: the submitter
observers = []          # for catalogue links; forced measurements use the FITS OBSERVER keyword
trksub_prefix = "OS"    # trkSub = prefix + 4 digits (max 8 characters)
design = "Reflector"
aperture = 4.0
detector = "CCD"
comment = []            # replaces the default "! line" comments
```

## Cache layout

```
<cache>/nsc/orphans_<box>_0.6.csv.gz     single-night objects per tile (+ .npz: parsed columns)
<cache>/nsc/exposures_<box>.csv.gz       DECam exposures around a box
<cache>/archive/vohdu2_<ra>_<dec>_<r>.json  archive HDU searches (old vohdu_ files may be truncated)
<cache>/gaia/<ra>_<dec>_<r>.csv          Gaia DR3 stars per CCD
<cache>/ccd/<file>_<hdu>.fits            downloaded CCDs (or --download-dir)
<cache>/ObsCodes.html                    MPC observatory codes
```

A tile's catalogue files are typically 1-10 MB; a DECam CCD is ~30 MB. Delete the directory at any time.
