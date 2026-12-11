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

[confirm]
preset = "confirm_v2"   # frozen thresholds (presets/confirm_v2.json, sha256-checked)
exposures = []          # exposure tables; empty: <cache>/exposures/*.csv.gz
registry = []           # ADES PSV files or folders of your registered objects and candidates (duplicate check)
ccd_cache = ""          # CCD cache <md5>_<hdu+1>.fits (the survey's format); empty: $ORBITSIFT_CCDCACHE, else <cache>/ccdcache; never pruned
streams = 1             # concurrent requests per host (at most [net] max_concurrent)
twins = 4               # shifted twins per target
bulk_ccds = 500         # more CCD downloads than this from one plan: exit 2 (write to the archive first, then --bulk-ok)
backend = "internal"    # joint fit: internal two-body or findorb
rule = {}               # single thresholds overridden, e.g. {rms_max = 0.13}; the report then says modified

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
static_min_dt = 10.0    # days: a static match counts if |mean MJD - t| + span/2 exceeds this (else it may be the mover itself)
kepler_rms_max = 0.2    # arcsec
ident_backend = "jpl"   # known-object lookup with --ident: "jpl" (sb_ident) or "skybot" (IMCCE, seconds per field)
ident_two_pass = true   # jpl: sb_ident's second pass (numerical integration of objects beyond 5.5 AU; exact, slower)

[orbit]
sigma = 0.15            # arcsec per coordinate used for every observation in fits
r_min = 15.0            # AU, distance grid of the fit
r_max = 200.0
findorb_min_seasons = 2  # fit --backend auto: Find_Orb for arcs of this many seasons or more (gaps > 120 d), if installed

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

## What leaves the machine

By default (`ORBITSIFT_OUTBOUND=field`) no request names a position finer than a 1 deg tile cell. The services that
would learn a target's position, orbit or detections run only with the run's flag (or `ORBITSIFT_ALLOW=ssois,ident,
cutouts,ids`); without it the command stops before sending anything. `ORBITSIFT_OUTBOUND=exact` restores the old
exact-position requests: designated objects only. Every request is in the request log and carries the contact.

Classes: **A** = the target's position, orbit or detection ids; **C** = field level (1 deg tile cells, file or exposure
IDs, CCD centres); **D** = nothing about the target.

| command | what is sent | class | flag |
|---|---|---|---|
| `fetch`, `link`, `run` | Data Lab: single-night objects in the tile box (+0.15 deg), exposures in the box + 1.6 deg | C | - |
| `vet` | Data Lab: `nsc_dr2.object` of the 1 deg cell(s), cut locally (static test) | C | - |
| `vet --ident`, `identify` | JPL sb_ident (or SkyBoT): tile centre, a 1.2-1.9 deg box, the epoch, the site | C | `--ident` / the command |
| `fit`, `libration`, `classify` | MPC ObsCodes once for an unknown site; the DE440 kernel once | D | - |
| `precover` | Data Lab: exposures in the track box rounded out to whole degrees; single-night objects per tile | C | - |
| `forced` | NOIRLab SIA at the tile centre; CCDs by md5 + HDU; Gaia per cell; PS1 at the CCD centre | C | - |
| `extend --exposures T` | local exposure tables; NOIRLab files by exposure name (or start hour), headers and CCDs by md5; other archives' searches at the tile centre; Gaia/LS per cell | C | - |
| `extend` without `--exposures` | CADC SSOIS: the clones' orbital elements | A | `--allow-ssois` |
| `extend` with cadc or ps1 | CADC / PS1 cutout boxes at the clone centre | A | `--allow-cutouts` |
| `unused` | Data Lab per tile box; NOIRLab files by exposure name (or start hour), CCDs by md5; Gaia per cell | C | - |
| `lov`, `lov --verify` | Data Lab per tile box; NOIRLab CCDs by ID (tile-centred HDU search); Gaia per cell | C | - |
| `known-check` | MPC Distant / MPCORB (bulk); MPC get-obs by designation of the known objects near the orbit | D | - |
| `itf`, `extract`, `seeds`, `grow` | nothing (local files only; `grow` reads a local DE440s kernel) | D | - |
| `rubin` (broker) | Fink: a cone of 0.95 deg at the centre of the tile's 1 deg cell with the dates; then the public diaObject ids of that cell's single-night objects with several sources | C | - |
| `rubin --adql`, `rubin --diasource`, `link --rows`, `export-ades` from its links | nothing (the Rubin Science Platform queries are run by the user) | D | - |
| `recover` | MPC get-obs: the designation only (none with `--astrometry`); MPC ObsCodes once | D | - |
| `confirm` | NOIRLab files by exposure name, headers and CCDs by md5; CADC MegaCam headers and whole extensions by file name; Gaia per cell; MPC Distant / MPCORB and get-obs by designation. Strict mode for the whole run; refuses without a contact. The ids fetched place the target inside one CCD per date | C (by ID) | - |
| `exposures build` | NOIRLab, CADC TAP, SMOKA, Data Lab: date ranges or whole tables only | D | - |
| `export-ades` from a vet file | Data Lab: `nsc_dr2.meas` by the links' NSC object ids, exposure times by name | A (by ID) | `--allow-ids` |
| `export-ades` from a forced file | nothing | D | - |
| `export-ades --validate` | MPC test validator: the whole PSV and the e-mail | A | `--validate` |
| any | astropy may fetch IERS tables itself (not through orbitsift: no contact, not logged) | D | - |

## Cache layout

```
<cache>/nsc/orphans_<box>_0.6.csv.gz     single-night objects per tile (+ .npz: parsed columns)
<cache>/nsc/exposures_<box>.csv.gz       DECam exposures around a box
<cache>/archive/vohdu2_<ra>_<dec>_<r>.json  archive HDU searches (old vohdu_ files may be truncated)
<cache>/gaia/<ra>_<dec>_<r>.csv          Gaia DR3 stars per CCD
<cache>/ccd/<file>_<hdu>.fits            downloaded CCDs (or --download-dir)
<cache>/ObsCodes.html                    MPC observatory codes
<cache>/rubin/<broker>_<tile>_<dates>.csv.gz   broker answers per tile (+ _sources<n>: all sources of its multi-detection objects)
```

A tile's catalogue files are typically 1-10 MB; a DECam CCD is ~30 MB. Delete the directory at any time.
