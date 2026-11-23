"""HTTP GET/POST with retries, exponential backoff and a per-host politeness limit.

Every web service used here (Data Lab TAP, NOIRLab Astro Data Archive, Gaia TAP, JPL) is shared by
many people: requests to one host are spaced by ``min_interval_s`` and at most ``max_concurrent``
run at once in this process (fewer for hosts in ``host_concurrent``).

Privacy of undesignated targets: by default (OUTBOUND "field") no request names a position finer than the 1 deg tile
cell; services that receive an orbit, an epoch + field, or a cutout box run only when asked for per run (``require``);
every request is appended to <cache>/requests.log; strict mode sends only requests on an allowlist. Each request
carries a contact in its User-Agent (``contact``).
"""
import http.client
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__

settings = {"min_interval_s": 1.0, "max_concurrent": 2, "retries": 5, "timeout_s": 600, "deadline_s": 1800,
            "contact": "", "log": "", "strict": False, "allow": []}
# hosts that need a lower limit: JPL sb_ident answers a second concurrent request from one address with 503
host_concurrent = {"ssd-api.jpl.nasa.gov": 1}
USER_AGENT = f"orbitsift/{__version__}"
# What a request may say about a target: "field" (default) sends only field-level positions (the 1 deg tile of
# ``tiles.tile``, exposure IDs); "exact" sends the exact position/orbit, as before 17 Nov 2026: designated objects only.
OUTBOUND = os.environ.get("ORBITSIFT_OUTBOUND", "field")
# Services that receive a target's orbit (ssois), its epoch + field (ident: sb_ident, SkyBoT) or a box around it
# (cutouts: CADC, PS1 fitscut) run only when asked for in this run: a flag of the command/function, or this list.
ALLOW = {x.strip() for x in os.environ.get("ORBITSIFT_ALLOW", "").split(",") if x.strip()}

# Strict mode (settings "strict", or ORBITSIFT_STRICT=1): only requests matching one of these patterns (re.match on
# the URL, plus " " and the decoded POST body if any), or one of settings["allow"], are sent; the others raise
# OutboundBlocked. These are the ones that name no position finer than a 1 deg tile cell: files and headers by ID,
# bulk catalogues, and the tile-centred queries of field mode. Anything else (e.g. the linker's per-tile box queries)
# must be listed by the user.
_A = re.escape("https://astroarchive.noirlab.edu")
STRICT_ALLOW = [
    _A + r"/api/retrieve/[0-9a-f]{32}/\?hdus=0,\d+$",                                         # one CCD by md5
    _A + r"/api/header/[0-9a-f]{32}/\?format=json$",                                          # headers by md5
    _A + r"/api/adv_search/find/\?limit=\d+&format=json (?!.*_center)",                        # file search by md5/date
    _A + r"/api/sia/vohdu\?POS=-?\d+\.50000%2C-?\d+\.50000&SIZE=[\d.]+&VERB=3&format=json&limit=\d+&proc_type=instcal&prod_type=image$",
    r"https://datalab\.noirlab\.edu/tap/sync REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY=SELECT [\w, .]+ FROM \w+\.\w+ WHERE "
    r"'t' = Q3C_RADIAL_QUERY\(ra, dec, -?\d+\.5, -?\d+\.5, 0\.75\) AND ra >= -?\d+ AND ra < -?\d+ AND dec >= -?\d+ "
    r"AND dec < -?\d+( AND phot_g_mean_mag < [\d.]+)?$",                                         # catalog.near, one tile cell
    re.escape("https://ssd-api.jpl.nasa.gov/sb_ident.api?") + r"mpc-code=\w+&obs-time=[\d.]+&fov-ra-center=\d\d-\d[02468]-00\.0&"
    r"fov-dec-center=-?\d\d-30-00\.0&",                                                          # tile centre
    re.escape("https://ssp.imcce.fr/webservices/skybot/api/conesearch.php?") + r"-ep=[\d.]+&-ra=\d+\.5000000&-dec=-?\d+\.5000000&",
    re.escape("https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/") + r"\w+\.fits\.fz\?fhead=true$",
    re.escape("https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/") + r"\w+\.fits\.fz\?cutout=%5B\d+%5D$",   # one whole extension
    re.escape("https://dataportal.eso.org/dataportal_new/file/") + r"[\w.:-]+$",
    re.escape("https://data.sdss.org/sas/dr17/") + r"[\w/.-]+$",
    r"https://minorplanetcenter\.net/iau/(MPCORB/(Distant\.txt|MPCORB\.DAT\.gz)|lists/ObsCodes\.html)$",
    r"https://smoka\.nao\.ac\.jp/info\.jsp\?frameid=\w+&date_obs=[\d-]+&i=0$",                        # by frame
    r"https://smoka\.nao\.ac\.jp/HSCsearch action=Search&instruments=HSC&obs_cat=Science Observation&data_typ=\w+&",  # by date
    r"http://casu\.ast\.cam\.ac\.uk/casuadc/ingarch/(displayResults objname=&coordinates=&radius=&nightobs=\d{8}&|"
    r"displayHeader\?recno=\d+$)",                                                                # by night/run, record
    re.escape("https://data.minorplanetcenter.net/api/get-obs ") + r'\{"desigs": \["[\w ]+"\]',  # by designation
    re.escape("https://ssd-api.jpl.nasa.gov/sbdb_query.api?") + r"fields=[\w,%]+&sb-class=[\w,%]+$",
    re.escape("https://naif.jpl.nasa.gov/pub/naif/generic_kernels/"),
    r'https://api\.lsst\.fink-portal\.org/api/v1/conesearch \{"ra": \d+\.5, "dec": -?\d+\.5, "radius": 3420, "startdate": "[\d-]+", '
    r'"stopdate": "[\d-]+", "columns": "[\w:,]+", "output-format": "csv"\}$',                       # rubin: one tile cell
    r'https://api\.lsst\.fink-portal\.org/api/v1/sources \{"diaObjectId": "[\d,]+", "columns": "[\w:,]+", "output-format": "csv"\}$',
]


class ServiceError(RuntimeError):
    """A web service answered, but with an error instead of data (e.g. a TAP error document)."""


class OutboundBlocked(RuntimeError):
    """A request would send a target's exact position or orbit while OUTBOUND is "field"."""


def require(kind, allow=False):
    """Raise OutboundBlocked unless ``kind`` ("ssois", "ident", "cutouts", "ids") was asked for in this run: ``allow`` (the
    caller's flag), ORBITSIFT_ALLOW, or OUTBOUND "exact"."""
    if not (allow or kind in ALLOW or exact()):
        raise OutboundBlocked(f"{kind}: this service would receive the target's {WHAT[kind]}; for a DESIGNATED object pass "
                              f"the per-run flag ({FLAG[kind]}) or set ORBITSIFT_ALLOW={kind}")


WHAT = {"ssois": "orbital elements", "ident": "tile and epoch (known-object lookup)", "cutouts": "position (a cutout box)",
        "ids": "NSC object ids (they name its detections)"}
FLAG = {"ssois": "allow_ssois=True / --allow-ssois", "ident": "allow=True / --ident",
        "cutouts": "allow_cutouts=True / --allow-cutouts", "ids": "allow=True / --allow-ids"}


def contact():
    """Who runs this, for the services' logs (in the User-Agent): settings["contact"] (config [net] contact), else
    ORBITSIFT_CONTACT, else the first line of ~/.orbitsift_contact. Warns once when there is none."""
    global _warned
    c = settings.get("contact") or os.environ.get("ORBITSIFT_CONTACT")
    if not c:
        try:
            with open(os.path.expanduser("~/.orbitsift_contact")) as f:
                c = f.readline()
        except OSError:
            c = ""
    c = " ".join(c.split())
    if not c and not _warned:
        _warned = True
        import warnings
        warnings.warn("orbitsift: no contact for the User-Agent of web requests (archives ask for one): set [net] contact, "
                      "ORBITSIFT_CONTACT or ~/.orbitsift_contact, e.g. 'Name; email'", stacklevel=3)
    return c


_warned = False


def user_agent():
    c = contact()
    return f"{USER_AGENT} ({c})" if c else USER_AGENT


def _check(url, data):
    """Strict-mode allowlist, and the request log (settings["log"]: a file; "" = <cache>/requests.log; "off" = none)."""
    body = urllib.parse.unquote_plus(data.decode(errors="replace")) if data else ""
    line = url + (" " + body if data else "")
    ok = not (settings.get("strict") or os.environ.get("ORBITSIFT_STRICT") == "1") or \
        any(re.match(p, line) for p in STRICT_ALLOW + list(settings.get("allow") or []))
    log = settings.get("log") or ""
    if log != "off":
        if not log:
            from . import config
            log = config.cache_dir() / "requests.log"
        with _lock, open(log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {'' if ok else 'BLOCKED '}{line[:2000]}\n")
    if not ok:
        raise OutboundBlocked("strict mode: request not on the allowlist (net.STRICT_ALLOW, config [net] allow): " + line[:200])


def exact():
    """True if requests may carry exact positions (ORBITSIFT_OUTBOUND=exact)."""
    return OUTBOUND == "exact"


def snap(ra, dec):
    """Centre of the 1 deg tile cell holding (ra, dec), and the distance [deg] that covers the whole cell from it."""
    from .tiles import tile
    t = tile(ra, dec)
    return t["ra0"] + 0.5, t["dec0"] + 0.5, 0.71


_lock = threading.Lock()
_last = {}
_slots = {}         # host -> [semaphore, current limit, permits still to withdraw]
COUNTS = {}         # host -> requests sent in this process
EVENTS = []         # halvings: dict(host, why, limit)


def _slot(host):
    with _lock:
        if host not in _slots:
            n = min(int(settings["max_concurrent"]), host_concurrent.get(host, 1 << 30))
            _slots[host] = [threading.BoundedSemaphore(n), n, 0]
        return _slots[host]


def _release(host):
    s = _slot(host)
    with _lock:
        keep = s[2] > 0
        s[2] -= keep
    if not keep:
        s[0].release()


def halve(host, why):
    """Halve the number of concurrent requests to ``host`` for the rest of the process (at least 1): done at every HTTP
    429, 5xx, timeout, truncated answer or reset connection from it (an archive under load cuts transfers short rather
    than refusing them: survey, 23 Nov 2026); logged in EVENTS."""
    s = _slot(host)
    with _lock:
        new = max(1, s[1] // 2)
        s[2] += s[1] - new
        s[1] = new
        EVENTS.append(dict(host=host, why=why, limit=new, t=time.strftime("%Y-%m-%dT%H:%M:%S")))


def _wait_turn(host):
    with _lock:
        now = time.monotonic()
        t = max(now, _last.get(host, 0.0) + float(settings["min_interval_s"]))
        _last[host] = t
    time.sleep(max(0.0, t - now))


def _read(r, until):
    """The whole body, or TimeoutError once the wall clock passes ``until`` (a socket timeout alone never trips on a
    server that keeps sending a few bytes), or IncompleteRead if fewer bytes came than Content-Length announced."""
    out = []
    while chunk := r.read(1 << 16):
        out.append(chunk)
        if time.monotonic() > until:
            raise TimeoutError("answer still incomplete at the time limit")
    b = b"".join(out)
    n = r.headers.get("Content-Length")
    if n is not None and n.isdigit() and len(b) != int(n):
        raise http.client.IncompleteRead(b, int(n) - len(b))
    return b


def save(path, data):
    """Write bytes (or text) to ``path`` through a temporary file of this process: a reader, or another process
    writing the same file, never sees a partial file (threads too: in field mode they often fetch the same tile)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def fetch(url, data=None, headers=None, timeout=None, retries=None, deadline=None, method=None):
    """Return the body of ``url`` (POST if ``data`` is given, unless ``method`` says otherwise: the MPC's get-obs wants a
    GET with a JSON body). Retries on network errors, HTTP 429 and 5xx with backoff 10, 20, 40 ... s (max 300 s); other HTTP errors raise at once. Each attempt has
    ``timeout`` seconds of wall clock (default ``timeout_s``), the whole call ``deadline`` seconds (default
    ``deadline_s``) including the waits: no retry starts after it. When the service never answers, it raises
    ServiceError naming the host, the attempts, the time and the last error."""
    host = urllib.parse.urlsplit(url).netloc
    _check(url, data)
    retries = settings["retries"] if retries is None else retries
    timeout = timeout or settings["timeout_s"]
    t0 = time.monotonic()
    end = t0 + float(deadline or settings["deadline_s"])
    err, k = None, 0
    for k in range(int(retries) + 1):
        _slot(host)[0].acquire()
        try:
            _wait_turn(host)
            left = end - time.monotonic()
            if left <= 0:
                break
            with _lock:
                COUNTS[host] = COUNTS.get(host, 0) + 1
            try:
                req = urllib.request.Request(url, data, {"User-Agent": user_agent(), **(headers or {})}, method=method)
                t = min(float(timeout), left)
                with urllib.request.urlopen(req, timeout=t) as r:
                    return _read(r, time.monotonic() + t)
            except urllib.error.HTTPError as e:
                if e.code != 429 and e.code < 500:
                    raise
                err = e
                halve(host, f"HTTP {e.code}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
                if isinstance(getattr(e, "reason", e), ssl.SSLCertVerificationError):
                    raise ServiceError(f"{host}: {e.reason}: this Python has no usable certificate bundle (README, "
                                       "Troubleshooting: certificate errors)") from None
                err = e
                if isinstance(e, TimeoutError) or "timed out" in repr(e):
                    halve(host, "timeout")
                elif isinstance(e, (http.client.IncompleteRead, ConnectionResetError)):
                    halve(host, "truncated" if isinstance(e, http.client.IncompleteRead) else "reset")
        finally:
            _release(host)
        wait = min(10 * 2 ** k, 300)
        if k == retries or time.monotonic() + wait >= end:
            break
        time.sleep(wait)
    raise ServiceError(f"{host}: no answer after {k + 1} attempt(s) in {time.monotonic() - t0:.0f} s (last error: {err!r}); "
                       "the service may be down: re-run later, cached data are kept")
