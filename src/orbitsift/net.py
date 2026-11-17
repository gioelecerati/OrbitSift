"""HTTP GET/POST with retries, exponential backoff and a per-host politeness limit.

Every web service used here (Data Lab TAP, NOIRLab Astro Data Archive, Gaia TAP, JPL) is shared by
many people: requests to one host are spaced by ``min_interval_s`` and at most ``max_concurrent``
run at once in this process (fewer for hosts in ``host_concurrent``).
"""
import http.client
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__

settings = {"min_interval_s": 1.0, "max_concurrent": 2, "retries": 5, "timeout_s": 600, "deadline_s": 1800}
# hosts that need a lower limit: JPL sb_ident answers a second concurrent request from one address with 503
host_concurrent = {"ssd-api.jpl.nasa.gov": 1}
USER_AGENT = f"orbitsift/{__version__}"
# What a request may say about a target: "field" (default) sends only field-level positions (the 1 deg tile of
# ``tiles.tile``, exposure IDs); "exact" sends the exact position/orbit, as before 17 Nov 2026: designated objects only.
OUTBOUND = os.environ.get("ORBITSIFT_OUTBOUND", "field")



class ServiceError(RuntimeError):
    """A web service answered, but with an error instead of data (e.g. a TAP error document)."""


class OutboundBlocked(RuntimeError):
    """A request would send a target's exact position or orbit while OUTBOUND is "field"."""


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
_slots = {}


def _slot(host):
    with _lock:
        if host not in _slots:
            _slots[host] = threading.BoundedSemaphore(min(int(settings["max_concurrent"]), host_concurrent.get(host, 1 << 30)))
        return _slots[host]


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
    writing the same file, never sees a partial file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def fetch(url, data=None, headers=None, timeout=None, retries=None, deadline=None, method=None):
    """Return the body of ``url`` (POST if ``data`` is given, unless ``method`` says otherwise: the MPC's get-obs wants a
    GET with a JSON body). Retries on network errors, HTTP 429 and 5xx with backoff 10, 20, 40 ... s (max 300 s); other HTTP errors raise at once. Each attempt has
    ``timeout`` seconds of wall clock (default ``timeout_s``), the whole call ``deadline`` seconds (default
    ``deadline_s``) including the waits: no retry starts after it. When the service never answers, it raises
    ServiceError naming the host, the attempts, the time and the last error."""
    host = urllib.parse.urlsplit(url).netloc
    retries = settings["retries"] if retries is None else retries
    timeout = timeout or settings["timeout_s"]
    t0 = time.monotonic()
    end = t0 + float(deadline or settings["deadline_s"])
    err, k = None, 0
    for k in range(int(retries) + 1):
        with _slot(host):
            _wait_turn(host)
            left = end - time.monotonic()
            if left <= 0:
                break
            try:
                req = urllib.request.Request(url, data, {"User-Agent": USER_AGENT, **(headers or {})}, method=method)
                t = min(float(timeout), left)
                with urllib.request.urlopen(req, timeout=t) as r:
                    return _read(r, time.monotonic() + t)
            except urllib.error.HTTPError as e:
                if e.code != 429 and e.code < 500:
                    raise
                err = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
                err = e
        wait = min(10 * 2 ** k, 300)
        if k == retries or time.monotonic() + wait >= end:
            break
        time.sleep(wait)
    raise ServiceError(f"{host}: no answer after {k + 1} attempt(s) in {time.monotonic() - t0:.0f} s (last error: {err!r}); "
                       "the service may be down: re-run later, cached data are kept")
