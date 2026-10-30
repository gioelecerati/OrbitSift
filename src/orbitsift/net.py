"""HTTP GET/POST with retries, exponential backoff and a per-host politeness limit.

Every web service used here (Data Lab TAP, NOIRLab Astro Data Archive, Gaia TAP, JPL) is shared by
many people: requests to one host are spaced by ``min_interval_s`` and at most ``max_concurrent``
run at once in this process (fewer for hosts in ``host_concurrent``).
"""
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__

settings = {"min_interval_s": 1.0, "max_concurrent": 2, "retries": 5, "timeout_s": 600}
# hosts that need a lower limit: JPL sb_ident answers a second concurrent request from one address with 503
host_concurrent = {"ssd-api.jpl.nasa.gov": 1}
USER_AGENT = f"orbitsift/{__version__}"



class ServiceError(RuntimeError):
    """A web service answered, but with an error instead of data (e.g. a TAP error document)."""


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


def fetch(url, data=None, headers=None, timeout=None, retries=None):
    """Return the body of ``url`` (POST if ``data`` is given). Retries on network errors, HTTP 429 and
    5xx with backoff 10, 20, 40 ... s (max 300 s); other HTTP errors raise at once."""
    host = urllib.parse.urlsplit(url).netloc
    retries = settings["retries"] if retries is None else retries
    timeout = timeout or settings["timeout_s"]
    err = None
    for k in range(int(retries) + 1):
        with _slot(host):
            _wait_turn(host)
            try:
                req = urllib.request.Request(url, data, {"User-Agent": USER_AGENT, **(headers or {})})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code != 429 and e.code < 500:
                    raise
                err = e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                err = e
        if k < retries:
            time.sleep(min(10 * 2 ** k, 300))
    raise err
