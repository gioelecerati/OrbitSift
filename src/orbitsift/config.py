"""Settings: built-in defaults, overridden by a TOML file, overridden by command-line flags.

The TOML file has the same layout as ``DEFAULTS`` (see docs/config.md). Sections ``link``, ``vet``,
``orbit``, ``precovery`` and ``forced`` are passed as keyword arguments to the functions of the same
name, so every key there is a parameter name of that function.
"""
import copy
import os
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

DEFAULTS = {
    "cache_dir": "",          # empty: platform cache directory (see cache_dir())
    "site": "W84",            # MPC observatory code of the images (W84 = DECam on the CTIO Blanco 4 m)
    "net": {"min_interval_s": 1.0, "max_concurrent": 2, "retries": 5, "timeout_s": 600, "deadline_s": 1800,
            "contact": "",        # User-Agent contact ('Name; email'); empty: ORBITSIFT_CONTACT, else ~/.orbitsift_contact
            "log": "",            # request log file; empty: <cache>/requests.log; "off": none
            "strict": False,      # send only requests on net.STRICT_ALLOW + allow
            "allow": []},         # extra allowlist patterns (regular expressions) for strict mode
    "catalog": {"tap_url": "https://datalab.noirlab.edu/tap/sync"},
    "link": {"dist_min": 30.0, "dist_max": 150.0, "dtmax": 40.0, "nmin": 4, "sig": 0.2, "dmag": 1.0},
    "vet": {"min_found_frac": 0.7, "cr_fwhm_ratio": 0.8, "cr_min_flagged": 2, "trail_min": 5, "static_radius": 1.0,
            "static_min_dt": 10.0,     # days: the static match must be seen this far from the detection
            "kepler_rms_max": 0.2, "ident_backend": "jpl",
            "ident_two_pass": True},
    "orbit": {"sigma": 0.15, "r_min": 15.0, "r_max": 200.0,
              "findorb_min_seasons": 2},   # fit --backend auto: Find_Orb from this many seasons (gaps > 120 d)
    "precovery": {"min_p": 0.02, "radius": 5.0, "link_radius": 4.0, "rms_max": 0.2},
    "forced": {"max_ext": 13.0, "start": "2012-09-01", "end": "", "min_snr": 5.0},
    "confirm": {"preset": "confirm_v2", "exposures": [], "registry": [], "ccd_cache": "", "streams": 1,
                "twins": 4, "bulk_ccds": 500, "backend": "internal", "rule": {}},
    "ades": {"submitter": "", "email": "", "measurers": [], "observers": [], "trksub_prefix": "OS",
             "design": "Reflector", "aperture": 4.0, "detector": "CCD", "comment": []},
}

_cache_override = None


def load(path=None):
    """Defaults merged with a TOML file: ``path``, else ``./orbitsift.toml`` if present."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is None and Path("orbitsift.toml").exists():
        path = "orbitsift.toml"
    if path:
        with open(path, "rb") as f:
            user = tomllib.load(f)
        for k, v in user.items():
            if k not in cfg:
                raise ValueError(f"{path}: unknown setting '{k}'")
            if isinstance(v, dict):
                unknown = set(v) - set(cfg[k])
                if unknown:
                    raise ValueError(f"{path}: unknown key(s) in [{k}]: {', '.join(sorted(unknown))}")
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def apply(cfg):
    """Push network and cache settings into the modules that use them."""
    global _cache_override
    from . import catalog, net
    net.settings.update(cfg["net"])
    catalog.TAP_URL = cfg["catalog"]["tap_url"]
    _cache_override = cfg["cache_dir"] or None


def cache_dir():
    """Cache directory: --cache-dir / config, else $ORBITSIFT_CACHE, else the platform user cache dir."""
    d = _cache_override or os.environ.get("ORBITSIFT_CACHE")
    if not d:
        if sys.platform == "darwin":
            d = Path.home() / "Library" / "Caches" / "orbitsift"
        elif os.name == "nt":
            d = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "orbitsift" / "Cache"
        else:
            d = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "orbitsift"
    d = Path(d).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d
