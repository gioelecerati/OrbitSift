"""Plugins: extra detection sources, vetters, CLI commands and exporters, found through package entry points.

A plugin is any installed distribution that declares entry points in the groups below (see
docs/plugins.md and examples/plugin). Each entry point names an object, or a class that is called with no
arguments, with ``api_version == API_VERSION`` and the methods of its protocol. The entry-point name is
the plugin's name. Plugins with another API version, missing methods or an import error are listed by
``orbitsift plugins`` with the reason and otherwise ignored.
"""
import functools
from importlib.metadata import entry_points
from typing import Protocol

API_VERSION = 1


class Source(Protocol):
    """Single-night detections from another catalogue, for ``link --source NAME``."""
    api_version: int

    def detections(self, box: list) -> dict:
        """box [ra0, ra1, dec0, dec1] (deg) -> dict of equal-length arrays as ``catalog.detections``:
        ra, dec (deg), mjd (UTC), V (mag), night (int), id (str), static sources already removed."""


class Vetter(Protocol):
    """An extra check on vetted links (``vet``, ``run``). It can only add vetoes or flags."""
    api_version: int

    def check(self, link: dict, ctx: dict) -> dict:
        """link: one link with its core ``vet`` block (a copy); ctx: the document without its links (box,
        site, params, tile). Returns {"veto": bool, "reason": str, "flags": [str], ...} (all optional)."""


class Command(Protocol):
    """An extra ``orbitsift`` subcommand (``help``: optional one-line description)."""
    api_version: int

    def add_arguments(self, parser) -> None:
        """Add the command's options to its argparse parser (--json, --dry-run, --force exist already)."""

    def run(self, args, cfg: dict) -> dict:
        """Do the work; return the JSON result with a "verdict" (exit code 1 if it starts with no_ / not_)."""


class Exporter(Protocol):
    """A writer for ``orbitsift export --format NAME`` (input: a vet or forced output document)."""
    api_version: int

    def export(self, doc: dict, path: str, cfg: dict) -> dict:
        """Write ``path``; return a JSON result (e.g. {"rows": n}). Never send anything anywhere."""


GROUPS = {"sources": Source, "vetters": Vetter, "commands": Command, "exporters": Exporter}
METHODS = {"sources": ("detections",), "vetters": ("check",), "commands": ("add_arguments", "run"), "exporters": ("export",)}


@functools.cache
def _scan():
    found = []
    for group, proto in GROUPS.items():
        for ep in entry_points(group=f"orbitsift.{group}"):
            rec = dict(group=group, name=ep.name, value=ep.value, dist=ep.dist.name if ep.dist else None,
                       version=ep.dist.version if ep.dist else None, api_version=None, status="ok", reason=None)
            obj = None
            try:
                obj = ep.load()
                obj = obj() if isinstance(obj, type) else obj
                rec["api_version"] = getattr(obj, "api_version", None)
                if rec["api_version"] != API_VERSION:
                    rec.update(status="incompatible", reason=f"api_version {rec['api_version']}, this orbitsift supports {API_VERSION}")
                elif any(not callable(getattr(obj, m, None)) for m in METHODS[group]):
                    miss = [m for m in METHODS[group] if not callable(getattr(obj, m, None))]
                    rec.update(status="incompatible", reason=f"not a {proto.__name__}: missing {', '.join(miss)}")
            except Exception as e:
                rec.update(status="error", reason=f"{type(e).__name__}: {e}")
            found.append((rec, obj if rec["status"] == "ok" else None))
    return tuple(found)


def report():
    """Every plugin entry point found: [dict(group, name, value, dist, version, api_version, status, reason)]."""
    return [dict(r) for r, _ in _scan()]


def get(group):
    """{name: object} of the working plugins of a group ('sources', 'vetters', 'commands', 'exporters')."""
    return {r["name"]: o for r, o in _scan() if r["group"] == group and o is not None}


def fingerprint(group):
    """[(name, dist, version)] of a group's working plugins: part of the inputs key of outputs they affect."""
    return [(r["name"], r["dist"], r["version"]) for r, o in _scan() if r["group"] == group and o is not None]


def refresh():
    """Forget the scan (after installing a plugin in a running process, and in tests)."""
    _scan.cache_clear()
