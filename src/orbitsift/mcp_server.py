"""Optional MCP server: the main OrbitSift commands as tools, JSON in and out.

    pip install "orbitsift[mcp]"
    orbitsift-mcp                       # stdio transport; register it in your MCP client

Each tool runs ``orbitsift <command> ... --json`` in a subprocess (so a long job or a crash never takes
the server down, and the results are exactly the CLI's, see docs/cli.md) and returns its JSON document.
Files are read and written relative to the server's working directory. Nothing is ever submitted to
the MPC: ``export_ades`` only writes a file for a human to review and submit.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parent.parent)


FLAGS = {"--tile", "--outdir", "--dist", "--ident", "--no-static", "--force", "--trk", "--samples", "--max-tiles", "--start",
         "--end", "--kyr", "--clones", "--myr", "-o", "--submitter", "--observers", "--links", "--controls", "--verify", "--mpcorb",
         "--allow-ids"}


def _cli(*args, dry_run=False):
    argv = [str(x) for x in args if x is not None] + ["--json"] + (["--dry-run"] if dry_run else [])
    bad = [x for x in argv if x.startswith("-") and x not in FLAGS | {"--json", "--dry-run"} and not _number(x)]
    if bad:                                         # a value from the client must not become an option
        return dict(schema="orbitsift/1", ok=False, exit_code=2,
                    error=dict(kind="bad_input", message=f"argument values may not start with '-': {bad}"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")])))
    p = subprocess.run([sys.executable, "-m", "orbitsift.cli", *argv], capture_output=True, text=True, env=env)
    try:
        return json.loads(p.stdout)
    except ValueError:                              # argparse errors (exit 2) print usage only
        return dict(schema="orbitsift/1", ok=False, exit_code=p.returncode,
                    error=dict(kind="bad_input" if p.returncode == 2 else "internal", message=p.stderr.strip()[-2000:]))


def _number(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def _flag(on, name):
    return name if on else None


def survey_tile(ra: float, dec: float, outdir: str = ".", ident: bool = False, static: bool = True,
                dist_min: float = 30.0, dist_max: float = 150.0, dry_run: bool = False, force: bool = False) -> dict:
    """Fetch, link and vet the 1x1 deg NSC DR2 tile containing (ra, dec) [deg]. Each link gets a verdict:
    survives, known:<designation>, vetoed:<reasons> or unchecked:<why>. Re-runs with the same inputs are
    skipped; dry_run reports the queries, MB and time first. Writes <tile>_links.json, <tile>_vet.json."""
    return _cli("run", "--tile", ra, dec, "--outdir", outdir, "--dist", dist_min, dist_max, _flag(ident, "--ident"),
                _flag(not static, "--no-static"), _flag(force, "--force"), dry_run=dry_run)


def fit_orbit(obs_psv: str, trk: str | None = None, samples: int = 0) -> dict:
    """Barycentric orbit of the observations in an ADES PSV file (elements, rms, short-arc warning; with
    samples > 0 the 5/50/95% ranges of a, e, i)."""
    return _cli("fit", obs_psv, *(["--trk", trk] if trk else []), "--samples", samples)


def precover(obs_psv: str, trk: str | None = None, max_tiles: int = 40, dry_run: bool = False) -> dict:
    """Search NSC DR2 for other nights of the object. Each candidate has a verdict consistent /
    not_consistent:<rules> (>= 2 new nights, rms <= 0.12", magnitudes consistent)."""
    return _cli("precover", obs_psv, *(["--trk", trk] if trk else []), "--max-tiles", max_tiles, dry_run=dry_run)


def forced_photometry(obs_psv: str, trk: str | None = None, start: str | None = None, end: str | None = None,
                      dry_run: bool = False) -> dict:
    """Forced PSF measurements on public archival DECam CCDs at the predicted positions (downloads one CCD
    per exposure, ~32 MB each: use dry_run first). Verdict consistent / not_consistent:<rules>."""
    return _cli("forced", obs_psv, *(["--trk", trk] if trk else []), *(["--start", start] if start else []),
                *(["--end", end] if end else []), dry_run=dry_run)


def libration(obs_psv: str, trk: str | None = None, kyr: float = 100.0, clones: int = 20) -> dict:
    """N-body Neptune-Trojan test of the orbit clones; verdict = the most common class (L4, L5, escaped, other)."""
    return _cli("libration", obs_psv, *(["--trk", trk] if trk else []), "--kyr", kyr, "--clones", clones)


def dynamical_class(obs_psv: str, trk: str | None = None, myr: float = 10.0, clones: int = 50) -> dict:
    """Dynamical class (resonant p:q, Centaur, scattering, detached, classical) of the orbit clones over a long REBOUND
    run (extra 'rebound'); verdict = the majority class, secure when >= 80% of the orbits agree. Minutes per object."""
    return _cli("classify", obs_psv, *(["--trk", trk] if trk else []), "--myr", myr, "--clones", clones)


def known_check(obs_psv: str, trk: str | None = None, clones: int = 40, mpcorb: bool = False, dry_run: bool = False) -> dict:
    """Designated objects compared at THEIR observed dates (catches one-opposition objects a cone at our dates misses):
    MPC bulk orbits (Distant.txt; mpcorb adds MPCORB.DAT.gz, ~80 MB), a local linkage, then a joint fit with their
    published rows. Verdict known:<designation>, possible:<designation> or none_found. Nothing about the object is sent;
    re-run after the MPC's daily updates."""
    return _cli("known-check", obs_psv, *(["--trk", trk] if trk else []), "--clones", clones, _flag(mpcorb, "--mpcorb"),
                dry_run=dry_run)


def lov_search(obs_psv: str, trk: str | None = None, start: str = "2012-09-01", end: str = "2019-12-31",
               controls: str = "1,2,3,4", verify: bool = False, dry_run: bool = False) -> dict:
    """Other seasons of a short-arc object in NSC DR2, along its line of variations, with rotated controls ("1,2,3,4",
    "" for none). Verdict strong / strong_not_clean / hit / no_hit; a hit is a locator. verify measures the best hit's
    points on their DECam CCDs (~32 MB download each: use dry_run first); a point whose download failed is 'failed'."""
    return _cli("lov", obs_psv, *(["--trk", trk] if trk else []), "--start", start, "--end", end, "--controls", controls,
                _flag(verify, "--verify"), dry_run=dry_run)


def export_ades(input_json: str, output_psv: str, submitter: str, observers: str, links: str | None = None,
                allow_ids: bool = False) -> dict:
    """Write the surviving links of a vet output, the accepted measurements of a forced output, or the new
    points of an extend output (one block per instrument and station) as an ADES PSV file, with warnings
    (singleton nights, astCat, skipped extend points). It never submits: a human reviews and
    submits the file. Links need allow_ids: their NSC object ids are sent to Data Lab (designated objects; for an
    undesignated candidate ask the user first)."""
    return _cli("export-ades", input_json, "-o", output_psv, "--submitter", submitter, "--observers", observers,
                *(["--links", links] if links else []), _flag(allow_ids, "--allow-ids"))


def list_plugins() -> dict:
    """Installed OrbitSift plugins (sources, vetters, commands, exporters) and whether they load."""
    return _cli("plugins")


TOOLS = (survey_tile, fit_orbit, precover, forced_photometry, libration, dynamical_class, known_check, lov_search, export_ades,
         list_plugins)


INSTRUCTIONS = (
    "Find TNOs, Neptune Trojans and Centaurs in public archival data. Use these tools rather than the orbitsift CLI; "
    "the rules below are complete, so there is no need to look for AGENTS.md (it is in the OrbitSift repository, not "
    "in your working directory). 1) Never submit anything to the MPC: export_ades only writes a file for a human. "
    "2) Never call a candidate an object, a discovery or new without: >= 2 new nights fitted with the arc at rms "
    "<= 0.12\" with a bound orbit, consistent magnitudes, and a known_check that finds nothing (known:<name> or "
    "possible:<name> means look at that object). 3) A 'survives' link is a candidate, not an object. 4) Do not "
    "publish positions or orbits of unreported candidates; report counts and classes. Use dry_run before anything "
    "that downloads CCDs or many tiles. export_ades with allow_ids sends NSC object ids to Data Lab: fine for a "
    "designated object, ask the user first for an undesignated candidate.")


def build():
    try:
        from mcp.server.mcpserver import MCPServer as Server        # mcp >= 2
    except ImportError:
        from mcp.server.fastmcp import FastMCP as Server            # mcp 1.x
    server = Server("orbitsift", instructions=INSTRUCTIONS)
    for f in TOOLS:
        server.tool()(f)
    return server


def main():
    try:
        server = build()
    except ImportError:
        print("orbitsift-mcp needs the MCP SDK: pip install 'orbitsift[mcp]'", file=sys.stderr)
        return 2
    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
