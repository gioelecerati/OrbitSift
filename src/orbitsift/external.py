"""Optional published backends: Find_Orb (B. Gray, Project Pluto) for orbit fits and REBOUND (Rein & Liu
2012; WHFast, Rein & Tamayo 2015) for the N-body integration of the libration test.

Both are GPL and neither is part of OrbitSift: Find_Orb is run as a separate program (``fo``, found through
$ORBITSIFT_FINDORB or PATH), REBOUND is imported only when asked for (extra ``rebound``). The internal
fitter and integrator stay the defaults.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import ades, orbit

FINDORB_URL = "https://www.projectpluto.com/find_orb.htm"
NAMES = {"a": "a", "e": "e", "i": "i", "node": "asc_node", "peri": "arg_per", "M": "M"}   # ours: Find_Orb's total.json


def findorb_exe():
    """Path of Find_Orb's ``fo``: $ORBITSIFT_FINDORB, else ``fo`` on PATH."""
    p = os.environ.get("ORBITSIFT_FINDORB") or shutil.which("fo")
    if not p or not Path(p).is_file():
        raise FileNotFoundError(f"Find_Orb 'fo' not found: build it ({FINDORB_URL}) and set ORBITSIFT_FINDORB=/path/to/fo "
                                "or put fo on PATH")
    return p


def findorb_fit(obs, sigma=0.15, site="W84", epoch=None, timeout=600):
    """Fit observations (dicts as ``ades.read``: mjd, ra, dec, rmsRA, rmsDec, stn, astCat) with Find_Orb.

    Weights: each row's rmsRA/rmsDec, else ``sigma`` ["]. Everything else is Find_Orb's own settings (its
    environ.dat: JPL ephemeris, perturbers, 3-sigma outlier rejection); a fit without a JPL DE ephemeris is
    refused. (Settings are not passed on fo's command line: fo writes them back into environ.dat.)
    ``epoch`` (JD) is where its own elements are shown. -> (orbit.Orbit at Find_Orb's fit epoch, with the
    residuals of every row, rejected ones included, as the internal fit; info dict), or None if fo finds no
    orbit."""
    fo = findorb_exe()
    obs = sorted(obs, key=lambda o: o["mjd"])
    with tempfile.TemporaryDirectory(prefix="orbitsift-fo-") as d:
        rows = [ades.row("fit", o["mjd"], o["ra"], o["dec"], o.get("rmsRA") or sigma, o.get("rmsDec") or sigma, None, None,
                         None, stn=o.get("stn") or site, ast_cat=o.get("astCat") or "UNK") for o in obs]
        Path(d, "obs.psv").write_text("# version=2017\n" + ades.column_line() + "\n" + "\n".join(rows) + "\n")
        p = subprocess.run([fo, "obs.psv", "-O", d] + ([f"-tE{epoch:.6f}"] if epoch else []), cwd=d, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
        if p.returncode:
            raise RuntimeError(f"fo exited with {p.returncode}: {(p.stdout + p.stderr)[-500:]}")
        try:
            cv = json.loads(Path(d, "covar.json").read_text())
            tot = next(iter(json.loads(Path(d, "total.json").read_text())["objects"].values()))
            txt = Path(d, "elements.txt").read_text()
        except FileNotFoundError:
            return None
    pert = re.search(r"^# Perturbers: (\S+) .*;\s*(.*)$", txt, re.M)
    if not pert or "not using" in pert[2]:
        raise FileNotFoundError("Find_Orb ran without a JPL DE ephemeris: set JPL_FILENAME (and LINUX_JPL_FILENAME) in "
                                f"~/.find_orb/environ.dat to a DE440 file ({FINDORB_URL}#de_eph)")
    R = sorted(tot["observations"]["residuals"], key=lambda r: r["JD"])
    if len(R) != len(obs):
        raise RuntimeError(f"fo returned {len(R)} residuals for {len(obs)} observations")
    t0 = float(cv["epoch"])                 # TT; TDB differs by < 2 ms
    s = orbit.convert(np.array(cv["state_vect"]), t0, orbit.EQUATORIAL, orbit.BARYCENTRIC, orbit.ECLIPTIC, orbit.HELIOCENTRIC)
    E = np.kron(np.eye(2), orbit.ECL.T)     # ecliptic -> equatorial axes, positions and velocities
    res = -np.array([[r["dRA"], r["dDec"]] for r in R])          # computed - observed, as Arc.residuals
    sig = np.array([[r["sigma_1"], r["sigma_2"]] for r in R])
    used = np.array([bool(r["incl"]) for r in R])
    el = tot["elements"]
    o = orbit.Orbit(s[:3], s[3:], t0, E @ np.array(cv["covar"]) @ E.T, float(((res[used] / sig[used]) ** 2).sum()), len(obs),
                    float(np.sqrt(np.mean(res ** 2))), float(np.ptp([q["mjd"] for q in obs])), res)
    info = dict(backend="findorb", findorb=dict(
        version=tot["Find_Orb_version_iso"][:10], ephemeris=pert[2].strip(), perturbers=pert[1], n_used=int(used.sum()),
        n_rejected=int((~used).sum()), rejected=np.flatnonzero(~used).tolist(), rms_used_arcsec=el.get("rms_residual"),
        weighted_rms=el.get("weighted_rms_residual"), elements_helio=dict(
            epoch_jd_tt=el["epoch"], **{k: el.get(f) for k, f in NAMES.items()}, sigma={k: el.get(f + " sigma") for k, f in NAMES.items()})))
    return o, info


def rebound_integrate(t0, states, years, dt_out=20.0, steps_per_jupiter=25):
    """``dynamics.integrate`` with REBOUND's WHFast (corrector 11) instead of DOP853: the same bodies, masses,
    initial planet states and output (dict t [yr], x, v (n_out, 5 + n, 3) ecliptic barycentric). The step is
    about P_Jupiter / ``steps_per_jupiter`` and divides ``dt_out``, so samples fall on steps."""
    try:
        import rebound
    except ImportError:
        raise ValueError("REBOUND is not installed: pip install 'orbitsift[rebound]'") from None
    from .dynamics import GMP, planets
    states = np.atleast_2d(states)
    n = len(states)
    Xp, Wp = planets(t0)
    sim = rebound.Simulation()
    sim.G = 1.0                                                   # masses are GM [AU^3/d^2], time in days
    for m, x, v in zip(GMP, Xp, Wp):
        sim.add(m=m, x=x[0], y=x[1], z=x[2], vx=v[0], vy=v[1], vz=v[2])
    for x, v in zip(states[:, :3] @ orbit.ECL.T, states[:, 3:] @ orbit.ECL.T):
        sim.add(x=x[0], y=x[1], z=x[2], vx=v[0], vy=v[1], vz=v[2])
    sim.N_active, sim.testparticle_type = 5, 0
    step = dt_out * 365.25
    sim.integrator = "whfast"
    sim.dt = step / np.ceil(step / (4332.59 / steps_per_jupiter))
    ri = getattr(sim, "ri_whfast", None) or sim.integrator      # REBOUND 4 / 5
    ri.safe_mode, ri.corrector = 0, 11
    te = np.arange(0, years * 365.25 + 1e-6, step)
    X, V = np.empty((len(te), 5 + n, 3)), np.empty((len(te), 5 + n, 3))
    for k, t in enumerate(te):
        sim.integrate(t - sim.dt / 2, exact_finish_time=0)     # the step that lands on t
        sim.serialize_particle_data(xyz=X[k], vxvyvz=V[k])
    return dict(t=te / 365.25, x=X, v=V, rebound=rebound.__version__)
