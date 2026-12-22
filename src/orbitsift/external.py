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


def _state_vector(txt):
    """The state [AU, AU/d] of an elements.txt (at the epoch of its elements), in the frame of covar.json; None without one."""
    m = re.search(r"^# State vector \(heliocentric equatorial J2000\):\s*\n#(.*) AU\s*\n#(.*) mAU/day", txt, re.M)
    x = [[float(q) for q in re.findall(r"[-+]?\d+\.\d+", g)] for g in m.groups()] if m else []
    if [len(q) for q in x] != [3, 3]:
        return None
    return np.r_[orbit.ECL @ np.array(x[0]), orbit.ECL @ np.array(x[1]) / 1e3]


def _internal_cov(obs, used, sig, s, t0, site):
    """Linearised covariance (as the internal fit's) of the barycentric state ``s`` at ``t0``, from the rows Find_Orb kept."""
    k = [o for o, u in zip(obs, used) if u]
    col = [[o[c] for o in k] for c in ("mjd", "ra", "dec")] + [sig[used].mean(1), [o.get("stn") or site for o in k]]
    o0 = orbit.Arc(*col).o0
    l = s[:3] - o0
    ref = t0, o0, float(np.degrees(np.arctan2(l[1], l[0])) % 360), float(np.degrees(np.arcsin(l[2] / np.linalg.norm(l))))
    arc = orbit.Arc(*col, ref=ref)
    return orbit._orbit(arc, arc.to_p6(s[:3], s[3:])).cov


def findorb_fit(obs, sigma=0.15, site="W84", epoch=None, timeout=600, seed=None):
    """Fit observations (dicts as ``ades.read``: mjd, ra, dec, rmsRA, rmsDec, stn, astCat) with Find_Orb.

    Weights: each row's rmsRA/rmsDec, else ``sigma`` ["]. Everything else is Find_Orb's own settings (its
    environ.dat: JPL ephemeris, perturbers, 3-sigma outlier rejection); a fit without a JPL DE ephemeris is
    refused. (Settings are not passed on fo's command line: fo writes them back into environ.dat.)
    ``epoch`` (JD) is where its own elements are shown. -> (orbit.Orbit at Find_Orb's fit epoch, with the
    residuals of every row, rejected ones included, as the internal fit; info dict), or None if fo finds no
    orbit. On short arcs (days) Find_Orb uses statistical ranging and writes no covar.json: the state then comes from its
    elements.txt and the covariance is the linearised one of the internal fit at that orbit (info["findorb"]
    ["covariance"] "internal", else "findorb"). ``seed``: Find_Orb's own start (info["findorb"]["seed"] of an earlier
    fit: epoch and its state vector as in covar.json), passed as fo -v."""
    fo = findorb_exe()
    obs = sorted(obs, key=lambda o: o["mjd"])
    with tempfile.TemporaryDirectory(prefix="orbitsift-fo-") as d:
        rows = [ades.row("fit", o["mjd"], o["ra"], o["dec"], o.get("rmsRA") or sigma, o.get("rmsDec") or sigma, None, None,
                         None, stn=o.get("stn") or site, ast_cat=o.get("astCat") or "UNK") for o in obs]
        Path(d, "obs.psv").write_text("# version=2017\n" + ades.column_line() + "\n" + "\n".join(rows) + "\n")
        env = os.environ.get("ORBITSIFT_FINDORB_ENV")         # a Find_Orb settings file for this run (fo -D)
        p = subprocess.run([fo, "obs.psv", "-O", d] + ([f"-tE{epoch:.6f}"] if epoch else []) + (["-D", env] if env else [])
                           + ([f"-v{seed[0]:.6f}," + ",".join(f"{q:.12f}" for q in seed[1:])] if seed else []), cwd=d, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
        if p.returncode:
            raise RuntimeError(f"fo exited with {p.returncode}: {(p.stdout + p.stderr)[-500:]}")
        try:
            cv = Path(d, "covar.json")
            cv = json.loads(cv.read_text()) if cv.is_file() else None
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
    ranging = cv is None
    if ranging:
        cv = dict(epoch=tot["elements"]["epoch"], state_vect=_state_vector(txt))
        if cv["state_vect"] is None:
            raise RuntimeError("fo wrote neither covar.json nor a heliocentric state vector in elements.txt")
    t0 = float(cv["epoch"])                 # TT; TDB differs by < 2 ms
    s = orbit.convert(np.array(cv["state_vect"]), t0, orbit.EQUATORIAL, orbit.BARYCENTRIC, orbit.ECLIPTIC, orbit.HELIOCENTRIC)
    E = np.kron(np.eye(2), orbit.ECL.T)     # ecliptic -> equatorial axes, positions and velocities
    res = -np.array([[r["dRA"], r["dDec"]] for r in R])          # computed - observed, as Arc.residuals
    sig = np.array([[r["sigma_1"], r["sigma_2"]] for r in R])
    used = np.array([bool(r["incl"]) for r in R])
    if ranging and used.sum() < 3:          # no orbit: fo still writes a placeholder (a 2.2, e 0) that uses no row
        return None
    el = tot["elements"]
    cov = _internal_cov(obs, used, sig, s, t0, site) if ranging else E @ np.array(cv["covar"]) @ E.T
    o = orbit.Orbit(s[:3], s[3:], t0, cov, float(((res[used] / sig[used]) ** 2).sum()), len(obs),
                    float(np.sqrt(np.mean(res ** 2))), float(np.ptp([q["mjd"] for q in obs])), res)
    info = dict(backend="findorb", findorb=dict(
        version=tot["Find_Orb_version_iso"][:10], covariance="internal" if ranging else "findorb", ephemeris=pert[2].strip(), perturbers=pert[1], n_used=int(used.sum()),
        n_rejected=int((~used).sum()), rejected=np.flatnonzero(~used).tolist(), seed=[float(cv["epoch"])] + list(cv["state_vect"]), rms_used_arcsec=el.get("rms_residual"),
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


DE440S = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"


def rebound_classes_run(epoch, state, cov, years=1e7, nclones=50, seed=20261103, infl=1.0, step_yr=250.0, kernel=None):
    """Long REBOUND run for dynamical classes: the nominal orbit and ``nclones`` clones drawn from ``cov`` (x infl^2),
    heliocentric ecliptic J2000 state [AU, AU/d] at ``epoch`` (JD TDB; Find_Orb's covariance frame). Sun with Mercury..Mars
    lumped at their centre of mass, Jupiter..Neptune system barycentres, DE440 GMs and states (``kernel``: a de440s.bsp
    path, default downloaded once into <cache>/de440s.bsp through ``net.fetch``). MERCURIUS (WHFast, IAS15 within 3 Hill radii), step P_Jup/25
    (P_Jup/50 if the nominal q < 25 AU); barycentric elements every ``step_yr``; particles beyond 2000 AU or inside 4 AU
    are removed. -> dict(a, e, i, lam, pom (n_out, n), lamN (n_out,), t_rm (n,) [yr, nan = kept], step_yr, dt_days, q0, dE)
    for ``dynamics.classify``."""
    try:
        import rebound
    except ImportError:
        raise ValueError("REBOUND is not installed: pip install 'orbitsift[rebound]'") from None
    from jplephem.spk import SPK
    if kernel is None:                                  # through net.fetch: contact header and request log
        from . import config, net
        kernel = config.cache_dir() / "de440s.bsp"
        if not kernel.exists():
            net.save(kernel, net.fetch(DE440S, timeout=1800))
        kernel = str(kernel)
    C = (np.asarray(cov, float) + np.asarray(cov, float).T) / 2
    w, V = np.linalg.eigh(C)
    C = V @ np.diag(np.clip(w, 0, None)) @ V.T * infl ** 2
    x0 = np.asarray(state, float)
    clones = np.vstack([x0, np.random.default_rng(seed).multivariate_normal(x0, C, nclones)])
    au, eps = 149597870.7, np.radians(84381.448 / 3600)
    R = np.array([[1, 0, 0], [0, np.cos(eps), np.sin(eps)], [0, -np.sin(eps), np.cos(eps)]])
    GM = {10: 2.9591220828411951e-04, 1: 4.9125001948893182e-11, 2: 7.2434523326441187e-10, 3: 8.9970113929473456e-10,
          4: 9.5495488297258119e-11, 5: 2.8253458252257917e-07, 6: 8.4597059933762903e-08, 7: 1.2920265649682399e-08,
          8: 1.5243573478851939e-08}                      # DE440 [AU^3/d^2]: Sun, Mercury..Mars, Jupiter..Neptune systems
    k = SPK.open(kernel)
    try:
        def st(b):
            p, v = k[0, b].compute_and_differentiate(epoch)
            return np.concatenate([R @ p, R @ v]) / au
        S = {b: st(b) for b in GM}
    finally:
        k.close()
    inner = [10, 1, 2, 3, 4]
    m0 = sum(GM[b] for b in inner)
    s0 = sum(GM[b] * S[b] for b in inner) / m0
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.add(m=m0, x=s0[0], y=s0[1], z=s0[2], vx=s0[3], vy=s0[4], vz=s0[5])
    for b in (5, 6, 7, 8):
        s = S[b]
        sim.add(m=GM[b], x=s[0], y=s[1], z=s[2], vx=s[3], vy=s[4], vz=s[5])
    sim.N_active, sim.testparticle_type = 5, 0
    for x in clones:
        s = x + S[10]
        sim.add(x=s[0], y=s[1], z=s[2], vx=s[3], vy=s[4], vz=s[5])
    sim.move_to_com()
    o5 = sim.particles[5].orbit(primary=sim.particles[0])
    q0 = o5.a * (1 - o5.e)
    sim.integrator = "mercurius"
    sim.dt = 4332.59 / (50.0 if q0 < 25 else 25.0)
    sim.integrator.r_crit_hill = 3
    alive = list(range(len(clones)))                        # alive[k] = clone index of sim.particles[5 + k]
    E0 = sim.energy()
    step = step_yr * 365.25
    nout, n = int(years * 365.25 / step) + 1, len(clones)
    A = {q: np.full((nout, n), np.nan, np.float32) for q in ("a", "e", "i", "lam", "pom")}
    lamN = np.full(nout, np.nan, np.float32)
    t_rm = np.full(n, np.nan)
    for j in range(nout):
        sim.integrate(j * step, exact_finish_time=0)
        bc = sim.com()
        lamN[j] = sim.particles[4].orbit(primary=bc).l
        gone = []
        for kk, i in enumerate(alive):
            p = sim.particles[5 + kk]
            h = p - sim.particles[0]
            r = (h.x ** 2 + h.y ** 2 + h.z ** 2) ** .5
            if r > 2000 or r < 4:
                gone.append(kk)
                t_rm[i] = sim.t / 365.25
                continue
            o = p.orbit(primary=bc)
            A["a"][j, i], A["e"][j, i], A["i"][j, i], A["lam"][j, i], A["pom"][j, i] = o.a, o.e, np.degrees(o.inc), o.l, o.pomega
        for kk in sorted(gone, reverse=True):
            sim.remove(5 + kk)
            del alive[kk]
        if sim.N <= 5:
            break
    return dict(A, lamN=lamN, t_rm=t_rm, step_yr=step_yr, dt_days=sim.dt, q0=q0, dE=abs((sim.energy() - E0) / E0),
                rebound=rebound.__version__)
