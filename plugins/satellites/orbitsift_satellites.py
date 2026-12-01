"""OrbitSift plugin: orbits of objects bound to a giant planet (irregular satellites), their ephemerides, and the
known moons near them.

Commands (``pip install ./plugins/satellites``; see README.md there):

    orbitsift satfit OBS --planet saturn [--ephem TIMES --site 807]   # fit, binding check, ephemeris
    orbitsift satmoons OBS --planet saturn                           # known moons near the rows (JPL Horizons)

Model: the Sun and the eight planetary system barycentres from JPL DE440s as massive bodies, the object a test
particle, REBOUND IAS15; ICRS barycentric states [AU, AU/d], times JD TDB inside, UTC at the interface; light time and
the observer's topocentre (``orbitsift.orbit.observer``). The fit is a search on distance and radial velocity at the
season with most rows, restricted to states bound to the planet inside ``hill_max`` Hill radii; least squares from the
best ``nstart`` grid states, adding the other seasons one at a time (nearest first). The result says how many starts
reached the same orbit, the planetocentric elements and whether the orbit stays bound over the arc (energy, fraction
of the Hill radius). Nothing about the object is sent anywhere: ``satmoons`` asks Horizons for the moons' positions at
the rows' times and sites only, and computes the separations here.
"""
import csv
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from orbitsift import ades, config, net, orbit

PLANETS = {"jupiter": 5, "saturn": 6, "uranus": 7, "neptune": 8}
# DE440 GM [AU^3/d^2]: Sun (NAIF 10), Mercury..Mars, Jupiter..Neptune system barycentres
GM = {10: 2.9591220828411951e-04, 1: 4.9125001948893182e-11, 2: 7.2434523326441187e-10, 3: 8.9970113929473456e-10,
      4: 9.5495488297258119e-11, 5: 2.8253458252257917e-07, 6: 8.4597059933762903e-08, 7: 1.2920265649682399e-08,
      8: 1.5243573478851939e-08}
DE440S = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
C = orbit.C_AU_D
SCALE = np.r_[np.full(3, 1e-3), np.full(3, 1e-5)]          # step scale of the state (AU, AU/d)


# ---------------------------------------------------------------- ephemeris and model
class DE:
    """Barycentric ICRS position, velocity [AU, AU/d] of a NAIF body (1-8 system barycentres, 10 Sun) at JD TDB."""

    def __init__(self, path=None):
        from jplephem.spk import SPK
        self.spk = SPK.open(str(kernel_path(path)))

    def __call__(self, body, jd):
        p, v = self.spk[0, body].compute_and_differentiate(jd)
        return p / orbit.AU_KM, v / orbit.AU_KM


def kernel_path(path=None):
    """de440s.bsp: ``path``, else <cache>/de440s.bsp, else astropy's cached copy, else downloaded once (net.fetch)."""
    if path:
        return Path(path)
    p = config.cache_dir() / "de440s.bsp"
    if not p.exists():
        try:
            from astropy.utils.data import download_file, is_url_in_cache
            if is_url_in_cache(DE440S):
                return Path(download_file(DE440S, cache=True))
        except ImportError:
            pass
        net.save(p, net.fetch(DE440S, timeout=1800))
    return p


def hill(eph, body, jd):
    """Hill radius [AU] of a planet at jd (its distance from the Sun at that time)."""
    p, _ = eph(body, jd)
    s, _ = eph(10, jd)
    return float(np.linalg.norm(p - s) * (GM[body] / (3 * GM[10])) ** (1 / 3))


def propagate(eph, states, jd0, tq):
    """Test particles (n, 6) at jd0 -> states (n, len(tq), 6) at the times tq (JD TDB), any order."""
    import rebound
    states, tq = np.atleast_2d(states), np.asarray(tq, float)
    out = np.zeros((len(states), len(tq), 6))
    order = np.argsort(tq)
    for fwd in (True, False):
        sel = [k for k in order if (tq[k] >= jd0) == fwd]
        if not fwd:
            sel = sel[::-1]
        if not sel:
            continue
        sim = rebound.Simulation()
        sim.G, sim.integrator, sim.t = 1.0, "ias15", jd0
        for b in (10, 1, 2, 3, 4, 5, 6, 7, 8):
            p, v = eph(b, jd0)
            sim.add(m=GM[b], x=p[0], y=p[1], z=p[2], vx=v[0], vy=v[1], vz=v[2])
        sim.N_active, sim.testparticle_type = 9, 0
        for s in states:
            sim.add(x=s[0], y=s[1], z=s[2], vx=s[3], vy=s[4], vz=s[5])
        buf = np.zeros(sim.N * 6)
        for k in sel:
            sim.integrate(tq[k], exact_finish_time=1)
            sim.serialize_particle_data(xyzvxvyvz=buf)
            out[:, k] = buf.reshape(sim.N, 6)[9:]
    return out


class Obs:
    """Rows (dict mjd UTC, ra, dec [deg], stn) with their observer positions and the planet's light time."""

    def __init__(self, rows, eph, body):
        self.rows = rows
        self.mjd = np.array([r["mjd"] for r in rows], float)
        self.jd, self.o = np.zeros(len(rows)), np.zeros((len(rows), 3))
        for s in {r["stn"] for r in rows}:
            k = np.array([r["stn"] == s for r in rows])
            self.jd[k], self.o[k] = orbit.observer(self.mjd[k], s)
        self.ra, self.dec = np.radians([r["ra"] for r in rows]), np.radians([r["dec"] for r in rows])
        self.tau = np.array([np.linalg.norm(eph(body, j)[0] - o) / C for j, o in zip(self.jd, self.o)])


def directions(eph, states, jd0, O):
    """Astrometric unit vectors (n, rows, 3) of the states at the rows (light time to first order about the planet's)."""
    pv = propagate(eph, states, jd0, O.jd - O.tau)
    r = pv[..., :3] - O.o[None]
    d = np.linalg.norm(r, axis=-1)
    r = r - pv[..., 3:] * (d / C - O.tau[None])[..., None]
    return r / np.linalg.norm(r, axis=-1)[..., None]


def radec(u):
    return np.degrees(np.arctan2(u[..., 1], u[..., 0])) % 360, np.degrees(np.arcsin(np.clip(u[..., 2], -1, 1)))


def resid(eph, states, jd0, O):
    """Observed minus computed (n, rows, 2) [arcsec]: dRA cos(Dec), dDec."""
    u = directions(eph, states, jd0, O)
    ra, de = np.arctan2(u[..., 1], u[..., 0]), np.arcsin(np.clip(u[..., 2], -1, 1))
    dra = ((O.ra[None] - ra + np.pi) % (2 * np.pi) - np.pi) * np.cos(O.dec[None])
    return np.degrees(np.stack([dra, O.dec[None] - de], -1)) * 3600


def lsq(eph, x0, jd0, O):
    """Least squares of one state on the rows; the Jacobian from one propagation of 7 particles."""
    h = SCALE * 1e-4

    def f(x):
        return resid(eph, x[None], jd0, O)[0].ravel()

    def jac(x):
        R = resid(eph, np.vstack([x, x + np.diag(h)]), jd0, O).reshape(7, -1)
        return ((R[1:] - R[0]) / h[:, None]).T
    m = len(O.jd) * 2
    return least_squares(f, x0, jac=jac, x_scale=SCALE, method="lm" if m >= 6 else "trf", max_nfev=200)


# ---------------------------------------------------------------- rows
def read_rows(path, trk=None):
    """ADES PSV (one track, or ``trk``) or MPC 80-column lines -> rows sorted by time: dict(mjd, ra, dec, stn)."""
    text = Path(path).read_text(errors="replace")
    if "|" in text:
        obs = ades.read(path)
        trk = trk or (next(iter(obs)) if len(obs) == 1 else None)
        if trk not in obs:
            raise ValueError(f"{path}: choose a track with --trk ({', '.join(obs)})")
        return [dict(mjd=o["mjd"], ra=o["ra"], dec=o["dec"], stn=o["stn"]) for o in obs[trk]]
    rows = []
    for ln in text.splitlines():
        if len(ln) < 80 or ln[14] in "sSrRvVxX" or not ln[15:19].isdigit():   # second lines, radar, roving, deleted
            continue
        if trk and ln[:12].strip() != trk:
            continue
        y, m, d = int(ln[15:19]), int(ln[20:22]), float(ln[23:32])
        ra = (int(ln[32:34]) + int(ln[35:37]) / 60 + float(ln[38:44]) / 3600) * 15
        de = (int(ln[45:47]) + int(ln[48:50]) / 60 + float(ln[51:56]) / 3600) * (-1 if ln[44] == "-" else 1)
        rows.append(dict(mjd=(date(y, m, 1) - date(1858, 11, 17)).days + d - 1, ra=ra, dec=de, stn=ln[77:80]))
    if not rows:
        raise ValueError(f"{path}: no ADES or MPC 80-column rows")
    return sorted(rows, key=lambda r: r["mjd"])


def seasons(mjd, gap=120.0):
    """Groups of row indices separated by more than ``gap`` days."""
    o = np.argsort(mjd)
    cut = np.nonzero(np.diff(np.asarray(mjd)[o]) > gap)[0] + 1
    return [list(g) for g in np.split(o, cut)]


# ---------------------------------------------------------------- fit
def grid(eph, body, O, idx, hill_max=1.0, n_rho=73, n_rd=51):
    """Bound starting states at the mean time of rows ``idx``: (states (n, 6), (rho, rhodot) of each, jd0)."""
    jd0 = float(O.jd[idx].mean())
    dt = O.jd[idx] - jd0
    deg = 2 if np.ptp(dt) > 1 else 1
    ra, de = np.unwrap(O.ra[idx]), O.dec[idx]
    cr, cd = np.polyfit(dt, ra, deg), np.polyfit(dt, de, deg)
    a, d = np.polyval(cr, 0), np.polyval(cd, 0)
    ad, dd = np.polyval(np.polyder(cr), 0), np.polyval(np.polyder(cd), 0)
    u = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    du = np.array([-np.cos(d) * np.sin(a) * ad - np.sin(d) * np.cos(a) * dd,
                   np.cos(d) * np.cos(a) * ad - np.sin(d) * np.sin(a) * dd, np.cos(d) * dd])
    mjd0 = jd0 - 2400000.5 - 69.184 / 86400                  # TDB -> UTC to a second: enough for a start
    site = O.rows[idx[0]]["stn"]
    E = orbit.observer([mjd0], site)[1][0]
    Ev = (orbit.observer([mjd0 + 0.01], site)[1][0] - orbit.observer([mjd0 - 0.01], site)[1][0]) / 0.02
    P, Pv = eph(body, jd0)
    rho_p = np.linalg.norm(P - E)
    rd_p = (P - E) @ (Pv - Ev) / rho_p
    rH = hill(eph, body, jd0)
    dv = math.sqrt(GM[body] / (0.02 * rH))
    S, G = [], []
    for rho in np.linspace(rho_p - hill_max * rH, rho_p + hill_max * rH, n_rho):
        for rd in np.linspace(rd_p - dv, rd_p + dv, n_rd):
            r, v = E + rho * u, Ev + rd * u + rho * du
            rr, vv = r - P, v - Pv
            if np.linalg.norm(rr) < hill_max * rH and vv @ vv / 2 - GM[body] / np.linalg.norm(rr) < 0:
                S.append(np.r_[r, v])
                G.append((float(rho), float(rd)))
    return np.array(S), G, jd0


def planetocentric(eph, body, x, jd):
    """Osculating planetocentric elements (ecliptic J2000) of a barycentric state, energy, distance in Hill radii."""
    P, Pv = eph(body, jd)
    r, v = x[:3] - P, x[3:] - Pv
    el = orbit.elements(r, v, gm=GM[body])
    a = el["a"]
    el.update(center=[k for k, b in PLANETS.items() if b == body][0], a_km=a * orbit.AU_KM,
              period_d=2 * math.pi * math.sqrt(a ** 3 / GM[body]) if a > 0 else None,
              peri_au=a * (1 - el["e"]), apo_au=a * (1 + el["e"]) if el["e"] < 1 else None,
              energy=float(v @ v / 2 - GM[body] / np.linalg.norm(r)), r_au=float(np.linalg.norm(r)),
              hill_frac=float(np.linalg.norm(r) / hill(eph, body, jd)))
    return el


def bound_check(eph, body, x, jd0, t0, t1, n=400):
    """Planet distance (AU and Hill radii) and planetocentric energy sampled from t0 to t1 (JD TDB)."""
    ts = np.linspace(t0, t1, n)
    pv = propagate(eph, x, jd0, ts)[0]
    d, f, E = [], [], []
    for k, t in enumerate(ts):
        P, Pv = eph(body, t)
        r, v = pv[k, :3] - P, pv[k, 3:] - Pv
        d.append(np.linalg.norm(r))
        f.append(d[-1] / hill(eph, body, t))
        E.append(v @ v / 2 - GM[body] / d[-1])
    return dict(dist_min_au=float(min(d)), dist_max_au=float(max(d)), hill_frac_min=float(min(f)),
                hill_frac_max=float(max(f)), energy_max=float(max(E)), bound=bool(max(E) < 0 and max(f) < 1))


def fit(rows, planet, eph, nstart=25, hill_max=1.0, gap=120.0, stage_rms=5.0, log=print):
    """Fit rows as one object bound to ``planet``. -> dict(best: state, jd0, rms, residuals, elements, bound, cov; starts)."""
    body = PLANETS[planet]
    O = Obs(rows, eph, body)
    G = seasons(O.mjd, gap)
    seed = max(range(len(G)), key=lambda k: (len(G[k]), O.mjd[G[k]].max()))
    order = sorted(range(len(G)), key=lambda k: abs(O.mjd[G[k]].mean() - O.mjd[G[seed]].mean()))
    stages, acc = [], []
    for k in order:
        acc = acc + G[k]
        if len(acc) >= 3 or k == order[-1]:
            stages.append(sorted(acc))
    night = np.floor(O.mjd[G[seed]])
    busy = night[np.argmax([np.sum(night == n) for n in night])]
    near = [i for i in G[seed] if abs(O.mjd[i] - busy) <= 10]
    # until a start reaches a fit: the grid's direction and rate from the whole seed season, then from its busiest 20
    # days; least squares on every stage, then only on stages of 20 days or more (a few nights a few days apart fix 4 of
    # the 6 numbers and, with noise, can pull the state away from the basin; the grid gives the rest)
    long = [st for st in stages[:-1] if np.ptp(O.mjd[st]) >= 20] + [stages[-1]]
    for win in [G[seed]] + ([near] if len(near) < len(G[seed]) else []):
        for chain in [stages] + ([long] if len(long) < len(stages) else []):
            res = _attempt(rows, planet, eph, O, G, seed, chain, win, nstart, hill_max, stage_rms, log)
            if res["verdict"] != "no_fit":
                return res
    return res


def _attempt(rows, planet, eph, O, G, seed, stages, win, nstart, hill_max, stage_rms, log):
    body = PLANETS[planet]
    S, Gr, jd0 = grid(eph, body, O, win, hill_max)
    if not len(S):
        log(f"{planet}: no bound starting state from {len(win)} seed rows")
        return dict(verdict="no_fit", planet=planet, n_rows=len(rows), n_bound_starts=0, starts=[])
    sub = lambda idx: Obs([rows[i] for i in idx], eph, body)
    O1 = sub(stages[0])
    chi = np.sqrt(np.mean(np.sum(resid(eph, S, jd0, O1) ** 2, -1), 1))
    log(f"{planet}: seed season of {len(G[seed])} rows ({len(win)} for the grid), {len(S)} bound starting states, {len(stages)} stages; "
        f"best grid rms {chi.min():.1f}\"")
    # the best grid states on the seed stage, grown one season at a time: on the whole arc at once no start need be
    # near the minimum (one of the two test objects: best start 242", none converged)
    starts = []
    for k in np.argsort(chi)[:nstart]:
        x, ok = S[k], True
        for st in stages:
            s = lsq(eph, x, jd0, sub(st))
            x, r = s.x, s.fun.reshape(-1, 2)
            rms = float(np.sqrt(np.mean(np.sum(r ** 2, 1))))
            if rms > stage_rms:
                ok = False
                break
        starts.append(dict(grid=Gr[k], rows=len(st), rms=rms, x=x, ok=ok and len(st) == len(rows)))
        log(f"  start rho={Gr[k][0]:.3f} AU -> {len(st)} rows, rms {rms:.2f}\""
            + ("" if starts[-1]["ok"] else " (stopped)"))
    good = sorted([s for s in starts if s["ok"]], key=lambda s: s["rms"])
    if not good:
        return dict(verdict="no_fit", planet=planet, n_rows=len(rows), n_bound_starts=len(S),
                    starts=[dict(grid=s["grid"], rows=s["rows"], rms=s["rms"]) for s in starts])
    x = good[0]["x"]
    s = lsq(eph, x, jd0, O)
    x, r = s.x, s.fun.reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(r ** 2, 1))))
    same = sum(np.linalg.norm((g["x"] - x) / SCALE) < 0.05 and g["rms"] < 1.5 * rms + 0.05 for g in good)
    sig = max(rms, 0.15)
    cov = np.linalg.inv(s.jac.T @ s.jac) * sig ** 2
    el = planetocentric(eph, body, x, jd0)
    b = bound_check(eph, body, x, jd0, O.jd.min(), O.jd.max())
    return dict(verdict="bound_fit" if b["bound"] else "not_bound", planet=planet, n_rows=len(rows), jd0=jd0, state=x.tolist(),
                cov=cov.tolist(), rms=rms, rms_ra=float(np.sqrt(np.mean(r[:, 0] ** 2))),
                rms_dec=float(np.sqrt(np.mean(r[:, 1] ** 2))), max_resid=float(np.hypot(r[:, 0], r[:, 1]).max()),
                chi2_dof_0p2=float(np.sum(r ** 2) / 0.04 / max(1, 2 * len(rows) - 6)),
                residuals=[dict(mjd=float(q["mjd"]), stn=q["stn"], dra=float(a), ddec=float(d)) for q, (a, d) in zip(rows, r)],
                elements=el, binding=b, n_bound_starts=len(S), n_starts=len(starts), n_converged=len(good), n_same=int(same),
                starts=[dict(grid=g["grid"], rows=g["rows"], rms=g["rms"]) for g in starts])


def ephemeris(eph, planet, state, jd0, cov, mjd, site, nclones=300, seed=0):
    """RA/Dec (deg) of the fitted object at UTC MJDs from ``site`` (one MPC code, or one per MJD: all the times are
    then propagated together, once), with 1-sigma [arcsec] from covariance clones."""
    mjd = np.atleast_1d(mjd)
    sites = [site] * len(mjd) if isinstance(site, str) else list(site)
    if len(sites) != len(mjd):
        raise ValueError(f"{len(sites)} sites for {len(mjd)} times")
    rows = [dict(mjd=float(m), ra=0.0, dec=0.0, stn=s) for m, s in zip(mjd, sites)]
    O = Obs(rows, eph, PLANETS[planet])
    x = np.asarray(state, float)
    X = np.random.default_rng(seed).multivariate_normal(x, np.asarray(cov, float), nclones) if nclones else np.empty((0, 6))
    ra, de = radec(directions(eph, np.vstack([x, X]), jd0, O))
    out = []
    for k, r in enumerate(rows):
        sra = float(np.std(((ra[1:, k] - ra[0, k] + 180) % 360 - 180) * math.cos(math.radians(de[0, k]))) * 3600) if nclones else None
        sde = float(np.std(de[1:, k] - de[0, k]) * 3600) if nclones else None
        out.append(dict(mjd=r["mjd"], utc=ades.obs_time(r["mjd"]), ra=float(ra[0, k]), dec=float(de[0, k]),
                        sigma_ra=sra, sigma_dec=sde, site=r["stn"]))
    return out


def write_ephemeris(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utc", "mjd", "ra", "dec", "sigma_ra", "sigma_dec", "site"])
        for r in rows:
            w.writerow([r["utc"], f"{r['mjd']:.8f}", f"{r['ra']:.7f}", f"{r['dec']:+.7f}",
                        "" if r["sigma_ra"] is None else f"{r['sigma_ra']:.3f}",
                        "" if r["sigma_dec"] is None else f"{r['sigma_dec']:.3f}", r["site"]])


def read_times(path):
    """One time per line: an ISO UTC date-time or a UTC MJD; '#' starts a comment."""
    from astropy.time import Time
    out = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.split("#")[0].strip()
        if ln:
            out.append(float(ln) if ln.replace(".", "", 1).isdigit() else float(Time(ln.rstrip("Z"), scale="utc").mjd))
    return out


# ---------------------------------------------------------------- known moons (JPL Horizons)
def moon_ids(body):
    """NAIF ids of the planet's moons listed by Horizons (numbered P01-P98 and provisional P5xxx), cached for a day."""
    path = config.cache_dir() / "horizons_mb.txt"
    import time
    if not path.exists() or time.time() - path.stat().st_mtime > 86400:
        net.save(path, net.fetch(HORIZONS + "?format=text&COMMAND='MB'"))
    ids = []
    for ln in path.read_text(errors="replace").splitlines():
        w = ln.split()
        if w and w[0].isdigit():
            i = int(w[0])
            if 100 * body < i < 100 * body + 99 or (len(w[0]) == 5 and i // 10000 == body and (i // 1000) % 10 == 5):
                ids.append(i)
    return sorted(set(ids))


def horizons_radec(naif, site, mjds):
    """Astrometric RA/Dec [deg] of a body from an MPC site at UTC MJDs (one Horizons request)."""
    q = dict(format="text", COMMAND=f"'{naif}'", CENTER=f"'{site}@399'", EPHEM_TYPE="OBSERVER", QUANTITIES="'1'",
             ANG_FORMAT="DEG", OBJ_DATA="NO", TIME_TYPE="UT", CSV_FORMAT="YES",
             TLIST="'" + " ".join(f"{m + 2400000.5:.6f}" for m in mjds) + "'")
    import urllib.parse
    t = net.fetch(HORIZONS + "?" + urllib.parse.urlencode(q)).decode(errors="replace")
    name = next((ln.split(":", 1)[1].split("{")[0].strip() for ln in t.splitlines() if "Target body name" in ln), str(naif))
    if "$$SOE" not in t:
        return name, None
    out = []
    for ln in t.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
        f = [x.strip() for x in ln.split(",")]
        out.append((float(f[3]), float(f[4])))
    return name, out


def near_moons(rows, planet, radius=600.0, per_season=1, log=print):
    """Known moons near the rows: the middle row of each season (``per_season`` rows) is checked against every moon of
    the planet. -> dict(within: moons within ``radius`` arcsec of EVERY checked row (an identification candidate),
    near_some: within it at one row at least (a coincidence unless it repeats), nearest: the 5 closest)."""
    body = PLANETS[planet]
    mjd = np.array([r["mjd"] for r in rows])
    pick = []
    for g in seasons(mjd):
        g = sorted(g, key=lambda i: mjd[i])
        pick += [g[int(j)] for j in np.unique(np.linspace(0, len(g) - 1, per_season + 2)[1:-1].round().astype(int))]
    sites = sorted({rows[i]["stn"] for i in pick})
    ids = moon_ids(body)
    log(f"{len(ids)} moons of {planet} x {len(sites)} site(s), {len(pick)} rows: {len(ids) * len(sites)} Horizons requests")
    res = []
    for naif in ids:
        seps, name = {}, str(naif)
        for s in sites:
            sel = [i for i in pick if rows[i]["stn"] == s]
            name, pos = horizons_radec(naif, s, [rows[i]["mjd"] for i in sel])
            if pos is None:
                continue
            for i, (a, d) in zip(sel, pos):
                u, v = orbit.unit(a, d), orbit.unit(rows[i]["ra"], rows[i]["dec"])
                seps[i] = float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))) * 3600)
        if seps:
            res.append(dict(id=naif, name=name, min_sep=min(seps.values()), max_sep=max(seps.values()),
                            seps=[dict(mjd=rows[i]["mjd"], stn=rows[i]["stn"], sep=seps[i]) for i in sorted(seps)]))
    res.sort(key=lambda r: r["min_sep"])
    return dict(checked_rows=[dict(mjd=rows[i]["mjd"], stn=rows[i]["stn"]) for i in pick], n_moons=len(res),
                within=[r for r in res if r["max_sep"] <= radius], near_some=[r for r in res if r["min_sep"] <= radius],
                nearest=res[:5], radius=radius)


# ---------------------------------------------------------------- commands
class SatFit:
    """orbitsift satfit: fit an object bound to a giant planet; optional ephemeris at given times."""
    api_version = 1
    help = "fit an object bound to a giant planet (irregular satellite): N-body DE440s + REBOUND (plugin satellites)"

    def add_arguments(self, p):
        p.add_argument("obs", help="ADES PSV or MPC 80-column rows of one object")
        p.add_argument("--trk", help="track id / designation if the file holds several")
        p.add_argument("--planet", required=True, choices=sorted(PLANETS))
        p.add_argument("--starts", type=int, default=25, help="least-squares starts from the best grid states (default 25)")
        p.add_argument("--hill-max", type=float, default=1.0, help="starting states inside this fraction of the Hill radius")
        p.add_argument("--kernel", help="de440s.bsp (default: <cache>/de440s.bsp, downloaded once)")
        p.add_argument("--ephem", metavar="TIMES", help="file of UTC times (ISO or MJD, one per line): write their RA/Dec")
        p.add_argument("--ephem-site", default="500", help="MPC site of --ephem (default 500, geocentre)")
        p.add_argument("-o", "--output", default="satfit.json", help="output JSON (default satfit.json); --ephem writes <output>.ephem.csv")

    def run(self, a, cfg):
        rows = read_rows(a.obs, a.trk)
        if a.dry_run:
            return dict(verdict="dry_run", n_rows=len(rows), planet=a.planet)
        eph = DE(a.kernel)
        res = fit(rows, a.planet, eph, nstart=a.starts, hill_max=a.hill_max)
        if "state" in res:
            el = res["elements"]
            print(f"{a.planet}-centric: a {el['a']:.5f} AU ({el['a_km'] / 1e6:.2f} Mkm), e {el['e']:.4f}, i {el['i']:.2f} deg, "
                  f"P {el['period_d'] or float('nan'):.0f} d; rms {res['rms']:.3f}\" on {res['n_rows']} rows; "
                  f"{res['n_same']} of {res['n_starts']} starts on this orbit; bound over the arc: {res['binding']['bound']} "
                  f"({res['binding']['hill_frac_min']:.2f}-{res['binding']['hill_frac_max']:.2f} r_Hill)")
            if a.ephem:
                e = ephemeris(eph, a.planet, res["state"], res["jd0"], res["cov"], read_times(a.ephem), a.ephem_site)
                res["ephemeris"] = str(Path(a.output).with_suffix("")) + ".ephem.csv"
                write_ephemeris(e, res["ephemeris"])
                print(f"wrote {res['ephemeris']}")
        Path(a.output).write_text(json.dumps(res, indent=1))
        print(f"wrote {a.output}")
        return {k: v for k, v in res.items() if k not in ("cov", "starts", "residuals")}


class SatMoons:
    """orbitsift satmoons: known moons of a planet near the rows of an object (JPL Horizons, positions computed here)."""
    api_version = 1
    help = "known moons of a giant planet near an object's rows (JPL Horizons; plugin satellites)"

    def add_arguments(self, p):
        p.add_argument("obs", help="ADES PSV or MPC 80-column rows")
        p.add_argument("--trk", help="track id / designation if the file holds several")
        p.add_argument("--planet", required=True, choices=sorted(PLANETS))
        p.add_argument("--radius", type=float, default=600.0, help="report moons within this many arcsec (default 600)")
        p.add_argument("--per-season", type=int, default=1, help="rows checked per season (default 1, the middle one)")

    def run(self, a, cfg):
        rows = read_rows(a.obs, a.trk)
        if a.dry_run:
            return dict(verdict="dry_run", n_rows=len(rows))
        r = near_moons(rows, a.planet, a.radius, a.per_season)
        for m in r["nearest"]:
            print(f"  {m['id']} {m['name']}: {m['min_sep']:.0f}-{m['max_sep']:.0f}\" from the checked rows")
        return dict(verdict="known_moon_near" if r["within"] else "no_known_moon", planet=a.planet, **r)
