"""OrbitSift Archival Survey Simulator (OASS): forward model of the selection of the OrbitSift Archival Survey.

    from orbitsift.survey import Survey
    sv = Survey.load("oass_v1/")
    out = sv.simulate(pop, seed=1)                 # pop: dict of arrays a, e, inc, node, peri, M, epoch (MJD TDB), H [, frame, colour_slope, amp]

What it does, per object: barycentric two-body positions at every archival DECam exposure of the survey (NSC DR2 era 2012-19, d25 era
2020-26), topocentric from CTIO with light time -> on a live chip of the DECam template -> V = H + 5 log10(r delta) + HG(G=0.15) phase term
(+ light curve) -> band magnitude with mean TNO colours -> per-exposure detection draw with the calibrated model (two levels: row in the
catalogue, row kept by the loader) -> for each pipeline its frozen geometric rule on the rows of each unit (multi-year: 30x10 deg blocks and
the DES rule; dense: 1x1 deg tiles and the dense rule) -> link probability from the measured emulator (logistic in the unit's row features)
-> found / not found with ONE random number per object and catalogue (losses belong to the object, not to the unit).
The data directory holds only public exposure metadata, the frozen unit geometry, the detection model and the emulators: no position of any
undesignated object.  Two-body propagation (perturbations over the 14-year window move a TNO by << a chip; the injections used N-body).
Everything here is numpy + scipy (cKDTree)."""
import json, os
import numpy as np

K2 = 0.01720209895 ** 2 * (1 + 1 / 1047.348 + 1 / 3497.9 + 1 / 22903 + 1 / 19412)   # GM of Sun + giant planets [au^3/d^2] (barycentric two-body)
KSUN = 0.01720209895 ** 2
EPS = np.radians(84381.448 / 3600)
CL = 173.14463267424034                      # au / d
RFOV = 1.15                                  # deg: candidate radius about the pointing before the chip test
PIPES = ("nsc_dense", "nsc_my", "d25_dense", "d25_my")
CAT = dict(nsc_dense="nsc", nsc_my="nsc", d25_dense="d25", d25_my="d25")


# ---------------------------------------------------------------- orbits
def kepler(M, e):
    E = np.where(e > 0.8, np.pi, M)
    for _ in range(60):
        d = (E - e * np.sin(E) - M) / (1 - e * np.cos(E)); E = E - d
        if np.abs(d).max() < 1e-13: break
    return E


def el2rv(a, e, inc, node, peri, M, mu):
    """elements (deg, ecliptic J2000) -> position, velocity (equatorial, au, au/d)"""
    i, Om, w = (np.radians(x) for x in (inc, node, peri)); E = kepler(np.mod(np.radians(M), 2 * np.pi), e)
    x = a * (np.cos(E) - e); y = a * np.sqrt(1 - e * e) * np.sin(E); r = a * (1 - e * np.cos(E))
    vx = -np.sqrt(mu * a) / r * np.sin(E); vy = np.sqrt(mu * a * (1 - e * e)) / r * np.cos(E)
    P = np.stack([np.cos(Om) * np.cos(w) - np.sin(Om) * np.sin(w) * np.cos(i), np.sin(Om) * np.cos(w) + np.cos(Om) * np.sin(w) * np.cos(i), np.sin(w) * np.sin(i)], -1)
    Q = np.stack([-np.cos(Om) * np.sin(w) - np.sin(Om) * np.cos(w) * np.cos(i), -np.sin(Om) * np.sin(w) + np.cos(Om) * np.cos(w) * np.cos(i), np.cos(w) * np.sin(i)], -1)
    R = np.array([[1, 0, 0], [0, np.cos(EPS), -np.sin(EPS)], [0, np.sin(EPS), np.cos(EPS)]])
    return (x[:, None] * P + y[:, None] * Q) @ R.T, (vx[:, None] * P + vy[:, None] * Q) @ R.T


def propagate(r0, v0, dt, mu=K2):
    """universal-variable two-body propagation of states (n,3) by dt (n,) days -> positions (n,3)"""
    r0n = np.linalg.norm(r0, axis=1); vr = np.einsum("ij,ij->i", r0, v0) / r0n; al = 2 / r0n - np.einsum("ij,ij->i", v0, v0) / mu; sm = np.sqrt(mu)
    x = sm * np.abs(al) * dt
    for _ in range(50):
        z = al * x * x; C, S = _cs(z)
        F = r0n * vr / sm * x * x * C + (1 - al * r0n) * x ** 3 * S + r0n * x - sm * dt
        dF = r0n * vr / sm * x * (1 - z * S) + (1 - al * r0n) * x * x * C + r0n
        dx = F / dF; x = x - dx
        if np.abs(dx).max() < 1e-10: break
    z = al * x * x; C, S = _cs(z); f = 1 - x * x / r0n * C; g = dt - x ** 3 / sm * S
    return f[:, None] * r0 + g[:, None] * v0


def _cs(z):
    C = np.empty_like(z); S = np.empty_like(z); p = z > 1e-8; n = z < -1e-8; o = ~(p | n)
    sp = np.sqrt(z[p]); C[p] = (1 - np.cos(sp)) / z[p]; S[p] = (sp - np.sin(sp)) / sp ** 3
    sn = np.sqrt(-z[n]); C[n] = (np.cosh(sn) - 1) / -z[n]; S[n] = (np.sinh(sn) - sn) / sn ** 3
    C[o] = 0.5 - z[o] / 24; S[o] = 1 / 6 - z[o] / 120; return C, S


def rate_proxy(delta, rh):
    """opposition-like rate [\"/h] from geocentric and heliocentric distance (emulator feature, same in the fit and here)"""
    return 148.0 / np.asarray(delta) * np.abs(1 - 1 / np.sqrt(np.asarray(rh)))


def hg(alpha, G=0.15):
    t = np.tan(alpha / 2); return -2.5 * np.log10((1 - G) * np.exp(-3.33 * t ** 0.63) + G * np.exp(-1.87 * t ** 1.22))


# ---------------------------------------------------------------- chips
class Chips:
    def __init__(self, tmpl):
        self.ccd = np.array(sorted(int(k) for k in tmpl)); self.vx = np.array([tmpl[str(k)][:4] for k in self.ccd]); self.vy = np.array([tmpl[str(k)][4:] for k in self.ccd])

    def on(self, ra, dec, ra0, dec0):
        ra, dec, ra0, dec0 = (np.radians(np.asarray(v, float)) for v in (ra, dec, ra0, dec0))
        c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
        xi = np.degrees(np.cos(dec) * np.sin(ra - ra0) / c) * 3600; eta = np.degrees((np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c) * 3600
        x1, y1, x2, y2 = self.vx, self.vy, np.roll(self.vx, -1, 1), np.roll(self.vy, -1, 1); L = np.hypot(x2 - x1, y2 - y1)
        d = (((x2 - x1)[None] * (eta[:, None, None] - y1[None]) - (y2 - y1)[None] * (xi[:, None, None] - x1[None])) / L[None]).min(2)
        j = d.argmax(1); return self.ccd[j], d[np.arange(len(j)), j]


def dead(ccd, mjd): return (ccd == 61) | ((ccd == 31) & (mjd >= 56597) & (mjd < 57753))


# ---------------------------------------------------------------- detection model (D0 form)
class Det:
    REPS = (0, 1, 3, 10)

    def __init__(self, J): self.J = J

    def p(self, lev, dm, band, nrep, dens):
        J = self.J; B = J["bands"]; th = np.array(J["levels"][lev]["theta"]); nb, nr = len(B), len(self.REPS); n = len(dm)
        rc = np.searchsorted(self.REPS, nrep, side="right") - 1; ld = np.log10(np.maximum(dens, 1.0) / 1e5)
        X = np.zeros((n, 1 + nb - 1 + nr - 1 + 1)); X[:, 0] = 1
        for k, b in enumerate(B[1:]): X[:, 1 + k] = band == b
        for k in range(1, nr): X[:, nb - 1 + k] = rc == k
        X[:, -1] = ld; Xw = np.c_[np.ones(n), X[:, nb:nb + nr - 1]]; na = X.shape[1]
        A = 1 / (1 + np.exp(-(X @ th[:na]))); m50 = X @ th[na:2 * na]; w = np.exp(Xw @ th[2 * na:])
        return np.where(np.isin(band, B), A / (1 + np.exp(np.clip((dm - m50) / w, -60, 60))), 0.0)


# ---------------------------------------------------------------- unit rules and features (shared with the emulator fit)
def desrule(nights, r):
    n = np.unique(nights); g = 90 if r > 50 else 60
    return bool(len(n) >= 7 and min(n[-1] - n[1], n[-2] - n[0]) > 183 and ((n[1:-1] - n[:-2] < g) & (n[2:] - n[1:-1] < g)).any())


def linkable(nights, dtmax=40.0, dtext=60.0):
    un = np.unique(nights)
    return any(len(r) >= 4 and (r[2:] - r[:-2]).min() <= dtmax for r in np.split(un, np.flatnonzero(np.diff(un) > dtext) + 1))


def features(mjd, lvl, dm, rh, rate, dens, pipe):
    """row features of one (object, unit): the emulator input. lvl 0 = kept row, 1 = catalogue-only row."""
    k = lvl == 0; nt = np.floor(mjd[k] - 0.5); un, cnt = np.unique(nt, return_counts=True); n0 = len(un); n01 = len(np.unique(np.floor(mjd - 0.5)))
    r = float(np.median(rh)); u01 = np.unique(np.floor(mjd - 0.5))
    rule = desrule(u01, r) if pipe.endswith("_my") else linkable(un)          # multi-year growth also takes catalogue-only rows (rawgate); dense: kept rows only
    f = dict(n0=n0, n01=n01, arc=float(un[-1] - un[0]) if n0 else 0.0, pairn=int((cnt >= 2).sum()), dmed=float(np.median(dm[k])) if n0 else float(np.median(dm)), r=r,
             rate=float(np.median(rate)), dens=float(np.log10(max(dens, 1.0))), rule=bool(rule and 20 <= r <= 90))       # box 25-80 au, cores search 0.9 gmin .. 1.1 gmax
    return f


def xvec(f):
    """design vector of the logistic emulator (same order as 'names' in the emulator file)"""
    ln = np.log(max(f["n0"], 1)); d = np.clip(f["dmed"], -4, 2)
    return np.array([1.0, ln, f["arc"] / 365.25, f["pairn"] / max(f["n0"], 1), d, ln * d, f["r"] >= 35, f["r"] >= 50, f["dens"], (f["n01"] - f["n0"]) / max(f["n0"], 1),
                     np.log(max(f["rate"], 0.1)), f["r"] < 25, f["r"] > 80])


XNAMES = ("1", "log n0", "arc_yr", "pair_frac", "dm_med", "log n0 x dm_med", "r>=35", "r>=50", "log10 dens", "extra_nights_frac", "log rate", "r<25", "r>80")


# ---------------------------------------------------------------- the survey
class Survey:
    def __init__(self, d):
        self.dir = d; self.man = json.load(open(f"{d}/manifest.json")); self.chips = Chips(json.load(open(f"{d}/decam_template.json")))
        self.ex = {c: dict(np.load(f"{d}/exposures_{c}.npz")) for c in ("nsc", "d25")}
        self.det = {c: Det(json.load(open(f"{d}/det_{c}.json"))) for c in ("nsc", "d25")}
        self.units = json.load(open(f"{d}/units.json")); self.emu = {p: json.load(open(f"{d}/link_{p}.json")) for p in PIPES if os.path.exists(f"{d}/link_{p}.json")}

    @classmethod
    def load(cls, d): return cls(d)

    # rows ---------------------------------------------------------------------------------------------------
    def rows(self, pop, cat, seed=1):
        """every (object, exposure) detection of catalogue cat -> dict of arrays"""
        from scipy.spatial import cKDTree
        ex = self.ex[cat]; n = len(pop["a"]); rng = np.random.default_rng([seed, 0 if cat == "nsc" else 1])
        hel = pop.get("frame", "helio") == "helio"; r0, v0 = el2rv(*(np.asarray(pop[k], float) for k in ("a", "e", "inc", "node", "peri", "M")), KSUN if hel else K2)
        if hel: r0, v0 = r0 + self._sun(pop["epoch"], ex), v0 + self._sunv(pop["epoch"], ex)            # heliocentric elements -> barycentric state
        ep = np.asarray(pop["epoch"], float); win = np.floor((ex["mjd"] - ex["mjd"].min()) / 10).astype(int); U = _unit(ex["ra"], ex["dec"]); out = []
        for w in np.unique(win):
            jx = np.flatnonzero(win == w); jm = jx[len(jx) // 2]
            g = propagate(r0, v0, ex["tdb"][jm] - ep) - ex["obs"][jm]; tree = cKDTree(g / np.linalg.norm(g, axis=1)[:, None])
            for j, c in zip(jx, tree.query_ball_point(U[jx], 2 * np.sin(np.radians(RFOV + 1.5) / 2))):
                if not c: continue
                c = np.array(c); lt = 0.0
                for _ in range(3): x = propagate(r0[c], v0[c], ex["tdb"][j] - lt - ep[c]); gg = x - ex["obs"][j]; dl = np.linalg.norm(gg, axis=1); lt = dl / CL
                ra = np.degrees(np.arctan2(gg[:, 1], gg[:, 0])) % 360; dec = np.degrees(np.arcsin(gg[:, 2] / dl))
                near = np.hypot(((ra - ex["ra"][j] + 180) % 360 - 180) * np.cos(np.radians(dec)), dec - ex["dec"][j]) < RFOV
                if not near.any(): continue
                c, ra, dec, dl, x, gg = c[near], ra[near], dec[near], dl[near], x[near], gg[near]
                ccd, edge = self.chips.on(ra, dec, np.full(len(c), ex["ra"][j]), np.full(len(c), ex["dec"][j])); on = (edge > 0) & ~dead(ccd, ex["mjd"][j])
                if not on.any(): continue
                hs = x[on] - ex["sun"][j]; rh = np.linalg.norm(hs, axis=1); al = np.arccos(np.clip(np.einsum("ij,ij->i", hs, gg[on]) / (rh * dl[on]), -1, 1))
                out.append(np.c_[c[on], np.full(on.sum(), j), ra[on], dec[on], dl[on], rh, al])
        A = np.concatenate(out) if out else np.zeros((0, 7)); k = A[:, 0].astype(int); j = A[:, 1].astype(int)
        col = np.array([self.man["colours"][b] for b in ex["band"]])[j]; sl = np.asarray(pop.get("colour_slope", np.zeros(n)))[k]; amp = np.asarray(pop.get("amp", np.zeros(n)))[k]
        V = np.asarray(pop["H"], float)[k] + 5 * np.log10(A[:, 5] * A[:, 4]) + hg(A[:, 6]) + amp / 2 * np.sin(rng.uniform(0, 2 * np.pi, len(k)))
        mb = V + col * (1 + sl); band = ex["band"][j]
        key = (k * 20000 + (ex["night"][j] - 55000)) * 8 + np.unique(ex["band"], return_inverse=True)[1][j]; _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); nrep = cnt[inv] - 1
        dm = mb - ex["dep"][j]; po = self.det[cat].p("orph", dm, band, nrep, ex["dens"][j]); pk = np.minimum(self.det[cat].p("kept", dm, band, nrep, ex["dens"][j]), po)
        u = rng.random(len(k)); lvl = np.where(u < pk, 0, np.where(u < po, 1, -1)); lvl[(lvl == 0) & (mb < 20)] = 1; d = lvl >= 0
        rate = rate_proxy(A[:, 4], A[:, 5])
        return dict(obj=k[d], exp=j[d], mjd=ex["mjd"][j][d], ra=A[d, 2], dec=A[d, 3], rh=A[d, 5], delta=A[d, 4], band=band[d], mb=mb[d], dm=dm[d], lvl=lvl[d], rate=rate[d])

    def _sun(self, t, ex):
        assert np.all((np.asarray(t) >= ex["sun_t"][0]) & (np.asarray(t) <= ex["sun_t"][-1])), "epoch outside the Sun table"
        return np.stack([np.interp(t, ex["sun_t"], ex["sun_x"][:, i]) for i in range(3)], -1)
    def _sunv(self, t, ex): return np.stack([np.interp(t, ex["sun_t"], ex["sun_v"][:, i]) for i in range(3)], -1)

    # units ---------------------------------------------------------------------------------------------------
    def unit_rows(self, R, pipe):
        """-> list of (object, unit id, index array into R) for the pipeline's units (multi-year blocks / dense tiles, with margins)"""
        U = self.units[pipe]; out = []
        if pipe.endswith("_my"):
            dt = self.units.get(CAT[pipe] + "_dense", {}).get("tiles")         # A2: rows in tiles without catalogue data never exist
            ok = np.isin(((np.floor(R["ra"]) % 360).astype(int) * 1000 + np.floor(R["dec"]).astype(int) + 100), dt) if dt else np.ones(len(R["ra"]), bool)
            for u in U:
                m = np.zeros(len(R["ra"]), bool)
                for r in u["regions"]: m |= (((R["ra"] - r[0]) % 360) < (r[1] - r[0])) & (R["dec"] >= r[2]) & (R["dec"] < r[3])
                ix = np.flatnonzero(m & ok)
                for o in np.unique(R["obj"][ix]): out.append((int(o), u["id"], ix[R["obj"][ix] == o]))
        else:
            tid = set(U["tiles"]); dens = U.get("rows", {}); G = {}
            ra0 = np.floor(R["ra"]); dec0 = np.floor(R["dec"])
            for da in (-1, 0, 1):                                                  # a row can sit in the margin of a neighbour tile
                for dd in (-1, 0, 1):
                    t = ((ra0 + da) % 360).astype(int) * 1000 + (dec0 + dd).astype(int) + 100; c_ra, c_dec = (ra0 + da) % 360 + 0.5, dec0 + dd + 0.5
                    pr = 0.15 / np.maximum(np.cos(np.radians(c_dec)), 0.05); m = (np.abs((R["ra"] - c_ra + 180) % 360 - 180) <= 0.5 + pr) & (np.abs(R["dec"] - c_dec) <= 0.65)
                    m &= np.isin(t, list(tid))
                    for tt in np.unique(t[m]):
                        ix = np.flatnonzero(m & (t == tt))
                        for o in np.unique(R["obj"][ix]): G.setdefault((int(o), int(tt)), []).append(ix[R["obj"][ix] == o])
            out = [(o, tt, np.unique(np.concatenate(v))) for (o, tt), v in sorted(G.items())]       # one unit per (object, tile): rows from every neighbour cell
        return out

    def unit_density(self, pipe, unit):
        U = self.units[pipe]
        if pipe.endswith("_my"): return next(u["dens"] for u in U if u["id"] == unit)
        return U["rows"].get(str(unit), 1e4)

    def p_unit(self, pipe, f):
        if not f["rule"] or pipe not in self.emu: return 0.0
        b = np.array(self.emu[pipe]["coef"]); return float(1 / (1 + np.exp(-(xvec(f) @ b))))

    def unit_table(self, R, pipe):
        """(object index, design matrix, rule) of every (object, unit) of the pipeline: the link model applies to it as a matrix product"""
        ob, X, ru = [], [], []
        for o, unit, ix in self.unit_rows(R, pipe):
            f = features(R["mjd"][ix], R["lvl"][ix], R["dm"][ix], R["rh"][ix], R["rate"][ix], self.unit_density(pipe, unit), pipe)
            ob.append(o); X.append(xvec(f)); ru.append(f["rule"])
        return np.array(ob, int), np.array(X, float).reshape(-1, len(XNAMES)), np.array(ru, bool)

    COMBINE = "union"

    @classmethod
    def p_best(cls, n, ob, X, ru, coef, combine=None):
        """per object: union 1 - prod(1 - p_unit) over its rule-passing units (default, PREREG A2), or max (one random number per object)"""
        pu = np.where(ru, 1 / (1 + np.exp(-(X @ np.asarray(coef, float)))), 0.0) if len(ob) else np.zeros(0)
        if (combine or cls.COMBINE) == "max":
            best = np.zeros(n)
            if len(ob): np.maximum.at(best, ob, pu)
            return best
        lq = np.zeros(n)
        if len(ob): np.add.at(lq, ob, np.log1p(-np.minimum(pu, 1 - 1e-12)))
        return 1 - np.exp(lq)

    # simulate ------------------------------------------------------------------------------------------------
    def simulate(self, pop, seed=1, pipelines=PIPES, tables=None):
        """-> dict(p={pipe: p_found per object}, found={pipe: bool draw}, units={pipe: rule-passing units per object}, p_any, tables)"""
        n = len(pop["a"]); res = dict(n=n, p={}, found={}, units={}, tables={})
        for cat in ("nsc", "d25"):
            ps = [p for p in pipelines if CAT[p] == cat and p in self.emu]
            if not ps: continue
            R = None if tables else self.rows(pop, cat, seed); u = np.random.default_rng([seed, 7, 0 if cat == "nsc" else 1]).random(n)
            for p in ps:
                ob, X, ru = tables[p] if tables else self.unit_table(R, p)
                res["tables"][p] = (ob, X, ru); best = self.p_best(n, ob, X, ru, self.emu[p]["coef"])
                res["p"][p] = best; res["found"][p] = u < best; res["units"][p] = np.bincount(ob[ru], minlength=n) if len(ob) else np.zeros(n, int)
        if res["p"]:
            pc = {c: np.max([res["p"][p] for p in res["p"] if CAT[p] == c], axis=0) for c in ("nsc", "d25") if any(CAT[p] == c for p in res["p"])}
            res["p_any"] = 1 - np.prod([1 - v for v in pc.values()], axis=0)
        return res


def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec); return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)
