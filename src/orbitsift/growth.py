"""Multi-year growth: the second stage of the survey's DES-style linker (2026 pilot, frozen rule A2; see docs/guide-multiyear.md).

Each seed (a few rows and a start gamma, gamma-dot from ``multiyear.seeds``) is grown over all years of a catalogue
(``multiyear.catalogue``): fit of the seed rows; rows of the other nights inside the seed's error ellipse, each fitted with
the seed; rows of other seasons that agree on (gamma, gamma-dot) grouped and fitted together; then attachment of every other
night with the joint orbit, outlier rejection and the final rule (nights, ARCCUT, chi2/nu, bound orbit in the distance box).
The work is the compiled kernel ``orbitsift_native.grow`` (native/src/grow.rs: the survey's growth binary, portable build);
there is no Python fallback.

Steps, each one function, arrays in and out (nothing here reads or writes files or touches the network):

1. ``earth_table``: the geocentre on a 0.125-day TDB grid from a JPL DE440s kernel (as the survey made it).
2. ``run``: one growth pass -> candidate sets (before the final cuts) and counters. ``growlib.run`` of the survey.
3. ``grow``: seed tables + catalogue -> candidates after the frozen cuts and the duplicate rule (``pl.py grow``), with
   ``control='shiftN'`` the survey's shift controls (``shift``: every night moved rigidly by 20-60" per axis).
4. ``preset('a2')``: the frozen parameters, from presets/a2.json, checked against the sha256 recorded in it.
"""
import hashlib
import json
from math import exp, fsum
from pathlib import Path

import numpy as np

from ._native import lib

AS = np.pi / 180 / 3600
TDB = 69.184 / 86400                     # TT - UTC [d] over 2012-2019 (the survey's constant; TDB - TT is below 2 ms)
# GM of the Sun and the planet systems [au^3 / d^2] (DE440); their exact sum is the survey's mu
GM = (2.9591220828411956e-04, 4.9125001948893182e-11, 7.2434523326441187e-10, 8.9970113929473466e-10, 9.5495488297258119e-11,
      2.8253458252257917e-07, 8.4597059933762903e-08, 1.2920265649682399e-08, 1.5243573478851939e-08, 2.1750964648933581e-12)
# parameters in the order the kernel reads them (growlib.PAR of the survey: the pilot's start values; A2 overrides some)
PAR = dict(gmin=1 / 80, gmax=1 / 25,     # distance box [1/au], as the seed stage
           kgate=4.0, rcap=1800.0,       # seed error ellipse: sigmas; largest semi-axis searched [arcsec]
           pad=1.0,                      # arcsec added in quadrature to the gate of the seed stage (linear motion inside a night)
           dmag=1.0,                     # |V - median V of the seed / of the members|
           nrms4=2.0,                    # sqrt(chi2 / 2N) of seed + one row
           kclu=4.0, minfar=2,           # same (gamma, gamma-dot) within kclu sigmas; far nights needed before the joint fit
           fardt=150.0,                  # days from the middle of the seed: a row beyond this is "another season"
           katt=3.5, attfloor=0.5,       # attachment with the joint orbit: sigmas, floor [arcsec]
           rcapatt=120.0,                # arcsec: nights whose prediction is worse than this are not searched with the joint orbit
           npass=3, krej=3.5,            # attachment passes; outlier rejection [sigmas]
           nfinal=7, chi2max=4.0, arccut=183.0,   # final rule (DES Y6): distinct nights, chi2 / nu, shortest arc after removing one night [d]
           cell=0.02, maxc=20000,        # grid cell [deg]; candidate rows per seed (cap, counted in capc)
           nthreads=0, fitonly=0, mu=0.0, bmargin=1.05,   # nthreads: not read (see run's threads); mu 0 = sum of GM
           sgmax=1e9, minarc=0.0,        # seed filter: sigma(gamma) / gamma of the seed fit, seed arc [d]
           maxmem=0,                     # grouping: at most this many partners of a centre go to the joint fit (nearest in gamma, gamma-dot); 0 = all
           rcapmin=0.0)                  # a seed with more than maxc rows in its gate is searched again with rcap halved, down to this [arcsec]; 0 = off
FINAL = dict(fchi=4.0, pfa=1.0, rawgate=0)   # applied by grow: chi2/nu limit, P_chance limit, every row in the seed gate
STATS = ("rows", "nights", "seeds", "fit3", "reach", "capskip", "tested", "fit4", "quads", "capc", "centres", "joint", "scans",
         "finals", "out", "ns_gate", "ns_fit4", "ns_clu", "ns_joint", "shrunk", "memcut", "ns_load")
PRESETS = Path(__file__).parent / "presets"


def _need():
    if lib is None or not hasattr(lib, "grow"):
        raise RuntimeError("the growth stage needs the compiled kernels: pip install ./native (orbitsift-native with grow)")


# ---------------------------------------------------------------- preset
def rule_sha(rule):
    return hashlib.sha256(json.dumps(rule, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def preset(name):
    """A frozen parameter set from presets/<name>.json -> its dict; its 'rule' must hash to the recorded 'rule_sha256'."""
    f = PRESETS / f"{str(name).lower()}.json"
    if not f.exists():
        raise ValueError(f"unknown preset {name!r} (have: {', '.join(sorted(p.stem for p in PRESETS.glob('*.json')))})")
    p = json.loads(f.read_text())
    if rule_sha(p["rule"]) != p["rule_sha256"]:
        raise ValueError(f"{f}: the rule does not match its recorded sha256 (edited?)")
    return p


# ---------------------------------------------------------------- earth
def earth_table(kernel, t0=56000.0, t1=58950.0, step=0.125):
    """Geocentre (barycentric equatorial au, au/d) on the TDB grid arange(t0, t1, step) from a JPL kernel (DE440s .bsp) ->
    dict(t, P, V, GM). The survey's table (deslink_pilot truth.py) is this one with the defaults."""
    from jplephem.spk import SPK
    au = 149597870.7
    t = np.arange(t0, t1, step)
    k = SPK.open(str(kernel))
    try:
        p, v = k[0, 3].compute_and_differentiate(t + 2400000.5)
        p2, v2 = k[3, 399].compute_and_differentiate(t + 2400000.5)
    finally:
        k.close()
    return dict(t=t, P=((p + p2) / au).T, V=((v + v2) / au).T, GM=fsum(GM))   # = the survey's sum() (compensated since Python 3.12)


# ---------------------------------------------------------------- one pass
def _r(x, f):
    return float(format(x, f))       # the precision of the survey binary's text output, so its cuts see the same numbers


def run(cat, seeds, earth, par=None, threads=4):
    """One growth pass. cat = dict(ra, dec [deg], mjd [UTC], sig [arcsec], V, night [int labels], exp [int], lvl (0 = loader
    row; optional)); seeds = list of (row indices, gamma0, gammadot0); earth = earth_table(). -> (candidate sets, counters).
    A set: seed (index), rows (catalogue indices), q, tref, z, chi2, nights, arccut, rms [arcsec], fpr (expected chance
    attachments), chi2nu."""
    _need()
    p = dict(PAR, **(par or {}))
    p["mu"] = p["mu"] or earth["GM"]
    _, night = np.unique(cat["night"], return_inverse=True)
    so = np.concatenate([[0], np.cumsum([len(s[0]) for s in seeds])]).astype("<u8")
    f8 = lambda a: np.ascontiguousarray(a, "<f8")
    i4 = lambda a: np.ascontiguousarray(a, "<i4")
    T, P, V = earth["t"], earth["P"], earth["V"]
    rows = [f8(cat["ra"]), f8(cat["dec"]), f8(np.asarray(cat["mjd"]) + TDB), f8(np.asarray(cat["sig"]) * AS), f8(cat["V"])]
    irows = [i4(night), i4(cat["exp"]), i4(cat.get("lvl", np.zeros(len(night))))]
    srow = i4(np.concatenate([np.asarray(s[0]) for s in seeds] or [np.zeros(0)]))
    out, st = lib.grow(rows, irows, len(np.unique(night)), so, srow, f8([s[1] for s in seeds]), f8([s[2] for s in seeds]),
                       [float(p[k]) for k in PAR], float(T[0]), float(T[1] - T[0]), f8(P).ravel(), f8(V).ravel(), int(threads))
    res = []
    for s, r, q, tref, z, chi, n, arc, rms, fpr in out:
        c = dict(seed=s, rows=[int(v) for v in r], q=[_r(v, ".17e") for v in q], tref=_r(tref, ".9f"), z=[_r(v, ".15e") for v in z],
                 chi2=_r(chi, ".6e"), nights=n, arccut=_r(arc, ".4f"), rms=_r(rms, ".5f"), fpr=_r(fpr, ".6e"))
        c["chi2nu"] = c["chi2"] / (2 * len(c["rows"]) - 6)
        res.append(c)
    return res, dict(zip(STATS, st))


def dedup(cands):
    """The duplicate rule: best first (more nights, then lower chi2 / nu); a candidate sharing >= 2 rows with a kept one is dropped."""
    keep, owner = [], {}
    for c in sorted(cands, key=lambda c: (-c["nights"], c["chi2nu"], c["rows"])):
        cnt = {}
        for i in c["rows"]:
            for k in owner.get(i, ()):
                cnt[k] = cnt.get(k, 0) + 1
        if any(v >= 2 for v in cnt.values()):
            continue
        for i in c["rows"]:
            owner.setdefault(i, []).append(len(keep))
        keep.append(c)
    return keep


def shift(cat, seed, lo=20.0, hi=60.0):
    """Control: every night moved rigidly by lo-hi arcsec per axis (random sign and size per night and seed; the same shift
    for a night wherever it is applied, so seeds and catalogue of a control agree). Returns a new dict."""
    c = dict(cat, ra=np.array(cat["ra"], float), dec=np.array(cat["dec"], float))
    for nt in np.unique(c["night"]):
        g = np.random.default_rng([seed, int(nt)])
        s = g.choice([-1, 1], 2) * g.uniform(lo, hi, 2)
        m = c["night"] == nt
        c["ra"][m] = (c["ra"][m] + s[0] / 3600 / np.maximum(np.cos(np.radians(c["dec"][m])), .05)) % 360
        c["dec"][m] += s[1] / 3600
    return c


def control_seed(control):
    """'shift1' -> 1; None / 'real' -> None."""
    if control in (None, "", "real"):
        return None
    if not (str(control).startswith("shift") and str(control)[5:].isdigit()):
        raise ValueError(f"control {control!r}: expected shiftN (N a positive integer)")
    return int(str(control)[5:])


def pchance(c, nfree):
    """P(Poisson(fpr) >= nights - nfree): chance that the nights beyond the nfree that define the orbit (seed nights + minfar)
    are all chance attachments."""
    k = c["nights"] - nfree
    mu = c["fpr"]
    t = s = exp(-mu)
    if k <= 0:
        return 1.0
    for j in range(1, k):
        t *= mu / j
        s += t
    return max(0.0, 1.0 - s)


# ---------------------------------------------------------------- seeds + catalogue -> candidates
def unique_seeds(tables):
    """Seed tables (dicts off, key, g, gd; in the order to read them) -> [(sorted row keys, g, gd)], a row set once (first)."""
    u = {}
    for z in tables:
        k, off, g, gd = z["key"], z["off"], z["g"], z["gd"]
        for i in range(len(g)):
            r = tuple(sorted(k[off[i]:off[i + 1]].tolist()))
            u.setdefault(r, (r, float(g[i]), float(gd[i])))
    return list(u.values())


def grow(cat, tables, earth, par=None, control=None, threads=4):
    """The growth of a region (``pl.py grow`` of the survey). cat: ``multiyear.catalogue`` (sorted by key); tables: seed
    tables of the same mode, in the survey's order (``multiyear.seed_tables``); par: growth parameters plus fchi, pfa,
    rawgate (FINAL); control: None or 'shiftN' (the catalogue is shifted here; the seeds must be that control's).
    -> dict(cands (after the final cuts and the duplicate rule, each with ids, det, gamma, pch), sets (every set before the
    cuts: n, chi, fpr, pch, rms), stat, nseeds, missing (seeds with a row not in the catalogue), nraw)."""
    par = dict(par or {})
    fin = {k: par.pop(k, v) for k, v in FINAL.items()}
    S = unique_seeds(tables)
    n = control_seed(control)
    if n is not None:
        cat = shift(cat, n)
    order = np.argsort(cat["key"])
    ids = cat["key"][order]
    seeds, miss = [], 0
    for rows, g, gd in S:
        r = np.array(rows, np.uint64)
        j = np.minimum(np.searchsorted(ids, r), len(ids) - 1)
        if (ids[j] != r).any():
            miss += 1
            continue
        seeds.append((order[j], g, gd))
    if fin["rawgate"] and "lvl" in cat:
        cat = dict(cat, lvl=np.zeros_like(cat["lvl"]))
    out, st = run(cat, seeds, earth, par, threads)
    mf = int(dict(PAR, **par)["minfar"])
    for o in out:
        o["pch"] = pchance(o, len(np.unique(cat["night"][seeds[o["seed"]][0]])) + mf)
    sets = [dict(n=o["nights"], chi=o["chi2nu"], fpr=o["fpr"], pch=o["pch"], rms=o["rms"]) for o in out]
    keep = dedup([o for o in out if o["chi2nu"] <= fin["fchi"] and o["pch"] <= fin["pfa"]])
    for o in keep:
        r = np.array(o["rows"])
        o["ids"] = [int(v) for v in cat["key"][r]]
        o["det"] = [[float(cat["ra"][i]), float(cat["dec"][i]), float(cat["mjd"][i]), float(cat["V"][i])] for i in r]
        o["gamma"] = o["q"][4]
    return dict(cands=keep, sets=sets, stat=st, nseeds=len(seeds), missing=miss, nraw=len(out), control=control or "real",
                par=dict(par, **fin))
