"""OrbitSift Archival Survey Simulator: self-checks on a small synthetic survey (no real data needed)."""
import json

import numpy as np

from orbitsift import survey as S


def _circ(n=200, r=40.0, seed=1):
    rng = np.random.default_rng(seed)
    return dict(a=np.full(n, r), e=np.zeros(n), inc=rng.uniform(0, 5, n), node=rng.uniform(0, 360, n), peri=np.zeros(n), M=rng.uniform(0, 360, n),
                epoch=np.full(n, 58000.0), H=np.full(n, 6.0), frame="bary")


def test_propagate_circular():
    p = _circ(5)
    r0, v0 = S.el2rv(p["a"], p["e"], p["inc"], p["node"], p["peri"], p["M"], S.K2)
    dt = np.full(5, 3650.0)
    x = S.propagate(r0, v0, dt)
    assert np.allclose(np.linalg.norm(x, axis=1), 40.0, rtol=1e-9)
    ang = np.degrees(np.arccos(np.einsum("ij,ij->i", x, r0) / 1600.0))
    assert np.allclose(ang, np.degrees(np.sqrt(S.K2 / 40.0 ** 3) * 3650.0), atol=1e-6)


def test_rules():
    assert S.linkable(np.array([0, 5, 20, 30])) and not S.linkable(np.array([0, 50, 100, 150]))
    n = np.array([0, 20, 40, 400, 420, 440, 460])
    assert S.desrule(n, 40) and not S.desrule(n[:6], 40)


def _survey(tmp, p, coef):
    """one exposure per night (2 seasons, 6 nights each) pointed at every object's mean position: the observer is a circular 1-au Earth."""
    nights = np.r_[58000 + np.array([0, 3, 10, 20, 25, 30]), 58365 + np.array([0, 3, 10, 20, 25, 30])].astype(float)
    r0, v0 = S.el2rv(p["a"], p["e"], p["inc"], p["node"], p["peri"], p["M"], S.K2)
    E = lambda t: np.stack([np.cos(2 * np.pi * (t - 58000) / 365.25), np.sin(2 * np.pi * (t - 58000) / 365.25), 0 * t], -1)
    ex = dict(name=[], mjd=[], tdb=[], ra=[], dec=[], band=[], dep=[], dens=[], night=[], obs=[], sun=[])
    for t in nights:
        for k in range(len(p["a"])):
            x = S.propagate(r0[k:k + 1], v0[k:k + 1], np.array([t - 58000.0]))[0] - E(np.array([t]))[0]
            ex["ra"].append(np.degrees(np.arctan2(x[1], x[0])) % 360); ex["dec"].append(np.degrees(np.arcsin(x[2] / np.linalg.norm(x))))
            ex["name"].append(f"e{t:.0f}_{k}"); ex["mjd"].append(t + k * 1e-4); ex["tdb"].append(t + k * 1e-4); ex["band"].append("r"); ex["dep"].append(25.0)
            ex["dens"].append(1e5); ex["night"].append(int(t)); ex["obs"].append(E(np.array([t]))[0]); ex["sun"].append(np.zeros(3))
    ex = {k: np.array(v) for k, v in ex.items()}; ex.update(sun_t=np.array([50000.0, 70000.0]), sun_x=np.zeros((2, 3)), sun_v=np.zeros((2, 3)))
    for c in ("nsc", "d25"): np.savez(tmp / f"exposures_{c}.npz", **ex)
    tmpl = {"1": [-3600, 3600, 3600, -3600, -3600, -3600, 3600, 3600]}                         # one 2x2 deg square chip
    (tmp / "decam_template.json").write_text(json.dumps(tmpl))
    th = [10.0] + [0.0] * 9 + [5.0] + [0.0] * 9 + [np.log(0.2)] + [0.0] * 3                     # plateau ~1, m50 = depth + 5: always detected
    det = dict(bands=["g", "r", "i", "z", "Y", "VR"], levels={lev: dict(theta=th) for lev in ("orph", "kept")})
    for c in ("nsc", "d25"): (tmp / f"det_{c}.json").write_text(json.dumps(det))
    (tmp / "units.json").write_text(json.dumps(dict(nsc_dense=dict(tiles=[a * 1000 + d + 100 for a in range(360) for d in range(-40, 40)], rows={}))))
    (tmp / "link_nsc_dense.json").write_text(json.dumps(dict(coef=coef)))
    (tmp / "manifest.json").write_text(json.dumps(dict(colours=dict(g=0, r=0, i=0, z=0, Y=0, VR=0))))
    return S.Survey.load(str(tmp))


def test_simulate_expected_fraction(tmp_path):
    """every object is detected on 6 nights in each season; with a constant unit probability 0.5 the found count matches the expectation within 3 sigma"""
    p = _circ(150)
    sv = _survey(tmp_path, p, [0.0] * len(S.XNAMES))
    R = sv.rows(p, "nsc")
    assert len(np.unique(R["obj"])) == 150 and (R["lvl"] == 0).all()
    out = sv.simulate(p, seed=3, pipelines=("nsc_dense",))
    pp, nu = out["p"]["nsc_dense"], out["units"]["nsc_dense"]
    assert (nu > 0).mean() > 0.95 and np.allclose(pp, 1 - 0.5 ** nu)          # union over the object's rule-passing units
    f = out["found"]["nsc_dense"].sum()
    assert abs(f - pp.sum()) < 3 * np.sqrt((pp * (1 - pp)).sum())
