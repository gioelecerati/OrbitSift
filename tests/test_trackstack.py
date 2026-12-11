"""trackstack: the Rust sampling and search over orbits and nulls equal the numpy/scipy code they replace
(the reference numpy search: scipy map_coordinates, first covered CCD wins), and a planted source along one orbit is found there."""
import numpy as np
import pytest
from astropy.wcs import WCS
from scipy import ndimage as nd

from orbitsift import _native, trackstack as ts

pytestmark = pytest.mark.skipif(_native.lib is None or not hasattr(_native.lib, "stack_scan"), reason="orbitsift-native not installed")


def _wcs(ra0, de0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra0, de0]
    w.wcs.crpix = [100.5, 80.5]
    w.wcs.cd = [[-0.263 / 3600, 0.0], [0.0, 0.263 / 3600]]
    return w


def _case(seed=0, nexp=6, n=3000):
    rng = np.random.default_rng(seed)
    mjd = np.array([57000.0, 57001.0, 57400.0, 57401.0, 57760.0, 57761.0])[:nexp]
    season = ts.season_of(mjd)
    # orbits: a family of straight tracks; orbit 1234 carries the source
    a = rng.uniform(-1, 1, (n, 2)) * [20, 12]
    ra = 150.0 + (a[:, 0][None] + 0.4 * np.arange(nexp)[:, None]) / 3600
    de = 2.0 + (a[:, 1][None] - 0.3 * np.arange(nexp)[:, None]) / 3600
    ccds = []
    for e in range(nexp):
        for c, dx in enumerate((-0.006, 0.006)):                       # two overlapping CCDs per exposure
            Z = rng.normal(0, 1, (160, 200)).astype(np.float32)
            s = np.full(Z.shape, 1.5, np.float32)
            s[:, :30] = 0                                              # a masked strip
            w = _wcs(150.0 + dx * (c - 0.5) * 0.2, 2.0)
            x, y = w.all_world2pix(ra[e, 1234], de[e, 1234], 0)
            yy, xx = np.mgrid[:160, :200]
            Z += (3.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.5 ** 2))).astype(np.float32)
            ccds.append(dict(Z=Z, s=s, wcs=w, exp=e))
    return ccds, ra, de, season


def _py_sample(st, ccds, shift):
    """Reference numpy sampling on every exposure: (Z, s) (n_exp, n)."""
    Zo, So = np.zeros((st.nexp, st.n), np.float32), np.zeros((st.nexp, st.n), np.float32)
    for c, cc in enumerate(ccds):
        e = cc["exp"]
        d = st.jinv[c] @ np.asarray(shift[e], float)
        x, y = st.x[c] + d[0], st.y[c] + d[1]
        ny, nx = cc["Z"].shape
        inn = (x > 1) & (x < nx - 2) & (y > 1) & (y < ny - 2)
        z, s = np.zeros(st.n, np.float32), np.zeros(st.n, np.float32)
        z[inn] = nd.map_coordinates(cc["Z"], [y[inn], x[inn]], order=1)
        s[inn] = nd.map_coordinates(cc["s"], [y[inn], x[inn]], order=0)
        m = (So[e] == 0) & (s > 0)
        Zo[e][m], So[e][m] = z[m], s[m]
    return Zo, So


def test_trackstack_matches_numpy_and_finds_the_source():
    ccds, ra, de, season = _case()
    fam = (np.arange(ra.shape[1]) % 3).astype(np.uint32)
    st = ts.Stack(ccds, ra, de, season, fam=fam, nfam=3)
    shifts = np.r_[np.zeros((1, st.nexp, 2)), ts.null_shifts(np.random.default_rng(1), 4, season, "A", rmin=3, rmax=12),
                   ts.null_shifts(np.random.default_rng(2), 3, season, "B", rmin=3, rmax=12)]
    Tm, J, Den, Cnt = st.scan(shifts)
    Zr, Sr = st.sample(shifts)
    for k in range(len(shifts)):
        Zp, Sp = _py_sample(st, ccds, shifts[k])
        assert np.array_equal(Zr[k][Sp > 0], Zp[Sp > 0]) and np.array_equal(Sr[k], Sp)
        T, den = ts.T_of(Zp, Sp, season)
        for f in range(3):
            m = (fam == f) & np.isfinite(T)
            j = np.flatnonzero(m)[np.argmax(T[m])]
            assert (Tm[k, f], J[k, f], Den[k, f], Cnt[k, f]) == (T[j], j, den[j], m.sum())
    j = int(J[0, np.argmax(Tm[0])])
    assert j == 1234 and Tm[0].max() > Tm[1:].max() + 2                  # the planted orbit, well above the nulls
    lo = ts.loso(st, Zr[0], Sr[0], np.random.default_rng(7), n_null=50, rmin=3, rmax=12)
    assert all(v["p"] < 0.1 for v in lo.values() if "p" in v)


def test_radec_corrected_reproduces_reference_states():
    from orbitsift.orbit import predict
    rng = np.random.default_rng(3)
    X = np.c_[rng.normal(40, 0.1, (50, 1)), rng.normal(0, 0.1, (50, 2)), rng.normal(0, 1e-4, (50, 1)), rng.normal(2.7e-3, 1e-5, (50, 1)), rng.normal(0, 1e-4, (50, 1))]
    mjd = np.array([57000.0, 57400.0, 58000.0])
    ra, de = predict(X[:5], 2457000.5, mjd, "W84")
    fake_ra, fake_de = ra + 1e-4, de - 2e-4                                       # a known "N-body" offset on the references
    r2, d2 = ts.radec_corrected(X[:5], 2457000.5, mjd, "W84", X[:5], fake_ra, fake_de, np.arange(5), np.arange(5), np.zeros(5))
    assert np.allclose(r2, fake_ra, atol=1e-12) and np.allclose(d2, fake_de, atol=1e-12)


def test_nms_matches_numpy():
    rng = np.random.default_rng(5)
    X, Y = rng.uniform(0, 30, (4, 800)), rng.uniform(0, 30, (4, 800))
    alive, keep = np.ones(800, bool), []                                   # reference numpy nms on sorted candidates
    while alive.any() and len(keep) < 60:
        a = int(np.argmax(alive)); keep.append(a); alive[a] = False
        alive &= np.max(np.hypot(X - X[:, a:a + 1], Y - Y[:, a:a + 1]), 0) >= 6.0
    assert ts.nms(X, Y, 60, 6.0).tolist() == keep


def test_night_lookup_matches_numpy():
    from orbitsift.orbit import GM_BARY as gm
    rng = np.random.default_rng(9)
    x0 = np.c_[rng.normal(55, 0.01, 200), rng.normal(5, 0.01, 200), rng.normal(2, 0.01, 200)]
    v0 = np.c_[rng.normal(0, 1e-6, 200), rng.normal(2.2e-3, 1e-6, 200), rng.normal(0, 1e-6, 200)]
    t0, jd, obs, vobs = 2459000.5, 2457480.3, np.array([-0.9, 0.4, 0.17]), np.array([-0.008, -0.015, -0.006])

    def prop(x, v, t):                                                     # reference numpy RK4 (40-day steps)
        acc = lambda x: -gm * x / np.sqrt((x * x).sum(1))[:, None] ** 3
        tc, sg = t0, np.sign(t - t0)
        while abs(t - tc) > 1e-9:
            h = sg * min(40.0, abs(t - tc))
            k1v, k1x = acc(x), v; k2v, k2x = acc(x + 0.5 * h * k1x), v + 0.5 * h * k1v
            k3v, k3x = acc(x + 0.5 * h * k2x), v + 0.5 * h * k2v; k4v, k4x = acc(x + h * k3x), v + h * k3v
            x, v, tc = x + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x), v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v), tc + h
        return x, v
    x, v = prop(x0, v0, jd)
    p = x - obs; p = p - v * (np.sqrt((p * p).sum(1)) / 173.1446326742403)[:, None]
    ra, de = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360, np.degrees(np.arcsin(p[:, 2] / np.sqrt((p * p).sum(1))))
    ra0, de0, th = float(np.median(ra)), float(np.median(de)), 0.3
    a, d, a0, d0 = np.radians(ra), np.radians(de), np.radians(ra0), np.radians(de0)
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi, eta = np.degrees(np.cos(d) * np.sin(a - a0) / c) * 3600, np.degrees((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c) * 3600
    gx, gy = (np.cos(th) * xi + np.sin(th) * eta + 200) / 0.3, (-np.sin(th) * xi + np.cos(th) * eta + 200) / 0.3
    yy, xx = np.mgrid[:1024, :1024].astype(np.float32)
    night = dict(jd=jd, obs=obs, vobs=vobs, frame=(ra0, de0, th, -200.0, -200.0), offset=(0.0, 0.0), tiles=np.array([[0, 0, 0, 0, 0, 2]]),
                 cls=np.array([[0, 0], [1e3, 1e3]], np.float32), nu=np.stack([xx + 2 * yy, -xx]), be=np.ones((2, 1024, 1024), np.float32))
    nu, be, P = ts.night_lookup(x0, v0, t0, gm, [night], want_pos=True)
    assert np.allclose(P[0, :, 0], gx, rtol=0, atol=1e-7) and np.allclose(P[0, :, 1], gy, rtol=0, atol=1e-7)
    m = (gx >= 0) & (gy >= 0) & (gx < 1800) & (gy < 1800)                                          # inside the tile: class 0, bilinear = exact on a plane
    assert m.sum() > 50 and np.allclose(nu[0, m], (gx[m] + 2 * gy[m]) / 2, atol=1e-3) and (be[0, m] == 1).all() and (be[0, ~m] == 0).all()
    pz = ts.night_lookup(x0, v0, t0, gm, [dict(night, pool=night["nu"][:1].repeat(2, 0))], pooled=True)[0]   # floor pixel
    assert np.array_equal(pz[0, m], (np.floor(gx[m] / 2) + 2 * np.floor(gy[m] / 2)).astype(np.float32))
    with pytest.raises(ValueError, match="classes"):                                              # cls must be (n_cls, 2)
        ts.night_lookup(x0, v0, t0, gm, [dict(night, cls=np.zeros((2, 3), np.float32))])


def test_nan_map_is_refused():
    """A NaN in a Z map would make every orbit crossing it invalid (T = NaN): refused with a clear error."""
    ccds, ra, de, season = _case(1, 3, 1300)
    ccds[0]["Z"][5, 5] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ts.Stack(ccds, ra, de, season)
