"""Outbound privacy (17 Nov 2026): no request may carry the caller's exact position or orbit; the answer the caller
gets must be the one of the old exact-position request. Fake services stand in for the network."""
import csv
import io
import json
import re
import tempfile
import urllib.parse

import numpy as np
import pytest

from orbitsift import archives, catalog, extend, images, known, net, orbit

RA, DEC = 123.2567, -12.7656          # the caller's (secret) position; tile cell 123..124, -13..-12, centre 123.5, -12.5
NUM = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"


def leaks(sent, ra=RA, dec=DEC, tol=0.1):
    """Numbers in the sent requests within tol [deg] of the caller's RA or Dec, as degrees, RA hours or sexagesimal."""
    txt = urllib.parse.unquote_plus(" ".join(sent))
    nums = [float(x) for x in re.findall(NUM, txt)]
    nums += [float(h) + float(m) / 60 + float(x) / 3600 for h, m, x in re.findall(r"(\d+)[-: ](\d+)[-: ](\d+(?:\.\d*)?)", txt)]
    return [x for x in nums if min(abs(x - ra), abs(abs(x) - abs(dec)), 15 * abs(x - ra / 15)) < tol]


def hms(x):
    h = x / 15
    return f"{int(h):02d}:{int(h * 60 % 60):02d}:{h * 3600 % 60:06.3f}"


def dms(y):
    z = abs(y)
    return f"{'-' if y < 0 else '+'}{int(z):02d} {int(z * 60 % 60):02d}'{z * 3600 % 60:05.2f}\""


def sep(a, d, a0, d0):
    return images._sep(np.asarray(a, float), np.asarray(d, float), a0, d0)


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    catalog._tile_rows.cache_clear()
    extend.exposure_table.cache_clear()


rng = np.random.default_rng(5)
STARS = np.c_[RA + rng.uniform(-1.5, 1.5, 30000), DEC + rng.uniform(-1.5, 1.5, 30000), rng.uniform(12, 21, 30000)]


def fake(sent, ccds=None, objs=None):
    """Data Lab TAP, ESA Gaia TAP, NOIRLab SIA, sb_ident and SkyBoT, answering from STARS / ccds / objs."""
    def fetch(url, data=None, headers=None, timeout=None, retries=None):
        sent.append(url + " " + (data.decode() if data else ""))
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        if "QUERY" in (data or b"").decode():
            Q = urllib.parse.parse_qs(data.decode())["QUERY"][0]
            m = np.ones(len(STARS), bool)
            for a, d, r in re.findall(rf"(?:Q3C_RADIAL_QUERY\(ra, dec|CIRCLE\('ICRS'), {NUM}, {NUM}, {NUM}\)", Q):
                m &= sep(STARS[:, 0], STARS[:, 1], float(a), float(d)) <= float(r)
            for a0, a1, d0, d1 in re.findall(rf"ra >= {NUM} AND ra < {NUM} AND dec >= {NUM} AND dec < {NUM}", Q):
                m &= (STARS[:, 0] >= float(a0)) & (STARS[:, 0] < float(a1)) & (STARS[:, 1] >= float(d0)) & (STARS[:, 1] < float(d1))
            for a0, a1, d0, d1 in re.findall(rf"ra BETWEEN {NUM} AND {NUM} AND dec BETWEEN {NUM} AND {NUM}", Q):
                m &= (STARS[:, 0] >= float(a0)) & (STARS[:, 0] <= float(a1)) & (STARS[:, 1] >= float(d0)) & (STARS[:, 1] <= float(d1))
            for g in re.findall(rf"phot_g_mean_mag < {NUM}", Q):
                m &= STARS[:, 2] < float(g)
            out = io.StringIO()
            w = csv.writer(out)
            w.writerow(["ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", "mag_r", "mag_g"])
            w.writerows([[f"{a:.9f}", f"{d:.9f}", "1.5", "-2.0", f"{g:.4f}", f"{g:.4f}", ""] for a, d, g in STARS[m]])
            return out.getvalue().encode()
        if "sia/vohdu" in url:
            a, d = (float(x) for x in q["POS"][0].split(","))
            r = float(q["SIZE"][0]) + float(np.hypot(*images.CCD_HALF))      # footprint touches the circle
            return json.dumps([{"RESULTS": {"MORE": False}}] + [c for c in ccds if sep(c["ra_center"], c["dec_center"], a, d) <= r]).encode()
        if "sb_ident" in url:
            a, d = known._deg(q["fov-ra-center"][0], True), known._deg(q["fov-dec-center"][0])
            hr, hd = float(q["fov-ra-hwidth"][0]), float(q["fov-dec-hwidth"][0])
            rows = [[n, hms(x), dms(y), "", "", f"{sep(x, y, a, d) * 3600:.2f}", v]
                    for n, x, y, v in objs if abs((x - a) * np.cos(np.radians(d))) <= hr and abs(y - d) <= hd]
            return json.dumps({"fields_first": ["Object name", "Astrometric RA (hh:mm:ss)", "Astrometric Dec (dd mm'ss\")",
                                                'Dist. from center RA (")', 'Dist. from center Dec (")', 'Dist. from center Norm (")',
                                                "Visual magnitude (V)"], "data_first_pass": rows}).encode()
        if "skybot" in url:
            a, d, r = float(q["-ra"][0]), float(q["-dec"][0]), float(q["-rd"][0])
            lines = ["# Num | Name | RA(h) | DE(deg) | Class | Mv | Err | d(arcsec)"]
            for n, x, y, v in objs:
                if sep(x, y, a, d) <= r:
                    lines.append(f" - | {n} | {hms(x).replace(':', ' ')} | {dms(y).replace(chr(39), ' ')[:-1]} | TNO | {v} | 1.0 | "
                                 f"{sep(x, y, a, d) * 3600:.3f}")
            return "\n".join(lines).encode()
        raise AssertionError("unexpected request " + url)
    return fetch


def both(monkeypatch, call, a=RA, d=DEC, **kw):
    """call() with OUTBOUND exact (the old request) and field (the new) -> (old, new, requests of the new one)."""
    out = []
    for mode in ("exact", "field"):
        sent = []
        monkeypatch.setattr(net, "OUTBOUND", mode)
        monkeypatch.setattr(net, "fetch", fake(sent, **kw))
        monkeypatch.setenv("ORBITSIFT_CACHE", tempfile.mkdtemp())       # each mode starts from an empty cache
        catalog._tile_rows.cache_clear()
        out += [call(), sent]
    old, sent_old, new, sent_new = out
    assert leaks(sent_old, a, d), "the fake services should see the position in exact mode (test sanity)"
    return old, new, sent_new


def test_extend_gaia_and_ls10_per_tile(monkeypatch):
    for a, d, r in ((RA, DEC, 0.08), (123.92, -12.08, 0.15)):          # the second circle spans four tile cells
        old, new, sent = both(monkeypatch, lambda: extend._gaia(a, d, r, 59000.0), a, d)
        assert not leaks(sent, a, d, 0.05) and sent
        assert len(old[0]) > 10 and sorted(map(tuple, np.column_stack(old).round(9))) == sorted(map(tuple, np.column_stack(new).round(9)))
    old, new, sent = both(monkeypatch, lambda: extend._ls10(RA, DEC, 0.1))
    assert not leaks(sent) and len(old) > 10
    assert sorted((x["ra"], x["dec"]) for x in old) == sorted((x["ra"], x["dec"]) for x in new)


def test_images_gaia_stars_per_tile(monkeypatch):
    old, new, sent = both(monkeypatch, lambda: images.gaia_stars(RA, DEC))
    assert not leaks(sent) and len(old["ra"]) > 10
    assert sorted(zip(old["ra"], old["dec"], old["g"])) == sorted(zip(new["ra"], new["dec"], new["g"]))
    monkeypatch.setattr(net, "fetch", lambda *a, **k: pytest.fail("no bulk prefetch in field mode"))
    images.gaia_prefetch([(RA, DEC)])


def test_archive_hdus_tile_centred(monkeypatch):
    ccds = [dict(archive_filename=f"/a/c4d_{k:05d}.fits.fz", hdu_idx=k % 62, instrument="decam", ra_center=a, dec_center=d)
            for k, (a, d) in enumerate(np.c_[RA + rng.uniform(-2, 2, 3000), DEC + rng.uniform(-2, 2, 3000)])]
    for size in (0.6, 0.001, 0.3):
        old, new, sent = both(monkeypatch, lambda: images.archive_hdus(RA, DEC, size), ccds=ccds)
        assert not leaks(sent) and len(old) > 0
        o, n = {x["archive_filename"] for x in old}, {x["archive_filename"] for x in new}
        extra = [x for x in new if x["archive_filename"] in n - o]       # kept by the 0.01 deg margin; callers test CCDs themselves
        assert o <= n and all(sep(x["ra_center"], x["dec_center"], RA, DEC) > size + np.hypot(*images.CCD_HALF) for x in extra)


OBJS = [(f"obj{k}", a, d, f"{v:.1f}") for k, (a, d, v) in enumerate(np.c_[RA + rng.uniform(-1.2, 1.2, 400),
                                                                          DEC + rng.uniform(-1.2, 1.2, 400), rng.uniform(18, 24, 400)])]
OBJS += [("near1", RA + 0.01, DEC - 0.02, "21.0"), ("near2", RA - 0.03, DEC + 0.01, "22.5")]


@pytest.mark.parametrize("backend,hw,maxd", [("jpl", 0.05, 300.0), ("jpl", 0.5, 1800.0), ("skybot", 0.1, 300.0), ("skybot", 0.5, 1800.0)])
def test_identify_tile_centred(monkeypatch, backend, hw, maxd):
    old, new, sent = both(monkeypatch, lambda: known.identify(RA, DEC, 59000.3, "W84", half_width=hw, max_dist=maxd, backend=backend),
                          objs=OBJS)
    assert not leaks(sent) and len(old) >= 2
    assert [x[0] for x in old] == [x[0] for x in new] and np.allclose([x[1] for x in old], [x[1] for x in new], atol=0.1)


def test_ssois_blocked_and_local_table(monkeypatch, tmp_path):
    monkeypatch.setattr(net, "OUTBOUND", "field")
    monkeypatch.setattr(net, "fetch", lambda *a, **k: pytest.fail("no request: " + str(a[0])[:200]))
    el = dict(a=44.0, e=0.1, i=12.0, node=80.0, peri=150.0, M=20.0)
    with pytest.raises(net.OutboundBlocked, match="allow_ssois"):
        archives.ssois(el, "2020-01-01", "2014-01-01", "2014-12-31")
    with pytest.raises(net.OutboundBlocked):
        extend.run(None, 23.0, "2014-01-01", "2014-12-31")
    # the local table: a cloud of clones, exposures centred near some predicted positions and far from the others
    t0 = 2458850.5
    s0 = orbit.state_from_elements(*el.values(), t0, helio=False)
    S = s0 + np.r_[[np.zeros(6)], rng.normal(0, 1, (99, 6)) * [1e-3, 1e-3, 1e-3, 1e-7, 1e-7, 1e-7]]
    mjd = np.linspace(56700, 57000, 40)
    R, D = orbit.predict(S[:1], t0, mjd, "500")
    off = np.where(np.arange(40) % 2, 0.3, 3.0)                       # even: 3 deg away (miss), odd: 0.3 deg (hit)
    p = tmp_path / "exposures.csv"
    p.write_text("productID,mjd,band,exptime,ra,dec\n" + "".join(f"{k}p,{m},r,120,{a + o},{d}\n" for k, (m, a, d, o) in
                                                                   enumerate(zip(mjd, R[0], D[0], off))))
    got = extend.table_rows([p], S, t0, "2014-01-01", "2015-12-31", 24)
    ssois_like = [dict(Image=f"{k}p", Ext="", MJD=str(m), Filter="r", Exptime="120", **{"Telescope/Instrument": "CFHT/MegaCam"})
                  for k, m in enumerate(mjd) if k % 2]                 # what an SSOIS answer lists: the fields holding the object
    key = lambda x: (x["archive"], x["id"], round(x["mjd"], 5))
    assert sorted(map(key, archives.connectors(["cadc"])["cadc"].exposures(got))) == \
        sorted(map(key, archives.connectors(["cadc"])["cadc"].exposures(ssois_like)))
