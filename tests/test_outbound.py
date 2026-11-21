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
    old, new, sent = both(monkeypatch, lambda: known.identify(RA, DEC, 59000.3, "W84", half_width=hw, max_dist=maxd, backend=backend,
                                                              allow=True), objs=OBJS)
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


# ---- call sites added since PR #15, the per-run flags, strict mode, the request log and the contact (18 Nov 2026)

def test_gaia_field_mode_never_asks_esa_or_the_grid(monkeypatch):
    old, new, sent = both(monkeypatch, lambda: images.gaia_stars(RA, DEC, 0.12))
    assert not leaks(sent) and not any("esac" in s or "gaia3grid" in s for s in sent) and len(old["ra"]) > 10


def test_noirlab_ccds_tile_centred(monkeypatch):
    """lov --verify, unused and extend find an exposure's CCDs through noirlab.ccds: same CCDs, no position sent."""
    from orbitsift.archives import noirlab
    exp = dict(id="c4d_170101_010203", inst="DECam")
    ccds = [dict(archive_filename=f"/a/{exp['id'] if k < 62 else 'c4d_170102_000000'}_ooi_r_v1.fits.fz", hdu_idx=k % 62,
                 md5sum=f"{k:032x}", file_dateobs="2017-01-01T01:02:03", filter="r", exposure=90.0, proposal="x", instrument="decam",
                 file_release_date="2018-01-01", ra_center=RA - 1.0 + 2.0 * (k % 62 % 8) / 8, dec_center=DEC - 1.0 + 2.0 * (k % 62 // 8) / 8)
            for k in range(124)]
    pos = (np.array([RA, RA + 0.002]), np.array([DEC, DEC + 0.001]))
    old, new, sent = both(monkeypatch, lambda: noirlab.ccds(exp, *pos), ccds=ccds)
    assert not leaks(sent) and old and [x["hdu_idx"] for x in old] == [x["hdu_idx"] for x in new]


def test_noirlab_by_header_tile_centred(monkeypatch):
    """The fallback search of noirlab.ccds (adv_search box): around the tile cell, not the positions."""
    from orbitsift.archives import noirlab
    for mode in ("exact", "field"):
        sent = []
        monkeypatch.setattr(net, "OUTBOUND", mode)
        monkeypatch.setattr(net, "fetch", lambda url, data=None, *a, **k: sent.append(url + " " + data.decode()) or b'[{}]')
        assert noirlab.by_header(dict(id="c4d_170101_010203"), np.array([RA]), np.array([DEC])) == []
        box = {k: v for k, *v in json.loads(sent[0].split(" ", 1)[1])["search"]}
        centre = (sum(box["ra_center"]) / 2, sum(box["dec_center"]) / 2)
        assert np.allclose(centre, (RA, DEC) if mode == "exact" else (123.5, -12.5), atol=1e-3)


def test_noirlab_by_name_sends_only_the_exposure(monkeypatch):
    """The ID-only path (extend --exposures, unused): files by exposure name, headers by md5, the CCD chosen here from the
    header WCS; a 2013-14 'tu' name falls back to the archive names of its start hour (file within 3 s of the start).
    In strict mode every request is on the allowlist, and none carries a number near the position."""
    from orbitsift.archives import noirlab

    def hdr(ra0):
        return {"CRVAL1": ra0, "CRVAL2": DEC, "CRPIX1": 1024.5, "CRPIX2": 2048.5, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
                "CD1_1": -7.3e-5, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 7.3e-5, "NAXIS1": 2048, "NAXIS2": 4096}
    f = lambda n, md5, t: {"md5sum": md5, "archive_filename": f"/a/{n}.fits.fz", "release_date": "2015-01-01", "dateobs_min": t}
    sent = []

    def fetch(url, data=None, *a, **k):
        net._check(url, data)
        sent.append(url + " " + (data.decode() if data else ""))
        if "/api/header/" in url:                                       # CCD 1 holds the position, CCD 0 is 0.3 deg west
            return json.dumps([{}, hdr(RA - 0.3), hdr(RA)]).encode()
        q = json.loads(data)["search"][-1][1]
        if q == "c4d_140301_030651_ooi":
            return json.dumps([{}, f("c4d_140301_030651_ooi_g_ls11", "a" * 32, "2014-03-01T03:03:00Z")]).encode()
        if q == "c4d_140301_03":                                        # start 03:03:00; a file 10 s later is another exposure
            return json.dumps([{}, f("c4d_140301_030651_ooi_g_ls11", "a" * 32, "2014-03-01T03:03:01.5Z"),
                               f("c4d_140301_030811_ooi_g_ls11", "b" * 32, "2014-03-01T03:03:11Z")]).encode()
        return b"[{}]"
    monkeypatch.setattr(net, "fetch", fetch)
    monkeypatch.setitem(net.settings, "strict", True)
    pos = (np.array([RA, RA + 0.002]), np.array([DEC, DEC + 0.001]))
    start = 56717 + 3 / 24 + 3 / 1440                                  # 2014-03-01 03:03:00 UTC
    got = noirlab.ccds(dict(id="c4d_140301_030651", inst="DECam", by_id=True, mjd=start), *pos)
    assert [(x["hdu_idx"], x["md5sum"]) for x in got] == [(1, "a" * 32)]
    got = noirlab.ccds(dict(id="tu2199234", inst="DECam", by_id=True, mjd=start), *pos)
    assert [(x["hdu_idx"], x["md5sum"]) for x in got] == [(1, "a" * 32)]
    assert not leaks(sent) and not any("_center" in s or "sia" in s for s in sent)
    assert [json.loads(s.split(" ", 1)[1])["search"][-1][1] for s in sent if "find" in s] == ["c4d_140301_030651_ooi", "tu2199234_ooi",
                                                                                               "c4d_140301_03"]


def test_vet_static_query_per_tile(monkeypatch):
    """vet's static-source test (catalog.objects_near, on by default): the objects of the tile cell, cut here."""
    old, new, sent = both(monkeypatch, lambda: catalog.objects_near(RA + 0.00001, DEC, 300.0))
    assert not leaks(sent) and len(old) > 0
    assert sorted((x["ra"], x["dec"]) for x in old) == sorted((x["ra"], x["dec"]) for x in new)


def test_ps1_zero_point_at_the_ccd_centre(monkeypatch, tmp_path):
    """images.measure's PS1 photometry query: centred on the CCD (field level), not on the prediction."""
    from test_photutils import fake_ccd
    G, (ra, de) = fake_ccd(tmp_path / "c.fits")
    monkeypatch.setattr(images, "gaia_stars", lambda *a, **k: G)
    pred = lambda mid: (ra + 0.4 / 3600, de - 0.3 / 3600, np.eye(2) * 0.5 ** 2)
    got = {}
    for mode in ("exact", "field"):
        sent = []
        monkeypatch.setattr(net, "OUTBOUND", mode)
        monkeypatch.setenv("ORBITSIFT_CACHE", tempfile.mkdtemp())
        monkeypatch.setattr(net, "fetch", lambda url, *a, **k: sent.append(url) or b"raMean,decMean,gMeanPSFMag,iMeanPSFMag,rMeanPSFMag\n")
        images.measure(tmp_path / "c.fits", pred)
        (u,) = [s for s in sent if "panstarrs" in s]
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(u).query)
        got[mode] = float(q["ra"][0]), float(q["dec"][0]), float(q["radius"][0])
    w = images.TPV(dict(__import__("astropy.io.fits", fromlist=["x"]).getheader(tmp_path / "c.fits", 1)))
    centre = [float(v) for v in w.pix2world(350, 350)]
    assert abs(got["exact"][0] - pred(0)[0]) < 1e-4 and abs(got["field"][0] - centre[0]) < 1e-4 and abs(got["field"][1] - centre[1]) < 1e-4
    assert got["field"][2] == 0.2


def test_per_run_flags(monkeypatch, tmp_path):
    """SSOIS, sb_ident/SkyBoT and CADC/PS1 cutouts: refused without the run's flag, before any request."""
    from orbitsift.archives import cadc, ps1
    monkeypatch.setattr(net, "OUTBOUND", "field")
    monkeypatch.setattr(net, "ALLOW", set())
    monkeypatch.setattr(net, "fetch", lambda *a, **k: pytest.fail("no request: " + str(a[0])[:200]))
    for call in (lambda: known.identify(RA, DEC, 59000.3), lambda: known.identify(RA, DEC, 59000.3, backend="skybot"),
                 lambda: known.forward(np.zeros((1, 6)) + [40, 0, 0, 0, 0.003, 0], 2459000.5, 59000.3),
                 lambda: cadc.fetch({}, None, tmp_path), lambda: ps1.fetch({}, None, tmp_path),
                 lambda: extend.run(None, 23.0, "2014-01-01", "2014-12-31", ["cadc", "noirlab"], exposures=[tmp_path / "x.csv"])):
        with pytest.raises(net.OutboundBlocked):
            call()
    monkeypatch.setattr(net, "ALLOW", {"ident"})                         # ORBITSIFT_ALLOW=ident
    with pytest.raises(AssertionError, match="no request"):              # allowed: it gets as far as the request
        try:
            known.identify(RA, DEC, 59000.3)
        except pytest.fail.Exception as e:
            raise AssertionError(str(e)) from None


def _strict_fake(monkeypatch, sent, **kw):
    inner = fake(sent, **kw)

    def fetch(url, data=None, *a, **k):
        net._check(url, data)
        return inner(url, data, *a, **k)
    return fetch


@pytest.mark.parametrize("call", [lambda: extend._gaia(RA, DEC, 0.08, 59000.0), lambda: extend._ls10(RA, DEC, 0.1),
                                  lambda: images.gaia_stars(RA, DEC), lambda: catalog.objects_near(RA, DEC, 1.0),
                                  lambda: images.archive_hdus(RA, DEC, 0.6),
                                  lambda: known.identify(RA, DEC, 59000.3, allow=True),
                                  lambda: known.identify(RA, DEC, 59000.3, backend="skybot", allow=True)])
def test_strict_mode_passes_field_requests_and_blocks_exact_ones(monkeypatch, tmp_path, call):
    monkeypatch.setitem(net.settings, "strict", True)
    monkeypatch.setitem(net.settings, "log", str(tmp_path / "requests.log"))
    for mode in ("field", "exact"):
        sent = []
        monkeypatch.setattr(net, "OUTBOUND", mode)
        monkeypatch.setattr(net, "fetch", _strict_fake(monkeypatch, sent, ccds=[], objs=OBJS))
        monkeypatch.setenv("ORBITSIFT_CACHE", tempfile.mkdtemp())
        catalog._tile_rows.cache_clear()
        if mode == "field":
            call()
            assert sent
        else:
            with pytest.raises(net.OutboundBlocked, match="strict"):
                call()
    log = (tmp_path / "requests.log").read_text().splitlines()
    assert log and log[-1].split()[1] == "BLOCKED" and all("BLOCKED" not in x for x in log[:-1])


def test_strict_allowlist_id_only_requests():
    ok = ["https://astroarchive.noirlab.edu/api/retrieve/" + "a" * 32 + "/?hdus=0,12",
          "https://astroarchive.noirlab.edu/api/header/" + "b" * 32 + "/?format=json",
          "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/1234567p.fits.fz?fhead=true",
          "https://minorplanetcenter.net/iau/MPCORB/Distant.txt", "https://minorplanetcenter.net/iau/lists/ObsCodes.html",
          "https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/745/4/frame-r-000745-4-0259.fits.bz2",
          "https://smoka.nao.ac.jp/info.jsp?frameid=HSCA11362435&date_obs=2017-04-28&i=0"]
    bad = ["https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/1234567p.fits.fz?cutout=%5B3%5D%5B1%3A200%2C1%3A200%5D",
           "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?red=x&ra=123.256700&dec=-12.765600&size=900&format=fits",
           "https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/cadcbin/ssos/ssosclf.pl?lang=en&search=orbel&epoch=2020-01-01&a=44.0",
           "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv?ra=123.25670&dec=-12.76560&radius=0.075"]
    import re as _re
    allowed = lambda u: any(_re.match(p, u) for p in net.STRICT_ALLOW)
    assert all(map(allowed, ok)) and not any(map(allowed, bad))


def test_request_log_and_contact_header(monkeypatch, tmp_path):
    """Every request carries a contact (config, else ORBITSIFT_CONTACT, else ~/.orbitsift_contact; one warning if none)
    and is appended to <cache>/requests.log."""
    import http.server
    import threading
    import warnings
    agents = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            agents.append(self.headers["User-Agent"])
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/x?id=1"
    monkeypatch.setitem(net.settings, "min_interval_s", 0.0)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ORBITSIFT_CONTACT", raising=False)
    monkeypatch.setattr(net, "_warned", False)
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            net.fetch(url)
            net.fetch(url)
        assert sum("no contact" in str(x.message) for x in w) == 1
        (tmp_path / ".orbitsift_contact").write_text("File Person; f@example.org\n")
        net.fetch(url)
        monkeypatch.setenv("ORBITSIFT_CONTACT", "Env Person; e@example.org")
        net.fetch(url)
        monkeypatch.setitem(net.settings, "contact", "Config Person; c@example.org")
        net.fetch(url)
    finally:
        srv.shutdown()
    v = f"orbitsift/{net.__version__}"
    assert agents == [v, v, f"{v} (File Person; f@example.org)", f"{v} (Env Person; e@example.org)", f"{v} (Config Person; c@example.org)"]
    from orbitsift import config
    log = (config.cache_dir() / "requests.log").read_text().splitlines()
    assert len(log) == 5 and all(x.endswith(" " + url) for x in log)


def test_multiyear_seeds_and_grow_send_nothing(monkeypatch, tmp_path):
    """seeds and grow read local files only (class D): no net.fetch, no socket, on a hand-made one-tile region."""
    import gzip
    import socket
    import urllib.request
    from orbitsift import cli, growth
    from orbitsift._native import lib
    if lib is None or not hasattr(lib, "grow"):
        pytest.skip("needs orbitsift-native with grow")
    no = lambda *a, **k: pytest.fail("network call: " + str(a[:2])[:200])
    monkeypatch.setattr(net, "fetch", no)
    monkeypatch.setattr(urllib.request, "urlopen", no)
    monkeypatch.setattr(socket.socket, "connect", no)
    monkeypatch.setattr(socket, "create_connection", no)
    r = np.random.default_rng(3)
    nights = 57000.1 + np.array([0, 1, 3, 10, 30, 365, 367])
    with gzip.open(tmp_path / "exp.csv.gz", "wt") as f:
        f.write("exposure,mjd,filter,exptime,ra,dec,depth95,nmeas\n")
        f.writelines(f"e{k},{t},r,90,26.5,0.5,23.5,100\n" for k, t in enumerate(nights))
    (tmp_path / "rows").mkdir()
    with gzip.open(tmp_path / "rows" / "026+00.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, ["id", "ra", "dec", "mjd", "deltamjd", "ndet", "gmag", "rmag", "imag", "zmag", "ymag", "vrmag",
                               "class_star", "fwhm", "flags", "gaia", "ls"])
        w.writeheader()
        for k, t in enumerate(nights):
            for i in range(200):
                w.writerow(dict(id=f"{k}_{i}", ra=r.uniform(26, 27), dec=r.uniform(0, 1), mjd=t + 1e-4, deltamjd=0, ndet=1, gmag="",
                                rmag=r.uniform(20, 23), imag="", zmag="", ymag="", vrmag="", class_star=0.9, fwhm=1.2, flags=0, gaia="", ls=""))
    out = tmp_path / "seeds"
    assert cli.main(["seeds", "--rows", str(tmp_path / "rows"), "--exposures", str(tmp_path / "exp.csv.gz"), "--region", "26", "27",
                     "0", "1", "--boxes", "0", "--catalogue", "-o", str(out), "--json"]) == 0
    t = np.arange(56500.0, 57800.0, 0.125)                 # a circular Earth stands in for the kernel (a local file anyway)
    w_ = 2 * np.pi / 365.25
    monkeypatch.setattr(growth, "earth_table", lambda k: dict(t=t, P=np.c_[np.cos(w_ * t), np.sin(w_ * t), 0 * t],
                                                               V=np.c_[-w_ * np.sin(w_ * t), w_ * np.cos(w_ * t), 0 * t], GM=growth.fsum(growth.GM)))
    (tmp_path / "k.bsp").write_bytes(b"")
    assert cli.main(["grow", "--seeds", str(out), "--catalogue", str(out / "catalogue.npz"), "--kernel", str(tmp_path / "k.bsp"),
                     "--preset", "a2", "-o", str(tmp_path / "c.json"), "--json"]) in (0, 1)      # 1: no candidates in random rows
    assert not (tmp_path / "requests.log").exists()


def test_precover_box_whole_degrees_and_export_ids_need_the_flag(monkeypatch, tmp_path):
    """precover asks for exposures in whole-degree cells; export-ades of links names NSC ids only with --allow-ids."""
    from orbitsift import cli, precovery
    monkeypatch.setattr(net, "OUTBOUND", "field")
    monkeypatch.setattr(net, "ALLOW", set())
    monkeypatch.setattr(net, "fetch", lambda *a, **k: pytest.fail("no request: " + str(a[0])[:200]))
    monkeypatch.setattr(precovery, "predict", lambda S, t0, mj, site: (np.full((2, len(mj)), RA) + np.linspace(0, 3, len(mj)),
                                                                       np.full((2, len(mj)), DEC)))
    box = precovery.track_box(np.zeros((2, 6)), 0.0)
    assert all(x == int(x) for x in box) and box[0] < RA - 2 and box[1] > RA + 5
    with pytest.raises(net.OutboundBlocked):
        catalog.measurements(["1_2"])
    (tmp_path / "v.json").write_text(json.dumps(dict(site="W84", links=[dict(ids=["1_2"], vet=dict(survives=True))])))
    assert cli.main(["export-ades", str(tmp_path / "v.json"), "-o", str(tmp_path / "v.psv")]) == 2      # bad input, nothing sent
    assert not (tmp_path / "v.psv").exists()


def test_recover_sends_nothing_with_local_astrometry(monkeypatch, tmp_path):
    """recover with --astrometry reads local files only (class D); with a designation it sends only that to MPC get-obs."""
    import shutil
    import socket
    import urllib.request
    from pathlib import Path

    from orbitsift import cli, growth
    from orbitsift._native import lib
    if lib is None or not hasattr(lib, "grow"):
        pytest.skip("needs orbitsift-native with grow")
    fx = Path(__file__).resolve().parent / "fixtures" / "recover"
    no = lambda *a, **k: pytest.fail("network call: " + str(a[:2])[:200])
    monkeypatch.setattr(net, "fetch", no)
    monkeypatch.setattr(urllib.request, "urlopen", no)
    monkeypatch.setattr(socket.socket, "connect", no)
    monkeypatch.setattr(socket, "create_connection", no)
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    shutil.copy(fx / "ObsCodes.html", tmp_path)
    t = np.arange(47800.0, 61600.0, 0.125)                 # a circular Earth stands in for the kernel (a local file anyway)
    w_ = 2 * np.pi / 365.25
    monkeypatch.setattr(growth, "earth_table", lambda k, *a: dict(t=t, P=np.c_[np.cos(w_ * t), np.sin(w_ * t), 0 * t],
                                                                   V=np.c_[-w_ * np.sin(w_ * t), w_ * np.cos(w_ * t), 0 * t], GM=growth.fsum(growth.GM)))
    (tmp_path / "k.bsp").write_bytes(b"")
    r = np.random.default_rng(1)
    n = 3000
    mjd = np.repeat(56600.1 + np.arange(30) * 37.0, n // 30)
    np.savez(tmp_path / "c.npz", key=np.arange(n, dtype=np.uint64), ra=r.uniform(26, 36, n), dec=r.uniform(-2.5, 1, n), mjd=mjd,
             V=np.full(n, 23.5, "f4"), sig=np.full(n, 0.1, "f4"), exp=np.arange(n, dtype=np.int32) // 100, lvl=np.zeros(n, np.int32),
             night=np.floor(mjd - 0.5).astype(np.int32), expname=np.array([f"e{k}" for k in range(n // 100)]))
    assert cli.main(["recover", "--astrometry", str(fx / "2016_SS57_getobs.json"), "--catalogue", str(tmp_path / "c.npz"),
                     "--kernel", str(tmp_path / "k.bsp"), "-o", str(tmp_path / "r.json"), "--json"]) in (0, 1)
    assert not (tmp_path / "requests.log").exists()


def _megacam(ra, dec):
    """A fake MegaCam file: its header text (?fhead=true) and one whole extension (?cutout=[1]) as FITS bytes."""
    from astropy.io import fits
    p = fits.Header({"MJD-OBS": 59231.6456598, "EXPTIME": 60.118, "SHUTOPEN": "2021-01-17T15:29:47.405",
                     "SHUTCLOS": "2021-01-17T15:30:47.497", "FILTER": "r.MP9602"})
    e = fits.Header({"XTENSION": "BINTABLE", "ZNAXIS1": 400, "ZNAXIS2": 400, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
                     "CRVAL1": ra, "CRVAL2": dec, "CRPIX1": 200.0, "CRPIX2": 200.0, "CD1_1": -0.187 / 3600, "CD1_2": 0.0,
                     "CD2_1": 0.0, "CD2_2": 0.187 / 3600, "SHUTOPEN": 0.0})
    hdr = (p.tostring(sep="\n") + "\n" + e.tostring(sep="\n") + "\n").encode()
    w = {k: e[k] for k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")}
    buf = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((400, 400), np.float32), header=fits.Header(w))]).writeto(buf)
    return hdr, buf.getvalue()


def test_cadc_by_id_sends_file_names_only_and_caches(monkeypatch, tmp_path):
    """confirm's MegaCam path: headers by file name, then the whole extension by number; the cut is made here. Every
    request is on the strict allowlist, none has a pixel range or a coordinate, and a second run sends nothing."""
    from orbitsift.archives import cadc
    hdr, ext = _megacam(RA + 0.01, DEC)
    sent = []

    def fetch(url, data=None, *a, **k):
        net._check(url, data)
        sent.append(url)
        return hdr if url.endswith("fhead=true") else ext
    monkeypatch.setattr(net, "fetch", fetch)
    monkeypatch.setitem(net.settings, "strict", True)
    monkeypatch.setattr(images, "CCD_CACHE", str(tmp_path / "ccd"))
    exp = dict(archive="cadc", id="2576158p", mjd=59231.6456598, exptime=60.118, filt="r", inst="MegaCam", site="568", by_id=True)
    pos = lambda mid, site: (np.array([RA]), np.array([DEC]))
    paths = cadc.fetch(exp, pos, tmp_path / "cut")
    assert len(paths) == 1 and sent == [cadc.BASE + "2576158p.fits.fz?fhead=true", cadc.BASE + "2576158p.fits.fz?cutout=%5B1%5D"]
    assert not leaks(sent) and (tmp_path / "ccd" / "cfht" / "2576158p_01.fits.fz").exists()
    from astropy.io import fits
    mid = fits.getheader(paths[0], 0)["MJD-MID"]
    assert 2.0 < (mid - (59231.6456598 + 60.118 / 172800)) * 86400 < 3.0            # the shutter mid-time
    sent.clear()
    paths[0].unlink()
    cadc.fetch(exp, pos, tmp_path / "cut")
    assert sent == []                         # headers and the extension come from the caches
    with pytest.raises(net.OutboundBlocked):                 # the server-side cut needs --allow-cutouts
        cadc.fetch(dict(exp, by_id=False), pos, tmp_path / "cut2")


def test_confirm_end_to_end_sends_ids_only(monkeypatch, tmp_path):
    """confirm.run on a synthetic object (rows on 3 nights over 30 d, 4 unused exposures on the 2 next nights) against fake NOIRLab
    and Data Lab services that draw the images: strict mode holds for every request, none carries a coordinate of the
    target, the stack finds the object, and a second run is served from the caches with no request at all."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from orbitsift import confirm as cf, expindex
    t_rows = np.array([57000.10, 57000.15, 57010.10, 57010.14, 57030.10, 57030.13])
    u = orbit.unit(RA + 0.05, DEC - 0.05)
    x0 = orbit.observer(np.array([57000.0]), "W84")[1][0] + 39.0 * np.ravel(u)       # 39 au away along the line of sight
    v0 = 0.0026 * np.cross(np.ravel(u), [0, 0, 1]) / np.linalg.norm(np.cross(np.ravel(u), [0, 0, 1]))
    truth = lambda m: [v[0] for v in orbit.radec(x0[None], v0[None], 2457000.5, *orbit.observer(np.atleast_1d(m), "W84"))]
    R, D = truth(t_rows)
    assert sep(R[0], D[0], RA, DEC) < 1.0                              # the synthetic object sits in the STARS field
    mids = np.r_[t_rows, 57031.10, 57031.12, 57032.10, 57032.12]
    names = [f"c4d_1501{k:02d}_0{k}0000" for k in range(len(mids))]
    cx, cy = expindex.GEOM[20]                                              # the target on CCD 20 of each pointing
    T = expindex._arrays([expindex._row(n + "_ooi_r", "DECam", m, 90.0, "r", r - cx / np.cos(np.radians(d)), d - cy, 24.5)
                          for n, m, r, d in zip(names, mids, *truth(mids))])
    n_px, ps = 900, 0.263

    def ccd(k):
        a, d = (float(v[0]) for v in truth(mids[k]))
        h = {"CRVAL1": a + 0.004, "CRVAL2": d - 0.003, "CRPIX1": n_px / 2 + 0.5, "CRPIX2": n_px / 2 + 0.5, "CTYPE1": "RA---TAN",
             "CTYPE2": "DEC--TAN", "CD1_1": -ps / 3600, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": ps / 3600, "NAXIS1": n_px, "NAXIS2": n_px}
        return h

    def image(k):
        h = ccd(k)
        w = WCS(fits.Header(h))
        rng = np.random.default_rng(k)
        yy, xx = np.mgrid[:n_px, :n_px]
        img = 200 + rng.normal(0, 8, (n_px, n_px))
        x, y = w.all_world2pix(STARS[:, 0], STARS[:, 1], 0)
        a, d = truth(mids[k])
        sx, sy = w.all_world2pix(a, d, 0)
        s = 1.7
        for px, py, g in list(zip(x, y, STARS[:, 2])) + [(sx[0], sy[0], 21.0)]:
            if -10 < px < n_px + 10 and -10 < py < n_px + 10 and g > 15.5:
                r = slice(max(0, int(py) - 10), int(py) + 11), slice(max(0, int(px) - 10), int(px) + 11)
                img[r] += 10 ** (-0.4 * (g - 30)) / (2 * np.pi * s * s) * np.exp(-((xx[r] - px) ** 2 + (yy[r] - py) ** 2) / (2 * s * s))
        p0 = fits.PrimaryHDU(header=fits.Header({"MJD-OBS": mids[k] - 45 / 86400, "EXPTIME": 90.0, "FILTER": "r DECam SDSS c0002"}))
        e = fits.ImageHDU(img.astype(np.float32), header=fits.Header({q: v for q, v in h.items() if not q.startswith("NAXIS")}))
        e.header["SATURATE"] = 60000.0
        b = io.BytesIO()
        fits.HDUList([p0, e]).writeto(b)
        return b.getvalue()
    inner = fake([])
    sent = []

    def fetch(url, data=None, *a, **k):
        net._check(url, data)
        sent.append(url + " " + (data.decode() if data else ""))
        if "/api/adv_search/find/" in url:
            q = json.loads(data)["search"][-1][1]
            k = next(i for i, n in enumerate(names) if q.startswith(n))
            return json.dumps([{}, {"md5sum": f"{k:032x}", "archive_filename": f"/a/{names[k]}_ooi_r_ls10.fits.fz",
                                    "release_date": "2016-01-01", "dateobs_min": ""}]).encode()
        if "/api/header/" in url:
            return json.dumps([{}, ccd(int(url.split("/api/header/")[1][:32], 16))]).encode()
        if "/api/retrieve/" in url:
            return image(int(url.split("/api/retrieve/")[1][:32], 16))
        return inner(url, data)
    monkeypatch.setattr(net, "fetch", fetch)
    monkeypatch.setattr(net, "settings", dict(net.settings, contact="Test; test@example.org", strict=False, log="off"))
    monkeypatch.setattr(images, "CCD_CACHE", str(tmp_path / "ccd"))
    monkeypatch.setattr(extend, "LS10", False)
    det = [[float(r), float(d), float(m), 22.0] for r, d, m in zip(R, D, t_rows)]
    rep = cf.run(det, T, "SYN1", twins=2)
    assert net.settings["strict"] and sent and not leaks(sent, tol=0.02)
    assert not any("cutout" in s or "sia" in s or "_center" in s for s in sent)
    assert rep["outbound"] == "ids_only" and rep["stack"]["rule"]["passed"], (rep["plan"], {k: v.get("status") for k, v in rep["measurements"].items()}, [r.get("status") for r in rep["rows_input"]])
    assert rep["verdict"] == "stack_confirmed" and "6_identity" in rep["failed"]       # no known-object check, no registry
    assert sum(r["ok"] for r in rep["rows_input"]) >= 5 and all(r["time_check_ms"] == 0 for r in rep["rows_input"] if r["ok"])
    n = len(sent)
    rep2 = cf.run(det, T, "SYN1", twins=2)
    assert len(sent) == n and rep2["verdict"] == rep["verdict"]                         # every answer from the caches
    monkeypatch.setitem(net.settings, "contact", "")
    monkeypatch.setattr(net, "contact", lambda: "")
    with pytest.raises(ValueError, match="contact"):
        cf.run(det, T, "SYN1")
