"""Archive connectors added in Nov 2026 (NOIRLab 90prime/Mosaic, ESO VIMOS/WFI/EMMI, SDSS, SMOKA, ING): offline tests on
recorded or synthetic inputs, and with -m network one known numbered object found on a real exposure of each archive,
within 1" of its JPL Horizons place after the Gaia tie (SMOKA and ING: no anonymous pixels, see their tests).
Network tests use $ORBITSIFT_ARCHIVE_TEST_CACHE when set (a dedicated cache kept between runs), else a temporary one."""
import bz2
import json
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from orbitsift import archives, extend, net
from orbitsift.archives import eso, ing, noirlab, sdss, smoka

FIX = Path(__file__).parent / "fixtures" / "archives"
COLS = ("Image", "Ext", "X", "Y", "MJD", "Filter", "Exptime", "Object_RA", "Object_Dec", "Image_target", "Telescope/Instrument")


def rows(text):
    return [dict(zip(COLS, line.split("\t"))) for line in text.strip().splitlines()]


def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(net, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline test: no network")))


def tan(nx, ny, ra=150.0, dec=10.0, pix=0.26, flip=False):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [ra, dec], [nx / 2 + 0.5, ny / 2 + 0.5]
    w.wcs.cd = np.array([[0, pix], [pix, 0]] if flip else [[-pix, 0], [0, pix]]) / 3600
    return w


# ---------------------------------------------------------------- NOIRLab DECam: CCD lists and cuts per position
EXP = dict(archive="noirlab", inst="DECam", id="c4d_210415_055838", mjd=59319.2, exptime=90.0)
A, B, GAP = (10.0, -5.0), (10.0, -4.84), (10.0, -4.92)          # centres of CCDs 21 and 22, and the gap between them


def two_ccds(monkeypatch, tmp_path):
    offline(monkeypatch, tmp_path)
    recs = [dict(archive_filename=f"/x/{EXP['id']}_ooi_r_v1.fits.fz", hdu_idx=k, md5sum=f"m{k}", file_dateobs="2021-04-15",
                 filter="r", exposure=90.0, proposal="p", ra_center=c[0], dec_center=c[1], file_release_date="2021-01-01")
            for k, c in ((21, A), (22, B))]
    monkeypatch.setattr(noirlab.images, "archive_hdus", lambda ra, dec, size: recs)
    monkeypatch.setattr(noirlab, "by_header", lambda exp, ra, dec: [])


def hdus(pos):
    return [x["hdu_idx"] for x in noirlab.ccds(EXP, np.array([p[0] for p in pos]), np.array([p[1] for p in pos]))]


def test_ccd_list_is_cached_per_position(monkeypatch, tmp_path):
    """Regression (15 Nov 2026): the list was cached per exposure, so the first object measured on an exposure fixed
    the CCDs of every later one. An empty answer (a chip gap) hid the CCD of the next object; a cloud reaching a second
    CCD got only the first object's one."""
    two_ccds(monkeypatch, tmp_path)
    assert hdus([GAP]) == []
    assert hdus([A]) == [21]                          # was [] (the gap's cached empty list)
    assert hdus([A, B]) == [21, 22]                   # was [21] (it held one position: no new search)
    assert hdus([B]) == [22] and hdus([A]) == [21]


def test_header_lists_are_not_reused_elsewhere(monkeypatch, tmp_path):
    """CCDs found from headers carry no centre: a list made for one object was returned for any other."""
    two_ccds(monkeypatch, tmp_path)
    monkeypatch.setattr(noirlab.images, "archive_hdus", lambda ra, dec, size: [])
    calls = []
    monkeypatch.setattr(noirlab, "by_header", lambda exp, ra, dec: calls.append(float(dec[0])) or [dict(
        archive_filename="/x/f.fits.fz", hdu_idx=21 if dec[0] < -4.92 else 22, md5sum="m")])
    assert hdus([A]) == [21] and hdus([B]) == [22] and hdus([A]) == [21]
    assert calls == [A[1], B[1]]                      # the second call for A is cached


def test_decam_cuts_are_kept_per_position(monkeypatch, tmp_path):
    """Two objects on one CCD get two cut files (one folder per position set), each holding its own object."""
    two_ccds(monkeypatch, tmp_path)
    w = tan(2046, 4094, *A)
    ccd = tmp_path / "ccd.fits"
    h0 = fits.Header({"MJD-OBS": EXP["mjd"], "EXPTIME": EXP["exptime"], "FILTER": "r DECam"})
    fits.HDUList([fits.PrimaryHDU(header=h0), fits.ImageHDU(np.ones((4094, 2046), np.float32), w.to_header())]).writeto(ccd)
    monkeypatch.setattr(noirlab.images, "retrieve", lambda rec, d: ccd)
    P, Q = (A[0], A[1] - 0.05), (A[0], A[1] + 0.05)          # both on CCD 21, 0.1 deg apart
    (p,) = noirlab.fetch(EXP, lambda m, s: (np.array([P[0]]), np.array([P[1]])), tmp_path / "cut")
    (q,) = noirlab.fetch(EXP, lambda m, s: (np.array([Q[0]]), np.array([Q[1]])), tmp_path / "cut")
    assert p != q and p.exists() and q.exists()
    for path, (ra, dec) in ((p, P), (q, Q)):
        h = fits.getheader(path, 1)
        assert archives.box(WCS(h), h["NAXIS1"], h["NAXIS2"], ra, dec, 30) is not None


# ---------------------------------------------------------------- registry
def test_new_connectors_are_registered():
    conns = archives.connectors(archives.NAMES)
    ins = {i: n for n, m in conns.items() for i in m.INSTRUMENTS}
    for i, n in {"KPNO-2.3m/90prime": "noirlab", "KPNO-4m/Mosaic1.1": "noirlab", "CTIO-4m/Mosaic2": "noirlab", "ESO-VLT/VIMOS": "eso",
                 "ESO-LaSilla_2.2m/WFI": "eso", "ESO-NTT/EMMI": "eso", "SDSS": "sdss", "Subaru/HSC": "smoka",
                 "Subaru/SuprimeCam": "smoka", "INT/WFC": "ing"}.items():
        assert ins[i] == n
    assert len(ins) == sum(len(m.INSTRUMENTS) for m in conns.values())       # no instrument claimed twice


# ---------------------------------------------------------------- NOIRLab (90prime, Mosaic)
MOSAIC2 = """cp510566.fits.fz 900957c335c4d6512c45a5de603aee29\t-9999\t-9999\t-9999\t55682.3635787037\tVR\t140\t256.55\t-25.03\tkep1518\tCTIO-4m/Mosaic2
tu698265.fits.fz 3954f9d15a4a936285bdc640d54de52f\t-9999\t-9999\t-9999\t55682.3635787037\tVR\t140\t256.55\t-25.03\tkep1518\tCTIO-4m/Mosaic2
tu698268.fits.fz 67f30a2b7c03caead91457e248883e82\t-9999\t-9999\t-9999\t55682.3635787037\tVR\t140\t256.55\t-25.03\tkep1518\tCTIO-4m/Mosaic2"""


def test_noirlab_groups_rows_and_prefers_instcal(monkeypatch, tmp_path):
    offline(monkeypatch, tmp_path)
    (x,) = noirlab.exposures(rows(MOSAIC2))
    assert x["inst"] == "Mosaic2" and x["site"] == "807" and len(x["md5"]) == 3
    rec = json.loads((FIX / "noirlab_find_mosaic2.json").read_text())
    monkeypatch.setattr(noirlab, "_find", lambda s: rec[json.dumps(s)])
    p = noirlab.product(x)
    assert p["archive_filename"].endswith("tu698265.fits.fz") and not p["raw"]


def test_tan_header_reads_zpx_and_swapped_axes():
    h = fits.Header(dict(CTYPE1="RA---ZPX", CTYPE2="DEC--ZPX", CRVAL1=256.9, CRVAL2=-24.9, CRPIX1=2053.0, CRPIX2=4182.9,
                         CD1_1=-1.9e-7, CD1_2=7.49e-5, CD2_1=7.49e-5, CD2_2=1.6e-7,
                         WAT2_001="wtype=zpx axtype=dec projp0=0. projp1=1. projp2=0. projp3=337.74 pro",
                         WAT2_002='jp4=0. projp5=632052. latcor = "3. 3. 3. 2. -0.31 "'))
    t = archives.tan_header(h)
    assert t["CTYPE1"] == "RA---ZPN" and t["PV2_1"] == 1.0 and t["PV2_3"] == 337.74 and t["PV2_5"] == 632052.0 and "WAT2_001" not in t
    w = WCS(t)
    assert np.isfinite(w.all_pix2world([[100.0, 100.0]], 0)).all()
    s = archives.tan_header(fits.Header(dict(CTYPE1="DEC--TAN", CTYPE2="RA---TAN", CRVAL1=34.0, CRVAL2=100.25, CRPIX1=-59.0, CRPIX2=1.0,
                                             CD1_1=1.2638e-4, CD1_2=0.0, CD2_1=0.0, CD2_2=1.2638e-4)))
    ra, dec = WCS(s).all_pix2world(-59.0 - 1, 0.0, 0)                  # CRPIX (1-based) -> CRVAL, RA first
    assert abs(ra - 100.25) < 1e-9 and abs(dec - 34.0) < 1e-9


def test_raw_amp_subtracts_overscan_and_shifts_wcs():
    a = np.full((50, 70), 1000.0)
    a[:, 60:] = 400.0                                                  # overscan
    h = fits.Header(dict(BIASSEC="[61:70,1:50]", DATASEC="[11:60,1:50]", CRPIX1=30.0, CRPIX2=25.0))
    img, h2, lev = archives.raw_amp(a, h)
    assert img.shape == (50, 50) and np.allclose(img, 600) and lev == 400 and h2["CRPIX1"] == 20.0


# ---------------------------------------------------------------- ESO (VIMOS, WFI, EMMI)
def test_eso_groups_vimos_quadrants():
    r = rows("\n".join(f"VIMOS.2004-10-22T06:19:10.{ms}\t-9999\t-9999\t-9999\t53300.26447{k}\tR\t200\t49.5\t5.8\tSEDNA\tESO-VLT/VIMOS"
                       for k, ms in enumerate(("356", "357", "359", "360"))))
    (x,) = eso.exposures(r)
    assert x["inst"] == "VIMOS" and len(x["files"]) == 4 and x["site"] == "309"


def test_eso_trimmed_one_and_two_amplifiers():
    h = fits.Header()
    for k, v in dict(PRSCX=10, OVSCX=10, NX=40, NY=30, PRSCY=0).items():
        h[f"HIERARCH ESO DET OUT1 {k}"] = v
    a = np.full((30, 60), 500.0)
    a[:, :10] = a[:, 50:] = 200.0
    img, x0, sat = eso.trimmed(fits.ImageHDU(a, h))
    assert img.shape == (30, 40) and np.allclose(img, 300) and x0 == 10 and sat == 65535 - 200
    h2 = h.copy()
    for k, v in dict(PRSCX=10, OVSCX=0, NX=20, NY=30, PRSCY=0).items():
        h2[f"HIERARCH ESO DET OUT1 {k}"] = h2[f"HIERARCH ESO DET OUT2 {k}"] = v
    b = np.full((30, 60), 500.0)
    b[:, :10], b[:, 50:], b[:, 30:50] = 100.0, 300.0, 900.0
    img, _, _ = eso.trimmed(fits.ImageHDU(b, h2))
    assert img.shape == (30, 40) and np.allclose(img[:, :20], 400) and np.allclose(img[:, 20:], 600)


def test_gaia_wcs_solves_a_flipped_rotated_frame(monkeypatch):
    rng = np.random.default_rng(1)
    w = tan(800, 800, flip=True)
    x, y, g = rng.uniform(10, 790, 120), rng.uniform(10, 790, 120), rng.uniform(15, 19, 120)
    img = rng.normal(0, 5, (800, 800))
    yy, xx = np.mgrid[:800, :800]
    for xi, yi, gi in zip(x, y, g):
        sl = (slice(max(0, int(yi) - 8), int(yi) + 9), slice(max(0, int(xi) - 8), int(xi) + 9))
        img[sl] += 10 ** (-0.4 * (gi - 26)) / (2 * np.pi * 2.0) * np.exp(-((xx[sl] - xi) ** 2 + (yy[sl] - yi) ** 2) / 4.0)
    ra, dec = w.all_pix2world(x, y, 0)
    monkeypatch.setattr(extend, "_gaia", lambda *a: (ra, dec, g))
    h = archives.gaia_wcs(img, 150.02, 10.01, 0.26, 57000.0, 0.1)        # pointing 1' off the frame centre
    px, py = WCS(h).all_world2pix(ra, dec, 0)
    assert h["WCSNMAT"] > 50 and np.median(np.hypot(px - x, py - y)) < 0.3


# ---------------------------------------------------------------- SDSS
def test_sdss_exposures_and_cut(monkeypatch, tmp_path):
    offline(monkeypatch, tmp_path)
    r = rows("frame-r-000745-4-0259\t-9999\t-9999\t-9999\t51257.3485265\tr\t54\t150.0\t10.0\tframe-r-000745-4-0259\tSDSS")
    assert sdss.exposures(r, V=24.0) == []                                 # too faint for SDSS
    (x,) = sdss.exposures(r, V=21.0)
    assert x["points"] and sdss.url(x["id"]).endswith("/745/4/frame-r-000745-4-0259.fits.bz2")
    h = tan(600, 400).to_header()
    h["TAI"], h["EXPTIME"] = 51257.3485265 * 86400, 53.907456
    fits.PrimaryHDU(np.ones((400, 600), np.float32), h).writeto(tmp_path / "f.fits")
    raw = bz2.compress((tmp_path / "f.fits").read_bytes())
    monkeypatch.setattr(net, "fetch", lambda *a, **k: raw)
    (p,) = sdss.fetch(x, lambda mjd, site: (np.array([150.0]), np.array([10.0])), tmp_path)
    mid = fits.getheader(p, 0)["MJD-MID"]
    assert abs((mid - 51257.3485265) * 86400 - (26.95 - 32)) < 0.01      # TAI -> UTC (32 s in 1999) + half the exposure


# ---------------------------------------------------------------- SMOKA
def test_smoka_request_selects_ccds_and_never_holds_a_password(monkeypatch, tmp_path):
    offline(monkeypatch, tmp_path)
    hdr = json.loads((FIX / "smoka_hdr_HSCA11362400.json").read_text())   # public header of CCD slot '000' of the shot
    monkeypatch.setattr(smoka, "header", lambda fid, date: hdr if fid == "HSCA11362400" else {})
    r = rows("HSCA11362400\t-9999\t-9999\t-9999\t57870.4811574074\tHSC-i2\t40\t265.1\t-28.2\tIXION\tSubaru/HSC")
    (x,) = smoka.exposures(r)
    assert x["listed"] and x["date"] == "2017-04-27"
    pos = lambda mjd, site: (np.array([265.093305]), np.array([-28.222089]))   # Ixion (JPL Horizons, 568) at the shot
    assert smoka.slots(x, pos) == ["035"]
    with pytest.raises(ValueError):
        smoka.request([x], pos, calib=False)                               # no SMOKA id given
    t = smoka.request([x], pos, smokaid="someid", calib=False)["science"]
    assert t.splitlines() == ["SMOKAID someid", "PURPOSE Research(solar system)", "COMPRESS GZIP", "# Science frames", "HSCA11362435 2017-04-27"]


def test_smoka_reduces_a_local_hsc_frame(monkeypatch, tmp_path):
    offline(monkeypatch, tmp_path)
    monkeypatch.setenv("ORBITSIFT_SMOKA_DIR", str(tmp_path / "smoka"))
    (tmp_path / "smoka").mkdir()
    h = tan(4 * 70, 300, pix=0.168).to_header()
    a = np.zeros((300, 280), np.float32)
    for k in range(4):                                                     # amp k: 60 data + 10 overscan columns
        x0 = 70 * k
        h[f"T_EFMN{k + 1}1"], h[f"T_EFMX{k + 1}1"], h[f"T_EFMN{k + 1}2"], h[f"T_EFMX{k + 1}2"] = x0 + 1, x0 + 60, 1, 300
        h[f"T_OSMN{k + 1}1"], h[f"T_OSMX{k + 1}1"], h[f"T_GAIN{k + 1}"] = x0 + 61, x0 + 70, 2.0
        a[:, x0:x0 + 60], a[:, x0 + 60:x0 + 70] = 1100 + k, 1000 + k
    h["MJD-STR"], h["MJD-END"], h["EXPTIME"], h["FILTER01"], h["DATA-TYP"], h["DET-ID"] = 57000.0, 57000.001, 86.4, "HSC-r2", "OBJECT", 5
    fits.PrimaryHDU(a, h).writeto(tmp_path / "smoka" / "HSCA00000012.fits")
    (x,) = smoka.exposures(rows("HSCA00000000\t-9999\t-9999\t-9999\t57000.0\tHSC-r2\t86\t150\t10\tT\tSubaru/HSC"))
    assert "listed" not in x
    (p,) = smoka.fetch(x, lambda mjd, site: (np.array([150.0]), np.array([10.0])), tmp_path / "cut")
    d = fits.getdata(p, 1)
    assert abs(fits.getheader(p, 0)["MJD-MID"] - 57000.0005) < 1e-9
    assert np.nanmedian(d) == pytest.approx(200, abs=1) and not np.isnan(d).any()  # (1100 - 1000) x gain 2; amps joined, no overscan


# ---------------------------------------------------------------- ING
def test_ing_search_parses_results_and_prepares_the_request(monkeypatch, tmp_path):
    offline(monkeypatch, tmp_path)
    page = (FIX / "ing_results.html").read_bytes()
    monkeypatch.setattr(net, "fetch", lambda url, data=None, **k: page)
    (r,) = ing.search("20050421", 446737)
    assert r["recno"] == "200504210044673701" and r["object"] == "Quaoar 180s I" and r["instrument"] == "INT/WFC"
    (x,) = ing.exposures(rows("200504210044673701\t-9999\t-9999\t-9999\t53482.1313368055\ti\t179\t254.3\t-15.2\tQuaoar\tINT/WFC"))
    assert x["run"] == 446737 and x["night"] == "20050421" and x["listed"] and ing.fetch(x, None, tmp_path) == []
    q = ing.request([x])
    assert q["data"] == "recno=200504210044673701" and q["url"].endswith("/ingarch/request")


# ---------------------------------------------------------------- network: a known object on a real exposure
@pytest.fixture
def netcache(tmp_path, monkeypatch):
    d = Path(os.environ.get("ORBITSIFT_ARCHIVE_TEST_CACHE") or tmp_path)
    monkeypatch.setenv("ORBITSIFT_CACHE", str(d))
    return d / "cuts"


NET = [  # (connector, SSOIS rows, Horizons target)
    (noirlab, MOSAIC2, "28978;"),                                                                   # Ixion, CTIO Mosaic2 instcal 2011
    (noirlab, "ksb_160210_060256_ooi_g_ls9.fits.fz cc444d3ea2e3b11240a7d10cce63be9f\t-9999\t-9999\t-9999\t57428.2531947685\tg\t199"
              "\t0\t0\tx\tKPNO-2.3m/90prime", "230965;"),                                            # 2004 XA192, 90prime 2016
    (noirlab, "k4m_151011_064711_ori.fits.fz 4179f1a5765d8903dc233c6c8205e56d\t-9999\t-9999\t-9999\t57306.2819328704\tVR\t50"
              "\t0\t0\tx\tKPNO-4m/Mosaic1.1", "47171;"),                                             # Lempo, Mosaic-1.1 2015
    (eso, "\n".join(f"VIMOS.2004-10-22T06:19:10.{ms}\t-9999\t-9999\t-9999\t53300.264471713\tR\t200\t0\t0\tx\tESO-VLT/VIMOS"
                    for ms in ("356", "357", "359", "360")), "90377;"),                              # Sedna, VIMOS 2004
    (eso, "WFI.2000-07-03T04:24:06.488\t-9999\t-9999\t-9999\t51728.1839287847\tI\t90\t0\t0\tx\tESO-LaSilla_2.2m/WFI", "28978;"),   # Ixion
    (eso, "EMMI.2005-05-29T23:55:39.669\t-9999\t-9999\t-9999\t53519.9973341377\tR\t60\t0\t0\tx\tESO-NTT/EMMI", "28978;"),        # Ixion
    (sdss, "frame-r-000745-4-0259\t-9999\t-9999\t-9999\t51257.3485265\tr\t54\t0\t0\tx\tSDSS", "38628;"),                        # Huya 1999
]


@pytest.mark.network
@pytest.mark.parametrize("mod,text,target", NET, ids=["mosaic2", "90prime", "mosaic1.1", "vimos", "wfi", "emmi", "sdss"])
def test_known_object_found_on_an_archive_exposure(mod, text, target, netcache):
    import archive_check
    (x,) = mod.exposures(rows(text), 21.0)
    got = archive_check.recovered(mod, x, target, netcache)
    assert got is not None and got[0] < 1.0, got


@pytest.mark.network
def test_smoka_picks_the_ccd_of_a_known_object(netcache):
    import archive_check
    (x,) = smoka.exposures(rows("HSCA11362400\t-9999\t-9999\t-9999\t57870.4811574074\tHSC-i2\t40\t0\t0\tx\tSubaru/HSC"))
    assert smoka.slots(x, archive_check.pos_of("28978;")) == ["035"]        # Ixion; pixels need the SMOKA request


@pytest.mark.network
def test_ing_record_points_at_a_known_object(netcache):
    from orbitsift import known
    (r,) = ing.search("20050421", 446737)
    h = ing.header(r["recno"])
    ra, dec = known.horizons("50000;", [float(h["MJD-OBS"])], ing.SITE)[0, :2]   # Quaoar, in the 0.56 deg WFC field
    from astropy.coordinates import SkyCoord
    sep = SkyCoord(h["RA"], h["DEC"], unit=("hourangle", "deg")).separation(SkyCoord(ra, dec, unit="deg")).deg
    assert sep < 0.3
