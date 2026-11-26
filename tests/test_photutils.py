import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf

from orbitsift import images

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    images._gaia_bulk.clear()


def gauss_pix(n, x, y, flux, s):
    """Pixel-integrated circular Gaussian on an n x n grid (0-based pixel centres)."""
    e = lambda c, k: (erf((np.arange(n) + 0.5 - c) / (s * np.sqrt(2))) - erf((np.arange(n) - 0.5 - c) / (s * np.sqrt(2)))) / 2
    return flux * np.outer(e(y, 0), e(x, 0))


def fake_ccd(path, seed=0, n=700, off=(0.15, -0.10)):
    """A DECam-like CCD with a TPV header: 40 field stars and one faint mover (S/N ~ 25); returns the Gaia
    catalogue (true positions, shifted by ``off`` ["] from what the header WCS gives) and the mover's true sky position."""
    from astropy.io import fits
    rng = np.random.default_rng(seed)
    h = fits.Header(dict(CTYPE1="RA---TPV", CTYPE2="DEC--TPV", CRVAL1=150.0, CRVAL2=10.0, CRPIX1=n / 2, CRPIX2=n / 2,
                         CD1_1=0.0, CD1_2=images.PIX / 3600, CD2_1=-images.PIX / 3600, CD2_2=0.0, PV1_1=1.0, PV2_1=1.0,
                         PV1_4=2e-4, PV2_6=-1.5e-4, SATURATE=40000.0))
    w = images.TPV(dict(h))
    s = 1.8
    img = np.full((n, n), 1000.0)
    tx, ty = n / 2 + 13.3, n / 2 - 7.6
    sx, sy = rng.uniform(30, n - 30, 400), rng.uniform(30, n - 30, 400)
    far = np.hypot(sx - tx, sy - ty) > 40                                # nothing on top of the mover
    sx, sy = sx[far][:40], sy[far][:40]
    g = rng.uniform(17.2, 20.0, 40)
    for x, y, m in zip(sx, sy, g):
        img += gauss_pix(n, x, y, 10 ** (-0.4 * (m - 28.0)), s)
    img += gauss_pix(n, tx, ty, 1500.0, s)
    img += rng.normal(0, 10.0, img.shape) + rng.poisson(np.clip(img - 1000, 0, None)) - np.clip(img - 1000, 0, None)
    ra, de = w.pix2world(sx, sy)
    gra, gde = ra - off[0] / 3600 / np.cos(np.radians(de)), de - off[1] / 3600      # header WCS - Gaia = off
    tra, tde = (float(v) for v in w.pix2world(tx, ty))
    tra, tde = tra - off[0] / 3600 / np.cos(np.radians(tde)), tde - off[1] / 3600
    h0 = fits.Header(dict(DATE_OBS="2017-01-15T03:00:00", EXPTIME=90.0, FILTER="r DECam SDSS c0002 6415.0 1480.0", MAGZERO=31.0))
    h0.rename_keyword("DATE_OBS", "DATE-OBS")
    fits.HDUList([fits.PrimaryHDU(header=h0), fits.ImageHDU(img.astype(np.float32), h)]).writeto(path)
    G = dict(ra=gra, dec=gde, pmra=np.zeros(40), pmdec=np.zeros(40), g=g)
    return G, (tra, tde)


def sep(a, d, a0, d0):
    return np.hypot(((a - a0 + 180) % 360 - 180) * np.cos(np.radians(d0)), d - d0) * 3600


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_photutils_agrees_with_internal(tmp_path, monkeypatch, seed):
    """Same CCD and prediction: both backends recover the injected WCS offset and the mover; positions agree to
    < 0.03" (S/N ~ 25 mover, 0.5" from the prediction; 0.03" rms noise each) and fluxes to < 4%."""
    pytest.importorskip("photutils")
    G, (ra, de) = fake_ccd(tmp_path / "c.fits", seed)
    monkeypatch.setattr(images, "gaia_stars", lambda *a, **k: G)
    monkeypatch.setattr(images, "ps1_offset", lambda *a, **k: None)     # the PS1 colour scale is a network query, not compared here
    pred = lambda mid: (ra + 0.4 / 3600, de - 0.3 / 3600, np.eye(2) * 0.5 ** 2)
    i, _ = images.measure(tmp_path / "c.fits", pred)
    p, st = images.measure_photutils(tmp_path / "c.fits", pred)
    assert p["backend"] == "photutils" and p["photutils"] and st is not None
    assert set(i) <= set(p)                                          # every internal field is there
    for m in (i, p):
        assert m["stars"]["n"] >= 30 and abs(m["stars"]["dra"] - 0.15) < 0.02 and abs(m["stars"]["ddec"] + 0.10) < 0.02
        assert sep(m["ra"], m["dec"], ra, de) < 0.12 and m["snr_fit"] > 15 and 0.8 < m["s_ratio"] < 1.25
    assert sep(p["ra"], p["dec"], i["ra"], i["dec"]) < 0.03
    assert abs(p["flux"] / i["flux"] - 1) < 0.04 and abs(p["mag"] - i["mag"]) < 0.04
    assert abs(p["fwhm"] - i["fwhm"]) < 0.05 and abs(p["snr_fit"] / i["snr_fit"] - 1) < 0.15


@pytest.mark.network
def test_photutils_on_archive_ccd(tmp_path, monkeypatch):
    """A public DECam CCD of 2014 QX441 (benchmark arc, NSC DR2 detection as the prediction): the two backends
    agree to < 0.05" and 5% in flux. Downloads ~30 MB and one Gaia query."""
    pytest.importorskip("photutils")
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    a = json.loads((BENCH / "qx441_arc.json").read_text())
    t, ra, de = a["mjd"][0], a["ra"][0], a["dec"][0]
    recs = [r for r in images.archive_hdus(ra, de, 0.001) if abs(images.mjd_of(r["file_dateobs"]) - t) < 0.01]
    assert recs
    path = images.retrieve(recs[0], tmp_path / "ccd")
    pred = lambda mid: (ra, de, np.eye(2) * 0.3 ** 2)
    i, _ = images.measure(path, pred)
    p, _ = images.measure_photutils(path, pred)
    assert i["stars"]["n"] >= 3 and p["stars"]["n"] >= 3
    assert sep(p["ra"], p["dec"], i["ra"], i["dec"]) < 0.05 and abs(p["flux"] / i["flux"] - 1) < 0.05
