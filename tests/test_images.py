import json
import re
import urllib.parse

import numpy as np
import pytest

from orbitsift import images, net, orbit


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    images._gaia_bulk.clear()


def fake_sia(n_rows, calls):
    """SIA vohdu stand-in holding n_rows HDUs: honours ``limit`` and flags RESULTS.MORE like the archive."""
    def fetch(url, data=None, headers=None, timeout=None, retries=None):
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        lim = int(q["limit"][0])
        calls.append(lim)
        rows = [dict(archive_filename=f"/a/c4d_{k // 62:05d}.fits.fz", hdu_idx=k % 62, instrument="decam")
                for k in range(min(n_rows, lim))]
        return json.dumps([{"RESULTS": {"MORE": n_rows > lim}}] + rows).encode()
    return fetch


def test_archive_hdus_not_truncated(monkeypatch):
    """A field with more HDUs than the SIA limit: the query is repeated until RESULTS.MORE is gone."""
    calls = []
    monkeypatch.setattr(net, "fetch", fake_sia(8521, calls))
    rows = images.archive_hdus(18.5, -7.5, 0.6)
    assert len(rows) == 8521 and calls == [5000, 100000]
    assert images.archive_hdus(18.5, -7.5, 0.6) == rows and len(calls) == 2         # cached


def test_ccd_targets_parallel_same_as_serial(monkeypatch):
    t0 = 2458000.5
    s = orbit.state_from_elements(40.0, 0.1, 8.0, 10.0, 20.0, 30.0, t0)
    S = s + np.random.default_rng(0).normal(0, 1e-7, (50, 6)) * np.r_[np.ones(3), np.full(3, 1e-3)]

    def fetch(url, data=None, headers=None, timeout=None, retries=None):
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        ra, dec = (float(x) for x in q["POS"][0].split(","))
        rng = np.random.default_rng(int(abs(ra * 1e4 + dec)))
        rows = [dict(archive_filename=f"/a/c4d_{e:03d}_ooi_r_v1.fits.fz", hdu_idx=h, file_dateobs=f"2017-09-{1 + e % 28:02d}T05:00:00",
                     ra_center=ra + rng.uniform(-0.2, 0.2), dec_center=dec + rng.uniform(-0.2, 0.2), file_release_date="2018-01-01")
                for e in range(30) for h in range(10)]
        return json.dumps([{"RESULTS": {}}] + rows).encode()
    monkeypatch.setattr(net, "fetch", fetch)
    one = images.ccd_targets(S, t0, 57990.0, 58030.0, today="2020-01-01", workers=1)
    for p in (images.config.cache_dir() / "archive").glob("*.json"):
        p.unlink()
    four = images.ccd_targets(S, t0, 57990.0, 58030.0, today="2020-01-01", workers=4)
    assert one and one == four


def test_gaia_prefetch_cuts_the_same_rows(monkeypatch):
    monkeypatch.setattr(net, "OUTBOUND", "exact")          # the bulk prefetch exists only for exact-position queries
    rng = np.random.default_rng(2)
    stars = np.c_[30 + rng.uniform(-0.3, 0.3, 4000), -20 + rng.uniform(-0.3, 0.3, 4000), rng.uniform(15, 21, 4000)]
    head = images.GAIA_COLS.replace(" ", "")

    def fetch(url, data=None, headers=None, timeout=None, retries=None):
        q = urllib.parse.parse_qs(data.decode())["QUERY"][0]
        circles = [tuple(map(float, c)) for c in re.findall(r"CIRCLE\('ICRS', ([^,]+), ([^,]+), ([^)]+)\)", q)]
        keep = [s for s in stars if s[2] < 20.5 and any(images._sep(s[0], s[1], a, d) <= r for a, d, r in circles)]
        return ("\n".join([head] + [f"{a!r},{d!r},1.0,2.0,{g!r}" for a, d, g in np.array(keep).tolist()]) + "\n").encode()
    monkeypatch.setattr(net, "fetch", fetch)
    centres = [(30.0, -20.0), (30.1, -19.9)]
    direct = [images.gaia_stars(a + 0.004, d - 0.003) for a, d in centres]
    for p in (images.config.cache_dir() / "gaia").glob("*.csv"):
        p.unlink()
    calls = []
    monkeypatch.setattr(net, "fetch", lambda *a, **k: calls.append(1) or fetch(*a, **k))
    images.gaia_prefetch(centres)
    bulk = [images.gaia_stars(a + 0.004, d - 0.003) for a, d in centres]
    assert len(calls) == 1
    for x, y in zip(direct, bulk):
        assert len(x["ra"]) > 50
        o, p = np.lexsort((x["dec"], x["ra"])), np.lexsort((y["dec"], y["ra"]))
        assert all(np.array_equal(x[k][o], y[k][p]) for k in x)


def test_point_like_window_by_snr():
    assert images.point_like(5, 0.55) and not images.point_like(8, 0.55)        # widened at S/N 4-6 only
    assert images.point_like(5, 1.6) and not images.point_like(8, 1.55)
    assert images.point_like(30, 0.7) and images.point_like(30, 1.5) and not images.point_like(30, 0.25)   # cosmic-ray widths 0.20-0.26


def test_point_like_keeps_the_forced_benchmark():
    """The 14 forced measurements of known TNOs (benchmarks validate --forced): the S/N-dependent window accepts the same 12."""
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures" / "validation" / "forced.json"
    if not p.exists():
        pytest.skip("forced fixture not present")
    M = json.loads(p.read_text())["measurements"]
    acc = [m["snr"] >= 5 and m["dmah"] <= 3 and images.point_like(m["snr"], m["s_ratio"]) and m["stars"] >= 3 for m in M]
    assert acc == [m["accepted"] for m in M] and sum(acc) == 12


def test_link_point_sources_rejects_two_artefacts():
    from orbitsift.cli import link_point_sources
    good = dict(snr_fit=20, offset=[0.1, 0.0], s_ratio=1.0)
    cr = dict(snr_fit=20, offset=[0.1, 0.0], s_ratio=0.25)                       # a cosmic ray: much sharper than the PSF
    far = dict(snr_fit=20, offset=[2.0, 0.0], s_ratio=0.25)                      # not at the detection: not tested
    assert link_point_sources([good, good, cr]) == dict(tested=3, not_point=1, passed=True)
    assert link_point_sources([good, cr, cr, far]) == dict(tested=3, not_point=2, passed=False)


def test_ps1_offset_recovers_a_known_zero_point(tmp_path, monkeypatch):
    """Field stars whose CP magnitudes are 0.10 mag fainter than PS1 transformed to DECam give an offset of -0.10."""
    from orbitsift import config
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    rng = np.random.default_rng(3)
    ra, dec = 18.5 + rng.uniform(-0.05, 0.05, 12), -7.5 + rng.uniform(-0.05, 0.05, 12)
    g = rng.uniform(17.6, 20.0, 12)
    gi = rng.uniform(0.5, 2.0, 12)
    i = g - gi
    r_ps1 = g - 0.5 * gi
    r_dec = r_ps1 + sum(c * gi ** n for n, c in enumerate(images.PS1_TO_DECAM["r"]))
    path = config.cache_dir() / "ps1" / "ps1_18.500_-7.500_0.075.csv"
    path.parent.mkdir(parents=True)
    path.write_text("raMean,decMean,gMeanPSFMag,iMeanPSFMag,rMeanPSFMag\n" +
                    "".join(f"{a},{d},{x},{y},{z}\n" for a, d, x, y, z in zip(ra, dec, g, i, r_ps1)))
    zp, apc = 30.0, 1.0
    flux = 10 ** (-0.4 * (r_dec + 0.10 - zp))                          # CP scale 0.10 mag fainter
    o = images.ps1_offset([[a, d, f] for a, d, f in zip(ra, dec, flux)], "r", zp, apc, 18.5, -7.5)
    assert o["n"] == 12 and abs(o["offset"] + 0.10) < 1e-9
    assert images.ps1_offset([[a, d, f] for a, d, f in zip(ra, dec, flux)], "r", zp, apc, 18.5, -40.0) is None   # no PS1 there


def test_gaia_falls_back_to_data_lab_grid(monkeypatch):
    """Regression (15 Nov 2026): with the ESA archive unreachable, every frame's calibration query failed and real
    objects were recorded as unmeasurable. Now the same stars come from Data Lab boxes of a fixed 0.1-deg grid, which
    neighbouring CCDs share. (Exact mode only: in field mode gaia_stars reads per-tile Data Lab rows, never ESA.)"""
    monkeypatch.setattr(net, "OUTBOUND", "exact")
    rng = np.random.default_rng(3)
    stars = np.c_[30 + rng.uniform(-0.3, 0.3, 4000), -20 + rng.uniform(-0.3, 0.3, 4000), rng.uniform(15, 21, 4000)]
    head = images.GAIA_COLS.replace(" ", "")
    esa, lab = [], []

    def fetch(url, data=None, headers=None, timeout=None, retries=None):
        q = urllib.parse.parse_qs(data.decode())["QUERY"][0]
        if "esac" in url:
            esa.append(q)
            raise net.ServiceError("gea.esac.esa.int: no answer after 6 attempt(s)")
        lab.append(q)
        a0, a1, d0, d1 = (float(v) for v in re.findall(r"(?:ra|dec) [<>]=? (-?[\d.]+)", q))
        keep = [s.tolist() for s in stars if a0 <= s[0] < a1 and d0 <= s[1] < d1 and s[2] < 20.5]
        return ("\n".join([head] + [f"{a!r},{d!r},1.0,2.0,{g!r}" for a, d, g in keep]) + "\n").encode()
    monkeypatch.setattr(net, "fetch", fetch)
    S = images.gaia_stars(30.004, -19.997)
    ref = stars[(images._sep(stars[:, 0], stars[:, 1], 30.004, -19.997) <= 0.07) & (stars[:, 2] < 20.5)]
    assert len(esa) == 1 and len(lab) == 4 and sorted(S["ra"]) == sorted(ref[:, 0]) and len(ref) > 50
    images.gaia_stars(30.014, -19.99)                    # a neighbouring CCD: the same four boxes, from the cache
    assert len(esa) == 2 and len(lab) == 4


def test_retrieve_uses_the_persistent_ccd_cache(monkeypatch, tmp_path):
    """With CCD_CACHE set, a CCD is <cache>/<md5>_<hdu_idx + 1>.fits (the survey's format): a hit sends nothing."""
    sent = []
    fits_bytes = b"SIMPLE  =                    T" + b" " * (2880 - 30)
    monkeypatch.setattr(images.net, "fetch", lambda url, **k: sent.append(url) or fits_bytes)
    monkeypatch.setattr(images, "CCD_CACHE", str(tmp_path))
    rec = dict(md5sum="0" * 32, hdu_idx=27, archive_filename="x/c4d_140301_030651_ooi_r_v1.fits.fz")
    p = images.retrieve(rec, tmp_path / "tmp")
    assert p == tmp_path / ("0" * 32 + "_28.fits") and len(sent) == 1 and sent[0].endswith("?hdus=0,28")
    assert images.retrieve(rec, tmp_path / "other") == p and len(sent) == 1
