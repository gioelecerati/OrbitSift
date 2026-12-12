"""extend: the stack along the clones, the per-cutout measurement on a synthetic image, the benchmark on its offline
fixtures (benchmarks/validate.py, the Centaur 2015 BH518 from a 27-day arc) and, with -m network, a real SSOIS search."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from orbitsift import archives, extend, images, net, orbit

FIX = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures" / "validation"


def test_stack_beats_controls_only_on_the_object():
    rng = np.random.default_rng(3)
    e, n, j = 6, 4000, 1234
    s = np.full(e, 0.2)
    F = rng.normal(0, 0.2, (e, n)).astype(np.float32)
    C = rng.normal(0, 0.2, (e, 32, n)).astype(np.float32)
    assert not extend.stack(F, C, s)["detected"]          # noise: the best clone does not beat the controls
    F[:, j] += 0.6                                         # S/N 3 per exposure, ~7 stacked
    r = extend.stack(F, C, s)
    assert r["detected"] and r["best"] == j and r["n"] == e


def test_a_control_above_the_object_vetoes_unless_it_fails_the_point_tests():
    """2015 BH518, 18 Nov 2026 bundle, iteration 2: one control reached S/N 16.6 (18 sigma on a single exposure, an
    extended non-catalogue source: width 2.7 x PSF) above the best clone's 15.6, and the percentile rule still said
    'detected'. A counted control above the object vetoes it; one that fails the point tests is dropped and named."""
    rng = np.random.default_rng(3)
    e, n, j = 6, 4000, 1234
    s = np.r_[0.05, np.full(e - 1, 0.4)]                    # one deep exposure: a spike on it sets the mean, no clip
    F = (rng.normal(0, 1, (e, n)) * s[:, None]).astype(np.float32)
    C = (rng.normal(0, 1, (e, 32, n)) * s[:, None, None]).astype(np.float32)
    F[:, j] += 0.4
    C[0, 7, 99] += 0.9                                      # 18 sigma on the deep exposure of control 7
    C[2:, 7, 99] = np.nan                                   # and seen on one other exposure only
    r = extend.stack(F, C, s)
    assert not r["detected"] and r["ctl_max"] > r["snr"] > r["threshold"]     # the old rule would have said detected
    seen = []
    r = extend.stack(F, C, s, check=lambda c, x, k: seen.append((c, x, k)) or "not point-like")
    assert seen == [(7, 0, 99)] and r["detected"] and r["excluded"][0]["control"] == 7 and r["ctl_max"] < r["snr"]
    r = extend.stack(F, C, s, check=lambda c, x, k: None)                    # passes the tests: still counted
    assert not r["detected"] and not r["excluded"]


def _synthetic(tmp_path, monkeypatch, g_obj=22.0):
    """600 x 600 px TAN image, 0.26"/px, Gaia-like stars and a source at (ra0, dec0) of G = g_obj (zp 30)."""
    from astropy.wcs import WCS
    rng = np.random.default_rng(5)
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [150.0, 10.0], [300.5, 300.5]
    w.wcs.cd = np.array([[-0.26, 0], [0, 0.26]]) / 3600
    yy, xx = np.mgrid[:600, :600]
    img = 100 + rng.normal(0, 10, (600, 600))
    s = 1.6

    def add(x, y, g):
        img[:] += 10 ** (-0.4 * (g - 30)) / (2 * np.pi * s * s) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    sx, sy, sg = rng.uniform(20, 580, 90), rng.uniform(20, 580, 90), rng.uniform(17.5, 19.5, 90)
    far = np.hypot(sx - 310, sy - 290) > 80                   # no star (or star mask) on the source
    sx, sy, sg = sx[far], sy[far], sg[far]
    for x, y, g in zip(sx, sy, sg):
        add(x, y, g)
    gra, gde = w.all_pix2world(sx + 0.3, sy - 0.2, 0)      # header WCS off by a fraction of a pixel: the Gaia tie fixes it
    add(310.0, 290.0, g_obj)
    ra0, dec0 = (float(v) for v in w.all_pix2world(310.3, 289.8, 0))   # its true (Gaia-frame) position
    # BP - RP = 1.0 for every star: the r-band zero point is zp + (r - G) of such a star
    monkeypatch.setattr(extend, "_gaia", lambda *a, colours=False: (gra, gde, sg) + ((sg + 0.6, sg - 0.4) if colours else ()))
    ls = [dict(ra=str(a), dec=str(d), mag_r=str(g), mag_g="") for a, d, g in zip(gra, gde, sg)]   # the static sky: the stars
    monkeypatch.setattr(extend, "_ls10", lambda *a: ls)
    p = archives.write_cut(tmp_path / "syn.fits.fz", img, w.to_header(), 57000.5, 60, "r", "W84", "test", "synthetic", saturate=60000)
    return p, ra0, dec0


def test_frame_measures_a_synthetic_source(tmp_path, monkeypatch):
    p, ra0, dec0 = _synthetic(tmp_path, monkeypatch)
    fr = extend.Frame(p, ra0, dec0)
    assert fr.nstar >= 30 and abs(fr.zp - 30) < 0.05 and fr.wcs_rms < 0.05
    r_G = float(images.gaia_band([18.0], [18.6], [17.6], "r", "DECam" in fr.inst)[0]) - 18.0       # band zero point on the same stars (12 Dec 2026)
    assert fr.band == "r" and fr.zp_G == fr.zp and abs(fr.zp_band - (fr.zp + r_G)) < 0.01 and fr.nstar_band >= 30
    ra = ra0 + np.r_[0, np.linspace(-5, 5, 99)] / 3600
    f, c, ferr = fr.stack_fluxes(ra, np.full(100, dec0))
    assert abs(f[0] / 10 ** (-0.4 * (22 - 23)) - 1) < 0.1   # G = 22 in units of G = 23
    assert np.nanmax(np.abs(c)) < 6 * ferr                  # nothing at the control tracks
    q = extend.point(fr, ra0 + 0.5 / 3600, dec0, 2.0)        # start 0.5" off: the fit finds the source
    assert q["snr"] > 20 and q["offset"] < 0.6 and 0.8 < q["shape"] < 1.2 and abs(q["mag"] - 22) < 0.1
    assert q["band"] == "r" and abs(q["mag_band"] - q["mag"] - (fr.zp_band - fr.zp)) < 1e-9
    assert abs((q["ra"] - ra0) * np.cos(np.radians(dec0)) * 3600) < 0.05 and abs((q["dec"] - dec0) * 3600) < 0.05


def test_point_masks_only_for_a_source_that_could_hold_its_flux(tmp_path, monkeypatch):
    """point() passes its magnitude to the LS DR10 mask: a source 3 mag fainter than the measured flux under the point
    does not mask it (before 18 Nov 2026 it did: every source counted); one as bright as the point does."""
    p, ra0, dec0 = _synthetic(tmp_path, monkeypatch)
    fr = extend.Frame(p, ra0, dec0)
    stars = extend._ls10()
    for g, masked in ((25.0, False), (22.0, True)):
        monkeypatch.setattr(extend, "_ls10", lambda *a, g=g: stars + [dict(ra=str(ra0), dec=str(dec0), mag_r=str(g), mag_g="")])
        q = extend.point(fr, ra0, dec0, 2.0)
        assert abs(q["mag"] - 22) < 0.1 and q["masked"] is masked, (g, q["masked"])


@pytest.mark.skipif(not (FIX / "extend").exists(), reason="extend cutouts not present (benchmarks/fixtures_bundle.py)")
def test_extend_benchmark_offline(monkeypatch, tmp_path):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    monkeypatch.setattr(net, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline test: no network")))
    spec = importlib.util.spec_from_file_location("validate", FIX.parents[1] / "validate.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    m = v.extend_metric(json.loads((FIX / "extend.json").read_text()))
    bad = v.extend_fails(m)
    assert not bad, bad


@pytest.mark.network
def test_ssois_orbel_lists_decam_exposures():
    from astropy.time import Time
    jd = 2461200.5                                             # 2014 FU71 (472231): JPL SBDB elements (rounded) at this epoch
    el = dict(a=43.5, e=0.0796, i=2.91, node=253.0, peri=330.0, M=4.14)
    S = orbit.state_from_elements(el["a"], el["e"], el["i"], el["node"], el["peri"], el["M"], jd)
    epoch, (e0,) = extend.clone_elements(np.array([S]), jd, 1)
    rows = archives.ssois(e0, epoch, "2014-01-01", "2014-12-31", allow=True)   # a designated object
    assert Time(epoch).jd == jd and rows and all(set(r) == set(archives.COLUMNS) for r in rows)


def test_cli_dry_run_lists_the_ssois_searches(tmp_path, monkeypatch, capsys):
    from orbitsift import ades, cli
    a = json.loads((FIX.parent / "qx441_arc.json").read_text())
    psv = tmp_path / "qx441.psv"
    psv.write_text("\n".join(["# version=2017", ades.column_line()] + [ades.row("OS0001", m, r, d, 0.1, 0.1, 21.3, 0.1, "r")
                                                                       for m, r, d in zip(a["mjd"], a["ra"], a["dec"])]) + "\n")
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(net, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline test: no network")))
    code = cli.main(["extend", str(psv), "--dry-run", "--samples", "300", "--ssois-clones", "5", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0 and doc["result"]["verdict"] == "dry_run"
    assert sum(i["service"] == "cadc_ssois" and not i["cached"] for i in doc["result"]["fetch"]) == 5


@pytest.mark.skipif(not (FIX / "extend.json").exists(), reason="extend benchmark fixtures not present")
def test_union_cloud_covers_what_ranging_misses():
    """From the 27-day arc of 2015 BH518 the ranging cloud alone misses its 2019 positions by ~13"; the union of the
    ranging and covariance clouds ("both") holds a clone within 2-3" (4000 clones; 2.0" with numpy 2.5 / scipy 1.18, 2.03"
    with the numpy 2.2 / scipy 1.15 that Python 3.10 gets) of every checked position of 2015-2019."""
    spec = importlib.util.spec_from_file_location("validate", FIX.parents[1] / "validate.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    arc, _ = v.extend_start(v.load("truth.json"))
    o = orbit.fit(arc)
    T = json.loads((FIX / "extend.json").read_text())["truth"]
    T.update({"c4d_190426_231300_ooi_r_ls9.fits.fz|58599.967544": [170.118771019, -7.852429102],     # JPL Horizons, 2019:
              "c4d_190426_234802_ooi_z_ls9.fits.fz|58599.991980": [170.118323646, -7.852101941]})    # not in every recording

    def worst(method):
        S = orbit.sample(arc, o, 4000, method)
        d = []
        for k, (ra, dec) in T.items():
            R, D = orbit.predict(S, o.t0, np.array([float(k.split("|")[1])]), "309" if k.startswith("OMEGA") else "W84")
            d.append(np.min(np.hypot((R[:, 0] - ra) * np.cos(np.radians(dec)), D[:, 0] - dec)) * 3600)
        return max(d)
    assert worst("auto") > 5 and worst("both") < 3


@pytest.mark.skipif(not (FIX / "extend").exists(), reason="extend cutouts not present (benchmarks/fixtures_bundle.py)")
def test_leave_one_night_out_offline(monkeypatch, tmp_path):
    """2015 BH518 from its 27-day arc: each of the 10 new nights (bundle of 18 Nov 2026, 04:06) re-measured at an orbit
    fitted without it. 7 pass the 96-control rule, 3 are on masked positions; every blind prediction is within 0.4" of the accepted point."""
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    monkeypatch.setattr(net, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline test: no network")))
    spec = importlib.util.spec_from_file_location("validate", FIX.parents[1] / "validate.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    v.fresh_cache(v.EXT_CACHE)
    monkeypatch.setitem(v.EXTEND["run"], "loo", True)
    L = v.extend_run(v.load("truth.json"))[1]["leave_one_out"]
    assert len(L) == 10 and sum(z["passed"] is True for z in L.values()) == 7 and sum(z["passed"] is None for z in L.values()) == 3
    assert max(z["miss"] for z in L.values()) < 0.4


def test_extend_verdict_counts_only_tested_nights(tmp_path, monkeypatch, capsys):
    """`consistent` needs >= 2 new nights whose static test ran, and leave-one-night-out run with no failed night."""
    from orbitsift import ades, cli
    a = json.loads((FIX.parent / "qx441_arc.json").read_text())
    psv = tmp_path / "qx441.psv"
    psv.write_text("\n".join(["# version=2017", ades.column_line()] + [ades.row("OS0001", m, r, d, 0.1, 0.1, 21.3, 0.1, "r")
                                                                       for m, r, d in zip(a["mjd"], a["ra"], a["dec"])]) + "\n")
    arc = orbit.Arc(a["mjd"], a["ra"], a["dec"])
    o = orbit.fit(arc)
    monkeypatch.chdir(tmp_path)

    def verdict(static, loo):
        pts = [dict(night=n, mid=n + 0.6, mag=21.3, inst="x", filt="r", snr=9.0, shape=1.0, sig=0.05, static=s)
               for n, s in zip((60000, 60001), static)]
        R = dict(points=pts, orbit=o, arc=arc, second_pass=[dict(ok=True)], listed=[], rejected=[], iterations=[], frames=2)
        if loo is not None:
            R["leave_one_out"] = {n: dict(passed=loo) for n in (60000, 60001)}
        monkeypatch.setattr(extend, "run", lambda *x, **k: R)
        cli.main(["extend", str(psv), "--json", "--force"])
        return json.loads(capsys.readouterr().out)["result"]["verdict"]

    assert verdict(("passed", "passed"), True) == "consistent"
    assert verdict(("passed", "untested"), True) == "not_consistent:nights"
    assert verdict(("passed", "passed"), None) == "not_consistent:loo"
    assert verdict(("passed", "passed"), False) == "not_consistent:loo"


def test_confirm_without_magnitudes_is_not_consistent():
    from orbitsift import cli
    arc = orbit.Arc([57000.1, 57000.2, 57001.1], [20.0, 20.0, 20.0], [-10.0, -10.0, -10.0])
    v, checks = cli._confirm(arc, [(57010.2, None, "r"), (57011.2, None, "r")], {}, 0.05)
    assert v == "not_consistent:mag" and checks["mag_ok"] is False
