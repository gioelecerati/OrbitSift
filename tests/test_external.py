"""Optional external backends (Find_Orb, REBOUND) against the internal ones, on the public Neptune Trojan
2005 TN53. Skipped when the tool is not installed (ORBITSIFT_FINDORB or fo on PATH; pip install rebound)."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time
from astropy.utils.data import is_url_in_cache

from orbitsift import ades, cli, dynamics, external, orbit

# 2005 TN53: MPC observations 2005-10-07 .. 2007-09-18 (MPS 147646, 163855, 188726, 246769)
TN53_OBS = [
    ("2005-10-07T02:18:54.144", 7.38133, 2.49408, "304"), ("2005-10-07T03:12:10.944", 7.38025, 2.49372, "304"),
    ("2005-10-07T04:05:45.888", 7.37925, 2.49339, "304"), ("2005-10-08T06:31:18.336", 7.3495, 2.48403, "304"),
    ("2005-10-08T07:08:11.904", 7.34883, 2.48372, "304"), ("2005-10-25T02:48:52.128", 6.91479, 2.34733, "304"),
    ("2005-10-25T03:36:16.416", 6.91379, 2.34706, "304"), ("2005-11-03T01:19:06.816", 6.70787, 2.28558, "304"),
    ("2005-11-03T03:22:53.760", 6.706, 2.28514, "304"), ("2005-11-28T01:10:57.792", 6.27933, 2.17847, "304"),
    ("2005-11-28T02:28:58.944", 6.27875, 2.17842, "304"), ("2005-11-30T00:50:21.408", 6.25708, 2.17497, "304"),
    ("2005-11-30T02:16:34.176", 6.25629, 2.17486, "304"), ("2005-12-24T06:53:14.208", 6.14579, 2.20158, "568"),
    ("2005-12-25T07:38:24.576", 6.14792, 2.20561, "568"), ("2005-12-26T08:23:08.160", 6.15063, 2.20975, "568"),
    ("2006-07-28T08:34:05.664", 10.38383, 4.61528, "304"), ("2006-07-28T09:55:21.216", 10.38333, 4.61511, "304"),
    ("2006-11-12T02:51:38.016", 8.0295, 3.91892, "304"), ("2006-11-13T00:44:45.312", 8.01192, 3.91369, "304"),
    ("2006-11-13T01:04:27.264", 8.01162, 3.91364, "304"), ("2007-09-18T10:16:19.200", 10.95087, 6.05606, "675"),
    ("2007-09-18T10:57:30.240", 10.95004, 6.05586, "675")]
SITES = {"304": (289.30858, 0.875513, -0.482346), "568": (204.5278, 0.94171, 0.33725), "675": (243.13746, 0.836357, 0.546831)}
HAVE_FO = bool(os.environ.get("ORBITSIFT_FINDORB") or shutil.which("fo"))


@pytest.fixture
def tn53(tmp_path, monkeypatch):
    for k, v in SITES.items():
        monkeypatch.setitem(orbit.SITES, k, v)
    monkeypatch.chdir(tmp_path)
    rows = [ades.row("K05T53N", Time(t, scale="utc").mjd, r, d, None, None, None, None, None, stn=s, ast_cat="UNK")
            for t, r, d, s in TN53_OBS]
    ades.write("tn53.psv", [(["# version=2017"], rows)])
    return "tn53.psv"


def fit(capsys, psv, *extra):
    code = cli.main(["fit", psv, "--json", "--force", *extra])
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.skipif(not HAVE_FO, reason="Find_Orb (fo) not installed")
def test_findorb_agrees_with_internal_fit(tn53, capsys):
    _, ref = fit(capsys, tn53, "--backend", "internal")
    code, doc = fit(capsys, tn53, "-o", "fo.json")              # auto: a 2-year arc goes to Find_Orb when it is installed
    r = doc["result"]
    assert code == 0 and r["backend"] == "findorb" and r["findorb"]["ephemeris"].startswith("JPL DE")
    f = r["findorb"]
    assert f["n_used"] + f["n_rejected"] == r["n_obs"] == len(TN53_OBS) and f["n_rejected"] <= 3
    el, ours = f["elements_helio"], ref["result"]["elements_helio"]       # both at the internal epoch
    assert abs(el["epoch_jd_tt"] - ref["result"]["t0_jd_tdb"]) < 1e-5
    for k in ("a", "e", "i", "node", "peri", "M"):
        assert abs(ours[k] - el[k]) < 2 * el["sigma"][k], k
    assert abs(r["rms_arcsec"] - ref["result"]["rms_arcsec"]) < 0.02
    od = json.load(open("fo.json"))["orbit"]
    assert od["backend"] == "findorb" and len(od["cov"]) == 6 and od["bound"]


def test_auto_backend_long_arc_without_findorb_warns(tn53, capsys, monkeypatch):
    """No Find_Orb: a 3-season arc is fitted internally with an explicit warning; one season gets no warning."""
    monkeypatch.setenv("ORBITSIFT_FINDORB", "/nonexistent/fo")
    code, doc = fit(capsys, tn53)
    r = doc["result"]
    assert code == 0 and "backend" not in r and r["warnings"][0].startswith("long_arc_internal_fit")
    rows = [ades.row("K05T53N", Time(t, scale="utc").mjd, r_, d, None, None, None, None, None, stn=st, ast_cat="UNK")
            for t, r_, d, st in TN53_OBS[:13]]                   # the first season only
    ades.write("short.psv", [(["# version=2017"], rows)])
    code, doc = fit(capsys, "short.psv")
    assert code == 0 and "warnings" not in doc["result"]


def test_auto_backend_long_arc_uses_findorb(tn53, capsys, monkeypatch):
    """Find_Orb installed: auto sends a multi-season arc to it (its fit stubbed here); the threshold is a setting."""
    calls = []

    def fake(obs, sigma, site, epoch, **kw):
        calls.append(len(obs))
        o = orbit.fit(cli._arc(obs, cli.config.load()))
        return o, dict(backend="findorb", findorb=dict(version="stub", ephemeris="JPL DE440", n_rejected=0))
    fo = tn53 + ".fo"
    open(fo, "w").close()
    monkeypatch.setenv("ORBITSIFT_FINDORB", os.path.abspath(fo))
    monkeypatch.setattr(external, "findorb_fit", fake)
    code, doc = fit(capsys, tn53)
    assert code == 0 and doc["result"]["backend"] == "findorb" and calls == [len(TN53_OBS)] and "warnings" not in doc["result"]
    open("orbitsift.toml", "w").write("[orbit]\nfindorb_min_seasons = 4\n")   # 2005 TN53's arc has 3 seasons
    code, doc = fit(capsys, tn53)
    assert code == 0 and "backend" not in doc["result"] and calls == [len(TN53_OBS)] and "warnings" not in doc["result"]


def test_missing_findorb_is_bad_input(tn53, capsys, monkeypatch):
    monkeypatch.setenv("ORBITSIFT_FINDORB", "/nonexistent/fo")
    code, doc = fit(capsys, tn53, "--backend", "findorb")
    assert code == cli.EXIT["bad_input"] and "Find_Orb" in doc["error"]["message"]


@pytest.mark.skipif(not is_url_in_cache(external.DE440S), reason="DE440s kernel not in the astropy cache")
def test_rebound_libration_agrees_with_internal():
    pytest.importorskip("rebound")
    EPOCH = 2461200.5                       # 2005 TN53 elements of test_dynamics
    X = dynamics.clones(orbit.state_from_elements(30.27173372567155, 0.07037824859610423, 24.99960356378421,
                                                  9.304773057031948, 86.41521750627403, 324.8745321844738, EPOCH), 2)
    A = dynamics.libration(EPOCH, X, kyr=10)["clones"]
    B = dynamics.libration(EPOCH, X, kyr=10, backend="rebound")["clones"]
    for a, b in zip(A, B):
        assert a["cls"] == b["cls"] == "L4"
        assert abs(a["centre"] - b["centre"]) < 0.2 and abs(a["amp"] - b["amp"]) < 0.2


def test_findorb_ranging_without_covar(monkeypatch, tmp_path):
    """A short arc solved by statistical ranging (no covar.json) gives an orbit with the internal covariance; fo's
    placeholder for a failed fit, which uses no row, gives None. Recorded output, no fo needed."""
    d = json.loads((Path(__file__).parent / "fixtures" / "findorb_ranging.json").read_text())

    def fake(total):
        exe = tmp_path / "fo"
        exe.write_text(f"#!{sys.executable}\nimport sys, pathlib\nout = pathlib.Path(sys.argv[3])\n"
                       f"(out / 'total.json').write_text({json.dumps(total)!r})\n(out / 'elements.txt').write_text({d['elements']!r})\n")
        exe.chmod(0o755)
        monkeypatch.setenv("ORBITSIFT_FINDORB", str(exe))
        return external.findorb_fit(d["obs"])

    o, info = fake(d["total"])
    f = info["findorb"]
    assert f["covariance"] == "internal" and f["n_used"] == len(d["obs"]) and f["seed"][0] == o.t0
    assert abs(o.r - np.linalg.norm(d["true_state"][:3])) < 1 and np.abs(o.residuals).max() < 0.3
    mjd = [q["mjd"] for q in d["obs"]]
    ra, dec = (np.ravel(v) for v in orbit.predict(o.state[None], o.t0, mjd))       # the state is in the frame it claims
    assert np.abs(dec - [q["dec"] for q in d["obs"]]).max() * 3600 < 0.3
    assert np.abs(ra - [q["ra"] for q in d["obs"]]).max() * 3600 < 0.3
    lam = np.linalg.eigvalsh(o.cov)
    assert np.isfinite(o.cov).all() and lam.min() > -1e-9 * lam.max() and len(o.to_dict()["cov"]) == 6
    for r in d["total"]["objects"]["fit"]["observations"]["residuals"]:
        r["incl"] = 0
    assert fake(d["total"]) is None
