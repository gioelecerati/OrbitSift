"""Machine interface of the CLI: --json results, exit codes, up-to-date skipping, --dry-run, ADES warnings.
Offline: the cached NSC DR2 data of the benchmark (quickstart tile, 2014 QX441)."""
import json
import shutil
import urllib.error
from pathlib import Path

import pytest

from orbitsift import ades, cli, net

FIX = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures"
pytestmark = pytest.mark.skipif(not (FIX / "cache").exists(), reason="benchmark fixtures not present")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    d = tmp_path_factory.mktemp("cache")
    shutil.copytree(FIX / "cache", d, dirs_exist_ok=True)
    return d


@pytest.fixture
def env(cache, tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(cache))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(capsys, *argv):
    code = cli.main([*argv, "--json"])
    out = capsys.readouterr().out
    doc = json.loads(out)                       # stdout holds exactly one JSON document
    assert doc["schema"] == "orbitsift/1" and doc["exit_code"] == code and doc["ok"] == (code == 0)
    return code, doc


def qx441_psv(path):
    a = json.loads((FIX / "qx441_arc.json").read_text())
    rows = [ades.row("OS0001", m, r, d, 0.1, 0.1, 21.3, 0.1, "r") for m, r, d in zip(a["mjd"], a["ra"], a["dec"])]
    ades.write(path, [(ades.header("J. Smith", ["A. Observer"]), rows)])
    return path


def test_run_json_verdicts_and_skip(env, capsys):
    code, doc = run(capsys, "run", "--tile", "18.5", "-7.5", "--no-static", "--outdir", "q")
    r = doc["result"]
    assert code == 0 and not doc["skipped"] and r["verdict"] == "candidates" and r["survivors"] == 1
    assert [l["verdict"] for l in r["links"]] == ["survives", "vetoed:miss,crtrail"]
    assert r["links"][1]["vetoes"] == ["miss", "crtrail"] and r["links"][0]["kepler"]["passed"]
    assert json.loads((env / doc["output"]).read_text())["summary"] == r
    code, again = run(capsys, "run", "--tile", "18.5", "-7.5", "--no-static", "--outdir", "q")
    assert again["skipped"] and again["result"] == r
    _, forced = run(capsys, "run", "--tile", "18.5", "-7.5", "--no-static", "--outdir", "q", "--force")
    assert not forced["skipped"] and forced["result"] == r


def test_human_output_unchanged(env, capsys):
    assert cli.main(["run", "--tile", "18.5", "-7.5", "--no-static", "--outdir", "h"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("018-08: 7324 detections, 41 nights -> 2 links (>= 5 nights: 1) in ")
    assert out[2:] == [' #  nights  dist   rms"   V     RA        Dec      result',
                       " 0      5     37  0.015  21.2    18.5131  -7.5864  SURVIVES",
                       " 1      4     37  0.514  20.5    18.4982  -7.9930  veto miss,crtrail",
                       "1 of 2 links survive", "wrote h/018-08_vet.json"]


def test_dry_run_writes_nothing(env, capsys):
    code, doc = run(capsys, "run", "--tile", "18.5", "-7.5", "--dry-run", "--outdir", "d")
    assert code == 0 and doc["result"]["verdict"] == "dry_run" and doc["result"]["queries"] == 0
    assert all(i["cached"] for i in doc["result"]["fetch"][:2]) and not (env / "d").exists()
    code, doc = run(capsys, "fetch", "--tile", "100.5", "-7.5", "--dry-run")
    assert doc["result"]["queries"] == 2 and doc["result"]["download_mb"] > 0 and doc["result"]["est_seconds"][1] > 0


def offline(*a, **k):
    raise AssertionError("network used")


@pytest.mark.skipif(len(list((FIX / "cache" / "nsc").glob("orphans_*"))) < 2, reason="precovery tiles not present (benchmarks/fixtures_bundle.py)")
def test_fit_precover_json(env, capsys, monkeypatch):
    psv = qx441_psv(env / "qx.psv")
    monkeypatch.setattr(net, "fetch", offline)
    code, doc = run(capsys, "fit", str(psv))
    r = doc["result"]
    assert code == 0 and r["verdict"] == "fitted" and r["n_obs"] == 5 and r["rms_arcsec"] < 0.05 and r["short_arc"]
    code, doc = run(capsys, "precover", str(psv), "--max-tiles", "8", "--dry-run")
    assert doc["result"]["verdict"] == "dry_run" and doc["result"]["tiles_in_cloud"] > 0
    code, doc = run(capsys, "precover", str(psv), "--max-tiles", "8")
    r = doc["result"]
    assert r["n_candidates"] > 0 and r["verdict"] in ("consistent", "not_consistent")
    assert code == (0 if r["verdict"] == "consistent" else 1)
    best = r["candidates"][0]
    assert best["checks"]["known_checked"] is False and set(best["checks"]) >= {"new_nights", "rms_ok", "mag_ok"}


def test_exit_codes(env, capsys, monkeypatch):
    with pytest.raises(SystemExit) as e:
        cli.main(["fit", "--json", "--no-such-option"])
    assert e.value.code == 2 and json.loads(capsys.readouterr().out)["error"]["kind"] == "bad_input"
    code, doc = run(capsys, "fit", "missing.psv")
    assert code == 2 and doc["error"]["kind"] == "bad_input"
    fast = env / "fast.psv"                    # 1 deg/day for 3 days: no bound orbit beyond 15 AU
    ades.write(fast, [(ades.header("J. Smith", ["A. Observer"]),
                       [ades.row("OS0002", 58000 + k, 10 + k, 0.0, 0.1, 0.1, 21, 0.1, "r") for k in range(3)])])
    code, doc = run(capsys, "fit", str(fast))
    assert code == 1 and doc["result"]["verdict"] == "no_bound_orbit"
    code, doc = run(capsys, "fit", str(fast), "--unbound", "--r-min", "1")      # a comet's rows: an unbound orbit fits
    assert code == 0 and doc["result"]["verdict"] == "fitted" and doc["result"]["rms_arcsec"] < 0.1

    def down(*a, **k):
        raise urllib.error.URLError("service down")
    monkeypatch.setattr(net, "fetch", down)
    code, doc = run(capsys, "fetch", "--tile", "200.5", "10.5")
    assert code == 3 and doc["error"]["kind"] == "network"


def test_export_forced_warns(env, capsys):
    m = dict(accepted=True, mid=58363.39, ra=18.6, dec=-7.5, sx=0.05, sy=0.05, mag=21.3, magerr=0.1, filt="r",
             observer="Ann Observer", propid="2018B-0001")
    doc = dict(trk="OS0001", measurements=[m, dict(m, mid=58365.39), dict(m, mid=58365.40)])
    (env / "f.json").write_text(json.dumps(doc))
    code, doc = run(capsys, "export-ades", "f.json", "-o", "f.psv", "--submitter", "J. Smith")
    r = doc["result"]
    assert code == 0 and r["submitted"] is False and r["astcat"] == "Gaia3" and r["observations"] == 3
    assert [w["code"] for w in r["warnings"]] == ["singleton_night"] and r["warnings"][0]["night"] == "2018-09-01"
    assert ades.lint(env / "f.psv", "Gaia2")[-1]["code"] == "astcat_mismatch"


def test_export_extend_points(env, capsys):
    """extend points: one block per instrument with its MPC station, mid-exposure times, astCat Gaia3, band G; points
    whose second pass or leave-one-night-out failed, and instruments with no station, are skipped with a warning."""
    p = dict(origin="c4d_180902_000000_ooi_r_ls9.fits.fz[N4]", archive="noirlab", inst="DECam", site="W84", filt="r",
             mid=58363.39231, exptime=90.0, ra=18.6, dec=-7.5, sig=0.04, snr=10.0, mag=22.1, night=58362, static="passed")
    pts = [p, dict(p, origin="a", mid=58363.40), dict(p, origin="b", inst="MegaCam", site="568", archive="cadc", mid=59000.30, night=58999),
           dict(p, origin="c", inst="HSC", site="568", archive="smoka", mid=59001.35, night=59000, static="untested"),
           dict(p, origin="d", inst="Weird", mid=59100.3, night=59099), dict(p, origin="e", mid=59200.3, night=59199),
           dict(p, origin="f", mid=59300.3, night=59299)]
    sp = [dict(origin=q["origin"], mid=q["mid"], ok=q["origin"] != "e") for q in pts]
    doc = dict(trk="OS0001", points=pts, second_pass=sp, rejected=[], listed=[],
               summary=dict(verdict="consistent", leave_one_out={"59299": dict(passed=False)}))
    (env / "e.json").write_text(json.dumps(doc))
    code, out = run(capsys, "export-ades", "e.json", "-o", "e.psv", "--submitter", "J. Smith", "--observers", "A. Observer")
    r = out["result"]
    assert code == 0 and r["astcat"] == "Gaia3" and r["observations"] == 4 and r["blocks"] == 3
    assert sorted(s["origin"] for s in r["tracks"]["OS0001"]["skipped"]) == ["d", "e", "f"]
    codes = [w["code"] for w in r["warnings"]]
    assert codes.count("point_skipped") == 3 and "static_untested" in codes and "singleton_night" in codes
    obs = ades.read(env / "e.psv")["OS0001"]
    assert [o["stn"] for o in obs] == ["W84", "W84", "568", "T09"] and {o["astCat"] for o in obs} == {"Gaia3"}
    assert abs(obs[0]["mjd"] - 58363.39231) < 1e-7 and {o["band"] for o in obs} == {"G"}
    text = (env / "e.psv").read_text()
    assert "! mpcCode T09" in text and "! aperture 8.2" in text and "mid-exposure" in text
    doc["points"] = [pts[4]]
    (env / "e.json").write_text(json.dumps(doc))
    assert run(capsys, "export-ades", "e.json", "-o", "e2.psv", "--submitter", "J. Smith", "--observers", "A. Observer")[0] == 1


def test_far_and_near_vetoes_are_not_reported_as_query_failures():
    from orbitsift import cli
    for w in ("nights", "kep", "near"):
        assert cli._link_verdict({"survives": False, f"veto_{w}": True}) == (f"vetoed:{w}", [w])
    assert cli._link_verdict({"survives": False, "veto_static": None})[0] == "unchecked:static_query_failed"


def test_forced_reports_a_calibration_outage_as_failed(env, capsys, monkeypatch):
    """A CCD whose calibration query got no answer is 'failed' (network: re-run) and the result is not complete; it is
    not counted with the CCDs that could not be measured (edge, bad pixels)."""
    from orbitsift import images
    psv = qx441_psv(env / "c.psv")
    h = dict(archive_filename="/x/c4d_180901_000000_ooi_r_v1.fits.fz", hdu_idx=1, md5sum="m", file_dateobs="2018-09-01T09:00:00",
             mjd_arch=58362.375)
    monkeypatch.setattr(images, "ccd_targets", lambda *a, **k: [h, dict(h, hdu_idx=2)])
    monkeypatch.setattr(images, "gaia_prefetch", lambda c: None)
    monkeypatch.setattr(images, "retrieve", lambda rec, d: Path(d) / f"ccd{rec['hdu_idx']}.fits")

    def measure(path, pred):
        if path.name == "ccd1.fits":
            raise net.ServiceError("gea.esac.esa.int: no answer after 6 attempt(s)")
        raise ValueError("edge or bad pixels")
    monkeypatch.setattr(images, "measure", measure)
    code, doc = run(capsys, "forced", str(psv))
    r = doc["result"]
    assert r["ccds"] == 2 and r["measured"] == 0 and r["failed"] == 1 and r["complete"] is False


def test_export_cfht_station_by_date(env, capsys):
    """CFHT MegaCam rows: MPC station 568 before 2022-10-04 00:00 UTC, T14 from then (the MPC rejects 568 after it); one
    block per station."""
    from orbitsift import expindex
    p = dict(origin="x", archive="cadc", inst="MegaCam", site="568", filt="r", mid=59855.40, exptime=120.0, ra=18.6, dec=-7.5,
             sig=0.04, snr=10.0, mag=22.1, night=59854, static="passed")
    pts = [p, dict(p, origin="y", mid=59855.45), dict(p, origin="z", mid=59857.40, night=59856),
           dict(p, origin="w", mid=59857.45, night=59856)]
    doc = dict(trk="OS0002", points=pts, second_pass=[], rejected=[], listed=[], summary=dict(verdict="consistent"))
    (env / "c.json").write_text(json.dumps(doc))
    code, out = run(capsys, "export-ades", "c.json", "-o", "c.psv", "--submitter", "J. Smith", "--observers", "A. Observer")
    assert code == 0 and out["result"]["blocks"] == 2
    assert [o["stn"] for o in ades.read(env / "c.psv")["OS0002"]] == ["568", "568", "T14", "T14"]
    text = (env / "c.psv").read_text()
    assert "! mpcCode 568" in text and "! mpcCode T14" in text
    assert [expindex._row("e", "MegaCam", m, 120.0, "r", 1.0, 2.0)["site"] for m in (59855.99, 59856.0)] == ["568", "T14"]
