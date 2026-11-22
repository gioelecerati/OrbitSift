"""Rubin input (orbitsift.rubin): broker alerts and Rubin Science Platform tables as the standard rows and exposure table.

Real data: Fink's recorded answers for tile 329-13 (public alerts, 25 Jun - 13 Jul 2026), where the Rubin discovery
2025 MQ350 was seen once a night on four nights and Rubin's alerts did not tie it to its orbit. Synthetic data: rows in
the DP2 column names (no real RSP data). Fixtures: tests/fixtures/rubin (build.py). No network."""
import csv
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from orbitsift import catalog, cli, config, dense, link, multiyear, net, rubin, tiles

FIX = Path(__file__).parent / "fixtures" / "rubin"
NAME = "fink_329-13_2026-06-20_2026-07-20"
DATES = ("2026-06-20", "2026-07-20")
MQ350 = ["170587115871535296", "170635528990359790", "170653060117299282", "170666286704492637"]      # its four diaSourceIds


@pytest.fixture
def cached(monkeypatch):
    """The recorded answers where the adapter caches them, and no way out."""
    d = config.cache_dir() / "rubin"
    d.mkdir(parents=True)
    for f in FIX.glob("fink_*.csv.gz"):
        shutil.copy(f, d)
    monkeypatch.setattr(net, "fetch", lambda *a, **k: pytest.fail("no request expected: " + str(a[0])))
    return tiles.tile(329.5, -12.5)


def test_selection_rules_on_recorded_alerts(cached):
    T = rubin.alerts(cached, *DATES)
    keep = rubin.select(T)
    assert len(T["ra"]) == 1245 and len(set(T["diaSourceId"])) == 1245 and keep.sum() == 778
    assert (T["psfFlux"][keep] > 0).all() and not T["bad"][keep].any() and set(T["band"][keep]) <= set(rubin.BANDS)
    nt = catalog.night(T["midpointMjdTai"] - rubin.TAI_UTC)
    for o in np.unique(T["diaObjectId"][keep]):                         # one night per object, every source of it present
        m = T["diaObjectId"] == o
        assert len(set(nt[m])) == 1 and m.sum() == T["nDiaSources"][m][0]
    multi = (T["nDiaSources"] > 1) & keep
    assert multi.sum() == 13 and np.isin(MQ350, T["diaSourceId"][keep]).all()
    assert rubin.select(T, min_reliability=0.9).sum() < keep.sum() and rubin.select(T, known=True).sum() == keep.sum()


def test_standard_rows_and_rebuilt_exposure_table(cached, tmp_path):
    T = rubin.alerts(cached, *DATES)
    rows, ex = rubin.orphans(T), rubin.exposures(T)
    assert list(rows[0]) == list(rubin.ROWCOLS) and rubin.ROWCOLS[:17] == ("id", "ra", "dec", "mjd", "deltamjd", "ndet", "gmag", "rmag",
                                                                           "imag", "zmag", "ymag", "vrmag", "class_star", "fwhm", "flags", "gaia", "ls")
    d = catalog.detections(rows, fwhm_range=(0.0, 99.0))
    assert len(d["ra"]) == 778 and len(np.unique(d["night"])) == 5 and (d["exp"] == [r["exposure"] for r in rows]).all()
    assert len(catalog.detections(rows)["ra"]) == 584                  # DECam's 0.7" floor would drop a quarter: seeing 0.6-0.7"
    r = next(r for r in rows if r["id"] == MQ350[0])
    assert r["band"] == "i" and abs(float(r["imag"]) - 22.872) < 1e-3 and abs(float(r["mid"]) - 61217.41162) < 1e-5
    assert abs(float(r["mid"]) - float(r["mjd"]) - 15 / 86400) < 1e-8 and 0.02 < float(r["raerr"]) < 0.2
    # the exposure table: one row per (visit, detector) of ANY row; start + exptime / 2 = the rows' mid-exposure time
    e = {n: k for k, n in enumerate(ex["name"])}
    assert len(e) == 227 == len({(v, c) for v, c in zip(T["visit"], T["detector"])})
    k = e[r["exposure"]]
    assert abs(ex["mjd"][k] + ex["exptime"][k] / 172800 - float(r["mid"])) < 1e-8 and ex["filt"][k] == "i" and ex["exptime"][k] == 30.0
    assert 22.5 < np.nanmin(ex["depth"]) and np.nanmax(ex["depth"]) < 24.5 and 0.5 < np.nanmedian(ex["fwhm"]) < 1.2
    sep = np.degrees(np.arccos(np.clip(np.sin(np.radians(ex["dec"][k])) * np.sin(np.radians(float(r["dec"]))) + np.cos(np.radians(
        ex["dec"][k])) * np.cos(np.radians(float(r["dec"]))) * np.cos(np.radians(ex["ra"][k] - float(r["ra"]))), -1, 1)))
    assert sep < 0.16                                                  # the detection lies on its detector
    # neighbouring detectors of a visit are one sensor pitch (14.1') apart
    from scipy.spatial import cKDTree
    from orbitsift.orbit import unit
    m = np.char.startswith(ex["name"], "2026062500636_")
    u = unit(ex["ra"][m], ex["dec"][m])
    assert m.sum() == 6 and abs(np.degrees(cKDTree(u).query(u, 2)[0][:, 1].min()) * 60 - 14.08) < 0.2
    # the files: what link --rows and seeds --rows read
    f_rows, f_ex = rubin.write(tmp_path, "329-13", rows, ex)
    assert multiyear.read_rows(f_rows) == rows
    back = multiyear.read_exposures(f_ex)
    assert list(back["name"]) == list(ex["name"]) and np.allclose(back["mjd"], ex["mjd"], atol=1e-8) and np.allclose(back["radius"], 0.111)
    rubin.write(tmp_path, "329-13", rows[:3], {k: v[:5] for k, v in ex.items()})          # a second tile's table merges by name
    assert len(multiyear.read_exposures(f_ex)["name"]) == 227 and len(multiyear.read_rows(f_rows)) == 3


def test_detector_centres_from_pixel_positions():
    """A made-up visit with a known camera rotation: every detector's centre comes back from the pixel positions of its
    sources, also for a detector with a single source; without usable pixels the sources' mean position is all there is."""
    rng = np.random.default_rng(3)
    a0, d0, phi = 150.0, 2.0, np.radians(37.0)
    A = rubin.PIX * np.array([[np.sin(phi), np.cos(phi)], [np.cos(phi), -np.sin(phi)]])      # pixel -> arcsec (east, north), mirrored
    rows, truth = [], {}
    for det, (cx, cy) in enumerate([(-845.0, 0.0), (0.0, 0.0), (845.0, 0.0), (0.0, 845.0)]):
        truth[str(det)] = link.from_plane(np.array([[cx, cy]]) * link.AS, a0, d0)
        for _ in range(1 if det == 3 else 6):
            px = rng.uniform([50, 50], [rubin.NX - 50, rubin.NY - 50])
            ra, dec = link.from_plane((np.array([[cx, cy]]) + (px - [rubin.NX / 2, rubin.NY / 2]) @ A) * link.AS, a0, d0)
            rows.append(dict(diaSourceId=str(len(rows)), diaObjectId=str(len(rows)), visit="7", detector=str(det), band="y",
                             midpointMjdTai="61000.2", ra=repr(float(ra[0])), dec=repr(float(dec[0])), x=repr(float(px[0])), y=repr(float(px[1])),
                             psfFlux="2000", psfFluxErr="200", ixxPSF="0.1", iyyPSF="0.1"))
    ex = rubin.exposures(rubin.table(rows))
    assert list(ex["name"]) == ["7_0", "7_1", "7_2", "7_3"] and (ex["filt"] == "Y").all() and ex["nmeas"].tolist() == [6, 6, 6, 1]
    for k, n in enumerate(ex["name"]):
        t = truth[n.split("_")[1]]
        assert np.hypot((ex["ra"][k] - t[0][0]) * np.cos(np.radians(d0)), ex["dec"][k] - t[1][0]) * 3600 < 0.05
    assert abs(ex["depth"][0] - (31.4 - 2.5 * np.log10(1000))) < 1e-9 and abs(ex["fwhm"][0] - 2.3548 * np.sqrt(0.1)) < 1e-9
    for r in rows:
        r["x"] = ""
    far = rubin.exposures(rubin.table(rows))
    assert 1 < np.hypot((far["ra"][3] - truth["3"][0][0]) * np.cos(np.radians(d0)), far["dec"][3] - truth["3"][1][0]) * 3600 < 600


def test_fink_requests_name_the_tile_cell_only(monkeypatch):
    """Two requests per tile, both on the strict-mode allowlist: a cone at the cell centre and the public ids of the
    cell's multi-detection objects. A needed column missing from the answer is an error, an empty answer is no rows."""
    sent = []
    cone, src = (gzip.decompress((FIX / f"{NAME}{s}.csv.gz").read_bytes()) for s in ("", "_sources0"))

    def fetch(url, data=None, headers=None, **kw):
        net._check(url, data)
        sent.append((url, json.loads(data)))
        return cone if url.endswith("conesearch") else src
    monkeypatch.setattr(net, "fetch", fetch)
    monkeypatch.setitem(net.settings, "strict", True)
    t = tiles.tile(329.74, -12.87)                                      # anywhere in the cell: the request is the same
    T = rubin.alerts(t, *DATES)
    assert len(T["ra"]) == 1245 and [u.rsplit("/", 1)[1] for u, _ in sent] == ["conesearch", "sources"]
    q = sent[0][1]
    assert (q["ra"], q["dec"], q["radius"], q["startdate"], q["stopdate"], q["output-format"]) == (329.5, -12.5, 3420, *DATES, "csv")
    assert set(q["columns"].split(",")) == {"r:" + c for c in rubin.COLUMNS} | {"f:firstDiaSourceMjdTaiFink"}
    ids = sent[1][1]["diaObjectId"].split(",")
    assert len(ids) == 7 and set(ids) <= set(T["diaObjectId"]) and not set(ids) & set(MQ350)
    rubin.alerts(t, *DATES)
    assert len(sent) == 2                                               # cached
    monkeypatch.setenv("ORBITSIFT_CACHE", str(config.cache_dir() / "other"))
    with pytest.raises(net.OutboundBlocked, match="strict"):            # a cone that is not a cell's is not on the allowlist
        net._check(rubin.FINK + "conesearch", json.dumps(dict(q, ra=329.74, dec=-12.87)).encode())
    cone = cone.replace(b"r:psfFlux,", b"r:psfFlu,")
    with pytest.raises(net.ServiceError, match="r:psfFlux"):
        rubin.alerts(t, *DATES)
    cone = b"\n"
    assert len(rubin.alerts(tiles.tile(100.5, 20.5), *DATES)["ra"]) == 0
    with pytest.raises(ValueError, match="unknown broker"):
        rubin.alerts(t, *DATES, broker="nobody")


def run(capsys, *argv):
    code = cli.main([*argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_end_to_end_link_and_known_check(cached, tmp_path, monkeypatch, capsys):
    """rubin -> link --rows -> export-ades -> known-check, offline: the tile's only link is the designated 2025 MQ350."""
    K = json.loads((FIX / "known.json").read_text())
    kn = config.cache_dir() / "known"
    (kn / "getobs").mkdir(parents=True)
    (kn / "Distant.txt").write_text("\n".join(K["distant"]) + "\n")
    (config.cache_dir() / "ObsCodes.html").write_text("Geocentric\n" + "\n".join(K["obscodes"]) + "\n")   # their stations
    for d, rows in K["getobs"].items():                                  # every screened pair gets the joint fit
        (kn / "getobs" / (d.replace(" ", "_") + ".json")).write_text(json.dumps(rows))
    monkeypatch.chdir(tmp_path)
    code, r = run(capsys, "rubin", "--tile", "329.5", "-12.5", "--start", DATES[0], "--end", DATES[1], "--dry-run")
    assert code == 0 and r["result"]["queries"] == 0 and all(i["cached"] for i in r["result"]["fetch"])
    code, r = run(capsys, "rubin", "--tile", "329.5", "-12.5", "--start", DATES[0], "--end", DATES[1], "-o", "rubin")
    assert code == 0 and r["result"] == dict(verdict="written", tile="329-13", source="fink", sources=1245, detections=778, nights=5,
                                             exposures=227, rows="rubin/329-13.csv.gz", exposure_table="rubin/exposures.csv", site="X05")
    code, r = run(capsys, "--site", "X05", "link", "--tile", "329.5", "-12.5", "--rows", "rubin", "-o", "links.json")
    (l,) = r["result"]["links"]
    assert code == 0 and r["result"]["source"] == "rows" and l["nights"] == 4 and l["rms_arcsec"] < 0.05
    doc = json.loads(Path("links.json").read_text())
    assert doc["links"][0]["ids"] == MQ350 and doc["site"] == "X05" and doc["tables"]["rows"] == "rubin/329-13.csv.gz"
    code, r = run(capsys, "vet", "links.json")
    assert code == 2 and "NSC DR2" in r["error"]["message"]             # the core vetoes are not for these rows
    code, r = run(capsys, "export-ades", "links.json", "-o", "l.psv", "--submitter", "J. Smith", "--observers", "Rubin Observatory")
    assert code == 1 and r["result"]["verdict"] == "no_links_to_export"    # not vetted: the user names the links
    code, r = run(capsys, "export-ades", "links.json", "--links", "0", "-o", "l.psv", "--submitter", "J. Smith", "--observers", "Rubin Observatory")
    assert code == 0 and r["result"]["observations"] == 4 and r["result"]["astcat"] == "Gaia3"
    psv = Path("l.psv").read_text()
    assert "! mpcCode X05" in psv and "2026-06-26T09:52:43.924Z|329.7387415|-12.8659297" in psv and psv.count("|X05 |") == 4
    code, r = run(capsys, "known-check", "l.psv")
    k = r["result"]
    assert code == 0 and k["verdict"] == "known:2025 MQ350" and k["matches"] == ["2025 MQ350"] and k["get_obs_sent"] == sorted(K["getobs"])
    j = k["pairs"][0]["joint"]
    assert j["used"] == j["count"] == 31 and j["rms"] < 0.3 and j["ours_max"] < 0.2 and j["stations"] == ["X05"]
    code, r = run(capsys, "--site", "X05", "link", "--tile", "329.5", "-12.5", "--rows", "rubin", "--mode", "dense")
    assert code == 2 and "--exposures" in r["error"]["message"]


def test_dense_linker_on_rows_that_name_their_detector(cached, tmp_path):
    """The dense linker takes each row's exposure from its name (several detectors share one exposure time) and the
    detector's footprint; a link of single detections needs nminu nights, so MQ350 comes with nminu = 4."""
    T = rubin.alerts(cached, *DATES)
    f_rows, f_ex = rubin.write(tmp_path, "329-13", rubin.orphans(T), rubin.exposures(T))
    d, ex = catalog.detections(multiyear.read_rows(f_rows), fwhm_range=(0.0, 99.0)), multiyear.read_exposures(f_ex)
    r = 3600 * float(np.median(ex["radius"]))
    L, info = dense.link_tile(d, ex, 329.5, -12.5, "X05", rmiss=r, rcov=r + 400.0, nminu=4)
    assert info["rows_with_exposure"] == 778 and info["exposures"] == 207
    assert [sorted(l["ids"]) for l in L] == [sorted(MQ350)] and L[0]["tn"] == 0 and L[0]["found"] == L[0]["expn"] == 4
    assert dense.link_tile(d, ex, 329.5, -12.5, "X05", rmiss=r, rcov=r + 400.0)[0] == []
    by_time = dict(d)
    del by_time["exp"]                                                  # matched by time alone, every row lands on one detector
    assert dense.link_tile(by_time, ex, 329.5, -12.5, "X05", rmiss=r, rcov=r + 400.0, nminu=4)[1]["exposures"] < 30


def test_rsp_queries_use_the_published_columns(capsys):
    """The ADQL of each release names only tables and columns of its published schema (tests/fixtures/rubin/schema.json,
    from github.com/lsst/sdm_schemas on 20 Nov 2026), and the box, never a target."""
    S = json.loads((FIX / "schema.json").read_text())
    for rel, det in (("dp1", "CcdVisit"), ("dp2", "VisitDetector")):
        q = rubin.adql([34.0, 35.0, 13.0, 14.0], 61240.0, 61261.0, rel)
        a, b = q["diasource"], q["detectors"]
        cols = a[len("SELECT "):a.index(" FROM")].split(", ")
        assert f"FROM {rel}.DiaSource AS s JOIN {rel}.DiaObject AS o ON s.diaObjectId = o.diaObjectId" in a and f"FROM {rel}.{det} " in b
        assert {c[2:] for c in cols if c.startswith("s.")} <= set(S[rel]["DiaSource"]) and cols[-1] == "o.nDiaSources"
        assert "nDiaSources" in S[rel]["DiaObject"] and set(rubin.CCDVISIT) <= set(S[rel][det])
        assert set(rubin.NEEDED) <= {c[2:] for c in cols} and "s.ra BETWEEN 34.0 AND 35.0 AND s.dec BETWEEN 13.0 AND 14.0" in a
    assert "s.isNegative" in rubin.adql([0, 1, 0, 1], 0, 1, "dp2")["diasource"] and "isNegative" not in rubin.adql([0, 1, 0, 1], 0, 1, "dp1")["diasource"]
    code, r = run(capsys, "rubin", "--tile", "34.6", "13.3", "--start", "2026-07-18", "--end", "2026-08-08", "--adql")
    assert code == 0 and r["result"]["verdict"] == "adql" and r["result"]["sent"] is False and r["output"] is None
    assert "s.midpointMjdTai BETWEEN 61239.0 AND 61260.0" in r["result"]["queries"]["diasource"]


def test_rsp_tables_synthetic(tmp_path, monkeypatch, capsys):
    """SYNTHETIC rows in the DP2 column names (not RSP data): every selection rule drops its row, the VisitDetector
    table becomes the exposure table as it is, and the mover is linked. Nothing is sent."""
    monkeypatch.setattr(net, "fetch", lambda *a, **k: pytest.fail("no request expected: " + str(a[0])))
    monkeypatch.chdir(tmp_path)
    src, det = FIX / "synthetic_dp2_DiaSource.csv", FIX / "synthetic_dp2_VisitDetector.csv"
    with open(src, newline="") as f:
        T = rubin.table(list(csv.DictReader(f)))
    keep = rubin.select(T)
    assert len(keep) == 53 and keep.sum() == 45 and keep[:5].all()        # the mover's five rows + 40 single-night junk rows
    why = dict(variable=T["diaObjectId"] == "777", negative=T["psfFlux"] < 0, known=T["ssObjectId"] != "0", flagged=T["bad"],
               hidden=(T["nDiaSources"] == 4), u=T["band"] == "u")
    assert all(m.any() and not keep[m].any() for m in why.values()) and rubin.select(T, known=True).sum() == 46
    code, r = run(capsys, "rubin", "--tile", "34.6", "13.3", "--diasource", str(src), "--detectors", str(det), "-o", "rsp")
    assert code == 0 and (r["result"]["source"], r["result"]["detections"], r["result"]["nights"], r["result"]["exposures"]) == ("rsp", 45, 5, 10)
    ex = multiyear.read_exposures("rsp/exposures.csv")
    assert list(ex["name"][:2]) == ["2026090100001_94", "2026090100001_95"] and np.allclose(ex["depth"], 24.1)
    assert np.allclose(ex["mid"], np.repeat(61240.2 + np.array([0.0, 3.0, 7.0, 12.0, 20.0]), 2) - rubin.TAI_UTC, atol=1e-7)
    code, r = run(capsys, "--site", "X05", "link", "--tile", "34.6", "13.3", "--rows", "rsp", "-o", "l.json")
    (l,) = r["result"]["links"]
    assert code == 0 and l["nights"] == 5 and 38 < l["dist_au"] < 50 and l["rms_arcsec"] < 0.1
    assert json.loads(Path("l.json").read_text())["links"][0]["ids"] == [str(9000001 + k) for k in range(5)]
    code, r = run(capsys, "rubin", "--tile", "34.6", "13.3", "--diasource", str(src), "-o", "rsp2")      # no detector table: rebuilt
    assert code == 0 and r["result"]["exposures"] == 10
