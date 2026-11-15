"""lov: an object injected into a synthetic catalogue is found along the line of variations, its rotated controls (pure
noise) give no strong hit, one catalogue's tiles are never served for another's, and seasons split at gaps."""
import numpy as np
import pytest

from orbitsift import lov, orbit

T0, OPP, H = 2457450.5, 57457.0, 7.0                   # the truth orbit's epoch, its 2016 opposition (UTC MJD), H (r)
X = orbit.state_from_elements(44.0, 0.08, 12.0, 110.0, 60.0, 0.0, T0)
INJECT = {1: (0, 2), 2: (1, 4), -1: (3,)}              # season -> indices of the nights where the object is in the catalogue


def _mag(mjd):
    jd, ob = orbit.observer(mjd, "W84")
    x = orbit.kepler(X[:3], X[3:], jd - T0)[0]
    return H + 5 * np.log10(np.linalg.norm(x, axis=1) * np.linalg.norm(x - ob, axis=1))


@pytest.fixture(scope="module")
def syn():
    """A 21-day arc (3 nights) and a catalogue of 240 exposures: seasons -2..+2, 6 nights each, 2 exposures a night, on the
    object's track and on the tracks of its +-3 and +-6 deg rotations (where the controls look); 300 random detections
    each (r 21.5-24.5), plus the object on 5 nights."""
    rng = np.random.default_rng(1)
    am = np.array([OPP - 10, OPP - 9.98, OPP, OPP + 0.02, OPP + 11, OPP + 11.02]) + 0.1
    ra, de = orbit.predict(X, T0, am, "W84")
    arc = orbit.Arc(am, ra[0] + rng.normal(0, 0.08, 6) / 3600 / np.cos(np.radians(de[0])), de[0] + rng.normal(0, 0.08, 6) / 3600, 0.1)
    D, n_exp = [], 0
    for y in (-2, -1, 1, 2):
        for k, dn in enumerate((-30, -18, -6, 6, 18, 30)):
            for h in (0.0, 0.03):
                t = OPP + 365.25 * y + dn + 0.1 + h
                for deg in (0.0, 3.0, -3.0, 6.0, -6.0):
                    R = lov._rotz(deg)
                    pr, pd = orbit.predict(np.r_[R @ X[:3], R @ X[3:]], T0, [t], "W84")
                    c = (pr[0, 0] + rng.uniform(-0.6, 0.6) / np.cos(np.radians(pd[0, 0])), pd[0, 0] + rng.uniform(-0.6, 0.6))
                    r, th = 1.1 * np.sqrt(rng.uniform(0, 1, 300)), rng.uniform(0, 2 * np.pi, 300)
                    ex = f"e{n_exp:05d}"
                    n_exp += 1
                    D.append(dict(mjd=np.full(300, t), ra=c[0] + r * np.cos(th) / np.cos(np.radians(c[1])), dec=c[1] + r * np.sin(th),
                                  sig=np.full(300, 0.15), mag=rng.uniform(21.5, 24.5, 300), band=np.full(300, "r"), exposure=np.full(300, ex)))
                    if deg == 0.0 and k in INJECT.get(y, ()):
                        D.append(dict(mjd=[t], ra=pr[0] + rng.normal(0, 0.1) / 3600, dec=pd[0] + rng.normal(0, 0.1) / 3600, sig=[0.15],
                                      mag=_mag([t]) + rng.normal(0, 0.1), band=["r"], exposure=[ex]))
    cat = {k: np.concatenate([np.asarray(d[k]) for d in D]) for k in lov.FIELDS}
    cat["ra"] %= 360

    def source(box, mjd0, mjd1):
        m = (cat["ra"] >= box[0]) & (cat["ra"] <= box[1]) & (cat["dec"] >= box[2]) & (cat["dec"] <= box[3])
        return {k: v[m & (cat["mjd"] >= mjd0) & (cat["mjd"] <= mjd1)] for k, v in cat.items()}
    return arc, [(m, "r") for m in _mag(am)], source


def test_recovers_the_injected_object_and_controls_stay_empty(syn):
    arc, mags, source = syn
    R = lov.run(arc, {"syn": source}, OPP - 800, OPP + 800, mags, log=lambda *a: None)
    best = R["real"]["results"][0]
    assert best["hit"] and best["strong"] and best["new_season_nights"] == {"-1": 1, "1": 2, "2": 2}
    assert best["rms"] < 0.15 and abs(best["elements"]["a"] - 44.0) < 1.0
    for k, c in R["controls"].items():                   # pure noise: candidates, but no strong hit
        assert c["stage_a"]["n_cands"] > 0 and c["n_strong"] == 0, k
    assert R["clean"] and all(s["passed"] for s in R["loso"].values())


def test_tile_cache_is_kept_per_catalogue(syn):
    """Regression: two catalogues on the same tile grid (the survey's d25 and NSC DR2 tiles have the same box names); a
    cache keyed on the box alone served the first catalogue's tile to the second."""
    arc, mags, source = syn
    o = orbit.fit(arc, 5.0, 200.0)
    L = lov.LOV(arc, o)

    def era(lo, hi):                                     # two catalogues of other years (as NSC DR2 < 2020, DECaLS-era later)
        def src(box, mjd0, mjd1):
            d = source(box, mjd0, mjd1)
            return {k: v[(d["mjd"] >= lo) & (d["mjd"] < hi)] for k, v in d.items()}
        return src
    cache, q = {}, lambda s: lov.detections(L, s, OPP - 800, OPP + 800, cache=cache, log=lambda *a: None)
    early = q({"early": era(0, OPP)})
    late = q({"late": era(OPP, 1e6)})                    # same tiles, same boxes: must not get the early rows
    assert len(early["mjd"]) and len(late["mjd"]) and early["mjd"].max() < OPP <= late["mjd"].min()
    assert set(late["source"]) == {"late"} and {k[0] for k in cache} == {"early", "late"}
    both = q({"early": era(0, OPP), "late": era(OPP, 1e6)})
    assert len(both["mjd"]) == len(early["mjd"]) + len(late["mjd"])


def test_seasons_split_at_gaps_across_new_year():
    """A November-January opposition stays one season (labelled by its first row's year); a half-year boundary from
    the arc's mid-time would also keep it, but a calendar-year split would cut it in two."""
    mjd = np.array([59538.0, 59563.0, 59589.0, 59612.0,          # 2021-11-20, 12-15, 2022-01-10, 02-02
                    59905.0, 59940.0, 59960.0,                    # 2022-11-22 .. 2023-01-11
                    60500.0])                                     # 2024-07-14
    assert lov.seasons(mjd).tolist() == [2021] * 4 + [2022] * 3 + [2024]
    assert lov.seasons(mjd[::-1]).tolist() == ([2021] * 4 + [2022] * 3 + [2024])[::-1]
    assert lov.seasons(mjd, gap=20.0).tolist()[:4] == [2021, 2021, 2022, 2022]


def test_verify_measures_a_point_on_its_image(tmp_path, monkeypatch):
    """verify: the hit point on the synthetic image passes (prediction from the arc and the other point), the point
    without an image does not count; one verified night is not a confirmation."""
    from test_extend import _synthetic
    p, ra0, dec0 = _synthetic(tmp_path, monkeypatch)
    t_img = 57000.5
    a1 = orbit.Arc([t_img], [ra0], [dec0])                         # an orbit through the source at the image's time
    tgt = np.array([ra0, dec0])
    for _ in range(3):
        a1 = orbit.Arc([t_img], [tgt[0]], [tgt[1]])
        x0, v0 = a1.state([0, 0, 1.5, 0.5], 40.0, 0.0)
        ra, de = orbit.radec(x0, v0, a1.t0, a1.jd, a1.obs)
        tgt = tgt + [ra0 - ra[0, 0], dec0 - de[0, 0]]
    am = np.array([57360.1, 57360.12, 57370.1, 57370.12, 57381.1, 57381.12])
    ra, de = orbit.radec(x0, v0, a1.t0, *orbit.observer(am))
    arc = orbit.Arc(am, ra[0], de[0], 0.1)
    rb, db = orbit.radec(x0, v0, a1.t0, *orbit.observer([57010.1]))
    pts = [dict(mid=t_img, ra=ra0, dec=dec0, site="W84", night=56999), dict(mid=57010.1, ra=rb[0, 0], dec=db[0, 0], site="W84", night=57009)]
    o = orbit.fit(arc.extend([q["mid"] for q in pts], [q["ra"] for q in pts], [q["dec"] for q in pts], 0.15), 5.0, 200.0)
    V = lov.verify(arc, pts, lambda q: [p] if q["mid"] == t_img else [], state=(o.x0, o.v0))
    img, other = V["points"]
    assert img["loo_ok"] and img["img_ok"] and img["ctl_pass"] <= 2 and img["meas"]["snr"] > 10
    assert other["status"] == "off_image" and not other["img_ok"]
    assert V["verified"] == 1 and V["new_season_nights"] == {"-1": 1} and not V["confirmed"]


def test_cli_json(syn, tmp_path, monkeypatch, capsys):
    import json

    from orbitsift import ades, cli
    arc, mags, source = syn
    psv = tmp_path / "syn.psv"
    ades.write(psv, [(ades.header("J. Smith", ["A. Observer"]), [ades.row("OS0001", m, r, d, 0.1, 0.1, g, 0.1, "r")
                                                                 for m, r, d, (g, _) in zip(arc.mjd, arc.ra, arc.dec, mags)])])
    monkeypatch.setattr(lov, "nsc", lambda box, m0, m1, sigma: source(box, m0, m1))
    monkeypatch.chdir(tmp_path)
    code = cli.main(["lov", str(psv), "--start", "2013-11-01", "--end", "2018-05-15", "--controls", "1", "--json"])
    r = json.loads(capsys.readouterr().out)["result"]
    assert code == 0 and r["verdict"] == "strong" and r["controls"] == {"1": {"n_hits": 0, "n_strong": 0}}
    assert r["best"]["new_nights"] == 5 and json.loads((tmp_path / "OS0001_lov.json").read_text())["summary"]["clean"]


def test_verify_reports_a_failed_frame_as_failed(tmp_path, monkeypatch):
    """A download or a calibration query that fails is a failure of that point, never "off_image"."""
    from orbitsift import extend, net
    from test_extend import _synthetic
    p, ra0, dec0 = _synthetic(tmp_path, monkeypatch)
    am = np.array([57360.1, 57370.1, 57381.1])
    X = orbit.state_from_elements(44.0, 0.05, 10.0, 100.0, 50.0, 0.0, 2457370.5)
    ra, de = orbit.predict(X, 2457370.5, am, "W84")
    arc = orbit.Arc(am, ra[0], de[0], 0.1)
    rb, db = orbit.predict(X, 2457370.5, [57010.1, 57020.1], "W84")
    pts = [dict(mid=m, ra=r, dec=d, site="W84", night=int(m - 0.5)) for m, r, d in zip((57010.1, 57020.1), rb[0], db[0])]
    o = orbit.fit(arc.extend([q["mid"] for q in pts], [q["ra"] for q in pts], [q["dec"] for q in pts], 0.15), 5.0, 200.0)

    def down(q):
        raise net.ServiceError("astroarchive.noirlab.edu: no answer")
    V = lov.verify(arc, pts, down, state=(o.x0, o.v0))
    assert [q["status"] for q in V["points"]] == ["failed", "failed"] and V["failed"] == 2 and V["verified"] == 0
    assert "ServiceError" in V["points"][0]["error"]

    def no_gaia(*a, **k):
        raise net.ServiceError("datalab.noirlab.edu: no answer")
    monkeypatch.setattr(extend, "Frame", no_gaia)
    V = lov.verify(arc, pts, lambda q: [p], state=(o.x0, o.v0))
    assert V["failed"] == 2 and all(not q["img_ok"] for q in V["points"])


def test_cli_verify_fetches_each_point_and_keeps_failures(syn, tmp_path, monkeypatch, capsys):
    """lov --verify: one NOIRLab fetch per point of the best hit (by its DECam exposure id); a fetch that fails marks that
    point failed and the output incomplete (a re-run measures it again), the others with no CCD are off_image."""
    import json

    from orbitsift import ades, cli, net
    from orbitsift.archives import noirlab
    arc, mags, source = syn
    psv = tmp_path / "syn.psv"
    ades.write(psv, [(ades.header("J. Smith", ["A. Observer"]), [ades.row("OS0001", m, r, d, 0.1, 0.1, g, 0.1, "r")
                                                                 for m, r, d, (g, _) in zip(arc.mjd, arc.ra, arc.dec, mags)])])
    c4d = lambda box, m0, m1, sigma: (lambda d: dict(d, exposure=np.char.add("c4d_150101_000000_", d["exposure"])))(source(box, m0, m1))
    monkeypatch.setattr(lov, "nsc", c4d)
    calls = []

    def fetch(exp, pos, outdir):
        calls.append(exp["id"])
        if len(calls) == 1:
            raise net.ServiceError("astroarchive.noirlab.edu: no answer after 6 attempt(s)")
        ra, dec = pos(exp["mjd"], "W84")
        assert len(ra) == 2 and np.all(np.isfinite(ra))                 # the catalogue row and the prediction
        return []
    monkeypatch.setattr(noirlab, "fetch", fetch)
    monkeypatch.chdir(tmp_path)
    code = cli.main(["lov", str(psv), "--start", "2013-11-01", "--end", "2018-05-15", "--controls", "", "--verify", "--json"])
    r = json.loads(capsys.readouterr().out)["result"]
    v = r["verify"]
    assert code == 0 and r["verdict"] == "strong" and len(calls) == len(v["points"]) >= 5
    assert calls[0] == "c4d_150101_000000" and v["failed"] == 1 and not v["confirmed"] and r["complete"] is False
    assert [q["status"] for q in v["points"]].count("off_image") == len(calls) - 1
