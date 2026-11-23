"""known.check: a designated object with a 32-day arc (2018 GT15, real MPC orbit line and published rows) that a cone at
our epochs misses by 16-34', found by comparing our orbit with its MPC orbit at its own dates and decided with its own
rows. 'Our' arc is synthetic (tests/fixtures/known/build.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

from orbitsift import known, net, orbit

FIX = json.loads((Path(__file__).parent / "fixtures" / "known" / "known_check.json").read_text())


@pytest.fixture
def setup(tmp_path, monkeypatch):
    for s, v in FIX["sites"].items():                      # the MPC site list, offline
        monkeypatch.setitem(orbit.SITES, s, tuple(v))
    p = tmp_path / "Distant.txt"
    p.write_text("\n".join(FIX["distant"]) + "\n")
    C = known.mpc_orbits([p])
    o = FIX["ours"]
    return orbit.Arc(o["mjd"], o["ra"], o["dec"], o["sigma"], o["site"]), C


def test_cone_at_our_epochs_misses_it(setup):
    arc, C = setup
    k = list(C["desig"]).index("2018 GT15")
    ra, de = known._radec_own(C["X"][k:k + 1], C["epoch"][k:k + 1], arc.jd[None], arc.obs[None])
    off = np.hypot(((ra[0] - arc.ra + 180) % 360 - 180) * np.cos(np.radians(arc.dec)), de[0] - arc.dec) * 3600
    assert off.min() > 180                                 # the 180" acceptance of a cone search (and vet's 120")


def test_check_at_their_own_epochs_finds_it(setup):
    arc, C = setup
    asked = []
    R = known.check(arc, C, obs_of=lambda d: asked.append(d) or FIX["getobs"][d], log=lambda *a: None)
    assert R["matches"] == ["2018 GT15"] and asked == ["2018 GT15"]        # get-obs only for the linkable designation
    p = R["pairs"][0]
    assert p["A"] and p["link"]["linkable"] and p["link"]["rms"] < 1.0
    j = p["joint"]
    assert j["used"] == j["count"] == len(arc) + 10 and j["rms"] < 0.4 and j["theirs_max"] < 1.5
    assert j["theirs_from_ours"]["max"] < 3.0              # their rows from OUR orbit alone: arcseconds, not arcminutes


def test_a_coplanar_neighbour_is_screened_but_does_not_link(setup):
    """The same orbit 2 deg further along (a decoy made here, not an MPC object): coplanar, so screened, but no joint
    orbit through both sets of positions; nothing is fetched for it."""
    arc, C = setup
    k = list(C["desig"]).index("2018 GT15")
    D = {key: np.r_[v, v[k:k + 1]] if v.ndim == 1 else np.r_[v, v[k:k + 1]] for key, v in C.items() if key != "X"}
    D["M"][-1] += 2.0
    D["desig"][-1] = D["name"][-1] = "decoy"
    D["X"] = known._states(D)
    R = known.check(arc, D, obs_of=lambda d: FIX["getobs"][d] if d != "decoy" else pytest.fail("fetched the decoy"),
                    log=lambda *a: None)
    dec = next(p for p in R["pairs"] if p["desig"] == "decoy")
    assert dec["C"] and not dec["A"] and not dec["link"]["linkable"] and not dec["match"]
    assert R["matches"] == ["2018 GT15"]


def test_get_obs_sends_only_the_designation(monkeypatch):
    sent = []
    monkeypatch.setattr(net, "fetch", lambda url, data=None, headers=None, **k: sent.append((url, data, k.get("method"))) or
                        json.dumps([{"ADES_DF": FIX["getobs"]["2018 GT15"]}]).encode())
    rows = known.get_obs("2018 GT15")
    assert len(rows) == 10 and sent == [(known.GET_OBS, b'{"desigs": ["2018 GT15"], "output_format": ["ADES_DF"]}', "GET")]
    assert known.get_obs("2018 GT15") == rows and len(sent) == 1           # cached


def test_mpc_orbits_dedupes_and_cuts_by_aphelion(tmp_path):
    import gzip
    p1, p2 = tmp_path / "Distant.txt", tmp_path / "MPCORB.DAT.gz"
    p1.write_text(FIX["distant"][0] + "\n")
    with gzip.open(p2, "wt") as f:                          # GT15 again (kept once), Eris (a 67.9) and Quaoar (a 43.2)
        f.write("\n".join(FIX["distant"]) + "\n")
    C = known.mpc_orbits([p1, p2], Q_min=60.0)                # aphelia 62.6, 97.7, 44.7 AU
    assert C["desig"].tolist() == ["2018 GT15", "136199"] and C["src"].tolist() == ["Distant.txt", "MPCORB.DAT.gz"]
    assert C["arc"][0] == "32 days" and C["ts"][0, 2] - C["ts"][0, 0] == 32


def test_cli_json(setup, tmp_path, monkeypatch, capsys):
    from orbitsift import ades, cli
    arc, C = setup
    psv = tmp_path / "syn.psv"
    ades.write(psv, [(ades.header("J. Smith", ["A. Observer"]), [ades.row("OS0001", m, r, d, 0.1, 0.1, 22.0, 0.1, "r")
                                                                 for m, r, d in zip(arc.mjd, arc.ra, arc.dec)])])
    monkeypatch.setattr(known, "mpc_file", lambda name, refresh=False: tmp_path / "Distant.txt")
    monkeypatch.setattr(known, "get_obs", lambda d, refresh=False: FIX["getobs"][d])
    monkeypatch.chdir(tmp_path)
    code = cli.main(["known-check", str(psv), "--json"])
    r = json.loads(capsys.readouterr().out)["result"]
    assert code == 0 and r["verdict"] == "known:2018 GT15" and r["get_obs_sent"] == ["2018 GT15"] and r["n_orbits"] == 3


def _fake_findorb(monkeypatch, o, bad=(), value=0.05):
    """external.findorb_fit faked: every residual ``value`` ["], the rows ``bad`` (index: offset ["]) rejected."""
    from orbitsift import external

    def fake(obs, sigma, site, epoch, seed=None):
        res = np.full((len(obs), 2), value)
        for k, x in dict(bad).items():
            res[k] = (x, 0.0)
        return orbit.Orbit(o.x0, o.v0, o.t0, o.cov, 1.0, len(obs), 0.1, 2000.0, res), \
            dict(findorb=dict(n_used=len(obs) - len(bad), n_rejected=len(bad), rejected=list(dict(bad))))
    monkeypatch.setattr(external, "findorb_fit", fake)


def _ours(arc):
    return [dict(mjd=m, ra=r, dec=d, rmsRA=0.1, rmsDec=0.1, stn="W84", astCat="Gaia3") for m, r, d in zip(arc.mjd, arc.ra, arc.dec)]


def test_findorb_backend_counts_rejected_rows(setup, monkeypatch):
    """--backend findorb: the decisive fit is Find_Orb's (faked here); a row it drops counts against 'used' (its default
    20-year arc limit drops rows silently; external.findorb_fit refuses an answer with rows missing). One of their rows
    at 3": the strict rule fails, the loose one (>= 80% of theirs < 1.5") matches, as 1997 CU29 in the survey's audit."""
    arc, C = setup
    o = orbit.fit(arc, 15.0, 200.0)
    rows = FIX["getobs"]["2018 GT15"]
    _fake_findorb(monkeypatch, o, {0: 3.0})                # the earliest row (one of theirs), rejected
    j = known.joint(arc, o, rows, backend="findorb", our_obs=_ours(arc))
    assert j["used"] == 21 and j["count"] == 22 and j["theirs_max"] == 3.0
    assert j["match"] and j["rule"] == "loose" and j["theirs_frac"] == 0.9


def test_loose_rule_needs_all_our_rows(setup, monkeypatch):
    """The loose rule forgives THEIR old rows only: one of OUR rows at 3" fails both rules."""
    arc, C = setup
    o = orbit.fit(arc, 15.0, 200.0)
    obs = sorted([dict(q, mine=True) for q in _ours(arc)] + [dict(t, mine=False) for t in known.their_rows(FIX["getobs"]["2018 GT15"])],
                 key=lambda q: q["mjd"])
    _fake_findorb(monkeypatch, o, {[q["mine"] for q in obs].index(True): 3.0})
    j = known.joint(arc, o, FIX["getobs"]["2018 GT15"], backend="findorb", our_obs=_ours(arc))
    assert j["ours_max"] == 3.0 and not j["match"] and j["rule"] is None


def test_zero_rms_fit_is_a_failure(setup, monkeypatch):
    arc, C = setup
    o = orbit.fit(arc, 15.0, 200.0)
    _fake_findorb(monkeypatch, o, value=0.0)
    j = known.joint(arc, o, FIX["getobs"]["2018 GT15"], backend="findorb", our_obs=_ours(arc))
    assert j["rms"] == 0 and not j["match"] and "zero rms" in j["why"]


def test_failed_two_body_link_still_gets_the_joint_fit(setup, monkeypatch):
    """The survey's 2026 AP33 / 2016 SZ57 cases: screen A or B true, the local two-body link fails (rms 15"), the
    decisive fit with the published rows is made anyway and decides."""
    arc, C = setup
    monkeypatch.setattr(known, "link", lambda *a, **k: dict(rms=15.0, max=40.0, linkable=False))
    asked = []
    R = known.check(arc, C, obs_of=lambda d: asked.append(d) or FIX["getobs"][d], log=lambda *a: None)
    p = R["pairs"][0]
    assert asked == ["2018 GT15"] and not p["link"]["linkable"] and p["A"]
    assert R["matches"] == ["2018 GT15"] and p["joint"]["rule"] == "strict"


def _line(base, packed, name, a, e):
    """An MPCORB line of the fixture with another packed designation, name, a and e."""
    ln = base.ljust(202)
    ln = packed.ljust(7) + ln[7:]
    ln = ln[:70] + f"{e:9.7f}" + ln[79:]
    ln = ln[:92] + f"{a:11.7f}" + ln[103:]
    return ln[:166] + name.ljust(28) + ln[194:]


def test_aphelion_cut_keeps_what_the_old_a_cut_dropped(tmp_path, setup):
    """Q >= 5 AU from every file: an object with a 5.2 AU, e 0.1 (Q 5.7; the old a > 5.5 cut of MPCORB dropped it) is
    kept, one with Q 4.4 is not. Per object the gate q <= 2 r and Q >= r / 2 at our distance r leaves both out."""
    import gzip
    arc, _ = setup
    p1, p2 = tmp_path / "Distant.txt", tmp_path / "MPCORB.DAT.gz"
    p1.write_text(FIX["distant"][0] + "\n")
    with gzip.open(p2, "wt") as f:
        f.write(_line(FIX["distant"][0], "K99X01A", "1999 XA", 5.2, 0.1) + "\n" + _line(FIX["distant"][0], "K99X01B", "1999 XB", 4.0, 0.1) + "\n")
    C = known.mpc_orbits([p1, p2])
    assert C["desig"].tolist() == ["2018 GT15", "1999 XA"] and abs(C["a"][1] - 5.2) < 1e-6
    R = known.check(arc, C, obs_of=lambda d: FIX["getobs"][d], log=lambda *a: None)
    assert R["gated"] == 1 and R["matches"] == ["2018 GT15"]          # 1999 XA: q 4.7 AU, far inside half our distance


def test_identify_internal_backend_says_possible(setup, tmp_path, monkeypatch):
    """confirm.identify: with the internal (two-body) backend a screened pair whose joint fit fails is possible:, never
    none_found. Their published rows moved by 60" here, so nothing matches."""
    from orbitsift import confirm
    arc, C = setup
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path / "cache"))
    g = tmp_path / "cache" / "known" / "getobs"
    g.mkdir(parents=True)
    moved = [dict(r, dec=str(float(r["dec"]) + 60 / 3600)) for r in FIX["getobs"]["2018 GT15"]]
    (g / "2018_GT15.json").write_text(json.dumps(moved))
    p = tmp_path / "Distant.txt"
    p.write_text("\n".join(FIX["distant"]) + "\n")
    rows = [dict(mid=m, ra=r, dec=d, sig=0.1, site=s) for m, r, d, s in zip(arc.mjd, arc.ra, arc.dec, arc.site)]
    out = confirm.identify(rows, mpc=[p], log=lambda *a: None)
    assert out["status"] == "possible:2018 GT15" and out["pairs"][0]["match"] is False


def test_findorb_false_minimum_is_redone_seeded(setup, monkeypatch):
    """A Find_Orb joint fit keeping < 80 % of the rows (an unseeded false minimum, as GCT0283/0285 in the audit) is
    redone from our orbit; the seeded fit decides."""
    from orbitsift import external
    arc, C = setup
    o = orbit.fit(arc, 15.0, 200.0)
    seeds = []

    def fake(obs, sigma, site, epoch, seed=None):
        seeds.append(seed)
        bad = [] if seed else list(range(len(obs) // 2))
        res = np.full((len(obs), 2), 0.05)
        res[bad] = (5.0, 0.0)
        return orbit.Orbit(o.x0, o.v0, o.t0, o.cov, 1.0, len(obs), 0.1, 2000.0, res), \
            dict(findorb=dict(n_used=len(obs) - len(bad), n_rejected=len(bad), rejected=bad))
    monkeypatch.setattr(external, "findorb_fit", fake)
    j = known.joint(arc, o, FIX["getobs"]["2018 GT15"], backend="findorb", our_obs=_ours(arc))
    assert seeds[0] is None and seeds[1] is not None and len(seeds[1]) == 7 and j["seeded"] and j["match"]


def test_rows_screen_finds_what_the_epoch_screen_misses(setup, monkeypatch):
    """Screen B2 (survey, 23 Nov 2026): the epoch screen never tests B for an orbit that is not already near at their
    dates or by the pole (2015 KJ176, 2010 TY53 were missed that way). With that screen silenced, B2 alone (their orbit
    at OUR row epochs) still brings 2018 GT15 to its joint fit."""
    arc, C = setup
    monkeypatch.setattr(known, "screen_epochs", lambda *a, **k: [])
    R = known.check(arc, C, obs_of=lambda d: FIX["getobs"][d], log=lambda *a: None)
    p = R["pairs"][0]
    assert R["matches"] == ["2018 GT15"] and p["B2"] and p["pick"] == "single" and p["sepB2_deg"] < 1.0   # 16-34' off: the one-opposition radius
    assert R["status"] == "checked" and R["fits_run"] == R["fits_converged"] >= 1


def test_rows_screen_radius_depends_on_their_orbit(setup):
    """B2 keeps one-opposition orbits to 15 deg but multi-opposition ones only to 0.5 deg: copies of 2018 GT15 2 deg
    further along its orbit (decoys made here), one with 1 opposition, one with 3."""
    arc, C = setup
    k = list(C["desig"]).index("2018 GT15")
    D = {key: np.r_[v, v[k:k + 1], v[k:k + 1]] for key, v in C.items() if key != "X"}
    D["M"][-2:] += 2.0
    D["desig"][-2:] = D["name"][-2:] = ["one", "three"]
    D["nopp"][-1] = 3
    D["X"] = known._states(D)
    got = {p["desig"]: p for p in known.screen_rows(orbit.fit(arc, 15.0, 200.0), arc, D)}
    assert "one" in got and "three" not in got and got["one"]["sepB2_deg"] > 0.5 and "2018 GT15" in got


def test_robust_rule_forgives_their_rows_set_aside():
    """85 % of the rows used (Find_Orb set some of THEIR old rows aside), all of ours used and < 1.5", 96 % of theirs < 1.5":
    robust match (strict and loose need 90 % used). One of OUR rows set aside: no match."""
    ours, theirs = np.full(10, 0.2), np.r_[np.full(48, 0.3), 3.0, 3.0]
    tu = np.r_[np.ones(41, bool), np.zeros(9, bool)]
    j = known._decide({}, 51, 60, 0.25, ours, theirs, known.CHECK, np.ones(10, bool), tu)
    assert j["match"] and j["rule"] == "robust"
    ou = np.r_[np.ones(9, bool), False]
    assert not known._decide({}, 50, 60, 0.25, ours, theirs, known.CHECK, ou, tu)["match"]
    assert not known._decide({}, 51, 60, 0.25, ours, np.r_[np.full(45, 0.3), np.full(5, 3.0)], known.CHECK, np.ones(10, bool), tu)["match"]


def test_failed_joint_fit_is_undecided_not_no_match(setup, tmp_path, monkeypatch, capsys):
    """Find_Orb gives no orbit (both tries): the pair is undecided, the check says how many fits ran and converged, and
    the CLI verdict is undecided:<desig> with exit 1, never none_found."""
    from orbitsift import ades, cli, external
    arc, C = setup
    monkeypatch.setattr(external, "findorb_fit", lambda *a, **k: None)
    R = known.check(arc, C, obs_of=lambda d: FIX["getobs"][d], backend="findorb", our_obs=_ours(arc), log=lambda *a: None)
    assert R["status"] == "undecided" and R["undecided"] == ["2018 GT15"] and R["fits_converged"] == R["fits_run"] - 1
    psv = tmp_path / "syn.psv"
    ades.write(psv, [(ades.header("J. Smith", ["A. Observer"]), [ades.row("OS0001", m, r, d, 0.1, 0.1, 22.0, 0.1, "r")
                                                                 for m, r, d in zip(arc.mjd, arc.ra, arc.dec)])])
    monkeypatch.setattr(known, "mpc_file", lambda name, refresh=False: tmp_path / "Distant.txt")
    monkeypatch.setattr(known, "get_obs", lambda d, refresh=False: FIX["getobs"][d])
    monkeypatch.chdir(tmp_path)
    code = cli.main(["known-check", str(psv), "--backend", "findorb", "--json"])
    r = json.loads(capsys.readouterr().out)["result"]
    assert code == 1 and r["verdict"].startswith("undecided:") and "2018 GT15" in r["verdict"]


def test_no_joint_fit_at_all_is_undecided(setup):
    """Nothing reached a joint fit (2018 GT15 removed from the catalogue): the check failed, it did not find 'none'."""
    arc, C = setup
    keep = np.array([d != "2018 GT15" for d in C["desig"]])
    R = known.check(arc, {k: v[keep] for k, v in C.items()}, obs_of=lambda d: FIX["getobs"][d], log=lambda *a: None)
    assert R["fits_run"] == 0 and R["status"] == "undecided" and R["matches"] == []
