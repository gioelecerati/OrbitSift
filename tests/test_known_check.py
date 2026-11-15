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


def test_mpc_orbits_dedupes_and_filters_later_files(tmp_path):
    import gzip
    p1, p2 = tmp_path / "Distant.txt", tmp_path / "MPCORB.DAT.gz"
    p1.write_text(FIX["distant"][0] + "\n")
    with gzip.open(p2, "wt") as f:                          # GT15 again (kept once), Eris (a 67.9) and Quaoar (a 43.2)
        f.write("\n".join(FIX["distant"]) + "\n")
    C = known.mpc_orbits([p1, p2], a_min=60.0)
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


def test_findorb_backend_counts_rejected_rows(setup, monkeypatch):
    """--backend findorb: the decisive fit is Find_Orb's (faked here); a row it drops counts against 'used' (its default
    20-year arc limit drops rows silently; external.findorb_fit refuses an answer with rows missing)."""
    from orbitsift import external
    arc, C = setup
    o = orbit.fit(arc, 15.0, 200.0)
    rows = FIX["getobs"]["2018 GT15"]

    def fake(obs, sigma, site, epoch):
        res = np.full((len(obs), 2), 0.05)
        res[0] = (3.0, 0.0)                                # the earliest row (one of theirs), rejected
        return orbit.Orbit(o.x0, o.v0, o.t0, o.cov, 1.0, len(obs), 0.1, 2000.0, res), \
            dict(findorb=dict(n_used=len(obs) - 1, n_rejected=1, rejected=[0]))
    monkeypatch.setattr(external, "findorb_fit", fake)
    ours = [dict(mjd=m, ra=r, dec=d, rmsRA=0.1, rmsDec=0.1, stn="W84", astCat="Gaia3") for m, r, d in zip(arc.mjd, arc.ra, arc.dec)]
    j = known.joint(arc, o, rows, backend="findorb", our_obs=ours)
    assert j["used"] == 21 and j["count"] == 22 and j["theirs_max"] == 3.0 and not j["match"]     # a row at 3" fails the rule
