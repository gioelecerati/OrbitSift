import re

import pytest

from orbitsift import ades


def make(tmp_path):
    hdr = ades.header("J. Smith", ["A. Observer", "B. Observer"], stn="W84", comment=["Archival DECam images."])
    rows = [ades.row("OS0001", 58363.39231, 18.6155151, -7.5341119, 0.05, 0.051, 20.89, 0.07, "z"),
            ades.row("OS0001", 58364.37916, 18.5994794, -7.5428597, 0.068, 0.069, 21.15, 0.08, "z")]
    p = tmp_path / "obs.psv"
    ades.write(p, [(hdr, rows)])
    return p


def test_writer_format(tmp_path):
    lines = make(tmp_path).read_text().splitlines()
    assert lines[0] == "# version=2017"
    assert "! mpcCode W84" in lines and "! name J. Smith" in lines and "! name B. Observer" in lines
    cols = next(l for l in lines if l.startswith("trkSub"))
    assert [c.strip() for c in cols.split("|")] == ades.COLUMNS
    data = [l for l in lines if l.startswith("OS0001")]
    assert len(data) == 2
    for l in data:
        f = l.split("|")
        assert len(l) == len(cols) - len("band") + len(f[-1])          # fixed-width columns line up
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", f[3].strip())
        assert f[1].strip() == "CCD" and f[2].strip() == "W84" and f[8].strip() == "Gaia2"


def test_round_trip(tmp_path):
    obs = ades.read(make(tmp_path))
    assert list(obs) == ["OS0001"]
    o = obs["OS0001"][0]
    assert abs(o["mjd"] - 58363.39231) < 1e-8 and o["ra"] == 18.6155151 and o["dec"] == -7.5341119
    assert o["band"] == "z" and o["mag"] == 20.89 and o["stn"] == "W84"


def test_obstime_rounding():
    assert ades.obs_time(58363.0) == "2018-09-02T00:00:00.000Z"
    assert ades.obs_time(58363.0 + 0.9999 / 86400) == "2018-09-02T00:00:01.000Z"


def test_header_and_row_checks():
    with pytest.raises(ValueError):
        ades.header("", ["A. Observer"])
    with pytest.raises(ValueError):
        ades.header("J. Smith", [])
    with pytest.raises(ValueError):                                    # no extra header lines through a field
        ades.header("J. Smith\n! name Someone Else", ["A. Observer"])
    with pytest.raises(ValueError):
        ades.row("TOOLONG01", 58363.0, 1, 1, 0.1, 0.1, 21, 0.1, "r")
    assert ades.initials("Jane Q Public") == "J. Q. Public" and ades.initials("J. Public") == "J. Public"


def test_lint_singletons_and_astcat(tmp_path):
    p = make(tmp_path)                              # two nights, one observation each, astCat Gaia2
    w = ades.lint(p, "Gaia2")
    assert [x["code"] for x in w] == ["singleton_night", "singleton_night"] and w[0]["night"] == "2018-09-01"
    rows = [ades.row("OS0001", 58363.39231 + k / 96, 18.6, -7.5, 0.1, 0.1, 21, 0.1, "r", ast_cat=c)
            for k, c in enumerate(("Gaia2", "Gaia3"))]
    ades.write(p, [(ades.header("J. Smith", ["A. Observer"]), rows)])
    assert [x["code"] for x in ades.lint(p, "Gaia3")] == ["mixed_astcat", "astcat_mismatch"]
