"""expindex.build / status: the four exposure-table builders on recorded one-day answers (tests/fixtures/expindex:
NOIRLab adv_search 2019-01-02, CADC TAP 2015-03-20, SMOKA shot list 2017-04-28, three NSC DR2 exposure rows), and what
they send: every request is on the strict allowlist, by date range or the whole table, never by position."""
import datetime
import re
from pathlib import Path

import numpy as np
import pytest

from orbitsift import expindex as E
from orbitsift import net

FIX = Path(__file__).parent / "fixtures" / "expindex"
ANSWER = {"astroarchive.noirlab.edu": "decam_2019-01-02.json", "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca": "cfht_2015-03-20.csv",
          "smoka.nao.ac.jp": "hsc_2017-04-28.html", "datalab.noirlab.edu": "nsc_exposure.csv"}
POSITION = re.compile(r"Q3C|CONTAINS|CIRCLE|POINT\(|INTERSECTS|POS=|_center\"\s*,\s*-?\d|longitude|latitude|objname=\w", re.I)


@pytest.fixture
def sent(monkeypatch, tmp_path):
    """net.fetch answered from the fixtures; each request goes through the real strict-mode check and is recorded."""
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path / "cache"))
    monkeypatch.setitem(net.settings, "strict", True)
    monkeypatch.setitem(net.settings, "log", "off")
    monkeypatch.setattr(net, "STRICT_ALLOW", list(net.STRICT_ALLOW))
    out = []

    def fetch(url, data=None, headers=None, **k):
        net._check(url, data)
        out.append(url + (" " + __import__("urllib.parse").parse.unquote_plus(data.decode()) if data else ""))
        return (FIX / ANSWER[url.split("/")[2]]).read_bytes()
    monkeypatch.setattr(net, "fetch", fetch)
    return out


def test_decam_one_row_per_exposure(sent, tmp_path):
    T = E.read(E.build("decam", "2019-01-02", "2019-01-02", tmp_path / "d.csv.gz", log=lambda *a: None))
    assert T["exposure"].tolist() == ["c4d_190103_005333_ooi_z_v1", "c4d_190103_005632_ooi_z_v1", "c4d_190103_005936_ooi_z_v1"]
    assert set(T["inst"]) == {"DECam"} and set(T["site"]) == {"W84"} and set(T["band"]) == {"z"}
    t = datetime.datetime(2019, 1, 3, 0, 53, 33) - datetime.datetime(1858, 11, 17)          # name = DATE-OBS (start), to the second
    assert 0 < (T["mjd_mid"][0] - t.total_seconds() / 86400) * 86400 - T["exptime"][0] / 2 < 1
    assert set(T["public"]) == {"2019-01-02"} and np.isnan(T["depth"]).all()               # no depth in the archive, no model
    assert len(sent) == 1 and '["caldat", "2019-01-02", "2019-01-02"]' in sent[0]


def test_cfht_hsc_nsc_tables(sent, tmp_path):
    C = E.read(E.build("cfht", "2015-03-20", "2015-03-20", tmp_path / "c.csv.gz", log=lambda *a: None))
    assert len(C["exposure"]) == 5 and C["exposure"][0] == "1790049p" and set(C["band"]) == {"CaHK"}
    assert C["mjd_mid"][0] == pytest.approx(57101.6077953 + 100.114 / 172800) and C["public"][0] == "2016-08-31"
    H = E.read(E.build("hsc", "2017-04-28", "2017-04-28", tmp_path / "h.csv.gz", log=lambda *a: None))
    assert len(H["exposure"]) == 6 and set(H["band"]) == {"i"} and H["ra"][0] == pytest.approx(149.38892, abs=1e-5)
    assert H["depth_src"].tolist() == ["model"] + ["table"] * 5 and H["depth"][1] == 22.27 and H["date"][0] == "2017-04-28"
    N = E.read(E.build("decam-nsc", out=tmp_path / "n.csv.gz", log=lambda *a: None))
    assert len(N["exposure"]) == 3 and N["depth"][0] == pytest.approx(22.554743) and N["mjd_mid"][0] == pytest.approx(58765.15310567431 + 90 / 172800)
    S = E.status([tmp_path / "h.csv.gz", tmp_path / "n.csv.gz"], log=lambda *a: None)
    assert S[0]["rows"] == 6 and S[0]["instruments"] == {"HSC": 6} and S[0]["first"] == S[0]["last"] == "2017-04-28"
    assert S[0]["measured_depth"] == round(5 / 6, 3) and S[1]["measured_depth"] == 1.0 and S[1]["first"] == "2018-09-12"


def test_no_builder_request_carries_a_coordinate(sent, tmp_path):
    """A month of each archive: every request is on the strict allowlist (the real check ran with strict on), matches
    a builder template whole, and carries no position constraint."""
    for a in ("decam", "cfht", "hsc", "decam-nsc"):
        E.build(a, "2016-02-01", "2016-02-29", tmp_path / f"{a}.csv.gz", log=lambda *a: None)
    pats = E._allow()
    assert len(sent) == 4
    for line in sent:
        assert sum(bool(re.fullmatch(p, line)) for p in pats) == 1, line[:120]
        assert not POSITION.search(line), line[:200]
        assert not re.search(r"[-+]?\d+\.\d+", line.split(" ", 1)[1].replace("radius=10.0", "")), line[:200]   # no decimal number


def test_resume_and_split(sent, tmp_path, monkeypatch):
    """A past month already built is not asked again; a range that returns the cap is asked again in halves."""
    p = tmp_path / "h.csv.gz"
    E.build("hsc", "2017-04-01", "2017-04-30", p, log=lambda *a: None)
    E.build("hsc", "2017-04-01", "2017-04-30", p, log=lambda *a: None)
    assert len(sent) == 1
    n = []
    monkeypatch.setattr(E, "_hsc", lambda a, b: n.append((a, b)) or ([], E.CAP["hsc"] if (b - a).days > 10 else 3))
    E.build("hsc", "2017-05-01", "2017-05-31", tmp_path / "h2.csv.gz", log=lambda *a: None)
    assert [(str(a), str(b)) for a, b in n] == [("2017-05-01", "2017-05-31"), ("2017-05-01", "2017-05-16"), ("2017-05-01", "2017-05-08"),
                                                ("2017-05-09", "2017-05-16"), ("2017-05-17", "2017-05-31"), ("2017-05-17", "2017-05-24"),
                                                ("2017-05-25", "2017-05-31")]
