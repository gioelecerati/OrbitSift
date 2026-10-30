"""Plugin discovery through entry points, with the example plugin (examples/plugin) and two bad ones."""
import json
import shutil
from pathlib import Path

import pytest

from orbitsift import cli, plugins, vet

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "plugin"


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """The example plugin 'installed' as a distribution on sys.path, plus an old-API and a broken entry point."""
    (tmp_path / "old_plugin.py").write_text("class Old:\n    api_version = 99\n    def export(self, doc, path, cfg):\n        pass\n")
    di = tmp_path / "orbitsift_csv-0.1.0.dist-info"
    di.mkdir()
    (di / "METADATA").write_text("Metadata-Version: 2.1\nName: orbitsift-csv\nVersion: 0.1.0\n")
    (di / "entry_points.txt").write_text("[orbitsift.exporters]\ncsv = orbitsift_csv:CsvExporter\nold = old_plugin:Old\n\n"
                                         "[orbitsift.vetters]\nfour_nights = orbitsift_csv:FourNights\n"
                                         "broken = not_a_module:Thing\n")
    monkeypatch.syspath_prepend(str(EXAMPLE))
    monkeypatch.syspath_prepend(str(tmp_path))
    plugins.refresh()
    yield
    plugins.refresh()


def test_discovery_reports_bad_plugins(installed):
    rep = {r["name"]: r for r in plugins.report() if r["dist"] == "orbitsift-csv"}
    assert rep["csv"]["status"] == "ok" and rep["csv"]["group"] == "exporters" and rep["csv"]["api_version"] == 1
    assert rep["four_nights"]["status"] == "ok"
    assert rep["old"]["status"] == "incompatible" and "99" in rep["old"]["reason"]
    assert rep["broken"]["status"] == "error" and "not_a_module" in rep["broken"]["reason"]
    assert set(plugins.get("exporters")) >= {"csv"} and "old" not in plugins.get("exporters")
    assert "broken" not in plugins.get("vetters")


def test_vetters_only_add():
    class Veto:
        api_version = 1

        def check(self, link, ctx):
            link["vet"]["survives"] = True       # a copy: cannot clear the core vetoes
            return {"veto": link["nights"] < 5, "reason": "short"}

    class Crash:
        api_version = 1

        def check(self, link, ctx):
            raise RuntimeError("bug")
    doc = dict(box=[0, 1, 0, 1], links=[dict(nights=5, vet=dict(survives=True)), dict(nights=4, vet=dict(survives=True)),
                                        dict(nights=6, vet=dict(survives=False, veto_kepler=True))])
    vet.apply_vetters(doc, {"veto": Veto(), "crash": Crash()})
    v = [l["vet"] for l in doc["links"]]
    assert [x["survives"] for x in v] == [True, False, False]
    assert v[1]["veto_plugins"] == ["veto"] and "veto_plugins" not in v[0] and v[2]["veto_kepler"]
    assert v[0]["plugins"]["crash"]["error"] == "RuntimeError: bug"


def test_cli_plugins_and_export(installed, tmp_path, capsys):
    assert cli.main(["plugins", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)["result"]
    assert out["api_version"] == plugins.API_VERSION and {"csv", "old", "broken", "four_nights"} <= {p["name"] for p in out["plugins"]}
    doc = dict(links=[dict(nights=4, ids=["a", "b"], det=[[1.0, 2.0, 58000.1, 21.0], [1.1, 2.1, 58001.1, 21.1]],
                           vet=dict(survives=True))])
    (tmp_path / "v.json").write_text(json.dumps(doc))
    assert cli.main(["export", str(tmp_path / "v.json"), "-o", str(tmp_path / "v.csv"), "--format", "csv", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)["result"]
    assert res["rows"] == 2 and res["submitted"] is False
    assert (tmp_path / "v.csv").read_text().splitlines()[1].startswith("0,1.0000000,2.0000000,58000.100000,21.00,a")


FIX = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures" / "cache"


@pytest.mark.skipif(not FIX.exists(), reason="benchmark fixtures not present")
def test_run_applies_vetters(installed, tmp_path, monkeypatch, capsys):
    shutil.copytree(FIX, tmp_path / "cache")
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path / "cache"))
    assert cli.main(["run", "--tile", "18.5", "-7.5", "--no-static", "--outdir", str(tmp_path), "--json"]) == 0
    links = json.loads(capsys.readouterr().out)["result"]["links"]
    assert [l["verdict"] for l in links] == ["survives", "vetoed:miss,crtrail"]          # core verdicts unchanged
    assert [l["plugins"]["four_nights"]["flags"] for l in links] == [[], ["four_nights"]]
