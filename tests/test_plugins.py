"""Plugin discovery through entry points, with the example plugin (examples/plugin) and two bad ones."""
import json
from pathlib import Path

import pytest

from orbitsift import plugins, vet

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

