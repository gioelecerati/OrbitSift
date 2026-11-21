"""The confirm fixture bundle may hold designated objects only (benchmarks/confirm_fixture.py check)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("confirm_fixture", ROOT / "benchmarks" / "confirm_fixture.py")
cfx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cfx)
BUNDLE = ROOT / "benchmarks" / "fixtures" / "validation" / "confirm" / "bundle.json"


def _good():
    return dict(designations=["2014 YA50"], tracks={"2014 YA50": dict(rows=[[10.0, 5.0, 57000.1, 22.0]],
                published=[[10.0001, 5.0001, 57000.1003]], exposures=["c4d_150101_010101_ooi_r"])})


def test_guard_refuses_private_ids_and_foreign_rows():
    assert cfx.check(_good()) == []
    b = _good()
    b["tracks"]["2014 YA50"]["note"] = "from dl_036 run"
    assert any("private" in x for x in cfx.check(b))
    b = _good()
    b["tracks"]["2026 XX1"] = b["tracks"]["2014 YA50"]
    assert any("not a listed designation" in x for x in cfx.check(b))
    b = _good()
    b["tracks"]["2014 YA50"]["rows"][0][0] += 0.01                      # 36" off every published row
    assert any("not a published observation" in x for x in cfx.check(b))


@pytest.mark.skipif(not BUNDLE.exists(), reason="confirm fixture bundle not present")
def test_the_bundle_in_the_tree_passes_the_guard():
    assert cfx.check(json.loads(BUNDLE.read_text())) == []
