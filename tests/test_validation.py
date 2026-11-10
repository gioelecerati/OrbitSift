"""The minimal subset of benchmarks/validate.py (known objects, offline fixtures): fails if a metric drops below
its declared threshold (validate.THRESHOLDS)."""
import importlib.util
from pathlib import Path

import pytest

from orbitsift import net


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures" / "validation" / "tiles").exists(),
                    reason="validation tiles not present (benchmarks/fixtures_bundle.py)")
def test_validation_quick(monkeypatch, tmp_path):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    monkeypatch.setattr(net, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline test: no network")))
    spec = importlib.util.spec_from_file_location("validate", Path(__file__).parents[1] / "benchmarks" / "validate.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    _, N, fails = v.report(quick=True)
    assert not fails, fails
    assert N["linkable"] >= 2
