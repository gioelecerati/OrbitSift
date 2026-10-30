import json
import re
import urllib.parse

import numpy as np
import pytest

from orbitsift import images, net, orbit


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))


def fake_sia(n_rows, calls):
    """SIA vohdu stand-in holding n_rows HDUs: honours ``limit`` and flags RESULTS.MORE like the archive."""
    def fetch(url, data=None, headers=None, timeout=None, retries=None):
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        lim = int(q["limit"][0])
        calls.append(lim)
        rows = [dict(archive_filename=f"/a/c4d_{k // 62:05d}.fits.fz", hdu_idx=k % 62, instrument="decam")
                for k in range(min(n_rows, lim))]
        return json.dumps([{"RESULTS": {"MORE": n_rows > lim}}] + rows).encode()
    return fetch


def test_archive_hdus_not_truncated(monkeypatch):
    """A field with more HDUs than the SIA limit: the query is repeated until RESULTS.MORE is gone."""
    calls = []
    monkeypatch.setattr(net, "fetch", fake_sia(8521, calls))
    rows = images.archive_hdus(18.5, -7.5, 0.6)
    assert len(rows) == 8521 and calls == [5000, 100000]
    assert images.archive_hdus(18.5, -7.5, 0.6) == rows and len(calls) == 2         # cached
