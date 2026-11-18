"""Background maps of extract.detect (128 px mesh) and extend.Frame._maps (32 px mesh) sit on the image: a linear sky
gradient on a DECam-sized CCD comes back at the right place between the outer block centres. With scipy.ndimage.zoom
(up to Nov 2026) the maps read the sky from up to 189 px (extract) and 46 px (extend) away."""
import types

import numpy as np

from orbitsift import extend, extract

NY, NX = 4094, 2046
SLOPE = 0.05                                             # counts per px along y
A = (1000 + SLOPE * np.arange(NY, dtype=np.float64))[:, None] + np.zeros(NX)


def shift_px(bg, lo, hi):
    """Largest |displacement| [px] of the map along y between rows lo and hi (column NX // 2)."""
    return float(np.abs((A[lo:hi, NX // 2] - bg[lo:hi, NX // 2]) / SLOPE).max())


def test_extract_map_on_image(monkeypatch):
    maps = []
    up = extract.mesh_up
    monkeypatch.setattr(extract, "mesh_up", lambda *a: maps.append(up(*a)) or maps[-1])
    extract.detect(A.astype(np.float32), np.zeros((NY, NX), bool))
    assert shift_px(maps[0], 64, 4031) < 0.1             # outer block centres 63.5 and 4030.5 (partial last block)


def test_extend_map_on_image(monkeypatch):
    monkeypatch.setattr(extend, "_load", lambda p: ({}, {}, A.copy(), None))
    f = types.SimpleNamespace(path="x")
    extend.Frame._maps(f)
    assert shift_px(A - f.r, 16, 4048) < 0.1             # outer block centres 15.5 and 4047.5


def test_halo_not_doubled():
    """A smooth halo (amplitude 60, sigma 50 px) near the high corner, white noise 19, no sources: the displaced map
    left the halo unsubtracted and over-subtracted beside it (302 false 5-sigma peaks); centred, 124."""
    yy, xx = np.mgrid[:NY, :NX]
    img = 1000 + 60 * np.exp(-((xx - 1568) ** 2 + (yy - 3800) ** 2) / (2 * 50.0 ** 2))
    img = (img + np.random.default_rng(5).normal(0, 19, img.shape)).astype(np.float32)
    assert len(extract.detect(img, np.zeros((NY, NX), bool))[0]) < 150
