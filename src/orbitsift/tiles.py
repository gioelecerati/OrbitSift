"""Sky tiles: 1 x 1 degree cells queried with a 0.15 degree margin (0.3 degree overlap between
neighbours). A link belongs to the tile whose core (the cell itself) holds its mean position, so
overlapping tiles never report the same object twice."""
import numpy as np
from scipy.spatial import cKDTree

from .catalog import night
from .orbit import unit

MARGIN = 0.15            # deg
DECAM_RADIUS = 0.95      # deg, field radius used for coverage (chip gaps ignored)


def tile(ra, dec, margin=MARGIN):
    """The tile containing (ra, dec): dict(id, ra0, ra1, dec0, dec1, box) with box = queried area."""
    ra0, dec0 = int(np.floor(ra % 360)), int(np.floor(dec))
    dec0 = min(dec0, 89)
    mr = margin / np.cos(np.radians(min(89.9, max(abs(dec0), abs(dec0 + 1)))))
    box = [round(ra0 - mr, 3), round(ra0 + 1 + mr, 3), round(max(-90, dec0 - margin), 3), round(min(90, dec0 + 1 + margin), 3)]
    return dict(id=f"{ra0:03d}{dec0:+03d}", ra0=ra0, ra1=ra0 + 1, dec0=dec0, dec1=dec0 + 1, box=box)


def block(t, n=3):
    """The n x n tiles centred on tile t (RA wraps; rows beyond a pole are left out), RA-major order."""
    h = n // 2
    return [tile(t["ra0"] + 0.5 + i, t["dec0"] + 0.5 + j) for i in range(-h, h + 1) for j in range(-h, h + 1)
            if -90 <= t["dec0"] + j <= 89]


def tiles_in(ra0, ra1, dec0, dec1):
    """All tiles whose cell overlaps the box."""
    return [tile(a + 0.5, d + 0.5) for d in range(int(np.floor(dec0)), int(np.ceil(dec1)))
            for a in range(int(np.floor(ra0)), int(np.ceil(ra1)))]


def in_core(t, ra, dec):
    """True where (ra, dec) falls inside the tile's own cell."""
    ra = np.asarray(ra) % 360
    return (ra >= t["ra0"]) & (ra < t["ra1"]) & (np.asarray(dec) >= t["dec0"]) & (np.asarray(dec) < t["dec1"])


def area(box):
    """Area of an RA/Dec box [deg^2]."""
    return (box[1] - box[0]) * (np.sin(np.radians(box[3])) - np.sin(np.radians(box[2]))) * 180 / np.pi


def nights_covering(ex, ra, dec, vlim=None, V=None, radius=DECAM_RADIUS):
    """For each position, the array of distinct nights with an exposure covering it (and, if V and the
    per-exposure V limit are given, deep enough to reach V)."""
    tr = cKDTree(unit(ex["ra"], ex["dec"]))
    lst = tr.query_ball_point(unit(np.atleast_1d(ra), np.atleast_1d(dec)), 2 * np.sin(np.radians(radius) / 2))
    out = []
    for n, ix in enumerate(lst):
        ix = np.array(ix, int)
        if V is not None:
            ix = ix[vlim[ix] > np.atleast_1d(V)[n]]
        out.append(np.unique(night(ex["mjd"][ix])))
    return out
