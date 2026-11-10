"""Shared check of the archive network tests: a known numbered TNO (Horizons ephemeris) is found on the cut of one
exposure, within 1" of its predicted place, after the Gaia tie of ``extend.Frame``."""
import numpy as np

from orbitsift import extend, known


def pos_of(target):
    def pos(mjd, site):
        ra, dec = known.horizons(target, [mjd], site)[0, :2]
        g = np.linspace(-10, 10, 5) / 3600                     # a small cloud around it, as the clones would be
        return ra + g / np.cos(np.radians(dec)), dec + g
    return pos


def recovered(mod, exp, target, outdir):
    """Best PSF fit near the Horizons place over the cuts of ``exp`` -> (offset ["], S/N, path) or None."""
    from astropy.io import fits
    pos, best = pos_of(target), None
    for p in mod.fetch(exp, pos, outdir):
        h0 = fits.getheader(p, 0)
        ra, dec = (float(v[2]) for v in pos(float(h0["MJD-MID"]), h0["SITE"]))
        q = extend.point(extend.Frame(p, ra, dec), ra, dec, 1.5)
        if q and q["snr"] > 5 and (best is None or q["offset"] < best[0]):
            best = (q["offset"], q["snr"], str(p))
    return best
