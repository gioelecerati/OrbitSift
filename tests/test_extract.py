"""extract: sources of a synthetic CCD (image + CP data-quality mask) at the right place and flux; DQ code 7 (transient)
is not masked but tagged, other DQ codes are masked."""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from orbitsift import extract


def test_extract_synthetic_ccd(tmp_path):
    rng = np.random.default_rng(1)
    ny, nx = 512, 512
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [30.0, -10.0], [256.5, 256.5]
    w.wcs.cd = np.array([[-0.263, 0], [0, 0.263]]) / 3600
    yy, xx = np.mgrid[:ny, :nx]
    img = 1000 + rng.normal(0, 10, (ny, nx))
    src = [(100.3, 200.6), (300.0, 50.0), (400.7, 400.2), (250.0, 300.0)]
    for x, y in src:
        img += 4000 / (2 * np.pi * 1.7 ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.7 ** 2))
    dq = np.zeros((ny, nx), np.int16)
    dq[300, 250] = 7                                     # transient pixel on the 4th source: kept, tagged
    dq[48:53, 298:303] = 1                               # a bad-pixel block on the 2nd source: dropped
    h0 = fits.Header()
    h0["MJD-OBS"], h0["EXPTIME"], h0["MAGZERO"], h0["FILTER"] = 58000.0, 90.0, 30.0, "r DECam SDSS c0002"
    fits.HDUList([fits.PrimaryHDU(header=h0), fits.ImageHDU(img.astype(np.float32), header=w.to_header())]).writeto(tmp_path / "i.fits")
    fits.HDUList([fits.PrimaryHDU(header=h0), fits.ImageHDU(dq, header=w.to_header())]).writeto(tmp_path / "d.fits")
    a, meta = extract.extract(tmp_path / "i.fits", tmp_path / "d.fits")
    assert meta["filt"] == "r" and abs(meta["mjd"] - (58000 + 45 / 86400)) < 1e-9
    ra, dec = w.all_pix2world([s[0] for s in src], [s[1] for s in src], 0)
    found = []
    for r, d in zip(ra, dec):
        k = np.hypot((a[:, 0] - r) * np.cos(np.radians(d)), a[:, 1] - d) * 3600 < 0.3
        found.append(a[k][0] if k.any() else None)
    assert found[1] is None and all(f is not None for k, f in enumerate(found) if k != 1)
    assert found[3][7] == 1 and found[0][7] == 0
    assert all(abs(f[2] - (30 - 2.5 * np.log10(4000))) < 0.15 for f in found if f is not None)   # 4-px aperture holds ~94%
