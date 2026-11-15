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


def test_dq7_kept_by_default_and_masked_on_request(tmp_path):
    """A mover the CP flagged with code 7 over its whole PSF (repeat sequences): found with the default, lost with
    keep_dq7=False (what an extraction masking every non-zero code does)."""
    rng = np.random.default_rng(2)
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [30.0, -10.0], [128.5, 128.5]
    w.wcs.cd = np.array([[-0.263, 0], [0, 0.263]]) / 3600
    yy, xx = np.mgrid[:256, :256]
    img = 1000 + rng.normal(0, 10, (256, 256)) + 4000 / (2 * np.pi * 1.7 ** 2) * np.exp(-((xx - 120) ** 2 + (yy - 130) ** 2) / (2 * 1.7 ** 2))
    dq = np.zeros((256, 256), np.int16)
    dq[125:136, 115:126] = 7
    h0 = fits.Header({"MJD-OBS": 59000.0, "EXPTIME": 60.0, "MAGZERO": 30.0, "FILTER": "VR DECam"})
    fits.HDUList([fits.PrimaryHDU(header=h0), fits.ImageHDU(img.astype(np.float32), header=w.to_header())]).writeto(tmp_path / "i.fits")
    fits.HDUList([fits.PrimaryHDU(header=h0), fits.ImageHDU(dq, header=w.to_header())]).writeto(tmp_path / "d.fits")
    ra, dec = w.all_pix2world(120, 130, 0)
    for keep, n in ((True, 1), (False, 0)):
        a, meta = extract.extract(tmp_path / "i.fits", tmp_path / "d.fits", keep_dq7=keep)
        near = np.hypot((a[:, 0] - ra) * np.cos(np.radians(dec)), a[:, 1] - dec) * 3600 < 0.3
        assert near.sum() == n and meta["dq7_kept"] is keep
        assert not keep or a[near][0][7] == 1
