"""Single-epoch source catalogue from DECam Community Pipeline images (``orbitsift extract``).

For exposures that the NSC DR2 does not cover (DECam after 2019, or programmes it left out): each CCD of a calibrated
image (``ooi``) is masked with its data-quality file (``ood``), the background and noise are taken on a 128-px mesh,
sources are 5-sigma peaks of the image smoothed with a sigma = 1.6 px Gaussian that are local maxima over 5x5 px and
at least 2 px from a masked pixel; positions are the first moments in 5x5 px (through the CP WCS), magnitudes are 4-px
aperture sums on the CP zero point (MAGZERO), widths come from the second moments in 9x9 px.

DQ code 7 ("diff detect": a transient the CP found by differencing the exposure against the others of the same field,
which is exactly what a moving object is) is kept by default (``keep_dq7``); rows next to such a pixel are tagged
``dq7``. Measured on 3,830 DECam exposures of 2020-2026 (2,988 random ones and 842 of one field) against 894 predictions
of known movers (survey, 14 Nov 2026): 136 mover detections exist only with code 7 kept, against 492 without it (21.7%
of all; 0.0 in the controls). The flag sits on movers in same-night same-band repeat sequences: by repeats within 1.1 deg,
0 of 306 detections at 0, 0 of 101 at 1-3, 4 at 4-9, 132 of 183 at 10 or more; down to the detection limit (35% of the
movers detected at S/N 5-8 there). It also appears without repeats in 2016-17 CP versions (on 63-74% of the CCD masks of
one field). An extraction that masks every non-zero code loses those detections; masking code 7 (``keep_dq7=False``,
``extract --mask-dq7``) is for comparisons with catalogues built that way.

Rows are not cut: artefacts (``fwhm`` well below the exposure's ``fwhm_med``, ``nbad`` > 0) are for the user to drop.
First moments lock to the pixel grid (scatter ~0.05" per axis on bright stars); exposures without MAGZERO give
magnitudes of nan.
"""
import gzip

import numpy as np

PIX = 0.263                      # DECam pixel ["]
COLUMNS = ("ra", "dec", "mag", "magerr", "fwhm", "nbad", "ccd", "dq7")
_DIAMOND = [(a, b) for a in range(-2, 3) for b in range(-2 + abs(a), 3 - abs(a))]


def mesh_up(a, ny, nx, mesh):
    """Mesh values (one per ``mesh`` x ``mesh`` block, the last block of a row or column may be partial) -> full ny x nx
    map, bilinear between the true block centres and constant outside the outer centres. (scipy.ndimage.zoom, used up to
    Nov 2026, put mesh 0 on pixel 0 and the last mesh on the last pixel: on a 4094 x 2046 DECam CCD with a 128 px mesh
    the map was displaced by up to 189 px towards the high-x / high-y edges.)"""
    def c(n, k):
        s = np.arange(k) * mesh
        return (s + np.minimum(s + mesh, n) - 1) / 2
    t = np.array([np.interp(np.arange(nx), c(nx, a.shape[1]), r) for r in a])
    return np.array([np.interp(np.arange(ny), c(ny, a.shape[0]), col) for col in t.T]).T


def background_map(img, bad, mesh=128):
    """Background and noise maps of an image: median and robust sigma on a ``mesh`` px grid, bilinear (``mesh_up``)."""
    ny, nx = img.shape
    g = np.where(bad, np.nan, img)
    by, bx = -(-ny // mesh), -(-nx // mesh)              # ceil: the partial last block row / column is sampled too
    gp = np.full((by * mesh, bx * mesh), np.nan, np.float32)
    gp[:ny, :nx] = g
    blk = gp.reshape(by, mesh, bx, mesh).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    med = np.nanmedian(blk, -1)
    rms = 1.4826 * np.nanmedian(np.abs(blk - med[..., None]), -1)
    med, rms = (np.where(np.isfinite(a), a, np.nanmedian(a)) for a in (med, rms))
    return mesh_up(med, ny, nx, mesh), mesh_up(rms, ny, nx, mesh)


def detect(img, bad, nsig=5.0, mesh=128, r_ap=4.0):
    """Sources of one CCD -> x, y (0-based px), aperture flux, its error, masked pixels in the aperture, FWHM [px]."""
    from scipy import ndimage as nd
    ny, nx = img.shape
    back, noise = background_map(img, bad, mesh)
    sub = np.where(bad, 0.0, img - back).astype(np.float32)
    sm = nd.gaussian_filter(sub, 1.6)
    smn = noise / (2 * np.sqrt(np.pi) * 1.6)
    c = sm > nsig * smn
    c[:6] = False
    c[ny - 6:] = False
    c[:, :6] = False
    c[:, nx - 6:] = False
    y, x = np.nonzero(c)
    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)] + [(a, b) for a in range(-2, 3) for b in range(-2, 3) if abs(a) + abs(b) > 1]:
        k = sm[y, x] >= sm[y + dy, x + dx]                 # a local maximum over 5x5 px
        y, x = y[k], x[k]
    for dy, dx in _DIAMOND:                                # no masked pixel within 2 px
        k = ~bad[y + dy, x + dx]
        y, x = y[k], x[k]
    oy, ox = np.mgrid[-2:3, -2:3]
    w = np.clip(sub[y[:, None, None] + oy, x[:, None, None] + ox], 0, None)
    ws = w.sum((1, 2)) + 1e-9
    mx, my = (w * ox).sum((1, 2)) / ws, (w * oy).sum((1, 2)) / ws
    qy, qx = np.mgrid[-4:5, -4:5]
    w9 = np.clip(sub[y[:, None, None] + qy, x[:, None, None] + qx], 0, None)
    w9s = w9.sum((1, 2)) + 1e-9
    m9x, m9y = (w9 * qx).sum((1, 2)) / w9s, (w9 * qy).sum((1, 2)) / w9s
    s2 = ((w9 * (qx - m9x[:, None, None]) ** 2).sum((1, 2)) + (w9 * (qy - m9y[:, None, None]) ** 2).sum((1, 2))) / (2 * w9s)
    fwhm_px = 2.3548 * np.sqrt(np.clip(s2, 0, None))
    R = int(np.ceil(r_ap))
    ay, ax = np.mgrid[-R:R + 1, -R:R + 1]
    m = ay ** 2 + ax ** 2 <= r_ap ** 2
    ay, ax = ay[m], ax[m]
    flux = sub[y[:, None] + ay, x[:, None] + ax].sum(1)
    nbad = bad[y[:, None] + ay, x[:, None] + ax].sum(1)
    return x + mx, y + my, flux, noise[y, x] * np.sqrt(m.sum()), nbad, fwhm_px


def extract(ooi, ood, log=print, keep_dq7=True):
    """Catalogue of one CP exposure (or of the CCDs a file holds): ``ooi`` image and ``ood`` data-quality file, same HDUs.
    Pixels with a non-zero DQ code are masked, except code 7 while ``keep_dq7`` (see the module notes).
    -> (array (n, 8) with COLUMNS; fwhm in arcsec, dq7 0/1), dict(mjd (mid-exposure), zp, filt, exptime, expnum, dq7_kept))."""
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS
    warnings.simplefilter("ignore")
    rows = []
    with fits.open(ooi, memmap=False) as F, fits.open(ood, memmap=False) as Q:
        h0 = F[0].header
        zp = h0.get("MAGZERO", np.nan)
        mjd = h0["MJD-OBS"] + h0["EXPTIME"] / 2 / 86400
        for k, hdu in enumerate(F[1:], 1):
            try:                                           # a CCD that cannot be decompressed loses that CCD only
                if hdu.data is None:
                    continue
                img = hdu.data.astype(np.float32)
                q = Q[k].data
                bad = ~np.isfinite(img) | ((q > 0) & ((q != 7) | (not keep_dq7)))
                x, y, fl, fe, nb, fw = detect(np.where(bad, 0, img), bad)
                ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
                t7 = np.zeros(len(x), bool)
                for a, b in _DIAMOND:
                    t7 |= q[np.clip(iy + a, 0, q.shape[0] - 1), np.clip(ix + b, 0, q.shape[1] - 1)] == 7
            except Exception as e:
                log(f"{ooi}: CCD {k} skipped: {e!r}")
                continue
            ok = fl > 0
            ra, dec = WCS(hdu.header).all_pix2world(x[ok], y[ok], 0)
            rows.append(np.c_[ra, dec, zp - 2.5 * np.log10(fl[ok]), 1.0857 * fe[ok] / fl[ok], fw[ok] * PIX, nb[ok],
                              np.full(ok.sum(), hdu.header.get("CCDNUM", k)), t7[ok]])
    a = np.concatenate(rows) if rows else np.zeros((0, len(COLUMNS)))
    return a, dict(mjd=float(mjd), zp=float(zp), filt=str(h0.get("FILTER", "?")).split()[0], exptime=float(h0["EXPTIME"]),
                   expnum=h0.get("EXPNUM"), dq7_kept=bool(keep_dq7))


def summarize(a, meta):
    """Adds n, depth5 (median magnitude at magerr 0.18-0.24, i.e. S/N ~5) and fwhm_med (median width at magerr < 0.05)."""
    sel, br = (a[:, 3] > 0.18) & (a[:, 3] < 0.24) & np.isfinite(a[:, 2]), a[:, 3] < 0.05
    meta.update(n=int(len(a)), depth5=float(np.median(a[sel, 2])) if sel.sum() > 20 else None,
                fwhm_med=float(np.median(a[br, 4])) if br.sum() > 20 else None)
    return meta


def write_csv(a, path):
    """Rows as gzipped CSV (ra, dec to 1e-6 deg, mag and magerr to 1e-3, fwhm to 0.01")."""
    with gzip.open(path, "wt") as f:
        f.write(",".join(COLUMNS) + "\n")
        for r in a:
            f.write(f"{r[0]:.6f},{r[1]:.6f},{r[2]:.3f},{r[3]:.3f},{r[4]:.2f},{int(r[5])},{int(r[6])},{int(r[7])}\n")
