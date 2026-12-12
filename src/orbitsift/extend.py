"""Extend a short-arc orbit with archival images from several archives (``orbitsift extend``).

One iteration:
  1. orbit clones from the fit uncertainty (``orbit.sample``: ranging for arcs under 300 days);
  2. a CADC SSOIS 'orbel' search with the heliocentric elements of some clones (no observations are sent) lists the
     exposures of every archive that may hold the object;
  3. the archive connectors (``archives``) cut the CCDs where the clones fall, on dates when the clone cloud is
     small enough (95% extent < max_ext);
  4. shift-and-stack: the PSF-matched-filter flux at every clone's position in every exposure (Gaia-tied WCS, Legacy
     Survey DR10 sources masked), combined per clone with inverse-variance weights; the same for 96 control tracks
     (the whole cloud shifted by 60-180"). The best clone must beat max(95th percentile, 1.5 x 90th percentile)
     of the 96 control maxima and every control; a control at or above it is first put through the tests a point
     faces (static source, point-like) and dropped if it fails them (a star or a trail must not veto the object);
  5. a PSF fit per exposure at the best clone's track (S/N, PSF width ratio, magnitude, Gaia-tied position), and a
     static test (forced flux at the same sky position on the other nights' exposures);
  6. refit with the accepted points (internal fitter); the smaller cloud reaches more dates.
Iterations stop when one adds no new night. A second forced pass at the final orbit's prediction must find every
accepted point again.
"""
import http.client
import math
import warnings
from functools import lru_cache

import numpy as np
from astropy.wcs import FITSFixedWarning
from scipy import ndimage

from . import archives, catalog, images, net, orbit
from .extract import mesh_up

warnings.filterwarnings("ignore", category=FITSFixedWarning)     # archive headers: deprecated keywords, DATE-OBS fixes
_rng = np.random.default_rng(11)
_ang, _rad = _rng.uniform(0, 2 * np.pi, 24), _rng.uniform(60, 120, 24)
CONTROLS = np.r_[[(60, 0), (-60, 0), (0, 60), (0, -60), (42.4, 42.4), (-42.4, 42.4), (42.4, -42.4), (-42.4, -42.4)],
                 np.c_[_rad * np.cos(_ang), _rad * np.sin(_ang)]]       # control tracks: (east, north) offsets ["]
_rng = np.random.default_rng(12)
_ang, _rad = _rng.uniform(0, 2 * np.pi, 64), _rng.uniform(60, 180, 64)
CONTROLS = np.r_[CONTROLS, np.c_[_rad * np.cos(_ang), _rad * np.sin(_ang)]]     # 96: the first 32 are the 60-120" ones
RULES = dict(snr=5.0, dmag_point=1.0, static_snr=4.0, radius=2.0, radius2=1.0, wmin_frac=0.5, clip=4.0)
ARCHIVES = archives.NAMES
CUTOUTS = {"cadc", "ps1"}           # archives whose cutout requests carry a box around the target
LS10 = True         # point(): mask Legacy Survey DR10 sources (confirm turns it off: it checks the static sky on other epochs)
SKIP = (OSError, ValueError, IndexError, KeyError, TimeoutError, http.client.HTTPException, net.ServiceError)   # logged, not fatal


def night(mjd, site):
    """Night label at a site (changes at local noon)."""
    return int(np.floor(mjd + orbit.site_constants(site)[0] / 360 - 0.5))


# ---------------------------------------------------------------- one cutout: calibration and matched filter
@lru_cache(maxsize=4)
def _load(path):
    from astropy.io import fits
    from astropy.wcs import WCS
    with fits.open(path) as f:
        h0, e = f[0].header, f[1]
        d = e.data.astype(float)
        return dict(h0), e.header, d, WCS(e.header)


def _ls10(ra, dec, h):
    """Legacy Survey DR10 sources in a box (Data Lab TAP, cached): the static sky to mask."""
    hr = h / np.cos(np.radians(dec))
    if not net.exact():
        return catalog.near("ls10t", "SELECT ra, dec, mag_r, mag_g FROM ls_dr10.tractor", ra, dec, h)
    return catalog.cached(f"ls10_{ra:.3f}_{dec:.3f}_{h:.3f}", "SELECT ra, dec, mag_r, mag_g FROM ls_dr10.tractor WHERE "
                          f"ra BETWEEN {ra - hr:.5f} AND {ra + hr:.5f} AND dec BETWEEN {dec - h:.5f} AND {dec + h:.5f}")


def _gaia(ra, dec, r, mid, colours=False):
    """Gaia DR3 stars (G < 20.5) within r deg, at epoch ``mid`` -> ra, dec, G (and BP, RP with ``colours``). From Data Lab
    TAP (the service of the catalogue and LS DR10 queries; cached), not ESA's, whose answers take minutes when it is busy."""
    if net.exact():
        bprp = ", phot_bp_mean_mag, phot_rp_mean_mag" if colours else ""
        rows = catalog.cached(f"gaia3{'c' if colours else ''}_{ra:.4f}_{dec:.4f}_{r:g}", f"SELECT ra, dec, pmra, pmdec, phot_g_mean_mag{bprp} "
                              f"FROM gaia_dr3.gaia_source WHERE 't' = Q3C_RADIAL_QUERY(ra, dec, {ra:.6f}, {dec:.6f}, {r:g}) AND phot_g_mean_mag < 20.5")
    else:
        rows = images.gaia_rows(ra, dec, r, colours=colours)
    g = lambda k: np.array([float(x[k]) if x.get(k) else np.nan for x in rows])
    yr = (mid - 57388.5) / 365.25                                         # Gaia DR3 epoch 2016.0
    gde = g("dec")
    out = (g("ra") + np.nan_to_num(g("pmra")) * yr / 3.6e6 / np.cos(np.radians(gde)), gde + np.nan_to_num(g("pmdec")) * yr / 3.6e6,
           g("phot_g_mean_mag"))
    return out + (g("phot_bp_mean_mag"), g("phot_rp_mean_mag")) if colours else out


def _mask_radius(s):
    try:
        m = float(s["mag_r"] or s["mag_g"] or 25)
    except ValueError:
        m = 25.0
    m = m if np.isfinite(m) else 25.0
    return 2.5 if m > 22 else 4.0 if m > 20 else 8.0 if m > 17 else 20.0


class Frame:
    """A cutout with its calibration: background, noise, Gaia-tied affine WCS correction, PSF width, zero point in
    Gaia G (``zp`` = ``zp_G``: G = zp - 2.5 log10(flux)), zero point in the exposure's own band (``zp_band`` for ``band``,
    same stars, Gaia G/BP/RP -> band with images.gaia_band; None when the filter has no transformation or fewer than 3
    stars have 0.5 < BP-RP < 2.0), and the static mask. Fluxes and the stack stay in G units."""

    def __init__(self, path, ra0, dec0):
        h0, h, d, w = _load(str(path))
        self.path, self.w = str(path), w
        self.mid, self.site, self.filt = float(h0["MJD-MID"]), h0["SITE"], h0["FILTER"]
        self.exptime, self.inst, self.origin = float(h0["EXPTIME"]), h0["INSTRUME"], h0["ORIGFILE"]
        self.ps = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600)
        self._maps()
        ny, nx = self.r.shape
        c_ra, c_dec = (float(v) for v in w.all_pix2world(nx / 2, ny / 2, 0))
        self.box = (c_ra, c_dec, round(np.hypot(nx, ny) / 2 * self.ps / 3600 + 0.005, 3))
        self._calibrate(ra0, dec0)

    def _maps(self):
        """Background-subtracted image ``r`` (clipped 32 px mesh medians), noise ``sig`` and bad pixels."""
        _, h, d, _ = _load(self.path)
        d = d.copy()
        bad = ~np.isfinite(d) | (d >= 0.95 * float(h.get("SATURATE", np.inf)))
        d[bad] = np.nanmedian(d[~bad]) if (~bad).any() else 0.0
        bs = 32
        ny, nx = d.shape
        mh, mw = max(1, ny // bs), max(1, nx // bs)
        m = np.array([[np.median(np.minimum(t, np.percentile(t, 80))) for t in
                       (d[i * bs:(i + 1) * bs, j * bs:(j + 1) * bs] for j in range(mw))] for i in range(mh)])
        bg = mesh_up(ndimage.median_filter(m, 3), ny, nx, bs)
        r = d - bg
        self.sig = float(1.4826 * np.median(np.abs(r[~bad] - np.median(r[~bad]))))
        self.r, self.bad = r, bad | (r < -6 * self.sig)

    def _calibrate(self, ra0, dec0):
        r, bad, w, sig = self.r, self.bad, self.w, self.sig
        gra, gde, g, gbp, grp = _gaia(*self.box, self.mid, colours=True)
        gx, gy = w.all_world2pix(gra, gde, 0, quiet=True)
        # coarse offset of the header WCS (raw or old headers can be off by tens of arcsec): brightest 150 peaks
        # against Gaia G < 20, 3 px histogram within +-300 px
        sm = ndimage.gaussian_filter(np.where(bad, 0, r), 2)
        yy, xx = np.nonzero((sm == ndimage.maximum_filter(sm, 9)) & (sm > 3 * sig))
        o = np.argsort(-sm[yy, xx])

        def offset(b, npk, bin_):
            """Coarse header offset: histogram of (peak - Gaia) pixel differences within +-300 px; a bin needs >= 3 pairs
            (a 1-2 pair 'peak' is a chance coincidence and threw every star off the stamps)."""
            dx, dy = (xx[o[:npk]][None, :] - gx[b][:, None]).ravel(), (yy[o[:npk]][None, :] - gy[b][:, None]).ravel()
            m = (np.abs(dx) < 300) & (np.abs(dy) < 300)
            if m.sum() <= 3:
                return 0.0, 0.0
            H, xe, ye = np.histogram2d(dx[m], dy[m], bins=int(600 / bin_), range=[[-300, 300], [-300, 300]])
            if H.max() < 3:
                return 0.0, 0.0
            i, j = np.unravel_index(H.argmax(), H.shape)
            s_ = m & (np.abs(dx - xe[i] - bin_ / 2) < bin_ / 2 + 2.5) & (np.abs(dy - ye[j] - bin_ / 2) < bin_ / 2 + 2.5)
            return float(np.median(dx[s_])), float(np.median(dy[s_]))
        fin = np.isfinite(gx) & np.isfinite(gy)

        def stars(px, py, k, nsig=10):
            out = []
            for q in np.nonzero(k)[0]:
                st, o_ = images.stamp(r, px[q], py[q], 7)
                if st is None or bad[o_[1]:o_[1] + 15, o_[0]:o_[0] + 15].any():
                    continue
                p, _, _ = images.gauss_fit(st, px[q] - o_[0], py[q] - o_[1], 1.5, sig, free_s=True, R=7)
                if not (0.5 < p[3] < 6 and p[0] / (2 * np.pi * p[3] ** 2) > nsig * sig and abs(p[1] + o_[0] - px[q]) < 4
                        and abs(p[2] + o_[1] - py[q]) < 4):
                    continue
                out.append((gra[q], gde[q], g[q], p[1] + o_[0], p[2] + o_[1], p[3], p[0], gbp[q], grp[q]))
            return np.array(out).reshape(-1, 9)

        def measure(k, ox, oy, nsig):
            S = stars(gx + ox, gy + oy, k, nsig)
            if len(S) >= 4:                     # second pass: pixel affine (header -> measured) absorbs rotation and scale
                hx, hy = w.all_world2pix(S[:, 0], S[:, 1], 0, quiet=True)
                Hm = np.c_[np.ones(len(S)), hx, hy]
                ax, ay = np.linalg.lstsq(Hm, S[:, 3], rcond=None)[0], np.linalg.lstsq(Hm, S[:, 4], rcond=None)[0]
                G = np.c_[np.ones(len(gx)), gx, gy]
                S2 = stars(G @ ax, G @ ay, k, nsig)
                S = S2 if len(S2) >= len(S) else S
            return S
        S = measure(fin & (g > 16) & (g < 20.5), *offset(g < 20, 150, 3), 10)
        if len(S) < 4:
            # few-star fields (small cutouts, short/twilight/u-band exposures, nominal-pointing headers): unsaturated
            # G < 16 stars too (saturated stamps are already 'bad'), a 5-sigma peak, and the offset from a 3 px or a 10 px
            # histogram (the coarse one for ~15" nominal-pointing headers). Frames that pass above are unchanged.
            for off in (offset(g < 20.5, 150, 3), offset(g < 20.5, 300, 10)):
                S2 = measure(fin & (g < 20.5), *off, 5)
                S = S2 if len(S2) > len(S) else S
        if len(S) < 4:
            raise ValueError(f"{len(S)} Gaia stars measured")
        self.psf_s = float(np.median(S[:, 5]))
        S = S[np.abs(S[:, 5] - self.psf_s) < 0.25 * self.psf_s]
        self.star_xy = S[:, 3:5]                 # the calibration stars (pixels): confirm.profile compares a row with them
        self.zp = self.zp_G = float(np.median(S[:, 2] + 2.5 * np.log10(S[:, 6])))
        self.band, self.zp_band, self.nstar_band = images.band_of(self.filt), None, 0
        if self.band:
            zb = images.gaia_band(S[:, 2], S[:, 7], S[:, 8], self.band, "DECam" in str(self.inst)) + 2.5 * np.log10(S[:, 6])
            zb = zb[np.isfinite(zb)]
            if len(zb) >= 3:
                self.zp_band, self.nstar_band = float(np.median(zb)), len(zb)
        ma, md = w.all_pix2world(S[:, 3], S[:, 4], 0)
        dxi = ((S[:, 0] - ma + 180) % 360 - 180) * np.cos(np.radians(S[:, 1])) * 3600
        deta = (S[:, 1] - md) * 3600
        dist = images._sep(S[:, 0], S[:, 1], ra0, dec0) * 3600
        use = dist < 400 if (dist < 400).sum() >= 12 else dist <= np.sort(dist)[min(len(dist) - 1, 19)]
        A = np.c_[np.ones(len(S)), S[:, 3], S[:, 4]]
        for _ in range(3):
            cx = np.linalg.lstsq(A[use], dxi[use], rcond=None)[0]
            cy = np.linalg.lstsq(A[use], deta[use], rcond=None)[0]
            res = np.hypot(dxi - A @ cx, deta - A @ cy)
            use &= res < max(3 * np.sqrt(np.mean(res[use] ** 2)), 0.1)
        self.cx, self.cy, self.nstar = cx, cy, int(use.sum())
        self.wcs_rms = float(np.sqrt(np.sum((dxi[use] - A[use] @ cx) ** 2 + (deta[use] - A[use] @ cy) ** 2) / max(2 * self.nstar - 6, 1)))

    def pix2sky(self, x, y):
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        a, d = self.w.all_pix2world(x, y, 0)
        B = np.c_[np.ones(len(x)), x, y]
        return a + (B @ self.cx) / 3600 / np.cos(np.radians(d)), d + (B @ self.cy) / 3600

    def sky2pix(self, a, d):
        a, d = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(d, float))
        x, y = self.w.all_world2pix(a, d, 0, quiet=True)
        for _ in range(3):
            a1, d1 = self.pix2sky(x, y)
            aw, dw = self.w.all_pix2world(x, y, 0)
            x, y = self.w.all_world2pix(a - (a1 - aw), d - (d1 - dw), 0, quiet=True)
        return x, y

    def static_mask(self):
        """Pixels near Legacy Survey DR10 sources (radius by magnitude) or bad pixels, grown by the PSF."""
        st = np.zeros(self.r.shape, bool)
        L = _ls10(*self.box)
        if L:
            lx, ly = self.sky2pix([float(s["ra"]) for s in L], [float(s["dec"]) for s in L])
            for s, x, y in zip(L, lx, ly):
                rad = _mask_radius(s) / self.ps
                if not (np.isfinite(x) and np.isfinite(y) and -rad < x < st.shape[1] + rad and -rad < y < st.shape[0] + rad):
                    continue
                y0, y1, x0, x1 = int(max(0, y - rad)), int(min(st.shape[0], y + rad + 1)), int(max(0, x - rad)), int(min(st.shape[1], x + rad + 1))
                Y, X = np.ogrid[y0:y1, x0:x1]
                st[y0:y1, x0:x1] |= (Y - y) ** 2 + (X - x) ** 2 <= rad ** 2
        return ndimage.binary_dilation(self.bad | st, np.ones((3, 3), bool), iterations=max(1, int(self.psf_s)))

    def stack_fluxes(self, ra, dec):
        """PSF-matched-filter flux (in units of a G = 23 source) at the clone positions and at the 96 control
        tracks -> (flux (n,), controls (96, n), 1-sigma flux error)."""
        if self.r is None:
            self._maps()
        s = self.psf_s
        k = int(np.ceil(4 * s))
        g1 = np.exp(-np.arange(-k, k + 1) ** 2 / (2 * s * s))
        P2 = (g1 ** 2).sum() ** 2 / g1.sum() ** 4                         # sum of P^2 for P = outer(g1, g1) / sum^2
        rr = np.where(self.bad, 0, self.r)
        flux = ndimage.correlate1d(ndimage.correlate1d(rr, g1 / g1.sum(), 0, mode="constant"), g1 / g1.sum(), 1, mode="constant") / P2
        badd = self.static_mask()
        u23 = 10 ** (0.4 * (self.zp - 23.0))
        x, y = self.sky2pix(ra, dec)
        c = np.cos(np.radians(dec[0]))
        cx, cy = self.sky2pix(ra[0] + CONTROLS[:, 0] / 3600 / c, dec[0] + CONTROLS[:, 1] / 3600)
        ny, nx = flux.shape

        def sample(px, py):
            f = np.full(len(px), np.nan)
            ok = np.isfinite(px) & np.isfinite(py) & (px > k) & (px < nx - k - 1) & (py > k) & (py < ny - k - 1)
            f[ok] = ndimage.map_coordinates(flux, [py[ok], px[ok]], order=1)
            ok[ok] = ~badd[np.round(py[ok]).astype(int), np.round(px[ok]).astype(int)]
            f[~ok] = np.nan
            return (f / u23).astype(np.float32)
        ctl = np.array([sample(x + cx[j] - x[0], y + cy[j] - y[0]) for j in range(len(CONTROLS))])   # local shift of the track
        return sample(x, y), ctl, float(self.sig / np.sqrt(P2) / u23)

    def calib(self):
        return dict(path=self.path, origin=self.origin, inst=self.inst, site=self.site, filt=self.filt, mid=self.mid, exptime=self.exptime,
                    pixscale=self.ps, psf_fwhm=2.355 * self.psf_s * self.ps, zp=self.zp, zp_G=self.zp_G, band=self.band,
                    zp_band=self.zp_band, nstar_band=self.nstar_band, nstar=self.nstar, wcs_rms=self.wcs_rms)

    def drop_maps(self):
        self.r = self.bad = None


def _ls_masked(fr, ra, dec, mag=None):
    """An LS DR10 source within its mask radius that could hold the measured flux: brighter than mag + 1 (a fainter one
    shifts the magnitude by < 0.4 and the position by << 1"; the static test on other nights still runs). With no magnitude
    every source counts (the old rule, which vetoed ~27% of the sky at LS DR10 density)."""
    L = _ls10(*fr.box)
    if not L:
        return False
    d = images._sep(np.array([float(s["ra"]) for s in L]), np.array([float(s["dec"]) for s in L]), ra, dec) * 3600
    near = d < np.array([_mask_radius(s) for s in L])
    if mag is not None:
        near &= np.array([_ls_mag(s) for s in L]) <= mag + 1.0
    return bool(near.any())


def _ls_mag(s):
    try:
        m = float(s["mag_r"] or s["mag_g"] or 25)
    except ValueError:
        return 25.0
    return m if np.isfinite(m) else 25.0


def point(fr, ra, dec, radius):
    """PSF fit near a predicted position on a frame: matched-filter peak within ``radius`` ["], Gaussian fit with the
    frame's PSF width (flux, position) and with a free width (shape = free / frame width). -> dict or None; ``mag`` is on
    the Gaia G scale (the internal checks compare it across bands), ``mag_band`` in the exposure's ``band`` (None without zp_band)."""
    s, ps = fr.psf_s, fr.ps
    x, y = fr.sky2pix(ra, dec)
    im, o, sg = _stamp(fr, x[0], y[0], int(radius / ps + 4 * s) + 14, radius / ps + 3 * s, radius / ps + 3 * s)
    if im is None:
        return None
    yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
    mf = ndimage.gaussian_filter(im, s)
    mf[np.hypot(xx - (x[0] - o[0]), yy - (y[0] - o[1])) > radius / ps] = -np.inf
    yi, xi = np.unravel_index(np.argmax(mf), mf.shape)
    p, e, _ = images.gauss_fit(im, xi, yi, s, sg)
    if np.hypot(p[1] - xi, p[2] - yi) > max(2.0, s):                 # the fit ran off to a neighbour
        return None
    pf, _, _ = images.gauss_fit(im, p[1], p[2], s, sg, free_s=True)
    a, dd = (float(v[0]) for v in fr.pix2sky(p[1] + o[0], p[2] + o[1]))
    sfit = float(np.hypot(e[1], e[2]) / np.sqrt(2) * ps)
    mag = float(fr.zp - 2.5 * np.log10(p[0])) if p[0] > 0 else None
    mag_band = mag + fr.zp_band - fr.zp if mag is not None and fr.zp_band is not None else None
    return dict(ra=a, dec=dd, sig=float(np.hypot(sfit, fr.wcs_rms)), sig_fit=sfit, snr=float(p[0] / e[0]) if e[0] > 0 else 0.0,
                mag=mag, mag_band=mag_band, band=fr.band, shape=float(abs(pf[3]) / s), offset=float(images._sep(a, dd, ra, dec) * 3600), masked=LS10 and _ls_masked(fr, a, dd, mag))


def _stamp(fr, x, y, h, r_in, r_core):
    """Background-subtracted stamp (half size h) around pixel (x, y), its origin and noise; masked pixels (NaN)
    outside r_core are set to the background, inside r_core they make it unusable -> (None, None, None)."""
    _, _, d, _ = _load(fr.path)
    st, o = images.stamp(d, x, y, h) if np.isfinite(x) and np.isfinite(y) else (None, None)
    if st is None:
        return None, None, None
    yy, xx = np.mgrid[:st.shape[0], :st.shape[1]]
    if not np.isfinite(st[np.hypot(xx - (x - o[0]), yy - (y - o[1])) <= r_core]).all():
        return None, None, None
    bg, sg = images.background(st, r_in)
    return np.where(np.isfinite(st), st - bg, 0.0), o, sg


def forced_snr(fr, ra, dec):
    """Forced PSF flux S/N at a sky position on a frame (None if off the frame or masked)."""
    x, y = fr.sky2pix(ra, dec)
    im, o, sg = _stamp(fr, x[0], y[0], 25, 12, 3 * fr.psf_s)
    if im is None:
        return None
    f, e = images.psf_flux(im, x[0] - o[0], y[0] - o[1], fr.psf_s, sg)
    return f / e


# ---------------------------------------------------------------- stacking along the clones
def _combine(F, s, clip):
    ok = np.isfinite(F)
    z = np.nan_to_num(F)
    w = ok / s[:, None] ** 2
    for _ in range(2):
        mu = (w * z).sum(0) / np.maximum(w.sum(0), 1e-30)
        keep = ok & ((z - mu) / s[:, None] < clip)            # drops single-exposure spikes (cosmic rays, residual stars)
        w = keep / s[:, None] ** 2
    mu = (w * z).sum(0) / np.maximum(w.sum(0), 1e-30)
    return mu * np.sqrt(w.sum(0)), keep.sum(0), w.sum(0)


def stack(F, C, s, wmin_frac=RULES["wmin_frac"], clip=RULES["clip"], check=None):
    """Per-clone inverse-variance stack over exposures. F (e, n) fluxes, C (e, k, n) control fluxes, s (e,) errors.
    Clones on >= 2 exposures holding >= wmin_frac of the best-covered clone's total weight compete (deep exposures
    count more than shallow ones). The best clone must beat max(95th percentile, 1.5 x 90th percentile) of the control
    maxima AND every counted control. A control at or above the best clone is first given to ``check(j, e, clone)``
    (e: its strongest exposure): a reason string (static source, not point-like) drops it from the controls; None
    counts it. -> dict(best clone, snr, n exposures, control maxima, excluded controls)."""
    snr, n, w = _combine(F, s, clip)
    wmin = wmin_frac * w.max()
    ok = (n >= 2) & (w >= wmin)
    if not ok.any():
        return None
    best = int(np.argmax(np.where(ok, snr, -np.inf)))
    ctl, arg = [], []
    for j in range(C.shape[1]):
        cs, cn, cw = _combine(C[:, j], s, clip)
        v = np.where((cn >= 2) & (cw >= wmin), cs, -np.inf)
        arg.append(int(np.argmax(v)))
        ctl.append(float(v[arg[-1]]))
    ctl = np.array(ctl)
    excluded = []
    for j in np.argsort(-ctl):
        if not ctl[j] >= snr[best]:
            break
        e = int(np.argmax(np.where(np.isfinite(C[:, j, arg[j]]), C[:, j, arg[j]] / s, -np.inf)))
        why = check(int(j), e, arg[j]) if check else None
        if why:
            excluded.append(dict(control=int(j), snr=float(ctl[j]), exposure=e, why=why))
            ctl[j] = -np.inf
    c = ctl[np.isfinite(ctl)]
    p90, p95 = (float(np.percentile(c, q)) for q in (90, 95)) if len(c) else (None, None)
    thr = max(p95, 1.5 * p90) if len(c) else -np.inf
    cmax = float(c.max()) if len(c) else -np.inf
    return dict(best=best, snr=float(snr[best]), n=int(n[best]), clones=int(ok.sum()), ctl_max=cmax,
                ctl_p90=p90, ctl_p95=p95, threshold=float(thr), excluded=excluded, detected=bool(snr[best] > max(thr, cmax)))


# ---------------------------------------------------------------- the loop
def _clones(n, k, seed=7):
    return np.r_[0, np.random.default_rng(seed).choice(np.arange(1, n), min(k, n) - 1, replace=False)]


def clone_elements(S, t0, k, seed=7):
    """Heliocentric ecliptic elements of k clones (clone 0 = best fit) at 0h TT of the date nearest t0 -> (epoch, [el])."""
    from astropy.time import Time
    idx = _clones(len(S), k, seed)
    te, h = math.floor(t0 - 0.5) + 0.5, 1e-3
    P = orbit.kepler(S[idx, :3], S[idx, 3:], np.array([te - t0 - h, te - t0, te - t0 + h]))
    return Time(te, format="jd", scale="tt").strftime("%Y-%m-%d"), [orbit.helio_elements(P[j, 1], (P[j, 2] - P[j, 0]) / (2 * h), te)
                                                                  for j in range(len(idx))]


def ssois_rows(S, t0, start, end, k, allow=False, log=print):
    """Union of the SSOIS rows of k clones. A clone SSOIS cannot propagate (e.g. e >= 1 on a short arc: 'error getting the
    ephemeris') is skipped; if every clone fails it is an outage and raises (never an empty, 'nothing found' answer).
    Sends the clones' elements: ``allow`` for designated objects only."""
    epoch, els = clone_elements(S, t0, k)
    rows, err = {}, []
    for el in els:
        try:
            got = archives.ssois(el, epoch, start, end, allow)
        except net.ServiceError as e:
            err.append(e)
            continue
        for r in got:
            rows.setdefault((r["Image"], r["Ext"]), r)
    if err:
        log(f"  SSOIS: {len(err)}/{len(els)} clones failed, skipped")
        if len(err) == len(els):
            raise err[0]
    return list(rows.values())


def leave_one_out(arc, pts, frames, start_nights, r_min=15.0, r_max=200.0, clip=RULES["clip"]):
    """Every new night again, at an orbit fitted without it: the arc plus the other accepted points are refitted, the
    night's exposures are measured at the predicted position (PSF-matched-filter flux, inverse-variance sum) and at the
    96 control offsets. A night passes if S/N >= 5 and S/N > max(95th percentile, 1.5 x 90th percentile) of the
    controls (passed None: the position is masked on every exposure). miss: largest distance ["] of the night's
    accepted points from that blind prediction. -> {night: dict(snr, threshold, passed, miss, exposures)}."""
    out = {}
    for n in sorted({q["night"] for q in pts} - set(start_nights)):
        rest = [dict(q) for q in pts if q["night"] != n]
        o = _fit_points(arc, rest, r_min, r_max)[0]
        mine = [q for q in pts if q["night"] == n]
        if o is None:
            out[n] = dict(passed=False, why="no orbit without this night")
            continue
        F, C, E, miss = [], [], [], 0.0
        for q in mine:
            fr = frames[str(q["path"])]
            R, D = orbit.predict(o.state, o.t0, np.array([fr.mid]), fr.site)
            f, c, e = fr.stack_fluxes(R[:, 0], D[:, 0])
            F.append(f), C.append(c), E.append(e)
            miss = max(miss, float(images._sep(R[0, 0], D[0, 0], q["ra"], q["dec"]) * 3600))
        F, C, E = np.array(F), np.array(C), np.array(E)
        if not np.isfinite(F).any():                  # the predicted position is masked (static source, edge)
            out[n] = dict(passed=None, why="masked", miss=miss, exposures=len(mine))
            continue
        snr = float(_combine(F, E, clip)[0][0])
        ctl = np.array([_combine(C[:, j], E, clip)[0][0] for j in range(C.shape[1])])
        ctl = ctl[np.isfinite(ctl)]
        thr = max(np.percentile(ctl, 95), 1.5 * np.percentile(ctl, 90)) if len(ctl) else np.inf
        out[n] = dict(snr=snr, threshold=float(thr), passed=bool(snr >= RULES["snr"] and snr > thr), miss=miss, exposures=len(mine))
    return out


# field half width [deg] around the pointing (box in RA cos Dec, Dec): MegaCam 0.96 x 0.94 deg, VST 1 x 1, DECam within r 1.1
FIELD_HALF = {"CFHT/MegaCam": 0.5, "CTIO-4m/DECam": 1.1, "ESO-VST/OMEGACAM": 0.5, "Pan-STARRS1": 1.6}


@lru_cache(maxsize=4)
def exposure_table(path):
    """A local exposure table (CSV) as SSOIS-like rows plus pointing arrays. Columns: Image, MJD, Filter, Exptime,
    Telescope/Instrument, ra, dec (pointing centre) [, Ext, half (field half width, deg)]; or the CFHT catalogue format (productID, mjd,
    band, exptime, ra, dec), read as CFHT/MegaCam."""
    import csv
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if "productID" in r:
                r = {"Image": r["productID"], "Ext": "", "MJD": r["mjd"], "Filter": r["band"], "Exptime": r["exptime"],
                     "Telescope/Instrument": "CFHT/MegaCam", "ra": r["ra"], "dec": r["dec"]}
            rows.append(r)
    col = lambda k: np.array([float(r[k]) for r in rows])
    rad = np.array([float(r.get("half") or FIELD_HALF.get(r["Telescope/Instrument"], 1.0)) for r in rows])
    return rows, col("MJD"), col("ra"), col("dec"), rad


def table_rows(tables, S, t0, start, end, k):
    """Rows of the local exposure tables whose field holds any of the k clones of ``ssois_rows`` at the exposure
    time: the SSOIS selection made here, nothing sent. Positions are geocentric (parallax << field radius for
    distant objects)."""
    idx = _clones(len(S), k)
    m0, m1 = ((np.datetime64(x) - np.datetime64("1858-11-17")) / np.timedelta64(1, "D") for x in (start, end))
    out = {}
    for path in tables:
        rows, mjd, pra, pde, rad = exposure_table(str(path))
        for j0 in range(0, len(rows), 20000):
            j = np.arange(j0, min(j0 + 20000, len(rows)))
            j = j[(mjd[j] >= m0) & (mjd[j] <= m1 + 1)]
            if not len(j):
                continue
            R, D = orbit.predict(S[idx], t0, mjd[j], "500")
            dx = ((R - pra[j] + 180) % 360 - 180) * np.cos(np.radians(pde[j]))
            hit = ((np.abs(dx) <= rad[j]) & (np.abs(D - pde[j]) <= rad[j])).any(axis=0)
            for i in j[hit]:
                out.setdefault((rows[i]["Image"], rows[i].get("Ext", "")), rows[i])
    return list(out.values())


def _fit_points(arc, pts, r_min, r_max):
    """Orbit of the arc plus points; new points with residual > max(0.3", 4 sigma) dropped one at a time."""
    pts = list(pts)
    while True:
        a2 = arc.extend([p["mid"] for p in pts], [p["ra"] for p in pts], [p["dec"] for p in pts],
                        [max(p["sig"], 0.05) for p in pts], [p["site"] for p in pts]) if pts else arc
        o = orbit.fit(a2, r_min, r_max)
        if o is None or not pts:
            return o, a2, pts
        res = np.hypot(*o.residuals[len(arc):].T)
        j = int(np.argmax(res / np.maximum(4 * np.array([p["sig"] for p in pts]), 0.3)))
        if res[j] <= max(0.3, 4 * pts[j]["sig"]):
            return o, a2, pts
        pts[j]["reject"] = f"refit residual {res[j]:.2f}\""
        pts.pop(j)


def run(arc, V, start, end, names=ARCHIVES, samples=20000, ssois_clones=24, max_ext=600.0, max_exposures=40, per_night=4,
        max_iter=6, min_snr=RULES["snr"], r_min=15.0, r_max=200.0, log=print, cloud="auto", loo=False,
        exposures=None, allow_ssois=False, allow_cutouts=False):
    """The extend loop on ``arc`` (orbit.Arc of the starting observations; V: expected V magnitude). -> dict(points,
    rejected, listed, iterations, orbit, arc, second_pass). ``exposures``: local exposure table paths (``table_rows``);
    without them the exposures come from SSOIS, which receives the orbit: only with ``allow_ssois`` (designated objects).
    The archives in CUTOUTS are asked for a box around the clones: only with ``allow_cutouts`` (designated objects)."""
    from astropy.io import fits
    if not exposures:
        archives.ssois_guard(allow_ssois)
    if set(names) & CUTOUTS:
        net.require("cutouts", allow_cutouts)
        if allow_cutouts:
            net.ALLOW.add("cutouts")        # ponytail: stays on for the rest of the process (one run per CLI call)
    conns = archives.connectors(names)
    cutdir = archives.cache("cut", "x").parent
    used_nights = {night(m, s) for m, s in zip(arc.mjd, arc.site)}
    pts, rejected, iters, rows, tried, frames, listed = [], [], [], {}, {}, {}, {}
    o, a2 = orbit.fit(arc, r_min, r_max), arc
    for it in range(max_iter):
        if o is None:
            break
        S = orbit.sample(a2, o, samples, cloud)
        found = table_rows(exposures, S, o.t0, start, end, ssois_clones) if exposures else \
            ssois_rows(S, o.t0, start, end, ssois_clones, allow_ssois, log)
        for r in found:
            rows.setdefault((r["Image"], r["Ext"]), r)
        exps = [x for c in conns.values() for x in c.exposures(list(rows.values()), V)]
        for x in exps:
            if x.get("listed"):
                listed.setdefault(x["id"], x)
        exps = [x for x in exps if not x.get("listed") and night(x["mjd"], x["site"]) not in used_nights]
        for x in exps:
            x["by_id"] = bool(exposures)          # local tables: NOIRLab CCDs by exposure name, no position searches
        by_site = {}
        for x in exps:
            by_site.setdefault(x["site"], []).append(x)
        for site, xs in by_site.items():                                   # cloud extent at every exposure
            R, D = orbit.predict(S[:2000], o.t0, np.array([x["mjd"] for x in xs]), site)
            for j, x in enumerate(xs):
                x["ext"] = orbit.extent(R[:, j], D[:, j])[0]
        todo = [x for x in sorted(exps, key=lambda x: x["ext"]) if x["ext"] <= max_ext and tried.get(x["id"], np.inf) >= 2 * x["ext"]]
        log(f"iteration {it + 1}: {len(rows)} SSOIS rows, {len(exps)} exposures on new nights, {len(todo)} with cloud < {max_ext:g}\"")
        cache = {}

        def pos(mjd, site):
            k = (round(float(mjd), 7), site)
            if k not in cache:
                R, D = orbit.predict(S, o.t0, np.array([mjd]), site)
                cache[k] = R[:, 0], D[:, 0]
            return cache[k]
        F, C, E, used, per = [], [], [], [], {}
        for x in todo[:4 * max_exposures]:                                # nearest dates first; empty exposures do not count
            nt = (x["site"], night(x["mjd"], x["site"]))
            if per.get(nt, 0) >= per_night:
                continue
            tried[x["id"]] = x["ext"]                                     # retried only once the cloud has halved
            try:
                paths = conns[x["archive"]].fetch(x, pos, cutdir)
            except SKIP as e:                                              # one archive or file failing does not stop the run
                log(f"  {x['archive']} {x['id']}: fetch failed ({type(e).__name__}: {str(e)[:120]})")
                continue
            if not paths:
                tried[x["id"]] = 0.0                                      # no public CCD holds the clones: never again
            fx = cx = None
            for p in paths:
                try:
                    h0 = fits.getheader(p, 0)
                    ra, dec = pos(h0["MJD-MID"], h0["SITE"])
                    fr = frames.get(str(p)) or Frame(p, orbit.centre_ra(ra, np.median), float(np.median(dec)))
                    f, c, s = fr.stack_fluxes(ra, dec)
                    fr.drop_maps()
                    frames[str(p)] = fr
                except SKIP as e:
                    log(f"  {p.name}: not measured ({type(e).__name__}: {str(e)[:120]})")
                    continue
                if fx is None:
                    fx, cx, sx = f, c, s
                else:                                                      # CCDs of one exposure hold different clones
                    m = np.isnan(fx) & np.isfinite(f)
                    fx[m], cx[:, m], sx = f[m], c[:, m], max(sx, s)
            if fx is not None:
                F.append(fx)
                C.append(cx)
                E.append(sx)
                used.append((x, [str(p) for p in paths if str(p) in frames]))
                per[nt] = per.get(nt, 0) + 1
                if len(used) >= max_exposures:
                    break
        def control_check(j, e, b):
            """The tests a point faces, at control j's strongest exposure: static (LS DR10 or another night) or not point-like."""
            for p in used[e][1]:
                fr = frames[p]
                R, D = pos(fr.mid, fr.site)
                q = point(fr, R[b] + CONTROLS[j, 0] / 3600 / np.cos(np.radians(D[b])), D[b] + CONTROLS[j, 1] / 3600, RULES["radius"])
                if q is None:
                    continue
                if q["masked"]:
                    return "static: LS DR10 source"
                if not images.point_like(q["snr"], q["shape"]):
                    return f"not point-like (width ratio {q['shape']:.2f}, S/N {q['snr']:.1f})"
                sn = [v for f2 in frames.values() if abs(f2.mid - fr.mid) > 0.5 for v in [forced_snr(f2, q["ra"], q["dec"])] if v is not None]
                return "static: a source at this sky position on another night" if sn and max(sn) > RULES["static_snr"] else None
            return None
        st = stack(np.array(F), np.array(C), np.array(E), check=control_check) if len(F) >= 2 else None
        info = dict(iteration=it + 1, exposures=len(used), clones=len(S), max_ext=float(max(x["ext"] for x, _ in used)) if used else None,
                    stack=st, new_points=0, new_nights=[])
        iters.append(info)
        if not st:
            log("  fewer than 2 exposures measured: stop")
            break
        log(f"  stack of {len(used)} exposures: best clone S/N {st['snr']:.1f} on {st['n']} exposures, controls max {st['ctl_max']:.1f}"
            + "".join(f"; control {z['control']} at {z['snr']:.1f} dropped ({z['why']})" for z in st["excluded"])
            + f" -> {'detected' if st['detected'] else 'nothing above the controls'}")
        if not st["detected"]:
            break
        new = []
        for x, ps_ in used:
            for p in ps_:
                fr = frames[p]
                ra, dec = pos(fr.mid, fr.site)
                q = point(fr, ra[st["best"]], dec[st["best"]], RULES["radius"])
                if q is None:
                    continue
                q.update(fr.calib(), archive=x["archive"], night=night(fr.mid, fr.site), iteration=it + 1, stack_only=x.get("points") is False)
                why = [w for w, bad in (("snr", q["snr"] < min_snr), ("shape", not images.point_like(q["snr"], q["shape"])),
                                        ("masked", q["masked"]), ("stack_only", q["stack_only"])) if bad]
                (rejected if why else new).append(dict(q, reject=",".join(why)) if why else q)
        if new:                                                           # consistent magnitudes among the new points
            med = float(np.median([q["mag"] for q in new if q["mag"] is not None]))
            for q in list(new):
                if q["mag"] is None or abs(q["mag"] - med) > RULES["dmag_point"]:
                    new.remove(q)
                    rejected.append(dict(q, reject=f"magnitude {q['mag']} vs median {med:.2f}"))
        for q in list(new):                                               # static test on the other nights' frames
            sn = [v for f2 in frames.values() if abs(f2.mid - q["mid"]) > 0.5 for v in [forced_snr(f2, q["ra"], q["dec"])] if v is not None]
            q["static_snr"] = [round(float(v), 1) for v in sn]
            # untested: no frame of another night covers the position (such nights do not count for the verdict)
            q["static"] = "untested" if not sn else "failed" if max(sn) > RULES["static_snr"] else "passed"
            if q["static"] == "failed":
                new.remove(q)
                rejected.append(dict(q, reject="static: a source at this sky position on another night"))
        o2, a3, kept = _fit_points(arc, pts + new, r_min, r_max)
        ids = {id(q) for q in kept}
        rejected += [q for q in pts + new if id(q) not in ids]
        add = [q for q in kept if id(q) not in {id(p) for p in pts}]
        nights = sorted({q["night"] for q in add} - used_nights)
        info.update(new_points=len(add), new_nights=nights)
        log(f"  {len(add)} points accepted on {len(nights)} new nights" + (f"; refit rms {o2.rms:.3f}\", arc {a3.days:.0f} d" if o2 else ""))
        if not nights or o2 is None:
            break
        pts, o, a2 = kept, o2, a3
        used_nights |= {q["night"] for q in pts}
    # second forced pass: every accepted point again at the final orbit's prediction
    second = []
    if pts and o is not None:
        for q in pts:
            fr = frames[q["path"]]
            R, D = orbit.predict(o.state, o.t0, np.array([fr.mid]), fr.site)
            r2 = point(fr, float(R[0, 0]), float(D[0, 0]), RULES["radius2"])
            ok = bool(r2 and r2["snr"] >= min_snr and images._sep(r2["ra"], r2["dec"], q["ra"], q["dec"]) * 3600 <= max(0.2, 3 * q["sig"]))
            second.append(dict(origin=q["origin"], mid=q["mid"], ok=ok, snr=r2 and r2["snr"], offset=r2 and r2["offset"]))
    key = lambda q: (q["origin"], round(q["mid"], 6))
    acc = {key(q) for q in pts}
    rejected = [q for q in {key(q): q for q in rejected}.values() if key(q) not in acc]     # the last verdict per measurement
    res = dict(points=pts, rejected=rejected, listed=sorted(listed.values(), key=lambda x: x["mjd"]), iterations=iters, orbit=o, arc=a2,
               second_pass=second, frames=len(frames))
    if loo and pts:
        start = {night(m, s) for m, s in zip(arc.mjd, arc.site)}
        res["leave_one_out"] = leave_one_out(arc, pts, frames, start, r_min, r_max)
        log(f"  leave one night out: {sum(z['passed'] is True for z in res['leave_one_out'].values())} of {len(res['leave_one_out'])} new nights pass")
    return res
