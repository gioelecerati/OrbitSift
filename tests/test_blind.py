"""blindcheck: a synthetic field with stars, noise, a cosmic ray and one mover; the seal; the comparison."""
import json
import math

import numpy as np
import pytest

from orbitsift import blind, cli

PS = 0.5                                                      # arcsec per pixel


def field(path, n=10, size=72, rate=(-9.0, 4.0), x0=36.0, y0=34.0, amp=6.0, seed=3):
    """A FITS cube (x = East, y = North, TAN at RA 150, Dec 10) and the mover's true sky track (mjd, ra, dec)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    rng = np.random.default_rng(seed)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = [150.0, 10.0], [(size + 1) / 2, (size + 1) / 2], [-PS / 3600, PS / 3600]
    mjd = 60000.1 + np.arange(n) * 0.1 / 24                    # 6-min cadence, 54 min in all
    tc = (mjd - mjd.mean()) * 24
    yy, xx = np.mgrid[:size, :size]
    g = lambda x, y, a: a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.3 ** 2))
    stars = sum(g(*rng.uniform(5, size - 5, 2), rng.uniform(20, 200)) for _ in range(8))
    cube, truth = [], []
    for k, t in enumerate(tc):
        x, y = x0 + rate[0] / PS * t, y0 + rate[1] / PS * t      # +x is West in this WCS (cdelt1 < 0): vRA = -vx
        cube.append(100 + stars + g(x, y, amp) + rng.normal(0, 1, (size, size)))
        ra, dec = w.pixel_to_world_values(x, y)
        truth.append((mjd[k], float(ra), float(dec)))
    cube[4][20, 50] += 80                                     # a cosmic ray in one frame
    h = w.to_header()
    t = fits.BinTableHDU.from_columns([fits.Column(name="MJD_UTC", format="D", array=mjd),
                                       fits.Column(name="FILTER", format="1A", array=np.array(["V"] * n))])
    fits.HDUList([fits.PrimaryHDU(np.array(cube, np.float32), header=h), t]).writeto(path)
    return truth


def test_blind_finds_the_mover_seals_and_compares(tmp_path):
    truth = field(tmp_path / "F.fits")
    notes = blind.run([tmp_path / "F.fits"], dict(vmax=20.0, inj_n=3, inj_levels=(4.0,)), log=lambda *a: None)
    (t,) = notes["tracks"]
    assert abs(t["rate_ra"] - 9.0) < 0.6 and abs(t["rate_dec"] - 4.0) < 0.6 and t["n_used"] >= 8
    k = np.argmin([abs(m - t["mjd_mean"]) for m, _, _ in truth])
    assert t["sigma_ra"] < 0.2 and abs(t["mjd_mean"] - truth[k][0]) < 0.003
    assert notes["fields"][0]["completeness"][0]["recovered"] >= 2
    p = tmp_path / "notes.json"
    blind.seal(notes, p)
    e = tmp_path / "eph.csv"
    e.write_text("mjd,ra,dec\n" + "".join(f"{m:.8f},{a:.8f},{d:.8f}\n" for m, a, d in truth))
    r = blind.compare(p, e)
    assert r["verdict"] == "match" and r["tracks"][0]["mean_sep"] < 0.3 and r["predicted_in"][0]["inside"]
    e2 = tmp_path / "eph2.csv"                                 # a prediction 10" away matches nothing
    e2.write_text("mjd,ra,dec\n" + "".join(f"{m:.8f},{a:.8f},{d + 10 / 3600:.8f}\n" for m, a, d in truth))
    assert blind.compare(p, e2)["verdict"] == "no_match"
    p.write_text(p.read_text().replace('"n_used"', '"n_used" ', 1))   # any change after sealing is refused
    with pytest.raises(ValueError, match="changed after sealing"):
        blind.compare(p, e)


def test_blindcheck_cli_without_notes_is_bad_input(tmp_path):
    assert cli.main(["blindcheck", "--compare", str(tmp_path / "e.csv")]) == 2
