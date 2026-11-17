import threading
import time

import numpy as np

from orbitsift import known, net

SKYBOT_ANSWER = """# Flag: 1
# Ticket: 1
# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec) | dRA(arcsec/h) | dDEC(arcsec/h) | Dg(ua) | Dh(ua)
 682227 | 2006 FT60 | 00 11 9.9630 | -15 06 58.720 | MB>Inner | 22.0 | 0.631 | 2.012 | 0.1549 | -7.626 | 1.55 | 2.31
 - | 2021 LC18 | 00 11 26.1305 | -15 06 47.738 | MB>Inner | 22.0 | 3.266 | 235.573 | 10.3287 | -14.602 | 1.44 | 2.20
 71162 | 1999 XX197 | 00 10 57.1823 | -15 02 55.947 | MB>Outer | 19.0 | 0.400 | 303.280 | -0.7490 | -8.564 | 2.37 | 3.09
"""


def test_identify_skybot(monkeypatch):
    monkeypatch.setattr(net, "OUTBOUND", "exact")          # the pre-17/11 exact request (designated objects)
    urls = []
    monkeypatch.setattr(net, "fetch", lambda url, *a, **k: urls.append(url) or SKYBOT_ANSWER.encode())
    got = known.identify(2.79115, -15.11588, 56866.40171, "807", half_width=0.1, max_dist=300, backend="skybot")
    assert [(n, round(d, 1), v) for n, d, v in got] == [("682227 (2006 FT60)", 2.0, "22.0"), ("2021 LC18", 235.6, "22.0")]   # d now computed here
    assert "-loc=807" in urls[0] and "-rd=0.14142" in urls[0]


def test_jpl_one_request_at_a_time(monkeypatch):
    """sb_ident answers a second concurrent request with 503: net never runs two at once there."""
    monkeypatch.setitem(net.settings, "min_interval_s", 0.0)
    net._slots.clear()
    busy, peak = [0], [0]
    lock = threading.Lock()

    class R:
        def __init__(self, *a, **k):
            self.body, self.headers = [b"{}"], {}

        def __enter__(self):
            with lock:
                busy[0] += 1
                peak[0] = max(peak[0], busy[0])
            time.sleep(0.05)
            return self

        def __exit__(self, *a):
            with lock:
                busy[0] -= 1

        def read(self, n=-1):
            return self.body.pop() if self.body else b""
    monkeypatch.setattr(net.urllib.request, "urlopen", R)
    ts = [threading.Thread(target=net.fetch, args=(f"{known.SB_IDENT}?k={k}",)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert peak[0] == 1
    net._slots.clear()


def test_screen_finds_the_same_orbit_at_another_epoch():
    """known.screen: a catalogue row made from the same orbit, at an epoch 3 years later, is a hit; a decoy is not."""
    from orbitsift import known, orbit
    t0 = 2458000.5
    x = orbit.state_from_elements(44.0, 0.08, 4.0, 110.0, 290.0, 30.0, t0)
    t1 = t0 + 1100
    p = orbit.kepler(x[:3], x[3:], [t1 - t0])[0, 0]
    v = (orbit.kepler(x[:3], x[3:], [t1 - t0 + 0.01])[0, 0] - orbit.kepler(x[:3], x[3:], [t1 - t0 - 0.01])[0, 0]) / 0.02
    el = orbit.helio_elements(p, v, t1)
    row = lambda name, M: dict(full_name=name, e=el["e"], q=el["a"] * (1 - el["e"]), i=el["i"], om=el["node"], w=el["peri"],
                               ma=M, epoch=t1, data_arc=30, condition_code="9")
    clones = x + np.random.default_rng(1).normal(0, 1e-6, (20, 6)) * np.r_[[1] * 3, [1e-2] * 3]
    hits = known.screen(np.vstack([x, clones]), t0, [row("same", el["M"]), row("decoy", el["M"] + 40)])
    assert [h["name"] for h in hits] == ["same"] and hits[0]["ang_deg"] < 0.05
