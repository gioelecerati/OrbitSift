import threading
import time

from orbitsift import known, net

SKYBOT_ANSWER = """# Flag: 1
# Ticket: 1
# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec) | dRA(arcsec/h) | dDEC(arcsec/h) | Dg(ua) | Dh(ua)
 682227 | 2006 FT60 | 00 11 9.9630 | -15 06 58.720 | MB>Inner | 22.0 | 0.631 | 2.012 | 0.1549 | -7.626 | 1.55 | 2.31
 - | 2021 LC18 | 00 11 26.1305 | -15 06 47.738 | MB>Inner | 22.0 | 3.266 | 235.573 | 10.3287 | -14.602 | 1.44 | 2.20
 71162 | 1999 XX197 | 00 10 57.1823 | -15 02 55.947 | MB>Outer | 19.0 | 0.400 | 303.280 | -0.7490 | -8.564 | 2.37 | 3.09
"""


def test_identify_skybot(monkeypatch):
    urls = []
    monkeypatch.setattr(net, "fetch", lambda url, *a, **k: urls.append(url) or SKYBOT_ANSWER.encode())
    got = known.identify(2.79115, -15.11588, 56866.40171, "807", half_width=0.1, max_dist=300, backend="skybot")
    assert got == [("682227 (2006 FT60)", 2.012, "22.0"), ("2021 LC18", 235.573, "22.0")]
    assert "-loc=807" in urls[0] and "-rd=0.14142" in urls[0]


def test_jpl_one_request_at_a_time(monkeypatch):
    """sb_ident answers a second concurrent request with 503: net never runs two at once there."""
    monkeypatch.setitem(net.settings, "min_interval_s", 0.0)
    net._slots.clear()
    busy, peak = [0], [0]
    lock = threading.Lock()

    class R:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            with lock:
                busy[0] += 1
                peak[0] = max(peak[0], busy[0])
            time.sleep(0.05)
            return self

        def __exit__(self, *a):
            with lock:
                busy[0] -= 1

        def read(self):
            return b"{}"
    monkeypatch.setattr(net.urllib.request, "urlopen", R)
    ts = [threading.Thread(target=net.fetch, args=(f"{known.SB_IDENT}?k={k}",)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert peak[0] == 1
    net._slots.clear()
