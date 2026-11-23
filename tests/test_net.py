"""net.fetch never hangs on a dead or crawling service: bounded attempts, a wall-clock deadline, a clear error."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from orbitsift import net

_sleep = time.sleep                                     # the server's own (the test turns net's backoff waits off)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/down":
            self.send_response(502)
            self.end_headers()
        elif self.path == "/crawl":                     # a chunk every 0.2 s: never trips a socket timeout
            self.send_response(200)
            self.end_headers()
            for _ in range(100):
                self.wfile.write(b"x" * (1 << 16))
                self.wfile.flush()
                _sleep(0.2)
        else:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


@pytest.fixture
def server(monkeypatch):
    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setitem(net.settings, "min_interval_s", 0.0)
    monkeypatch.setattr(net.time, "sleep", lambda s: None)          # no backoff waits in the test
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


def test_answer(server):
    assert net.fetch(server + "/") == b"ok"


def test_dead_service_raises_after_bounded_attempts(server):
    with pytest.raises(net.ServiceError, match=r"no answer after 3 attempt\(s\)"):
        net.fetch(server + "/down", retries=2)


def test_crawling_answer_stops_at_the_deadline(server):
    t = time.monotonic()
    with pytest.raises(net.ServiceError):
        net.fetch(server + "/crawl", timeout=1, deadline=3, retries=5)
    assert time.monotonic() - t < 6


class Short(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "8000")                 # announces 8000 bytes, sends 3000 and closes
        self.end_headers()
        self.wfile.write(b"x" * 3000)

    def log_message(self, *a):
        pass


def test_truncated_answer_is_retried_then_an_error(monkeypatch):
    s = ThreadingHTTPServer(("127.0.0.1", 0), Short)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setitem(net.settings, "min_interval_s", 0.0)
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    monkeypatch.setattr(net, "_slots", {})
    monkeypatch.setattr(net, "EVENTS", [])
    with pytest.raises(net.ServiceError, match="IncompleteRead"):
        net.fetch(f"http://127.0.0.1:{s.server_address[1]}/", retries=1)
    s.shutdown()
    assert [e["why"] for e in net.EVENTS] == ["truncated", "truncated"]      # a cut transfer counts as a fault, like a 5xx


def test_save_is_atomic(tmp_path):
    p = tmp_path / "a.csv"
    net.save(p, "ra,dec\n")
    net.save(p, b"ra,dec\n1,2\n")
    assert p.read_text() == "ra,dec\n1,2\n" and [x.name for x in tmp_path.iterdir()] == ["a.csv"]


def test_503_halves_the_host_limit(server, monkeypatch):
    """The survey's halving rule: every 429 / 5xx / timeout from a host halves its concurrent requests (at least 1)."""
    monkeypatch.setitem(net.settings, "max_concurrent", 4)
    monkeypatch.setattr(net, "_slots", {})
    monkeypatch.setattr(net, "EVENTS", [])
    host = server.split("//")[1]
    with pytest.raises(net.ServiceError):
        net.fetch(server + "/down", retries=1)
    assert net._slot(host)[1] == 1 and [e["limit"] for e in net.EVENTS] == [2, 1]
    assert net.fetch(server + "/") == b"ok"                       # still served, one at a time
