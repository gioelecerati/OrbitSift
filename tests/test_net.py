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
