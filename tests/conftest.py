"""Offline by default: a test not marked ``network`` gets an empty cache and cannot resolve a remote host."""
import socket

import pytest

_getaddrinfo = socket.getaddrinfo


@pytest.fixture(autouse=True)
def _offline(request, monkeypatch, tmp_path_factory):
    if request.node.get_closest_marker("network"):
        return
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path_factory.mktemp("cache")))

    def local_only(host, *a, **k):
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError(f"offline test tried to reach {host}: mark it network")
        return _getaddrinfo(host, *a, **k)
    monkeypatch.setattr(socket, "getaddrinfo", local_only)
