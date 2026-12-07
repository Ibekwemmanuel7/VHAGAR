"""Public showcase mode (VHAGAR_PUBLIC=1) for vhagar.lillieearthintelligence.com.

Off by default, so the internal console and Render are unchanged. On: debug, docs
and non-wildfire demo routes are hidden, portfolio uploads are capped, the root
redirects to the console, and the console opens on the US South with only
observed products shown."""
from __future__ import annotations

import importlib.util
import pathlib

import pytest


def _client(monkeypatch, public: bool):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    if public:
        monkeypatch.setenv("VHAGAR_PUBLIC", "1")
    else:
        monkeypatch.delenv("VHAGAR_PUBLIC", raising=False)
    monkeypatch.delenv("VHAGAR_PUBLIC_MAX_PORTFOLIO", raising=False)
    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("vhagar_api_public", root / "serve" / "vhagar_api.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from fastapi.testclient import TestClient
    return m, TestClient(m.app)


@pytest.mark.parametrize("path", ["/api/debug/weather", "/docs", "/openapi.json",
                                  "/parcel", "/api/parcel/demo"])
def test_public_hides_non_showcase_routes(monkeypatch, path):
    _, c = _client(monkeypatch, public=True)
    assert c.get(path).status_code == 404


def test_internal_mode_unchanged(monkeypatch):
    _, c = _client(monkeypatch, public=False)
    assert c.get("/openapi.json").status_code == 200
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 200 and r.json()["console"] == "/console"
    html = c.get("/console").text
    assert "VHAGAR_PUBLIC=true" not in html


def test_public_root_redirects_and_console_flagged(monkeypatch):
    _, c = _client(monkeypatch, public=True)
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == "/console"
    html = c.get("/console").text
    assert 'window.VHAGAR_PUBLIC=true' in html and 'VHAGAR_DEFAULT_REGION="us_south"' in html
    assert html.index("VHAGAR_PUBLIC=true") < html.index("</head>")


def test_public_caps_portfolio(monkeypatch):
    _, c = _client(monkeypatch, public=True)
    big = [{"id": str(i), "lat": 31.0, "lon": -82.0} for i in range(501)]
    for route in ("/api/intersect", "/api/evidence_pack"):
        r = c.post(route, json={"portfolio": big, "region": "us_south"})
        assert r.status_code == 413, route
    monkeypatch.setenv("VHAGAR_PUBLIC_MAX_PORTFOLIO", "1000")
    r = c.post("/api/intersect", json={"portfolio": big, "region": "us_south"})
    assert r.status_code != 413


def test_us_south_region_exists(monkeypatch):
    m, _ = _client(monkeypatch, public=False)
    w, s, e, n = m.REGIONS["us_south"]["bbox"]
    assert w < -94 < e and s < 31 < n            # East Texas to Georgia inside
    assert w < -80 < e and s < 36 < n            # North Carolina inside
