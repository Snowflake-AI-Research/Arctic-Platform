"""Weight-sync request validation and forwarding through the HTTP API."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from arctic_platform.inference.server import api


@pytest.mark.parametrize("layout", [None, "interleaved", "halves"])
def test_sync_weights_forwards_the_declared_layout(monkeypatch, layout):
    calls = []

    async def sync_weights(**kwargs):
        calls.append(kwargs)
        return {"status": "done"}

    monkeypatch.setattr(api, "backend", SimpleNamespace(sync_weights=sync_weights))
    payload = {} if layout is None else {"w13_layout": layout}
    response = TestClient(api.app).post("/sync_weights", json=payload)

    assert response.status_code == 200
    assert calls[0].get("w13_layout") == layout
    assert ("w13_layout" in calls[0]) == (layout is not None)


def test_sync_weights_rejects_an_invalid_layout(monkeypatch):
    async def sync_weights(**kwargs):
        pytest.fail("invalid layouts must not reach the backend")

    monkeypatch.setattr(api, "backend", SimpleNamespace(sync_weights=sync_weights))
    response = TestClient(api.app).post("/sync_weights", json={"w13_layout": "unknown"})
    assert response.status_code == 422
